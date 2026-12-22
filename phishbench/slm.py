"""Fine-tune small language models (Part B, B4) and write predictions in the shared format.

    distilbert : distilbert-base-uncased, full fine-tune, max 256 tokens
    qwen       : Qwen/Qwen2.5-0.5B with LoRA (r=16, alpha=32), max 512 tokens

Run on a GPU (Kaggle or Colab). Example:
    python -m phishbench.slm --model distilbert --seeds 13 42 2027
    python -m phishbench.slm --model qwen --seeds 42 --augment
"""
from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from . import io as IO


@dataclass
class SLMConfig:
    name: str
    hf_id: str
    max_len: int
    lr: float
    batch_size: int
    epochs: int = 3
    grad_accum: int = 1
    lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    patience: int = 1  # early stopping on validation F1


CONFIGS = {
    "distilbert": SLMConfig("distilbert", "distilbert-base-uncased", max_len=256, lr=2e-5, batch_size=32),
    "qwen": SLMConfig("qwen", "Qwen/Qwen2.5-0.5B", max_len=512, lr=2e-4, batch_size=8, grad_accum=4, lora=True),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SLMClassifier:
    """Wraps a tokenizer + sequence-classification model with a predict_proba(texts) API."""

    def __init__(self, cfg: SLMConfig, device: str | None = None, model=None, tokenizer=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = tokenizer or AutoTokenizer.from_pretrained(cfg.hf_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if model is None:
            model = AutoModelForSequenceClassification.from_pretrained(cfg.hf_id, num_labels=2)
        # Recent transformers versions load a checkpoint in its saved dtype (bfloat16 for Qwen2.5).
        # T4 GPUs train with float16 autocast + GradScaler, which needs float32 master weights.
        model = model.float()
        model.config.pad_token_id = self.tok.pad_token_id
        if cfg.lora:
            from peft import LoraConfig, TaskType, get_peft_model

            model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg.lora_r,
                                                     lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                                     target_modules=cfg.lora_targets))
        self.model = model.to(self.device)

    def n_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return total, trainable

    def _batches(self, texts, labels=None, shuffle=False, batch_size=None):
        bs = batch_size or self.cfg.batch_size
        idx = list(range(len(texts)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            enc = self.tok([texts[k] for k in j], truncation=True, max_length=self.cfg.max_len,
                           padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            if labels is not None:
                enc["labels"] = torch.tensor([int(labels[k]) for k in j], device=self.device)
            yield enc

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int | None = None) -> np.ndarray:
        self.model.eval()
        texts = list(texts)
        # sort by length so padding is small; restore order at the end
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        out = []
        use_amp = self.device == "cuda"
        for enc in self._batches(sorted_texts, batch_size=batch_size or self.cfg.batch_size * 4):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        probs = np.concatenate(out) if out else np.zeros(0)
        res = np.empty_like(probs)
        res[order] = probs
        return res

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, log=print) -> dict:
        cfg = self.cfg
        texts, labels = train["text"].tolist(), train["label"].tolist()
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps_per_epoch = math.ceil(len(texts) / cfg.batch_size / cfg.grad_accum)
        total = steps_per_epoch * cfg.epochs
        warm = int(cfg.warmup_ratio * total)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (total - s) / max(1, total - warm)))
        scaler = torch.amp.GradScaler("cuda", enabled=self.device == "cuda")
        best_f1, best_state, bad, history = -1.0, None, 0, []
        t0 = time.perf_counter()
        for epoch in range(cfg.epochs):
            self.model.train()
            running, n = 0.0, 0
            for step, batch in enumerate(self._batches(texts, labels, shuffle=True)):
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    loss = self.model(**batch).loss / cfg.grad_accum
                scaler.scale(loss).backward()
                if (step + 1) % cfg.grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                running += loss.item() * cfg.grad_accum
                n += 1
                if step % 500 == 0:
                    log(f"  epoch {epoch + 1} step {step} loss {running / n:.4f}")
            vp = self.predict_proba(val["text"].tolist())
            vf1 = f1_score(val["label"].values, vp >= 0.5)
            history.append({"epoch": epoch + 1, "train_loss": running / max(n, 1), "val_f1": float(vf1)})
            log(f"epoch {epoch + 1}: train_loss={running / max(n, 1):.4f} val_f1={vf1:.4f}")
            if vf1 > best_f1:
                best_f1, bad = vf1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                              if (not cfg.lora) or ("lora" in k or "score" in k or "classifier" in k)}
            else:
                bad += 1
                if bad > cfg.patience:
                    log("early stopping")
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state, strict=False)
        return {"val_f1": float(best_f1), "train_seconds": time.perf_counter() - t0, "history": history}

    def save(self, folder: Path) -> float:
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(folder)
        self.tok.save_pretrained(folder)
        return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def latency(clf: SLMClassifier, texts, device: str) -> float:
    old = clf.device
    if device != old:
        clf.model.to(device)
        clf.device = device
    clf.predict_proba(texts[:8])  # warm-up
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    clf.predict_proba(texts)
    if device == "cuda":
        torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t0) / len(texts)
    if device != old:
        clf.model.to(old)
        clf.device = old
    return ms


def run(model_name: str, seeds, augment: bool, tests, processed: Path, results: Path,
        max_train: int | None = None, save_models: bool = True) -> None:
    cfg = CONFIGS[model_name]
    regime = "augmented" if augment else "base"
    train, val = IO.load_split("train", processed), IO.load_split("val", processed)
    if augment:
        train = pd.concat([train, IO.load_split("aug_pool", processed)[train.columns]], ignore_index=True)
    if max_train and len(train) > max_train:
        train = train.groupby("label", group_keys=False).apply(
            lambda g: g.sample(frac=max_train / len(train), random_state=0))
    test_sets = {t: IO.load_split(t, processed) for t in tests}
    for seed in seeds:
        set_seed(seed)
        clf = SLMClassifier(cfg)
        total, trainable = clf.n_params()
        print(f"[{regime}] {model_name} seed={seed} params={total / 1e6:.1f}M trainable={trainable / 1e6:.2f}M "
              f"n_train={len(train)} device={clf.device}", flush=True)
        if clf.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        info = clf.fit(train, val, log=lambda m: print(m, flush=True))
        for name, df in test_sets.items():
            IO.save_predictions(df, clf.predict_proba(df["text"].tolist()), model_name, seed, name, regime, results)
        sample = test_sets[tests[0]]["text"].iloc[:200].tolist()
        rec = {
            "model": model_name, "family": "slm", "seed": seed, "regime": regime, "hf_id": cfg.hf_id,
            "params_total": total, "params_trainable": trainable, "n_train": len(train),
            "config": {k: v for k, v in cfg.__dict__.items()}, **info,
            "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if clf.device == "cuda" else None,
            "latency_ms_per_email_gpu": latency(clf, sample, "cuda") if clf.device == "cuda" else None,
            "latency_ms_per_email_cpu": latency(clf, sample[:50], "cpu"),
        }
        if save_models:
            rec["model_size_mb"] = clf.save(results / "models" / regime / f"{model_name}__seed{seed}")
        IO.save_cost(model_name, seed, regime, rec, results)
        print(f"done: val_f1={info['val_f1']:.4f} train_minutes={info['train_seconds'] / 60:.1f}", flush=True)
        del clf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_trained(model_name: str, folder: Path) -> SLMClassifier:
    """Reload a model saved by run() (used by attack.py and explain.py)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = CONFIGS[model_name]
    tok = AutoTokenizer.from_pretrained(folder)
    if cfg.lora:
        from peft import PeftModel

        base = AutoModelForSequenceClassification.from_pretrained(cfg.hf_id, num_labels=2).float()
        base.config.pad_token_id = tok.pad_token_id
        model = PeftModel.from_pretrained(base, folder)
        no_lora = SLMConfig(**{**cfg.__dict__, "lora": False})
        return SLMClassifier(no_lora, model=model, tokenizer=tok)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    return SLMClassifier(cfg, model=model, tokenizer=tok)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(CONFIGS), required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(IO.SEEDS))
    ap.add_argument("--tests", nargs="+", default=["test_id", "test_llm", "test_seed"])
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--max-train", type=int, default=None, help="stratified subsample of training data (pilot / CPU)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--processed", type=Path, default=IO.PROCESSED)
    ap.add_argument("--results", type=Path, default=IO.RESULTS)
    ap.add_argument("--no-save-models", action="store_true")
    a = ap.parse_args()
    if a.epochs:
        CONFIGS[a.model].epochs = a.epochs
    run(a.model, a.seeds, a.augment, a.tests, a.processed, a.results, a.max_train, not a.no_save_models)


if __name__ == "__main__":
    main()
