"""Checks the SLM training code with tiny random models (no download, CPU only).

The real runs use distilbert-base-uncased and Qwen2.5-0.5B on a GPU.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from phishbench import attack, evaluate, preprocess, slm  # noqa: E402

from .conftest import LEGIT, PHISH  # noqa: E402


def _tokenizer(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    corpus = [p.format(n=i) for p in PHISH + LEGIT for i in range(50)]
    tok.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")
    return fast


def _tiny(kind, tok, folder):
    if kind == "distilbert":
        from transformers import DistilBertConfig, DistilBertForSequenceClassification
        cfg = DistilBertConfig(vocab_size=tok.vocab_size, dim=32, hidden_dim=64, n_layers=2, n_heads=2,
                               max_position_embeddings=128, num_labels=2, pad_token_id=tok.pad_token_id)
        model = DistilBertForSequenceClassification(cfg)
    else:
        from transformers import Qwen2Config, Qwen2ForSequenceClassification
        cfg = Qwen2Config(vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
                          num_labels=2, pad_token_id=tok.pad_token_id)
        model = Qwen2ForSequenceClassification(cfg)
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    return folder


@pytest.mark.parametrize("kind", ["distilbert", "qwen"])
def test_slm_train_predict_save_reload(kind, raw_dirs, tmp_path, monkeypatch):
    cur, pf, proc, res = raw_dirs
    preprocess.build(cur, pf, proc, language_filter=False)
    tok = _tokenizer(tmp_path)
    base = _tiny(kind, tok, tmp_path / f"tiny-{kind}")
    cfg = slm.CONFIGS[kind]
    monkeypatch.setattr(cfg, "hf_id", str(base))
    monkeypatch.setattr(cfg, "epochs", 2)
    monkeypatch.setattr(cfg, "batch_size", 16)
    monkeypatch.setattr(cfg, "max_len", 64)
    monkeypatch.setattr(cfg, "lr", 5e-3)
    slm.run(kind, [13], False, ["test_id", "test_llm"], proc, res)
    rec = __import__("json").loads((res / "cost" / "base" / f"{kind}__seed13.json").read_text())
    assert rec["family"] == "slm" and rec["val_f1"] > 0.6, rec["val_f1"]
    if kind == "qwen":
        assert rec["params_trainable"] < rec["params_total"]  # LoRA trains only part of the model
    import pandas as pd

    clf = slm.load_trained(kind, res / "models" / "base" / f"{kind}__seed13")
    evaluate.evaluate(res)
    reloaded = clf.predict_proba(pd.read_parquet(proc / "test_id.parquet")["text"].tolist())
    orig = pd.read_csv(res / "predictions" / "base" / f"{kind}__seed13__test_id.csv")["prob"].values
    assert abs(reloaded - orig).max() < 1e-3   # the saved model gives the same predictions
    out = attack.run_attacks(clf.predict_proba, kind, 13, ["textbugger"], proc, res, n=5)
    assert len(out) == 5
