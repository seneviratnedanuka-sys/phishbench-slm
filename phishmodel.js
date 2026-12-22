// PhishBench-SLM demo: the study's TF-IDF + linear models (SVM, Logistic Regression), re-implemented in JavaScript.
// Mirrors phishbench.text.clean() and sklearn's TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True,
// lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w\w+\b").
(function (root) {
  const URL_RE = /\b(?:https?:\/\/|www\.)\S+|\b[a-z0-9.-]+\.(?:com|net|org|info|biz|ru|cn|co\.uk|io|xyz|top)(?:\/\S*)?\b/gi;
  const EMAIL_RE = /\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b/gi;
  const IP_RE = /\b(?:\d{1,3}\.){3}\d{1,3}\b/g;
  const PHONE_RE = /(?<![\p{L}\p{N}_])(?:\+?\d[\d\s().-]{7,}\d)(?![\p{L}\p{N}_])/gu;
  const GREETING_RE = /\b(Dear|Hi|Hello|Hey|Attn:?|Attention:?)\s+(?!Customer\b|User\b|Sir\b|Madam\b|Member\b|Client\b|Team\b|All\b)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)/g;
  const TOKEN_RE = /[\p{L}\p{N}_]+/gu;

  const NAMED = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: "\u00a0", copy: "\u00a9", reg: "\u00ae",
    hellip: "\u2026", mdash: "\u2014", ndash: "\u2013", lsquo: "\u2018", rsquo: "\u2019", ldquo: "\u201c", rdquo: "\u201d", pound: "\u00a3", euro: "\u20ac" };

  function unescapeHtml(s) {
    if (typeof document !== "undefined") {
      const ta = document.createElement("textarea");
      ta.innerHTML = s;
      return ta.value;
    }
    return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => {
      if (e[0] === "#") {
        const n = e[1].toLowerCase() === "x" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
        try { return String.fromCodePoint(n); } catch (_) { return m; }
      }
      return NAMED[e.toLowerCase()] !== undefined ? NAMED[e.toLowerCase()] : m;
    });
  }

  function clean(text) {
    let t = String(text || "");
    t = t.replace(/<(script|style)[\s\S]*?<\/\1>/gi, " ");
    t = t.replace(/<[^>]{1,500}>/g, " ");
    t = unescapeHtml(t);
    t = t.normalize("NFKC");
    t = t.replace(EMAIL_RE, " <EMAIL> ");
    t = t.replace(URL_RE, " <URL> ");
    t = t.replace(IP_RE, " <IP> ");
    t = t.replace(PHONE_RE, " <PHONE> ");
    t = t.replace(GREETING_RE, (m, g) => g + " <NAME>");
    return t.replace(/\s+/g, " ").trim();
  }

  function preprocess(t) {
    return t.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();
  }

  // tokens with their character spans in the cleaned text (spans are used for highlighting)
  function tokens(cleanText) {
    const out = [];
    const pre = preprocess(cleanText);
    // NFKD can change string length; tokenise each original word separately to keep spans aligned
    const wordRe = /[\p{L}\p{N}\p{M}_]+/gu;
    let m;
    while ((m = wordRe.exec(cleanText)) !== null) {
      const p = preprocess(m[0]);
      let k;
      TOKEN_RE.lastIndex = 0;
      const parts = p.match(TOKEN_RE) || [];
      for (const part of parts) if (part.length >= 2) out.push({ tok: part, start: m.index, end: m.index + m[0].length });
    }
    return out;
  }

  function Model(data) {
    this.idf = data.idf;
    this.index = new Map();
    data.terms.forEach((t, i) => this.index.set(t, i));
    this.models = { svm: data.svm, lr: data.lr };
  }

  Model.prototype.analyse = function (rawText, which, opts) {
    const already = opts && opts.alreadyClean;
    const cleanText = already ? rawText : clean(rawText);
    const toks = tokens(cleanText);
    const counts = new Map();           // feature index -> count
    const where = new Map();            // feature index -> [token positions]
    const add = (term, pos) => {
      const i = this.index.get(term);
      if (i === undefined) return;
      counts.set(i, (counts.get(i) || 0) + 1);
      if (!where.has(i)) where.set(i, []);
      where.get(i).push(pos);
    };
    for (let k = 0; k < toks.length; k++) {
      add(toks[k].tok, [k]);
      if (k + 1 < toks.length) add(toks[k].tok + " " + toks[k + 1].tok, [k, k + 1]);
    }
    let norm = 0;
    const vals = new Map();
    for (const [i, c] of counts) {
      const v = (1 + Math.log(c)) * this.idf[i];
      vals.set(i, v);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    const results = {};
    for (const name of which || ["svm", "lr"]) {
      const m = this.models[name];
      let f = m.b;
      const contrib = [];
      const perToken = new Float64Array(toks.length);
      for (const [i, v] of vals) {
        const c = (v / norm) * m.w[i];
        f += c;
        if (c !== 0) contrib.push({ term: this._term(i), c });
        // spread the feature's contribution over its occurrences and the words in each occurrence
        const occ = where.get(i);
        for (const pos of occ) for (const k of pos) perToken[k] += c / occ.length / pos.length;
      }
      const p = name === "svm" ? 1 / (1 + Math.exp(m.a * f + m.c)) : 1 / (1 + Math.exp(-f));
      contrib.sort((x, y) => Math.abs(y.c) - Math.abs(x.c));
      results[name] = { prob: p, score: f, contrib, perToken };
    }
    return { cleanText, tokens: toks, results, known: counts.size };
  };

  Model.prototype._term = function (i) {
    if (!this._terms) { this._terms = []; for (const [t, j] of this.index) this._terms[j] = t; }
    return this._terms[i];
  };

  const api = { clean, tokens, Model };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PhishModel = api;
})(typeof window !== "undefined" ? window : globalThis);
