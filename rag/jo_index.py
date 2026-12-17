"""Search layer for the Journal Officiel chunks: one index per language, each with
dense vectors, a BM25 keyword index, and a hybrid search that also looks texts up
by number and attaches their legal status.

The embedding model sits behind a small interface with three interchangeable backends:
a quantized ONNX model on the CPU (default), a hosted OpenAI-compatible API, or
full-precision PyTorch. Which one is chosen per language in out/index_config.json.

  Build:   python jo_index.py build out --lang fr          (needs out/chunks_fr.enriched.jsonl)
           python jo_index.py build out --lang ar
  Search:  python jo_index.py search out "quelles sont les conditions de certification d'un aérodrome ?"
  Measure: python jo_index.py eval out tests.jsonl

In your app:
    from jo_index import Searcher
    s = Searcher("out")                 # load once
    hits = s.search("…", k=8)           # each hit: chunk fields + score + status

Models are set per language in MODELS below, or in out/index_config.json.
"""
import argparse, json, os, re, sys, time, unicodedata, zlib
import numpy as np
from scipy import sparse

import jo_relations as R

# ------------------------------------------------------------------ models
# One entry per language; out/index_config.json overrides it. The same model serves French and
# Arabic (bge-m3 is multilingual) but each language keeps its own index.
#   backend  "onnx"  quantized model on the CPU through ONNX Runtime (default)
#            "api"   hosted, any OpenAI-compatible endpoint: model, base_url, api_key_env
#            "st"    full-precision PyTorch through sentence-transformers (for a GPU machine)
# Prefixes are what a model's card asks for (bge-m3 wants none; e5 models want "query: " / "passage: ").
BGE_M3 = dict(backend="onnx", model="BAAI/bge-m3",
              onnx_repo="onnx-community/bge-m3-ONNX", onnx_file="onnx/model_quantized.onnx",
              revision="25b9af8e87a38eb120cfe87125383677b9cd309e",
              query_prefix="", passage_prefix="", max_tokens=1024, batch=16)
MODELS = {"fr": dict(BGE_M3), "ar": dict(BGE_M3)}
DENSE_KINDS = {"article", "annex_article", "body", "table", "annex", "individual"}   # preambles: keywords only
KIND_WEIGHT = {"individual": 0.6, "preamble": 0.5, "annex": 0.9, "table": 0.9}       # ranking weight, default 1
RRF_K = 60


def config(out_dir):
    """MODELS, overridden per language by <out_dir>/index_config.json. An entry that names another
    backend replaces the default one entirely; keys starting with "_" are notes and are ignored."""
    cfg = {k: dict(v) for k, v in MODELS.items()}
    p = os.path.join(out_dir, "index_config.json")
    if os.path.exists(p):
        for lang, v in json.load(open(p, encoding="utf-8")).items():
            if lang.startswith("_") or not isinstance(v, dict):
                continue
            base = cfg.get(lang, {})
            if v.get("backend", base.get("backend")) != base.get("backend"):
                base = {}
            cfg[lang] = dict(base, **v)
    return cfg


# ------------------------------------------------------------------ text normalisation
AR_DIAC = re.compile(r"[ً-ْٰـ]")
TOKEN = re.compile(r"\d+(?:[-/]\d+)+|\w+", re.UNICODE)
STOP_FR = set("le la les l de des du d un une et à au aux en dans par pour sur que qui est sont ce ces se sa son ses "
              "ou il elle ils elles ne pas plus avec sans sous leur leurs dont y a ont été être cette".split())
STOP_AR = set("في من على إلى الى عن أن ان التي الذي هذا هذه ذلك او أو و ما لا كل بين مع قد هو هي كما".split())


def normalise(text, lang):
    if lang == "ar":
        t = AR_DIAC.sub("", text)
        t = re.sub("[أإآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
        return t.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").replace("’", "'")


def tokens(text, lang):
    out = []
    for w in TOKEN.findall(normalise(text, lang)):
        if lang == "ar":
            if w in STOP_AR:
                continue
            for pre in ("وال", "بال", "كال", "فال", "لل", "ال"):         # light prefix stripping
                if w.startswith(pre) and len(w) - len(pre) >= 3:
                    w = w[len(pre):]; break
        elif w in STOP_FR or (len(w) == 1 and not w.isdigit()):
            continue
        out.append(w)
    return out


def detect_lang(text):
    ar = len(re.findall(r"[؀-ۿ]", text))
    return "ar" if ar > 0.3 * max(1, len(re.findall(r"\w", text))) else "fr"


# ------------------------------------------------------------------ embedders
class HashEmbedder:
    """No model, no download: hashed bag of words. Only for testing the pipeline."""
    dim = 256

    def __init__(self, lang): self.lang = lang

    def encode(self, texts, is_query=False):
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokens(t, self.lang):
                m[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _unit(m):
    """Rows scaled to length 1, as float32: every backend returns vectors in this form."""
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


class OnnxEmbedder:
    """The default: a quantized (int8) ONNX build of the model, run on the CPU by ONNX Runtime.
    Needs onnxruntime, tokenizers and huggingface_hub only: no PyTorch, no GPU.
    Pooling is the first ([CLS]) token, then L2 normalisation: what bge-m3's dense vectors are."""

    def __init__(self, cfg):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.cfg = cfg
        repo, rev = cfg.get("onnx_repo") or cfg["model"], cfg.get("revision")
        path = hf_hub_download(repo, cfg.get("onnx_file", "onnx/model_quantized.onnx"), revision=rev)
        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=rev))
        self.tok.enable_truncation(max_length=cfg.get("max_tokens", 512))
        self.tok.no_padding()                                   # padded here, batch by batch
        self.pad = self.tok.token_to_id("<pad>") or 0
        opts = ort.SessionOptions()
        if cfg.get("threads"):
            opts.intra_op_num_threads = int(cfg["threads"])
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        outs = [o.name for o in self.sess.get_outputs()]
        self.out = next((n for n in ("sentence_embedding", "dense_vecs") if n in outs), outs[0])
        self.device = "cpu (onnxruntime)"
        self.dim = int(self.encode(["dimension"]).shape[1])

    def encode(self, texts, is_query=False):
        pre = self.cfg.get("query_prefix" if is_query else "passage_prefix", "")
        ids = [e.ids for e in self.tok.encode_batch([pre + t for t in texts])]
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))    # similar lengths together: little padding
        out, size = None, self.cfg.get("batch", 16)
        for a in range(0, len(order), size):
            rows = order[a:a + size]
            width = len(ids[rows[0]])
            x = np.full((len(rows), width), self.pad, dtype=np.int64)
            mask = np.zeros((len(rows), width), dtype=np.int64)
            for r, i in enumerate(rows):
                x[r, :len(ids[i])] = ids[i]
                mask[r, :len(ids[i])] = 1
            feed = {"input_ids": x, "attention_mask": mask, "token_type_ids": np.zeros_like(x)}
            y = self.sess.run([self.out], {k: v for k, v in feed.items() if k in self.inputs})[0]
            y = y[:, 0] if y.ndim == 3 else y                          # token states -> the [CLS] state
            if out is None:
                out = np.zeros((len(texts), y.shape[1]), dtype=np.float32)
            out[rows] = y
        return _unit(out)


class APIEmbedder:
    """Hosted embeddings through any OpenAI-compatible endpoint: OpenAI itself, an AI gateway,
    Cohere's compatibility endpoint, or a local server. Selected with "backend": "api".
    Fails with a clear message when the key or the network is missing. It never substitutes
    another model: vectors of two models do not live in the same space."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.where = cfg.get("base_url") or "https://api.openai.com/v1"
        env = cfg.get("api_key_env", "OPENAI_API_KEY")
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(
                f"embedding backend 'api' (model {cfg['model']} at {self.where}) needs an API key in the "
                f"environment variable {env}, which is not set. No other model is used in its place: "
                "set the variable, or change out/index_config.json and rebuild the index.")
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("embedding backend 'api' needs the openai package:  pip install openai") from e
        self.client = OpenAI(api_key=key, base_url=cfg.get("base_url") or None,
                             max_retries=cfg.get("retries", 5), timeout=cfg.get("timeout", 60))
        self.device = f"api ({self.where})"
        self.dim = len(self._call(["dimension"])[0])       # also proves the key and the connection work

    def _call(self, batch):
        extra = {"dimensions": self.cfg["dimensions"]} if self.cfg.get("dimensions") else {}
        try:
            r = self.client.embeddings.create(model=self.cfg["model"], input=batch, encoding_format="float", **extra)
        except Exception as e:
            raise RuntimeError(f"embedding API call failed: {type(e).__name__}: {e}  [model {self.cfg['model']} at "
                               f"{self.where}]. No other model is used in its place.") from e
        return [d.embedding for d in sorted(r.data, key=lambda d: d.index)]

    def encode(self, texts, is_query=False):
        pre = self.cfg.get("query_prefix" if is_query else "passage_prefix", "")
        cut = self.cfg.get("max_chars")                    # optional guard for a provider's input limit
        texts = [(pre + t)[:cut] or " " for t in texts]
        size, rows = self.cfg.get("batch", 64), []
        for a in range(0, len(texts), size):
            rows += self._call(texts[a:a + size])
        return _unit(rows)


_ST_MODELS = {}    # (model, revision) -> SentenceTransformer


class STEmbedder:
    """Full-precision model through sentence-transformers / PyTorch: "backend": "st".
    For a machine with an NVIDIA GPU (used automatically); slow on a CPU.

    Options in index_config.json:
      device  "cuda" / "cpu" / null (null = CUDA if torch sees a GPU, else CPU)
      dtype   "float16" runs the model in half precision on a GPU (about 2x faster, half the memory; the
              vectors are stored as float16 anyway). Ignored on a CPU, where float32 is used.
      batch   passages per forward pass. On CUDA out-of-memory the batch is halved and retried, so a
              value that is too large for a smaller GPU only costs speed, never the build."""

    def __init__(self, cfg):
        self.cfg = cfg
        k = (cfg["model"], cfg.get("revision"), cfg.get("device"), cfg.get("dtype"))
        if k not in _ST_MODELS:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(cfg["model"], revision=cfg.get("revision"), device=cfg.get("device"))
            if cfg.get("dtype") == "float16" and str(m.device).startswith("cuda"):
                m = m.half()
            _ST_MODELS[k] = m
        self.model = _ST_MODELS[k]
        self.device = str(self.model.device) + (" float16" if self._half() else "")
        dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = dim()                           # the first name is sentence-transformers 6+, the second older

    def _half(self):
        import torch
        return next(self.model.parameters()).dtype == torch.float16

    def encode(self, texts, is_query=False):
        pre = self.cfg.get("query_prefix" if is_query else "passage_prefix", "")
        self.model.max_seq_length = self.cfg.get("max_tokens", 512)
        return self._encode([pre + t for t in texts], self.cfg.get("batch", 32))

    def _encode(self, texts, batch):
        import torch
        try:
            out = self.model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False,
                                    convert_to_numpy=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch <= 1:
                raise
            print(f"CUDA out of memory with batch {batch}: retrying with {batch // 2}", file=sys.stderr)
            self.cfg["batch"] = batch // 2         # keep the smaller batch for the rest of the build
            return self._encode(texts, batch // 2)
        return _unit(out)


BACKENDS = {"onnx": OnnxEmbedder, "api": APIEmbedder, "st": STEmbedder}
# What defines the vector space, per backend. The index remembers these values (meta.json): if one
# changes, the vectors are rebuilt, and questions are always embedded exactly as the index was.
IDENTITY = {"onnx": ("onnx_repo", "onnx_file", "revision", "max_tokens", "query_prefix", "passage_prefix"),
            "st": ("model", "revision", "max_tokens", "query_prefix", "passage_prefix"),
            "api": ("model", "dimensions", "max_chars", "query_prefix", "passage_prefix"),
            "hash": ("model",)}
_LOADED = {}       # one embedder per configuration per process: French and Arabic share the loaded model


def backend_of(cfg):
    b = "hash" if cfg.get("model") == "hash" else cfg.get("backend", "onnx")
    if b not in IDENTITY:
        raise ValueError(f"unknown embedding backend {b!r}: use one of {sorted(BACKENDS)}")
    return b


def identity(cfg):
    b = backend_of(cfg)
    return dict(backend=b, **{k: cfg[k] for k in IDENTITY[b] if cfg.get(k) not in (None, "")})


def embedder(cfg, lang):
    """The embedder a configuration asks for. Every backend has the same interface:
    .encode(texts, is_query=False) -> float32 matrix with rows of length 1, plus .dim and .device."""
    b = backend_of(cfg)
    if b == "hash":
        return HashEmbedder(lang)
    key = json.dumps([identity(cfg)] + [cfg.get(k) for k in ("base_url", "api_key_env", "threads", "batch", "device")],
                     sort_keys=True)
    if key not in _LOADED:
        _LOADED[key] = BACKENDS[b](cfg)
    return _LOADED[key]


# ------------------------------------------------------------------ BM25
class BM25:
    """Okapi BM25 held as one sparse matrix (terms x chunks) of ready-made weights."""

    def __init__(self, vocab, matrix):
        self.vocab, self.matrix = vocab, matrix

    @classmethod
    def build(cls, docs, lang, k1=1.5, b=0.75):
        vocab, rows, cols, vals, dl = {}, [], [], [], []
        for j, d in enumerate(docs):
            tf = {}
            for w in tokens(d, lang):
                tf[w] = tf.get(w, 0) + 1
            dl.append(sum(tf.values()))
            for w, f in tf.items():
                rows.append(vocab.setdefault(w, len(vocab))); cols.append(j); vals.append(f)
        n, dl = len(docs), np.array(dl, dtype=np.float32)
        tfm = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(vocab), n))
        df = np.diff(tfm.indptr)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * dl / max(dl.mean(), 1e-9))
        coo = tfm.tocoo()
        w = idf[coo.row] * coo.data * (k1 + 1) / (coo.data + norm[coo.col])
        return cls(vocab, sparse.csr_matrix((w, (coo.row, coo.col)), shape=tfm.shape))

    def scores(self, query, lang):
        ids = [self.vocab[w] for w in set(tokens(query, lang)) if w in self.vocab]
        if not ids:
            return np.zeros(self.matrix.shape[1], dtype=np.float32)
        return np.asarray(self.matrix[ids].sum(axis=0)).ravel()

    def save(self, d):
        sparse.save_npz(os.path.join(d, "bm25.npz"), self.matrix)
        json.dump(self.vocab, open(os.path.join(d, "bm25_vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, d):
        return cls(json.load(open(os.path.join(d, "bm25_vocab.json"), encoding="utf-8")),
                   sparse.load_npz(os.path.join(d, "bm25.npz")).tocsr())


# ------------------------------------------------------------------ build
def load_chunks(out_dir, lang):
    p = os.path.join(out_dir, f"chunks_{lang}.enriched.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def build(out_dir, lang, model=None, index_dir=None):
    """out_dir holds chunks_<lang>.enriched.jsonl; the index goes to index_dir (default out_dir/index)."""
    cfg = config(out_dir)[lang]
    if model:
        cfg["model"] = model
    chunks = load_chunks(out_dir, lang)
    d = os.path.join(index_dir or os.path.join(out_dir, "index"), lang)
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    BM25.build([c["embed_text"] for c in chunks], lang).save(d)
    print(f"[{lang}] keyword index: {len(chunks)} chunks in {time.time() - t0:.0f}s", file=sys.stderr)
    # vectors: written in blocks, so an interrupted run resumes where it stopped
    dense = [i for i, c in enumerate(chunks) if c["kind"] in DENSE_KINDS]
    if not dense:
        raise ValueError(f"[{lang}] no chunk to embed in {out_dir}")
    emb = embedder(cfg, lang)
    device = getattr(emb, "device", "cpu")
    meta_p, vec_p = os.path.join(d, "meta.json"), os.path.join(d, "vectors.f16")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    ids = [chunks[i]["id"] for i in dense]
    # resume only if what is on disk was made by exactly this model and backend, for exactly these chunks
    fresh = not (meta.get("embedding") == identity(cfg) and meta.get("ids_n") == len(ids)
                 and meta.get("first_last") == [ids[0], ids[-1]] and os.path.exists(vec_p))
    done = 0 if fresh else meta.get("done", 0)
    spent = 0.0 if fresh else meta.get("seconds", 0.0)           # embedding time of earlier, interrupted runs
    print(f"[{lang}] embedding {len(ids) - done} chunks with {cfg['model']} on {device}", file=sys.stderr)
    mm = np.memmap(vec_p, dtype=np.float16, mode="w+" if fresh else "r+", shape=(len(ids), emb.dim))
    block, t0 = 512, time.time()
    for a in range(done, len(ids), block):
        b = min(a + block, len(ids))
        mm[a:b] = emb.encode([chunks[i]["embed_text"] for i in dense[a:b]])
        mm.flush()
        secs = spent + time.time() - t0
        # `embedding` is the vector space (questions are embedded the same way); device, seconds and
        # chunks_per_sec are the build report
        meta = dict(model=cfg["model"], embedding=identity(cfg), dim=emb.dim, ids_n=len(ids),
                    first_last=[ids[0], ids[-1]], done=b, device=device, seconds=round(secs, 1),
                    chunks_per_sec=round(b / max(secs, 1e-9), 2))
        with open(meta_p + ".tmp", "w") as f:                    # replaced in one step: a kill cannot leave half a file
            json.dump(meta, f)
        os.replace(meta_p + ".tmp", meta_p)
        rate = (b - done) / max(time.time() - t0, 1e-9)
        print(f"[{lang}] vectors {b}/{len(ids)}  {rate:.1f} chunks/s  about {(len(ids) - b) / max(rate, 1e-9) / 60:.0f} min left",
              file=sys.stderr)
    del mm
    json.dump(ids, open(os.path.join(d, "vector_ids.json"), "w"))
    print(f"[{lang}] done: model {cfg['model']} on {device}, {len(ids)} vectors of size {emb.dim}, "
          f"{meta.get('seconds', 0):.0f}s of embedding, {meta.get('chunks_per_sec', 0)} chunks/s", file=sys.stderr)


# ------------------------------------------------------------------ search
ART_Q = (re.compile(r"\bart(?:icle)?s?\.?\s*(\d+|1er)\s*(bis|ter|quater)?", re.I),
         re.compile(r"الماد\s*ة\s+(\d+|الأولى)\s*(مكرر)?"))


class Searcher:
    def __init__(self, out_dir, langs=("fr", "ar"), index_dir=None):
        self.out, self.cfg, self.L = out_dir, config(out_dir), {}
        self.index_dir = index_dir or os.path.join(out_dir, "index")
        for lang in langs:
            d = os.path.join(self.index_dir, lang)
            if not os.path.exists(os.path.join(d, "vector_ids.json")):   # written last: absent = not built, or build unfinished
                continue
            chunks = load_chunks(out_dir, lang)
            meta = json.load(open(os.path.join(d, "meta.json")))
            vid = json.load(open(os.path.join(d, "vector_ids.json")))
            pos = {c["id"]: i for i, c in enumerate(chunks)}
            by_key = {}
            for i, c in enumerate(chunks):
                by_key.setdefault(c["text_key"], []).append(i)
            self.L[lang] = dict(chunks=chunks, pos=pos, by_key=by_key, bm25=BM25.load(d), meta=meta,
                                vec=np.asarray(np.memmap(os.path.join(d, "vectors.f16"), dtype=np.float16, mode="r",
                                                         shape=(len(vid), meta["dim"])), dtype=np.float32),
                                vec_pos=np.array([pos[x] for x in vid]), emb=None,
                                weight=np.array([KIND_WEIGHT.get(c["kind"], 1.0) for c in chunks], dtype=np.float32))

    def get(self, chunk_id):
        """Open any passage ID (what the jury may ask for)."""
        for L in self.L.values():
            if chunk_id in L["pos"]:
                return L["chunks"][L["pos"][chunk_id]]
        return None

    def _emb(self, lang):
        L = self.L[lang]
        if L["emb"] is None:
            # Questions are embedded exactly as the index was (same model, same backend): the values
            # recorded at build time win over index_config.json, which may have been edited since.
            built = L["meta"].get("embedding") or {"backend": "hash" if L["meta"]["model"] == "hash" else "st",
                                                   "model": L["meta"]["model"]}
            cfg = dict(self.cfg.get(lang, {}))
            cfg.setdefault("model", L["meta"]["model"])
            if identity(cfg) != built:
                if built["backend"] != "hash":
                    print(f"[{lang}] index_config.json no longer matches the index in {self.index_dir}: questions "
                          f"use what the index was built with ({built}). Run `python pipeline.py embed` to rebuild.",
                          file=sys.stderr)
                drop = {k for keys in IDENTITY.values() for k in keys} | {"backend"}
                cfg = {k: v for k, v in cfg.items() if k not in drop}
                cfg["model"] = L["meta"]["model"]
            cfg.update(built)
            L["emb"] = embedder(cfg, lang)
        return L["emb"]

    def search(self, query, lang=None, k=8, kinds=None, as_of="2026-11-30", mode="hybrid", pool=60, expand=True):
        lang = lang or detect_lang(query)
        if lang not in self.L:
            raise RuntimeError(f"no '{lang}' index in {self.index_dir} (found: {sorted(self.L) or 'none'}). "
                               "Build it with:  python pipeline.py embed")
        L = self.L[lang]
        n = len(L["chunks"])
        allowed = np.ones(n, dtype=bool) if not kinds else np.array([c["kind"] in kinds for c in L["chunks"]])
        rrf = np.zeros(n, dtype=np.float32)
        why = {}

        def add(order, name):
            for rank, i in enumerate(order):
                rrf[i] += 1.0 / (RRF_K + rank + 1)
                why.setdefault(int(i), []).append(f"{name}#{rank + 1}")

        if mode in ("hybrid", "bm25"):
            s = L["bm25"].scores(query, lang) * allowed
            top = np.argsort(-s)[:pool]
            add([i for i in top if s[i] > 0], "keyword")
        if mode in ("hybrid", "dense"):
            q = self._emb(lang).encode([query], is_query=True)[0]
            s = L["vec"] @ q
            s[~allowed[L["vec_pos"]]] = -1
            add(L["vec_pos"][np.argsort(-s)[:pool]], "meaning")
        rrf *= L["weight"]
        # a text named in the question ("décret exécutif n° 21-423, article 49") is fetched directly
        refs = R.find_refs(R.key(query), lang)
        am = ART_Q[lang == "ar"].search(R.key(query))
        want_art = None
        if am:
            want_art = am.group(1).replace("الأولى", "1").replace("1er", "1") + ("bis" if am.group(2) in ("bis", "مكرر") else am.group(2) or "")
        for r in refs:
            for i in L["by_key"].get(r[2], []):
                c = L["chunks"][i]
                if not allowed[i]:
                    continue
                if want_art and R.norm_art(c.get("article")) == R.norm_art(want_art) and c["kind"] == "article":
                    rrf[i] += 1.0; why.setdefault(i, []).append("named text and article")
                elif c["kind"] in ("article", "annex_article", "body"):
                    rrf[i] += 0.02; why.setdefault(i, []).append("named text")
        # stable: equal scores (the parts of one named article) come out in reading order, the same every run
        order = [int(i) for i in np.argsort(-rrf, kind="stable")[:k] if rrf[i] > 0]
        hits = [self._hit(L, i, float(rrf[i]), why.get(i, []), as_of) for i in order]
        if expand:                                     # bring in the article that changed a retrieved one
            have = {h["id"] for h in hits}
            for h in list(hits):
                for ch in h["status"].get("changes", []):
                    ev = ch["evidence"].get(lang)
                    if ev and ev not in have and ev in L["pos"]:
                        have.add(ev)
                        e = self._hit(L, L["pos"][ev], 0.0, [f"{ch['action']} {h['id']}"], as_of)
                        hits.append(e)
        return hits

    def _hit(self, L, i, score, why, as_of):
        c = L["chunks"][i]
        st = {}
        if os.path.exists(os.path.join(self.out, "relations.jsonl")):
            st = R.get_legal_status(self.out, c["text_key"], c.get("article") if c["kind"] == "article" else None, as_of)
            st = {k: st[k] for k in ("status", "changes", "pending", "notes")}
        return dict(c, score=round(score, 4), why=why, status=st)


# ------------------------------------------------------------------ measure
def evaluate(out_dir, tests_path, k=10):
    """tests.jsonl, one per line: {"question": "...", "number": "21-423", "article": "49"}
    (article optional; "lang" optional). Reports how often the expected text/article
    is in the top k, for keywords alone, meaning alone, and both."""
    s = Searcher(out_dir)
    tests = [json.loads(l) for l in open(tests_path, encoding="utf-8") if l.strip()]
    res = {m: [0, 0] for m in ("bm25", "dense", "hybrid")}
    for t in tests:
        for m in res:
            hits = s.search(t["question"], lang=t.get("lang"), k=k, mode=m, expand=False)
            ok_text = any(h.get("text_number") == t["number"] for h in hits)
            ok_art = any(h.get("text_number") == t["number"] and
                         R.norm_art(h.get("article")) == R.norm_art(t.get("article")) for h in hits)
            res[m][0] += ok_text; res[m][1] += ok_art if t.get("article") else ok_text
    print(f"{len(tests)} questions, top {k}")
    for m, (a, b) in res.items():
        print(f"  {m:7s} right text {a}/{len(tests)}   right article {b}/{len(tests)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("out"); b.add_argument("--lang", required=True, choices=["fr", "ar"])
    b.add_argument("--model", help='override the model for this language ("hash" = no model, for a dry run)')
    s = sub.add_parser("search"); s.add_argument("out"); s.add_argument("query")
    s.add_argument("--lang"); s.add_argument("-k", type=int, default=8); s.add_argument("--mode", default="hybrid")
    e = sub.add_parser("eval"); e.add_argument("out"); e.add_argument("tests"); e.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out, a.lang, a.model)
    elif a.cmd == "eval":
        evaluate(a.out, a.tests, a.k)
    else:
        for h in Searcher(a.out).search(a.query, lang=a.lang, k=a.k, mode=a.mode):
            st = h["status"].get("status", "")
            print(f"{h['score']:.4f}  {h['id']}  [{h['kind']}] p.{h['pages'][0]}  {st}  ({', '.join(h['why'])})")
            print("        " + h["text"][:160].replace("\n", " "))


if __name__ == "__main__":
    main()
