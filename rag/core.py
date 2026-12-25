"""Shared parts: corpus, tokens, embeddings, BM25, chunkers and context packing."""
import ast, pathlib, re
from dataclasses import dataclass
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKEN = re.compile(r"\w+|[^\w\s]")
STOP = set("a an the of to in on at is are was were be been by for and or it its this that these those with as from "
           "does do did how what which who when where why if we i you they he she his her their there into can may".split())


def load_corpus():
    docs = {p.name: p.read_text(encoding="utf8") for p in sorted((ROOT / "corpus/docs").glob("*.md"))}
    docs |= {p.name: p.read_text(encoding="utf8") for p in sorted((ROOT / "corpus/code").glob("*.py"))}
    return docs


def ntok(s):
    return len(TOKEN.findall(s))


def stem(w):
    for suf in ("ings", "ing", "ies", "ied", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def words(s, code=False):
    """Plain words, or (code=True) identifiers plus their snake_case / camelCase parts."""
    out = []
    for w in re.findall(r"\w+", s):
        out.append(stem(w.lower()))
        if code:
            parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", w)
            if len(parts) > 1:
                out += [stem(p.lower()) for p in parts]
    return [w for w in out if w not in STOP]


@dataclass(frozen=True)
class Chunk:
    doc: str
    start: int
    end: int
    header: str = ""      # extra text used for indexing only, never counted as evidence


# ---------- embeddings: latent semantic analysis (TF-IDF + SVD), fitted once on paragraphs ----------
class LSA:
    def __init__(self, texts, dim=128, code=False):
        self.code = code
        toks = [words(t, code) for t in texts]
        self.vocab = {w: i for i, w in enumerate(sorted({w for t in toks for w in t}))}
        df = np.zeros(len(self.vocab))
        for t in toks:
            for w in set(t):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1
        X = self._tfidf(toks)
        # eigen-decomposition of the smaller Gram matrix gives the same right singular vectors
        vals, U = np.linalg.eigh(X @ X.T)
        top = np.argsort(vals)[::-1][:dim]
        self.V = (X.T @ U[:, top]) / np.sqrt(np.maximum(vals[top], 1e-9))
        self.V = self.V.astype(np.float32)

    def _tfidf(self, toks):
        X = np.zeros((len(toks), len(self.vocab)), dtype=np.float32)
        for r, t in enumerate(toks):
            for w in t:
                j = self.vocab.get(w)
                if j is not None:
                    X[r, j] += 1
        X = np.where(X > 0, 1 + np.log(np.maximum(X, 1)), 0) * self.idf
        return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)).astype(np.float32)

    def encode(self, texts):
        Z = self._tfidf([words(t, self.code) for t in texts]) @ self.V
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)


class BM25:
    def __init__(self, texts, code=False, k1=1.5, b=0.75):
        self.code, self.n = code, len(texts)
        toks = [words(t, code) for t in texts]
        L = np.array([len(t) for t in toks], float)
        norm = k1 * (1 - b + b * L / L.mean())
        post = {}
        for i, t in enumerate(toks):
            for w in t:
                post.setdefault(w, {}).setdefault(i, 0)
                post[w][i] += 1
        self.post = {}
        for w, d in post.items():
            ids = np.fromiter(d, int); tf = np.fromiter(d.values(), float)
            idf = np.log(1 + (self.n - len(ids) + .5) / (len(ids) + .5))
            self.post[w] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def scores(self, q):
        s = np.zeros(self.n)
        for w in set(words(q, self.code)):
            if w in self.post:
                ids, v = self.post[w]
                s[ids] += v
        return s


def rrf(rankings, weights=None, k=60):
    """Reciprocal rank fusion of several ranked id lists."""
    s = {}
    for r, w in zip(rankings, weights or [1] * len(rankings)):
        for pos, i in enumerate(r):
            s[i] = s.get(i, 0) + w / (k + pos + 1)
    return sorted(s, key=s.get, reverse=True)


# ---------- chunkers: every one returns character spans into the original file ----------
def _spans(text):
    return [m.span() for m in TOKEN.finditer(text)]


def fixed(doc, text, size=120, overlap=0):
    t, out, step = _spans(text), [], size - overlap
    for i in range(0, len(t), step):
        w = t[i:i + size]
        out.append(Chunk(doc, w[0][0], w[-1][1]))
        if i + size >= len(t):
            break
    return out


def _merge(doc, text, spans, size):
    """Greedily join neighbouring spans while they fit the size."""
    out, cur = [], None
    for s, e in spans:
        if cur and ntok(text[cur[0]:e]) <= size:
            cur = (cur[0], e)
        else:
            if cur: out.append(Chunk(doc, *cur))
            cur = (s, e)
    if cur: out.append(Chunk(doc, *cur))
    return out


def _split(text, s, e, size, seps=("\n## ", "\n\n", "\n", ". ", " ")):
    if ntok(text[s:e]) <= size or not seps:
        return [(s, e)] if text[s:e].strip() else []
    out, pos = [], s
    while pos < e:
        cut = text.find(seps[0], pos + 1, e)
        cut = e if cut < 0 else cut + (1 if seps[0] == ". " else 0)
        out += _split(text, pos, cut, size, seps[1:])
        pos = cut
    return out


def recursive(doc, text, size=120):
    return _merge(doc, text, _split(text, 0, len(text), size), size)


def sentences(text):
    out, pos = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])|\n\s*\n|\n(?=#)", text):
        if text[pos:m.start()].strip(): out.append((pos, m.start()))
        pos = m.end()
    if text[pos:].strip(): out.append((pos, len(text)))
    return out


def semantic(doc, text, emb, size=120, pct=30):
    """Cut where the similarity of neighbouring sentences falls into the lowest pct percent."""
    s = [x for a, b in sentences(text) for x in _split(text, a, b, size)]
    if len(s) < 3:
        return _merge(doc, text, s, size)
    Z = emb.encode([text[a:b] for a, b in s])
    sim = (Z[:-1] * Z[1:]).sum(1)
    cut = np.percentile(sim, pct)
    out, group = [], [s[0]]
    for i in range(1, len(s)):
        if sim[i - 1] <= cut:
            out += _merge(doc, text, group, size); group = []
        group.append(s[i])
    return out + _merge(doc, text, group, size)


def structure(doc, text, size=120):
    """Markdown: one chunk per heading section. Python: one chunk per function or class header (AST)."""
    if doc.endswith(".md"):
        title = text.splitlines()[0].lstrip("# ")
        cuts = [0] + [m.start() + 1 for m in re.finditer(r"\n## ", text)] + [len(text)]
        out = []
        for s, e in zip(cuts, cuts[1:]):
            head = text[s:e].splitlines()[0].lstrip("# ")
            out += [Chunk(doc, a, b, f"{title} / {head}") for a, b in
                    [(c.start, c.end) for c in _merge(doc, text, _split(text, s, e, size), size)]]
        return out
    lines = np.cumsum([0] + [len(l) for l in text.splitlines(True)])
    out, taken = [], []

    def add(s, e, header):
        out.extend(Chunk(doc, c.start, c.end, header) for c in _merge(doc, text, _split(text, s, e, size), size))

    def visit(node, path):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                s, e = int(lines[n.lineno - 1]), int(lines[n.end_lineno])
                name = ".".join(path + [n.name])
                inner = [m for m in ast.walk(n) if m is not n and isinstance(m, (ast.FunctionDef, ast.ClassDef))]
                summary = (ast.get_docstring(n) or "").split("\n")[0]
                if inner:
                    first = int(lines[min(m.lineno for m in inner) - 1])
                    add(s, first, f"{doc} {name} {summary}")
                    visit(n, path + [n.name])
                else:
                    add(s, e, f"{doc} {name} {summary}")
                if not path: taken.append((s, e))
            else:
                visit(n, path)
    visit(ast.parse(text), [])
    pos = 0
    for s, e in sorted(taken) + [(len(text), len(text))]:
        if text[pos:s].strip(): add(pos, s, f"{doc} module level")
        pos = max(pos, e)
    return out


def pack(ranked, docs, budget):
    """Fill the context in rank order up to a token budget; trim the last chunk. Text already present is free."""
    used, out, seen = 0, [], {}
    for c in ranked:
        have = seen.setdefault(c.doc, set())
        spans = [m.span() for m in TOKEN.finditer(docs[c.doc], c.start, c.end)]
        new = [s for s in spans if s[0] not in have]
        if not new: continue
        new = new[:budget - used]
        have.update(s[0] for s in new)
        used += len(new)
        out.append((c.doc, [s for s in new]))
        if used >= budget: break
    return out, used
