"""The five RAG retrievers. Each returns chunks in ranked order; the evaluator packs them into the same budget."""
import re
import numpy as np
from .core import *

TOP = 50


class Base:
    def __init__(self, docs, emb, code_emb, size=120):
        self.docs, self.calls, self.size = docs, 0, size
        self.build(emb, code_emb)

    def text(self, c):
        return (c.header + "\n" if c.header else "") + self.docs[c.doc][c.start:c.end]

    def index(self, chunks, emb, code=False):
        self.chunks, self.emb = chunks, emb
        t = [self.text(c) for c in chunks]
        self.Z, self.bm = emb.encode(t), BM25(t, code)

    def dense(self, q):
        self.calls += 1
        return self.Z @ self.emb.encode([q])[0]

    def hybrid(self, q):
        d, b = self.dense(q), self.bm.scores(q)
        return rrf([np.argsort(-d)[:TOP].tolist(), [i for i in np.argsort(-b)[:TOP].tolist() if b[i] > 0]])

    def search(self, q):
        return [self.chunks[i] for i in self.rank(q)]


class NaiveRAG(Base):
    """Fixed-size chunks, one vector search, no refinement."""
    def build(self, emb, _):
        self.index([c for d, t in self.docs.items() for c in fixed(d, t, self.size)], emb)

    def rank(self, q):
        return np.argsort(-self.dense(q))[:TOP].tolist()


class SemanticRAG(Base):
    """Chunks cut at topic shifts, vector + BM25 fusion, then MMR re-ranking for variety."""
    def build(self, emb, _):
        self.index([c for d, t in self.docs.items() for c in semantic(d, t, emb, self.size)], emb)

    def rank(self, q, lam=0.8):
        cand = self.hybrid(q)
        rel = {i: 1 / (1 + p / 10) for p, i in enumerate(cand)}
        out, pool = [], cand[:25]
        while pool:
            best = max(pool, key=lambda i: lam * rel[i] - (1 - lam) * max((float(self.Z[i] @ self.Z[j]) for j in out), default=0))
            out.append(best); pool.remove(best)
        return out + cand[25:]


class GraphRAG(Base):
    """Entity-chunk graph with personalised PageRank started from the question's entities and best chunks."""
    def build(self, emb, _):
        self.index([c for d, t in self.docs.items() for c in structure(d, t, self.size)], emb)
        names, defs = set(), set()
        for d, t in self.docs.items():
            if d.endswith(".md"):                       # capitalised names seen in mid-sentence
                names |= set(re.findall(r"(?<=[a-z,] )((?:[A-Z][a-z]+)(?: [A-Z][a-z]+)*)", t))
            else:                                       # functions and classes defined in code
                defs |= {n for n in re.findall(r"(?:def|class) (\w+)", t) if len(n) > 3 and not n.startswith("__")}
        self.entities = sorted(names) + sorted(defs)
        self.pat = {e: re.compile(r"\b" + re.escape(e) + r"\b") for e in self.entities}
        n, m = len(self.chunks), len(self.entities)
        A = np.zeros((n, m), np.float32)
        text = [self.text(c) for c in self.chunks]
        for j, e in enumerate(self.entities):
            for i, t in enumerate(text):
                if e in t and self.pat[e].search(t): A[i, j] = 1
        df = A.sum(0)
        A *= np.log(1 + n / np.maximum(df, 1))          # rare entities carry more weight
        self.edges = int((A > 0).sum())
        W = np.block([[np.zeros((n, n), np.float32), A], [A.T, np.zeros((m, m), np.float32)]])
        self.P = W / np.maximum(W.sum(0, keepdims=True), 1e-9)
        self.n = n

    def find_entities(self, q):
        return [j for j, e in enumerate(self.entities) if e in q and self.pat[e].search(q)]

    def rank(self, q, alpha=0.5, seeds=5):
        p = np.zeros(len(self.P), np.float32)
        for pos, i in enumerate(self.hybrid(q)[:seeds]):
            p[i] += 1 / (1 + pos)
        p /= max(p.sum(), 1e-9)
        ent = self.find_entities(q)
        for j in ent:
            p[self.n + j] += 1 / len(ent)
        p /= p.sum()
        x = p.copy()
        for _ in range(12):
            x = (1 - alpha) * (self.P @ x) + alpha * p
        return np.argsort(-x[:self.n])[:TOP].tolist()


class CodeRAG(Base):
    """Syntax-tree chunks, symbol headers, identifier-aware tokens and a boost for symbols named in the question."""
    def build(self, _, code_emb):
        self.index([c for d, t in self.docs.items() for c in structure(d, t, self.size)], code_emb, code=True)

    def rank(self, q):
        cand = self.hybrid(q)
        idents = {w.lower() for w in re.findall(r"\w+", q)} - STOP
        def boost(i):
            c = self.chunks[i]
            if not c.doc.endswith(".py"): return 0
            sym = c.header.split()[1].lower() if c.header else ""
            return len(idents & set(sym.split(".")))
        return rrf([cand, sorted(cand, key=lambda i: -boost(i))]) if any(boost(i) for i in cand) else cand


class AgenticRAG(Base):
    """Rule-based agent: route to a tool, search, look for new names in the evidence, search again (max 3 rounds)."""
    CODE = re.compile(r"\w+_\w+|\w+\.\w+\(?|\b(function|method|class|module|python|json|raise|decoder|encoder|scheduler|code)\b", re.I)

    def __init__(self, *a, tools=None, **k):
        self.tools = tools
        super().__init__(*a, **k)

    def build(self, *_):
        t = self.tools or {}
        self.code = t.get("code") or CodeRAG(self.docs, *_)
        self.sem = t.get("semantic") or SemanticRAG(self.docs, *_)
        self.graph = t.get("graph") or GraphRAG(self.docs, *_)
        self.chunks = []

    def search(self, q):
        if self.CODE.search(q):
            self.calls += 1
            return self.code.search(q)
        g = self.graph
        first = [self.sem.search(q)[:TOP], g.search(q)[:TOP]]
        self.calls += 2
        lists, weights = first, [1.0, 1.0]
        known, frontier = set(g.find_entities(q)), first[0][:2] + first[1][:2]
        for hop in range(2):
            new = []
            for c in frontier:
                for a, b in sentences(self.docs[c.doc][c.start:c.end]):
                    ent = set(g.find_entities(self.docs[c.doc][c.start + a:c.start + b]))
                    if ent & known: new += [e for e in ent - known if e not in new]
            if not new: break
            frontier = []
            for e in new[:3]:                            # follow-up query: new name + the original question
                r = g.search(g.entities[e] + " " + q)
                self.calls += 1
                lists.append(r); weights.append(0.5 / (hop + 1)); frontier += r[:1]
            known |= set(new)
        return rrf(lists, weights)
