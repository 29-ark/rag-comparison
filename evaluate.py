"""Usage: python evaluate.py {lsa|neural} {pipelines|chunking|pairs}
("pairs" repeats the 120-token chunking test only and saves paired differences)
Writes results/<embedding>/<part>.json, and per_question.csv for the pipelines part."""
import csv, json, pathlib, sys, time
import numpy as np
from questions import Q
from rag import core
from rag.core import *
from rag.pipelines import *

EMB, PART = sys.argv[1], sys.argv[2]
assert EMB in ("lsa", "neural") and PART in ("pipelines", "chunking", "pairs")
OUT = pathlib.Path("results") / EMB; OUT.mkdir(parents=True, exist_ok=True)
BUDGET, SEED = 400, 7
docs = load_corpus()


def locate(f, quote):
    f, _, qual = f.partition("::")
    t, lo, hi = docs[f], 0, len(docs[f])
    if qual:
        node = ast.parse(t)
        for name in qual.split("."):
            node = next(n for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        L = t.splitlines(True)
        lo, hi = len("".join(L[:node.lineno - 1])), len("".join(L[:node.end_lineno]))
    i = t.find(quote, lo, hi)
    assert i >= 0, (f, qual, quote)
    if not qual and f.endswith(".md"): assert t.count(quote) == 1, (f, quote)
    return f, i, i + len(quote)


items = [(k, q, [locate(*e) for e in ev]) for k, qs in Q.items() for q, ev in qs]
gold_tok = [[(f, {m.start() for m in TOKEN.finditer(docs[f], s, e)}) for f, s, e in ev] for _, _, ev in items]


def score(ranked, gold, budget=BUDGET):
    ctx, used = pack(ranked, docs, budget)
    have = {}
    for d, s in ctx: have.setdefault(d, set()).update(x[0] for x in s)
    found = [len(g & have.get(f, set())) / len(g) >= 0.8 for f, g in gold]
    hit = sum(len(g & have.get(f, set())) for f, g in gold)
    rr = next((1 / (r + 1) for r, c in enumerate(ranked) if any(
        c.doc == f and sum(c.start <= t < c.end for t in g) >= 0.8 * len(g) for f, g in gold)), 0)
    return dict(recall=float(np.mean(found)), complete=float(all(found)), precision=hit / max(used, 1), mrr=rr, tokens=used)


def run(search, budget=BUDGET):
    return [score(search(q), g, budget) for (_, q, _), g in zip(items, gold_tok)]


def ci(x, n=4000):
    r = np.random.default_rng(SEED)
    b = np.asarray(x)[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


t0 = time.perf_counter()
base = [t[a:b] for d, t in docs.items() for a, b in core._split(t, 0, len(t), 120)]
if EMB == "lsa":
    emb, code_emb = LSA(base), LSA(base, code=True)
else:
    from rag.neural import MiniLM
    emb = code_emb = MiniLM()
fit_s = time.perf_counter() - t0

if PART == "pipelines":
    # ---- experiment 1: five pipelines ----
    pipes, build = {}, {}
    for name, cls in [("Naive", NaiveRAG), ("Semantic", SemanticRAG), ("Graph", GraphRAG), ("Code", CodeRAG)]:
        t = time.perf_counter(); pipes[name] = cls(docs, emb, code_emb); build[name] = time.perf_counter() - t
    t = time.perf_counter()
    pipes["Agentic"] = AgenticRAG(docs, emb, code_emb, tools={"code": pipes["Code"], "semantic": pipes["Semantic"], "graph": pipes["Graph"]})
    build["Agentic"] = build["Semantic"] + build["Graph"] + build["Code"]

    out, rows = {}, []
    kinds = list(Q)
    for name, p in pipes.items():
        p.calls = 0
        res = run(p.search)
        calls = p.calls / len(items)
        lat = []
        for _, q, _ in items:
            ts = []
            for _ in range(5):
                t = time.perf_counter(); p.search(q); ts.append(time.perf_counter() - t)
            lat.append(np.median(ts) * 1000)
        out[name] = {m: float(np.mean([r[m] for r in res])) for m in res[0]}
        out[name] |= dict(recall_ci=ci([r["recall"] for r in res]), complete_ci=ci([r["complete"] for r in res]),
                          latency_ms=float(np.median(lat)), latency_p95=float(np.percentile(lat, 95)),
                          calls=calls, build_s=build[name], chunks=len(p.chunks) or None,
                          by_kind={k: {m: float(np.mean([r[m] for r, it in zip(res, items) if it[0] == k])) for m in res[0]} for k in kinds})
        rows += [dict(pipeline=name, kind=it[0], question=it[1], **{m: round(v, 4) for m, v in r.items()}) for r, it in zip(res, items)]
    budget_curve = {n: {b: float(np.mean([r["recall"] for r in run(p.search, b)])) for b in (100, 200, 400, 800, 1600)} for n, p in pipes.items()}

    meta = dict(questions=len(items), evidence=sum(map(len, gold_tok)), budget=BUDGET, text_docs=sum(d.endswith(".md") for d in docs),
                code_files=sum(d.endswith(".py") for d in docs), text_tokens=sum(ntok(t) for d, t in docs.items() if d.endswith(".md")),
                code_tokens=sum(ntok(t) for d, t in docs.items() if d.endswith(".py")), fit_s=fit_s,
                entities=len(pipes["Graph"].entities), edges=pipes["Graph"].edges,
                routed_code={k: sum(bool(AgenticRAG.CODE.search(q)) for kk, q, _ in items if kk == k) for k in kinds})
    json.dump(dict(meta=meta, pipelines=out, budget=budget_curve), open(OUT / "pipelines.json", "w"), indent=1)
    with open(OUT / "per_question.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, rows[0]); w.writeheader(); w.writerows(rows)
    print(json.dumps(meta))
    for n, o in out.items():
        print(f"{n:9}", {k: round(v, 3) for k, v in o.items() if isinstance(v, float)}, {k: round(v["recall"], 2) for k, v in o["by_kind"].items()})
    print(budget_curve)

if PART in ("chunking", "pairs"):
    # ---- experiment 2: chunking strategies, retriever held constant ----
    class Probe(Base):
        def __init__(self, chunks): self.docs, self.calls = docs, 0; self.index(chunks, emb)
        def build(self, *_): pass
        def rank(self, q): return self.hybrid(q)
        def rank_dense(self, q): return [self.chunks[i] for i in np.argsort(-self.dense(q))[:TOP]]

    strat = {
        "Fixed size": lambda d, t, s: fixed(d, t, s),
        "Fixed + 25% overlap": lambda d, t, s: fixed(d, t, s, s // 4),
        "Recursive": lambda d, t, s: recursive(d, t, s),
        "Semantic": lambda d, t, s: semantic(d, t, emb, s),
        "Structure / syntax tree": lambda d, t, s: structure(d, t, s),
    }
    chunking, sweep, kept = {}, {}, {}
    is_code = np.array([it[0] == "code" for it in items])
    for n, f in strat.items():
        sweep[n] = {}
        for s in ((120,) if PART == "pairs" else (40, 80, 120, 240, 400)):
            ch = [c for d, t in docs.items() for c in f(d, t, s)]
            p = Probe(ch)
            h = run(p.search); r = np.array([x["recall"] for x in h])
            sweep[n][s] = float(r.mean())
            if s == 120:
                kept[n] = r
                dn = np.array([x["recall"] for x in run(p.rank_dense)])
                cut = sum(not any(c.doc == d and c.start <= min(g) and max(g) < c.end for c in ch) for gs in gold_tok for d, g in gs)
                chunking[n] = dict(chunks=len(ch), mean_tokens=float(np.mean([ntok(docs[c.doc][c.start:c.end]) for c in ch])),
                                   recall=float(r.mean()), recall_ci=ci(r), dense_recall=float(dn.mean()),
                                   text=float(r[~is_code].mean()), code=float(r[is_code].mean()),
                                   precision=float(np.mean([x["precision"] for x in h])), mrr=float(np.mean([x["mrr"] for x in h])),
                                   split_evidence=cut / sum(map(len, gold_tok)))

    pairs = {n: [float((v - kept["Fixed size"]).mean()), *ci(v - kept["Fixed size"])] for n, v in kept.items() if n != "Fixed size"}
    json.dump(pairs, open(OUT / "chunk_pairs.json", "w"), indent=1)
    print("vs fixed size:", pairs)
    if PART == "chunking":
        json.dump(dict(chunking=chunking, sweep=sweep), open(OUT / "chunking.json", "w"), indent=1)
    for n, o in chunking.items(): print(n, {k: np.round(v, 3).tolist() for k, v in o.items()}, sweep[n])
print(f"total {time.perf_counter() - t0:.0f}s")
