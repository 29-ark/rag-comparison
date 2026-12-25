"""Paired differences between pipelines and the questions nobody answered. Usage: python analyse.py {lsa|neural}"""
import csv, json, itertools, sys
import numpy as np
D = "results/" + sys.argv[1]
R = list(csv.DictReader(open(D + "/per_question.csv", encoding="utf8")))
P = ["Naive", "Semantic", "Graph", "Code", "Agentic"]
rec = {p: np.array([float(r["recall"]) for r in R if r["pipeline"] == p]) for p in P}
qs = [(r["kind"], r["question"]) for r in R if r["pipeline"] == "Naive"]
g = np.random.default_rng(7); idx = g.integers(0, 60, (4000, 60))
pairs = {}
for a, b in itertools.combinations(P, 2):
    d = rec[b] - rec[a]; c = d[idx].mean(1)
    pairs[f"{b} - {a}"] = [float(d.mean()), float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
none = [q for i, q in enumerate(qs) if all(rec[p][i] == 0 for p in P)]
json.dump(dict(pairs=pairs, unanswered=none), open(D + "/analysis.json", "w"), indent=1)
if __name__ == "__main__":
    for k, v in pairs.items(): print(k, np.round(v, 2))
    print(*none, sep="\n")
    print("-- varied")
    for i, q in enumerate(qs):
        v = [round(rec[p][i], 2) for p in P]
        if q[0] in ("multi-hop", "global", "code") and len(set(v)) > 1: print(q, v)
