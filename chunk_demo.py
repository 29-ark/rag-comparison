"""Real chunk boundaries of every strategy on one document, for the illustration in the report."""
import json
from rag import core
from rag.core import *
docs = load_corpus(); d = "platform-datastores.md"; t = docs[d]
from rag.neural import MiniLM
emb = MiniLM()
pos = [m.start() for m in TOKEN.finditer(t)]
tok = lambda c: [sum(p < c.start for p in pos), sum(p < c.end for p in pos)]
S = 60
r = {"Fixed size": fixed(d, t, S), "Fixed + 25% overlap": fixed(d, t, S, S // 4), "Recursive": recursive(d, t, S),
     "Semantic": semantic(d, t, emb, S), "Structure": structure(d, t, S)}
heads = [[sum(p < m.start() for p in pos), m.group(1)] for m in re.finditer(r"^#+ (.+)$", t, re.M)]
json.dump(dict(total=len(pos), heads=heads, size=S, spans={k: [tok(c) for c in v] for k, v in r.items()}), open("results/chunk_demo.json", "w"))
