import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
L = {e: json.load(open(f"results/{e}/pipelines.json")) | json.load(open(f"results/{e}/chunking.json")) for e in ("lsa", "neural")}
R = L["neural"]; P = R["pipelines"]; N = list(P)
INK, SEC, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = dict(zip(N, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.edgecolor": AX, "axes.labelcolor": SEC,
    "xtick.color": SEC, "ytick.color": SEC, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200, "figure.constrained_layout.use": True})
CM = LinearSegmentedColormap.from_list("b", ["#f3f8fe", "#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#0f4a96"])
def save(n): plt.savefig(f"results/figures/{n}.png", facecolor="white"); plt.close()

# 1 overall
fig, ax = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True)
for a, m, t in [(ax[0], "recall", "Evidence recall"), (ax[1], "complete", "Questions with all evidence found")]:
    v = [P[n][m] for n in N]; e = [P[n][m + "_ci"] for n in N]
    a.barh(N, v, height=.55, color=C["Naive"])
    a.errorbar(v, range(5), xerr=[[x - l[0] for x, l in zip(v, e)], [l[1] - x for x, l in zip(v, e)]], fmt="none", ecolor=INK, lw=1, capsize=3)
    for i, (x, l) in enumerate(zip(v, e)): a.text(l[1] + .02, i, f"{x:.2f}", va="center", color=INK)
    a.set(title=t, xlim=(0, 1)); a.grid(axis="x", color=GRID); a.tick_params(length=0)
ax[0].invert_yaxis(); save("fig_overall")

# 2 and 6 heatmaps
def heat(name, rows, cols, val, xlabel, size):
    fig, a = plt.subplots(figsize=size)
    a.imshow(val, cmap=CM, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(val):
        for j, v in enumerate(r): a.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > .62 else INK)
    a.set_xticks(range(len(cols)), cols); a.set_yticks(range(len(rows)), rows); a.set_xlabel(xlabel)
    a.set_xticks([x - .5 for x in range(1, len(cols))], minor=True); a.set_yticks([x - .5 for x in range(1, len(rows))], minor=True)
    a.grid(which="minor", color="white", lw=2); a.tick_params(which="both", length=0); a.spines[:].set_visible(False); save(name)
K = list(P["Naive"]["by_kind"])
heat("fig_by_type", N, [k.capitalize() for k in K], [[P[n]["by_kind"][k]["recall"] for k in K] for n in N], "Question type (12 questions each)", (7.4, 2.9))
S = R["sweep"]; sz = ["40", "80", "120", "240", "400"]
heat("fig_chunk_size", list(S), sz, [[S[s][z] for z in sz] for s in S], "Maximum chunk size (tokens)", (7.4, 2.9))

# 3 budget
fig, a = plt.subplots(figsize=(7.4, 3.3)); B = ["100", "200", "400", "800", "1600"]
for n in N: a.plot(range(5), [R["budget"][n][b] for b in B], color=C[n], lw=2, marker="o", ms=6, mec="white", mew=1, label=n)
a.set_xticks(range(5), B); a.set(ylim=(0, 1), xlabel="Context budget (tokens, doubling each step)", ylabel="Evidence recall")
a.grid(axis="y", color=GRID); a.tick_params(length=0); a.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.16)); save("fig_budget")

# 4 cost
fig, ax = plt.subplots(1, 2, figsize=(8, 2.7), sharey=True)
v = [P[n]["latency_ms"] for n in N]; ax[0].scatter(v, N, s=70, color=C["Naive"], zorder=3); ax[0].set_xscale("log"); ax[0].set_xlim(1, 200)
for i, x in enumerate(v): ax[0].text(x * 1.35, i, f"{x:.1f} ms", va="center")
ax[0].set_title("Median retrieval time (log scale)"); ax[0].grid(axis="x", color=GRID)
v = [P[n]["calls"] for n in N]; ax[1].barh(N, v, height=.55, color=C["Naive"]); ax[1].set_xlim(0, 3)
for i, x in enumerate(v): ax[1].text(x + .05, i, f"{x:.1f}", va="center")
ax[1].set_title("Tool or search calls per question"); ax[1].grid(axis="x", color=GRID)
for a in ax: a.tick_params(which="both", length=0)
ax[0].invert_yaxis(); save("fig_cost")

# 5 chunking
H = R["chunking"]; n5 = list(H); fig, a = plt.subplots(figsize=(7.4, 3.6))
for off, m, c, l in [(-.2, "dense_recall", "#257de0", "Vector search only"), (.2, "recall", "#f47230", "Hybrid: vector + keyword")]:
    a.barh([i + off for i in range(5)], [H[n][m] for n in n5], height=.36, color=c, label=l)
    for i, n in enumerate(n5): a.text(H[n][m] + .01, i + off, f"{H[n][m]:.2f}", va="center")
a.set_yticks(range(5), n5); a.invert_yaxis(); a.set(xlim=(0, 1), xlabel="Evidence recall, 120-token chunks, 400-token budget"); a.grid(axis="x", color=GRID); a.tick_params(length=0)
a.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.4, 1.14)); save("fig_chunking")

# embedding comparison
fig, ax = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
for a, get, t in [(ax[0], lambda q: q["recall"], "All 60 questions"), (ax[1], lambda q: q["by_kind"]["paraphrase"]["recall"], "12 paraphrased questions")]:
    for off, e, c, l in [(-.2, "lsa", "#257de0", "Classical (LSA)"), (.2, "neural", "#f47230", "Neural (MiniLM)")]:
        v = [get(L[e]["pipelines"][n]) for n in N]
        a.barh([i + off for i in range(5)], v, height=.36, color=c, label=l)
        for i, x in enumerate(v): a.text(x + .015, i + off, f"{x:.2f}", va="center", fontsize=9)
    a.set(title=t, xlim=(0, 1.08), xlabel="Evidence recall"); a.grid(axis="x", color=GRID); a.tick_params(length=0)
ax[0].set_yticks(range(5), N); ax[0].invert_yaxis()
fig.legend(*ax[0].get_legend_handles_labels(), ncol=2, frameon=False, loc="outside upper center"); save("fig_embeddings")

# 7 chunk boundaries
Dm = json.load(open("results/chunk_demo.json")); fig, a = plt.subplots(figsize=(7.8, 3.1))
for i, (n, sp) in enumerate(Dm["spans"].items()):
    for j, (s, e) in enumerate(sp):
        o = (.13 if j % 2 else -.13) if "overlap" in n else 0
        a.barh(i + o, e - s, left=s, height=.24 if o else .5, color=["#9dc8f7", "#2370cd"][j % 2], edgecolor="white", lw=1.5)
for x, h in Dm["heads"]:
    a.axvline(x, color=INK, lw=1, ls=(0, (3, 3))); a.text(x + 1, -.62, h.split(":")[0], fontsize=9, color=INK)
a.set_yticks(range(5), Dm["spans"]); a.set(ylim=(4.5, -.95), xlim=(0, Dm["total"]), xlabel="Token position in platform-datastores.md (dashed lines are headings)"); a.tick_params(length=0); save("fig_boundaries")

# diagrams
def flow(name, lanes, w, h):
    fig, a = plt.subplots(figsize=(w, h)); a.axis("off"); n = max(len(l[1]) for l in lanes); lab = 1.0 if lanes[0][0] else 0
    a.set(xlim=(0, n + lab), ylim=(len(lanes) - .5 + .02, -.5))
    for y, (title, boxes) in enumerate(lanes):
        if title: a.text(0, y, title, va="center", weight="bold", fontsize=10)
        for x, b in enumerate(boxes):
            hot = b.startswith("*"); x0 = lab + x + .04
            a.add_patch(FancyBboxPatch((x0, y - .33), .76, .66, boxstyle="round,pad=0,rounding_size=.05", fc="#cce3fd" if hot else "#f5f5f5", ec="#2370cd" if hot else AX, lw=1))
            a.text(x0 + .38, y, b.lstrip("*"), ha="center", va="center", fontsize=8.5)
            if x < len(boxes) - 1: a.annotate("", (x0 + .99, y), (x0 + .77, y), arrowprops=dict(arrowstyle="->", color=SEC, lw=1.2))
    save(name)
flow("dia_basics", [("Prepare", ["Documents", "Split into\nchunks", "Embed\neach chunk", "Store in\nan index"]),
                    ("Answer", ["Question", "Search\nthe index", "Pack best\nchunks", "Model writes\nthe answer"])], 7.6, 2.0)
flow("dia_types", [("Naive", ["Fixed-size\nchunks", "Vector\nsearch", "Top chunks", "Context"]),
                   ("Semantic", ["*Topic-shift\nchunks", "*Vector +\nkeyword", "*Re-rank for\nvariety", "Context"]),
                   ("Graph", ["Section\nchunks", "*Entity\ngraph", "*Walk from\nnamed entities", "Context"]),
                   ("Code", ["*Syntax-tree\nchunks", "*Identifier-aware\nhybrid search", "*Boost named\nsymbols", "Context"]),
                   ("Agentic", ["*Choose\na tool", "Search", "*Find new names,\nsearch again", "Context"])], 7.8, 4.5)
