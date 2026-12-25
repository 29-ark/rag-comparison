import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle as PS
from reportlab.lib.utils import ImageReader
from reportlab.platypus import *
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
for n, f in [("B", "segoeui"), ("BB", "segoeuib"), ("BI", "segoeuii")]: pdfmetrics.registerFont(TTFont(n, f"C:/Windows/Fonts/{f}.ttf"))
pdfmetrics.registerFontFamily("B", normal="B", bold="BB", italic="BI", boldItalic="BB")
rd = lambda e, n: json.load(open(f"results/{e}/{n}.json"))
R = rd("neural", "pipelines") | rd("neural", "chunking"); A = rd("neural", "analysis"); CP = rd("neural", "chunk_pairs")
OLD = rd("lsa", "pipelines") | rd("lsa", "chunking"); OP = OLD["pipelines"]; OH = OLD["chunking"]; OA = rd("lsa", "analysis"); M = R["meta"]; P = R["pipelines"]; H = R["chunking"]
W = A4[0] - 4 * cm; INK = colors.HexColor("#191919"); BLUE = colors.HexColor("#1b64be"); GR = colors.HexColor("#666666")
b = PS("b", fontName="B", fontSize=10.5, leading=15, textColor=INK, spaceAfter=7)
h1 = PS("h1", parent=b, fontName="BB", fontSize=17, leading=22, spaceBefore=14, spaceAfter=7, keepWithNext=1)
h2 = PS("h2", parent=b, fontName="BB", fontSize=12.5, leading=17, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = PS("cap", parent=b, fontSize=9, leading=12, textColor=GR, spaceAfter=11)
cell = PS("cell", parent=b, fontSize=9, leading=12, spaceAfter=0); hd = PS("hd", parent=cell, fontName="BB")
S = []; fig_n = [0]; tab_n = [0]
def p(t): S.append(Paragraph(t, b))
def H1(t): S.append(Paragraph(t, h1))
def H2(t): S.append(Paragraph(t, h2))
def ul(*xs): S.append(ListFlowable([ListItem(Paragraph(x, b), leftIndent=14) for x in xs], bulletType="bullet", bulletFontSize=8, leftIndent=14, bulletOffsetY=-2)); S.append(Spacer(1, 3))
def fig(n, c):
    fig_n[0] += 1; f = f"results/figures/{n}.png"; w, h = ImageReader(f).getSize()
    S.append(KeepTogether([Image(f, W, W * h / w), Paragraph(f"<b>Figure {fig_n[0]}.</b> {c}", cap)]))
def table(rows, widths, c):
    tab_n[0] += 1
    t = Table([[Paragraph(str(x), hd if i == 0 else cell) for x in r] for i, r in enumerate(rows)], [W * x / sum(widths) for x in widths], repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 1, INK), ("LINEBELOW", (0, 1), (-1, -1), .4, colors.HexColor("#d5d5d5")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef5fd")), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    S.append(KeepTogether([Paragraph(f"<b>Table {tab_n[0]}.</b> {c}", PS("tc", parent=cap, spaceAfter=4, spaceBefore=4)), t, Spacer(1, 11)]))
f2 = lambda x: f"{x:.2f}"
ci = lambda x: f"{x[0]:.2f} to {x[1]:.2f}"
r = {n: P[n]["recall"] for n in P}; k = lambda n, t: f2(P[n]["by_kind"][t]["recall"])

S.append(Paragraph("Five kinds of RAG compared", PS("t", parent=b, fontName="BB", fontSize=25, leading=31, spaceAfter=4)))
S.append(Paragraph("Naive, Semantic, Graph, Code and Agentic RAG: concepts, chunking, measured evaluation and use cases", PS("st", parent=b, fontSize=12, leading=17, textColor=GR, spaceAfter=12)))
H1("1. Summary")
p(f"Retrieval-augmented generation (RAG) lets a language model answer from your own documents by finding relevant passages first. This project builds five versions and runs them on the same {M['questions']} questions. It measures one thing: <b>how much of the evidence needed for each answer reaches the model's context</b>. No language model writes answers here, so answer quality itself is not measured.")
ul(f"<b>Four types finished close together.</b> On a scale from 0 to 1, Code scored {f2(r['Code'])}, Agentic {f2(r['Agentic'])}, Semantic {f2(r['Semantic'])} and Graph {f2(r['Graph'])}. Naive trailed at {f2(r['Naive'])}. This test is too small to rank Code, Agentic and Semantic.",
   f"<b>The embedding model mattered more than the type of RAG.</b> Replacing a classical method with a small neural model lifted Naive from {f2(OP['Naive']['recall'])} to {f2(r['Naive'])}, above the best score any type had reached before ({f2(max(o['recall'] for o in OP.values()))}).",
   f"<b>Chunking came next.</b> With the same hybrid search, chunks cut at headings and functions scored {f2(H['Structure / syntax tree']['recall'])}, against {f2(H['Fixed size']['recall'])} for fixed-size chunks.",
   f"<b>Keyword search is not always a gain.</b> It rescued the classical embeddings, but with the neural model it slightly lowered recall for fixed-size and recursive chunks.",
   f"<b>Extra machinery cost time without a clear overall gain.</b> Agentic RAG took {P['Agentic']['latency_ms']:.0f} ms per question and Code RAG {P['Code']['latency_ms']:.0f} ms, for the same recall.")
p("<b>Recommendation:</b> start with a good embedding model and structure-based chunks. Test hybrid search on your own questions. Add a graph or an agent only when your failures show a need for one.")

H1("2. The basic concepts")
p("A language model knows only what it was trained on and what is in its prompt. RAG puts the right passages into the prompt at question time. That keeps answers current, lets them cite sources, and avoids retraining the model.")
fig("dia_basics", "The two phases of RAG. Preparation runs once per document; answering runs for every question.")
table([["Term", "Meaning"],
 ["Token", "A word or piece of a word. Models have a limit on tokens, and usually charge by them. This project counts words and punctuation marks as tokens."],
 ["Chunk", "A passage cut from a document. It is the unit that gets searched and retrieved."],
 ["Embedding", "A list of numbers representing a text, so that similar texts get similar numbers."],
 ["Vector search", "Finds the chunks whose embeddings are closest to the question's embedding. Good at related meaning, weaker on exact names and codes."],
 ["Keyword search (BM25)", "Scores chunks by the words they share with the question, giving rare words more weight. Good at names, codes and numbers."],
 ["Hybrid search", "Runs both searches and merges the two rankings."],
 ["Re-ranking", "A second pass that reorders the first results, for example to remove near-duplicates."],
 ["Context budget", "How many tokens of retrieved text are given to the model."],
 ["Hallucination", "A confident statement that the sources do not support. Good retrieval lowers the risk but does not remove it."]], [1.1, 3.6], "Terms used in this report.")

H1("3. The five types")
fig("dia_types", "How each version is built in this project. Blue marks what each type adds or changes.")
def typ(n, what, good, bad): H2(n); p(what); p(f"<b>Strength:</b> {good} <b>Weakness:</b> {bad}")
typ("Naive RAG", "Cuts text every fixed number of tokens, runs one vector search and passes on the top results. It is the baseline that the others improve on.", "simple, fast and cheap to build.", "cuts through sentences and functions, and has no second chance if the first search misses.")
typ("Semantic RAG", "Cuts text where the topic changes, so that a chunk covers one idea. Here it also uses hybrid search and re-ranks for variety. The name is used loosely in the field; this is one common reading of it.", "focused chunks, and exact names are found as well as related wording.", "every sentence must be embedded during preparation, and facts spread over several documents are still treated separately.")
typ("Graph RAG", f"Extracts named things (people, teams, services, functions) and links each to the chunks that mention it. Search starts at the names in the question and spreads along the links. The graph here has {M['entities']} entities and {M['edges']:,} links. Many production systems use a language model to extract entities and to write summaries of graph regions; this one uses pattern rules and no summaries.", "connects facts across documents and collects every mention of something.", "depends on good entity extraction, and the graph has to be maintained as documents change.")
typ("Code RAG", "Parses source files into a syntax tree and makes each function or class a unit. It indexes file, function name and docstring with the code, splits identifiers such as <i>task_done</i> into words, and boosts functions named in the question.", "keeps functions whole and matches developers' vocabulary.", "needs a parser for each language, and its code features have nothing to work on in ordinary prose. It still did well on prose here, because it also cuts at headings and uses hybrid search.")
typ("Agentic RAG", "Treats retrieval as a series of decisions: choose a tool, search, read the result, and search again if something is missing. Production agents use a language model to decide. This one uses fixed rules: it sends code questions to Code RAG, and otherwise combines Semantic and Graph RAG, then follows newly found names for up to two more rounds.", "adapts to the question and can use several sources.", "slowest, hardest to debug, and a wrong early decision carries through.")

H1("4. Chunking strategies")
p("Chunks that are too small lose their surroundings. Chunks that are too large dilute the match and waste budget. The strategy decides where the cuts fall.")
fig("fig_boundaries", "Where each strategy cuts the same document at a 60-token limit. Alternating shades are separate chunks. Fixed-size cuts ignore the headings; structure-based cuts follow them.")
table([["Strategy", "How it cuts", "Suits", "Watch for"],
 ["Fixed size", "Every N tokens", "Quick prototypes, uniform text", "Sentences cut in half"],
 ["Fixed + overlap", "Every N tokens, repeating the last quarter", "Text without clear structure", "Bigger index; repeated text crowds the results"],
 ["Recursive", "Tries headings, then paragraphs, lines and sentences", "General default for mixed text", "Unrelated short sections can be merged"],
 ["Semantic", "Where neighbouring sentences are least alike", "Long prose that drifts between topics", "Cost of embedding every sentence; uneven sizes"],
 ["Structure / syntax tree", "At headings, or at functions and classes", "Manuals, policies, wikis, source code", "Needs well-formed input"]], [1.2, 1.8, 1.6, 1.7], "Chunking strategies compared.")
H2("Measured results")
p("To isolate chunking, every strategy below uses the same embeddings and the same search method. Only the cuts change.")
fig("fig_chunking", "Evidence recall by chunking strategy. Strategies that follow the content score highest under both search methods.")
table([["Strategy", "Chunks", "Mean size", "Recall (95% interval)", "Prose", "Code", "Evidence cut in two"]] +
 [[n, f"{o['chunks']:,}", f"{o['mean_tokens']:.0f}", f"{f2(o['recall'])} ({ci(o['recall_ci'])})", f2(o["text"]), f2(o["code"]), f"{o['split_evidence']:.0%}"] for n, o in H.items()],
 [1.5, .8, .8, 1.7, .7, .7, 1.1], "Chunking results with hybrid search, 120-token limit and 400-token budget. Sizes are in tokens.")
cp = lambda n: f"{CP[n][0]:+.2f} ({CP[n][1]:+.2f} to {CP[n][2]:+.2f})"
p(f"Compared question by question with fixed-size chunks, structure-based chunks gained {cp('Structure / syntax tree')} and semantic chunks {cp('Semantic')}. Recursive ({cp('Recursive')}) and overlapping chunks ({cp('Fixed + 25% overlap')}) showed no clear gain. The two leaders also make smaller chunks on average, so part of their advantage may come from size rather than from where they cut.")
fig("fig_chunk_size", "Evidence recall by strategy and maximum chunk size, hybrid search. The neural model reads at most 256 word pieces, so the end of a 400-token chunk is not represented in its embedding.")

H1("5. Evaluation method")
ul(f"<b>Documents:</b> {M['text_docs']} short documents about an invented freight company ({M['text_tokens']:,} tokens) mixed with {M['code_files']} modules from Python's standard library ({M['code_tokens']:,} tokens). Every version searches everything, so prose questions must be answered from a collection that is mostly code.",
   f"<b>Questions:</b> {M['questions']}, in five groups of 12. Each is labelled with exact quotes that prove the answer, {M['evidence']} quotes in total.",
   "<b>Fair budget:</b> every version gets the same 400 tokens of context, and uses the same 120-token chunk limit.",
   "<b>Embeddings:</b> the main results use <i>all-MiniLM-L6-v2</i>, a small neural model that runs on an ordinary laptop. The first run of this project used latent semantic analysis (LSA), a classical method that learns only from the documents themselves. Section 6 compares the two.")
table([["Question type", "What it tests", "Example"],
 ["Lookup", "One fact, similar wording", "How long are Basalt copies kept?"], ["Paraphrase", "One fact, different wording", "What should people do if coolant leaks?"],
 ["Multi-hop", "Facts that must be linked", "Who leads the team that owns Tollgate?"], ["Global", "Mostly collecting several facts", "Which services depend on the Drumline queue?"],
 ["Code", "Finding a line in source code", "What error does geometric_mean raise for an empty dataset?"]], [1, 1.7, 3], "The five question groups.")
table([["Metric", "Meaning"], ["Evidence recall", "Share of the labelled quotes present in the context. A quote counts when at least 80% of its tokens are there."],
 ["All evidence found", "Share of questions with every quote present. Without this, a complete answer is not possible from the context."],
 ["Precision", "Share of context tokens that belong to a labelled quote. Values are low for all versions because quotes are short and the budget is always filled."],
 ["MRR", "Mean reciprocal rank: 1.0 means the first chunk always held a full quote, 0.5 the second."],
 ["95% interval", "Range obtained by resampling the questions. It shows how much the score could move with a different sample of similar questions."]], [1.1, 3.6], "Metrics.")

S.append(CondPageBreak(9 * cm))
H1("6. Results")
fig("fig_overall", "Overall results. Lines show 95% intervals.")
table([["Type", "Recall (95% interval)", "All found", "Precision", "MRR", "Time, median", "Time, 95th pct.", "Calls"]] +
 [[n, f"{f2(o['recall'])} ({ci(o['recall_ci'])})", f2(o["complete"]), f"{o['precision']:.3f}", f2(o["mrr"]), f"{o['latency_ms']:.1f} ms", f"{o['latency_p95']:.1f} ms", f"{o['calls']:.1f}"] for n, o in P.items()],
 [1, 1.9, .7, .9, .7, 1, 1, .6], "Overall scores for the five types.")
g = A["pairs"]
def pr(x): v = g[x]; return f"{v[0]:+.2f} ({v[1]:+.2f} to {v[2]:+.2f})"
p(f"Comparing question by question gives a sharper test than comparing the intervals above. Gains over Naive were {pr('Code - Naive')} for Code, {pr('Agentic - Naive')} for Agentic and {pr('Semantic - Naive')} for Semantic. Graph's gain of {pr('Graph - Naive')} could be chance. Agentic beat Graph by {pr('Agentic - Graph')}. Code, Agentic and Semantic could not be separated.")
H2("Effect of the embedding model")
fig("fig_embeddings", "The same five designs with two embedding methods. Nothing else was changed, although new embeddings also move Semantic RAG's cuts.")
p(f"The neural model knows that coolant and refrigerant are related; the classical method does not. That shows in the paraphrased questions, where Semantic went from {f2(OP['Semantic']['by_kind']['paraphrase']['recall'])} to {k('Semantic','paraphrase')}. The ranking changed too. Graph RAG had tied for first with the classical method probably because its links made up for weak search. With the stronger model, that advantage disappeared overall.")
H2("By question type")
fig("fig_by_type", "Evidence recall by question type. With 12 questions per group, one question is worth up to 0.08, so treat small gaps as ties.")
ul("<b>Lookup questions</b> were solved by every type, so they no longer tell the types apart.",
   f"<b>Paraphrased questions</b> suited Semantic best ({k('Semantic','paraphrase')}). Graph was lowest ({k('Graph','paraphrase')}), probably because such questions rarely contain a name to start from.",
   f"<b>Multi-hop questions</b> were close, from {min(o['by_kind']['multi-hop']['recall'] for o in P.values()):.2f} to {k('Graph','multi-hop')}, with Graph highest by a small margin.",
   f"<b>Global questions</b> ranged from {k('Naive','global')} for Naive to {k('Code','global')} for Code.",
   f"<b>Code questions</b> remained hardest. Code and Agentic led at {k('Code','code')}, then Graph at {k('Graph','code')}, Semantic at {k('Semantic','code')} and Naive at {k('Naive','code')}.")
H2("Two questions with opposite outcomes")
p("<i>Which services depend on the Drumline queue?</i> Three services do. Graph and Agentic found all three, because each is linked to the name Drumline. Naive, Semantic and Code found two.")
p("<i>Summarise the causes of all three incidents.</i> Naive and Code found all three causes. Semantic and Agentic found one, and Graph found none. The question names nothing, so the graph had no useful starting point.")
S.append(CondPageBreak(10 * cm))
H2("Context size")
fig("fig_budget", "Evidence recall as the context budget grows. Graph levels off earliest; Naive catches up as the budget grows.")
p(f"A bigger budget is the simplest improvement if you can afford it. Naive with 1,600 tokens ({f2(R['budget']['Naive']['1600'])}) scored at least as high as every other type with 400. Longer prompts cost more, however, and can make it harder for a model to pick out the right passage.")
H2("Cost")
fig("fig_cost", "Retrieval time on this laptop, and searches per question. No language model time is included.")
p("These times cover retrieval alone, including embedding the question. In production, an agent usually needs a language model call for each decision, which would typically add far more time than the search itself. Graph RAG moves cost to preparation when a language model extracts the entities.")

S.append(CondPageBreak(11 * cm))
H1("7. Use cases and choosing a type")
table([["Type", "Good use cases", "Avoid when"],
 ["Naive", "Prototype or demo; a small FAQ; a baseline to measure against", "Exact names, codes or numbers matter"],
 ["Semantic", "Help centres; policy and HR assistants; research articles; long reports", "Answers depend on links between documents"],
 ["Graph", "Service and ownership maps; compliance and contract links; fraud investigation; biomedical relations; questions such as \"everything about X\"", "Documents have few recurring names, or change faster than the graph can be updated"],
 ["Code", "Assistants for a code base; developer onboarding; finding where behaviour is implemented; code review support", "There is no code; plain structure-based chunks are simpler"],
 ["Agentic", "Research assistants; support that spans documents, code and databases; multi-step analysis", "Replies must be instant, cheap or strictly repeatable"]], [.8, 3, 2.1], "Use cases for each type. These draw on how each design works, not only on this benchmark.")
H2("A practical order of work")
S.append(ListFlowable([ListItem(Paragraph(x, b), leftIndent=16) for x in [
 "Collect 50 or more real questions and mark the passages that answer them.", "Choose a good embedding model, build structure-based chunks, and measure recall with and without keyword search.",
 "Read the failures. Wording problems call for a stronger embedding model or a re-ranker. Missing links call for a graph. Code needs a syntax-tree chunker.",
 "Add an agent only when different questions clearly need different tools or several steps.", "Then measure the written answers as well: are they correct, and does the context support them?"]], bulletType="1", leftIndent=16))

H1("8. Limits of this evaluation")
ul("<b>Small and self-written.</b> The documents and questions were written for this project, and the documents are short and tidy. Larger, messier collections would be harder for every type.",
   "<b>Retrieval only.</b> Correctness, faithfulness and hallucination of written answers were not tested.",
   "<b>One neural model.</b> The ranking changed between the two embedding methods, so it could change again with another model.",
   "<b>Rules instead of a language model</b> for entity extraction and for the agent. These results describe simple versions of Graph and Agentic RAG, not what model-driven versions can do.",
   "<b>Whole designs are compared.</b> Naive uses vector search alone while the others use hybrid search, and they also differ in chunking. Section 4 looks at chunking and keyword search separately.",
   "<b>One laptop.</b> The times show relative cost, not production speed.")
H1("9. Reproducing the results")
p("The <font name='BB'>README.md</font> file lists the commands. Scores for every question are in <font name='BB'>results/neural/per_question.csv</font>, and the first run is kept in <font name='BB'>results/lsa</font>. Timings will vary between runs.")
H2("Further reading")
ul("Lewis et al. (2020), <i>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</i>: the paper that introduced the term.",
   "Edge et al. (2024), <i>From Local to Global: A Graph RAG Approach to Query-Focused Summarization</i>.", "Gutiérrez et al. (2024), <i>HippoRAG</i>: PageRank over an entity graph, the idea behind the graph search here.",
   "Yao et al. (2022), <i>ReAct: Synergizing Reasoning and Acting in Language Models</i>: the reason-and-act loop behind many agents.")
def foot(c, d): c.setFont("B", 8.5); c.setFillColor(GR); c.drawString(2 * cm, 1.2 * cm, "Five kinds of RAG compared"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))
SimpleDocTemplate("RAG_Comparison_Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm, title="Five kinds of RAG compared").build(S, onFirstPage=foot, onLaterPages=foot)
