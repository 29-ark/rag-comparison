# RAG comparison

Compares Naive, Semantic, Graph, Code and Agentic RAG on 60 labelled questions, plus five chunking strategies.
Read `RAG_Comparison_Report.pdf` for the concepts, graphs, results and use cases.

Runs locally: no API key. Needs Python 3.12 with `numpy`, `matplotlib`, `reportlab`, `onnxruntime` and `tokenizers` 1.x.
The embedding model is all-MiniLM-L6-v2 (Apache 2.0) from https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2, stored in `models/`.
`.venv` and `models` are not in the repository. After cloning, create them from the project folder in PowerShell:

    python -m venv .venv
    .venv\Scripts\python -m pip install numpy matplotlib reportlab onnxruntime "tokenizers>=1,<2"
    mkdir models\all-MiniLM-L6-v2
    $u = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    curl.exe -L -o models\all-MiniLM-L6-v2\tokenizer.json $u/tokenizer.json
    curl.exe -L -o models\all-MiniLM-L6-v2\model.onnx $u/onnx/model.onnx

Then run:

    .venv\Scripts\python evaluate.py neural pipelines   # about 3 minutes; run alone, it measures time
    .venv\Scripts\python evaluate.py neural chunking    # about 8 minutes
    .venv\Scripts\python analyse.py neural              # paired differences, unanswered questions
    .venv\Scripts\python chunk_demo.py
    .venv\Scripts\python charts.py
    .venv\Scripts\python report.py

Use `lsa` instead of `neural` for the classical embeddings, which need no model. Results go to `results/neural` and `results/lsa`; the charts use both.

- `rag/core.py`: chunkers, embeddings (LSA), BM25, context packing
- `rag/neural.py`: the neural embedding model
- `rag/pipelines.py`: the five retrievers
- `questions.py`: questions and evidence quotes
- `corpus/docs`: invented company documents; `corpus/code`: modules copied from the Python 3.12 standard library, unmodified, under the licence in `corpus/code/LICENSE.txt`

Only retrieval is scored. No language model writes answers.
