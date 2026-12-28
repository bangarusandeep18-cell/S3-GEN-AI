# Week 13 – Comparison of Retrieval Techniques

## Aim
Compare TF-IDF, BM25 and SentenceTransformer retrieval on course-material queries using ranking quality and query response time.

## Project layout
- week13.py – retrieval, evaluation and visualization
- requirements.txt – dependencies for all three methods
- requirements-basic.txt – dependencies for TF-IDF and BM25 only
- data/documents.csv – 16 original sample GenAI course passages
- data/queries.csv – 20 sample queries with relevance labels
- test_week13.py – basic automated tests
- results/ – verified sample outputs from the lexical-only run

## Run on Windows (PowerShell)
Extract the ZIP and open the Week-13 folder in VS Code. Open its terminal.
If Python 3.11 is installed, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-basic.txt
.\.venv\Scripts\python.exe week13.py --skip-embeddings
```

Alternatively use an existing compatible Python environment in place of .venv.
To run all three methods, install the additional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe week13.py
```

The first full run needs internet access to download the all-MiniLM-L6-v2 model unless it is already cached. CPU execution is supported by the code's default model settings. If installation fails, use a Python environment supported by PyTorch and sentence-transformers (Python 3.11 is a practical choice). The lexical-only run does not need the embedding model.

## Workflow
Documents and labeled queries → preprocessing → TF-IDF / BM25 / SentenceTransformer → rank documents → compute metrics → export CSV and graph.

## Metrics
- P@1: whether the first result is relevant.
- Recall@3: proportion of relevant documents found among the first three.
- MRR: reciprocal rank of the first relevant result, averaged over queries.
- nDCG@5: quality of the top five ranked results, normalized by ideal ranking.
- ms: elapsed query scoring time in milliseconds (excludes index/model initialization).

## Outputs
- results/per_query.csv
- results/summary.csv
- results/summary_by_type.csv
- results/mrr_by_type.png

The included sample outputs are from TF-IDF and BM25 only. The embedding model was not available in the build environment; run the full commands above to evaluate its actual scores. A full run overwrites the sample outputs. Timings vary by hardware. Results on this small illustrative dataset do not establish which algorithm is generally superior.

## Sample result
Both lexical methods achieved P@1 = 0.700, Recall@3 = 0.750, MRR = 0.725 and nDCG@5 = 0.732. Keyword queries performed better than paraphrase queries.

## Tests
```powershell
.\.venv\Scripts\python.exe -m unittest -v
```
