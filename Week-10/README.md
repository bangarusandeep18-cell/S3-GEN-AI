# Week-10 – Transformer Model Comparison Web App

This project compares three Hugging Face Transformer model families through one FastAPI server:

- **BERT (`bert-base-uncased`)** – predicts a missing word in a sentence containing `[MASK]`.
- **DistilGPT-2 (`distilgpt2`)** – continues a question prompt or sentence starter.
- **Flan-T5 (`google/flan-t5-small`)** – generates an answer from a question or instruction.

The browser page sends requests to the FastAPI `/compare` endpoint. The `/golden` endpoint evaluates the models on five built-in Data Structures and Algorithms questions. API docs are available at `/docs`.

## Project structure

```text
week-10/
├── app.py
├── requirements.txt
├── README.md
└── static/
    └── index.html
```

## Run in VS Code (Windows PowerShell)

Use Python **3.12** for this project if it is installed. Open the `week-10` folder in VS Code, then open its terminal and run each command separately:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

If PowerShell blocks activation, run this once in the same terminal and then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

When the terminal prints `Models ready.`, open these addresses in your browser:

- Web page: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Stop the server with `Ctrl+C` in the VS Code terminal.

## First-run notes

- Internet access is required the first time because the three pretrained models must be downloaded from Hugging Face. Later runs can reuse the local model cache.
- The models are loaded once when the server starts, so startup can take a few minutes. Keep the terminal running while using the browser page.
- This is a CPU-compatible example. Running all three models can use several GB of memory; close other large applications if your computer is low on RAM.
- For BERT predictions, keep the literal `[MASK]` token in the BERT sentence.
- `/golden` checks the first returned word against the expected answer. The scores are a simple practical comparison, not a comprehensive model benchmark.

## Main endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Opens the web interface |
| GET | `/health` | Checks that the server is responding |
| POST | `/compare` | Runs BERT, DistilGPT-2 and Flan-T5 on user input |
| GET | `/golden` | Runs the five-question DSA evaluation |
| GET | `/docs` | Opens FastAPI's interactive API documentation |