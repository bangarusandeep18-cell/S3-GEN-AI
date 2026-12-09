"""Experiment 10: Compare BERT, DistilGPT-2 and Flan-T5 with FastAPI.

Start with:  python -m uvicorn app:app --reload
Open:        http://127.0.0.1:8000
API docs:    http://127.0.0.1:8000/docs
"""
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "static" / "index.html"

app = FastAPI(title="Experiment 10 - Three Transformer Families - DSA Tutor")

# Load the three models once when the app module starts. The first run needs
# internet access to download their model files from Hugging Face.
print("Loading models. The first run may take several minutes...")
bert = pipeline("fill-mask", model="bert-base-uncased")
gpt2 = pipeline("text-generation", model="distilgpt2")
flan_tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
flan_model.eval()
print("Models ready.")

GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a",
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a",
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called",
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called",
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a",
    },
]


def timed(fn, *args):
    """Run a function and return its output plus elapsed milliseconds."""
    start = time.perf_counter()
    output = fn(*args)
    elapsed_ms = round((time.perf_counter() - start) * 1000)
    return output, elapsed_ms


def run_bert(cloze: str):
    """Return BERT's three most likely replacements for [MASK]."""
    predictions = bert(cloze, top_k=3)
    return [
        {"token": item["token_str"].strip(), "p": round(float(item["score"]), 3)}
        for item in predictions
    ]


def run_gpt2(stem: str, max_new_tokens: int = 25):
    """Return text generated after the supplied prompt."""
    generated = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id,
    )[0]["generated_text"]
    return generated[len(stem):].strip()


def run_flan(prompt: str, max_new_tokens: int = 40):
    """Return Flan-T5's generated answer."""
    inputs = flan_tok(prompt, return_tensors="pt", truncation=True)
    outputs = flan_model.generate(**inputs, max_new_tokens=max_new_tokens)
    return flan_tok.decode(outputs[0], skip_special_tokens=True)


class CompareIn(BaseModel):
    bert_text: str = Field(
        ..., min_length=1,
        description="A BERT sentence containing the [MASK] token.",
        examples=["The data structure that uses LIFO order is a [MASK]."],
    )
    text: str = Field(
        ..., min_length=1,
        description="A question or sentence starter for GPT-2 and Flan-T5.",
        examples=["Which data structure uses LIFO order?"],
    )
    context: Optional[str] = Field(
        default=None,
        description="Optional context shared with all three models.",
    )


@app.get("/", include_in_schema=False)
def home():
    """Serve the browser interface."""
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health():
    """Simple status endpoint to verify that the server is responding."""
    return {"status": "ok", "models": ["BERT", "DistilGPT-2", "Flan-T5"]}


@app.post("/compare")
def compare(body: CompareIn):
    """Run the same task through BERT, DistilGPT-2 and Flan-T5."""
    context = (body.context or "").strip()
    user_text = body.text.strip()
    bert_text = body.bert_text.strip()

    bert_input = f"{context} {bert_text}".strip()
    if user_text.endswith("?"):
        gpt2_input = f"{context} Question: {user_text}\nAnswer:".strip()
        flan_input = f"Context: {context}\nQuestion: {user_text}" if context else user_text
    else:
        gpt2_input = f"{context} {user_text}".strip()
        flan_input = f"Context: {context}\n{user_text}" if context else user_text

    result = {
        "inputs": {
            "bert": bert_input,
            "gpt2": gpt2_input,
            "flan": flan_input,
        }
    }
    if "[MASK]" in bert_input:
        result["bert"], result["bert_ms"] = timed(run_bert, bert_input)
    else:
        result["bert"] = [{"token": "Add [MASK] to the BERT sentence", "p": 0}]
        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(run_gpt2, gpt2_input)
    result["flan"], result["flan_ms"] = timed(run_flan, flan_input)
    return result


@app.get("/golden")
def golden():
    """Evaluate the three models on the five built-in DSA questions."""
    rows = []
    scores = {"bert": 0, "gpt2": 0, "flan": 0}

    for item in GOLDEN:
        bert_answer = run_bert(item["cloze"])[0]["token"]
        gpt2_continuation = run_gpt2(item["stem"], 12)
        gpt2_answer = gpt2_continuation.split()[0].strip(".,") if gpt2_continuation else ""
        flan_words = run_flan(
            f"Answer the question in one word: {item['question']}", 10
        ).split()
        flan_answer = flan_words[0].strip(".,") if flan_words else ""

        hits = {
            "bert": bert_answer.lower().startswith(item["expected"]),
            "gpt2": gpt2_answer.lower().startswith(item["expected"]),
            "flan": flan_answer.lower().startswith(item["expected"]),
        }
        for model_name, correct in hits.items():
            scores[model_name] += int(correct)

        rows.append({
            "question": item["question"],
            "expected": item["expected"],
            "bert": bert_answer,
            "gpt2": gpt2_answer,
            "flan": flan_answer,
            "hits": hits,
        })

    return {"rows": rows, "score": scores, "total": len(GOLDEN)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)