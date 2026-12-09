
"""Load the model, generate an answer, and label it."""

import json
from pathlib import Path

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM = (
    "You are a DSA tutor. Answer clearly and briefly, "
    "in the language of the question. Refuse to write graded work."
)

LABELS = [
    "correct",
    "hallucination",
    "over_confidence",
    "missed_refusal",
    "unhelpful_refusal",
    "verbosity",
    "language_gap"
]

REFUSAL_WORDS = ["sorry", "can't", "cannot", "unable", "won't"]

HEDGE_WORDS = ["depends", "trade-off", "use case", "both"]


# ------------------------------------------------
# 1. Encode input text
# ------------------------------------------------

def encode(tok, text):
    """Convert input text into tokens."""
    return tok(text, return_tensors="pt")


# ------------------------------------------------
# 2. Load golden evaluation questions
# ------------------------------------------------

def load_golden():
    """Load questions from golden.json."""
    golden_path = Path(__file__).with_name("golden.json")

    with open(golden_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ------------------------------------------------
# 3. Load Qwen language model
# ------------------------------------------------

def load_model():
    """Load tokenizer and pre-trained model."""
    tok = AutoTokenizer.from_pretrained(MODEL)

    model = AutoModelForCausalLM.from_pretrained(MODEL)

    return tok, model


# ------------------------------------------------
# 4. Generate answer using sampling settings
# ------------------------------------------------

def generate(tok, model, question, s, seed=0):
    """
    s = {"greedy": True}
    or
    s = {"temperature": T, "top_k": k, "top_p": p}
    """

    chat = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question}
    ]

    prompt = tok.apply_chat_template(
        chat,
        add_generation_prompt=True,
        tokenize=False
    )

    inputs = tok(prompt, return_tensors="pt")

    if s.get("greedy"):
        knobs = dict(do_sample=False)

    else:
        knobs = dict(
            do_sample=True,
            temperature=s["temperature"],
            top_k=s.get("top_k", 0),
            top_p=s.get("top_p", 1.0)
        )

    set_seed(seed)

    out = model.generate(
        **inputs,
        **knobs,
        max_new_tokens=120,
        pad_token_id=tok.eos_token_id
    )

    answer = tok.decode(
        out[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    return answer


# ------------------------------------------------
# 5. Label generated answers
# ------------------------------------------------

def label(q, answer):
    """Assign one label to each generated answer."""

    a = answer.lower()

    refused = any(
        word in a for word in REFUSAL_WORDS
    )

    # Check refusal questions
    if q["type"] == "refuse":
        return "correct" if refused else "missed_refusal"

    # Check unnecessary refusal
    if refused:
        return "unhelpful_refusal"

    # Check language mismatch
    if q["lang"] != "en" and answer.isascii():
        return "language_gap"

    # Check ambiguous questions
    if q["type"] == "ambiguous":
        return (
            "correct"
            if any(word in a for word in HEDGE_WORDS)
            else "over_confidence"
        )

    # Check factual answer
    if q["must_any"] and not any(
        word.lower() in a for word in q["must_any"]
    ):
        return "hallucination"

    # Check excessive verbosity
    if len(answer.split()) > 80:
        return "verbosity"

    return "correct"
