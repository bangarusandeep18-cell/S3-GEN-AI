"""Visualize and compare self-attention in BERT and GPT-2."""

import argparse
import math
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


MODELS = (("bert-base-uncased", "BERT"), ("gpt2", "GPT-2"))


def clean_token(token: str) -> str:
    """Make GPT-2's visible whitespace markers easier to read in plots."""
    return token.replace("Ġ", "").replace("Ċ", r"\n")


def load_attention(model_name: str, text: str, add_gpt2_bos: bool = True):
    """Load a pretrained model and return its tokens and attention tensor.

    The returned attention tensor has shape:
        [layers, heads, sequence_length, sequence_length]
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        output_attentions=True,
        attn_implementation="eager",
    ).eval()

    encoded = tokenizer(text, return_tensors="pt")

    # GPT-2 has no [CLS] token. Add its end-of-text/BOS token explicitly so
    # that the first-token attention diagnostic includes this sink position.
    if "gpt2" in model_name.lower() and add_gpt2_bos:
        bos_id = tokenizer.bos_token_id
        if bos_id is not None:
            bos = torch.tensor([[bos_id]], dtype=encoded["input_ids"].dtype)
            encoded["input_ids"] = torch.cat((bos, encoded["input_ids"]), dim=1)
            encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])

    with torch.no_grad():
        model_output = model(**encoded)

    token_ids = encoded["input_ids"][0].tolist()
    tokens = [clean_token(t) for t in tokenizer.convert_ids_to_tokens(token_ids)]

    # Each layer returns [batch, heads, sequence, sequence].
    attention = torch.stack(model_output.attentions, dim=0).squeeze(1).cpu().numpy()
    return tokens, attention


def plot_head(tokens, attention, layer: int, head: int, title: str, ax=None):
    """Draw one attention heatmap for a selected layer and head."""
    created_figure = ax is None
    if created_figure:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(attention[layer, head], cmap="viridis", aspect="auto")
    positions = range(len(tokens))
    ax.set_xticks(list(positions))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(tokens, fontsize=7)
    ax.set_xlabel("Key / attended-to token")
    ax.set_ylabel("Query token")
    ax.set_title(f"{title} | Layer {layer} | Head {head}", fontsize=9)

    if created_figure:
        plt.tight_layout()
    return ax


def plot_layer_heads(tokens, attention, layer: int, title: str, output_path: Path):
    """Save all attention heads in the selected layer as a grid."""
    head_count = attention.shape[1]
    columns = min(4, head_count)
    rows = math.ceil(head_count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.8 * rows), squeeze=False)

    for head, ax in enumerate(axes.flat):
        if head < head_count:
            plot_head(tokens, attention, layer, head, title, ax)
        else:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_layer_means(tokens, attention, title: str, output_path: Path):
    """Save one heatmap per layer, averaging attention across its heads."""
    layer_count = attention.shape[0]
    columns = min(4, layer_count)
    rows = math.ceil(layer_count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.8 * rows), squeeze=False)

    for layer, ax in enumerate(axes.flat):
        if layer < layer_count:
            ax.imshow(attention[layer].mean(axis=0), cmap="viridis", aspect="auto")
            positions = range(len(tokens))
            ax.set_xticks(list(positions))
            ax.set_xticklabels(tokens, rotation=90, fontsize=6)
            ax.set_yticks(list(positions))
            ax.set_yticklabels(tokens, fontsize=6)
            ax.set_title(f"{title} | Layer {layer} (mean of heads)", fontsize=8)
        else:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def causal_check(attention) -> float:
    """Return the fraction of attention mass directed to later positions."""
    sequence_length = attention.shape[-1]
    upper_triangle = np.triu(np.ones((sequence_length, sequence_length)), k=1)
    total = attention.sum()
    if total == 0:
        return 0.0
    return float((attention * upper_triangle).sum() / total)


def first_token_share(attention):
    """Return each layer's mean attention weight assigned to token position 0."""
    return attention[..., 0].mean(axis=(1, 2))


def find_token_index(tokens, target: str) -> Optional[int]:
    """Find a token by case-insensitive exact match; return None if absent."""
    target = target.strip().lower()
    for index, token in enumerate(tokens):
        if token.strip().lower() == target:
            return index
    return None


def validate_layer_head(attention, layer: int, head: int, label: str):
    layer_count, head_count = attention.shape[:2]
    if not 0 <= layer < layer_count:
        raise ValueError(
            f"Layer {layer} is invalid for {label}; choose 0 to {layer_count - 1}."
        )
    if not 0 <= head < head_count:
        raise ValueError(
            f"Head {head} is invalid for {label}; choose 0 to {head_count - 1}."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Compare BERT and GPT-2 attention maps and diagnostics."
    )
    parser.add_argument(
        "--text",
        default="The cat sat on the mat because it was tired.",
        help="Input sentence to tokenize and analyze.",
    )
    parser.add_argument("--layer", type=int, default=5, help="Layer index (default: 5).")
    parser.add_argument("--head", type=int, default=3, help="Head index (default: 3).")
    parser.add_argument(
        "--focus-token",
        default="it",
        help="Token whose attention row is printed when present (default: it).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated figures (default: outputs).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for model_name, label in MODELS:
        print(f"\nLoading {label} ({model_name})...")
        tokens, attention = load_attention(model_name, args.text)
        validate_layer_head(attention, args.layer, args.head, label)
        results[label] = (tokens, attention)

        print(f"{label}: tokens={tokens}")
        print(f"  Attention shape [layers, heads, seq, seq]: {attention.shape}")
        print(f"  Attention mass above diagonal: {causal_check(attention):.4f}")
        print(
            "  Mean attention to first token per layer: "
            f"{np.round(first_token_share(attention), 3)}"
        )

        focus_index = find_token_index(tokens, args.focus_token)
        if focus_index is None:
            print(
                f"  Focus token {args.focus_token!r} was not found as an exact token; "
                "skipping its attention row."
            )
        else:
            print(f"  Attention from {args.focus_token!r} to each token:")
            for token, weight in zip(tokens, attention[args.layer, args.head, focus_index]):
                print(f"    {args.focus_token} -> {token:15s} {weight:.3f}")

        single_fig, single_ax = plt.subplots(figsize=(6, 6))
        plot_head(tokens, attention, args.layer, args.head, label, single_ax)
        single_fig.tight_layout()
        single_fig.savefig(
            output_dir / f"{label}_single_head.png", dpi=130, bbox_inches="tight"
        )
        plt.close(single_fig)

        plot_layer_heads(
            tokens,
            attention,
            args.layer,
            label,
            output_dir / f"{label}_layer{args.layer}_all_heads.png",
        )
        plot_layer_means(
            tokens,
            attention,
            label,
            output_dir / f"{label}_mean_per_layer.png",
        )

    # Side-by-side view of the selected layer and head in both models.
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (label, (tokens, attention)) in zip(axes, results.items()):
        plot_head(tokens, attention, args.layer, args.head, label, ax)
    fig.tight_layout()
    fig.savefig(output_dir / "side_by_side.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    print(f"\nAll figures saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"\nError: {error}") from error
