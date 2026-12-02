# Week 9 – Attention Visualization with BERT and GPT-2

## Aim
Visualize and compare self-attention patterns from the `bert-base-uncased` and `gpt2` pretrained models using Hugging Face Transformers, PyTorch, NumPy, and Matplotlib.

## Project structure

```text
week-9/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── outputs/                 # Created automatically when the program runs
```

## Requirements
- Python 3.10 or newer
- Internet access on the first run to download the BERT and GPT-2 model files from Hugging Face

## Run in VS Code

1. Extract the ZIP file.
2. Open the extracted `week-9` folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create and activate a virtual environment (recommended).

   **Windows PowerShell:**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Run the project:
   ```bash
   python main.py
   ```

## Optional arguments

Use a different sentence:

```bash
python main.py --text "The dog chased the ball because it was moving."
```

Choose a different layer, head, focus token, or output directory:

```bash
python main.py --layer 5 --head 3 --focus-token it --output-dir outputs
```

Layer and head indexes start at `0`. The script checks that the selected indexes are valid. If the focus token is not present as an exact token, its attention row is skipped instead of stopping the program.

## What the program does

1. Loads BERT and GPT-2 and tokenizes the same input sentence.
2. Requests the attention weights from every transformer layer.
3. Prints token lists, attention tensor shapes, attention mass above the diagonal, and average attention to the first token in each layer.
4. Prints the selected attention row for the focus token when it is present.
5. Generates heatmaps for a selected head, all heads in a selected layer, and the mean attention of each layer.
6. Saves a side-by-side BERT/GPT-2 heatmap for comparison.

## Generated output files

The `outputs/` directory is created automatically and contains:

- `BERT_single_head.png`
- `BERT_layer5_all_heads.png` (the layer number in the filename changes with `--layer`)
- `BERT_mean_per_layer.png`
- `GPT-2_single_head.png`
- `GPT-2_layer5_all_heads.png` (the layer number in the filename changes with `--layer`)
- `GPT-2_mean_per_layer.png`
- `side_by_side.png`

The exact attention values and heatmap patterns depend on the input text and the pretrained model weights.

## Important observation

GPT-2 uses causal attention, so a token cannot attend to later tokens; its attention mass above the diagonal should be approximately zero. BERT uses bidirectional attention and can attend to tokens on either side, so its mass above the diagonal is generally non-zero.
