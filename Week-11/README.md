WEEK 11 - GENERATIVE AI PROGRAMMING PRACTICAL
Experiment 11: Temperature, top-k and top-p sampling

PROJECT FILES
- app.py              FastAPI server and live sampling demo
- evalkit.py          Model loading, prompt generation and answer labels
- golden.json         Ten DSA / refusal / multilingual evaluation questions
- static/index.html   Browser interface
- sweep.py            Sampling sweep across five settings
- review.py           Optional reviewer-label summary
- requirements.txt    Python dependencies
- sweep_raw.csv       Supplied 90-row sampling results
- sweep_summary.csv   Supplied sampling summary
- pass_rate.png       Supplied pass-rate chart

RECOMMENDED PYTHON VERSION
Python 3.10 to 3.12. Python 3.12 is recommended for this setup.

RUN THE WEB DEMO (WINDOWS POWERSHELL)
1. Open this week-11 folder in VS Code.
2. Open Terminal and run these commands separately:

   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python -m uvicorn app:app --reload

3. Wait for the terminal to display "Model ready." and the Uvicorn startup message.
4. Open http://127.0.0.1:8000 in a browser.
5. Keep the terminal running while using the web page. Press Ctrl+C to stop the server.

FIRST RUN
The application downloads Qwen/Qwen2.5-0.5B-Instruct from Hugging Face when the server starts.
Internet access is required for the first download. The model runs on CPU by default and may
respond more slowly than a GPU system.

USING THE WEB PAGE
- Select a golden-set question or type a question of your own.
- Choose Greedy, Temperature, Top-k and Top-p settings.
- Click "Show next-token probabilities" to inspect candidate tokens and whether each is kept.
- Click "Generate 3 answers" to compare outputs using seeds 0, 1 and 2.

RUN THE OFFLINE SAMPLING EVALUATION
Stop the web server with Ctrl+C, then run one of the following from this folder:

   python sweep.py --quick    # 45 generated answers using the first five questions
   python sweep.py            # full 90-answer sweep using all ten questions

The sweep writes/overwrites sweep_raw.csv, sweep_summary.csv and pass_rate.png.
The ZIP already contains a supplied set of these result files. Keep a backup before rerunning
if you need to preserve the supplied results.

OPTIONAL HUMAN REVIEW
After filling the reviewed_label column in sweep_raw.csv, run:

   python review.py

This compares reviewer labels with the rule-based labels.

NOTES
- Run commands from the week-11 project root so golden.json and static/index.html are found.
- Do not reuse another week's virtual environment; this project has its own .venv folder.
- The source code from the supplied ZIP has been retained as provided.
