# NLP Project II: Translation, Paraphrasing, and Metric Evaluation

Scientific evaluation of local open-source LLMs (via **Ollama**) on **English-to-Turkish (`EN→TR`) translation** using **BLEU**, **chrF**, **METEOR**, and **BERTScore** across multiple temperatures.

## Reproducibility Summary

| Setting | Value |
| :--- | :--- |
| **Ollama Version** | `0.35.0` |
| **Model 1 (Multilingual / Strong TR)** | `qwen2.5:3b` (`3.1B`, `Q4_K_M`, `num_ctx=2048`) |
| **Model 2 (English-Centric / Weak TR)** | `phi3:mini` (`3.8B`, `Q4_0`, `num_ctx=2048`) |
| **Dataset** | `wmt/wmt16` (`tr-en`) — 100 test pairs + 20 dev pairs (`seed=42`) |
| **Temperatures** | `0.1`, `0.7`, `1.2` |
| **Fixed Generation Params** | `seed=42`, `num_ctx=2048`, `num_predict=256` |
| **Metrics** | Corpus-level `sacrebleu` BLEU & chrF (with signatures), `nltk` METEOR, `bert-score` (`bert-base-multilingual-cased`) |

## Project Structure

```text
NLP_project_2/
├── data/
│   ├── en_tr_dev_20.csv           # 20 WMT16 validation pairs (prompt tuning only)
│   └── en_tr_test_100.csv         # 100 WMT16 test pairs (final evaluation)
├── src/
│   ├── config.py                  # Central reproducible parameters & prompts
│   ├── prepare_data.py            # Reproducible dataset download & sampling
│   ├── translator.py              # Prompt builder & local Ollama inference
│   ├── metrics.py                 # Corpus & sentence BLEU, chrF, METEOR
│   ├── run_experiments.py         # Full 200-sentence runner (+ --pilot, --reverse)
│   ├── analyze_and_plot.py        # Temperature graphs & error-analysis extractor
│   ├── live_demo.py               # Uncut live tests for video presentation
│   └── defense_experiments.py     # Mini-experiments for defense questions (A1, C2, E1)
├── results/                       # Predictions CSVs, summary JSON/CSV, figures/
├── report/
│   ├── technical_report.md        # Technical report source
│   └── technical_report.pdf       # Final 4-page PDF technical report
├── nlp_project_2.ipynb            # End-to-end walkthrough & live demo notebook
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. (Optional) Re-generate dataset splits
python src/prepare_data.py

# 3. Quick 5-sentence dev pilot
python src/run_experiments.py --pilot

# 4. Run full 100-sentence experiment (2 models x 3 temps) + 50-sentence TR->EN check
python src/run_experiments.py --reverse

# 5. Generate plots & extract error-analysis candidates
python src/analyze_and_plot.py

# 6. Run live tests (for video recording)
python src/live_demo.py
```
