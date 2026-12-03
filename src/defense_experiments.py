"""Targeted mini-experiments to answer Defense Questions with live empirical evidence.

Includes:
- A1: Prompt constraint ablation (with vs. without 'Output ONLY the Turkish translation...')
- C2: High-temperature repeatability test (T=1.2 across 3 runs with different seeds vs fixed seed)
- E1: Tokenization & speed ratio (English vs Turkish token counts from Ollama telemetry)
"""

import argparse
import sys
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import NUM_CTX, NUM_PREDICT, RESULTS_DIR, SEED
from translator import translate_sentence


def exp_a1_prompt_ablation(model_name: str = "phi3:mini") -> None:
    """Show what happens when removing the 'Output ONLY...' constraint line from the system prompt."""
    sentence = "The value of these projects is estimated at around 400 billion dollars."
    print("=" * 75)
    print(f"DEFENSE EXP A1: System Prompt Line Ablation ({model_name})")
    print("=" * 75)

    res_full = translate_sentence(model_name, sentence, temperature=0.1)
    print("\n[WITH 'Output ONLY...' line] Raw output:")
    print(res_full["raw_output"])

    # Remove the strict output-only instruction
    weak_system = (
        "You are a professional English-to-Turkish translator. "
        "Translate the given English sentence into accurate, natural Turkish."
    )
    resp_weak = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": weak_system},
            {"role": "user", "content": f"Translate the following English sentence into Turkish:\n{sentence}"},
        ],
        options={"temperature": 0.1, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
    )
    print("\n[WITHOUT 'Output ONLY...' line] Raw output:")
    print(resp_weak["message"]["content"])


def exp_c2_high_temp_repeatability(model_name: str = "qwen2.5:3b") -> None:
    """Check whether T=1.2 gives the same translation twice (unfixed vs fixed seed)."""
    sentence = "We are the people who are obliged to always tell the truth."
    print("\n" + "=" * 75)
    print(f"DEFENSE EXP C2: Repeatability at T=1.2 ({model_name})")
    print("=" * 75)

    print("\n--- Different seeds (simulating unfixed sampling at T=1.2) ---")
    for s in [1, 2, 3]:
        res = translate_sentence(model_name, sentence, temperature=1.2, seed=s)
        print(f"  seed={s}: {res['prediction']}")

    print("\n--- Fixed seed=42 (reproducible sampling at T=1.2) ---")
    for run in [1, 2]:
        res = translate_sentence(model_name, sentence, temperature=1.2, seed=SEED)
        print(f"  run {run} (seed=42): {res['prediction']}")


def exp_e1_tokenization_ratio() -> None:
    """Compare average output tokens & latency between EN->TR and TR->EN if results exist."""
    print("\n" + "=" * 75)
    print("DEFENSE EXP E1: Turkish vs English Token Count & Speed Comparison")
    print("=" * 75)

    en_tr_path = RESULTS_DIR / "summary_metrics.csv"
    tr_en_path = RESULTS_DIR / "reverse_tr_en_summary.csv"
    if not en_tr_path.exists() or not tr_en_path.exists():
        print("Run `python src/run_experiments.py --reverse` first to generate EN->TR and TR->EN summaries.")
        return

    df_en_tr = pd.read_csv(en_tr_path)
    df_en_tr = df_en_tr[df_en_tr["temperature"] == 0.1]
    df_tr_en = pd.read_csv(tr_en_path)

    merged = pd.concat([df_en_tr, df_tr_en], ignore_index=True)
    cols = ["model", "direction", "bleu", "chrf", "meteor", "avg_output_tokens", "avg_elapsed_sec"]
    print(merged[cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Run Defense Question mini-experiments.")
    parser.add_argument("--exp", choices=["all", "a1", "c2", "e1"], default="all")
    args = parser.parse_args()

    if args.exp in ("all", "a1"):
        exp_a1_prompt_ablation()
    if args.exp in ("all", "c2"):
        exp_c2_high_temp_repeatability()
    if args.exp in ("all", "e1"):
        exp_e1_tokenization_ratio()


if __name__ == "__main__":
    main()
