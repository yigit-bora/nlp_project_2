"""Live test script for the video presentation (uncut execution).

Covers all three required Live Tests from the project specification:
1. Same 5 sentences translated at two different temperatures (0.1 vs 1.2) with live metrics.
2. One example from our dataset where metrics disagree with human judgment.
3. Three brand-new sentences NOT in the dataset (including an idiom and technical term).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, TEST_DATA_PATH
from metrics import compute_corpus_metrics, compute_sentence_metrics
from translator import translate_sentence


NEW_SENTENCES = [
    {
        "category": "Everyday / News",
        "en": "The municipality announced that public transportation will be free during the national holiday.",
        "expected_note": "Standard news sentence; qwen2.5:3b should handle cleanly.",
    },
    {
        "category": "English Idiom (Expected Failure)",
        "en": "After missing the deadline twice, the project manager finally decided to bite the bullet and tell the client.",
        "expected_note": "Idiom 'bite the bullet' often gets translated literally ('kurşunu ısırmak') by small LLMs.",
    },
    {
        "category": "Technical / NLP Term",
        "en": "Aggressive 4-bit quantization reduces memory footprint but may degrade agglutinative suffix generation.",
        "expected_note": "Domain-specific technical terminology ('quantization', 'agglutinative suffix').",
    },
]


def live_test_1_two_temperatures(model_name: str = "qwen2.5:3b", temps=(0.1, 1.2)) -> None:
    """Translate the same 5 dataset sentences at two temperatures and compute metrics live."""
    print("=" * 75)
    print(f"LIVE TEST 1: 5 Sentences at T={temps[0]} vs T={temps[1]} ({model_name})")
    print("=" * 75)

    df = pd.read_csv(TEST_DATA_PATH).head(5)
    for temp in temps:
        preds, refs = [], []
        print(f"\n--- Temperature = {temp} ---")
        for i, row in df.iterrows():
            res = translate_sentence(model_name, row["en"], temperature=temp)
            sm = compute_sentence_metrics(res["prediction"], row["tr"])
            preds.append(res["prediction"])
            refs.append(row["tr"])
            print(f"\n[{i}] EN:   {row['en']}")
            print(f"    REF:  {row['tr']}")
            print(f"    PRED: {res['prediction']}")
            print(f"    Sent Metrics -> BLEU={sm['sent_bleu']} | chrF={sm['sent_chrf']} | METEOR={sm['sent_meteor']} ({res['elapsed_sec']}s)")

        cm = compute_corpus_metrics(preds, refs)
        print(f"\n>>> Corpus (5 sent) @ T={temp}: BLEU={cm['bleu']} | chrF={cm['chrf']} | METEOR={cm['meteor']}")


def live_test_2_metric_disagreement() -> None:
    """Display a saved example where automatic metrics disagree with human judgment."""
    print("\n" + "=" * 75)
    print("LIVE TEST 2: Example Where Metrics Disagree with Human Judgment")
    print("=" * 75)

    cand_path = RESULTS_DIR / "candidates_bleu_vs_chrf.csv"
    if not cand_path.exists():
        print(f"Run experiments and analyze_and_plot.py first to populate {cand_path.name}.")
        return

    df = pd.read_csv(cand_path)
    row = df.iloc[0]
    print(f"Sentence ID: {row['id']}")
    print(f"EN (Source):     {row['source']}")
    print(f"TR (Reference):  {row['reference']}")
    print(f"TR (Prediction): {row['prediction']}")
    print(f"Metrics -> BLEU={row['sent_bleu']} | chrF={row['sent_chrf']} | METEOR={row['sent_meteor']}")
    print("Why they disagree: Discuss Turkish suffix/word-choice differences vs semantic adequacy.")


def live_test_3_new_sentences(models=("qwen2.5:3b", "phi3:mini"), temperature: float = 0.1) -> None:
    """Translate 3 unseen sentences (including idiom & technical term) live."""
    print("\n" + "=" * 75)
    print(f"LIVE TEST 3: 3 New Unseen Sentences (T={temperature})")
    print("=" * 75)

    for idx, item in enumerate(NEW_SENTENCES, start=1):
        print(f"\n[{idx}] Category: {item['category']}")
        print(f"    EN: {item['en']}")
        print(f"    Note: {item['expected_note']}")
        for model in models:
            res = translate_sentence(model, item["en"], temperature=temperature)
            print(f"    -> {model}: {res['prediction']} ({res['elapsed_sec']}s, {res['output_tokens']} tok)")


def main():
    parser = argparse.ArgumentParser(description="Run Live Tests for Video Presentation.")
    parser.add_argument("--model", default="qwen2.5:3b", help="Primary model for Live Test 1.")
    parser.add_argument("--part", choices=["all", "1", "2", "3"], default="all")
    args = parser.parse_args()

    if args.part in ("all", "1"):
        live_test_1_two_temperatures(model_name=args.model)
    if args.part in ("all", "2"):
        live_test_2_metric_disagreement()
    if args.part in ("all", "3"):
        live_test_3_new_sentences()


if __name__ == "__main__":
    main()
