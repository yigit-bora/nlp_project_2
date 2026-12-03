"""Main experiment runner for NLP Project II.

Runs English -> Turkish translation on 200 WMT16 test sentences across:
- Models: qwen2.5:3b (Q4_K_M) and phi3:mini (Q4_0)
- Temperatures: 0.1, 0.7, 1.2 (fixed seed=42, num_ctx=2048)

Also supports:
- `--pilot`: quick 5-sentence validation on dev set before full run
- `--reverse`: 50-sentence Turkish -> English check at T=0.1 (for Defense Question G3)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DEV_DATA_PATH,
    MODELS,
    NUM_CTX,
    NUM_PREDICT,
    OLLAMA_VERSION,
    RESULTS_DIR,
    SEED,
    TEMPERATURES,
    TEST_DATA_PATH,
)
from metrics import compute_corpus_metrics, compute_sentence_metrics
from translator import translate_sentence


def run_single_condition(
    df: pd.DataFrame,
    model_name: str,
    temperature: float,
    direction: str = "en-tr",
    out_csv: Path | None = None,
    force: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Run translation for one (model, temperature, direction) condition."""
    src_col, ref_col = ("en", "tr") if direction == "en-tr" else ("tr", "en")

    if out_csv and out_csv.exists() and not force:
        existing = pd.read_csv(out_csv)
        if len(existing) == len(df):
            print(f"[SKIP] Already completed: {out_csv.name} ({len(existing)} rows)")
            preds = existing["prediction"].fillna("").astype(str).tolist()
            refs = existing["reference"].fillna("").astype(str).tolist()
            corpus = compute_corpus_metrics(preds, refs, include_bertscore=True)
            sent_bs = corpus.pop("_sent_bertscore", None)
            if sent_bs is not None and "sent_bertscore" not in existing.columns:
                existing["sent_bertscore"] = sent_bs
                existing.to_csv(out_csv, index=False)
            corpus.update({
                "model": model_name,
                "parameters": MODELS[model_name]["parameters"],
                "quantization": MODELS[model_name]["quantization"],
                "direction": direction,
                "temperature": temperature,
                "num_samples": len(existing),
                "avg_elapsed_sec": round(existing["elapsed_sec"].mean(), 4),
                "avg_prompt_tokens": round(existing["prompt_tokens"].mean(), 2),
                "avg_output_tokens": round(existing["output_tokens"].mean(), 2),
                "total_elapsed_sec": round(existing["elapsed_sec"].sum(), 2),
            })
            return existing, corpus

    rows = []
    desc = f"{model_name} | {direction} | T={temperature}"
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        source = str(row[src_col])
        reference = str(row[ref_col])

        res = translate_sentence(
            model_name=model_name,
            source_text=source,
            temperature=temperature,
            direction=direction,
            seed=SEED,
            num_ctx=NUM_CTX,
            num_predict=NUM_PREDICT,
        )
        sent_m = compute_sentence_metrics(res["prediction"], reference)

        rows.append({
            "id": idx,
            "source": source,
            "reference": reference,
            "prediction": res["prediction"],
            "raw_output": res["raw_output"],
            "elapsed_sec": res["elapsed_sec"],
            "prompt_tokens": res["prompt_tokens"],
            "output_tokens": res["output_tokens"],
            **sent_m,
        })

    pred_df = pd.DataFrame(rows)
    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(out_csv, index=False)

    corpus = compute_corpus_metrics(
        pred_df["prediction"].tolist(),
        pred_df["reference"].tolist(),
        include_bertscore=True,
    )
    sent_bs = corpus.pop("_sent_bertscore", None)
    if sent_bs is not None:
        pred_df["sent_bertscore"] = sent_bs
        if out_csv:
            pred_df.to_csv(out_csv, index=False)
    corpus.update({
        "model": model_name,
        "parameters": MODELS[model_name]["parameters"],
        "quantization": MODELS[model_name]["quantization"],
        "direction": direction,
        "temperature": temperature,
        "num_samples": len(pred_df),
        "avg_elapsed_sec": round(pred_df["elapsed_sec"].mean(), 4),
        "avg_prompt_tokens": round(pred_df["prompt_tokens"].mean(), 2),
        "avg_output_tokens": round(pred_df["output_tokens"].mean(), 2),
        "total_elapsed_sec": round(pred_df["elapsed_sec"].sum(), 2),
    })
    return pred_df, corpus


def main():
    parser = argparse.ArgumentParser(description="Run NLP Project II translation experiments.")
    parser.add_argument("--pilot", action="store_true", help="Run quick 5-sentence pilot on dev set.")
    parser.add_argument("--reverse", action="store_true", help="Also run 50-sentence TR->EN comparison at T=0.1.")
    parser.add_argument("--force", action="store_true", help="Re-run even if CSV already exists.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.pilot:
        df_dev = pd.read_csv(DEV_DATA_PATH).head(5)
        print("=== PILOT RUN (5 dev sentences, T=0.1) ===")
        for model_name in MODELS:
            pred_df, summary = run_single_condition(
                df_dev, model_name, temperature=0.1, direction="en-tr"
            )
            print(f"\nModel: {model_name} | BLEU={summary['bleu']} | chrF={summary['chrf']} | METEOR={summary['meteor']} | avg_sec={summary['avg_elapsed_sec']}")
            for _, r in pred_df.iterrows():
                print(f"  EN:   {r['source']}")
                print(f"  REF:  {r['reference']}")
                print(f"  PRED: {r['prediction']}  (BLEU={r['sent_bleu']}, chrF={r['sent_chrf']}, METEOR={r['sent_meteor']})")
        return

    df_test = pd.read_csv(TEST_DATA_PATH)
    print(f"Loaded {len(df_test)} test pairs from {TEST_DATA_PATH.name}")
    print(f"Ollama v{OLLAMA_VERSION} | seed={SEED} | num_ctx={NUM_CTX} | num_predict={NUM_PREDICT}")

    summaries = []
    for model_name, meta in MODELS.items():
        short = meta["short_name"]
        for temp in TEMPERATURES:
            out_csv = RESULTS_DIR / f"preds_{short}_en_tr_T{str(temp).replace('.', '_')}.csv"
            _, summary = run_single_condition(
                df_test,
                model_name=model_name,
                temperature=temp,
                direction="en-tr",
                out_csv=out_csv,
                force=args.force,
            )
            summaries.append(summary)
            print(
                f"-> {model_name} T={temp}: BLEU={summary['bleu']} | "
                f"chrF={summary['chrf']} | METEOR={summary['meteor']} | "
                f"time={summary['total_elapsed_sec']}s"
            )

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(RESULTS_DIR / "summary_metrics.csv", index=False)
    with open(RESULTS_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    print("\n=== MAIN EN->TR SUMMARY ===")
    print(summary_df[["model", "temperature", "bleu", "chrf", "meteor", "avg_elapsed_sec", "avg_output_tokens"]].to_string(index=False))

    if args.reverse:
        df_rev = df_test.head(50)
        rev_summaries = []
        for model_name, meta in MODELS.items():
            short = meta["short_name"]
            out_csv = RESULTS_DIR / f"preds_{short}_tr_en_T0_1.csv"
            _, summary = run_single_condition(
                df_rev,
                model_name=model_name,
                temperature=0.1,
                direction="tr-en",
                out_csv=out_csv,
                force=args.force,
            )
            rev_summaries.append(summary)
        rev_df = pd.DataFrame(rev_summaries)
        rev_df.to_csv(RESULTS_DIR / "reverse_tr_en_summary.csv", index=False)
        print("\n=== REVERSE TR->EN (50 sentences, T=0.1) SUMMARY ===")
        print(rev_df[["model", "direction", "bleu", "chrf", "meteor", "avg_elapsed_sec", "avg_output_tokens"]].to_string(index=False))


if __name__ == "__main__":
    main()
