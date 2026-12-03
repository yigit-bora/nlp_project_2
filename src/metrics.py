"""Evaluation metrics: corpus-level and sentence-level BLEU, chrF, METEOR, and BERTScore."""

from typing import List, Dict, Any
import sacrebleu
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score

BERTSCORE_MODEL = "bert-base-multilingual-cased"
_BERT_SCORER = None


def _get_bert_scorer():
    """Lazily initialize a single multilingual BERTScorer instance on GPU if available."""
    global _BERT_SCORER
    if _BERT_SCORER is None:
        import torch
        from bert_score import BERTScorer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _BERT_SCORER = BERTScorer(
            model_type=BERTSCORE_MODEL,
            lang="tr",
            rescale_with_baseline=False,
            device=device,
        )
    return _BERT_SCORER


def compute_bertscore(predictions: List[str], references: List[str]) -> Dict[str, Any]:
    """Compute corpus mean and per-sentence BERTScore F1 (0-100 scale)."""
    scorer = _get_bert_scorer()
    # Replace empty strings with a single space so bert-score doesn't fail on empty predictions
    safe_preds = [p if p and p.strip() else " " for p in predictions]
    safe_refs = [r if r and r.strip() else " " for r in references]
    _, _, f1 = scorer.score(safe_preds, safe_refs, batch_size=32)
    f1_list = [round(float(x) * 100.0, 2) for x in f1]
    mean_f1 = round(sum(f1_list) / len(f1_list), 2) if f1_list else 0.0
    return {
        "bertscore_f1": mean_f1,
        "sent_bertscore_f1": f1_list,
        "bertscore_model": f"{BERTSCORE_MODEL} (F1, 0-100 scale)",
    }


def compute_corpus_metrics(
    predictions: List[str],
    references: List[str],
    include_bertscore: bool = True,
) -> Dict[str, Any]:
    """Compute corpus-level BLEU, chrF (sacrebleu), METEOR (NLTK), and optional BERTScore.

    Returns scores on a 0-100 scale along with exact sacrebleu signatures for reproducibility.
    """
    bleu_metric = sacrebleu.metrics.BLEU()
    chrf_metric = sacrebleu.metrics.CHRF()

    bleu_res = bleu_metric.corpus_score(predictions, [references])
    chrf_res = chrf_metric.corpus_score(predictions, [references])

    # NLTK METEOR operates on tokenized sentences; corpus score is mean across sentences (0-100 scale)
    meteor_scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = word_tokenize(pred.lower())
        ref_tokens = word_tokenize(ref.lower())
        score = meteor_score([ref_tokens], pred_tokens) * 100.0
        meteor_scores.append(score)

    avg_meteor = sum(meteor_scores) / len(meteor_scores) if meteor_scores else 0.0

    result = {
        "bleu": round(bleu_res.score, 2),
        "bleu_bp": round(bleu_res.bp, 4),
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf": round(chrf_res.score, 2),
        "chrf_signature": str(chrf_metric.get_signature()),
        "meteor": round(avg_meteor, 2),
        "meteor_library": "nltk.translate.meteor_score (word_tokenize, lowercased, 0-100 scale)",
    }

    if include_bertscore:
        bs = compute_bertscore(predictions, references)
        result["bertscore"] = bs["bertscore_f1"]
        result["bertscore_model"] = bs["bertscore_model"]
        result["_sent_bertscore"] = bs["sent_bertscore_f1"]

    return result


def compute_sentence_metrics(prediction: str, reference: str) -> Dict[str, float]:
    """Compute sentence-level BLEU, chrF, and METEOR (0-100 scale) for error analysis."""
    bleu_val = sacrebleu.sentence_bleu(prediction, [reference]).score
    chrf_val = sacrebleu.sentence_chrf(prediction, [reference]).score

    pred_tokens = word_tokenize(prediction.lower())
    ref_tokens = word_tokenize(reference.lower())
    meteor_val = meteor_score([ref_tokens], pred_tokens) * 100.0

    return {
        "sent_bleu": round(bleu_val, 2),
        "sent_chrf": round(chrf_val, 2),
        "sent_meteor": round(meteor_val, 2),
    }
