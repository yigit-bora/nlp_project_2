# NLP Project II: English-to-Turkish Translation & Metric Evaluation with Local Open-Source LLMs

**Author:** Yiğit Bora Özcan  
**Date:** December 2026  
**Repository:** `https://github.com/yigit-bora/nlp_project_2`

---

## 1. Objective & Experimental Setup (Reproducibility)

This study scientifically evaluates the generative translation capabilities of two similarly sized (~3B–4B) local open-source Large Language Models (LLMs) on **English-to-Turkish (`EN→TR`)** machine translation using standard automatic NLP evaluation metrics rather than subjective human judgment alone. All experiments were executed strictly locally via **Ollama** (no cloud APIs).

### Hardware, Runtime & Fixed Parameters
- **Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM), 15 GB RAM, Ubuntu Linux, Python 3.10.12.
- **Inference Engine:** Ollama `v0.35.0` (`ollama` Python SDK).
- **Dataset:** Hugging Face `wmt/wmt16` (`tr-en`) news translation benchmark.
  - **Evaluation Set (`test`):** 100 source–reference pairs (`data/en_tr_test_100.csv`), filtered to 25–250 English characters and sampled reproducibly with `random_state=42`.
  - **Development Set (`validation`):** 20 pairs (`data/en_tr_dev_20.csv`) used strictly for prompt design to avoid test-set leakage.
- **Fixed Generation Parameters:** `seed = 42`, `num_ctx = 2048`, `num_predict = 256`.
- **Hyperparameter Sweep:** `temperature ∈ {0.1, 0.7, 1.2}` (all other parameters held constant).
- **Repeat-Loop Recovery:** On sentence #74 (`qwen2.5:3b`, `T=0.1`), Ollama aborted with HTTP 500 (`token repeat limit reached`). A single fallback retry with `repeat_penalty = 1.15` was triggered solely on this error without altering normal runs.

### Evaluated Models (Verified via `ollama show`)

| Model Tag | Architecture | Parameters | Quantization | Native Context | Language Training Focus |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen2.5:3b` | `qwen2` | **3.1B** | `Q4_K_M` | 32,768 | Multilingual (strong Turkish support) |
| `phi3:mini` | `phi3` | **3.8B** | `Q4_0` | 131,072 | English-centric (limited Turkish support) |

### Evaluation Metrics & Exact Library Settings
All scores are reported at the **corpus level** on a **0–100 scale**:
- **BLEU (`sacrebleu 2.6.0`):** `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- **chrF (`sacrebleu 2.6.0`):** `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
- **METEOR (`nltk 3.10.4`):** `nltk.translate.meteor_score` over `word_tokenize` lowercased sentences (corpus mean × 100).
- **BERTScore (`bert-score 0.3.13`):** `bert-base-multilingual-cased` (corpus mean F1 × 100, `rescale_with_baseline=False`, CUDA).

---

## 2. Quantitative Results & Hyperparameter Analysis

### Table 1: Main `EN→TR` Evaluation Results (WMT16, N = 100, `seed = 42`)

| Model | Params / Quant | Temp | **BLEU** | **chrF** | **METEOR** | **BERTScore (F1)** | Avg Out Tokens | Total Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:3b`** | `3.1B` / `Q4_K_M` | `0.1` | **10.20** | **41.43** | **35.32** | **79.55** | 38.35 | **54.80** |
| **`qwen2.5:3b`** | `3.1B` / `Q4_K_M` | `0.7` | 8.70 | 39.13 | 31.42 | 78.18 | 39.95 | 57.51 |
| **`qwen2.5:3b`** | `3.1B` / `Q4_K_M` | `1.2` | 7.11 | 37.33 | 28.71 | 76.67 | 41.72 | 61.50 |
| **`phi3:mini`** | `3.8B` / `Q4_0` | `0.1` | 3.13 | 25.88 | 17.01 | 70.78 | 100.09 | 156.55 |
| **`phi3:mini`** | `3.8B` / `Q4_0` | `0.7` | 2.35 | 26.49 | 16.41 | 71.37 | 88.11 | 140.42 |
| **`phi3:mini`** | `3.8B` / `Q4_0` | `1.2` | 3.30 | 26.22 | 15.51 | 70.65 | 100.05 | 417.85 |

![Effect of Temperature on EN-TR Translation Metrics](../results/figures/temperature_vs_metrics.png)

### Determinism vs. Creativity Trade-Off
For **`qwen2.5:3b`**, increasing temperature from `0.1` to `1.2` causes a **strictly monotonic decline across all four metrics**: BLEU drops by `3.09` points (`10.20 → 7.11`), chrF by `4.10` points (`41.43 → 37.33`), METEOR by `6.61` points (`35.32 → 28.71`), and BERTScore by `2.88` points (`79.55 → 76.67`). Because faithful machine translation prioritizes accuracy and lexical precision over creative variety, low temperature (`T = 0.1`) yields the most consistent, reference-aligned translations. At `T = 1.2`, flattening the next-token probability distribution introduces rare words, broken Turkish suffixes, and hallucinations. In contrast, **`phi3:mini`** operates near a quality floor across all temperatures (`BLEU ≈ 2.35–3.30`), so noise from temperature variation produces flat/erratic metric curves while runtime spikes to `417.85s` at `T = 1.2`.

### Model Comparison & Direction Asymmetry (`EN→TR` vs. `TR→EN`)
Despite having **fewer parameters** (`3.1B` vs. `3.8B`), `qwen2.5:3b` outperforms `phi3:mini` by **+7.07 BLEU**, **+15.55 chrF**, **+18.31 METEOR**, and **+8.77 BERTScore** at `T = 0.1`, while running **2.86× faster** (`54.8s` vs. `156.6s`). Two mechanisms explain this gap: (1) `phi3:mini` was predominantly pre-trained on English corpora and often ignores the "output only" instruction by appending English notes, inflating average output length to `100.09` tokens vs. `38.35`; and (2) its 32K English-centric tokenizer fragments Turkish words heavily compared to Qwen's 152K multilingual vocabulary.

To verify language-direction asymmetry empirically, we ran a supplementary **50-sentence `TR→EN`** test at `T = 0.1`:

| Model | Direction (`T=0.1`) | **BLEU** | **chrF** | **METEOR** | **BERTScore** | Avg Prompt Tokens | Avg Out Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` | `TR→EN` (N=50) | **18.85** | **46.96** | **53.22** | **84.26** | 100.86 | 23.82 |
| `phi3:mini` | `TR→EN` (N=50) | **9.34** | **35.11** | **35.40** | **78.46** | 126.40 | 31.80 |

Translating *into* English triples `phi3:mini`'s BLEU (`3.13 → 9.34`) and cuts its output tokens by **3.15×** (`100.09 → 31.80`), confirming that English-centric models suffer far more severely when *generating* Turkish than when *understanding* it.

![Model Comparison at T=0.1](../results/figures/model_comparison_T0_1.png)

---

## 3. Turkish Agglutinative Morphology: Word-Level Metrics vs. chrF & BERTScore

Across every experimental condition, there is a dramatic gap between word-level **BLEU** (`10.20`) and character-level **chrF** (`41.43`) or semantic **BERTScore** (`79.55`). Turkish is an **agglutinative language** in which grammatical tense, person, case, possession, and politeness are encoded via chains of suffixes attached to a single root.

- **Why BLEU & METEOR struggle on Turkish:** Under exact surface-form matching, two semantically identical or near-identical words with different suffixes (e.g., *ailenize* vs. *aile*, *ayırın* vs. *ayır*, *Süper Lig'de* vs. *Super Lig'te*) register **zero word-level overlap**, breaking both unigram and higher-order n-gram matches. Moreover, NLTK's METEOR stemmer and WordNet synonym lookup are English-centric, so Turkish inflectional variants receive no stemming or synonym credit.
- **Why chrF is better suited:** Character 6-grams (`nc:6`) capture shared stems and partial suffix overlap even when inflectional endings differ.
- **Role and risk of BERTScore:** Multilingual contextual embeddings (`bert-base-multilingual-cased`) bridge lexical paraphrases and morphological variation, but—as shown in Examples 4 and 5 below—can assign deceptively high scores to factually wrong or degenerate outputs.

---

## 4. Qualitative Error Analysis: 5 Examples Where Metrics Disagree with Human Judgment

All five examples are drawn from `qwen2.5:3b` (`T = 0.1`, `data/en_tr_test_100.csv`).

### Example 1 — Valid Translation Harshly Penalized by BLEU (ID 8)
- **Source (EN):** `9) Spare time for your family and your friends,`
- **Reference (TR):** `9) Ailenize ve arkadaşlarınıza zaman ayırın,`
- **Prediction (TR):** `9) Aile ve arkadaşlarla zaman ayır,`
- **Scores:** `BLEU = 13.89` | `METEOR = 46.50` | `chrF = 61.38` | `BERTScore = 87.93`
- **Analysis:** The translation is natural and preserves the full meaning, differing only in register (informal singular imperative *ayır* vs. formal plural *ayırın*) and case suffixes. BLEU collapses to `13.89` due to surface suffix mismatch, whereas chrF (`61.38`) and BERTScore (`87.93`) align much better with human judgment.

### Example 2 — Near-Accurate News Sentence Underestimated by BLEU (ID 27)
- **Source (EN):** `Beşiktaş won 12 of the last 15 matches it played in the Super League.`
- **Reference (TR):** `Beşiktaş, Süper Lig'de yaptığı son 15 maçın 12'sini kazandı.`
- **Prediction (TR):** `Beşiktaş, Super Lig'te oynadığı son 15 maçın 12'ünü kazandı.`
- **Scores:** `BLEU = 20.50` | `METEOR = 61.13` | `chrF = 64.47` | `BERTScore = 94.08`
- **Analysis:** *oynadığı* ("played") is an even more literal, completely valid choice than the reference's *yaptığı*. Only a missing umlaut (`Super`) and a minor vowel-harmony suffix error (`12'ünü`) occur, yet BLEU drops to `20.50` while BERTScore (`94.08`) reflects the high semantic fidelity.

### Example 3 — Clause Reordering & Abbreviation Expansion Penalized by BLEU (ID 28)
- **Source (EN):** `The U.S. President and First Lady Michelle Obama will also host Xi and his wife Peng Liyuan at a state dinner that evening, after the two leaders have engaged in bilateral talks.`
- **Reference (TR):** `İki devlet başkanının ikili görüşmelerinin ardından ABD Başkanı ve First Lady Michelle Obama, Xi ile eşi Peng Liyuan'ın şerefine bir akşam yemeği verecekler.`
- **Prediction (TR):** `Amerika Birleşik Devletleri Başkanı ve İlk Lady Michelle Obama, geceye kadar iki liderin ortak görüşmelerinden sonra Xi ve eşi Peng Liyuan'ı bir devlet yemeğinde karşılayacaklar.`
- **Scores:** `BLEU = 12.99` | `METEOR = 40.56` | `chrF = 50.00` | `BERTScore = 85.12`
- **Analysis:** Expanding *ABD* to *Amerika Birleşik Devletleri* and keeping the English clause order destroys 4-gram overlap (`BLEU = 12.99`), even though a human reader easily extracts the complete news event.

### Example 4 — Geographic Hallucination Masked by High BERTScore (ID 17)
- **Source (EN):** `Mehmet Tütüncü is responsible for Turkey, the Middle East, North Africa and Turkic Republics.`
- **Reference (TR):** `Mehmet Tütüncü, Türkiye Ortadoğu, K.Afrika ve Türki Cumhuriyetlerden sorumlu.`
- **Prediction (TR):** `Mehmet Tütüncü Türkiye, Orta Doğu, Akdeniz ve Türk Cumhuriyetleri için sorumludur.`
- **Scores:** `BLEU = 7.77` | `METEOR = 39.31` | `chrF = 59.36` | `BERTScore = 86.91`
- **Analysis:** The model **hallucinated a geographic entity**, replacing *"North Africa"* (`K.Afrika`) with *"Mediterranean"* (`Akdeniz`). Because *Akdeniz* and *Afrika* share dense regional context in mBERT's embedding space, BERTScore awards a deceptively high `86.91`—demonstrating that a high BERTScore is **not** always a guarantee of factual accuracy.

### Example 5 — Severe Repetition Loop Overrated by chrF, METEOR & BERTScore (ID 82)
- **Source (EN):** `The most exciting moment was the moment in which Kılıçdaroğlu entered the hall with his wife Selvi Kılıçdaroğlu.`
- **Reference (TR):** `En heyecanlı an, Kılıçdaroğlu'nun eşi Selvi Kılıçdaroğlu ile birlikte salona girdiği anıydı.`
- **Prediction (TR):** `En heyecanlı momkenin, Kılıçdaroğlu adlı kişi eşi Selvi Kılıçdaroğlu ile birlikte haldeye girerken olduğunu olduğunu olduğunu olduğunu olduğunu bildiğimiz wasıt olduğunu.`
- **Scores:** `BLEU = 18.88` | `METEOR = 57.75` | `chrF = 58.65` | `BERTScore = 80.87`
- **Analysis:** Despite collapsing into non-words (`momkenin`, `haldeye`, `wasıt`) and a 5× repetition loop (`olduğunu`), chrF (`58.65`), METEOR (`57.75`), and BERTScore (`80.87`) all remain artificially high because proper nouns (*Kılıçdaroğlu*, *Selvi Kılıçdaroğlu*) and common substrings match. Human judgment rates this output as unusable.

---

## 5. Conclusion

Our reproducible local evaluation demonstrates three core principles of modern NLP evaluation: (1) **pre-training language coverage and tokenizer efficiency outweigh raw parameter count** (`qwen2.5:3b` beats the larger `phi3:mini` by over 3× in BLEU and 2.8× in speed on `EN→TR`); (2) **low temperature (`T = 0.1`) is optimal for faithful translation**, whereas higher temperatures degrade all metrics monotonically; and (3) **no single automatic metric is sufficient for Turkish**—combining character-level **chrF**, semantic **BERTScore**, and targeted human inspection is essential to catch both overly harsh suffix penalties and dangerous semantic hallucinations.
