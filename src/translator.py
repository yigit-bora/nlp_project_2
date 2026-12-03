"""Prompt construction and local Ollama inference utilities."""

import time
from typing import Dict, Any
import ollama

from config import (
    NUM_CTX,
    NUM_PREDICT,
    SEED,
    SYSTEM_PROMPT_EN_TO_TR,
    SYSTEM_PROMPT_TR_TO_EN,
)


def build_messages(source_text: str, direction: str = "en-tr") -> list[dict[str, str]]:
    """Build chat messages for translation."""
    if direction == "en-tr":
        system_prompt = SYSTEM_PROMPT_EN_TO_TR
        user_prompt = f"Translate the following English sentence into Turkish:\n{source_text}"
    elif direction == "tr-en":
        system_prompt = SYSTEM_PROMPT_TR_TO_EN
        user_prompt = f"Translate the following Turkish sentence into English:\n{source_text}"
    else:
        raise ValueError(f"Unsupported translation direction: {direction}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def clean_translation(raw_text: str) -> str:
    """Clean minor formatting artifacts (extra newlines or surrounding quotes)."""
    text = raw_text.strip()
    # Keep only the first non-empty line if the model adds trailing notes/explanations
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        text = lines[0]
    # Strip matching outer quotes if the model wrapped the entire sentence
    if len(text) >= 2 and ((text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")):
        text = text[1:-1].strip()
    return text


def translate_sentence(
    model_name: str,
    source_text: str,
    temperature: float,
    direction: str = "en-tr",
    seed: int = SEED,
    num_ctx: int = NUM_CTX,
    num_predict: int = NUM_PREDICT,
) -> Dict[str, Any]:
    """Call local Ollama model and return cleaned translation + telemetry."""
    messages = build_messages(source_text, direction=direction)

    options = {
        "temperature": temperature,
        "seed": seed,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }

    t0 = time.perf_counter()
    try:
        response = ollama.chat(model=model_name, messages=messages, options=options)
    except ollama.ResponseError as e:
        # Retry once with a mild repeat_penalty if Ollama aborts due to a repetition loop
        if "repeat limit" in str(e).lower():
            retry_options = {**options, "repeat_penalty": 1.15}
            try:
                response = ollama.chat(model=model_name, messages=messages, options=retry_options)
            except ollama.ResponseError:
                elapsed_sec = time.perf_counter() - t0
                return {
                    "raw_output": f"[ERROR: {e}]",
                    "prediction": "",
                    "elapsed_sec": round(elapsed_sec, 4),
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                }
        else:
            raise
    elapsed_sec = time.perf_counter() - t0

    raw_output = response["message"]["content"]
    cleaned_output = clean_translation(raw_output)

    return {
        "raw_output": raw_output,
        "prediction": cleaned_output,
        "elapsed_sec": round(elapsed_sec, 4),
        "prompt_tokens": response.get("prompt_eval_count", 0),
        "output_tokens": response.get("eval_count", 0),
    }
