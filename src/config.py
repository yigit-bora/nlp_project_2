"""Central reproducible configuration for NLP Project II."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TEST_DATA_PATH = DATA_DIR / "en_tr_test_100.csv"
DEV_DATA_PATH = DATA_DIR / "en_tr_dev_20.csv"

# Reproducibility metadata
OLLAMA_VERSION = "0.35.0"
DATASET_NAME = "wmt/wmt16"
DATASET_CONFIG = "tr-en"
SEED = 42
NUM_CTX = 2048
NUM_PREDICT = 256

# Exact models, parameter sizes, and quantization levels (verified via `ollama show`)
MODELS = {
    "qwen2.5:3b": {
        "short_name": "qwen2.5_3b",
        "parameters": "3.1B",
        "quantization": "Q4_K_M",
        "context_length": 32768,
        "notes": "Multilingual model with strong Turkish support",
    },
    "phi3:mini": {
        "short_name": "phi3_mini",
        "parameters": "3.8B",
        "quantization": "Q4_0",
        "context_length": 131072,
        "notes": "English-centric model with limited Turkish support",
    },
}

TEMPERATURES = [0.1, 0.7, 1.2]

SYSTEM_PROMPT_EN_TO_TR = (
    "You are a professional English-to-Turkish translator. "
    "Translate the given English sentence into accurate, natural Turkish. "
    "Preserve the exact meaning, names, and numbers. "
    "Output ONLY the Turkish translation, with no explanations, quotes, or extra notes."
)

SYSTEM_PROMPT_TR_TO_EN = (
    "You are a professional Turkish-to-English translator. "
    "Translate the given Turkish sentence into accurate, natural English. "
    "Preserve the exact meaning, names, and numbers. "
    "Output ONLY the English translation, with no explanations, quotes, or extra notes."
)
