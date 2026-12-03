"""Reproducibly fetch and sample WMT16 English-Turkish parallel sentences."""

import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DATA_DIR,
    DATASET_CONFIG,
    DATASET_NAME,
    DEV_DATA_PATH,
    SEED,
    TEST_DATA_PATH,
)


def prepare_datasets(num_test: int = 100, num_dev: int = 20) -> None:
    """Download WMT16 (tr-en), filter clean sentence lengths, and save reproducible splits."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    ds_val = load_dataset(DATASET_NAME, DATASET_CONFIG, split="validation")
    ds_test = load_dataset(DATASET_NAME, DATASET_CONFIG, split="test")

    def to_clean_df(ds) -> pd.DataFrame:
        df = pd.DataFrame(
            [{"en": row["translation"]["en"], "tr": row["translation"]["tr"]} for row in ds]
        )
        mask = df["en"].str.len().between(25, 250) & df["tr"].str.len().between(20, 300)
        return df[mask].reset_index(drop=True)

    df_test = to_clean_df(ds_test).sample(n=num_test, random_state=SEED).reset_index(drop=True)
    df_dev = to_clean_df(ds_val).sample(n=num_dev, random_state=SEED).reset_index(drop=True)

    df_test.to_csv(TEST_DATA_PATH, index=False)
    df_dev.to_csv(DEV_DATA_PATH, index=False)

    print(f"Saved {len(df_test)} test pairs -> {TEST_DATA_PATH}")
    print(f"Saved {len(df_dev)} dev pairs  -> {DEV_DATA_PATH}")


if __name__ == "__main__":
    prepare_datasets()
