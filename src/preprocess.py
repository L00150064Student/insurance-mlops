"""
STAGE 1 - Data Acquisition & Preprocessing

Reads the raw insurance dataset, validates it and cleans it, then writes
the cleaned file that the training stage uses.

  input : data/raw/insurance.csv
  output: data/processed/insurance_clean.csv

Run:  python src/preprocess.py
"""
import os
import sys

import pandas as pd

RAW_PATH = "data/raw/insurance.csv"
OUT_PATH = "data/processed/insurance_clean.csv"

# The columns we expect, so a changed or broken file is caught straight away
EXPECTED_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
VALID_SEX = {"male", "female"}
VALID_SMOKER = {"yes", "no"}
VALID_REGION = {"northeast", "northwest", "southeast", "southwest"}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw data."""
    df = df.copy()

    # 1. Tidy text columns: remove stray quotes/spaces and make lowercase
    #    (e.g. '"Female "' becomes 'female')
    for col in ["sex", "smoker", "region"]:
        df[col] = df[col].astype(str).str.strip().str.strip('"“”').str.strip().str.lower()

    # 2. Make sure number columns really are numbers (bad values become empty)
    for col in ["age", "bmi", "children", "charges"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Remove rows with missing values and exact duplicate rows
    df = df.dropna().drop_duplicates()

    # 4. Keep only rows with valid categories and sensible ranges
    df = df[df["sex"].isin(VALID_SEX)
            & df["smoker"].isin(VALID_SMOKER)
            & df["region"].isin(VALID_REGION)
            & df["age"].between(18, 100)
            & df["bmi"].between(10, 70)
            & df["children"].between(0, 10)
            & (df["charges"] > 0)]

    df["children"] = df["children"].astype(int)
    return df.reset_index(drop=True)


def main():
    raw = pd.read_csv(RAW_PATH)

    # Validation: stop the pipeline if the file structure is wrong
    missing = set(EXPECTED_COLUMNS) - set(raw.columns)
    if missing:
        sys.exit(f"ERROR: raw data is missing columns: {sorted(missing)}")

    cleaned = clean(raw[EXPECTED_COLUMNS])
    removed = len(raw) - len(cleaned)

    # Validation: stop the pipeline if cleaning threw away too much data
    if len(cleaned) < 0.9 * len(raw):
        sys.exit(f"ERROR: cleaning removed {removed} of {len(raw)} rows (more than 10%)")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    cleaned.to_csv(OUT_PATH, index=False)
    print(f"Raw rows: {len(raw)} | removed: {removed} | clean rows: {len(cleaned)}")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
