"""Audit the frozen dataset and produce B data artifacts."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.b1_framingham.data import load_dataset, natural_missingness_report
from src.b1_framingham.split import make_train_test_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "framingham.csv")
    args = parser.parse_args()

    X, y = load_dataset(args.data)
    split = make_train_test_split(X, y, test_size=0.2, random_state=42)
    table_dir = ROOT / "results" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    missing = natural_missingness_report(X)
    missing.to_csv(table_dir / "natural_missingness.csv")
    overview = pd.DataFrame(
        {
            "metric": ["rows", "columns", "features", "duplicates", "positive_count", "positive_rate"],
            "value": [
                len(X),
                len(X.columns) + 1,
                len(X.columns),
                int(X.join(y).duplicated().sum()),
                int(y.sum()),
                float(y.mean()),
            ],
        }
    )
    overview.to_csv(table_dir / "dataset_overview.csv", index=False)

    audit = {
        "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "rows": len(X),
        "features": len(X.columns),
        "natural_missing_cells": int(X.isna().sum().sum()),
        "train_rows": len(split["X_train"]),
        "test_rows": len(split["X_test"]),
        "positive_count": int(y.sum()),
        "positive_rate": float(y.mean()),
    }
    (table_dir / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
