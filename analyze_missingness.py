"""Generate member-B missingness tables and figures."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.b1_framingham.data import KEY_CONTINUOUS_COLUMNS, load_dataset, natural_missingness_report
from src.b1_framingham.missingness import make_missing_mask
from src.b1_framingham.split import make_train_test_split


def main() -> None:
    table_dir = ROOT / "results" / "tables"
    figure_dir = ROOT / "results" / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(ROOT / "data" / "raw" / "framingham.csv")
    split = make_train_test_split(X, y, test_size=0.2, random_state=42)

    natural_missingness_report(X).to_csv(table_dir / "natural_missingness.csv")
    rows = []
    key_rows = []
    for rate in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        for split_name in ("train", "test"):
            split_X = split[f"X_{split_name}"]
            for pattern in ("mcar", "concentrated"):
                if pattern == "concentrated" and rate > 0.4:
                    continue
                seed = 42 if split_name == "train" else 43
                mask, stats = make_missing_mask(split_X, rate, pattern, seed)
                rows.append(
                    {
                        "split": split_name,
                        "set_rate": rate,
                        "pattern": stats["pattern"],
                        "observable_count": stats["observable_count"],
                        "n_masked": stats["n_masked"],
                        "actual_added_rate": stats["actual_added_rate"],
                    }
                )
                for column, key_stats in stats["key_feature_stats"].items():
                    key_rows.append(
                        {
                            "split": split_name,
                            "set_rate": rate,
                            "pattern": stats["pattern"],
                            "feature": column,
                            **key_stats,
                        }
                    )

    pd.DataFrame(rows).to_csv(table_dir / "missing_pattern_comparison.csv", index=False)
    pd.DataFrame(key_rows).to_csv(table_dir / "concentrated_key_feature_stats.csv", index=False)

    natural = natural_missingness_report(X)
    fig, ax = plt.subplots(figsize=(10, 5))
    natural["missing_rate"].sort_values().plot(kind="barh", ax=ax, color="#4C78A8")
    ax.set_xlabel("Natural missingness rate")
    ax.set_ylabel("Feature")
    ax.set_title("Natural missingness by feature")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "natural_missingness.png", dpi=180)
    plt.close(fig)

    comparison = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for split_name in ("train", "test"):
        subset = comparison[
            (comparison["split"] == split_name)
            & (comparison["pattern"] == "concentrated")
        ].sort_values("set_rate")
        ax.plot(
            subset["set_rate"],
            subset["actual_added_rate"],
            marker="o",
            label=f"{split_name} concentrated",
        )
    ax.plot([0.1, 0.9], [0.1, 0.9], "--", color="gray", label="target")
    ax.set_xlabel("Set missing rate")
    ax.set_ylabel("Actual added missing rate")
    ax.set_title("Concentrated-mask actual rate in frozen split")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "missing_rate_verification.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
