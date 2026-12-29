from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "random_forest_20261208_133219_e1e3bf"
    / "xai"
    / "rf_permutation_importance.csv"
)

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

df = pd.read_csv(CSV_PATH)

print("\n========== PER-LABEL PERMUTATION IMPORTANCE ==========")

for label in LABELS:
    column = f"delta_f1_{label}"

    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

    top = df.sort_values(
        column,
        ascending=False
    ).head(10)

    print(f"\n========== LABEL: {label} ==========")
    print(
        top[["feature", column]].to_string(index=False)
    )

    print(
        f"\nTop feature for {label}: "
        f"{top.iloc[0]['feature']}"
    )

print("\nAnalysis completed.")
