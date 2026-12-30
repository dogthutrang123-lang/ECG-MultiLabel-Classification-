from pathlib import Path
import pandas as pd

folder = Path(
    r"artifacts\random_forest_20261208_142040_a4432b"
)

print("\n========== RF-03 PER-LABEL METRICS ==========")

per = pd.read_csv(folder / "per_label_metrics.csv")
print(per.to_string(index=False))

print("\n========== TOP 20 FEATURE IMPORTANCE ==========")

importance = pd.read_csv(folder / "feature_importance.csv")
print(importance.head(20).to_string(index=False))

print("\nANALYSIS COMPLETED")
