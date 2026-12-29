from pathlib import Path
import pandas as pd

folder = Path(
    r"artifacts\random_forest_20261208_134929_2a2423"
)

print("\n========== RF-02 PER-LABEL METRICS ==========")
per = pd.read_csv(folder / "per_label_metrics.csv")
print(per.to_string(index=False))

print("\n========== RF-02 TOP 20 FEATURE IMPORTANCE ==========")
importance = pd.read_csv(folder / "feature_importance.csv")
print(importance.head(20).to_string(index=False))

print("\nANALYSIS COMPLETED")
