from pathlib import Path
import pandas as pd
import json

folder = Path(
    r"artifacts\random_forest_20261208_133219_e1e3bf"
)

print("\n========== PER-LABEL METRICS ==========")
per = pd.read_csv(folder / "per_label_metrics.csv")
print(per.to_string(index=False))

print("\n========== TOP 20 FEATURE IMPORTANCE ==========")
importance = pd.read_csv(folder / "feature_importance.csv")
print(importance.head(20).to_string(index=False))

print("\n========== EXPERIMENT METADATA ==========")
metadata_path = folder / "metadata.json"

if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
else:
    print("metadata.json not found")

print("\nANALYSIS COMPLETED")
