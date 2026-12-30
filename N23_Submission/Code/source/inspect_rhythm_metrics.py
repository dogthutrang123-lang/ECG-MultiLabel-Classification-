import json
import pandas as pd
from pathlib import Path

folders = {
    "CNN_Rhythm": Path("artifacts/cnn1d_20261208_152621_1abde5"),
    "RF_Rhythm": Path("artifacts/random_forest_20261208_142040_a4432b"),
}

for model_name, folder in folders.items():
    print("\n" + "=" * 70)
    print(model_name)
    print("=" * 70)

    metrics_path = folder / "per_label_metrics.csv"
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        print("\nPER-LABEL METRICS:")
        print(df.to_string(index=False))
    else:
        print("Không tìm thấy per_label_metrics.csv")

    json_path = folder / "metrics.json"
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        print("\nMETRICS.JSON:")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
