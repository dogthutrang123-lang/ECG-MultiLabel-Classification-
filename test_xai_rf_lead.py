
import pandas as pd
from pathlib import Path

# File Permutation Importance của RF Diagnostic V1
input_path = Path(
    "artifacts/random_forest_20261208_133219_e1e3bf/xai/"
    "rf_permutation_importance.csv"
)

output_dir = input_path.parent

df = pd.read_csv(input_path)

# Các nhãn Diagnostic
labels = ["NORM", "MI", "STTC", "CD", "HYP"]

# 12 chuyển đạo ECG
leads = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

# Xác định chuyển đạo của từng đặc trưng
def get_lead(feature):
    for lead in sorted(leads, key=len, reverse=True):
        if (
            feature.startswith(lead + "_")
            or f"lead_{lead}" in feature
        ):
            return lead
    return "Other"


df["lead"] = df["feature"].apply(get_lead)

print("Số đặc trưng theo chuyển đạo:")
print(df["lead"].value_counts().to_string())

all_results = []

for label in labels:
    col = f"delta_f1_{label}"

    # Tổng mức giảm F1 dương và mức thay đổi trung bình
    result = (
        df.groupby("lead")[col]
        .agg(
            mean_delta_f1="mean",
            sum_positive_delta_f1=lambda x: x.clip(lower=0).sum(),
            feature_count="count"
        )
        .reset_index()
    )

    result["label"] = label

    result = result.sort_values(
        "sum_positive_delta_f1",
        ascending=False
    )

    all_results.append(result)

    print(f"\n========== {label} ==========")
    print(
        result[
            [
                "lead",
                "sum_positive_delta_f1",
                "mean_delta_f1",
                "feature_count"
            ]
        ].head(5).to_string(index=False)
    )

# Lưu kết quả
final_df = pd.concat(all_results, ignore_index=True)

output_path = output_dir / "rf_permutation_by_lead.csv"
final_df.to_csv(output_path, index=False)

print("\nĐã lưu kết quả tại:")
print(output_path)
