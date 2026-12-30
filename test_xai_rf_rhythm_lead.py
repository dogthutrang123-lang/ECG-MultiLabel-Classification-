import pandas as pd
from pathlib import Path

# File Permutation Importance của RF Rhythm V1
input_path = Path(
    "artifacts/random_forest_20261208_142040_a4432b/"
    "xai/rf_permutation_importance.csv"
)

output_dir = input_path.parent

if not input_path.exists():
    raise FileNotFoundError(
        f"Không tìm thấy file: {input_path}"
    )

df = pd.read_csv(input_path)

# 12 nhãn Rhythm
labels = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"
]

# 12 chuyển đạo ECG
leads = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

# Kiểm tra các cột cần thiết
required_columns = [
    "feature"
] + [
    f"delta_f1_{label}" for label in labels
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Thiếu các cột dữ liệu: {missing}"
    )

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

print("\n========== FEATURE DISTRIBUTION ==========")
print(df["lead"].value_counts().to_string())

if (df["lead"] == "Other").any():
    print("\nCảnh báo: Có đặc trưng chưa xác định được chuyển đạo:")
    print(
        df.loc[df["lead"] == "Other", "feature"].to_list()
    )

# Tổng hợp kết quả theo từng nhãn
all_results = []

for label in labels:

    col = f"delta_f1_{label}"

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

# Gộp kết quả 12 nhãn
final_df = pd.concat(
    all_results,
    ignore_index=True
)

# Lưu CSV
output_path = (
    output_dir / "rf_permutation_by_lead.csv"
)

final_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== COMPLETED ==========")
print("Total labels:", len(labels))
print("Total features:", len(df))
print("Saved file:", output_path)
