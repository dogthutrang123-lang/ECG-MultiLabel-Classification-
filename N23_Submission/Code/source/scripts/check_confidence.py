
import pandas as pd
import ast

db = pd.read_csv("data/ptbxl_database.csv")
scp = pd.read_csv("data/scp_statements.csv")

rhythm_labels = [
    "SR", "AFIB", "STACH", "SARRH",
    "SBRAD", "PACE", "SVARR", "BIGU",
    "AFLT", "SVTAC", "PSVT", "TRIGU"
]

def parse_codes(value):
    if pd.isna(value):
        return {}
    return ast.literal_eval(value)

parsed = db["scp_codes"].apply(parse_codes)

print("\n========== CONFIDENCE ANALYSIS ==========")

for label in rhythm_labels:
    all_count = sum(label in codes for codes in parsed)

    positive_count = sum(
        label in codes and codes[label] > 0
        for codes in parsed
    )

    zero_count = all_count - positive_count

    print(
        f"{label:6s} | "
        f"All={all_count:5d} | "
        f"Confidence > 0={positive_count:5d} | "
        f"Confidence = 0={zero_count:5d}"
    )

print("\n========== DIAGNOSTIC CONFIDENCE ==========")

diagnostic_map = (
    scp[scp["diagnostic"] == 1]
    .set_index("Unnamed: 0")["diagnostic_class"]
    .to_dict()
)

for label in ["NORM", "MI", "STTC", "CD", "HYP"]:
    codes_for_label = [
        code for code, group in diagnostic_map.items()
        if group == label
    ]

    all_count = sum(
        any(code in codes for code in codes_for_label)
        for codes in parsed
    )

    positive_count = sum(
        any(
            code in codes and codes[code] > 0
            for code in codes_for_label
        )
        for codes in parsed
    )

    print(
        f"{label:6s} | All={all_count:5d} | "
        f"Confidence > 0={positive_count:5d}"
    )

print("\nCONFIDENCE CHECK COMPLETED")
