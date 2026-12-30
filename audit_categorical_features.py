
import pandas as pd

e = pd.read_csv(
    "data/ptbxl_plus/ecgdeli_features.csv"
)

categorical = [
    c for c in e.columns
    if c.startswith("P_Morph_")
]

categorical.append("HA__Global")

for col in categorical:

    print("\n" + "=" * 55)
    print("FEATURE:", col)

    counts = e[col].value_counts(
        dropna=False
    ).sort_index()

    result = pd.DataFrame({
        "Count": counts,
        "Percentage": counts / len(e) * 100
    })

    print(result.round(3).to_string())

    print(
        "\nNumber of observed values:",
        e[col].nunique(dropna=True)
    )
