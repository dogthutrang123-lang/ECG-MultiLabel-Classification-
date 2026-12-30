from pathlib import Path
from src.data import load_metadata, build_table, read_ecg

root = Path(
    r"C:\Users\homework\Downloads\ptb-xl-1.0.3"
    r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic").head(100)

print("Records checked:", len(df))

for fs in (100, 500):
    ok = 0
    errors = []

    for i, (_, row) in enumerate(df.iterrows()):
        try:
            x, sampling_rate = read_ecg(row, root, fs=fs)
            ok += 1
        except Exception as e:
            errors.append((i, str(e)))

    print(f"\nFS={fs}: success={ok}, failed={len(errors)}")

    for item in errors[:5]:
        print("ERROR:", item)
