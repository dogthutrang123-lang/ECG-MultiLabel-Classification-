
import pandas as pd
from pathlib import Path
import wfdb

DATA_DIR = Path("data")

db = pd.read_csv(DATA_DIR / "ptbxl_database.csv")

print("========== WFDB ==========")
print("WFDB version:", wfdb.__version__)

print("\n========== SIGNAL DIRECTORIES ==========")

for folder in ["records100", "records500"]:
    path = DATA_DIR / folder
    print(folder, "EXISTS:", path.exists())

print("\n========== FILE CHECK ==========")

for col in ["filename_lr", "filename_hr"]:
    print(f"\n{col}:")

    for value in db[col].dropna().head(5):
        header_path = DATA_DIR / (value + ".hea")
        signal_path = DATA_DIR / (value + ".dat")

        print(
            value,
            "| Header:", header_path.exists(),
            "| Signal:", signal_path.exists()
        )

print("\n========== FIRST ECG RECORD ==========")

record_path = DATA_DIR / db.loc[0, "filename_lr"]

record = wfdb.rdrecord(str(record_path))

print("Record name:", record.record_name)
print("Sampling frequency:", record.fs)
print("Signal shape:", record.p_signal.shape)
print("Number of leads:", len(record.sig_name))
print("Lead names:", record.sig_name)
print("Signal duration (seconds):", record.sig_len / record.fs)

print("\n========== SIGNAL VALIDATION ==========")

print("Signal loaded:", record.p_signal is not None)
print("All finite:", __import__("numpy").isfinite(record.p_signal).all())

print("\nECG SIGNAL CHECK COMPLETED")
