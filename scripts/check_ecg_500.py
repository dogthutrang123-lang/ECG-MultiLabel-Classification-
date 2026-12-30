
import pandas as pd
import numpy as np
import wfdb
from pathlib import Path

DATA_DIR = Path("data")

db = pd.read_csv(DATA_DIR / "ptbxl_database.csv")

record_path = DATA_DIR / db.loc[0, "filename_hr"]

record = wfdb.rdrecord(str(record_path))

signal = record.p_signal

print("========== HIGH RESOLUTION ECG ==========")
print("Record:", record.record_name)
print("Sampling frequency:", record.fs)
print("Signal shape:", signal.shape)
print("Number of leads:", len(record.sig_name))
print("Lead names:", record.sig_name)
print("Duration:", record.sig_len / record.fs, "seconds")

print("\n========== SIGNAL QUALITY ==========")
print("All finite:", np.isfinite(signal).all())
print("Minimum:", np.min(signal))
print("Maximum:", np.max(signal))
print("Mean:", np.mean(signal))
print("Standard deviation:", np.std(signal))

print("\n========== SIGNAL INFORMATION ==========")
print("Units:", record.units)
print("ADC gains:", record.adc_gain)

print("\nHIGH RESOLUTION CHECK COMPLETED")
