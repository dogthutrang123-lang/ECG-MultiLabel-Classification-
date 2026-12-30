from pathlib import Path
import numpy as np

from src.data import load_metadata, read_ecg
from src.models import preprocess_ecg, FILTER_CONFIG
from src.features import extract_features

root = Path("data")

db, scp = load_metadata(root)

row = db.iloc[0]

x, fs = read_ecg(row, root, 100)
x = preprocess_ecg(x, fs, FILTER_CONFIG)

v1 = extract_features(x, fs, feature_version="v1")
v2 = extract_features(x, fs, feature_version="v2")

print("ECG shape:", x.shape)
print("Sampling rate:", fs)

print("\nFEATURE V1")
print("Shape:", v1.shape)
print("Finite:", np.isfinite(v1).all())
print("Min:", v1.min())
print("Max:", v1.max())
print("Rhythm features:", v1[-3:])

print("\nFEATURE V2")
print("Shape:", v2.shape)
print("Finite:", np.isfinite(v2).all())
print("Min:", v2.min())
print("Max:", v2.max())
print("Rhythm features:", v2[-3:])

assert v1.shape == (111,)
assert v2.shape == (99,)
assert np.isfinite(v1).all()
assert np.isfinite(v2).all()

print("\nFEATURE EXTRACTION TEST PASSED")
