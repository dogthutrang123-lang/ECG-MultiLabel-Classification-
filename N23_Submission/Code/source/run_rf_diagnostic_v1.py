from pathlib import Path

from src.data import (
    load_metadata,
    build_table,
    DIAGNOSTIC_LABELS,
)
from src.models import train_rf

# 1. Dataset directory
root = Path(r"C:\Users\homework\Downloads\ptb-xl-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")

# 2. Load PTB-XL metadata
print("Loading PTB-XL metadata...")
db, scp = load_metadata(root)

# 3. Build Diagnostic dataset
print("Building Diagnostic dataset...")
df = build_table(db, scp, mode="diagnostic")

print("Dataset records:", len(df))
print("Labels:", DIAGNOSTIC_LABELS)

# 4. Train Random Forest - Feature V1
print("\nStarting RF-01: Diagnostic + Feature V1")

experiment_folder = train_rf(
    df=df,
    root=root,
    labels=DIAGNOSTIC_LABELS,
    fs=100,
    limit=None,
    feature_version="ecg_12lead_9features_plus_rhythm_v3",
)

print("\nRF-01 FINISHED")
print("Experiment folder:", experiment_folder)
