from pathlib import Path

from src.data import (
    load_metadata,
    build_table,
    DIAGNOSTIC_LABELS,
)
from src.models import train_rf

root = Path(r"C:\Users\homework\Downloads\ptb-xl-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")

print("Loading PTB-XL metadata...")
db, scp = load_metadata(root)

print("Building Diagnostic dataset...")
df = build_table(db, scp, mode="diagnostic")

print("\nStarting RF-02: Diagnostic + Feature V2")

experiment_folder = train_rf(
    df=df,
    root=root,
    labels=DIAGNOSTIC_LABELS,
    fs=100,
    limit=None,
    feature_version="ecg_12lead_8features_plus_rhythm_v1",
)

print("\nRF-02 FINISHED")
print("Experiment folder:", experiment_folder)
