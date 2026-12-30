from pathlib import Path

from src.data import (
    load_metadata,
    build_table,
    RHYTHM_LABELS,
)
from src.models import train_rf

root = Path(r"C:\Users\homework\Downloads\ptb-xl-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")

print("Loading PTB-XL metadata...")
db, scp = load_metadata(root)

print("Building Rhythm dataset...")
df = build_table(db, scp, mode="rhythm")

print("Dataset records:", len(df))
print("Labels:", RHYTHM_LABELS)

print("\nStarting RF-03: Rhythm + Feature V1")

experiment_folder = train_rf(
    df=df,
    root=root,
    labels=RHYTHM_LABELS,
    fs=100,
    limit=None,
    feature_version="ecg_12lead_9features_plus_rhythm_v3",
)

print("\nRF-03 FINISHED")
print("Experiment folder:", experiment_folder)
