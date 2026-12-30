
from pathlib import Path
import json

from src.data import (
    load_metadata,
    build_table,
    split_table,
    RHYTHM_LABELS,
)
from src.models import train_cnn


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

FS = 100
EPOCHS = 20
BATCH_SIZE = 16
TRAIN_LIMIT = 0


# ==========================================
# 2. LOAD PTB-XL DATA
# ==========================================

print("=" * 60)
print("ECG RHYTHM CLASSIFICATION - CNN 1D")
print("=" * 60)

print("\n[1/4] Loading PTB-XL metadata...")

db, scp = load_metadata(DATA_DIR)

df = build_table(
    db,
    scp,
    mode="rhythm",
    labels=RHYTHM_LABELS,
)

print("Total ECG records:", len(df))
print("Number of labels:", len(RHYTHM_LABELS))
print("Labels:", RHYTHM_LABELS)


# ==========================================
# 3. VERIFY DATA SPLIT
# ==========================================

print("\n[2/4] Verifying patient-level split...")

splits = split_table(df)

for name in ["train", "val", "test"]:
    part = splits[name]
    print(
        f"{name.upper()}: "
        f"{len(part)} ECG records | "
        f"{part['patient_id'].nunique()} patients"
    )

assert len(splits["train"]) == 16832, "Unexpected Train size"
assert len(splits["val"]) == 2100, "Unexpected Validation size"
assert len(splits["test"]) == 2098, "Unexpected Test size"

print("Patient-level split verification: PASSED")


# ==========================================
# 4. TRAIN CNN 1D
# ==========================================

print("\n[3/4] Starting CNN 1D training...")
print("Train limit:", TRAIN_LIMIT, "(0 = all)")
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Sampling rate:", FS)

experiment_folder = train_cnn(
    df=df,
    root=str(DATA_DIR),
    labels=RHYTHM_LABELS,
    fs=FS,
    limit=TRAIN_LIMIT,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
)


# ==========================================
# 5. VERIFY RESULTS
# ==========================================

print("\n[4/4] Training completed!")

experiment_folder = Path(experiment_folder)

metadata_file = experiment_folder / "experiment_metadata.json"
metrics_file = experiment_folder / "metrics.json"

print("Experiment folder:", experiment_folder)

if metadata_file.exists():
    metadata = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )

    print("\nTRAINING METADATA:")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))

if metrics_file.exists():
    metrics = json.loads(
        metrics_file.read_text(encoding="utf-8")
    )

    print("\nTEST METRICS:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

print("\nALL DONE.")
