from pathlib import Path
import inspect

from src.data import (
    load_metadata,
    build_table,
    split_table,
    targets
)

root = Path("data")

print("TARGETS FUNCTION:")
print(inspect.signature(targets))

db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic")
splits = split_table(df)

print("\nDATAFRAME COLUMNS:")
print(df.columns.tolist())

print("\nTRAIN COLUMNS:")
print(splits["train"].columns.tolist())

print("\nTARGETS FUNCTION SOURCE:")
print(inspect.getsource(targets))

print("\nDEBUG COMPLETED")
