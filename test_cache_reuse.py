from pathlib import Path
import numpy as np

from src.data import load_metadata
from src.models import (
    FILTER_CONFIG,
    _cache_key,
    CACHE_DIR
)

root = Path("data")
db, scp = load_metadata(root)

row = db.iloc[0]

for fs in (100, 500):
    key = _cache_key(row, root, fs, FILTER_CONFIG)
    cache_path = CACHE_DIR / f"{key}.npy"

    print(f"\nSampling rate: {fs} Hz")
    print("Cache exists:", cache_path.exists())

    if cache_path.exists():
        x = np.load(cache_path, allow_pickle=False)
        print("Shape:", x.shape)
        print("Dtype:", x.dtype)
        print("Finite:", np.isfinite(x).all())
