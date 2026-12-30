from pathlib import Path
import numpy as np

from src.data import load_metadata, build_table
from src.models import (
    _cache_key,
    _load_or_create_cached_ecg,
    CACHE_DIR,
    FILTER_CONFIG,
)


def main():
    root = Path("data")

    print("===== CACHE TEST =====")
    print("CACHE DIR:", CACHE_DIR)

    # Load metadata
    db, scp = load_metadata(root)

    # Lấy một bản ghi ECG
    df = build_table(db, scp, mode="diagnostic")
    row = df.iloc[0]

    keys = {}

    for fs in (100, 500):
        print(f"\n===== TEST {fs} Hz =====")

        key = _cache_key(row, root, fs, FILTER_CONFIG)
        keys[fs] = key

        # Lần 1: tạo hoặc đọc cache
        x1 = _load_or_create_cached_ecg(
            row, root, fs, FILTER_CONFIG
        )

        # Lần 2: đọc lại cache
        x2 = _load_or_create_cached_ecg(
            row, root, fs, FILTER_CONFIG
        )

        print("CACHE KEY:", key)
        print("SHAPE:", x1.shape)
        print("DATA TYPE:", x1.dtype)
        print("FINITE:", np.isfinite(x1).all())
        print("REPEAT IDENTICAL:", np.allclose(x1, x2))
        print("MIN:", float(x1.min()))
        print("MAX:", float(x1.max()))

        assert x1.ndim == 2
        assert x1.shape[1] == 12
        assert np.isfinite(x1).all()
        assert np.allclose(x1, x2)

    print("\n===== FINAL CHECK =====")

    distinct = keys[100] != keys[500]

    print("100/500 Hz KEYS DISTINCT:", distinct)

    assert distinct

    print("\nCACHE TEST PASSED")


if __name__ == "__main__":
    main()
