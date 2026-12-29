import numpy as np
from pathlib import Path

p = Path("artifacts/cnn1d_20261208_152621_1abde5")

for name in ["test_predictions.npz", "experiment_metadata.json"]:
    f = p / name
    print("\nFILE:", name, "| Exists:", f.exists())

    if f.exists() and f.suffix == ".npz":
        data = np.load(f, allow_pickle=False)
        print("Keys:", data.files)
        for key in data.files:
            value = data[key]
            print(key, "| shape:", value.shape, "| dtype:", value.dtype)
