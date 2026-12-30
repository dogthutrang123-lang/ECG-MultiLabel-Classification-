import numpy as np
from pathlib import Path

folder = Path("artifacts/cnn1d_20261208_112433_ec88fc")

data = np.load(folder / "test_predictions.npz")

print("Keys:", data.files)

for key in data.files:
    print(key, data[key].shape)
