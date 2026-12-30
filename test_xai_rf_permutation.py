from pathlib import Path

from src.xai_rf_permutation import (
    analyze_permutation_importance
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_FOLDER = (
    PROJECT_ROOT
    / "artifacts"
    / "random_forest_20261208_133219_e1e3bf"
)

DATA_ROOT = PROJECT_ROOT / "data"


if __name__ == "__main__":

    results = analyze_permutation_importance(
        model_folder=MODEL_FOLDER,
        data_root=DATA_ROOT,
        repeats=5,
        random_state=42
    )

    print("\nPermutation Importance completed.")
