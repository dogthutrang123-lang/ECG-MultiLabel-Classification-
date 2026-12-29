
from src.xai_rf_permutation import analyze_permutation_importance

model_folder = (
    "artifacts/random_forest_20261208_142040_a4432b"
)

results = analyze_permutation_importance(
    model_folder=model_folder,
    data_root="data",
    repeats=5,
    random_state=42
)

print("\nĐÃ HOÀN THÀNH RF RHYTHM PERMUTATION IMPORTANCE")
print(results)
