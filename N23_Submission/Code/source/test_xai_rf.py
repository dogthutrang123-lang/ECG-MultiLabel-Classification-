from pathlib import Path

from src.xai_rf import analyze_feature_importance


def main():
    project_root = Path(__file__).resolve().parent

    model_folder = (
        project_root
        / "artifacts"
        / "random_forest_20261208_133219_e1e3bf"
    )

    result = analyze_feature_importance(
        model_folder=model_folder,
        top_n=20,
    )

    print("\n========== RF DIAGNOSTIC XAI ==========")

    print("Total features:", len(result["features"]))

    print("\nTop 20 features:")

    for _, row in result["top_features"].iloc[::-1].iterrows():
        print(
            f"{row['feature']:<30} "
            f"{row['importance']:.8f}"
        )

    print("\nImportance by feature group:")

    for group, importance in result["group_importance"].items():
        print(f"{group:<20}: {importance:.6f}")

    print("\nSaved files:")
    print(result["csv_path"])
    print(result["top_plot"])
    print(result["group_plot"])


if __name__ == "__main__":
    main()
