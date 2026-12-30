from pathlib import Path
import numpy as np

from src.data import load_metadata, build_table
from src.features import get_feature_names, extract_features
from src.models import (
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    validate_feature_schema,
    _extract_feature_matrix,
    _fit_rf_label,
    FILTER_CONFIG,
)


def test_feature_schema():

    print("\n===== 1. FEATURE SCHEMA =====")

    versions = [
        (FEATURE_VERSION_V1, "v1", 111),
        (FEATURE_VERSION_V2, "v2", 99),
    ]

    for model_version, feature_version, expected in versions:

        model_names = validate_feature_schema(model_version)
        feature_names = get_feature_names(feature_version)

        assert model_names == feature_names, (
            f"Feature name/order mismatch: {model_version}"
        )

        assert len(model_names) == expected
        assert len(set(model_names)) == expected

        print(
            model_version,
            "| COUNT:", len(model_names),
            "| ORDER MATCH: True"
        )


def test_rf_classifiers():

    print("\n===== 2. RANDOM FOREST CLASSIFIERS =====")

    rng = np.random.default_rng(42)

    x = rng.normal(size=(40, 5)).astype(np.float32)

    test_cases = [
        ("two_classes", np.array([0, 1] * 20)),
        ("only_negative", np.zeros(40, dtype=int)),
        ("only_positive", np.ones(40, dtype=int)),
    ]

    for name, y in test_cases:

        estimator, kind = _fit_rf_label(
            x_train=x,
            y_train=y,
            seed=42,
        )

        probabilities = estimator.predict_proba(x)

        classifier = estimator[-1]
        classes = list(classifier.classes_)

        if 1 in classes:
            positive_probability = probabilities[:, classes.index(1)]
        else:
            positive_probability = np.zeros(len(x))

        assert probabilities.shape == (40, len(classes))
        assert positive_probability.shape == (40,)
        assert np.isfinite(positive_probability).all()
        assert np.all(
            (positive_probability >= 0)
            & (positive_probability <= 1)
        )

        print(
            name,
            "| KIND:", kind,
            "| CLASSES:", classes,
            "| PROBA OK: True"
        )


def test_feature_matrix():

    print("\n===== 3. FEATURE MATRIX INTEGRATION =====")

    root = Path("data")

    db, scp = load_metadata(root)

    df = build_table(
        db,
        scp,
        mode="diagnostic",
    )

    sample = df.iloc[[0]]

    for fs in (100, 500):

        for model_version, feature_version, expected in [
            (FEATURE_VERSION_V1, "v1", 111),
            (FEATURE_VERSION_V2, "v2", 99),
        ]:

            matrix = _extract_feature_matrix(
                frame=sample,
                root=root,
                fs=fs,
                filter_config=FILTER_CONFIG,
                feature_version=model_version,
            )

            assert matrix.shape == (1, expected)
            assert matrix.dtype == np.float32
            assert np.isfinite(matrix).all()

            print(
                f"{fs} Hz | {feature_version.upper()}",
                "| SHAPE:", matrix.shape,
                "| FINITE:", np.isfinite(matrix).all()
            )


def main():

    test_feature_schema()
    test_rf_classifiers()
    test_feature_matrix()

    print("\nALL RF INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
