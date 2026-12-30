import numpy as np

from src.metrics import (
    validate_inputs,
    thresholds_from_val,
    evaluate,
)

def main():
    print("\n===== 1. INPUT VALIDATION =====")

    y = np.array([
        [1, 0],
        [1, 1],
        [0, 1],
        [0, 0],
    ])

    p = np.array([
        [0.9, 0.2],
        [0.8, 0.7],
        [0.3, 0.9],
        [0.1, 0.2],
    ])

    y_checked, p_checked = validate_inputs(
        y, p, labels=["AFIB", "SR"]
    )

    assert y_checked.shape == (4, 2)
    assert p_checked.shape == (4, 2)
    print("Valid input: PASSED")

    print("\n===== 2. THRESHOLD OPTIMIZATION =====")

    rng = np.random.default_rng(42)

    y_val = np.array(
        [[1], [1], [1], [1], [1],
         [0], [0], [0], [0], [0]]
    )

    p_val = np.array(
        [[0.95], [0.90], [0.85], [0.80], [0.75],
         [0.20], [0.25], [0.30], [0.35], [0.40]]
    )

    thresholds = thresholds_from_val(
        y_val,
        p_val,
        labels=["AFIB"],
        min_positive=5,
        min_negative=5,
    )

    assert len(thresholds) == 1
    assert 0.10 <= thresholds[0] <= 0.90
    print("Optimized threshold:", thresholds[0])

    print("\n===== 3. RARE LABEL FALLBACK =====")

    y_rare = np.array(
        [[1], [1], [0], [0], [0], [0]]
    )

    p_rare = np.array(
        [[0.9], [0.8], [0.7], [0.4], [0.3], [0.2]]
    )

    rare_threshold = thresholds_from_val(
        y_rare,
        p_rare,
        labels=["PSVT"],
        min_positive=5,
        min_negative=5,
    )

    assert rare_threshold == [0.5]
    print("Rare label threshold:", rare_threshold[0])

    print("\n===== 4. METRICS EVALUATION =====")

    results, summary = evaluate(
        y,
        p,
        ts=[0.5, 0.5],
        labels=["AFIB", "SR"],
    )

    print("\nPer-label metrics:")
    print(results.to_string(index=False))

    print("\nOverall metrics:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    assert len(results) == 2
    assert np.isclose(summary["macro_f1"], 1.0)
    assert np.isclose(summary["micro_f1"], 1.0)
    assert np.isclose(summary["hamming_loss"], 0.0)

    print("\n===== 5. INVALID INPUT TEST =====")

    try:
        validate_inputs(
            np.array([[0, 2]]),
            np.array([[0.2, 0.8]])
        )
    except ValueError:
        print("Invalid binary labels: PASSED")
    else:
        raise AssertionError("Invalid labels were not rejected")

    try:
        validate_inputs(
            np.array([[0, 1]]),
            np.array([[0.2, 1.5]])
        )
    except ValueError:
        print("Invalid probabilities: PASSED")
    else:
        raise AssertionError("Invalid probabilities were not rejected")

    print("\nALL METRICS TESTS PASSED")


if __name__ == "__main__":
    main()
