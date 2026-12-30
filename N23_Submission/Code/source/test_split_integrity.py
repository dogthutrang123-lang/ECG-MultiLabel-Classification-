from pathlib import Path
from src.data import load_metadata, build_table, split_table

root = Path("data")
db, scp = load_metadata(root)

for mode in ("diagnostic", "rhythm"):
    print(f"\n===== {mode.upper()} =====")

    df = build_table(db, scp, mode=mode)
    splits = split_table(df)

    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]

    train_patients = set(train_df["patient_id"].dropna())
    val_patients = set(val_df["patient_id"].dropna())
    test_patients = set(test_df["patient_id"].dropna())

    print("Records:", len(df))
    print("Train:", len(train_df), "| Patients:", len(train_patients))
    print("Validation:", len(val_df), "| Patients:", len(val_patients))
    print("Test:", len(test_df), "| Patients:", len(test_patients))

    print("Train-Val overlap:", len(train_patients & val_patients))
    print("Train-Test overlap:", len(train_patients & test_patients))
    print("Val-Test overlap:", len(val_patients & test_patients))

    assert not (train_patients & val_patients)
    assert not (train_patients & test_patients)
    assert not (val_patients & test_patients)

    assert set(train_df["strat_fold"].unique()) <= set(range(1, 9))
    assert set(val_df["strat_fold"].unique()) == {9}
    assert set(test_df["strat_fold"].unique()) == {10}

print("\nPATIENT-LEVEL SPLIT TEST PASSED")
