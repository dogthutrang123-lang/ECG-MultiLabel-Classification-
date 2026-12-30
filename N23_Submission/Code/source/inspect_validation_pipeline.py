import inspect
from src.data import load_metadata, build_table, split_table, read_ecg
from src.predict import load_model, predict
from src.models import preprocess_ecg

functions = [
    load_metadata,
    build_table,
    split_table,
    read_ecg,
    load_model,
    predict,
    preprocess_ecg,
]

for func in functions:
    print("\n" + "=" * 80)
    print("FUNCTION:", func.__module__ + "." + func.__name__)
    print("SIGNATURE:", inspect.signature(func))
    print("=" * 80)
    print(inspect.getsource(func))
