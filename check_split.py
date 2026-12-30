import inspect
from src.data import load_metadata, build_table, split_table

for f in [load_metadata, build_table, split_table]:
    print(f.__name__, inspect.signature(f))
