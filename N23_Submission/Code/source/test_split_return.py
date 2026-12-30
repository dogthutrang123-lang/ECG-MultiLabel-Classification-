from pathlib import Path
from src.data import load_metadata, build_table, split_table

root = Path("data")
db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic")

result = split_table(df)

print("RESULT TYPE:", type(result))
print("RESULT LENGTH:", len(result))

if isinstance(result, dict):
    for key, value in result.items():
        print("KEY:", key, "| TYPE:", type(value))
elif isinstance(result, (tuple, list)):
    for i, value in enumerate(result):
        print("ITEM:", i, "| TYPE:", type(value))
        if hasattr(value, "shape"):
            print("SHAPE:", value.shape)
        else:
            print("VALUE:", value)
else:
    print("VALUE:", result)
