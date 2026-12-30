import ast
from pathlib import Path

path = Path("src/models.py")
source = path.read_text(encoding="utf-8")
tree = ast.parse(source)

print("========== FUNCTIONS IN models.py ==========")

for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        print(f"Function: {node.name} | Line: {node.lineno}")

    elif isinstance(node, ast.ClassDef):
        print(f"\nClass: {node.name} | Line: {node.lineno}")

        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                print(f"    Method: {item.name} | Line: {item.lineno}")

print("\n========== CNN REFERENCES ==========")

for i, line in enumerate(source.splitlines(), start=1):
    if any(key in line.lower() for key in [
        "cnn", "conv1d", "train_cnn", "ecg_dataset",
        "dataloader", "binary_crossentropy"
    ]):
        print(f"{i}: {line.strip()}")

