from pathlib import Path
import re

source = Path("src/models.py").read_text(encoding="utf-8")

for name in ("POS_WEIGHT_MIN", "POS_WEIGHT_MAX"):
    matches = re.findall(
        rf"^\s*{name}\s*=.*$",
        source,
        flags=re.MULTILINE
    )
    print(f"{name}:")
    for item in matches:
        print(" ", item)
    if not matches:
        print("  NOT FOUND")
