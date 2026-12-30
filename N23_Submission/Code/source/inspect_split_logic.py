from pathlib import Path

lines = Path("src/models.py").read_text(
    encoding="utf-8"
).splitlines()

for start, end in [(453, 577), (643, 712)]:
    print(f"\n========== LINES {start}-{end} ==========")
    for i in range(start - 1, end):
        print(f"{i + 1:4d}: {lines[i]}")
