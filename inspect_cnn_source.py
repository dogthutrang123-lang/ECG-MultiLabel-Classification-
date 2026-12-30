from pathlib import Path

path = Path("src/models.py")
lines = path.read_text(encoding="utf-8").splitlines()

start = 772
end = 1650

output = []

for i in range(start, end):
    output.append(f"{i + 1:4d}: {lines[i]}")

Path("cnn_source.txt").write_text(
    "\n".join(output),
    encoding="utf-8"
)

print("Da xuat ma nguon CNN thanh cong.")
print("File: cnn_source.txt")
