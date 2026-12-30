
import os
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT.parent / "ECG_Project_For_Audit.zip"

# Cac thu muc can lay
INCLUDE_DIRS = [
    "src",
    "scripts",
    "evidence_KT3",
    "artifacts",
    "ECG-Research-Platform",
]

# Cac file quan trong o thu muc goc
INCLUDE_FILES = [
    "app.py",
    "README.md",
    "requirements.txt",
    "start_ecg.bat",
]

EXCLUDE_DIRS = {
    ".git", ".venv", "venv", "__pycache__",
    "node_modules", ".pytest_cache"
}

EXCLUDE_EXT = {".pyc", ".pyo"}

MAX_SIZE = 200 * 1024 * 1024

files = set()

# Lay cac file o thu muc goc
for name in INCLUDE_FILES:
    p = PROJECT / name
    if p.is_file():
        files.add(p)

# Lay file trong cac thu muc duoc chon
for folder in INCLUDE_DIRS:
    base = PROJECT / folder

    if not base.is_dir():
        print("Khong tim thay:", folder)
        continue

    for root, dirs, names in os.walk(base):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

        for name in names:
            p = Path(root) / name

            if p.suffix.lower() in EXCLUDE_EXT:
                continue

            try:
                if p.stat().st_size <= MAX_SIZE:
                    files.add(p)
                else:
                    print("Bo qua file lon:", p)
            except OSError:
                pass

# Xoa ZIP cu truoc khi tao
if OUTPUT.exists():
    OUTPUT.unlink()

total = len(files)
print("So file se dong goi:", total)

with zipfile.ZipFile(
    OUTPUT,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=1
) as z:
    for i, p in enumerate(sorted(files), 1):
        z.write(p, p.relative_to(PROJECT))
        print(f"[{i}/{total}] {p.name}")

print("\nHOAN THANH!")
print("File ZIP:", OUTPUT)
print("Dung luong MB:", round(OUTPUT.stat().st_size / 1024 / 1024, 2))
