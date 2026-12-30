
from pathlib import Path
import subprocess
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evidence_KT3"
OUT.mkdir(exist_ok=True)

print("=== ECG KT3 EVIDENCE COLLECTION ===")
print("Project:", ROOT)

# 1. Repository structure
important_dirs = ["src", "data", "models", "results", "tests"]
lines = ["ECG RESEARCH PROJECT", ""]

for folder in important_dirs:
    p = ROOT / folder
    if p.exists():
        lines.append(f"[{folder}/]")
        for item in sorted(p.iterdir()):
            lines.append("  " + item.name)

for name in ["app.py", "requirements.txt", "README.md"]:
    if (ROOT / name).exists():
        lines.append(name)

fig, ax = plt.subplots(figsize=(12, 9))
ax.axis("off")
ax.text(0.02, 0.98, "\n".join(lines),
        va="top", family="monospace", fontsize=9)
plt.savefig(OUT / "01_repository_structure.png",
            dpi=200, bbox_inches="tight")
plt.close()

# 2. Code files
code_files = [
    "src/models.py",
    "src/features.py",
    "src/signal.py",
    "app.py"
]

for i, filename in enumerate(code_files, start=1):
    path = ROOT / filename

    if not path.exists():
        print("SKIP:", filename)
        continue

    content = path.read_text(
        encoding="utf-8", errors="replace"
    )
    content = "\n".join(content.splitlines()[:70])

    fig, ax = plt.subplots(figsize=(15, 9))
    ax.axis("off")
    ax.text(0.01, 0.99,
            f"FILE: {filename}\n\n{content}",
            va="top", family="monospace", fontsize=7)
    plt.savefig(OUT / f"02_code_{i}.png",
                dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved code image:", filename)

# 3. Run actual tests and capture output
test_files = [
    "test_features.py",
    "test_rf_cache_features.py"
]

for filename in test_files:
    path = ROOT / filename

    if not path.exists():
        print("TEST NOT FOUND:", filename)
        continue

    print("\nRunning:", filename)

    result = subprocess.run(
        [sys.executable, str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        errors="replace"
    )

    output = (
        f"COMMAND: python {filename}\n"
        f"RETURN CODE: {result.returncode}\n\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    (OUT / f"{filename}.txt").write_text(
        output, encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis("off")
    ax.text(0.01, 0.99, output,
            va="top", family="monospace", fontsize=8)
    plt.savefig(
        OUT / f"03_{filename.replace('.', '_')}.png",
        dpi=200, bbox_inches="tight"
    )
    plt.close()

    print("Return code:", result.returncode)

# 4. ECG pipeline diagram
steps = [
    ("PTB-XL", "12-lead ECG"),
    ("Preprocessing", "Bandpass + Notch"),
    ("Data split", "Patient-level"),
    ("Diagnostic", "CNN 1D / 5 labels"),
    ("Rhythm", "Random Forest / 12 labels"),
    ("Evaluation", "Multi-label metrics")
]

fig, ax = plt.subplots(figsize=(17, 4))
ax.set_xlim(0, 17)
ax.set_ylim(0, 4)
ax.axis("off")

for i, (title, subtitle) in enumerate(steps):
    x = 0.2 + i * 2.8

    box = FancyBboxPatch(
        (x, 1.2), 2.2, 1.6,
        boxstyle="round,pad=0.08",
        linewidth=1.5,
        edgecolor="#245A81",
        facecolor="#EAF3F9"
    )
    ax.add_patch(box)

    ax.text(x + 1.1, 2.15, title,
            ha="center", fontsize=9, weight="bold")
    ax.text(x + 1.1, 1.65, subtitle,
            ha="center", fontsize=8)

    if i < len(steps) - 1:
        ax.annotate(
            "",
            xy=(x + 2.75, 2),
            xytext=(x + 2.22, 2),
            arrowprops={"arrowstyle": "->", "lw": 1.5}
        )

plt.savefig(OUT / "04_ecg_pipeline.png",
            dpi=200, bbox_inches="tight")
plt.close()

print("\n================================")
print("COLLECTION FINISHED")
print("Output folder:", OUT)
print("================================")
