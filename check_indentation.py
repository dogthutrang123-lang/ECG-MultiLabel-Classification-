
import ast
import sys
import io
import tokenize
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

FILES = [
    PROJECT_DIR / "app.py",
    PROJECT_DIR / "src" / "data.py",
    PROJECT_DIR / "src" / "signal.py",
    PROJECT_DIR / "src" / "features.py",
    PROJECT_DIR / "src" / "models.py",
    PROJECT_DIR / "src" / "predict.py",
]


def check_file(file_path):
    print("\n" + "=" * 65)
    print(f"FILE: {file_path.relative_to(PROJECT_DIR)}")
    print("=" * 65)

    if not file_path.exists():
        print("[MISSING] Không tìm thấy file.")
        return False

    source = file_path.read_text(encoding="utf-8-sig")
    errors = []

    # Kiểm tra Tab trong thụt lề
    try:
        for token in tokenize.generate_tokens(
            io.StringIO(source).readline
        ):
            if token.type == tokenize.INDENT:
                if "\t" in token.string:
                    errors.append(
                        f"Dòng {token.start[0]}: "
                        "Phát hiện Tab trong thụt lề."
                    )
    except (tokenize.TokenError, IndentationError) as exc:
        errors.append(f"Lỗi tokenize: {exc}")

    # Kiểm tra cú pháp Python và thụt lề
    try:
        ast.parse(source, filename=str(file_path))
    except SyntaxError as exc:
        errors.append(
            f"Dòng {exc.lineno}, cột {exc.offset}: "
            f"{exc.msg}"
        )
        if exc.text:
            errors.append(f"Code: {exc.text.rstrip()}")

    if errors:
        print("[ERROR] Phát hiện vấn đề:")
        for error in errors:
            print(" -", error)
        return False

    print("[OK] Không phát hiện lỗi cú pháp hoặc thụt lề.")
    return True


def main():
    print("ECG PROJECT - INDENTATION & SYNTAX CHECK")
    print(f"Project: {PROJECT_DIR}")

    all_passed = True

    for file_path in FILES:
        if not check_file(file_path):
            all_passed = False

    print("\n" + "=" * 65)

    if all_passed:
        print("[SUCCESS] Tất cả file đã kiểm tra đều hợp lệ.")
    else:
        print("[FAILED] Có file cần kiểm tra và sửa.")

    print("=" * 65)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
