"""Build a small standalone source package without data, model weights, or forecast files."""
import argparse
import ast
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def package(path):
    pending = {"experiments/v3_course.py"}
    included = set()
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        while pending:
            name = pending.pop()
            if name in included:
                continue
            source = (ROOT / name).read_text(encoding="utf8")
            for node in ast.parse(source).body:
                if isinstance(node, ast.ImportFrom) and node.module.startswith(("src.", "experiments.")):
                    pending.add(node.module.replace(".", "/") + ".py")
            included.add(name)
            archive.writestr(name, source)
        for name in ("configs/holiday_calendar.json", "requirements.txt", "requirements-stage3.txt",
                     "requirements-v3.txt", "docs/v3_course.md"):
            archive.write(ROOT / name, "README.md" if name.endswith(".md") else name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    package(parser.parse_args().path)
