"""Builds the Blood grammar engine into src/duress/_native from a pinned Blood commit (compiler used: 0.0.28)."""
import argparse
import shutil
import subprocess
from pathlib import Path

BLOOD_COMMIT = "2d32332459d92e4096cb59bbf8a037a4aaa76946"
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "src" / "duress" / "_native" / "blood_grammar.dll"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blood_checkout", type=Path)
    checkout = parser.parse_args().blood_checkout
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if head != BLOOD_COMMIT:
        raise SystemExit(f"expected Blood commit {BLOOD_COMMIT}, found {head}")
    work = ROOT / "work"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(checkout / "pkg" / "grammar", work)
    command = ["blood", "build", "grammar", "--release", "--emit", "cdylib", "-o", str(OUTPUT)]
    subprocess.run(command, cwd=work, check=True)


if __name__ == "__main__":
    main()
