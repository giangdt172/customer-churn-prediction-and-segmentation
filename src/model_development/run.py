"""Run the complete reproducible pipeline, including model development."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    return subprocess.call([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
