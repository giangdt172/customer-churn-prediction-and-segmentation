"""Launch the existing feature-only drift and delayed-label monitoring CLI."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    runpy.run_path(str(ROOT / "src" / "model_monitoring" / "batch.py"), run_name="__main__")

