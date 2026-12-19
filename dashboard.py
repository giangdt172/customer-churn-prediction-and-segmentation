"""Compatibility entry point for the Streamlit dashboard."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "src" / "model_deployment" / "dashboard.py"), run_name="__main__")
