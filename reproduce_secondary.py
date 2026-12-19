"""Isolated second-split reproducibility check; never overwrites primary artifacts."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT_FILES = [
    "selection.json",
    "validation_models.csv",
    "test_models.csv",
    "calibration_summary.json",
    "feature_importance.csv",
    "decile_lift.csv",
    "fairness_audit.csv",
    "segmentation.json",
    "cluster_selection.csv",
    "hierarchical_selection.csv",
    "cluster_ablation.csv",
    "segment_integration.csv",
    "risk_persona_matrix.csv",
    "policy_results.csv",
    "policy_heterogeneous.csv",
    "budget_frontier.csv",
    "monitoring_summary.csv",
    "stage_runs.csv",
    "frozen_manifest.json",
]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "repo"
        shutil.copytree(
            ROOT,
            dest,
            ignore=shutil.ignore_patterns(
                "artifacts",
                "reports",
                "deliverables",
                "generated",
                "processed",
                "__pycache__",
                ".pytest_cache",
                ".venv",
                ".git",
                "secondary_run.log",
                "reports_run.tmp",
            ),
        )
        cfg_path = dest / "config/project.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["split_seed"] = 2029
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        out_dir = ROOT / "reports/secondary_seed2029"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "run.log").open("w", encoding="utf-8") as log_file:
            subprocess.run(
                [sys.executable, "run_all.py"],
                cwd=dest,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
            )

        for name in REPORT_FILES:
            src_file = dest / "reports" / name
            if src_file.exists():
                shutil.copyfile(src_file, out_dir / name)

    print("Secondary split (seed 2029) completed; primary artifacts unchanged.")


if __name__ == "__main__":
    main()
