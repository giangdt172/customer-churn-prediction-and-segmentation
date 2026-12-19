"""End-to-end reproducible Business Analytics pipeline (Modules 1-7)."""
from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_key] = "1"

import hashlib
import subprocess
import sys
import time

import pandas as pd

from src.common import ART, ID, PROC, RAW, REP, STATIC, Y, raw, save, write_json
from src.model_development.modeling import evaluate_models, fit_models, score
from src.model_development.policy import capped, evaluate, expected
from src.model_development.segments import assign_all, build_risk_persona_matrix, fit_segments


def main() -> None:
    start = time.monotonic()
    stages: list[dict] = []

    def run_stage(name: str, fn):
        t0 = time.monotonic()
        result = fn()
        elapsed = round(time.monotonic() - t0, 2)
        stages.append({"stage": name, "status": "PASS", "seconds": elapsed})
        print(f"PASS {name} ({elapsed:.2f}s)", flush=True)
        save(pd.DataFrame(stages), REP / "stage_runs.csv")
        return result

    for stage_name, module_path in [
        ("1 generation", "src.business_understanding_data_generation.run"),
        ("3 cleaning", "src.data_cleaning.run"),
        ("4 features and split", "src.feature_engineering.run"),
        ("2 training-only EDA", "src.exploratory_data_analysis.run"),
    ]:
        run_stage(
            stage_name,
            lambda mod=module_path: subprocess.run([sys.executable, "-m", mod], check=True),
        )

    model_table = pd.read_csv(PROC / "model_table.csv").merge(
        pd.read_csv(ART / "splits.csv"),
        on=ID,
        validate="one_to_one",
    )
    raw_df = raw()
    assert len(model_table) == len(raw_df)
    assert model_table[ID].is_unique
    assert raw_df.set_index(ID)[Y].sort_index().equals(
        model_table.set_index(ID)[Y].sort_index()
    )

    bundles, winner = run_stage("5A fit/calibrate/select", lambda: fit_models(model_table))
    seg_bundle = run_stage("5B fit, ablation, Ward & personas", lambda: fit_segments(model_table))

    # Freeze artifacts before any held-out test evaluation
    write_json(
        {
            "model": winner,
            "raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
            "artifacts": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [
                    ART / "classifier.joblib",
                    ART / "segmentation.joblib",
                    ART / "splits.csv",
                    ART / "feature_sets.json",
                ]
            },
        },
        REP / "frozen_manifest.json",
    )
    print("FROZEN; starting test evaluation", flush=True)

    win_bundle = run_stage(
        "5A held-out eval, explainability, lift & fairness",
        lambda: evaluate_models(bundles, model_table, winner),
    )

    test_df = model_table.query("split == 'test'").copy()
    test_df["score"] = score(win_bundle, test_df)
    seg_assign = assign_all(seg_bundle, test_df)
    test_df["persona"] = seg_assign["persona"].to_numpy()
    test_df["behavioral_cluster"] = seg_assign["behavioral_cluster"].to_numpy()
    test_df["hierarchical_cluster"] = seg_assign["hierarchical_cluster"].to_numpy()
    test_df["flag"] = test_df["score"] >= win_bundle["threshold"]
    test_df["value_budget"] = capped(test_df["score"], test_df[ID])
    test_df["expected_value"] = expected(test_df["score"])

    save(
        test_df[
            [
                ID,
                Y,
                "score",
                "persona",
                "behavioral_cluster",
                "hierarchical_cluster",
                "flag",
                "value_budget",
                "expected_value",
            ]
        ],
        REP / "test_predictions.csv",
    )

    run_stage(
        "5 integration, Risk×Persona matrix & CLV policy",
        lambda: (build_risk_persona_matrix(test_df), evaluate(win_bundle, test_df)),
    )

    # Feature-only reference and demo customer lookup tables (never include churn label!)
    all_needed_cols = list(
        dict.fromkeys(
            STATIC
            + seg_bundle["original_features"]
            + seg_bundle["behavioral_features"]
            + seg_bundle["features"]
            + win_bundle["features"]
        )
    )
    save(model_table.query("split == 'train'")[all_needed_cols], ART / "monitor_reference.csv")
    save(test_df[[ID] + all_needed_cols], ART / "demo_customers.csv")

    run_stage(
        "7 four-pillar monitoring replay",
        lambda: subprocess.run([sys.executable, "-m", "src.model_monitoring.monitoring"], check=True),
    )

    total_sec = round(time.monotonic() - start, 2)
    print(f"PIPELINE completed in {total_sec:.2f}s", flush=True)


if __name__ == "__main__":
    main()
