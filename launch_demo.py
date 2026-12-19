"""Launch the FastAPI backend and Streamlit workbench together locally.

Press Ctrl+C to shut down both processes cleanly.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _wait_for_api(base_url: str, proc: subprocess.Popen, retries: int = 100) -> None:
    for _ in range(retries):
        if proc.poll() is not None:
            raise RuntimeError("API process exited unexpectedly during startup.")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"API did not become healthy at {base_url}/health.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8000, help="Port for FastAPI server.")
    parser.add_argument("--dashboard-port", type=int, default=8501, help="Port for Streamlit UI.")
    args = parser.parse_args()

    if importlib.util.find_spec("streamlit") is None:
        parser.exit(1, "Install dashboard dependencies: python -m pip install -r requirements-dashboard.txt\n")
    if not (ROOT / "artifacts/classifier.joblib").exists():
        parser.exit(1, "Run `python run_all.py` first to generate model artifacts.\n")

    api_url = f"http://127.0.0.1:{args.api_port}"
    dashboard_url = f"http://127.0.0.1:{args.dashboard_port}"
    env = os.environ.copy()
    env["API_URL"] = api_url

    processes: list[subprocess.Popen] = []
    try:
        api_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(args.api_port)],
            cwd=ROOT,
            env=env,
        )
        processes.append(api_proc)
        _wait_for_api(api_url, api_proc)

        dashboard_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(ROOT / "src" / "model_deployment" / "dashboard.py"),
                "--server.address=127.0.0.1",
                f"--server.port={args.dashboard_port}",
                "--server.headless=true",
            ],
            cwd=ROOT,
            env=env,
        )
        processes.append(dashboard_proc)

        print(f"Streamlit Workbench : {dashboard_url}", flush=True)
        print(f"FastAPI Swagger Docs: {api_url}/docs", flush=True)
        print(f"API Health Check    : {api_url}/health", flush=True)

        while all(proc.poll() is None for proc in processes):
            time.sleep(0.5)
        if any(proc.returncode not in (None, 0) for proc in processes):
            raise RuntimeError("A demo process exited unexpectedly.")
    except KeyboardInterrupt:
        print("\nShutting down demo services...", flush=True)
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
