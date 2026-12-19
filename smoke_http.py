"""Loopback HTTP smoke test verifying all FastAPI v2.1 endpoints."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time

import requests

from src.common import REP


def main() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    url = f"http://127.0.0.1:{port}"
    results: dict = {}

    with open(REP / "uvicorn.log", "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(port)],
            stdout=log_file,
            stderr=log_file,
        )
        try:
            for _ in range(100):
                try:
                    resp = requests.get(f"{url}/health", timeout=2)
                    if resp.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("API failed to start within timeout")

            results["health"] = resp.json()
            cid = requests.get(f"{url}/customers", timeout=10).json()["ids"][0]

            checks = [
                ("/", 200),
                ("/docs", 200),
                ("/eda", 200),
                ("/customers/directory?country=Germany&risk_tier=High&limit=25", 200),
                ("/overview", 200),
                ("/explain", 200),
                ("/fairness", 200),
                ("/segments", 200),
                ("/segments/comparison", 200),
                ("/segments/matrix", 200),
                ("/policy/frontier", 200),
                ("/monitoring", 200),
                ("/campaign", 200),
                ("/campaign?value_mode=clv", 200),
                ("/campaign?budget=-1", 422),
                (f"/predict/{cid}", 200),
                ("/predict/0", 404),
                (f"/predict/{cid}?success=2", 422),
            ]
            for path, expected_code in checks:
                r = requests.get(url + path, timeout=20)
                assert r.status_code == expected_code, (path, r.status_code, r.text[:200])
                results[path] = r.status_code

            payload = {
                "credit_score": 620,
                "age": 49,
                "tenure": 3,
                "balance": 130000.0,
                "products_number": 3,
                "credit_card": 1,
                "active_member": 0,
                "estimated_salary": 95000.0,
                "country": "Germany",
                "gender": "Female",
            }
            r_post = requests.post(f"{url}/predict", json=payload, timeout=20)
            assert r_post.status_code == 200, r_post.text
            results["POST /predict"] = r_post.status_code
            results["example_new_customer"] = r_post.json()

            r_bad = requests.post(f"{url}/predict", json={"age": 10}, timeout=10)
            assert r_bad.status_code == 422
            results["POST /predict invalid"] = r_bad.status_code

            campaign = requests.get(f"{url}/campaign", timeout=20).json()
            assert campaign["contacts"] == 300 and campaign["campaign_cost"] == 3000
            results["campaign_uniform_summary"] = {k: v for k, v in campaign.items() if k != "selected"}

            campaign_clv = requests.get(f"{url}/campaign?value_mode=clv", timeout=20).json()
            results["campaign_clv_summary"] = {k: v for k, v in campaign_clv.items() if k != "selected"}

            results["example_prediction"] = requests.get(f"{url}/predict/{cid}", timeout=10).json()
            results["note"] = "Actual loopback HTTP server test across all v2.1 endpoints; public cloud not tested here."
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    (REP / "http_smoke.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k not in {"example_prediction", "example_new_customer"}}, indent=2))


if __name__ == "__main__":
    main()
