import json
from pathlib import Path
from traffic_fuzzy_rl import FuzzyController

FIXTURE_PATH = Path(__file__).parent / "parity_fixtures.json"

def test_python_against_report_parity_fixtures() -> None:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    tol = float(data["tolerance_s"])
    controller = FuzzyController()
    for case in data["scenarios"]:
        out = controller.recommend(case["queue_active"], case["queue_other"], case["elapsed_s"])
        assert out["mode"] == "mamdani"
        assert abs(float(out["extension_s"]) - float(case["expected_extension_s"])) <= tol
