from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/memory_research/run_structured_trajectory_patternlock_hard_confirmation_v12.py"
SPEC = importlib.util.spec_from_file_location("patternlock_v12_runner", SCRIPT)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def config() -> dict:
    return {"schedule": [{"task_id": "PatternLock", "episode": e, "condition": c} for e in runner.EPISODES for c in runner.CONDITIONS]}


def branches(correct: set[int], reversed_control: set[int] | None = None, wrong: set[int] | None = None) -> list[dict]:
    sets = {runner.CONDITIONS[0]: correct, runner.CONDITIONS[1]: reversed_control or set(), runner.CONDITIONS[2]: wrong or set()}
    rows = []
    for item in config()["schedule"]:
        ok = item["episode"] in sets[item["condition"]]
        rows.append({**item, "difficulty": "hard", "outcome": "success" if ok else "fail", "success": ok, "technical_error": None, "memory_receipt": {"forbidden_model_input_access_count": 0, "compiler_receipt": {"forbidden_input_access_count": 0}}, "oracle_subgoal_access_count": 0, "hidden_state_access_count": 0, "outcome_access_for_model_input_count": 0})
    return rows


def test_eighteen_zero_controls_is_strong() -> None:
    x = runner.evaluate(config(), branches(set(range(18))))
    assert x["decision"] == "ADVANCE_PATTERNLOCK_V12_HARD_TO_PUBLICATION_EVIDENCE_PACKAGE"
    assert x["strong_hard_confirmation_gate_passed"] is True


def test_sixteen_zero_controls_passes() -> None:
    x = runner.evaluate(config(), branches(set(range(16))))
    assert x["decision"] == "PASS_PATTERNLOCK_V12_HARD_CONFIRMATION"
    assert x["hard_confirmation_gate_passed"] is True
    assert x["strong_hard_confirmation_gate_passed"] is False


def test_ten_correct_stops() -> None:
    assert runner.evaluate(config(), branches(set(range(10))))["decision"] == "STOP_PATTERNLOCK_V12_HARD_CONFIRMATION"


def test_matching_control_stops() -> None:
    success = set(range(16))
    assert runner.evaluate(config(), branches(success, reversed_control=success))["decision"] == "STOP_PATTERNLOCK_V12_HARD_CONFIRMATION"


def test_forbidden_access_stops() -> None:
    rows = branches(set(range(20))); rows[0]["hidden_state_access_count"] = 1
    assert runner.evaluate(config(), rows)["decision"] == "STOP_PATTERNLOCK_V12_HARD_CONFIRMATION"
