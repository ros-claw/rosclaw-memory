from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/memory_research/patternlock_official_test_selective_v1_contract.py"
SPEC = importlib.util.spec_from_file_location("patternlock_official_contract", SCRIPT)
assert SPEC and SPEC.loader
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


def branches(successful_episodes: set[int]) -> list[dict]:
    rows = []
    for scheduled in contract.schedule():
        success = scheduled["episode"] in successful_episodes
        rows.append(
            {
                **scheduled,
                "outcome": "success" if success else "fail",
                "success": success,
                "technical_error": None,
                "memory_receipt": {
                    "forbidden_model_input_access_count": 0,
                    "compiler_receipt": {"forbidden_input_access_count": 0},
                },
                "oracle_subgoal_access_count": 0,
                "hidden_state_access_count": 0,
                "outcome_access_for_model_input_count": 0,
            }
        )
    return rows


def config() -> dict:
    return {"schedule": contract.schedule()}


def test_schedule_is_complete_deterministic_and_hash_shuffled() -> None:
    first = contract.schedule()
    assert first == contract.schedule()
    assert len(first) == 150
    assert len({contract.key(row) for row in first}) == 150
    assert [contract.key(row) for row in first] != [
        (seed, episode) for seed in contract.ROLLOUT_SEEDS for episode in contract.EPISODES
    ]


def test_thirty_episode_majorities_pass_minimum_candidate_only() -> None:
    metrics = contract.analyze_branches(config(), branches(set(range(30))))
    assert metrics["complete"] is True
    assert metrics["successes"] == 90
    assert metrics["candidate_gate_passed"] is True
    assert metrics["strong_candidate_gate_passed"] is False
    assert metrics["decision"] == "PASS_PATTERNLOCK_PUBLIC_TEST_SELECTIVE_SPECIALIST"


def test_thirty_five_episode_majorities_pass_strong_candidate() -> None:
    metrics = contract.analyze_branches(config(), branches(set(range(35))))
    assert metrics["successes"] == 105
    assert metrics["episode_majority_successes"] == 35
    assert metrics["episode_majority_wilson_95"][0] > 0.5356
    assert metrics["strong_candidate_gate_passed"] is True
    assert metrics["decision"] == "STRONG_PATTERNLOCK_PUBLIC_TEST_TASK_LEVEL_CANDIDATE"


def test_below_frozen_branch_threshold_stops() -> None:
    metrics = contract.analyze_branches(config(), branches(set(range(29))))
    assert metrics["complete"] is True
    assert metrics["candidate_gate_passed"] is False
    assert metrics["decision"] == "STOP_PATTERNLOCK_PUBLIC_TEST_SELECTIVE_SPECIALIST"


def test_forbidden_access_stops() -> None:
    rows = branches(set(range(40)))
    rows[0]["hidden_state_access_count"] = 1
    metrics = contract.analyze_branches(config(), rows)
    assert metrics["complete"] is True
    assert metrics["zero_forbidden_model_input_access"] is False
    assert metrics["decision"] == "STOP_PATTERNLOCK_PUBLIC_TEST_SELECTIVE_SPECIALIST"


def test_outcome_boolean_mismatch_is_incomplete() -> None:
    rows = branches(set(range(40)))
    rows[0]["success"] = not rows[0]["success"]
    assert contract.analyze_branches(config(), rows)["complete"] is False


def test_schedule_field_tampering_is_incomplete() -> None:
    rows = branches(set(range(40)))
    rows[0]["condition"] = "posthoc_condition"
    assert contract.analyze_branches(config(), rows)["complete"] is False
