from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json"
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def test_attempt3_is_a_new_preoutcome_fail_fast_execution() -> None:
    freeze = json.loads(FREEZE.read_text())
    assert freeze["status"] == "ATTEMPT3_EXECUTION_FROZEN_BEFORE_OUTCOMES"
    assert freeze["attempt"] == 3
    assert freeze["expected_branches"] == 2400
    assert freeze["integrated_outcomes_before_execution_freeze"] == 0
    assert freeze["historical_result_inputs_supplied_to_runner"] == 0
    assert freeze["retry_replacement_backfill_authorized"] is False
    isolation = freeze["process_isolation"]
    assert isolation["shard_size"] == 50
    assert isolation["shards_per_seed"] == 16
    assert isolation["total_shards"] == 48
    assert isolation["fd_hard_stop"] == 768
    assert isolation["terminal_error_fail_fast"] is True


def test_attempt3_bindings_and_parent_freeze_are_content_addressed() -> None:
    freeze = json.loads(FREEZE.read_text())
    for binding in freeze["bindings"].values():
        path = resolve(binding["path"])
        assert path.is_file()
        assert file_sha256(path) == binding["sha256"]
    parent_binding = freeze["parent_execution_freeze"]
    parent_path = resolve(parent_binding["path"])
    assert file_sha256(parent_path) == parent_binding["sha256"]
    parent = json.loads(parent_path.read_text())
    assert parent["model_trees"] == freeze["model_trees"]
    for binding in parent["bindings"].values():
        path = resolve(binding["path"])
        assert path.is_file()
        assert file_sha256(path) == binding["sha256"]


def test_fd_stress_is_outcome_free_and_exceeds_one_hundred_creations() -> None:
    freeze = json.loads(FREEZE.read_text())
    stress_path = resolve(freeze["bindings"]["fd_recycling_stress_result"]["path"])
    stress = json.loads(stress_path.read_text())
    assert stress["status"] == "PASS_FD_RECYCLING_STRESS"
    assert stress["completed_environment_creations"] == 120
    assert stress["completed_process_shards"] == 3
    assert stress["maximum_worker_fd"] == 126
    assert stress["parent_fd_initial"]["open_file_descriptors"] == 4
    assert stress["parent_fd_final"]["open_file_descriptors"] == 4
    assert stress["policy_models_loaded"] == 0
    assert stress["policy_actions_executed"] == 0
    assert stress["terminal_outcomes_observed"] == 0
    assert stress["scientific_metrics_computed"] == []


def test_attempt3_uses_fresh_roots_and_preserves_attempt2() -> None:
    freeze = json.loads(FREEZE.read_text())
    assert freeze["formal_output_root"].endswith(
        "selective_authority_integrated_full16_v1_attempt3"
    )
    assert freeze["formal_log_root"].endswith(
        "selective_authority_integrated_full16_v1_attempt3"
    )
    assert freeze["attempt2_output_preserved"] is True
    assert freeze["attempt2_artifacts_imported_into_attempt3"] == 0
    assert freeze["formal_output_root_existed_at_freeze"] is False
    assert freeze["formal_log_root_existed_at_freeze"] is False
