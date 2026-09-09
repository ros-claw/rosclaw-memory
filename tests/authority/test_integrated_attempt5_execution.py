from __future__ import annotations

import json
import subprocess
from pathlib import Path

from rosclaw_memory.integrations.robomme.runtime_providers import file_sha256

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT5.EXECUTION.FROZEN.json"
)
PARENT = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT4.EXECUTION.FROZEN.json"
)
CAPACITY = ROOT / (
    "artifacts/smoke/integrated_full16_attempt5_three_lane_capacity_v1/"
    "CAPACITY_QUALIFICATION.json"
)


def _load(path: Path) -> dict:
    value = json.loads(path.read_text())
    assert isinstance(value, dict)
    return value


def _resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def test_attempt5_is_a_new_frozen_complete_matrix_contract() -> None:
    freeze = _load(FREEZE)
    assert freeze["attempt"] == 5
    assert freeze["status"] == "ATTEMPT5_EXECUTION_FROZEN_BEFORE_OUTCOMES"
    assert freeze["expected_branches"] == 2400
    assert freeze["integrated_outcomes_before_execution_freeze"] == 0
    assert freeze["historical_result_inputs_supplied_to_runner"] == 0
    assert freeze["attempt4_artifacts_imported_into_attempt5"] == 0
    assert freeze["retry_replacement_backfill_authorized"] is False
    assert freeze["formal_output_root_existed_at_freeze"] is False
    assert freeze["formal_log_root_existed_at_freeze"] is False


def test_attempt5_preserves_science_and_model_trees() -> None:
    freeze = _load(FREEZE)
    parent = _load(PARENT)
    assert freeze["scientific_protocol_changed"] is False
    assert freeze["authority_registry_changed"] is False
    assert freeze["task_mapping_changed"] is False
    assert freeze["model_or_checkpoint_changed"] is False
    assert freeze["policy_seed_task_episode_schedule_changed"] is False
    assert freeze["provider_behavior_changed"] is False
    assert freeze["model_trees"] == parent["model_trees"]
    assert freeze["models"] == parent["models"]
    assert freeze["offline_model_binding"] == parent["offline_model_binding"]


def test_attempt5_capacity_and_process_group_gate_passed() -> None:
    freeze = _load(FREEZE)
    capacity = _load(CAPACITY)
    assert capacity["status"] == (
        "PASS_THREE_LANE_MODEL_CAPACITY_AND_PROCESS_GROUP_CLEANUP"
    )
    assert capacity["formal_branches_consumed"] == 0
    assert capacity["scientific_outcomes_read_or_computed"] == 0
    assert len(capacity["gpu_topology"]["servers"]) == 6
    assert len(capacity["gpu_topology"]["clients"]) == 3
    assert min(
        row["free_mib"] for row in capacity["gpu_topology"]["all_models_held_peak"]
    ) == freeze["gpu_allocation"]["minimum_qualified_free_mib"]
    assert freeze["gpu_allocation"]["minimum_qualified_free_mib"] >= 14000
    assert all(capacity["process_lifecycle"]["ports_free_after_cleanup"].values())
    assert all(
        not row["process_group_alive_after_cleanup"]
        for row in capacity["process_lifecycle"]["cleanup"]
    )


def test_attempt5_all_content_bindings_are_exact() -> None:
    freeze = _load(FREEZE)
    for binding in freeze["bindings"].values():
        path = _resolve(binding["path"])
        assert path.is_file(), path
        assert file_sha256(path) == binding["sha256"], path
    parent = freeze["parent_execution_freeze"]
    assert file_sha256(_resolve(parent["path"])) == parent["sha256"]


def test_attempt5_launcher_is_syntax_valid_balanced_and_group_safe() -> None:
    launcher_path = ROOT / "scripts/launch_selective_authority_integrated_full16_attempt5.sh"
    lane_path = ROOT / "scripts/run_selective_authority_integrated_full16_lane_attempt5.sh"
    subprocess.run(["bash", "-n", str(launcher_path), str(lane_path)], check=True)
    launcher = launcher_path.read_text()
    assert "setsid env -C" in launcher
    assert 'kill -TERM -- "-${pgid}"' in launcher
    assert 'kill -KILL -- "-${pgid}"' in launcher
    assert "start_server 123 8723 2" in launcher
    assert "start_server 123 8823 3" in launcher
    assert "start_lane 7 8707 8807 1" in launcher
    assert "start_lane 42 8742 8842 2" in launcher
    assert "start_lane 123 8723 8823 0" in launcher
    assert "wait_lanes_fail_fast" in launcher
    assert "attempt-5 output or log root exists; retry is forbidden" in launcher


def test_attempt5_discloses_post_terminal_access_without_scientific_change() -> None:
    freeze = _load(FREEZE)
    disclosure = freeze["post_terminal_blinding_disclosure"][
        "post_terminal_diagnostic_mistake"
    ]
    assert disclosure["occurred"] is True
    assert disclosure["branch_outcome_values_exposed"] == 0
    assert disclosure["values_used_for_algorithm_routing_prompt_model_or_threshold_changes"] is False
    assert freeze["infrastructure_change_from_attempt4"][
        "scientific_or_algorithmic_change"
    ] is False
