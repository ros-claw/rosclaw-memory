from __future__ import annotations

import json
from pathlib import Path

from rosclaw_memory.integrations.robomme.runtime_providers import file_sha256


ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT4.EXECUTION.FROZEN.json"
)
ATTEMPT3 = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json"
)


def _load(path: Path) -> dict:
    value = json.loads(path.read_text())
    assert isinstance(value, dict)
    return value


def _resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def test_attempt4_freeze_is_new_empty_nonresumable_matrix() -> None:
    freeze = _load(FREEZE)

    assert freeze["attempt"] == 4
    assert freeze["status"] == "ATTEMPT4_EXECUTION_FROZEN_BEFORE_OUTCOMES"
    assert freeze["expected_branches"] == 2400
    assert freeze["integrated_outcomes_before_execution_freeze"] == 0
    assert freeze["historical_result_inputs_supplied_to_runner"] == 0
    assert freeze["retry_replacement_backfill_authorized"] is False
    assert freeze["attempt3_artifacts_imported_into_attempt4"] == 0
    assert freeze["attempt3_resume_retry_replacement_or_backfill"] is False
    assert freeze["formal_output_root_existed_at_freeze"] is False
    assert freeze["formal_log_root_existed_at_freeze"] is False
    assert not Path(freeze["formal_output_root"]).exists()
    assert not Path(freeze["formal_log_root"]).exists()


def test_attempt4_changes_only_local_model_resolution() -> None:
    freeze = _load(FREEZE)
    attempt3 = _load(ATTEMPT3)

    assert freeze["scientific_protocol_changed"] is False
    assert freeze["authority_registry_changed"] is False
    assert freeze["task_mapping_changed"] is False
    assert freeze["model_or_checkpoint_changed"] is False
    assert freeze["policy_seed_schedule_changed"] is False
    assert freeze["provider_behavior_changed"] is False
    assert freeze["model_trees"] == attempt3["model_trees"]
    assert freeze["process_isolation"] == attempt3["process_isolation"]
    assert freeze["offline_model_binding"] == {
        "environment_variable": "ROBOMME_QWEN3_VL_BASE_MODEL",
        "absolute_base_model_path": (
            "/data/liruhao/starVLA/playground/Pretrained_model/"
            "Qwen3-VL-4B-Instruct"
        ),
        "tree_sha256": (
            "852f74cb3f71150ca60fa3dd5daad1d616ea5b79ddc734b1cab588ed050dded6"
        ),
        "remote_identifier_passed_to_ptengine": False,
        "outbound_network_required": False,
    }


def test_attempt4_qualification_and_all_content_bindings_are_exact() -> None:
    freeze = _load(FREEZE)
    qualification = _load(
        ROOT
        / "artifacts/evidence/"
        "integrated_full16_attempt4_offline_boot_qualification_v1.json"
    )

    assert qualification["status"] == (
        "PASS_ATTEMPT4_OFFLINE_TASK_BOUNDARY_QUALIFICATION"
    )
    assert qualification["qualification"]["formal_branches_consumed"] == 0
    assert qualification["qualification"]["scientific_outcomes_observed"] == 0
    assert all(row["status"] == "PASS" for row in qualification["fresh_process_results"])
    assert all(
        row["network_syscall_violations"] == 0
        for row in qualification["fresh_process_results"]
    )
    for binding in freeze["bindings"].values():
        path = _resolve(binding["path"])
        assert path.is_file(), path
        assert file_sha256(path) == binding["sha256"], path


def test_attempt4_parent_and_launcher_are_fail_closed() -> None:
    freeze = _load(FREEZE)
    parent = freeze["parent_execution_freeze"]
    parent_path = _resolve(parent["path"])
    launcher = (ROOT / "scripts/launch_selective_authority_integrated_full16_attempt4.sh").read_text()

    assert file_sha256(parent_path) == parent["sha256"]
    assert _load(parent_path)["status"] == "ATTEMPT3_EXECUTION_FROZEN_BEFORE_OUTCOMES"
    assert "ROBOMME_QWEN3_VL_BASE_MODEL" in launcher
    assert "run_selective_authority_integrated_full16_shard_v3.py" in launcher
    assert "wait -n -p finished_pid" in launcher
    assert "attempt-4 output or log root exists; retry is forbidden" in launcher
