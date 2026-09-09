#!/usr/bin/env python3
"""Freeze the qualified three-lane Attempt-5 execution before formal output."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

PARENT = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT4.EXECUTION.FROZEN.json"
)
OUTPUT = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT5.EXECUTION.FROZEN.json"
)
CAPACITY = ROOT / (
    "artifacts/smoke/integrated_full16_attempt5_three_lane_capacity_v1/"
    "CAPACITY_QUALIFICATION.json"
)
ATTEMPT4_FAILURE = ROOT / (
    "artifacts/evidence/"
    "integrated_full16_attempt4_seed123_policy_boot_oom_terminal_failure_v1.json"
)
FORMAL_OUTPUT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1_attempt5"
)
FORMAL_LOG = ROOT / (
    "artifacts/logs/selective_authority_integrated_full16_v1_attempt5"
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        relative = path.relative_to(ROOT)
        rendered = str(relative)
    except ValueError:
        rendered = str(path)
    return {"path": rendered, "sha256": file_sha256(path)}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Attempt-5 execution freeze exists: {OUTPUT}")
    if FORMAL_OUTPUT.exists() or FORMAL_LOG.exists():
        raise FileExistsError("Attempt-5 formal output/log root exists before freeze")
    parent = _load(PARENT)
    capacity = _load(CAPACITY)
    failure = _load(ATTEMPT4_FAILURE)
    peak = capacity.get("gpu_topology", {}).get("all_models_held_peak", [])
    if not (
        parent.get("status") == "ATTEMPT4_EXECUTION_FROZEN_BEFORE_OUTCOMES"
        and parent.get("attempt") == 4
        and failure.get("status") == "TERMINAL_ATTEMPT4_INVALID_INCOMPLETE_MATRIX"
        and failure.get("disposition", {}).get("attempt4_may_resume") is False
        and capacity.get("status")
        == "PASS_THREE_LANE_MODEL_CAPACITY_AND_PROCESS_GROUP_CLEANUP"
        and capacity.get("formal_branches_consumed") == 0
        and capacity.get("scientific_outcomes_read_or_computed") == 0
        and len(capacity.get("gpu_topology", {}).get("servers", [])) == 6
        and len(capacity.get("gpu_topology", {}).get("clients", [])) == 3
        and len(peak) == 4
        and min(row["free_mib"] for row in peak) >= 14000
        and all(
            capacity.get("process_lifecycle", {})
            .get("ports_free_after_cleanup", {})
            .values()
        )
        and all(
            not row.get("process_group_alive_after_cleanup")
            for row in capacity.get("process_lifecycle", {}).get("cleanup", [])
        )
        and capacity.get("model_tree_sha256")
        == {
            name: row["tree_sha256"] for name, row in parent["model_trees"].items()
        }
    ):
        raise ValueError("Attempt-5 parent failure/capacity qualification differs")

    paths = {
        "scientific_protocol": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.json",
        "scientific_protocol_freeze": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.FROZEN.json",
        "authority_registry": ROOT
        / "release/evidence-v1/selective_specialist_registry_v1.FROZEN.json",
        "task_majority_mapping": ROOT / "configs/robomme/task_majority_v1_frozen.json",
        "integrated_runner": ROOT
        / "src/rosclaw_memory/integrations/robomme/integrated_runner.py",
        "provider_bridge": ROOT
        / "src/rosclaw_memory/integrations/robomme/provider_bridge.py",
        "runtime_providers": ROOT
        / "src/rosclaw_memory/integrations/robomme/runtime_providers.py",
        "provider_construction": ROOT
        / "scripts/run_selective_authority_integrated_full16_lane_attempt4.py",
        "attempt5_shard_runner": ROOT
        / "scripts/run_selective_authority_integrated_full16_shard_v4.py",
        "attempt5_lane_runner": ROOT
        / "scripts/run_selective_authority_integrated_full16_lane_attempt5.sh",
        "attempt5_launcher": ROOT
        / "scripts/launch_selective_authority_integrated_full16_attempt5.sh",
        "attempt5_auditor": ROOT
        / "scripts/audit_selective_authority_integrated_full16_attempt5.py",
        "attempt5_monitor": ROOT / "scripts/monitor_integrated_full16_attempt5.py",
        "attempt5_progress_sentinel": ROOT
        / "scripts/monitor_integrated_full16_attempt5_progress.py",
        "attempt5_heartbeat": ROOT
        / "scripts/record_integrated_full16_attempt5_heartbeat.py",
        "attempt5_capacity_script": ROOT
        / "scripts/qualify_integrated_full16_attempt5_capacity.py",
        "attempt5_capacity_receipt": CAPACITY,
        "attempt4_terminal_failure": ATTEMPT4_FAILURE,
        "execution_freezer": Path(__file__).resolve(),
        "memer_api": Path(
            "/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/examples/"
            "robomme/subgoal_prediction/qwenvl/api_memer_local.py"
        ),
    }
    payload = {
        "schema_version": "rosclaw_memory.integrated_full16_attempt5_execution_freeze.v1",
        "protocol_id": "selective_authority_integrated_full16_v1",
        "attempt": 5,
        "frozen_at": datetime.now().astimezone().isoformat(),
        "status": "ATTEMPT5_EXECUTION_FROZEN_BEFORE_OUTCOMES",
        "launch_authorized": True,
        "expected_branches": 2400,
        "integrated_outcomes_before_execution_freeze": 0,
        "historical_result_inputs_supplied_to_runner": 0,
        "attempt4_artifacts_imported_into_attempt5": 0,
        "retry_replacement_backfill_authorized": False,
        "scientific_protocol_changed": False,
        "authority_registry_changed": False,
        "task_mapping_changed": False,
        "model_or_checkpoint_changed": False,
        "policy_seed_task_episode_schedule_changed": False,
        "provider_behavior_changed": False,
        "concurrency_topology_changed_from_attempt4": True,
        "formal_output_root": str(FORMAL_OUTPUT),
        "formal_log_root": str(FORMAL_LOG),
        "formal_output_root_existed_at_freeze": False,
        "formal_log_root_existed_at_freeze": False,
        "parent_execution_freeze": _binding(PARENT),
        "process_isolation": {
            **parent["process_isolation"],
            "concurrent_seed_lanes": 3,
            "all_seed_lanes_start_after_all_six_policy_ports_ready": True,
        },
        "process_lifecycle": {
            "policy_and_lane_process_group_cleanup": True,
            "launch_contract": "one POSIX session and PGID per server/lane supervisor",
            "termination_contract": "SIGTERM entire PGID, bounded wait, then SIGKILL entire PGID",
            "wrapper_pid_only_termination": False,
            "qualified_process_groups": 9,
            "qualification_sigkill_required": 0,
            "qualification_ports_released": 6,
        },
        "gpu_allocation": {
            "seed_7": {"framesamp_gpu": 0, "symbolic_gpu": 3, "client_gpu": 1},
            "seed_42": {"framesamp_gpu": 1, "symbolic_gpu": 3, "client_gpu": 2},
            "seed_123": {"framesamp_gpu": 2, "symbolic_gpu": 3, "client_gpu": 0},
            "xla_python_client_preallocate": False,
            "xla_python_client_mem_fraction": 0.30,
            "qualified_peak_free_mib": {
                str(row["index"]): row["free_mib"] for row in peak
            },
            "minimum_qualified_free_mib": min(row["free_mib"] for row in peak),
            "minimum_required_free_mib": 14000,
            "isaac_sim_may_share_all_four_gpus": True,
            "isaac_sim_stop_or_reconfiguration_authorized": False,
        },
        "ports": parent["ports"],
        "models": parent["models"],
        "model_trees": parent["model_trees"],
        "offline_model_binding": parent["offline_model_binding"],
        "infrastructure_change_from_attempt4": {
            "reason": "Prevent policy descendants from surviving a wrapper-only stop and remove the serial phase transition that triggered the seed-123 boot OOM.",
            "changes": [
                "Every policy server and lane supervisor starts as its own POSIX session/process group.",
                "Cleanup signals the complete process group with a bounded SIGTERM-to-SIGKILL escalation.",
                "All three frozen seed lanes start concurrently from a new empty root after all six policy ports are ready.",
                "The balanced nine-model topology passed a prospective capacity gate with at least 23063 MiB free on every GPU.",
            ],
            "scientific_or_algorithmic_change": False,
            "result_dependent_routing_prompt_model_or_threshold_change": False,
        },
        "post_terminal_blinding_disclosure": failure[
            "scientific_blinding_disclosure"
        ],
        "bindings": {name: _binding(path) for name, path in paths.items()},
        "claim_boundary": "Same-host native Integrated Full16 Attempt-5 execution freeze. It preserves the frozen scientific protocol, weights, prompts, routing, tasks, episodes, and seeds; changes only prospectively qualified execution lifecycle and concurrency; starts from 0/2400; and creates no external clean-room, organizer, leaderboard, SOTA, or real-robot claim.",
    }
    atomic_json(OUTPUT, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(OUTPUT),
                "bindings": len(payload["bindings"]),
                "minimum_qualified_free_mib": payload["gpu_allocation"][
                    "minimum_qualified_free_mib"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
