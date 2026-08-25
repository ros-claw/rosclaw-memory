#!/usr/bin/env python3
"""Freeze the PatternLock public official-test specialist before source resets."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import patternlock_official_test_selective_v1_contract as contract  # noqa: E402

CHECKPOINT = POLICY_REPO / "runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"


def bind(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": contract.file_sha256(path)}


def write_exclusive(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> int:
    config_path = contract.DEFAULT_CONFIG
    freeze_path = contract.DEFAULT_FREEZE
    source_root = contract.DEFAULT_RUN_ROOT.parent / f"{contract.PROTOCOL_ID}_source"
    future_outputs = (
        source_root,
        contract.DEFAULT_RUN_ROOT,
        contract.DEFAULT_PREFLIGHT,
        contract.DEFAULT_PREFLIGHT.with_suffix(".SEAL.json"),
        contract.DEFAULT_RESULT,
        contract.DEFAULT_VALIDATION,
        contract.DEFAULT_VALIDATION.with_suffix(".SEAL.json"),
    )
    if config_path.exists() or freeze_path.exists():
        raise FileExistsError("official-test selective protocol is already frozen")
    if any(path.exists() for path in future_outputs):
        raise FileExistsError("official-test source, run, preflight, result, or validation exists")

    registry = contract.read_json(contract.REGISTRY_PATH)
    registry_validation = contract.read_json(contract.REGISTRY_VALIDATION_PATH)
    specialists = registry.get("specialists", [])
    if not (
        registry.get("status") == "FROZEN_BEFORE_PATTERNLOCK_OFFICIAL_SPECIALIST_OUTCOMES"
        and registry.get("default_decision") == "BYPASS"
        and registry.get("test_outcomes_available_to_registry_selection") is False
        and registry_validation.get("valid") is True
        and len(specialists) == 1
        and specialists[0].get("task_ids") == ["PatternLock"]
        and specialists[0].get("qualified") is True
    ):
        raise ValueError("selective specialist registry boundary differs")

    algorithm_bindings = specialists[0]["algorithm_bindings"]
    observed_algorithm_sha256 = contract.canonical_sha256(algorithm_bindings)
    if observed_algorithm_sha256 != specialists[0]["algorithm_sha256"]:
        raise ValueError("registry algorithm canonical hash differs")
    for name, binding in algorithm_bindings.items():
        path = contract.resolve(binding["path"])
        if not path.is_file() or contract.file_sha256(path) != binding["sha256"]:
            raise ValueError(f"registry algorithm binding differs: {name}")

    implementation_paths = {
        "contract": ROOT
        / "scripts/memory_research/patternlock_official_test_selective_v1_contract.py",
        "freeze_builder": Path(__file__).resolve(),
        "preflight": ROOT
        / "scripts/memory_research/prepare_patternlock_official_test_selective_v1.py",
        "runner": ROOT / "scripts/memory_research/run_patternlock_official_test_selective_v1.py",
        "validator": ROOT
        / "scripts/memory_research/validate_patternlock_official_test_selective_v1.py",
        "launcher": ROOT
        / "scripts/memory_research/launch_patternlock_official_test_selective_v1.sh",
        "metrics_test": ROOT
        / "rosclaw/tests/memory_research/test_patternlock_official_test_selective_v1.py",
        "authority": ROOT / "rosclaw/src/rosclaw/memory/policy/authority.py",
        "event_writer": ROOT
        / "rosclaw/src/rosclaw/memory_research/intervention/query_conditioned_event_capsule_v1.py",
        "structured_compiler": ROOT
        / "rosclaw/src/rosclaw/memory_research/intervention/structured_trajectory_memory_v1.py",
        "v9_preflight_engine": ROOT
        / "scripts/memory_research/prepare_structured_trajectory_closed_loop_patternlock_screen_v9.py",
        "v11_source_engine": ROOT
        / "scripts/memory_research/prepare_structured_trajectory_patternlock_blind_replication_v11.py",
        "v9_runner_engine": ROOT
        / "scripts/memory_research/run_structured_trajectory_closed_loop_patternlock_screen_v9.py",
        "v9_runner_base": ROOT
        / "scripts/memory_research/run_visual_history_capsule_auto_retrieval_v2.py",
        "official_pilot_base": ROOT
        / "scripts/memory_research/run_grounded_history_capsule_paired_pilot_v1.py",
        "branch_replay": ROOT / "rosclaw/src/rosclaw/memory/policy/branch_replay.py",
        "source_runtime_boundary": ROOT
        / "rosclaw/src/rosclaw/memory_research/content/robomme_multitask_source_runtime_bound_v1.py",
        "policy_server": POLICY_REPO / "scripts/serve_policy.py",
        "official_client": POLICY_REPO / "examples/robomme/eval.py",
        "official_env_runner": POLICY_REPO / "examples/robomme/env_runner.py",
        "official_client_utils": POLICY_REPO / "examples/robomme/utils.py",
        "official_subgoal_predictor": POLICY_REPO / "examples/robomme/subgoal_predictor.py",
        "patternlock_environment": POLICY_REPO
        / "third_party/robomme_benchmark/src/robomme/robomme_env/PatternLock.py",
        "policy_implementation": POLICY_REPO / "src/mme_vla_suite/policies/policy.py",
        "robomme_policy_implementation": POLICY_REPO
        / "src/mme_vla_suite/policies/robomme_policy.py",
        "task_majority_mapping": ROOT / "configs/robomme/task_majority_v1_frozen.json",
        "full16_baselines": ROOT / "reports/memory_research/PRECOMMIT_FULL16_V1_BASELINES.json",
        "v12_protocol": ROOT
        / "configs/robomme/structured_trajectory_patternlock_hard_confirmation_v12.json",
        "v12_freeze": ROOT
        / "configs/robomme/structured_trajectory_patternlock_hard_confirmation_v12.FROZEN.json",
        "v12_result": ROOT
        / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.json",
        "v12_validation": ROOT
        / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12_VALIDATION.json",
        "specialist_registry": contract.REGISTRY_PATH,
        "specialist_registry_validation": contract.REGISTRY_VALIDATION_PATH,
        "official_test_metadata": contract.TEST_METADATA_PATH,
    }
    if any(not path.is_file() for path in implementation_paths.values()):
        missing = [str(path) for path in implementation_paths.values() if not path.is_file()]
        raise FileNotFoundError(f"official-test binding missing: {missing}")
    bindings = {name: bind(path) for name, path in implementation_paths.items()}

    source_trees = (
        POLICY_REPO / "src/mme_vla_suite",
        POLICY_REPO / "src/openpi",
        POLICY_REPO / "packages/openpi-client/src/openpi_client",
        POLICY_REPO / "third_party/robomme_benchmark/src/robomme",
    )
    policy_source_files = sorted(
        path for tree in source_trees for path in tree.rglob("*.py") if path.is_file()
    )
    if not policy_source_files:
        raise FileNotFoundError("policy/environment source trees are empty")
    for ordinal, path in enumerate(policy_source_files):
        bindings[f"policy_environment_source_{ordinal:04d}"] = bind(path)

    checkpoint_files = sorted(path for path in CHECKPOINT.rglob("*") if path.is_file())
    if not checkpoint_files:
        raise FileNotFoundError(f"empty model checkpoint: {CHECKPOINT}")
    for ordinal, path in enumerate(checkpoint_files):
        bindings[f"checkpoint_{ordinal:03d}"] = bind(path)

    config = contract.protocol_payload()
    write_exclusive(config_path, config)
    freeze = {
        "schema_version": "rosclaw.patternlock_official_test_selective_freeze.v1",
        "protocol_id": contract.PROTOCOL_ID,
        "status": "FROZEN_BEFORE_EXACT_SPECIALIST_TEST_SOURCE_OR_OUTCOMES",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "protocol_path": str(config_path.relative_to(ROOT)),
        "protocol_sha256": contract.file_sha256(config_path),
        "bindings": bindings,
        "algorithm_sha256": observed_algorithm_sha256,
        "scheduled_branch_count": 150,
        "effective_episode_cluster_count": 50,
        "checkpoint_file_count": len(checkpoint_files),
        "policy_environment_source_file_count": len(policy_source_files),
        "exact_specialist_test_source_resets_before_freeze": 0,
        "exact_specialist_test_policy_outcomes_before_freeze": 0,
        "retry_replacement_backfill_authorized": False,
        "postfreeze_algorithm_threshold_or_schedule_change_authorized": False,
        "leaderboard_submission_authorized": False,
        "sota_claim_authorized": False,
    }
    write_exclusive(freeze_path, freeze)
    print(
        json.dumps(
            {
                "status": freeze["status"],
                "protocol_sha256": freeze["protocol_sha256"],
                "scheduled_branch_count": freeze["scheduled_branch_count"],
                "checkpoint_file_count": freeze["checkpoint_file_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
