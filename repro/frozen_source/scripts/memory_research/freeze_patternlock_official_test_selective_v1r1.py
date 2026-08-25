#!/usr/bin/env python3
"""Freeze the V1R1 adapter correction after one source reset, before outcomes."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import patternlock_official_test_selective_v1r1_contract as contract  # noqa: E402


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
        raise FileExistsError("V1R1 protocol is already frozen")
    if any(path.exists() for path in future_outputs):
        raise FileExistsError("V1R1 source, run, preflight, result, or validation exists")

    v1_config = contract.read_json(contract.V1_CONFIG)
    v1_freeze = contract.read_json(contract.V1_FREEZE)
    failure = contract.read_json(contract.V1_FAILURE)
    if not (
        v1_freeze.get("protocol_sha256") == contract.file_sha256(contract.V1_CONFIG)
        and failure.get("status") == "TERMINAL_PREFLIGHT_ADAPTER_FAILURE_NO_POLICY_OUTCOMES"
        and failure.get("exposure", {}).get("official_test_source_resets_after_freeze") == 1
        and failure.get("failure", {}).get("policy_actions_observed") == 0
        and failure.get("failure", {}).get("policy_outcomes_observed") == 0
    ):
        raise ValueError("V1 terminal preflight boundary differs")
    for name, binding in v1_freeze.get("bindings", {}).items():
        path = contract.resolve(binding["path"])
        if not path.is_file() or contract.file_sha256(path) != binding["sha256"]:
            raise ValueError(f"V1 frozen binding differs: {name}")

    wrapper_paths = {
        "v1_config": contract.V1_CONFIG,
        "v1_freeze": contract.V1_FREEZE,
        "v1_preflight_failure": contract.V1_FAILURE,
        "v1r1_contract": ROOT
        / "scripts/memory_research/patternlock_official_test_selective_v1r1_contract.py",
        "v1r1_freeze_builder": Path(__file__).resolve(),
        "v1r1_preflight": ROOT
        / "scripts/memory_research/prepare_patternlock_official_test_selective_v1r1.py",
        "v1r1_runner": ROOT
        / "scripts/memory_research/run_patternlock_official_test_selective_v1r1.py",
        "v1r1_validator": ROOT
        / "scripts/memory_research/validate_patternlock_official_test_selective_v1r1.py",
        "v1r1_launcher": ROOT
        / "scripts/memory_research/launch_patternlock_official_test_selective_v1r1.sh",
        "v1r1_test": ROOT
        / "rosclaw/tests/memory_research/test_patternlock_official_test_selective_v1r1.py",
    }
    if any(not path.is_file() for path in wrapper_paths.values()):
        missing = [str(path) for path in wrapper_paths.values() if not path.is_file()]
        raise FileNotFoundError(f"V1R1 wrapper binding missing: {missing}")
    bindings = dict(v1_freeze["bindings"])
    bindings.update({name: bind(path) for name, path in wrapper_paths.items()})

    config = contract.protocol_payload()
    invariant_fields = (
        "authority",
        "condition",
        "schedule",
        "compiler",
        "model",
        "execution",
        "statistics",
        "decision_policy",
        "metadata_binding",
    )
    if any(config[field] != v1_config[field] for field in invariant_fields):
        raise ValueError("V1R1 changes a frozen algorithm, schedule, model, or decision field")
    write_exclusive(config_path, config)
    freeze = {
        "schema_version": "rosclaw.patternlock_official_test_selective_freeze.v1r1",
        "protocol_id": contract.PROTOCOL_ID,
        "status": "FROZEN_AFTER_ONE_SOURCE_RESET_BEFORE_POLICY_OUTCOMES",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "protocol_path": str(config_path.relative_to(ROOT)),
        "protocol_sha256": contract.file_sha256(config_path),
        "bindings": bindings,
        "algorithm_sha256": v1_freeze["algorithm_sha256"],
        "scheduled_branch_count": 150,
        "effective_episode_cluster_count": 50,
        "exact_specialist_test_source_resets_before_freeze": 1,
        "source_exposed_episodes_before_freeze": [0],
        "exact_specialist_test_policy_outcomes_before_freeze": 0,
        "adapter_only_correction": True,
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
                "source_resets_disclosed": 1,
                "policy_outcomes_before_freeze": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
