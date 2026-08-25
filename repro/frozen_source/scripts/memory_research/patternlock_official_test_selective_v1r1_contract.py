#!/usr/bin/env python3
"""Corrected pre-outcome contract for the PatternLock selective public test."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import patternlock_official_test_selective_v1_contract as v1

ROOT = v1.ROOT
PROTOCOL_ID = "patternlock_official_test_selective_v1r1"
CONDITION = v1.CONDITION
EPISODES = v1.EPISODES
ROLLOUT_SEEDS = v1.ROLLOUT_SEEDS
DEFAULT_CONFIG = ROOT / f"configs/robomme/{PROTOCOL_ID}.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_PREFLIGHT = (
    ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_PREFLIGHT.json"
)
DEFAULT_RESULT = (
    ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"
)
DEFAULT_VALIDATION = (
    ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.json"
)
DEFAULT_RUN_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}"
REGISTRY_PATH = v1.REGISTRY_PATH
REGISTRY_VALIDATION_PATH = v1.REGISTRY_VALIDATION_PATH
TEST_METADATA_PATH = v1.TEST_METADATA_PATH
V1_CONFIG = v1.DEFAULT_CONFIG
V1_FREEZE = v1.DEFAULT_FREEZE
V1_FAILURE = (
    ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1_PREFLIGHT_FAILURE.json"
)

file_sha256 = v1.file_sha256
canonical_sha256 = v1.canonical_sha256
read_json = v1.read_json
atomic_json = v1.atomic_json
resolve = v1.resolve
schedule = v1.schedule
key = v1.key
wilson = v1.wilson
analyze_branches = v1.analyze_branches


def protocol_payload() -> dict[str, Any]:
    payload = copy.deepcopy(read_json(V1_CONFIG))
    v12 = read_json(
        ROOT / "configs/robomme/structured_trajectory_patternlock_hard_confirmation_v12.json"
    )
    payload.update(
        {
            "schema_version": "rosclaw.patternlock_official_test_selective.v1r1",
            "protocol_id": PROTOCOL_ID,
            "status": "TO_BE_FROZEN_AFTER_ONE_SOURCE_RESET_BUT_BEFORE_POLICY_OUTCOMES",
            "correction": {
                "type": "ADAPTER_ONLY_PROVENANCE_FIELD_CORRECTION",
                "field_added": "evidence_bindings.public_camera_source",
                "v1_failure_path": str(V1_FAILURE.relative_to(ROOT)),
                "v1_failure_sha256": file_sha256(V1_FAILURE),
                "algorithm_changed": False,
                "compiler_parameters_changed": False,
                "model_or_checkpoint_changed": False,
                "schedule_changed": False,
                "decision_thresholds_changed": False,
                "statistics_changed": False,
            },
            "scientific_disclosure": (
                "V1 failed during adapter preflight after one test source reset and before any "
                "policy model, action, or outcome. V1R1 adds only the provenance field required "
                "by the unchanged V9 compiler. The algorithm and registry were frozen before "
                "source access, but V1R1 itself is not a pristine-source protocol."
            ),
            "evidence_bindings": {
                "public_camera_source": v12["evidence_bindings"]["public_camera_source"]
            },
            "claim_boundary": (
                "A pass is local public official-test task-level evidence for an algorithm and "
                "selection frozen before outcomes. Episode 0 source was exposed once during the "
                "terminal V1 adapter failure. This is not a pristine-source, leaderboard, "
                "organizer-heldout, whole-benchmark SOTA, or real-robot claim."
            ),
        }
    )
    payload["selection_boundary"].update(
        {
            "exact_specialist_test_source_resets_before_v1r1_freeze": 1,
            "source_exposed_episodes_before_v1r1_freeze": [0],
            "exact_specialist_test_policy_outcomes_before_v1r1_freeze": 0,
        }
    )
    return payload


def verify_frozen_boundary(
    config_path: Path = DEFAULT_CONFIG, freeze_path: Path = DEFAULT_FREEZE
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(config_path)
    freeze = read_json(freeze_path)
    if config.get("protocol_id") != PROTOCOL_ID or config.get("schedule") != schedule():
        raise ValueError("V1R1 protocol id or inherited schedule differs")
    if freeze.get("status") != "FROZEN_AFTER_ONE_SOURCE_RESET_BEFORE_POLICY_OUTCOMES":
        raise ValueError("V1R1 freeze status differs")
    if freeze.get("protocol_sha256") != file_sha256(config_path):
        raise ValueError("V1R1 protocol bytes differ")
    if freeze.get("exact_specialist_test_source_resets_before_freeze") != 1:
        raise ValueError("V1R1 disclosed source exposure differs")
    if freeze.get("exact_specialist_test_policy_outcomes_before_freeze") != 0:
        raise ValueError("V1R1 policy outcomes existed before freeze")
    if freeze.get("retry_replacement_backfill_authorized") is not False:
        raise ValueError("V1R1 retry/replacement/backfill boundary differs")
    if file_sha256(TEST_METADATA_PATH) != config["metadata_binding"]["sha256"]:
        raise ValueError("official PatternLock test metadata differs")
    for name, binding in freeze.get("bindings", {}).items():
        path = resolve(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"V1R1 implementation binding differs: {name}/{path}")
    return config, freeze


__all__ = [
    "CONDITION",
    "DEFAULT_CONFIG",
    "DEFAULT_FREEZE",
    "DEFAULT_PREFLIGHT",
    "DEFAULT_RESULT",
    "DEFAULT_RUN_ROOT",
    "DEFAULT_VALIDATION",
    "EPISODES",
    "PROTOCOL_ID",
    "REGISTRY_PATH",
    "REGISTRY_VALIDATION_PATH",
    "ROLLOUT_SEEDS",
    "ROOT",
    "TEST_METADATA_PATH",
    "analyze_branches",
    "atomic_json",
    "canonical_sha256",
    "file_sha256",
    "key",
    "protocol_payload",
    "read_json",
    "resolve",
    "schedule",
    "verify_frozen_boundary",
    "wilson",
]
