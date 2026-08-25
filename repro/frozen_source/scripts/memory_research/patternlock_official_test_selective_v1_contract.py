#!/usr/bin/env python3
"""Shared immutable contract for the PatternLock selective official-test closeout."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_ID = "patternlock_official_test_selective_v1"
CONDITION = "compiled_correct_public_rgb_closed_loop"
EPISODES = tuple(range(50))
ROLLOUT_SEEDS = (7, 42, 123)
DEFAULT_CONFIG = ROOT / f"configs/robomme/{PROTOCOL_ID}.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_PREFLIGHT = (
    ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1_PREFLIGHT.json"
)
DEFAULT_RESULT = ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1_RESULT.json"
DEFAULT_VALIDATION = (
    ROOT / "reports/memory_research/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1_VALIDATION.json"
)
DEFAULT_RUN_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}"
REGISTRY_PATH = ROOT / "configs/robomme/selective_specialist_registry_v1.FROZEN.json"
REGISTRY_VALIDATION_PATH = (
    ROOT / "reports/memory_research/SELECTIVE_SPECIALIST_REGISTRY_V1_VALIDATION.json"
)
TEST_METADATA_PATH = Path(
    "/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/third_party/"
    "robomme_benchmark/src/robomme/env_metadata/test/record_dataset_PatternLock_metadata.json"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def schedule() -> list[dict[str, Any]]:
    units = [(seed, episode) for seed in ROLLOUT_SEEDS for episode in EPISODES]
    units.sort(
        key=lambda row: (
            hashlib.sha256(f"{PROTOCOL_ID}|2026082401|{row[0]}|{row[1]}".encode()).digest(),
            row,
        )
    )
    return [
        {
            "branch_ordinal": ordinal,
            "task_id": "PatternLock",
            "episode": episode,
            "rollout_seed": seed,
            "condition": CONDITION,
        }
        for ordinal, (seed, episode) in enumerate(units)
    ]


def key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row["rollout_seed"]), int(row["episode"])


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 1.0]
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def protocol_payload() -> dict[str, Any]:
    registry = read_json(REGISTRY_PATH)
    registration = registry["specialists"][0]
    v12 = read_json(
        ROOT / "configs/robomme/structured_trajectory_patternlock_hard_confirmation_v12.json"
    )
    return {
        "schema_version": "rosclaw.patternlock_official_test_selective.v1",
        "protocol_id": PROTOCOL_ID,
        "status": "TO_BE_FROZEN_BEFORE_EXACT_SPECIALIST_TEST_SOURCE_OR_OUTCOMES",
        "objective": (
            "Evaluate the unchanged evidence-qualified V12 structured-trajectory specialist "
            "on all 50 public official-test PatternLock episodes and three rollout seeds."
        ),
        "scientific_disclosure": (
            "The RoboMME public test metadata and other policies' test outcomes already exist in "
            "this workspace. This is not pristine-first-access or organizer-heldout evidence. The "
            "claim is limited to a frozen-algorithm local public official-test execution."
        ),
        "authority": {
            "registry_path": str(REGISTRY_PATH.relative_to(ROOT)),
            "registry_file_sha256": file_sha256(REGISTRY_PATH),
            "registry_canonical_sha256": registry["registry_sha256"],
            "specialist_id": registration["specialist_id"],
            "policy_id": registration["policy_id"],
            "algorithm_sha256": registration["algorithm_sha256"],
            "decision_for_PatternLock": "AUGMENT",
            "decision_for_all_other_tasks": "BYPASS",
            "selected_before_this_test_outcomes": True,
        },
        "selection_boundary": {
            "source_split": "test",
            "task_id": "PatternLock",
            "episodes": [0, 49],
            "episode_range_semantics": "inclusive",
            "rollout_seeds": list(ROLLOUT_SEEDS),
            "expected_branches": 150,
            "all_scheduled_branches_in_itt": True,
            "retry_replacement_backfill": False,
            "exact_specialist_test_source_resets_before_freeze": 0,
            "exact_specialist_test_policy_outcomes_before_freeze": 0,
        },
        "condition": CONDITION,
        "schedule": schedule(),
        "compiler": v12["compiler"],
        "model": {
            **v12["model"],
            "policy_seed": "follows_rollout_seed",
            "policy_port": 8324,
            "server_seed_follows_rollout_seed": True,
        },
        "execution": {
            **v12["execution"],
            "policy_reset_before_every_branch": True,
            "simulator_reset_once_per_branch": True,
            "retry": False,
            "replacement": False,
            "backfill": False,
            "overwrite": False,
        },
        "statistics": {
            "official_score": "successes / 150 branches",
            "effective_inference_unit": "50 episode clusters",
            "cluster_binary_rule": "at least two of three rollout seeds succeed",
            "cluster_interval": "Wilson 95% over 50 binary episode-majority clusters",
            "published_non_oracle_reference": 0.5356,
            "reference_use": "descriptive task-level candidate comparison only",
        },
        "decision_policy": {
            "minimum_candidate": (
                "all 150 branches complete; zero forbidden access; branch SR>=0.60; "
                "episode-majority SR>=0.60"
            ),
            "strong_candidate": (
                "minimum candidate plus branch SR>=0.70 and episode-majority Wilson 95% "
                "lower bound>0.5356"
            ),
            "stop": "any forbidden access, incomplete terminal matrix, or branch SR<0.60",
            "no_posthoc_threshold_change": True,
        },
        "metadata_binding": {
            "path": str(TEST_METADATA_PATH),
            "sha256": file_sha256(TEST_METADATA_PATH),
            "record_count": 50,
        },
        "claim_boundary": (
            "A pass is local public official-test task-level evidence for the frozen PatternLock "
            "specialist. It is not a leaderboard submission, organizer-heldout result, whole-"
            "benchmark SOTA, real-robot result, or pristine test-access claim."
        ),
    }


def verify_frozen_boundary(
    config_path: Path = DEFAULT_CONFIG, freeze_path: Path = DEFAULT_FREEZE
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(config_path)
    freeze = read_json(freeze_path)
    expected_schedule = schedule()
    if config.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("official-test protocol id differs")
    if config.get("schedule") != expected_schedule:
        raise ValueError("official-test schedule differs")
    if freeze.get("status") != "FROZEN_BEFORE_EXACT_SPECIALIST_TEST_SOURCE_OR_OUTCOMES":
        raise ValueError("official-test freeze status differs")
    if freeze.get("protocol_sha256") != file_sha256(config_path):
        raise ValueError("official-test protocol bytes differ")
    if freeze.get("exact_specialist_test_source_resets_before_freeze") != 0:
        raise ValueError("official-test source was reset before freeze")
    if freeze.get("exact_specialist_test_policy_outcomes_before_freeze") != 0:
        raise ValueError("official-test specialist outcomes existed before freeze")
    if freeze.get("retry_replacement_backfill_authorized") is not False:
        raise ValueError("official-test retry/replacement/backfill boundary differs")
    if file_sha256(TEST_METADATA_PATH) != config["metadata_binding"]["sha256"]:
        raise ValueError("official PatternLock test metadata differs")
    for name, binding in freeze.get("bindings", {}).items():
        path = resolve(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"official-test implementation binding differs: {name}/{path}")
    return config, freeze


def analyze_branches(config: dict[str, Any], branches: list[dict[str, Any]]) -> dict[str, Any]:
    expected_schedule = config["schedule"]
    by_key = {key(row): row for row in branches}
    complete = bool(
        len(branches) == 150
        and len(by_key) == 150
        and all(
            {
                "branch_ordinal": row.get("branch_ordinal"),
                "task_id": row.get("task_id"),
                "episode": row.get("episode"),
                "rollout_seed": row.get("rollout_seed"),
                "condition": row.get("condition"),
            }
            == scheduled
            for row, scheduled in zip(branches, expected_schedule, strict=True)
        )
        and all(row.get("technical_error") is None for row in branches)
        and all(row.get("outcome") in {"success", "fail", "timeout"} for row in branches)
        and all(bool(row.get("success")) == (row.get("outcome") == "success") for row in branches)
    )
    zero_forbidden = bool(
        complete
        and all(
            row.get("oracle_subgoal_access_count") == 0
            and row.get("hidden_state_access_count") == 0
            and row.get("outcome_access_for_model_input_count") == 0
            and row.get("memory_receipt", {}).get("forbidden_model_input_access_count") == 0
            and row.get("memory_receipt", {})
            .get("compiler_receipt", {})
            .get("forbidden_input_access_count")
            == 0
            for row in branches
        )
    )
    total_successes = sum(int(bool(row.get("success"))) for row in branches)
    by_seed = {
        str(seed): sum(int(bool(by_key[(seed, episode)]["success"])) for episode in EPISODES)
        if complete
        else 0
        for seed in ROLLOUT_SEEDS
    }
    clusters: list[dict[str, Any]] = []
    if complete:
        for episode in EPISODES:
            outcomes = [int(bool(by_key[(seed, episode)]["success"])) for seed in ROLLOUT_SEEDS]
            clusters.append(
                {
                    "episode": episode,
                    "seed_successes": sum(outcomes),
                    "majority_success": sum(outcomes) >= 2,
                    "seed_invariant": len(set(outcomes)) == 1,
                }
            )
    cluster_successes = sum(int(row["majority_success"]) for row in clusters)
    branch_rate = total_successes / 150 if complete else 0.0
    cluster_rate = cluster_successes / 50 if complete else 0.0
    interval = wilson(cluster_successes, 50) if complete else [0.0, 1.0]
    checks = {
        "S0_ALL_150_BRANCHES_TECHNICALLY_COMPLETE": complete,
        "S1_ZERO_FORBIDDEN_MODEL_INPUT_ACCESS": zero_forbidden,
        "S2_BRANCH_SUCCESS_RATE_AT_LEAST_0_60": branch_rate >= 0.60,
        "S3_EPISODE_MAJORITY_SUCCESS_RATE_AT_LEAST_0_60": cluster_rate >= 0.60,
    }
    candidate = all(checks.values())
    strong = bool(candidate and branch_rate >= 0.70 and interval[0] > 0.5356)
    if strong:
        decision = "STRONG_PATTERNLOCK_PUBLIC_TEST_TASK_LEVEL_CANDIDATE"
    elif candidate:
        decision = "PASS_PATTERNLOCK_PUBLIC_TEST_SELECTIVE_SPECIALIST"
    elif complete and (not zero_forbidden or branch_rate < 0.60):
        decision = "STOP_PATTERNLOCK_PUBLIC_TEST_SELECTIVE_SPECIALIST"
    else:
        decision = "INCOMPLETE_PATTERNLOCK_PUBLIC_TEST_SELECTIVE_SPECIALIST"
    return {
        "complete": complete,
        "zero_forbidden_model_input_access": zero_forbidden,
        "successes": total_successes,
        "branches": 150,
        "branch_success_rate": branch_rate,
        "successes_by_seed": by_seed,
        "episode_majority_successes": cluster_successes,
        "effective_episode_clusters": 50,
        "episode_majority_success_rate": cluster_rate,
        "episode_majority_wilson_95": interval,
        "seed_invariant_episode_count": sum(int(row["seed_invariant"]) for row in clusters),
        "clusters": clusters,
        "checks": checks,
        "candidate_gate_passed": candidate,
        "strong_candidate_gate_passed": strong,
        "decision": decision,
        "leaderboard_submission_authorized": False,
        "sota_claim_authorized": False,
    }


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
