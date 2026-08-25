#!/usr/bin/env python3
"""Independently validate PatternLock selective test and project frozen Full16 score."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import patternlock_official_test_selective_v1_contract as contract  # noqa: E402

BASELINES = ROOT / "reports/memory_research/PRECOMMIT_FULL16_V1_BASELINES.json"
MAPPING = ROOT / "configs/robomme/task_majority_v1_frozen.json"


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def hierarchical_bootstrap(
    rows: list[dict[str, Any]], comparison: str, *, samples: int = 10_000
) -> list[float]:
    rng = random.Random(20260824 if comparison == "framesamp_success" else 20260825)
    seeds = list(contract.ROLLOUT_SEEDS)
    tasks = sorted({str(row["task"]) for row in rows})
    by_key = {
        (int(row["rollout_seed"]), str(row["task"]), int(row["episode_id"])): row for row in rows
    }
    deltas: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for seed in rng.choices(seeds, k=len(seeds)):
            for task in rng.choices(tasks, k=len(tasks)):
                for episode in rng.choices(list(contract.EPISODES), k=len(contract.EPISODES)):
                    row = by_key[(seed, task, episode)]
                    total += int(bool(row["selective_success"])) - int(bool(row[comparison]))
                    count += 1
        deltas.append(total / count)
    return [percentile(deltas, 0.025), percentile(deltas, 0.975)]


def project_full16(branches: list[dict[str, Any]], registry: dict[str, Any]) -> dict[str, Any]:
    baselines = contract.read_json(BASELINES)
    mapping = contract.read_json(MAPPING)
    if contract.file_sha256(MAPPING) != registry["base_policy_mapping"]["sha256"]:
        raise ValueError("frozen task-majority mapping differs from registry")
    baseline_rows = list(baselines["rows"])
    if len(baseline_rows) != 2400:
        raise ValueError("frozen Full16 baseline row count differs")
    specialist = {contract.key(row): bool(row["success"]) for row in branches}
    projected: list[dict[str, Any]] = []
    for row in baseline_rows:
        value = dict(row)
        if row["task"] == "PatternLock":
            value["selective_success"] = specialist[
                (int(row["rollout_seed"]), int(row["episode_id"]))
            ]
            value["selected_policy"] = registry["specialists"][0]["policy_id"]
            value["authority_decision"] = "AUGMENT"
        else:
            value["selective_success"] = bool(row["task_majority_success"])
            value["selected_policy"] = mapping["mapping"][row["task"]]
            value["authority_decision"] = "BYPASS"
        projected.append(value)
    selective_successes = sum(int(row["selective_success"]) for row in projected)
    framesamp_successes = sum(int(row["framesamp_success"]) for row in projected)
    task_majority_successes = sum(int(row["task_majority_success"]) for row in projected)
    return {
        "schema_version": "rosclaw.selective_portfolio_projection.v1",
        "method": (
            "Frozen compositional projection: replace only the pre-registered PatternLock "
            "task-majority branches with the new matching specialist branches; reuse all other "
            "sealed task-majority outcomes unchanged."
        ),
        "row_count": len(projected),
        "selective_successes": selective_successes,
        "selective_success_rate": selective_successes / len(projected),
        "framesamp_successes": framesamp_successes,
        "framesamp_success_rate": framesamp_successes / len(projected),
        "task_majority_successes": task_majority_successes,
        "task_majority_success_rate": task_majority_successes / len(projected),
        "selective_minus_framesamp": (selective_successes - framesamp_successes) / len(projected),
        "selective_minus_task_majority": (selective_successes - task_majority_successes)
        / len(projected),
        "selective_minus_framesamp_hierarchical_bootstrap_95": hierarchical_bootstrap(
            projected, "framesamp_success"
        ),
        "selective_minus_task_majority_hierarchical_bootstrap_95": hierarchical_bootstrap(
            projected, "task_majority_success"
        ),
        "patternlock_original_task_majority_successes": sum(
            int(row["task_majority_success"]) for row in projected if row["task"] == "PatternLock"
        ),
        "patternlock_selective_successes": sum(
            int(row["selective_success"]) for row in projected if row["task"] == "PatternLock"
        ),
        "rows_sha256": contract.canonical_sha256(projected),
        "integrated_rerun": False,
        "leaderboard_submission_authorized": False,
        "claim_boundary": (
            "This is an exact compositional score over matched sealed branches, not a new "
            "single-process Full16 rerun or official leaderboard submission."
        ),
    }


def validate(
    config_path: Path,
    freeze_path: Path,
    preflight_path: Path,
    result_path: Path,
    run_root: Path,
) -> dict[str, Any]:
    config, freeze = contract.verify_frozen_boundary(config_path, freeze_path)
    preflight = contract.read_json(preflight_path)
    result = contract.read_json(result_path)
    errors: list[str] = []
    if not (
        preflight.get("valid") is True
        and preflight.get("protocol_sha256") == contract.file_sha256(config_path)
        and preflight.get("freeze_sha256") == contract.file_sha256(freeze_path)
    ):
        errors.append("preflight binding differs")
    if not (
        result.get("protocol_sha256") == contract.file_sha256(config_path)
        and result.get("freeze_sha256") == contract.file_sha256(freeze_path)
        and result.get("preflight_sha256") == contract.file_sha256(preflight_path)
    ):
        errors.append("result binding differs")
    branches = list(result.get("branches", []))
    expected_keys = [contract.key(row) for row in config["schedule"]]
    observed_keys = [contract.key(row) for row in branches]
    if observed_keys != expected_keys or len(set(observed_keys)) != 150:
        errors.append("branch schedule is incomplete, duplicated, or reordered")
    branch_receipts: list[dict[str, Any]] = []
    for row in branches:
        seed, episode = contract.key(row)
        branch_dir = run_root / f"seed_{seed}" / f"episode_{episode:03d}"
        if not branch_dir.is_dir():
            errors.append(f"missing branch directory: {seed}/{episode}")
        receipt = row.get("memory_receipt")
        if not isinstance(receipt, dict):
            errors.append(f"missing memory receipt: {seed}/{episode}")
            continue
        if receipt.get("condition") != contract.CONDITION:
            errors.append(f"memory condition differs: {seed}/{episode}")
        if receipt.get("forbidden_model_input_access_count") != 0:
            errors.append(f"forbidden model access: {seed}/{episode}")
        if receipt.get("compiler_receipt", {}).get("forbidden_input_access_count") != 0:
            errors.append(f"forbidden compiler access: {seed}/{episode}")
        branch_receipts.append(
            {
                "rollout_seed": seed,
                "episode": episode,
                "sha256": contract.canonical_sha256(row),
            }
        )
    recomputed = contract.analyze_branches(config, branches)
    if result.get("metrics") != recomputed:
        errors.append("persisted metrics differ from independent recomputation")
    if recomputed.get("complete") is not True:
        errors.append("one or more scheduled branches are not technically complete")
    if recomputed.get("zero_forbidden_model_input_access") is not True:
        errors.append("one or more branches report forbidden model input access")
    registry = contract.read_json(contract.REGISTRY_PATH)
    registry_validation = contract.read_json(contract.REGISTRY_VALIDATION_PATH)
    if not (
        registry_validation.get("valid") is True
        and registry.get("test_outcomes_available_to_registry_selection") is False
        and registry["specialists"][0].get("qualified") is True
    ):
        errors.append("selective specialist registry is not independently qualified")
    projection = project_full16(branches, registry) if not errors else None
    return {
        "schema_version": "rosclaw.patternlock_official_test_selective_validation.v1",
        "protocol_id": contract.PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": (
            "PASS_PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_VALIDATION"
            if not errors
            else "FAIL_PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_VALIDATION"
        ),
        "valid": not errors,
        "errors": errors,
        "artifacts": {
            "config": {"path": str(config_path), "sha256": contract.file_sha256(config_path)},
            "freeze": {"path": str(freeze_path), "sha256": contract.file_sha256(freeze_path)},
            "preflight": {
                "path": str(preflight_path),
                "sha256": contract.file_sha256(preflight_path),
            },
            "result": {"path": str(result_path), "sha256": contract.file_sha256(result_path)},
            "registry": {
                "path": str(contract.REGISTRY_PATH),
                "sha256": contract.file_sha256(contract.REGISTRY_PATH),
            },
            "full16_baselines": {
                "path": str(BASELINES),
                "sha256": contract.file_sha256(BASELINES),
            },
        },
        "branch_receipt_count": len(branch_receipts),
        "branch_receipts": branch_receipts,
        "independently_recomputed_metrics": recomputed,
        "selective_full16_projection": projection,
        "claim_boundary": config["claim_boundary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=contract.DEFAULT_PREFLIGHT)
    parser.add_argument("--result", type=Path, default=contract.DEFAULT_RESULT)
    parser.add_argument("--run-root", type=Path, default=contract.DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_VALIDATION)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".SEAL.json").exists():
        raise FileExistsError("official-test validation already exists")
    value = validate(
        args.config.resolve(),
        args.freeze.resolve(),
        args.preflight.resolve(),
        args.result.resolve(),
        args.run_root.resolve(),
    )
    contract.atomic_json(output, value)
    contract.atomic_json(
        output.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw.validation_seal.v1",
            "protocol_id": contract.PROTOCOL_ID,
            "validation_path": str(output),
            "validation_sha256": contract.file_sha256(output),
            "valid": value["valid"],
            "decision": value["independently_recomputed_metrics"]["decision"],
            "leaderboard_submission_authorized": False,
            "sota_claim_authorized": False,
        },
    )
    print(
        json.dumps(
            {
                "status": value["status"],
                "errors": value["errors"],
                "metrics": value["independently_recomputed_metrics"],
                "selective_full16_projection": value["selective_full16_projection"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
