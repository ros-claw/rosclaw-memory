#!/usr/bin/env python3
"""Fail-closed final analysis for the completed Integrated Full16 matrix.

The analyzer first checks file counts only.  Until exactly 2400 terminal records
and 2400 integrated receipts exist, it does not parse any integrated receipt and
returns ``WAITING_FOR_2400_WITHOUT_OUTCOME_READ``.  Once complete, it verifies
the separately frozen analysis receipt and schema-amended scientific audit,
then computes the preregistered endpoints from all retained branches.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

OUTPUT_ROOT = ROOT / "artifacts/experiments/selective_authority_integrated_full16_v1"
FINAL_RESULT = OUTPUT_ROOT / "INTEGRATED_FINAL_ANALYSIS_V1.json"
AMENDED_AUDIT_RESULT = OUTPUT_ROOT / "INTEGRATED_RESULT_SCHEMA_AMENDED_V2.json"
ANALYSIS_FREEZE = ROOT / (
    "artifacts/evidence/integrated_full16_final_analysis_freeze_v1.json"
)
BASELINE = ROOT / "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json"
PATTERNLOCK = ROOT / (
    "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"
)
EXPECTED_BRANCHES = 2400
EXPECTED_SEEDS = (7, 42, 123)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260830
TASK_SUITES = {
    "Counting": ("BinFill", "PickXtimes", "SwingXtimes", "StopCube"),
    "Persistent": (
        "ButtonUnmask",
        "VideoUnmask",
        "VideoUnmaskSwap",
        "ButtonUnmaskSwap",
    ),
    "Referential": (
        "PickHighlight",
        "VideoRepick",
        "VideoPlaceButton",
        "VideoPlaceOrder",
    ),
    "Behavior": ("MoveCube", "InsertPeg", "PatternLock", "RouteStick"),
}
TASK_TO_SUITE = {
    task: suite for suite, tasks in TASK_SUITES.items() for task in tasks
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _metric(successes: int, trials: int) -> dict[str, Any]:
    return {
        "successes": successes,
        "trials": trials,
        "rate": successes / trials if trials else None,
        "wilson_95": _wilson(successes, trials) if trials else None,
    }


def _wilson(
    successes: int, trials: int, z: float = 1.959963984540054
) -> list[float]:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Wilson interval requires 0 <= successes <= trials")
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return [center - margin, center + margin]


def _exact_mcnemar_two_sided(gains: int, harms: int) -> float:
    discordant = gains + harms
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(gains, harms) + 1))
    return min(1.0, float(Fraction(2 * tail, 2**discordant)))


def _paired_cluster_bootstrap(
    rows: Iterable[dict[str, Any]],
    *,
    comparator_field: str,
) -> dict[str, Any]:
    clusters: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        clusters[(str(row["task"]), int(row["episode"]))].append(
            float(row["integrated_success"]) - float(row[comparator_field])
        )
    if len(clusters) != 800 or any(len(values) != 3 for values in clusters.values()):
        raise ValueError("paired bootstrap requires 800 complete three-seed clusters")
    deltas = np.asarray(
        [np.mean(clusters[key]) for key in sorted(clusters)], dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for index in range(BOOTSTRAP_REPLICATES):
        sample = rng.integers(0, len(deltas), len(deltas))
        draws[index] = deltas[sample].mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "cluster_unit": "task_episode_retaining_three_seed_triplet",
        "cluster_count": len(clusters),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "observed_delta": float(deltas.mean()),
        "ci_95": [float(low), float(high)],
    }


def _paired_comparison(
    rows: list[dict[str, Any]], comparator_field: str, comparator_name: str
) -> dict[str, Any]:
    integrated = sum(int(row["integrated_success"]) for row in rows)
    comparator = sum(int(row[comparator_field]) for row in rows)
    gains = sum(
        int(row["integrated_success"] and not row[comparator_field]) for row in rows
    )
    harms = sum(
        int(not row["integrated_success"] and row[comparator_field]) for row in rows
    )
    both_success = sum(
        int(row["integrated_success"] and row[comparator_field]) for row in rows
    )
    both_failure = len(rows) - gains - harms - both_success
    return {
        "comparator": comparator_name,
        "integrated_successes": integrated,
        "comparator_successes": comparator,
        "trials": len(rows),
        "delta_successes": integrated - comparator,
        "delta_rate": (integrated - comparator) / len(rows),
        "paired_table": {
            "both_success": both_success,
            "integrated_gain": gains,
            "integrated_harm": harms,
            "both_failure": both_failure,
        },
        "exact_mcnemar_two_sided_p": _exact_mcnemar_two_sided(gains, harms),
        "paired_cluster_bootstrap": _paired_cluster_bootstrap(
            rows, comparator_field=comparator_field
        ),
    }


def _verify_analysis_freeze(freeze_path: Path = ANALYSIS_FREEZE) -> dict[str, Any]:
    freeze = _load(freeze_path)
    bindings = freeze.get("content_bindings", {})
    required = {
        "scripts/analyze_integrated_full16_final_v1.py": Path(__file__).resolve(),
        "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json": BASELINE,
        "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json": PATTERNLOCK,
        "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py": ROOT
        / "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py",
        "artifacts/evidence/integrated_full16_frozen_auditor_schema_amendment_v2.json": ROOT
        / "artifacts/evidence/integrated_full16_frozen_auditor_schema_amendment_v2.json",
        "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json",
    }
    errors: list[str] = []
    for name, path in required.items():
        expected = bindings.get(name)
        actual = file_sha256(path) if path.is_file() else None
        if actual != expected:
            errors.append(f"analysis binding differs: {name}")
    if not (
        freeze.get("status") == "FROZEN_FINAL_ANALYSIS_BEFORE_COMPLETE_MATRIX"
        and freeze.get("bootstrap", {}).get("replicates") == BOOTSTRAP_REPLICATES
        and freeze.get("bootstrap", {}).get("seed") == BOOTSTRAP_SEED
        and freeze.get("scientific_outcomes_aggregated_at_freeze") == 0
        and freeze.get("running_experiment_change") is False
    ):
        errors.append("analysis freeze contract differs")
    if errors:
        raise ValueError("; ".join(errors))
    return freeze


def preflight(
    output_root: Path = OUTPUT_ROOT,
    *,
    freeze_path: Path = ANALYSIS_FREEZE,
) -> dict[str, Any]:
    freeze = _verify_analysis_freeze(freeze_path)
    terminals = sum(1 for _ in output_root.rglob("TERMINAL.json"))
    terminal_errors = sum(1 for _ in output_root.rglob("TERMINAL_ERROR.json"))
    receipts = (
        sum(1 for _ in (output_root / "receipts").rglob("*.json"))
        if (output_root / "receipts").is_dir()
        else 0
    )
    ready = terminals == receipts == EXPECTED_BRANCHES and terminal_errors == 0
    return {
        "schema_version": "rosclaw_memory.integrated_full16_final_analysis_preflight.v1",
        "status": (
            "READY_TO_READ_COMPLETE_MATRIX"
            if ready
            else "WAITING_FOR_2400_WITHOUT_OUTCOME_READ"
        ),
        "ready": ready,
        "expected_branches": EXPECTED_BRANCHES,
        "terminal_receipts_counted_by_filename": terminals,
        "terminal_error_receipts_counted_by_filename": terminal_errors,
        "integrated_receipts_counted_by_filename": receipts,
        "integrated_outcome_values_read": 0,
        "integrated_scientific_metrics_computed": 0,
        "analysis_freeze_path": str(freeze_path),
        "analysis_freeze_status": freeze["status"],
    }


def _build_projection(
    baseline_rows: list[dict[str, Any]], patternlock_branches: list[dict[str, Any]]
) -> dict[tuple[str, int, int], bool]:
    specialist = {
        (int(row["episode"]), int(row["rollout_seed"])): bool(row["success"])
        for row in patternlock_branches
    }
    if len(specialist) != 150 or sum(specialist.values()) != 140:
        raise ValueError("frozen PatternLock comparator differs from 140/150")
    projection: dict[tuple[str, int, int], bool] = {}
    for row in baseline_rows:
        key = (str(row["task"]), int(row["episode_id"]), int(row["rollout_seed"]))
        projection[key] = (
            specialist[(key[1], key[2])]
            if key[0] == "PatternLock"
            else bool(row["task_majority_success"])
        )
    if len(projection) != EXPECTED_BRANCHES or sum(projection.values()) != 1283:
        raise ValueError("exact frozen projection differs from 1283/2400")
    return projection


def analyze_rows(
    integrated_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    patternlock_branches: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_by_key = {
        (str(row["task"]), int(row["episode_id"]), int(row["rollout_seed"])): row
        for row in baseline_rows
    }
    if not (
        len(baseline_rows) == len(baseline_by_key) == EXPECTED_BRANCHES
        and sum(bool(row["task_majority_success"]) for row in baseline_rows) == 1225
        and sum(bool(row["framesamp_success"]) for row in baseline_rows) == 1079
    ):
        raise ValueError("frozen Full16 baseline differs")
    projection = _build_projection(baseline_rows, patternlock_branches)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    decision_counts: Counter[str] = Counter()
    provider_counts: Counter[str] = Counter()
    for source in integrated_rows:
        key = (
            str(source.get("task_id")),
            int(source.get("episode", -1)),
            int(source.get("rollout_seed", -1)),
        )
        baseline = baseline_by_key.get(key)
        if baseline is None:
            errors.append(f"integrated key absent from frozen baseline: {key}")
            continue
        if type(source.get("success")) is not bool:
            errors.append(f"integrated success is not boolean: {key}")
            continue
        route = source.get("route", {})
        decision_counts[str(route.get("decision"))] += 1
        provider_counts[str(route.get("provider_id"))] += 1
        if source.get("technical_error") is not None:
            errors.append(f"integrated technical error: {key}")
        rows.append(
            {
                "task": key[0],
                "episode": key[1],
                "seed": key[2],
                "suite": TASK_TO_SUITE.get(key[0]),
                "decision": route.get("decision"),
                "provider_id": route.get("provider_id"),
                "steps": int(source.get("steps", 0)),
                "integrated_success": bool(source["success"]),
                "task_majority_success": bool(baseline["task_majority_success"]),
                "framesamp_success": bool(baseline["framesamp_success"]),
                "projection_success": projection[key],
            }
        )
    keys = {(row["task"], row["episode"], row["seed"]) for row in rows}
    expected_tasks = set(TASK_TO_SUITE)
    complete = (
        len(integrated_rows) == len(rows) == len(keys) == EXPECTED_BRANCHES
        and {row["task"] for row in rows} == expected_tasks
        and {row["seed"] for row in rows} == set(EXPECTED_SEEDS)
        and all(row["suite"] is not None for row in rows)
        and decision_counts == Counter({"bypass": 2250, "augment": 150})
        and not errors
    )
    if not complete:
        raise ValueError("integrated analysis matrix differs: " + "; ".join(errors[:20]))

    def grouped(field: str) -> dict[str, Any]:
        values: dict[str, list[bool]] = defaultdict(list)
        for row in rows:
            values[str(row[field])].append(bool(row["integrated_success"]))
        return {
            key: _metric(sum(entries), len(entries))
            for key, entries in sorted(values.items())
        }

    successes = sum(int(row["integrated_success"]) for row in rows)
    comparisons = {
        "frozen_task_majority": _paired_comparison(
            rows, "task_majority_success", "frozen_task_majority_1225_of_2400"
        ),
        "matched_framesamp": _paired_comparison(
            rows, "framesamp_success", "matched_framesamp_1079_of_2400"
        ),
        "exact_composition_projection": _paired_comparison(
            rows, "projection_success", "projection_only_1283_of_2400"
        ),
    }
    projection_pair = comparisons["exact_composition_projection"]["paired_table"]
    steps = np.asarray([row["steps"] for row in rows], dtype=np.int64)
    return {
        "overall": _metric(successes, len(rows)),
        "per_seed": grouped("seed"),
        "per_task": grouped("task"),
        "per_suite": grouped("suite"),
        "per_route": grouped("decision"),
        "per_provider": grouped("provider_id"),
        "authority_decisions": dict(sorted(decision_counts.items())),
        "provider_counts": dict(sorted(provider_counts.items())),
        "comparisons": comparisons,
        "runtime_harm_primary_endpoint": {
            "definition": "integrated failure where exact frozen composition projection succeeded",
            "comparator": "projection_only_1283_of_2400",
            "harms": projection_pair["integrated_harm"],
            "rescues": projection_pair["integrated_gain"],
            "net_success_change": projection_pair["integrated_gain"]
            - projection_pair["integrated_harm"],
            "harm_rate_all_branches": projection_pair["integrated_harm"] / len(rows),
            "conditional_harm_rate_given_projected_success": projection_pair[
                "integrated_harm"
            ]
            / 1283,
        },
        "operational_steps": {
            "count": int(steps.size),
            "mean": float(np.mean(steps)),
            "median": float(np.median(steps)),
            "p95": float(np.percentile(steps, 95)),
            "maximum": int(np.max(steps)),
        },
    }


def audit(
    output_root: Path = OUTPUT_ROOT,
    *,
    result_path: Path = AMENDED_AUDIT_RESULT,
    freeze_path: Path = ANALYSIS_FREEZE,
) -> dict[str, Any]:
    gate = preflight(output_root, freeze_path=freeze_path)
    if not gate["ready"]:
        return gate
    amended = _load(result_path)
    if not (
        amended.get("valid") is True
        and amended.get("status")
        == "PASS_INTEGRATED_FULL16_WITH_FROZEN_AUDITOR_SCHEMA_AMENDMENT"
        and amended.get("terminal_integrated_receipts") == EXPECTED_BRANCHES
        and amended.get("technical_errors") == 0
        and amended.get("retry_count") == 0
        and amended.get("replacement_count") == 0
        and not amended.get("errors")
    ):
        raise ValueError("schema-amended scientific audit has not passed")
    receipt_paths = sorted((output_root / "receipts").rglob("*.json"))
    integrated_rows = [_load(path) for path in receipt_paths]
    baseline_rows = _load(BASELINE)["rows"]
    patternlock_branches = _load(PATTERNLOCK)["branches"]
    endpoints = analyze_rows(integrated_rows, baseline_rows, patternlock_branches)
    freeze = _verify_analysis_freeze(freeze_path)
    return {
        "schema_version": "rosclaw_memory.integrated_full16_final_analysis.v1",
        "protocol_id": "selective_authority_integrated_full16_v1",
        "status": "PASS_FINAL_ANALYSIS",
        "valid": True,
        "analysis_freeze_path": str(freeze_path),
        "analysis_freeze_status": freeze["status"],
        "amended_scientific_audit_path": str(result_path),
        "endpoints": endpoints,
        "claim_boundary": (
            "Same-host native Integrated Full16 analysis accepted regardless of score. "
            "Historical sealed rows are paired comparators only; this is not an "
            "organizer-heldout, leaderboard, external clean-room, or real-robot result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--result", type=Path, default=FINAL_RESULT)
    parser.add_argument("--amended-audit-result", type=Path, default=AMENDED_AUDIT_RESULT)
    parser.add_argument("--analysis-freeze", type=Path, default=ANALYSIS_FREEZE)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight(args.output_root.resolve(), freeze_path=args.analysis_freeze.resolve())
    else:
        result = audit(
            args.output_root.resolve(),
            result_path=args.amended_audit_result.resolve(),
            freeze_path=args.analysis_freeze.resolve(),
        )
        if result.get("status") == "PASS_FINAL_ANALYSIS":
            atomic_json(args.result.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") == "PASS_FINAL_ANALYSIS":
        return 0
    if result.get("status") == "WAITING_FOR_2400_WITHOUT_OUTCOME_READ":
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
