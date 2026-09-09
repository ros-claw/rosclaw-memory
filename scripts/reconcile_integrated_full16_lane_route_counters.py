#!/usr/bin/env python3
"""Reconcile canonical receipt routes with disclosed lane-summary counters.

Before the complete matrix and all three lane-result files exist, this program
counts filenames only.  After that gate it reads only branch identity and route
fields; it never reads or aggregates a success/outcome value.  The generated
reconciliation preserves the raw lane summaries and makes the 2400 per-branch
receipts the canonical route source.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

OUTPUT_ROOT = ROOT / "artifacts/experiments/selective_authority_integrated_full16_v1"
STATUS_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_LANE_ROUTE_RECONCILIATION_STATUS.json"
RESULT_PATH = OUTPUT_ROOT / "LANE_ROUTE_COUNTER_RECONCILIATION_V1.json"
DISCLOSURE = ROOT / "artifacts/evidence/integrated_full16_lane_result_counter_schema_note_v1.json"
FREEZE_PATH = ROOT / "artifacts/evidence/integrated_full16_lane_route_reconciliation_freeze_v1.json"
EXECUTION_FREEZE = ROOT / "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
TEST_PATH = ROOT / "tests/authority/test_integrated_lane_route_reconciliation.py"
EXPECTED_SEEDS = (7, 42, 123)
EXPECTED_BRANCHES = 2400
EXPECTED_PER_SEED = 800
EXPECTED_TOTAL_ROUTES = {"augment": 150, "bypass": 2250, "abstain": 0}
EXPECTED_PER_SEED_ROUTES = {"augment": 50, "bypass": 750, "abstain": 0}


def _count(root: Path, name: str) -> int:
    return sum(1 for _ in root.rglob(name)) if root.is_dir() else 0


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_freeze(path: Path, disclosure_path: Path) -> dict[str, Any]:
    freeze = _load(path)
    bindings = freeze.get("content_bindings", {})
    required = {
        "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json": EXECUTION_FREEZE,
        "artifacts/evidence/integrated_full16_lane_result_counter_schema_note_v1.json": disclosure_path,
        "scripts/reconcile_integrated_full16_lane_route_counters.py": Path(__file__).resolve(),
        "tests/authority/test_integrated_lane_route_reconciliation.py": TEST_PATH,
    }
    errors = [
        relative
        for relative, target in required.items()
        if not target.is_file() or bindings.get(relative) != file_sha256(target)
    ]
    if not (
        freeze.get("status")
        == "FROZEN_ROUTE_ONLY_RECONCILIATION_BEFORE_COMPLETE_MATRIX"
        and freeze.get("contract", {}).get("scientific_success_or_outcome_field_access")
        is False
        and freeze.get("contract", {}).get("score_threshold") is None
        and freeze.get("contract", {}).get(
            "automatic_retry_restart_replace_backfill_or_runner_mutation"
        )
        is False
    ):
        errors.append("reconciliation freeze contract")
    if errors:
        raise ValueError(f"lane-route reconciliation freeze differs: {errors}")
    return freeze


def reconcile(
    output_root: Path = OUTPUT_ROOT,
    *,
    status_path: Path = STATUS_PATH,
    result_path: Path = RESULT_PATH,
    disclosure_path: Path = DISCLOSURE,
    freeze_path: Path | None = FREEZE_PATH,
    expected_seeds: tuple[int, ...] = EXPECTED_SEEDS,
    expected_branches: int = EXPECTED_BRANCHES,
    expected_per_seed: int = EXPECTED_PER_SEED,
    expected_total_routes: dict[str, int] = EXPECTED_TOTAL_ROUTES,
    expected_per_seed_routes: dict[str, int] = EXPECTED_PER_SEED_ROUTES,
) -> dict[str, Any]:
    freeze = _verify_freeze(freeze_path, disclosure_path) if freeze_path else None
    consumed = _count(output_root, "CONSUMED.json")
    terminals = _count(output_root, "TERMINAL.json")
    terminal_errors = _count(output_root, "TERMINAL_ERROR.json")
    receipt_paths = sorted((output_root / "receipts").rglob("*.json"))
    lane_paths = sorted((output_root / "lane-results").glob("seed-*.json"))
    generated_at = datetime.now().astimezone().isoformat()
    common = {
        "schema_version": "rosclaw_memory.integrated_full16_lane_route_reconciliation.v1",
        "generated_at": generated_at,
        "expected_branches": expected_branches,
        "consumed_branches": consumed,
        "terminal_branches": terminals,
        "terminal_errors": terminal_errors,
        "integrated_receipts": len(receipt_paths),
        "lane_result_files": len(lane_paths),
        "scientific_success_or_outcome_values_read_interpreted_or_aggregated": 0,
        "automatic_retry_restart_replace_backfill_or_runner_mutation": False,
        "reconciliation_freeze_path": str(freeze_path) if freeze_path else None,
        "reconciliation_freeze_status": freeze.get("status") if freeze else None,
        "reconciliation_freeze_sha256": file_sha256(freeze_path) if freeze_path else None,
    }
    complete = (
        consumed == terminals == len(receipt_paths) == expected_branches
        and terminal_errors == 0
        and len(lane_paths) == len(expected_seeds)
    )
    if not complete:
        status = {**common, "status": "PENDING_COMPLETE_MATRIX_AND_LANE_RESULTS"}
        atomic_json(status_path, status)
        return status

    disclosure = _load(disclosure_path)
    if not (
        disclosure.get("status") == "DISCLOSED_BEFORE_ANY_LANE_RESULT_PUBLICATION"
        and disclosure.get("detection_snapshot", {}).get("lane_result_files") == 0
    ):
        raise ValueError("lane-counter disclosure differs")

    errors: list[str] = []
    total_routes: Counter[str] = Counter()
    per_seed_routes: dict[int, Counter[str]] = defaultdict(Counter)
    identities: set[str] = set()
    allowed = set(expected_total_routes)
    for path in receipt_paths:
        receipt = _load(path)
        branch_id = receipt.get("branch_id")
        seed = receipt.get("rollout_seed")
        route = receipt.get("route", {}).get("decision")
        if not isinstance(branch_id, str) or branch_id in identities:
            errors.append(f"invalid or duplicate branch identity: {path}")
            continue
        identities.add(branch_id)
        if seed not in expected_seeds:
            errors.append(f"unexpected seed: {path}")
            continue
        if route not in allowed:
            errors.append(f"unexpected route decision: {path}")
            continue
        total_routes[route] += 1
        per_seed_routes[int(seed)][route] += 1

    lane_summaries: dict[str, Any] = {}
    seen_lane_seeds: set[int] = set()
    for path in lane_paths:
        lane = _load(path)
        seed = lane.get("policy_seed")
        if seed not in expected_seeds or seed in seen_lane_seeds:
            errors.append(f"invalid or duplicate lane seed: {path}")
            continue
        seen_lane_seeds.add(int(seed))
        counters = {
            "augment_count": lane.get("augment_count"),
            "bypass_count": lane.get("bypass_count"),
            "abstain_count": lane.get("abstain_count"),
        }
        lane_summaries[str(seed)] = {
            "path": str(path),
            "status": lane.get("status"),
            "expected_branches": lane.get("expected_branches"),
            "terminal_branches": lane.get("terminal_branches"),
            "raw_noncanonical_route_counters": counters,
            "all_disclosed_route_counters_zero": all(value == 0 for value in counters.values()),
        }
        if not (
            lane.get("status") == "COMPLETE"
            and lane.get("expected_branches") == expected_per_seed
            and lane.get("terminal_branches") == expected_per_seed
            and all(value == 0 for value in counters.values())
        ):
            errors.append(f"lane summary differs from disclosed representation: {path}")

    canonical_total = {key: total_routes[key] for key in expected_total_routes}
    canonical_per_seed = {
        str(seed): {key: per_seed_routes[seed][key] for key in expected_per_seed_routes}
        for seed in expected_seeds
    }
    if len(identities) != expected_branches:
        errors.append("canonical receipt identities are incomplete")
    if canonical_total != expected_total_routes:
        errors.append("canonical total route counts differ")
    for seed in expected_seeds:
        if sum(per_seed_routes[seed].values()) != expected_per_seed:
            errors.append(f"seed {seed} receipt count differs")
        if canonical_per_seed[str(seed)] != expected_per_seed_routes:
            errors.append(f"seed {seed} route counts differ")

    valid = not errors
    result = {
        **common,
        "status": (
            "PASS_CANONICAL_RECEIPTS_WITH_DISCLOSED_NONCANONICAL_LANE_SUMMARIES"
            if valid
            else "INVALID_LANE_ROUTE_RECONCILIATION"
        ),
        "valid": valid,
        "canonical_route_source": "2400 per-branch integrated receipts",
        "canonical_route_counts": canonical_total,
        "canonical_per_seed_route_counts": canonical_per_seed,
        "raw_lane_summaries": lane_summaries,
        "unique_branch_identities": len(identities),
        "disclosure_path": str(disclosure_path),
        "disclosure_sha256": file_sha256(disclosure_path),
        "errors": errors,
        "claim_boundary": (
            "Route-only reconciliation. No success/outcome field is read. Raw lane "
            "summary counters remain preserved but non-canonical."
        ),
    }
    atomic_json(result_path, result)
    atomic_json(status_path, result)
    return result


def main() -> int:
    result = reconcile()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["status"].startswith("INVALID") else 0


if __name__ == "__main__":
    raise SystemExit(main())
