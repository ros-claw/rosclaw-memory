#!/usr/bin/env python3
"""Audit Full16 with one frozen, representation-only route-schema amendment.

The original auditor is preserved and still performs every receipt, hash,
technical-loss, provider-proof, and outcome calculation.  Its only defect is
that it compares serialized ``MemoryAuthorityDecision.value`` strings against
uppercase names.  The runtime values are lowercase.  This auditor requires the
original audit to fail *only* with that known route-schema error, validates the
lowercase routes independently, and otherwise inherits the original result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from audit_selective_authority_integrated_full16 import (  # noqa: E402
    DEFAULT_OUTPUT,
    audit as frozen_audit,
)
from rosclaw_memory.authority import MemoryAuthorityDecision  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

AMENDMENT = ROOT / (
    "artifacts/evidence/"
    "integrated_full16_frozen_auditor_schema_amendment_v2.json"
)
FROZEN_AUDITOR = ROOT / "scripts/audit_selective_authority_integrated_full16.py"
MAPPING = ROOT / "configs/robomme/task_majority_v1_frozen.json"
DEFAULT_RESULT = DEFAULT_OUTPUT / "INTEGRATED_RESULT_SCHEMA_AMENDED_V2.json"
EXPECTED_BRANCHES = 2400


def _expected_route(task: str, mapping: dict[str, str]) -> tuple[str, str]:
    if task == "PatternLock":
        return (
            MemoryAuthorityDecision.AUGMENT.value,
            "structured_trajectory_patternlock_v12",
        )
    return MemoryAuthorityDecision.BYPASS.value, mapping[task]


def _route_schema_check(output_root: Path) -> dict[str, Any]:
    mapping = json.loads(MAPPING.read_text())["mapping"]
    receipts = sorted((output_root / "receipts").rglob("*.json"))
    route_errors: list[str] = []
    decision_counts: Counter[str] = Counter()
    provider_counts: Counter[str] = Counter()
    branch_ids: list[str] = []
    for path in receipts:
        row = json.loads(path.read_text())
        branch_id = str(row.get("branch_id"))
        task = str(row.get("task_id"))
        route = row.get("route", {})
        expected_decision, expected_provider = _expected_route(task, mapping)
        branch_ids.append(branch_id)
        actual_decision = str(route.get("decision"))
        actual_provider = str(route.get("provider_id"))
        decision_counts[actual_decision] += 1
        provider_counts[actual_provider] += 1
        if not (
            actual_decision == expected_decision
            and actual_provider == expected_provider
        ):
            route_errors.append(branch_id)
    return {
        "receipt_count": len(receipts),
        "unique_branch_identities": len(set(branch_ids)),
        "decision_counts": dict(sorted(decision_counts.items())),
        "provider_counts": dict(sorted(provider_counts.items())),
        "route_errors": route_errors,
    }


def _verify_amendment_binding() -> dict[str, Any]:
    amendment = json.loads(AMENDMENT.read_text())
    if not (
        amendment.get("status") == "FROZEN_SCHEMA_ONLY_AMENDMENT"
        and amendment.get("frozen_auditor_sha256")
        == file_sha256(FROZEN_AUDITOR)
        and amendment.get("amended_auditor_sha256")
        == file_sha256(Path(__file__).resolve())
        and amendment.get("scientific_threshold_or_outcome_change") is False
        and amendment.get("branch_execution_change") is False
    ):
        raise ValueError("auditor schema amendment binding differs")
    return amendment


def preflight(output_root: Path) -> dict[str, Any]:
    amendment = _verify_amendment_binding()
    route_check = _route_schema_check(output_root)
    return {
        "schema_version": "rosclaw_memory.integrated_full16_auditor_amendment_preflight.v2",
        "status": "READY_SCHEMA_AMENDMENT_BOUND",
        "runtime_enum_values": {
            "augment": MemoryAuthorityDecision.AUGMENT.value,
            "bypass": MemoryAuthorityDecision.BYPASS.value,
            "abstain": MemoryAuthorityDecision.ABSTAIN.value,
        },
        "amendment_path": str(AMENDMENT),
        "amendment_sha256": file_sha256(AMENDMENT),
        "frozen_auditor_sha256": amendment["frozen_auditor_sha256"],
        "amended_auditor_sha256": amendment["amended_auditor_sha256"],
        "live_receipts_checked_without_outcome_aggregation": route_check,
    }


def audit(output_root: Path) -> dict[str, Any]:
    amendment = _verify_amendment_binding()
    original = frozen_audit(output_root)
    route_check = _route_schema_check(output_root)
    schema_prefix = "frozen route differs: "
    schema_errors = [
        error for error in original["errors"] if error.startswith(schema_prefix)
    ]
    non_schema_errors = [
        error for error in original["errors"] if not error.startswith(schema_prefix)
    ]
    decisions = route_check["decision_counts"]
    complete = (
        original["terminal_integrated_receipts"] == EXPECTED_BRANCHES
        and original["unique_branch_identities"] == EXPECTED_BRANCHES
        and original["technical_errors"] == 0
        and original["retry_count"] == 0
        and original["replacement_count"] == 0
        and original["historical_result_inputs_supplied"] == 0
        and len(schema_errors) == EXPECTED_BRANCHES
        and not non_schema_errors
        and route_check["receipt_count"] == EXPECTED_BRANCHES
        and route_check["unique_branch_identities"] == EXPECTED_BRANCHES
        and not route_check["route_errors"]
        and decisions.get(MemoryAuthorityDecision.AUGMENT.value, 0) == 150
        and decisions.get(MemoryAuthorityDecision.BYPASS.value, 0) == 2250
        and decisions.get(MemoryAuthorityDecision.ABSTAIN.value, 0) == 0
    )
    return {
        **original,
        "schema_version": "rosclaw_memory.integrated_full16_result_schema_amended.v2",
        "status": (
            "PASS_INTEGRATED_FULL16_WITH_FROZEN_AUDITOR_SCHEMA_AMENDMENT"
            if complete
            else "INVALID_INTEGRATED_FULL16_SCHEMA_AMENDED_AUDIT"
        ),
        "valid": complete,
        "authority_decisions": decisions,
        "provider_counts": route_check["provider_counts"],
        "errors": non_schema_errors + [
            f"amended route error: {branch_id}"
            for branch_id in route_check["route_errors"]
        ],
        "frozen_auditor_original_status": original["status"],
        "frozen_auditor_schema_errors_expected": EXPECTED_BRANCHES,
        "frozen_auditor_schema_errors_observed": len(schema_errors),
        "schema_amendment_path": str(AMENDMENT),
        "schema_amendment_sha256": file_sha256(AMENDMENT),
        "amended_auditor_sha256": amendment["amended_auditor_sha256"],
        "claim_boundary": (
            "Same-host native Integrated Full16 result. The original frozen "
            "auditor is retained and expected to report only a lowercase-vs-"
            "uppercase route representation defect. This amendment changes no "
            "branch, provider, outcome, threshold, or scientific decision and "
            "does not claim external clean-room or organizer validation."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if args.preflight_only:
        result = preflight(output_root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    result = audit(output_root)
    atomic_json(args.result.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
