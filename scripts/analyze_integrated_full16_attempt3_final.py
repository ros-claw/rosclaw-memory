#!/usr/bin/env python3
"""Open attempt-3 scientific endpoints only after the sealed 2400-branch gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from analyze_integrated_full16_final_v1 import analyze_rows  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

OUTPUT_ROOT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1_attempt3"
)
AUDIT_RESULT = OUTPUT_ROOT / "INTEGRATED_RESULT_ATTEMPT3.json"
FINAL_RESULT = OUTPUT_ROOT / "INTEGRATED_FINAL_ANALYSIS_ATTEMPT3.json"
ANALYSIS_FREEZE = ROOT / (
    "artifacts/evidence/integrated_full16_attempt3_final_analysis_freeze_v1.json"
)
BASELINE = ROOT / "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json"
PATTERNLOCK = ROOT / (
    "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"
)
ATTEMPT3_AUDITOR = ROOT / "scripts/audit_selective_authority_integrated_full16_attempt3.py"
EXECUTION_FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json"
)
EXPECTED_BRANCHES = 2400


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_freeze(path: Path) -> dict[str, Any]:
    freeze = _load(path)
    required = {
        "analyzer": Path(__file__).resolve(),
        "tests": ROOT / "tests/authority/test_integrated_attempt3_final_analysis.py",
        "frozen_endpoint_library": ROOT / "scripts/analyze_integrated_full16_final_v1.py",
        "attempt3_auditor": ATTEMPT3_AUDITOR,
        "baseline": BASELINE,
        "patternlock": PATTERNLOCK,
        "execution_freeze": EXECUTION_FREEZE,
    }
    bindings = freeze.get("bindings", {})
    errors = [
        name
        for name, target in required.items()
        if not target.is_file()
        or bindings.get(name, {}).get("sha256") != file_sha256(target)
    ]
    if not (
        freeze.get("status") == "FROZEN_ATTEMPT3_FINAL_ANALYSIS_BEFORE_COMPLETE_MATRIX"
        and freeze.get("attempt") == 3
        and freeze.get("expected_branches") == EXPECTED_BRANCHES
        and freeze.get("scientific_outcomes_aggregated_at_freeze") == 0
        and freeze.get("score_threshold") is None
        and freeze.get("running_experiment_change") is False
    ):
        errors.append("attempt-3 final-analysis freeze contract")
    if errors:
        raise ValueError(f"attempt-3 final-analysis freeze differs: {errors}")
    return freeze


def preflight(
    output_root: Path = OUTPUT_ROOT,
    *,
    freeze_path: Path = ANALYSIS_FREEZE,
) -> dict[str, Any]:
    freeze = _verify_freeze(freeze_path)
    normal = sum(1 for _ in output_root.rglob("TERMINAL.json"))
    errors = sum(1 for _ in output_root.rglob("TERMINAL_ERROR.json"))
    integrated = (
        sum(1 for _ in (output_root / "receipts").rglob("episode-*.json"))
        if (output_root / "receipts").is_dir()
        else 0
    )
    shard_statuses = (
        sum(1 for _ in (output_root / "shard-status").rglob("*.json"))
        if (output_root / "shard-status").is_dir()
        else 0
    )
    lane_results = (
        sum(1 for _ in (output_root / "lane-results").glob("seed-*.json"))
        if (output_root / "lane-results").is_dir()
        else 0
    )
    ready = (
        normal == integrated == EXPECTED_BRANCHES
        and errors == 0
        and shard_statuses == 48
        and lane_results == 3
    )
    return {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_final_analysis_preflight.v1",
        "status": (
            "READY_TO_OPEN_COMPLETE_ATTEMPT3_MATRIX"
            if ready
            else "WAITING_FOR_2400_WITHOUT_OUTCOME_READ"
        ),
        "ready": ready,
        "expected_branches": EXPECTED_BRANCHES,
        "normal_terminal_files": normal,
        "terminal_error_files": errors,
        "integrated_receipt_files": integrated,
        "shard_status_files": shard_statuses,
        "lane_result_files": lane_results,
        "integrated_outcome_values_read": 0,
        "integrated_scientific_metrics_computed": 0,
        "analysis_freeze_status": freeze["status"],
    }


def analyze(
    output_root: Path = OUTPUT_ROOT,
    *,
    audit_result: Path = AUDIT_RESULT,
    freeze_path: Path = ANALYSIS_FREEZE,
) -> dict[str, Any]:
    gate = preflight(output_root, freeze_path=freeze_path)
    if not gate["ready"]:
        return gate
    audited = _load(audit_result)
    if not (
        audited.get("status") == "PASS_INTEGRATED_FULL16_ATTEMPT3"
        and audited.get("valid") is True
        and audited.get("terminal_integrated_receipts") == EXPECTED_BRANCHES
        and audited.get("unique_branch_identities") == EXPECTED_BRANCHES
        and audited.get("technical_errors") == 0
        and audited.get("retry_count") == 0
        and audited.get("replacement_count") == 0
        and audited.get("historical_result_inputs_supplied") == 0
        and not audited.get("errors")
    ):
        raise ValueError("attempt-3 independent scientific audit has not passed")
    integrated_rows = [
        _load(path)
        for path in sorted((output_root / "receipts").rglob("episode-*.json"))
    ]
    baseline_rows = _load(BASELINE)["rows"]
    patternlock_branches = _load(PATTERNLOCK)["branches"]
    endpoints = analyze_rows(integrated_rows, baseline_rows, patternlock_branches)
    freeze = _verify_freeze(freeze_path)
    return {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_final_analysis.v1",
        "protocol_id": "selective_authority_integrated_full16_v1",
        "attempt": 3,
        "status": "PASS_ATTEMPT3_FINAL_ANALYSIS",
        "valid": True,
        "analysis_freeze_status": freeze["status"],
        "independent_audit_path": str(audit_result),
        "endpoints": endpoints,
        "score_acceptance_rule": "ACCEPT_COMPLETE_VALID_MATRIX_REGARDLESS_OF_SCORE",
        "claim_boundary": (
            "Same-host native Integrated Full16 attempt-3 analysis accepted "
            "regardless of score. Historical sealed rows are paired comparators "
            "only; this is not an organizer-heldout, leaderboard, external "
            "clean-room, or real-robot result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--result", type=Path, default=FINAL_RESULT)
    parser.add_argument("--audit-result", type=Path, default=AUDIT_RESULT)
    parser.add_argument("--analysis-freeze", type=Path, default=ANALYSIS_FREEZE)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight(
            args.output_root.resolve(), freeze_path=args.analysis_freeze.resolve()
        )
    else:
        result = analyze(
            args.output_root.resolve(),
            audit_result=args.audit_result.resolve(),
            freeze_path=args.analysis_freeze.resolve(),
        )
        if result.get("status") == "PASS_ATTEMPT3_FINAL_ANALYSIS":
            atomic_json(args.result.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") == "PASS_ATTEMPT3_FINAL_ANALYSIS":
        return 0
    if result.get("status") == "WAITING_FOR_2400_WITHOUT_OUTCOME_READ":
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
