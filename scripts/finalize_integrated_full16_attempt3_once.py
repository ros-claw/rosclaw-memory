#!/usr/bin/env python3
"""Finalize attempt 3 once, only after its clean 2400-branch process exit."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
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

OUTPUT_ROOT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1_attempt3"
)
LOG_ROOT = ROOT / "artifacts/logs/selective_authority_integrated_full16_v1_attempt3"
RUNTIME_PREFLIGHT = LOG_ROOT / "RUNTIME_MODEL_PREFLIGHT.json"
STATUS = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_FINALIZER_STATUS.json"
LOCK = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_FINALIZER.lock"
FREEZE = ROOT / "artifacts/evidence/integrated_full16_attempt3_finalizer_freeze_v1.json"
AUDIT_RESULT = OUTPUT_ROOT / "INTEGRATED_RESULT_ATTEMPT3.json"
FINAL_ANALYSIS = OUTPUT_ROOT / "INTEGRATED_FINAL_ANALYSIS_ATTEMPT3.json"
FINALIZATION_RECEIPT = OUTPUT_ROOT / "INTEGRATED_FINALIZATION_ATTEMPT3.json"
EXPECTED_BRANCHES = 2400


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _count(root: Path, name: str) -> int:
    return sum(1 for _ in root.rglob(name)) if root.is_dir() else 0


def _process_count(program_name: str) -> int:
    total = 0
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            arguments = [
                value.decode(errors="replace")
                for value in path.read_bytes().split(b"\0")
                if value
            ]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        total += int(any(Path(value).name == program_name for value in arguments))
    return total


def _verify_freeze(path: Path) -> dict[str, Any]:
    freeze = _load(path)
    required = {
        "finalizer": Path(__file__).resolve(),
        "tests": ROOT / "tests/authority/test_integrated_attempt3_finalizer.py",
        "auditor": ROOT / "scripts/audit_selective_authority_integrated_full16_attempt3.py",
        "analyzer": ROOT / "scripts/analyze_integrated_full16_attempt3_final.py",
        "analysis_freeze": ROOT
        / "artifacts/evidence/integrated_full16_attempt3_final_analysis_freeze_v1.json",
        "execution_freeze": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json",
    }
    bindings = freeze.get("bindings", {})
    errors = [
        name
        for name, target in required.items()
        if not target.is_file()
        or bindings.get(name, {}).get("sha256") != file_sha256(target)
    ]
    if not (
        freeze.get("status") == "FROZEN_ATTEMPT3_FINALIZER_BEFORE_COMPLETE_MATRIX"
        and freeze.get("attempt") == 3
        and freeze.get("expected_branches") == EXPECTED_BRANCHES
        and freeze.get("automatic_retry_restart_replace_or_backfill") is False
        and freeze.get("score_threshold") is None
    ):
        errors.append("attempt-3 finalizer freeze contract")
    if errors:
        raise ValueError(f"attempt-3 finalizer freeze differs: {errors}")
    return freeze


def _run_script(script: str, arguments: list[str]) -> dict[str, Any]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "script": script,
        "arguments": arguments,
        "exit_status": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
    }


def _snapshot(output_root: Path) -> dict[str, Any]:
    receipts = (
        sum(1 for _ in (output_root / "receipts").rglob("episode-*.json"))
        if (output_root / "receipts").is_dir()
        else 0
    )
    shards = (
        sum(1 for _ in (output_root / "shard-status").rglob("*.json"))
        if (output_root / "shard-status").is_dir()
        else 0
    )
    lanes = (
        sum(1 for _ in (output_root / "lane-results").glob("seed-*.json"))
        if (output_root / "lane-results").is_dir()
        else 0
    )
    formal_processes = _process_count(
        "run_selective_authority_integrated_full16_shard_v2.py"
    ) + _process_count("launch_selective_authority_integrated_full16_attempt3.sh")
    return {
        "consumed_branches": _count(output_root, "CONSUMED.json"),
        "normal_terminal_branches": _count(output_root, "TERMINAL.json"),
        "terminal_errors": _count(output_root, "TERMINAL_ERROR.json"),
        "integrated_receipts": receipts,
        "shard_status_files": shards,
        "lane_result_files": lanes,
        "formal_process_count": formal_processes,
    }


def _verify_results(
    audit_path: Path, analysis_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    audited = _load(audit_path)
    analysis = _load(analysis_path)
    if not (
        audited.get("status") == "PASS_INTEGRATED_FULL16_ATTEMPT3"
        and audited.get("valid") is True
        and audited.get("terminal_integrated_receipts") == EXPECTED_BRANCHES
        and audited.get("technical_errors") == 0
        and audited.get("retry_count") == 0
        and audited.get("replacement_count") == 0
        and not audited.get("errors")
        and analysis.get("status") == "PASS_ATTEMPT3_FINAL_ANALYSIS"
        and analysis.get("valid") is True
    ):
        raise ValueError("attempt-3 audit or final analysis failed terminal gates")
    return audited, analysis


def run_once(
    output_root: Path = OUTPUT_ROOT,
    *,
    status_path: Path = STATUS,
    lock_path: Path = LOCK,
    freeze_path: Path = FREEZE,
    runtime_preflight: Path = RUNTIME_PREFLIGHT,
    audit_path: Path = AUDIT_RESULT,
    analysis_path: Path = FINAL_ANALYSIS,
    receipt_path: Path = FINALIZATION_RECEIPT,
) -> dict[str, Any]:
    freeze = _verify_freeze(freeze_path)
    snapshot = _snapshot(output_root)
    common = {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_finalizer_status.v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "attempt": 3,
        "expected_branches": EXPECTED_BRANCHES,
        **snapshot,
        "finalizer_freeze_status": freeze["status"],
        "integrated_outcome_values_read_before_complete_matrix": 0,
        "automatic_retry_restart_replace_or_backfill": False,
    }
    if snapshot["terminal_errors"]:
        result = {**common, "status": "INVALID_TERMINAL_ERRORS_FAIL_CLOSED"}
        atomic_json(status_path, result)
        return result
    complete_counts = (
        snapshot["consumed_branches"] == EXPECTED_BRANCHES
        and snapshot["normal_terminal_branches"] == EXPECTED_BRANCHES
        and snapshot["integrated_receipts"] == EXPECTED_BRANCHES
        and snapshot["shard_status_files"] == 48
        and snapshot["lane_result_files"] == 3
    )
    if not complete_counts:
        status = (
            "RUNNING_WAITING_FOR_COMPLETE_MATRIX"
            if snapshot["formal_process_count"]
            else "STOPPED_INCOMPLETE_REQUIRES_DIAGNOSIS"
        )
        result = {**common, "status": status}
        atomic_json(status_path, result)
        return result
    if snapshot["formal_process_count"]:
        result = {**common, "status": "COMPLETE_COUNTS_WAITING_FOR_PROCESS_EXIT"}
        atomic_json(status_path, result)
        return result
    if not runtime_preflight.is_file():
        result = {**common, "status": "MISSING_RUNTIME_PREFLIGHT_FAIL_CLOSED"}
        atomic_json(status_path, result)
        return result

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_stream:
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            result = {**common, "status": "FINALIZER_ALREADY_RUNNING"}
            atomic_json(status_path, result)
            return result
        if receipt_path.is_file():
            receipt = _load(receipt_path)
            expected = {
                str(audit_path): file_sha256(audit_path),
                str(analysis_path): file_sha256(analysis_path),
                str(runtime_preflight): file_sha256(runtime_preflight),
            }
            if receipt.get("result_bindings") != expected:
                raise ValueError("existing attempt-3 finalization bindings differ")
            result = {**common, "status": "ALREADY_FINALIZED_VERIFIED"}
            atomic_json(status_path, result)
            return result

        commands: list[dict[str, Any]] = []
        if not audit_path.is_file():
            command = _run_script(
                "audit_selective_authority_integrated_full16_attempt3.py",
                [
                    "--output-root",
                    str(output_root),
                    "--runtime-preflight",
                    str(runtime_preflight),
                    "--result",
                    str(audit_path),
                ],
            )
            commands.append(command)
            if command["exit_status"] != 0:
                raise ValueError("attempt-3 independent auditor failed")
        if not analysis_path.is_file():
            command = _run_script(
                "analyze_integrated_full16_attempt3_final.py",
                [
                    "--output-root",
                    str(output_root),
                    "--audit-result",
                    str(audit_path),
                    "--result",
                    str(analysis_path),
                ],
            )
            commands.append(command)
            if command["exit_status"] != 0:
                raise ValueError("attempt-3 frozen final analysis failed")
        audited, analysis = _verify_results(audit_path, analysis_path)
        receipt = {
            "schema_version": "rosclaw_memory.integrated_full16_attempt3_finalization.v1",
            "protocol_id": "selective_authority_integrated_full16_v1",
            "attempt": 3,
            "status": "PASS_ATTEMPT3_FINALIZED_ONCE",
            "generated_at": datetime.now().astimezone().isoformat(),
            "terminal_matrix": snapshot,
            "result_bindings": {
                str(audit_path): file_sha256(audit_path),
                str(analysis_path): file_sha256(analysis_path),
                str(runtime_preflight): file_sha256(runtime_preflight),
            },
            "result_statuses": {
                "independent_audit": audited["status"],
                "final_analysis": analysis["status"],
            },
            "commands_run_by_this_invocation": commands,
            "automatic_retry_restart_replace_or_backfill": False,
            "score_threshold": None,
            "claim_boundary": (
                "Same-host attempt-3 finalization only. A complete clean matrix "
                "is accepted regardless of score; this creates no external "
                "clean-room, leaderboard, organizer-heldout, or real-robot claim."
            ),
        }
        atomic_json(receipt_path, receipt)
        result = {**common, "status": "PASS_ATTEMPT3_FINALIZED_ONCE"}
        atomic_json(status_path, result)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--status", type=Path, default=STATUS)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--finalizer-freeze", type=Path, default=FREEZE)
    parser.add_argument("--runtime-preflight", type=Path, default=RUNTIME_PREFLIGHT)
    args = parser.parse_args()
    result = run_once(
        args.output_root.resolve(),
        status_path=args.status.resolve(),
        lock_path=args.lock.resolve(),
        freeze_path=args.finalizer_freeze.resolve(),
        runtime_preflight=args.runtime_preflight.resolve(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    invalid = {
        "INVALID_TERMINAL_ERRORS_FAIL_CLOSED",
        "STOPPED_INCOMPLETE_REQUIRES_DIAGNOSIS",
        "MISSING_RUNTIME_PREFLIGHT_FAIL_CLOSED",
    }
    return 2 if result["status"] in invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
