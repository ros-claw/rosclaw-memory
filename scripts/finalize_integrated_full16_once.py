#!/usr/bin/env python3
"""Finalize Integrated Full16 exactly once after its complete terminal matrix.

Before completion this program counts filenames only and writes an operational
waiting status.  It never starts, resumes, retries, replaces, or backfills an
experiment branch.  After 2400 clean terminal records and runner exit, it runs
the preserved original auditor, the frozen schema-only amendment, and the
frozen final analysis in that order, then content-addresses their outputs.
"""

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

OUTPUT_ROOT = ROOT / "artifacts/experiments/selective_authority_integrated_full16_v1"
STATUS_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_FINALIZER_STATUS.json"
LOCK_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_FINALIZER.lock"
FINALIZER_FREEZE = ROOT / "artifacts/evidence/integrated_full16_finalizer_freeze_v1.json"
ORIGINAL_RESULT = OUTPUT_ROOT / "INTEGRATED_RESULT.json"
AMENDED_RESULT = OUTPUT_ROOT / "INTEGRATED_RESULT_SCHEMA_AMENDED_V2.json"
FINAL_ANALYSIS = OUTPUT_ROOT / "INTEGRATED_FINAL_ANALYSIS_V1.json"
FINALIZATION_RECEIPT = OUTPUT_ROOT / "INTEGRATED_FINALIZATION_RECEIPT_V1.json"
EXPECTED_BRANCHES = 2400


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _count(root: Path, name: str) -> int:
    return sum(1 for _ in root.rglob(name)) if root.is_dir() else 0


def _process_count(needle: str) -> int:
    total = 0
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        total += int(needle in command)
    return total


def _verify_freeze(path: Path) -> dict[str, Any]:
    freeze = _load(path)
    bindings = freeze.get("content_bindings", {})
    required = {
        "scripts/finalize_integrated_full16_once.py": Path(__file__).resolve(),
        "scripts/audit_selective_authority_integrated_full16.py": ROOT
        / "scripts/audit_selective_authority_integrated_full16.py",
        "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py": ROOT
        / "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py",
        "scripts/analyze_integrated_full16_final_v1.py": ROOT
        / "scripts/analyze_integrated_full16_final_v1.py",
        "artifacts/evidence/integrated_full16_final_analysis_freeze_v1.json": ROOT
        / "artifacts/evidence/integrated_full16_final_analysis_freeze_v1.json",
    }
    errors = [
        name
        for name, target in required.items()
        if not target.is_file() or bindings.get(name) != file_sha256(target)
    ]
    if not (
        freeze.get("status") == "FROZEN_FINALIZER_BEFORE_COMPLETE_MATRIX"
        and freeze.get("automatic_retry_restart_replace_or_backfill") is False
        and freeze.get("score_threshold") is None
    ):
        errors.append("finalizer contract")
    if errors:
        raise ValueError(f"finalizer freeze differs: {errors}")
    return freeze


def _run_script(script: str) -> dict[str, Any]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "script": script,
        "exit_status": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
    }


def _snapshot(output_root: Path) -> dict[str, Any]:
    terminals = _count(output_root, "TERMINAL.json")
    terminal_errors = _count(output_root, "TERMINAL_ERROR.json")
    consumed = _count(output_root, "CONSUMED.json")
    receipts = _count(output_root / "receipts", "*.json")
    runners = _process_count("run_selective_authority_integrated_full16_lane.py")
    return {
        "consumed_branches": consumed,
        "terminal_branches": terminals,
        "terminal_errors": terminal_errors,
        "integrated_receipts": receipts,
        "runner_process_count": runners,
    }


def _verify_completed_results(
    original_path: Path, amended_path: Path, analysis_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    original = _load(original_path)
    amended = _load(amended_path)
    analysis = _load(analysis_path)
    if not (
        original.get("status") == "INVALID_INTEGRATED_FULL16"
        and original.get("terminal_integrated_receipts") == EXPECTED_BRANCHES
        and amended.get("status")
        == "PASS_INTEGRATED_FULL16_WITH_FROZEN_AUDITOR_SCHEMA_AMENDMENT"
        and amended.get("valid") is True
        and amended.get("technical_errors") == 0
        and not amended.get("errors")
        and analysis.get("status") == "PASS_FINAL_ANALYSIS"
        and analysis.get("valid") is True
    ):
        raise ValueError("one or more completed Full16 results failed final gates")
    return original, amended, analysis


def run_once(
    output_root: Path = OUTPUT_ROOT,
    *,
    status_path: Path = STATUS_PATH,
    lock_path: Path = LOCK_PATH,
    finalizer_freeze: Path = FINALIZER_FREEZE,
    original_path: Path = ORIGINAL_RESULT,
    amended_path: Path = AMENDED_RESULT,
    analysis_path: Path = FINAL_ANALYSIS,
    receipt_path: Path = FINALIZATION_RECEIPT,
) -> dict[str, Any]:
    freeze = _verify_freeze(finalizer_freeze)
    snapshot = _snapshot(output_root)
    generated_at = datetime.now().astimezone().isoformat()
    common = {
        "schema_version": "rosclaw_memory.integrated_full16_finalizer_status.v1",
        "generated_at": generated_at,
        "expected_branches": EXPECTED_BRANCHES,
        **snapshot,
        "finalizer_freeze_path": str(finalizer_freeze),
        "finalizer_freeze_status": freeze["status"],
        "integrated_outcome_values_read_before_complete_matrix": 0,
        "automatic_retry_restart_replace_or_backfill": False,
    }
    if snapshot["terminal_errors"]:
        result = {**common, "status": "INVALID_TERMINAL_ERRORS_FAIL_CLOSED"}
        atomic_json(status_path, result)
        return result
    complete_counts = all(
        snapshot[name] == EXPECTED_BRANCHES
        for name in ("consumed_branches", "terminal_branches", "integrated_receipts")
    )
    if not complete_counts:
        status = (
            "RUNNING_WAITING_FOR_COMPLETE_MATRIX"
            if snapshot["runner_process_count"]
            else "STOPPED_INCOMPLETE_REQUIRES_DIAGNOSIS"
        )
        result = {**common, "status": status}
        atomic_json(status_path, result)
        return result
    if snapshot["runner_process_count"]:
        result = {**common, "status": "COMPLETE_COUNTS_WAITING_FOR_RUNNER_EXIT"}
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
            paths = receipt.get("result_bindings", {})
            expected = {
                str(original_path): file_sha256(original_path),
                str(amended_path): file_sha256(amended_path),
                str(analysis_path): file_sha256(analysis_path),
            }
            if paths != expected:
                raise ValueError("existing finalization receipt bindings differ")
            result = {**common, "status": "ALREADY_FINALIZED_VERIFIED"}
            atomic_json(status_path, result)
            return result

        commands: list[dict[str, Any]] = []
        if not original_path.is_file():
            command = _run_script("audit_selective_authority_integrated_full16.py")
            commands.append(command)
            if command["exit_status"] != 2:
                raise ValueError("original frozen auditor did not fail only as expected")
        if not amended_path.is_file():
            command = _run_script(
                "audit_selective_authority_integrated_full16_schema_amended_v2.py"
            )
            commands.append(command)
            if command["exit_status"] != 0:
                raise ValueError("schema-amended auditor failed")
        if not analysis_path.is_file():
            command = _run_script("analyze_integrated_full16_final_v1.py")
            commands.append(command)
            if command["exit_status"] != 0:
                raise ValueError("frozen final analysis failed")

        original, amended, analysis = _verify_completed_results(
            original_path, amended_path, analysis_path
        )
        receipt = {
            "schema_version": "rosclaw_memory.integrated_full16_finalization_receipt.v1",
            "protocol_id": "selective_authority_integrated_full16_v1",
            "status": "PASS_FINALIZED_ONCE",
            "generated_at": datetime.now().astimezone().isoformat(),
            "terminal_matrix": snapshot,
            "result_bindings": {
                str(original_path): file_sha256(original_path),
                str(amended_path): file_sha256(amended_path),
                str(analysis_path): file_sha256(analysis_path),
            },
            "result_statuses": {
                "original_frozen_audit": original["status"],
                "schema_amended_audit": amended["status"],
                "final_analysis": analysis["status"],
            },
            "commands_run_by_this_invocation": commands,
            "automatic_retry_restart_replace_or_backfill": False,
            "claim_boundary": (
                "Same-host finalization only. The original frozen-auditor failure is "
                "preserved, the disclosed schema-only amendment must pass, and no "
                "external clean-room, leaderboard, organizer-heldout, or real-robot "
                "claim is created."
            ),
        }
        atomic_json(receipt_path, receipt)
        result = {**common, "status": "PASS_FINALIZED_ONCE"}
        atomic_json(status_path, result)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--status", type=Path, default=STATUS_PATH)
    parser.add_argument("--lock", type=Path, default=LOCK_PATH)
    parser.add_argument("--finalizer-freeze", type=Path, default=FINALIZER_FREEZE)
    args = parser.parse_args()
    result = run_once(
        args.output_root.resolve(),
        status_path=args.status.resolve(),
        lock_path=args.lock.resolve(),
        finalizer_freeze=args.finalizer_freeze.resolve(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] not in {
        "INVALID_TERMINAL_ERRORS_FAIL_CLOSED",
        "STOPPED_INCOMPLETE_REQUIRES_DIAGNOSIS",
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())
