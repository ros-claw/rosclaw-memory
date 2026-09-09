#!/usr/bin/env python3
"""Write a no-restart heartbeat for the two terminal experiment tracks."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from audit_integrated_full16_live_integrity import audit_and_write

ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = ROOT / "artifacts/experiments/videounmask_auto8_authority_v1"
FULL16 = ROOT / "artifacts/experiments/selective_authority_integrated_full16_v1"
READINESS = ROOT / "artifacts/evidence/integrated_full16_readiness.json"
OUTPUT = ROOT / "artifacts/monitoring/FINAL_TWO_TRACKS_STATUS.json"
EXECUTION_FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
)
FROZEN_AUDITOR = ROOT / "scripts/audit_selective_authority_integrated_full16.py"
AUDITOR_AMENDMENT = ROOT / (
    "artifacts/evidence/"
    "integrated_full16_frozen_auditor_schema_amendment_v2.json"
)
EXPECTED_EXECUTION_FREEZE_SHA256 = (
    "a1c7351bad9c8ebf6c14a4cf90d75107860712ebaf1705645a652a6e1a67b999"
)
EXPECTED_FROZEN_AUDITOR_SHA256 = (
    "9df52e05241cdb6ccc91c3dca250fc39af48e0a1f723df0368610fa4fb682ce5"
)
EXPECTED_AUDITOR_AMENDMENT_SHA256 = (
    "a631e7d6ff8235eb44d721e75f9dd0c2f6dbbb68ad9fe17dd3e1c9971846aa42"
)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def process_count(needle: str) -> int:
    count = 0
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        count += int(needle in command)
    return count


def count(root: Path, name: str) -> int:
    return sum(1 for _ in root.rglob(name)) if root.is_dir() else 0


def file_sha256(path: Path) -> str | None:
    return sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def progress_time(paths: list[Path]) -> tuple[str | None, float | None]:
    existing = [path for path in paths if path.is_file()]
    if not existing:
        return None, None
    latest = max(path.stat().st_mtime for path in existing)
    now = datetime.now().astimezone()
    return (
        datetime.fromtimestamp(latest).astimezone().isoformat(),
        max(0.0, now.timestamp() - latest),
    )


def qualification_status() -> dict[str, Any]:
    outcome_root = QUALIFICATION / "outcomes"
    terminal = count(outcome_root, "TERMINAL.json")
    terminal_errors = count(outcome_root, "TERMINAL_ERROR.json")
    consumed = count(outcome_root, "CONSUMED.json")
    result_path = QUALIFICATION / "QUALIFICATION_RESULT.json"
    process_total = process_count("run_videounmask_auto8_authority_qualification.py")
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        status = str(result.get("status"))
    elif terminal_errors:
        status = "RUNNING_WITH_TERMINAL_ERRORS" if process_total else "STOPPED_WITH_ERRORS"
    elif terminal == 180:
        status = "AWAITING_FROZEN_AUDIT"
    elif process_total:
        status = "RUNNING"
    else:
        status = "STOPPED_REQUIRES_DIAGNOSIS"
    return {
        "status": status,
        "expected_terminal_branches": 180,
        "terminal_branches": terminal,
        "terminal_errors": terminal_errors,
        "consumed_branches": consumed,
        "inflight_consumed_not_terminal": consumed - terminal - terminal_errors,
        "runner_process_count": process_total,
        "per_seed": {
            str(seed): {
                "terminal_branches": count(
                    outcome_root / f"seed-{seed}", "TERMINAL.json"
                ),
                "terminal_errors": count(
                    outcome_root / f"seed-{seed}", "TERMINAL_ERROR.json"
                ),
                "consumed_branches": count(
                    outcome_root / f"seed-{seed}", "CONSUMED.json"
                ),
            }
            for seed in (7, 42, 123)
        },
        "scientific_outcomes_inspected_by_monitor": 0,
        "automatic_retry_or_restart": False,
    }


def full16_status() -> dict[str, Any]:
    live_integrity = audit_and_write()
    terminal = count(FULL16, "TERMINAL.json")
    terminal_errors = count(FULL16, "TERMINAL_ERROR.json")
    consumed = count(FULL16, "CONSUMED.json")
    integrated_receipts = count(FULL16 / "receipts", "*.json")
    result_path = FULL16 / "INTEGRATED_RESULT.json"
    process_total = process_count("run_selective_authority_integrated_full16_lane.py")
    readiness = json.loads(READINESS.read_text()) if READINESS.is_file() else {}
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        status = str(result.get("status"))
    elif terminal_errors:
        status = "RUNNING_WITH_TERMINAL_ERRORS" if process_total else "STOPPED_WITH_ERRORS"
    elif terminal == 2400:
        status = "AWAITING_INDEPENDENT_AUDIT"
    elif process_total:
        status = "RUNNING"
    elif readiness.get("launch_authorized") is True:
        status = "READY_NOT_STARTED"
    else:
        status = "BLOCKED_PRE_EXECUTION"
    evidence_paths = (
        list(FULL16.rglob("CONSUMED.json"))
        + list(FULL16.rglob("TERMINAL.json"))
        + list(FULL16.rglob("TERMINAL_ERROR.json"))
    )
    latest_progress_at, seconds_since_latest_progress = progress_time(evidence_paths)
    inflight = consumed - terminal - terminal_errors
    if terminal_errors:
        execution_health = "FAIL_CLOSED_TERMINAL_ERROR_PRESENT"
    elif live_integrity["status"] == "FAIL_CLOSED_LIVE_INTEGRITY":
        execution_health = "FAIL_CLOSED_LIVE_INTEGRITY"
    elif process_total and (
        seconds_since_latest_progress is None
        or seconds_since_latest_progress <= 7200
    ):
        execution_health = "HEALTHY_RUNNING"
    elif process_total:
        execution_health = "NO_RECEIPT_PROGRESS_OVER_2H_REQUIRES_DIAGNOSIS"
    elif terminal == 2400:
        execution_health = "AWAITING_OR_COMPLETING_INDEPENDENT_AUDIT"
    elif consumed:
        execution_health = "STOPPED_AFTER_CONSUMPTION_REQUIRES_DIAGNOSIS"
    else:
        execution_health = "NOT_STARTED"
    execution_freeze_sha = file_sha256(EXECUTION_FREEZE)
    frozen_auditor_sha = file_sha256(FROZEN_AUDITOR)
    auditor_amendment_sha = file_sha256(AUDITOR_AMENDMENT)
    return {
        "status": status,
        "expected_terminal_branches": 2400,
        "terminal_branches": terminal,
        "terminal_errors": terminal_errors,
        "consumed_branches": consumed,
        "inflight_consumed_not_terminal": inflight,
        "runner_process_count": process_total,
        "readiness_status": readiness.get("status"),
        "integrated_receipts": integrated_receipts,
        "per_seed": {
            str(seed): {
                "consumed_branches": count(
                    FULL16 / "branches", f"seed-{seed}/**/CONSUMED.json"
                ),
                "terminal_branches": count(
                    FULL16 / "branches", f"seed-{seed}/**/TERMINAL.json"
                ),
                "terminal_errors": count(
                    FULL16 / "branches", f"seed-{seed}/**/TERMINAL_ERROR.json"
                ),
            }
            for seed in (7, 42, 123)
        },
        "latest_receipt_progress_at": latest_progress_at,
        "seconds_since_latest_receipt_progress": seconds_since_latest_progress,
        "execution_health": execution_health,
        "binding_integrity": {
            "execution_freeze_sha256": execution_freeze_sha,
            "execution_freeze_matches_expected": (
                execution_freeze_sha == EXPECTED_EXECUTION_FREEZE_SHA256
            ),
            "frozen_auditor_sha256": frozen_auditor_sha,
            "frozen_auditor_matches_expected": (
                frozen_auditor_sha == EXPECTED_FROZEN_AUDITOR_SHA256
            ),
            "auditor_amendment_sha256": auditor_amendment_sha,
            "auditor_amendment_matches_expected": (
                auditor_amendment_sha == EXPECTED_AUDITOR_AMENDMENT_SHA256
            ),
        },
        "live_integrity": {
            "status": live_integrity["status"],
            "valid_at_snapshot": live_integrity["valid_at_snapshot"],
            "consumed_receipts_checked": live_integrity[
                "consumed_receipts_checked"
            ],
            "terminal_receipts_checked": live_integrity[
                "terminal_receipts_checked"
            ],
            "terminal_error_receipts_checked": live_integrity[
                "terminal_error_receipts_checked"
            ],
            "integrated_receipts_checked": live_integrity[
                "integrated_receipts_checked"
            ],
            "integrity_issue_count": live_integrity["integrity_issue_count"],
            "transient_publication_warning_count": live_integrity[
                "transient_publication_warning_count"
            ],
            "scientific_outcome_values_interpreted_or_aggregated": 0,
            "result_path": (
                "artifacts/monitoring/INTEGRATED_FULL16_LIVE_INTEGRITY.json"
            ),
        },
        "scientific_outcomes_inspected_by_monitor": 0,
        "automatic_retry_or_restart": False,
    }


def main() -> int:
    status = {
        "schema_version": "rosclaw_memory.final_two_tracks_monitor.v3",
        "generated_at": datetime.now().astimezone().isoformat(),
        "monitor_policy": "HEARTBEAT_ONLY_NEVER_RETRY_RESTART_OR_REPLACE",
        "qualification": qualification_status(),
        "integrated_full16": full16_status(),
    }
    atomic_json(OUTPUT, status)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
