#!/usr/bin/env python3
"""Outcome-blind progress/stall sentinel for Integrated Full16 attempt 3."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from monitor_integrated_full16_attempt3 import (  # noqa: E402
    DEFAULT_OUTPUT,
    collect as collect_live_monitor,
)
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

DEFAULT_STATUS = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_PROGRESS_STATUS.json"
)
FREEZE = ROOT / (
    "artifacts/evidence/integrated_full16_attempt3_progress_sentinel_freeze_v1.json"
)
STALL_WRITE_SECONDS = 900.0
LONG_TERMINAL_GAP_SECONDS = 3600.0


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_freeze(path: Path = FREEZE) -> dict[str, Any]:
    freeze = _load(path)
    required = {
        "sentinel": Path(__file__).resolve(),
        "tests": ROOT / "tests/authority/test_integrated_attempt3_progress.py",
        "live_monitor": ROOT / "scripts/monitor_integrated_full16_attempt3.py",
        "monitor_freeze": ROOT
        / "artifacts/evidence/integrated_full16_attempt3_monitor_freeze_v2.json",
        "execution_freeze": ROOT
        / "configs/robomme/"
        "selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json",
    }
    bindings = freeze.get("bindings", {})
    errors = [
        name
        for name, target in required.items()
        if not target.is_file()
        or bindings.get(name, {}).get("sha256") != file_sha256(target)
    ]
    if not (
        freeze.get("status") == "FROZEN_ATTEMPT3_OUTCOME_BLIND_PROGRESS_SENTINEL"
        and freeze.get("attempt") == 3
        and freeze.get("reads_scientific_outcome_values") is False
        and freeze.get("automatic_process_or_experiment_mutation") is False
        and freeze.get("stall_write_seconds") == STALL_WRITE_SECONDS
    ):
        errors.append("attempt-3 progress sentinel freeze contract")
    if errors:
        raise ValueError(f"attempt-3 progress sentinel freeze differs: {errors}")
    return freeze


def _paths(root: Path, name: str) -> list[Path]:
    return list(root.rglob(name)) if root.is_dir() else []


def _branch_timing(
    output_root: Path, *, now_epoch: float
) -> dict[str, Any]:
    consumed = _paths(output_root, "CONSUMED.json")
    terminals = _paths(output_root, "TERMINAL.json")
    errors = _paths(output_root, "TERMINAL_ERROR.json")
    terminal_by_parent = {path.parent: path for path in terminals}
    error_parents = {path.parent for path in errors}
    durations = [
        terminal_by_parent[path.parent].stat().st_mtime - path.stat().st_mtime
        for path in consumed
        if path.parent in terminal_by_parent
    ]
    inflight = [
        path
        for path in consumed
        if path.parent not in terminal_by_parent and path.parent not in error_parents
    ]
    terminal_epochs = sorted(path.stat().st_mtime for path in terminals)
    consumed_epochs = sorted(path.stat().st_mtime for path in consumed)
    elapsed_hours = (
        max((now_epoch - consumed_epochs[0]) / 3600.0, 1.0 / 3600.0)
        if consumed_epochs
        else None
    )
    durations_sorted = sorted(max(0.0, value) for value in durations)

    def percentile(fraction: float) -> float | None:
        if not durations_sorted:
            return None
        index = min(len(durations_sorted) - 1, int(fraction * len(durations_sorted)))
        return durations_sorted[index]

    return {
        "consumed_file_count": len(consumed),
        "normal_terminal_file_count": len(terminals),
        "terminal_error_file_count": len(errors),
        "inflight_file_count": len(inflight),
        "completed_branch_duration_seconds": {
            "count": len(durations_sorted),
            "minimum": durations_sorted[0] if durations_sorted else None,
            "median": percentile(0.5),
            "p95": percentile(0.95),
            "maximum": durations_sorted[-1] if durations_sorted else None,
        },
        "oldest_inflight_age_seconds": (
            max(now_epoch - path.stat().st_mtime for path in inflight)
            if inflight
            else None
        ),
        "youngest_inflight_age_seconds": (
            min(now_epoch - path.stat().st_mtime for path in inflight)
            if inflight
            else None
        ),
        "seconds_since_last_normal_terminal": (
            now_epoch - terminal_epochs[-1] if terminal_epochs else None
        ),
        "normal_terminals_in_last_hour": sum(
            epoch >= now_epoch - 3600.0 for epoch in terminal_epochs
        ),
        "observed_normal_terminal_rate_per_hour_since_first_consumption": (
            len(terminals) / elapsed_hours if elapsed_hours else None
        ),
        "eta_hours": None,
        "eta_reason": (
            "Not reported: the frozen schedule changes from two concurrent lanes "
            "to one seed-123 lane, and early task runtimes are not representative."
        ),
    }


def collect(
    output_root: Path = DEFAULT_OUTPUT,
    *,
    monitor_snapshot: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    generated = now or datetime.now().astimezone()
    monitor = monitor_snapshot if monitor_snapshot is not None else collect_live_monitor(output_root)
    timing = _branch_timing(output_root, now_epoch=generated.timestamp())
    filesystem = monitor.get("resources", {}).get("filesystem", {})
    write_age = filesystem.get("seconds_since_latest_file_write")
    oldest_inflight = timing["oldest_inflight_age_seconds"]
    warnings: list[str] = []
    hard_failures = list(monitor.get("hard_failure_checks", []))
    if (
        monitor.get("status") == "HEALTHY_RUNNING"
        and timing["inflight_file_count"]
        and isinstance(write_age, (int, float))
        and write_age > STALL_WRITE_SECONDS
        and isinstance(oldest_inflight, (int, float))
        and oldest_inflight > STALL_WRITE_SECONDS
    ):
        hard_failures.append("no_active_output_write_during_inflight_branch")
    terminal_gap = timing["seconds_since_last_normal_terminal"]
    if (
        monitor.get("status") == "HEALTHY_RUNNING"
        and isinstance(terminal_gap, (int, float))
        and terminal_gap > LONG_TERMINAL_GAP_SECONDS
        and isinstance(write_age, (int, float))
        and write_age <= STALL_WRITE_SECONDS
    ):
        warnings.append("long_running_branch_with_recent_active_writes")

    if hard_failures:
        status = "PROGRESS_ALERT_REQUIRES_DIAGNOSIS"
    elif monitor.get("status") == "COMPLETE_PENDING_FINAL_AUDIT":
        status = "COMPLETE_PENDING_FINAL_AUDIT"
    elif monitor.get("status") in {"PRELAUNCH_READY", "PREFLIGHT_RUNNING_BEFORE_FORMAL_OUTPUT"}:
        status = str(monitor.get("status"))
    else:
        status = "HEALTHY_ACTIVE_PROGRESS"
    return {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_progress.v1",
        "generated_at": generated.isoformat(),
        "status": status,
        "attempt": 3,
        "monitor_status": monitor.get("status"),
        "matrix": monitor.get("matrix"),
        "service": monitor.get("service"),
        "simulator_client_processes": monitor.get("simulator_client_processes"),
        "latest_output_write_age_seconds": write_age,
        "timing": timing,
        "warnings": warnings,
        "hard_failure_checks": sorted(set(hard_failures)),
        "stall_write_seconds": STALL_WRITE_SECONDS,
        "scientific_metrics_computed": [],
        "scientific_outcome_values_read": 0,
        "automatic_process_stop_start_retry_replace_backfill_or_cleanup": False,
        "claim_boundary": (
            "Operational progress and stall diagnosis from filenames, mtimes, "
            "process state, and the frozen outcome-blind monitor only. Branch "
            "success values are not opened, interpreted, or aggregated."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    args = parser.parse_args()
    _verify_freeze(args.freeze.resolve())
    result = collect(args.output_root.resolve())
    atomic_json(args.status.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["hard_failure_checks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
