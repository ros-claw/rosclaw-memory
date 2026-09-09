#!/usr/bin/env python3
"""Outcome-blind integrity, FD, resource, and service monitor for attempt 3."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from audit_integrated_full16_live_integrity import audit as integrity_audit  # noqa: E402
from monitor_integrated_full16_resources import collect as resource_collect  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import atomic_json  # noqa: E402
from run_selective_authority_integrated_full16_shard_v2 import (  # noqa: E402
    DEFAULT_OUTPUT,
    EXECUTION_FREEZE,
    FD_HARD_STOP,
    _load_and_verify_files,
)

DEFAULT_STATUS = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_STATUS.json"
DEFAULT_INTEGRITY = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_LIVE_INTEGRITY.json"
)
SERVICE = "rosclaw-integrated-full16-attempt3.service"
EXPECTED_BRANCHES = 2400


def _matches_process(arguments: list[str], program_name: str) -> bool:
    if program_name == "serve_policy.py":
        return any(Path(value).name == program_name for value in arguments) and any(
            value.startswith("--seed=") for value in arguments
        )
    return any(Path(value).name == program_name for value in arguments)


def _process_rows(program_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            arguments = [
                value.decode(errors="replace")
                for value in cmdline.read_bytes().split(b"\0")
                if value
            ]
            pid = int(cmdline.parent.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
            continue
        if not _matches_process(arguments, program_name):
            continue
        fd_root = cmdline.parent / "fd"
        try:
            open_fds = sum(1 for _ in fd_root.iterdir())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            open_fds = None
        rows.append({"pid": pid, "open_file_descriptors": open_fds})
    return sorted(rows, key=lambda row: row["pid"])


def _service_state() -> dict[str, Any]:
    completed = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            SERVICE,
            "--property=LoadState,ActiveState,SubState,MainPID,Result,NRestarts",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    values: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        if "=" in line:
            name, value = line.split("=", 1)
            values[name] = value
    return {
        "query_exit_code": completed.returncode,
        "load_state": values.get("LoadState", "not-found"),
        "active_state": values.get("ActiveState", "inactive"),
        "sub_state": values.get("SubState", "dead"),
        "main_pid": int(values.get("MainPID", "0") or 0),
        "result": values.get("Result", ""),
        "restart_count": int(values.get("NRestarts", "0") or 0),
    }


def _path_counts(output_root: Path) -> dict[str, Any]:
    consumed = list(output_root.rglob("CONSUMED.json")) if output_root.is_dir() else []
    terminal = list(output_root.rglob("TERMINAL.json")) if output_root.is_dir() else []
    errors = list(output_root.rglob("TERMINAL_ERROR.json")) if output_root.is_dir() else []
    integrated = (
        list((output_root / "receipts").rglob("episode-*.json"))
        if (output_root / "receipts").is_dir()
        else []
    )
    per_seed: dict[str, dict[str, int]] = {}
    for seed in (7, 42, 123):
        marker = f"/seed-{seed}/"
        per_seed[str(seed)] = {
            "consumed": sum(marker in path.as_posix() for path in consumed),
            "normal_terminal": sum(marker in path.as_posix() for path in terminal),
            "terminal_error": sum(marker in path.as_posix() for path in errors),
            "integrated": sum(marker in path.as_posix() for path in integrated),
        }
    return {
        "consumed": len(consumed),
        "normal_terminal": len(terminal),
        "terminal_error": len(errors),
        "terminal_union": len(terminal) + len(errors),
        "integrated": len(integrated),
        "inflight": len(consumed) - len(terminal) - len(errors),
        "per_seed": per_seed,
    }


def collect(output_root: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    _, freeze, execution_hash = _load_and_verify_files()
    generated = datetime.now().astimezone()
    service = _service_state()
    client_rows = _process_rows(
        "run_selective_authority_integrated_full16_shard_v2.py"
    )
    policy_rows = _process_rows("serve_policy.py")
    counts = _path_counts(output_root)
    output_exists = output_root.is_dir()
    integrity = integrity_audit(
        output_root,
        execution_freeze=EXECUTION_FREEZE,
        mapping_path=v1_mapping_path(),
        now=generated,
    )
    resources = resource_collect(
        output_root,
        runner_process_count=(len(client_rows) if output_exists else max(1, len(client_rows))),
        policy_process_count=len(policy_rows),
    )
    fd_values = [
        int(row["open_file_descriptors"])
        for row in client_rows
        if row["open_file_descriptors"] is not None
    ]
    maximum_fd = max(fd_values, default=0)
    incomplete = counts["terminal_union"] < EXPECTED_BRANCHES
    service_running = service["active_state"] in {"active", "activating"}
    hard_failures: list[str] = []
    if counts["terminal_error"]:
        hard_failures.append("terminal_errors_zero")
    if not integrity["valid_at_snapshot"]:
        hard_failures.append("live_integrity")
    if resources["status"] == "RESOURCE_ALERT_REQUIRES_DIAGNOSIS":
        hard_failures.extend(
            f"resource:{name}" for name in resources["hard_failure_checks"]
        )
    if maximum_fd >= FD_HARD_STOP:
        hard_failures.append("fd_hard_stop")
    if output_exists and incomplete and not service_running:
        hard_failures.append("formal_service_running_while_incomplete")
    if service["restart_count"] != 0:
        hard_failures.append("service_restart_count_zero")

    if hard_failures:
        status = "FAIL_CLOSED_REQUIRES_DIAGNOSIS"
    elif not output_exists and not service_running:
        status = "PRELAUNCH_READY"
    elif not output_exists and service_running:
        status = "PREFLIGHT_RUNNING_BEFORE_FORMAL_OUTPUT"
    elif incomplete:
        status = "HEALTHY_RUNNING"
    else:
        status = "COMPLETE_PENDING_FINAL_AUDIT"
    return {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_monitor.v1",
        "generated_at": generated.isoformat(),
        "status": status,
        "attempt": 3,
        "execution_freeze_sha256": execution_hash,
        "execution_freeze_status": freeze["status"],
        "expected_branches": EXPECTED_BRANCHES,
        "matrix": counts,
        "service": service,
        "simulator_client_processes": client_rows,
        "policy_process_count": len(policy_rows),
        "fd_hard_stop": FD_HARD_STOP,
        "maximum_client_open_file_descriptors": maximum_fd,
        "integrity": {
            "status": integrity["status"],
            "valid_at_snapshot": integrity["valid_at_snapshot"],
            "issue_count": integrity["integrity_issue_count"],
            "issues": integrity["integrity_issues"],
            "transient_publication_warning_count": integrity[
                "transient_publication_warning_count"
            ],
        },
        "resources": {
            "status": resources["status"],
            "hard_failure_checks": resources["hard_failure_checks"],
            "warning_checks": resources["warning_checks"],
            "filesystem": resources["filesystem"],
            "gpus": resources["gpus"],
        },
        "hard_failure_checks": sorted(set(hard_failures)),
        "scientific_metrics_computed": [],
        "scientific_outcome_values_interpreted_or_aggregated": 0,
        "automatic_process_stop_start_retry_replace_backfill_or_cleanup": False,
        "claim_boundary": (
            "Attempt-3 operational supervision only. Receipt objects may be "
            "content-hashed, but named scientific outcome fields are not accessed, "
            "interpreted, counted, or reported."
        ),
    }


def v1_mapping_path() -> Path:
    return ROOT / "configs/robomme/task_majority_v1_frozen.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--integrity", type=Path, default=DEFAULT_INTEGRITY)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    result = collect(output_root)
    integrity = integrity_audit(
        output_root,
        execution_freeze=EXECUTION_FREEZE,
        mapping_path=v1_mapping_path(),
    )
    atomic_json(args.integrity.resolve(), integrity)
    atomic_json(args.status.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result["hard_failure_checks"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
