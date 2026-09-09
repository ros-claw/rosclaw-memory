#!/usr/bin/env python3
"""Append attempt-3 outcome-blind monitor snapshots to a verified hash chain."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.contracts.evidence import canonical_sha256  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

MONITOR_STATUS = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_STATUS.json"
LEDGER = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_HEARTBEAT.jsonl"
LEDGER_STATUS = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_HEARTBEAT_STATUS.json"
)
LOCK = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT3_HEARTBEAT.lock"
FREEZE = ROOT / "artifacts/evidence/integrated_full16_attempt3_heartbeat_freeze_v1.json"
TEST = ROOT / "tests/authority/test_integrated_attempt3_heartbeat.py"
MONITOR_FREEZE = ROOT / "artifacts/evidence/integrated_full16_attempt3_monitor_freeze_v2.json"
EXECUTION_FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json"
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_freeze(path: Path) -> dict[str, Any]:
    freeze = _load(path)
    required = {
        "recorder": Path(__file__).resolve(),
        "tests": TEST,
        "monitor_freeze_v2": MONITOR_FREEZE,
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
        freeze.get("status") == "FROZEN_ATTEMPT3_OUTCOME_BLIND_HEARTBEAT"
        and freeze.get("attempt") == 3
        and freeze.get("reads_experiment_receipts") is False
        and freeze.get("scientific_outcome_values_read") == 0
        and freeze.get("automatic_process_or_experiment_mutation") is False
    ):
        errors.append("heartbeat freeze contract")
    if errors:
        raise ValueError(f"attempt-3 heartbeat freeze differs: {errors}")
    return freeze


def _verify_monitor_guard(status: dict[str, Any]) -> None:
    if not (
        status.get("schema_version")
        == "rosclaw_memory.integrated_full16_attempt3_monitor.v1"
        and status.get("attempt") == 3
        and status.get("scientific_metrics_computed") == []
        and status.get("scientific_outcome_values_interpreted_or_aggregated") == 0
        and status.get("automatic_process_stop_start_retry_replace_backfill_or_cleanup")
        is False
    ):
        raise ValueError("attempt-3 monitor outcome/mutation guard differs")


def _verified_entries(stream: Any) -> list[dict[str, Any]]:
    stream.seek(0)
    entries: list[dict[str, Any]] = []
    previous: str | None = None
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if not isinstance(entry, dict):
            raise ValueError(f"ledger line {line_number} is not an object")
        stored = entry.get("entry_sha256")
        unsigned = dict(entry)
        unsigned.pop("entry_sha256", None)
        if not (
            entry.get("sequence") == len(entries) + 1
            and entry.get("previous_entry_sha256") == previous
            and stored == canonical_sha256(unsigned)
        ):
            raise ValueError(f"attempt-3 heartbeat chain differs at line {line_number}")
        previous = str(stored)
        entries.append(entry)
    return entries


def record(
    *,
    monitor_status: Path = MONITOR_STATUS,
    ledger_path: Path = LEDGER,
    ledger_status: Path = LEDGER_STATUS,
    lock_path: Path = LOCK,
    freeze_path: Path | None = FREEZE,
) -> dict[str, Any]:
    freeze = _verify_freeze(freeze_path) if freeze_path else None
    status = _load(monitor_status)
    _verify_monitor_guard(status)
    source_sha256 = file_sha256(monitor_status)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        with ledger_path.open("a+", encoding="utf-8") as ledger_stream:
            entries = _verified_entries(ledger_stream)
            if entries and entries[-1].get("monitor_status_sha256") == source_sha256:
                result = {
                    "schema_version": (
                        "rosclaw_memory.integrated_full16_attempt3_heartbeat_status.v1"
                    ),
                    "generated_at": datetime.now().astimezone().isoformat(),
                    "status": "ALREADY_RECORDED_VERIFIED",
                    "ledger_entries": len(entries),
                    "ledger_tip_sha256": entries[-1]["entry_sha256"],
                    "monitor_status_sha256": source_sha256,
                    "scientific_outcome_values_read": 0,
                    "automatic_process_or_experiment_mutation": False,
                }
                atomic_json(ledger_status, result)
                return result

            resources = status.get("resources", {})
            filesystem = resources.get("filesystem", {})
            gpus = resources.get("gpus", [])
            entry: dict[str, Any] = {
                "schema_version": (
                    "rosclaw_memory.integrated_full16_attempt3_heartbeat.v1"
                ),
                "sequence": len(entries) + 1,
                "recorded_at": datetime.now().astimezone().isoformat(),
                "previous_entry_sha256": (
                    entries[-1]["entry_sha256"] if entries else None
                ),
                "monitor_generated_at": status.get("generated_at"),
                "monitor_status_sha256": source_sha256,
                "execution_freeze_sha256": status.get("execution_freeze_sha256"),
                "status": status.get("status"),
                "matrix": status.get("matrix"),
                "service": status.get("service"),
                "fd": {
                    "hard_stop": status.get("fd_hard_stop"),
                    "maximum_client_open_file_descriptors": status.get(
                        "maximum_client_open_file_descriptors"
                    ),
                    "simulator_client_processes": status.get(
                        "simulator_client_processes"
                    ),
                },
                "integrity": status.get("integrity"),
                "resources": {
                    "status": resources.get("status"),
                    "hard_failure_checks": resources.get("hard_failure_checks"),
                    "warning_checks": resources.get("warning_checks"),
                    "code_free_bytes": filesystem.get("code_free_bytes"),
                    "data_free_bytes": filesystem.get("data_free_bytes"),
                    "projected_final_persistent_bytes": filesystem.get(
                        "projected_final_persistent_bytes"
                    ),
                    "seconds_since_latest_file_write": filesystem.get(
                        "seconds_since_latest_file_write"
                    ),
                    "minimum_gpu_free_mib": min(
                        (row.get("memory_free_mib") for row in gpus), default=None
                    ),
                    "maximum_gpu_temperature_c": max(
                        (row.get("temperature_c") for row in gpus), default=None
                    ),
                },
                "hard_failure_checks": status.get("hard_failure_checks"),
                "heartbeat_freeze_status": freeze.get("status") if freeze else None,
                "scientific_outcome_values_read": 0,
                "scientific_metrics_computed": [],
                "automatic_process_or_experiment_mutation": False,
                "claim_boundary": (
                    "Hash-chained attempt-3 operational heartbeat derived only "
                    "from the frozen outcome-blind monitor status; no experiment "
                    "receipt or named scientific result field is opened."
                ),
            }
            entry["entry_sha256"] = canonical_sha256(entry)
            ledger_stream.seek(0, 2)
            ledger_stream.write(
                json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
            )
            ledger_stream.flush()
            os.fsync(ledger_stream.fileno())

    result = {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_heartbeat_status.v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "APPENDED_HEARTBEAT",
        "ledger_entries": entry["sequence"],
        "ledger_tip_sha256": entry["entry_sha256"],
        "monitor_status_sha256": source_sha256,
        "ledger_path": str(ledger_path),
        "scientific_outcome_values_read": 0,
        "automatic_process_or_experiment_mutation": False,
    }
    atomic_json(ledger_status, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = record()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
