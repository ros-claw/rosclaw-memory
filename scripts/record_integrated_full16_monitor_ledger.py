#!/usr/bin/env python3
"""Append outcome-blind Integrated Full16 monitoring snapshots to a hash chain."""

from __future__ import annotations

import argparse
import fcntl
import json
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

MAIN_STATUS = ROOT / "artifacts/monitoring/FINAL_TWO_TRACKS_STATUS.json"
RESOURCE_STATUS = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_RESOURCE_HEALTH.json"
RECONCILIATION_STATUS = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_LANE_ROUTE_RECONCILIATION_STATUS.json"
)
LEDGER_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_HEARTBEAT_LEDGER.jsonl"
STATUS_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_HEARTBEAT_LEDGER_STATUS.json"
LOCK_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_HEARTBEAT_LEDGER.lock"
FREEZE_PATH = ROOT / "artifacts/evidence/integrated_full16_heartbeat_ledger_freeze_v1.json"
TEST_PATH = ROOT / "tests/authority/test_integrated_heartbeat_ledger.py"
LIVE_MONITOR_FREEZE = ROOT / "artifacts/evidence/integrated_full16_live_integrity_monitor_v3.json"
RESOURCE_MONITOR_FREEZE = ROOT / "artifacts/evidence/integrated_full16_resource_sentinel_freeze_v1.json"
RECONCILIATION_FREEZE = ROOT / "artifacts/evidence/integrated_full16_lane_route_reconciliation_freeze_v1.json"
EXECUTION_FREEZE = ROOT / "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_freeze(path: Path) -> dict[str, Any]:
    freeze = _load(path)
    bindings = freeze.get("content_bindings", {})
    required = {
        "scripts/record_integrated_full16_monitor_ledger.py": Path(__file__).resolve(),
        "tests/authority/test_integrated_heartbeat_ledger.py": TEST_PATH,
        "scripts/monitor_final_two_tracks.py": ROOT / "scripts/monitor_final_two_tracks.py",
        "scripts/monitor_integrated_full16_resources.py": ROOT
        / "scripts/monitor_integrated_full16_resources.py",
        "scripts/reconcile_integrated_full16_lane_route_counters.py": ROOT
        / "scripts/reconcile_integrated_full16_lane_route_counters.py",
        "artifacts/evidence/integrated_full16_live_integrity_monitor_v3.json": LIVE_MONITOR_FREEZE,
        "artifacts/evidence/integrated_full16_resource_sentinel_freeze_v1.json": RESOURCE_MONITOR_FREEZE,
        "artifacts/evidence/integrated_full16_lane_route_reconciliation_freeze_v1.json": RECONCILIATION_FREEZE,
        "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json": EXECUTION_FREEZE,
    }
    errors = [
        relative
        for relative, target in required.items()
        if not target.is_file() or bindings.get(relative) != file_sha256(target)
    ]
    contract = freeze.get("contract", {})
    if not (
        freeze.get("status") == "FROZEN_OUTCOME_BLIND_HASH_CHAIN_BEFORE_COMPLETE_MATRIX"
        and contract.get("reads_experiment_receipts_or_scientific_outcomes") is False
        and contract.get("automatic_process_or_experiment_mutation") is False
        and contract.get("score_threshold") is None
    ):
        errors.append("heartbeat ledger freeze contract")
    if errors:
        raise ValueError(f"heartbeat ledger freeze differs: {errors}")
    return freeze


def _verify_source_guards(
    main: dict[str, Any], resource: dict[str, Any], reconciliation: dict[str, Any]
) -> None:
    qualification = main.get("qualification", {})
    integrated = main.get("integrated_full16", {})
    live = integrated.get("live_integrity", {})
    checks = {
        "qualification outcome guard": qualification.get(
            "scientific_outcomes_inspected_by_monitor"
        )
        == 0,
        "qualification mutation guard": qualification.get("automatic_retry_or_restart")
        is False,
        "integrated outcome guard": integrated.get(
            "scientific_outcomes_inspected_by_monitor"
        )
        == 0,
        "integrated mutation guard": integrated.get("automatic_retry_or_restart")
        is False,
        "live integrity outcome guard": live.get(
            "scientific_outcome_values_interpreted_or_aggregated"
        )
        == 0,
        "resource outcome guard": resource.get(
            "scientific_outcome_values_read_interpreted_or_aggregated"
        )
        == 0,
        "resource mutation guard": resource.get(
            "automatic_process_stop_start_retry_replace_backfill_or_cleanup"
        )
        is False,
        "reconciliation outcome guard": reconciliation.get(
            "scientific_success_or_outcome_values_read_interpreted_or_aggregated"
        )
        == 0,
        "reconciliation mutation guard": reconciliation.get(
            "automatic_retry_restart_replace_backfill_or_runner_mutation"
        )
        is False,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"monitoring source guard differs: {failed}")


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
            raise ValueError(f"heartbeat ledger chain differs at line {line_number}")
        previous = str(stored)
        entries.append(entry)
    return entries


def record(
    *,
    main_status: Path = MAIN_STATUS,
    resource_status: Path = RESOURCE_STATUS,
    reconciliation_status: Path = RECONCILIATION_STATUS,
    ledger_path: Path = LEDGER_PATH,
    status_path: Path = STATUS_PATH,
    lock_path: Path = LOCK_PATH,
    freeze_path: Path | None = FREEZE_PATH,
) -> dict[str, Any]:
    freeze = _verify_freeze(freeze_path) if freeze_path else None
    main = _load(main_status)
    resource = _load(resource_status)
    reconciliation = _load(reconciliation_status)
    _verify_source_guards(main, resource, reconciliation)
    integrated = main["integrated_full16"]
    filesystem = resource.get("filesystem", {})
    gpus = resource.get("gpus", [])
    source_bindings = {
        str(main_status): file_sha256(main_status),
        str(resource_status): file_sha256(resource_status),
        str(reconciliation_status): file_sha256(reconciliation_status),
    }

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        with ledger_path.open("a+", encoding="utf-8") as ledger_stream:
            entries = _verified_entries(ledger_stream)
            if entries and entries[-1].get("source_bindings") == source_bindings:
                result = {
                    "schema_version": "rosclaw_memory.integrated_full16_heartbeat_ledger_status.v1",
                    "generated_at": datetime.now().astimezone().isoformat(),
                    "status": "ALREADY_RECORDED_VERIFIED",
                    "ledger_entries": len(entries),
                    "ledger_tip_sha256": entries[-1]["entry_sha256"],
                    "source_bindings": source_bindings,
                    "scientific_outcome_values_read_interpreted_or_aggregated": 0,
                    "automatic_process_or_experiment_mutation": False,
                }
                atomic_json(status_path, result)
                return result

            entry: dict[str, Any] = {
                "schema_version": "rosclaw_memory.integrated_full16_heartbeat.v1",
                "sequence": len(entries) + 1,
                "recorded_at": datetime.now().astimezone().isoformat(),
                "previous_entry_sha256": (
                    entries[-1]["entry_sha256"] if entries else None
                ),
                "source_bindings": source_bindings,
                "source_generated_at": {
                    "integrity": main.get("generated_at"),
                    "resources_epoch": resource.get("generated_at_epoch"),
                    "route_reconciliation": reconciliation.get("generated_at"),
                },
                "matrix": {
                    "status": integrated.get("status"),
                    "expected_terminal_branches": integrated.get(
                        "expected_terminal_branches"
                    ),
                    "consumed_branches": integrated.get("consumed_branches"),
                    "terminal_branches": integrated.get("terminal_branches"),
                    "terminal_errors": integrated.get("terminal_errors"),
                    "integrated_receipts": integrated.get("integrated_receipts"),
                    "inflight_consumed_not_terminal": integrated.get(
                        "inflight_consumed_not_terminal"
                    ),
                    "runner_process_count": integrated.get("runner_process_count"),
                    "per_seed": integrated.get("per_seed"),
                    "latest_receipt_progress_at": integrated.get(
                        "latest_receipt_progress_at"
                    ),
                },
                "integrity": {
                    "execution_health": integrated.get("execution_health"),
                    "binding_integrity": integrated.get("binding_integrity"),
                    "live_integrity_status": integrated.get("live_integrity", {}).get(
                        "status"
                    ),
                    "integrity_issue_count": integrated.get("live_integrity", {}).get(
                        "integrity_issue_count"
                    ),
                    "terminal_errors_zero": resource.get("checks", {}).get(
                        "terminal_errors_zero"
                    ),
                },
                "resources": {
                    "status": resource.get("status"),
                    "code_free_bytes": filesystem.get("code_free_bytes"),
                    "data_free_bytes": filesystem.get("data_free_bytes"),
                    "projected_final_persistent_bytes": filesystem.get(
                        "projected_final_persistent_bytes"
                    ),
                    "seconds_since_latest_file_write": filesystem.get(
                        "seconds_since_latest_file_write"
                    ),
                    "min_gpu_free_mib": min(
                        (gpu.get("memory_free_mib") for gpu in gpus), default=None
                    ),
                    "max_gpu_temperature_c": max(
                        (gpu.get("temperature_c") for gpu in gpus), default=None
                    ),
                    "hard_failure_checks": resource.get("hard_failure_checks"),
                    "warning_checks": resource.get("warning_checks"),
                },
                "route_reconciliation": {
                    "status": reconciliation.get("status"),
                    "freeze_sha256": reconciliation.get(
                        "reconciliation_freeze_sha256"
                    ),
                    "lane_result_files": reconciliation.get("lane_result_files"),
                },
                "ledger_freeze_path": str(freeze_path) if freeze_path else None,
                "ledger_freeze_status": freeze.get("status") if freeze else None,
                "scientific_outcome_values_read_interpreted_or_aggregated": 0,
                "automatic_process_or_experiment_mutation": False,
                "claim_boundary": (
                    "Hash-chained operational heartbeat derived only from outcome-blind "
                    "monitor status files; no experiment receipt is opened."
                ),
            }
            entry["entry_sha256"] = canonical_sha256(entry)
            ledger_stream.seek(0, 2)
            ledger_stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            ledger_stream.flush()
            import os

            os.fsync(ledger_stream.fileno())

    result = {
        "schema_version": "rosclaw_memory.integrated_full16_heartbeat_ledger_status.v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "APPENDED_HEARTBEAT",
        "ledger_entries": entry["sequence"],
        "ledger_tip_sha256": entry["entry_sha256"],
        "source_bindings": source_bindings,
        "ledger_path": str(ledger_path),
        "scientific_outcome_values_read_interpreted_or_aggregated": 0,
        "automatic_process_or_experiment_mutation": False,
    }
    atomic_json(status_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = record()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
