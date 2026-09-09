#!/usr/bin/env python3
"""Observe Integrated Full16 resource headroom without touching outcomes.

The sentinel reads filesystem metadata, process command lines, disk usage, and
``nvidia-smi`` telemetry only.  It never parses a branch JSON, never starts or
stops a process, and has no retry, replacement, backfill, or cleanup path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "artifacts/experiments/selective_authority_integrated_full16_v1"
STATUS_PATH = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_RESOURCE_HEALTH.json"
FREEZE = ROOT / "artifacts/evidence/integrated_full16_resource_sentinel_freeze_v1.json"
EXPECTED_BRANCHES = 2400
GIB = 1024**3
MIN_GPU_FREE_MIB = 4096
MAX_GPU_TEMPERATURE_C = 88
MIN_ABSOLUTE_CODE_FREE_BYTES = 10 * GIB
MAX_STALE_ZERO_FILE_SECONDS = 600


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _process_count(needle: str) -> int:
    count = 0
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        count += int(needle in command)
    return count


def _verify_freeze(path: Path = FREEZE) -> dict[str, Any]:
    freeze = json.loads(path.read_text(encoding="utf-8"))
    bindings = freeze.get("content_bindings", {})
    required = {
        "scripts/monitor_integrated_full16_resources.py": Path(__file__).resolve(),
        "tests/authority/test_integrated_resource_monitor.py": (
            ROOT / "tests/authority/test_integrated_resource_monitor.py"
        ),
    }
    errors = [
        name
        for name, target in required.items()
        if not target.is_file()
        or bindings.get(name) != hashlib.sha256(target.read_bytes()).hexdigest()
    ]
    thresholds = freeze.get("thresholds", {})
    if not (
        freeze.get("status") == "FROZEN_RESOURCE_SENTINEL_DURING_EXECUTION"
        and thresholds.get("minimum_gpu_free_mib") == MIN_GPU_FREE_MIB
        and thresholds.get("maximum_gpu_temperature_c") == MAX_GPU_TEMPERATURE_C
        and thresholds.get("minimum_absolute_code_free_bytes") == MIN_ABSOLUTE_CODE_FREE_BYTES
        and thresholds.get("maximum_stale_zero_file_seconds") == MAX_STALE_ZERO_FILE_SECONDS
        and thresholds.get("storage_projection_safety_factor") == 2
        and freeze.get("scientific_outcomes_read_at_freeze") == 0
        and freeze.get("automatic_process_or_file_mutation") is False
    ):
        errors.append("resource sentinel freeze contract")
    if errors:
        raise ValueError(f"resource sentinel freeze differs: {errors}")
    return freeze


def _gpu_rows() -> list[dict[str, int]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.free,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return []
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            index, used, free, temperature, utilization = map(int, fields)
        except ValueError:
            continue
        rows.append(
            {
                "index": index,
                "memory_used_mib": used,
                "memory_free_mib": free,
                "temperature_c": temperature,
                "utilization_percent": utilization,
            }
        )
    return rows


def _file_metadata(root: Path, now: float) -> dict[str, Any]:
    total_bytes = 0
    latest_mtime = 0.0
    zero_files: list[tuple[str, float]] = []
    for path in root.rglob("*") if root.is_dir() else ():
        try:
            if not path.is_file():
                continue
            stat = path.stat()
        except (FileNotFoundError, PermissionError):
            continue
        total_bytes += stat.st_size
        latest_mtime = max(latest_mtime, stat.st_mtime)
        if stat.st_size == 0:
            zero_files.append((str(path.relative_to(root)), max(0.0, now - stat.st_mtime)))
    return {
        "total_bytes": total_bytes,
        "latest_file_mtime_epoch": latest_mtime or None,
        "seconds_since_latest_file_write": (max(0.0, now - latest_mtime) if latest_mtime else None),
        "zero_length_file_count": len(zero_files),
        "stale_zero_length_file_count": sum(
            age > MAX_STALE_ZERO_FILE_SECONDS for _, age in zero_files
        ),
        "oldest_zero_length_file_age_seconds": (
            max(age for _, age in zero_files) if zero_files else None
        ),
        "zero_length_file_examples": [
            {"path": path, "age_seconds": age}
            for path, age in sorted(zero_files, key=lambda item: item[1], reverse=True)[:10]
        ],
    }


def _tree_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*") if root.is_dir() else ():
        try:
            if path.is_file():
                total += path.stat().st_size
        except (FileNotFoundError, PermissionError):
            continue
    return total


def collect(
    output_root: Path = OUTPUT_ROOT,
    *,
    now: float | None = None,
    gpu_rows: list[dict[str, int]] | None = None,
    runner_process_count: int | None = None,
    policy_process_count: int | None = None,
    code_free_bytes: int | None = None,
    data_free_bytes: int | None = None,
) -> dict[str, Any]:
    now = time.time() if now is None else now
    consumed = sum(1 for _ in output_root.rglob("CONSUMED.json"))
    terminals = list(output_root.rglob("TERMINAL.json"))
    terminal_errors = sum(1 for _ in output_root.rglob("TERMINAL_ERROR.json"))
    receipts = (
        sum(1 for _ in (output_root / "receipts").rglob("*.json"))
        if (output_root / "receipts").is_dir()
        else 0
    )
    active_workspaces = sorted(output_root.rglob("memer-workspace"))
    workspace_bytes = sum(_tree_bytes(path) for path in active_workspaces)
    terminal_branch_bytes = [_tree_bytes(path.parent) for path in terminals]
    persistent_average = mean(terminal_branch_bytes) if terminal_branch_bytes else None
    metadata = _file_metadata(output_root, now)
    persistent_current = max(0, metadata["total_bytes"] - workspace_bytes)
    projected_final_persistent = (
        int(persistent_current + persistent_average * (EXPECTED_BRANCHES - len(terminals)))
        if persistent_average is not None
        else None
    )
    if code_free_bytes is None:
        code_free_bytes = shutil.disk_usage(ROOT).free
    if data_free_bytes is None:
        data_free_bytes = shutil.disk_usage(Path("/data")).free
    if gpu_rows is None:
        gpu_rows = _gpu_rows()
    if runner_process_count is None:
        runner_process_count = _process_count("run_selective_authority_integrated_full16_lane.py")
    if policy_process_count is None:
        policy_process_count = _process_count("serve_policy.py --seed=")

    required_code_free = max(
        MIN_ABSOLUTE_CODE_FREE_BYTES,
        2 * (projected_final_persistent or 0) + 2 * workspace_bytes,
    )
    checks = {
        "terminal_errors_zero": terminal_errors == 0,
        "runner_present_while_incomplete": (
            len(terminals) == EXPECTED_BRANCHES or runner_process_count > 0
        ),
        "code_disk_headroom": code_free_bytes >= required_code_free,
        "gpu_telemetry_available": bool(gpu_rows),
        "gpu_free_memory_headroom": bool(gpu_rows)
        and min(row["memory_free_mib"] for row in gpu_rows) >= MIN_GPU_FREE_MIB,
        "gpu_temperature_headroom": bool(gpu_rows)
        and max(row["temperature_c"] for row in gpu_rows) < MAX_GPU_TEMPERATURE_C,
        "no_stale_zero_length_files": metadata["stale_zero_length_file_count"] == 0,
    }
    hard_failures = [
        name
        for name in (
            "terminal_errors_zero",
            "runner_present_while_incomplete",
            "code_disk_headroom",
            "gpu_free_memory_headroom",
            "gpu_temperature_headroom",
        )
        if not checks[name]
    ]
    warnings = [
        name
        for name in ("gpu_telemetry_available", "no_stale_zero_length_files")
        if not checks[name] and name not in hard_failures
    ]
    if hard_failures:
        status = "RESOURCE_ALERT_REQUIRES_DIAGNOSIS"
    elif warnings:
        status = "RESOURCE_WARNING"
    else:
        status = "PASS_RESOURCE_HEALTH"
    return {
        "schema_version": "rosclaw_memory.integrated_full16_resource_health.v1",
        "generated_at_epoch": now,
        "status": status,
        "expected_branches": EXPECTED_BRANCHES,
        "consumed_branches": consumed,
        "terminal_branches": len(terminals),
        "terminal_errors": terminal_errors,
        "integrated_receipts": receipts,
        "runner_process_count": runner_process_count,
        "policy_process_count": policy_process_count,
        "filesystem": {
            **metadata,
            "active_workspace_count": len(active_workspaces),
            "active_workspace_bytes": workspace_bytes,
            "terminal_branch_mean_bytes": (
                float(persistent_average) if persistent_average is not None else None
            ),
            "projected_final_persistent_bytes": projected_final_persistent,
            "code_free_bytes": code_free_bytes,
            "data_free_bytes": data_free_bytes,
            "required_code_free_bytes": required_code_free,
            "projection_safety_factor": 2,
        },
        "gpus": gpu_rows,
        "checks": checks,
        "hard_failure_checks": hard_failures,
        "warning_checks": warnings,
        "scientific_outcome_values_read_interpreted_or_aggregated": 0,
        "automatic_process_stop_start_retry_replace_backfill_or_cleanup": False,
        "claim_boundary": (
            "Operational resource telemetry only. File contents and scientific "
            "outcomes are never read; projections are storage-capacity estimates, "
            "not benchmark or runtime-completion estimates."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--status", type=Path, default=STATUS_PATH)
    args = parser.parse_args()
    _verify_freeze()
    result = collect(args.output_root.resolve())
    _atomic_json(args.status.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS_RESOURCE_HEALTH" else 2


if __name__ == "__main__":
    raise SystemExit(main())
