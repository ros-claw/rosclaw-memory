#!/usr/bin/env python3
"""Outcome-blind progress and stall sentinel for Integrated Full16 attempt 4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import monitor_integrated_full16_attempt3_progress as core  # noqa: E402
from monitor_integrated_full16_attempt4 import (  # noqa: E402
    DEFAULT_OUTPUT,
    collect as collect_live_monitor,
)
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

DEFAULT_STATUS = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT4_PROGRESS_STATUS.json"
)
FREEZE = ROOT / (
    "artifacts/evidence/integrated_full16_attempt4_progress_sentinel_freeze_v1.json"
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_freeze(path: Path = FREEZE) -> dict[str, Any]:
    freeze = _load(path)
    required = {
        "sentinel": Path(__file__).resolve(),
        "live_monitor": ROOT / "scripts/monitor_integrated_full16_attempt4.py",
        "execution_freeze": ROOT
        / "configs/robomme/"
        "selective_authority_integrated_full16_v1.ATTEMPT4.EXECUTION.FROZEN.json",
    }
    bindings = freeze.get("bindings", {})
    errors = [
        name
        for name, target in required.items()
        if not target.is_file()
        or bindings.get(name, {}).get("sha256") != file_sha256(target)
    ]
    if not (
        freeze.get("status") == "FROZEN_ATTEMPT4_OUTCOME_BLIND_PROGRESS_SENTINEL"
        and freeze.get("attempt") == 4
        and freeze.get("reads_scientific_outcome_values") is False
        and freeze.get("automatic_process_or_experiment_mutation") is False
        and freeze.get("stall_write_seconds") == core.STALL_WRITE_SECONDS
    ):
        errors.append("attempt-4 progress sentinel freeze contract")
    if errors:
        raise ValueError(f"attempt-4 progress sentinel freeze differs: {errors}")
    return freeze


def collect(
    output_root: Path = DEFAULT_OUTPUT,
    *,
    monitor_snapshot: dict[str, Any] | None = None,
    now: Any = None,
) -> dict[str, Any]:
    core.collect_live_monitor = collect_live_monitor
    result = core.collect(
        output_root,
        monitor_snapshot=monitor_snapshot,
        now=now,
    )
    result.update(
        {
            "schema_version": "rosclaw_memory.integrated_full16_attempt4_progress.v1",
            "attempt": 4,
            "claim_boundary": (
                "Attempt-4 progress and stall diagnosis from filenames, mtimes, "
                "process state, and the frozen outcome-blind monitor only. "
                "Branch success values are not opened, interpreted, or aggregated."
            ),
        }
    )
    return result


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
