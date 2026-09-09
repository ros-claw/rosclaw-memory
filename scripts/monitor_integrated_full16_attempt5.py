#!/usr/bin/env python3
"""Outcome-blind integrity, FD, resource, and service monitor for attempt 5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import monitor_integrated_full16_attempt4 as core  # noqa: E402
import run_selective_authority_integrated_full16_shard_v4 as shard  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import atomic_json  # noqa: E402

DEFAULT_OUTPUT = shard.DEFAULT_OUTPUT
DEFAULT_STATUS = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT5_STATUS.json"
DEFAULT_INTEGRITY = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT5_LIVE_INTEGRITY.json"
)
SERVICE = "rosclaw-integrated-full16-attempt5.service"
_BASE_PROCESS_ROWS = core._CORE_PROCESS_ROWS


def _attempt5_process_rows(program_name: str) -> list[dict[str, Any]]:
    if program_name == "run_selective_authority_integrated_full16_shard_v2.py":
        program_name = "run_selective_authority_integrated_full16_shard_v4.py"
    return _BASE_PROCESS_ROWS(program_name)


def _configure() -> None:
    core.shard = shard
    core.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    core.SERVICE = SERVICE
    core._attempt4_process_rows = _attempt5_process_rows


def collect(output_root: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    _configure()
    result = core.collect(output_root)
    result.update(
        {
            "schema_version": "rosclaw_memory.integrated_full16_attempt5_monitor.v1",
            "attempt": 5,
            "claim_boundary": (
                "Attempt-5 operational supervision only. Receipt objects may be "
                "content-hashed, but named scientific outcome fields are not "
                "accessed, interpreted, counted, or reported."
            ),
        }
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--integrity", type=Path, default=DEFAULT_INTEGRITY)
    args = parser.parse_args()
    _configure()
    output_root = args.output_root.resolve()
    result = collect(output_root)
    integrity = core.core.integrity_audit(
        output_root,
        execution_freeze=shard.EXECUTION_FREEZE,
        mapping_path=core.core.v1_mapping_path(),
    )
    atomic_json(args.integrity.resolve(), integrity)
    atomic_json(args.status.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result["hard_failure_checks"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
