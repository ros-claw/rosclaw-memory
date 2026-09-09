#!/usr/bin/env python3
"""Outcome-blind integrity, FD, resource, and service monitor for attempt 4."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import monitor_integrated_full16_attempt3 as core  # noqa: E402
import run_selective_authority_integrated_full16_shard_v3 as shard  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import atomic_json  # noqa: E402

DEFAULT_OUTPUT = shard.DEFAULT_OUTPUT
DEFAULT_STATUS = ROOT / "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT4_STATUS.json"
DEFAULT_INTEGRITY = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_ATTEMPT4_LIVE_INTEGRITY.json"
)
SERVICE = "rosclaw-integrated-full16-attempt4.service"
_CORE_PROCESS_ROWS = core._process_rows


def _attempt4_process_rows(program_name: str) -> list[dict[str, Any]]:
    if program_name == "run_selective_authority_integrated_full16_shard_v2.py":
        program_name = "run_selective_authority_integrated_full16_shard_v3.py"
    return _CORE_PROCESS_ROWS(program_name)


def _configure_core() -> None:
    """Bind the frozen generic attempt-3 monitor logic to attempt-4 state."""

    freeze = json.loads(shard.EXECUTION_FREEZE.read_text(encoding="utf-8"))
    os.environ[shard.QWEN_BASE_ENV] = freeze["offline_model_binding"][
        "absolute_base_model_path"
    ]
    core.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    core.EXECUTION_FREEZE = shard.EXECUTION_FREEZE
    core.FD_HARD_STOP = shard.FD_HARD_STOP
    core.SERVICE = SERVICE
    core._load_and_verify_files = shard._load_and_verify_files
    core._process_rows = _attempt4_process_rows


def collect(output_root: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    _configure_core()
    result = core.collect(output_root)
    result.update(
        {
            "schema_version": "rosclaw_memory.integrated_full16_attempt4_monitor.v1",
            "attempt": 4,
            "claim_boundary": (
                "Attempt-4 operational supervision only. Receipt objects may be "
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
    output_root = args.output_root.resolve()
    result = collect(output_root)
    integrity = core.integrity_audit(
        output_root,
        execution_freeze=shard.EXECUTION_FREEZE,
        mapping_path=core.v1_mapping_path(),
    )
    atomic_json(args.integrity.resolve(), integrity)
    atomic_json(args.status.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result["hard_failure_checks"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
