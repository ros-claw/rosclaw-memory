#!/usr/bin/env python3
"""Capture V12 hard sources with the already-frozen V11 preflight engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import prepare_structured_trajectory_patternlock_blind_replication_v11 as engine  # noqa: E402
from rosclaw.memory_research.content import patternlock_hard_confirmation_cohort_v12 as cohort  # noqa: E402
from rosclaw.memory_research.content.patternlock_hard_runtime_bound_v12 import patternlock_hard_context  # noqa: E402


PROTOCOL_ID = "structured_trajectory_patternlock_hard_confirmation_v12"
DEFAULT_CONFIG = ROOT / f"configs/robomme/{PROTOCOL_ID}.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_SOURCE_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}_source"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12_PREFLIGHT.json"


def configure_engine() -> None:
    engine.PROTOCOL_ID = PROTOCOL_ID
    engine.cohort = cohort
    engine.patternlock_blind_context = patternlock_hard_context


def reordinal(events):
    return engine.reordinal(events)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".SEAL.json").exists():
        raise FileExistsError("PatternLock V12 preflight already exists")
    configure_engine()
    value = engine.prepare(args.config.resolve(), args.freeze.resolve(), args.source_root.resolve())
    value["schema_version"] = "rosclaw.structured_trajectory_patternlock_hard_confirmation_preflight.v12"
    value["adaptation_disclosure"] = "V12 reuses the exact frozen V11 source/event/compiler engine; only the independently frozen all-hard metadata cohort and protocol bindings differ."
    engine.atomic_json(args.output, value)
    engine.atomic_json(args.output.with_suffix(".SEAL.json"), {
        "schema_version": "rosclaw.preflight_seal.v1",
        "protocol_id": PROTOCOL_ID,
        "preflight_path": str(args.output.resolve()),
        "preflight_sha256": engine.sha256(args.output),
        "valid": value["valid"],
        "policy_execution_authorized": value["policy_execution_authorized"],
        "exact_v12_policy_outcomes_observed": 0,
        "official_test_authorized": False,
    })
    print(json.dumps({"status": value["status"], "errors": value["errors"], "collision_count": len(value["source_or_compiler_collisions_retained_in_itt"])}, indent=2))
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
