#!/usr/bin/env python3
"""Run one V1R1 seed lane with the outcome-free R2 execution adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/code/rosclaw/rosclaw_memory")
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(Path(__file__).resolve().parent)]

import patternlock_r2_contract as contract  # noqa: E402
import run_patternlock_official_test_selective_v1 as engine  # noqa: E402

engine.contract = contract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-seed", type=int, required=True)
    parser.add_argument("--port", type=int, default=8324)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=contract.DEFAULT_PREFLIGHT)
    parser.add_argument("--run-root", type=Path, default=contract.DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_RESULT)
    args = parser.parse_args()
    result = engine.run(
        config_path=args.config.resolve(),
        freeze_path=args.freeze.resolve(),
        preflight_path=args.preflight.resolve(),
        run_root=args.run_root.resolve(),
        output_path=args.output.resolve(),
        rollout_seed=args.rollout_seed,
        port=args.port,
    )
    result["schema_version"] = "rosclaw.local_gpu_container_rehearsal_result.v1"
    result["reproduction_level"] = "R2_SAME_HOST_GPU_CONTAINER_REHEARSAL"
    result["external_clean_room_claimed"] = False
    result["historical_results_visible_to_execution"] = False
    contract.atomic_json(args.output.resolve(), result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "completed_branch_count": result["completed_branch_count"],
                "metrics": result["metrics"],
            },
            indent=2,
        )
    )
    return 0 if result["metrics"] is None or result["metrics"]["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
