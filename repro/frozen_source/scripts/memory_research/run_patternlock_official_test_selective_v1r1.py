#!/usr/bin/env python3
"""Run one rollout-seed lane of the corrected frozen V1R1 protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import patternlock_official_test_selective_v1r1_contract as contract  # noqa: E402
import run_patternlock_official_test_selective_v1 as engine  # noqa: E402

engine.contract = contract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=contract.DEFAULT_PREFLIGHT)
    parser.add_argument("--run-root", type=Path, default=contract.DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_RESULT)
    parser.add_argument("--rollout-seed", type=int, required=True)
    parser.add_argument("--port", type=int, default=8324)
    args = parser.parse_args()
    output = args.output.resolve()
    result = engine.run(
        config_path=args.config.resolve(),
        freeze_path=args.freeze.resolve(),
        preflight_path=args.preflight.resolve(),
        run_root=args.run_root.resolve(),
        output_path=output,
        rollout_seed=args.rollout_seed,
        port=args.port,
    )
    result["schema_version"] = "rosclaw.patternlock_official_test_selective_result.v1r1"
    result["v1_adapter_failure_disclosed"] = True
    contract.atomic_json(output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "completed_branch_count": result["completed_branch_count"],
                "metrics": result["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if result["metrics"] is None:
        return 0
    return 0 if result["metrics"]["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
