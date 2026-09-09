#!/usr/bin/env python3
"""Independently audit the complete process-isolated Attempt-5 matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import audit_selective_authority_integrated_full16_attempt4 as core  # noqa: E402
import run_selective_authority_integrated_full16_shard_v4 as shard  # noqa: E402

from rosclaw_memory.integrations.robomme.runtime_providers import atomic_json  # noqa: E402

DEFAULT_RESULT = shard.DEFAULT_OUTPUT / "INTEGRATED_RESULT_ATTEMPT5.json"


def audit(output_root: Path, runtime_preflight: Path) -> dict[str, Any]:
    core.ALLOWED_SEEDS = shard.ALLOWED_SEEDS
    core.DEFAULT_OUTPUT = shard.DEFAULT_OUTPUT
    core.FD_HARD_STOP = shard.FD_HARD_STOP
    core.verify_execution_boundary = shard.verify_execution_boundary
    result = core.audit(output_root, runtime_preflight)
    result.update(
        {
            "schema_version": "rosclaw_memory.integrated_full16_attempt5_result.v1",
            "attempt": 5,
            "status": (
                "PASS_INTEGRATED_FULL16_ATTEMPT5"
                if result.get("valid") is True
                else "INVALID_ATTEMPT5"
            ),
            "claim_boundary": (
                "Same-host native Integrated Full16 Attempt 5. Scientific values "
                "are authorized only after all 2400 unique branches, 48 clean "
                "shards, three complete lanes, and zero technical errors pass."
            ),
        }
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=shard.DEFAULT_OUTPUT)
    parser.add_argument("--runtime-preflight", type=Path, required=True)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    args = parser.parse_args()
    result = audit(args.output_root.resolve(), args.runtime_preflight.resolve())
    atomic_json(args.result.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
