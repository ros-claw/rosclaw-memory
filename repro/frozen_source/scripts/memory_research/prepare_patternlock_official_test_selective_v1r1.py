#!/usr/bin/env python3
"""Run the corrected V1R1 source preflight without loading the policy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import patternlock_official_test_selective_v1r1_contract as contract  # noqa: E402
import prepare_patternlock_official_test_selective_v1 as engine  # noqa: E402

engine.contract = contract
DEFAULT_SOURCE_ROOT = contract.DEFAULT_RUN_ROOT.parent / f"{contract.PROTOCOL_ID}_source"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_PREFLIGHT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".SEAL.json").exists():
        raise FileExistsError("V1R1 preflight already exists")
    value = engine.prepare(args.config.resolve(), args.freeze.resolve(), args.source_root.resolve())
    value["schema_version"] = "rosclaw.patternlock_official_test_selective_preflight.v1r1"
    value["v1_adapter_failure_disclosed"] = True
    contract.atomic_json(output, value)
    contract.atomic_json(
        output.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw.preflight_seal.v1r1",
            "protocol_id": contract.PROTOCOL_ID,
            "preflight_path": str(output),
            "preflight_sha256": contract.file_sha256(output),
            "valid": value["valid"],
            "policy_execution_authorized": value["policy_execution_authorized"],
            "exact_specialist_test_policy_outcomes_observed": 0,
            "v1_source_resets_before_v1r1_freeze": 1,
        },
    )
    print(
        json.dumps(
            {
                "status": value["status"],
                "errors": value["errors"],
                "source_count": len(value["source_rows"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
