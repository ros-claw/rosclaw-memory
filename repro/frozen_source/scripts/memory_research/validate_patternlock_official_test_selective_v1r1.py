#!/usr/bin/env python3
"""Independently validate V1R1 and project the frozen selective Full16 score."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import patternlock_official_test_selective_v1r1_contract as contract  # noqa: E402
import validate_patternlock_official_test_selective_v1 as engine  # noqa: E402

engine.contract = contract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=contract.DEFAULT_PREFLIGHT)
    parser.add_argument("--result", type=Path, default=contract.DEFAULT_RESULT)
    parser.add_argument("--run-root", type=Path, default=contract.DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_VALIDATION)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".SEAL.json").exists():
        raise FileExistsError("V1R1 validation already exists")
    value = engine.validate(
        args.config.resolve(),
        args.freeze.resolve(),
        args.preflight.resolve(),
        args.result.resolve(),
        args.run_root.resolve(),
    )
    value["schema_version"] = "rosclaw.patternlock_official_test_selective_validation.v1r1"
    value["v1_adapter_failure_disclosed"] = True
    contract.atomic_json(output, value)
    contract.atomic_json(
        output.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw.validation_seal.v1r1",
            "protocol_id": contract.PROTOCOL_ID,
            "validation_path": str(output),
            "validation_sha256": contract.file_sha256(output),
            "valid": value["valid"],
            "decision": value["independently_recomputed_metrics"]["decision"],
            "leaderboard_submission_authorized": False,
            "sota_claim_authorized": False,
            "v1_adapter_failure_disclosed": True,
        },
    )
    print(
        json.dumps(
            {
                "status": value["status"],
                "errors": value["errors"],
                "metrics": value["independently_recomputed_metrics"],
                "selective_full16_projection": value["selective_full16_projection"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
