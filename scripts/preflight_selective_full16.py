#!/usr/bin/env python3
"""Fail-closed preflight for the selective Authority Integrated Full16 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--freeze",
        type=Path,
        default=root
        / "configs/robomme/selective_authority_integrated_full16_v1.FROZEN.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "artifacts/evidence/integrated_full16_readiness.json",
    )
    args = parser.parse_args()
    freeze = load(args.freeze)
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    for name, binding in freeze["bindings"].items():
        path = root / binding["path"]
        actual = sha256(path) if path.is_file() else None
        passed = actual == binding["sha256"]
        checks.append(
            {
                "name": f"binding:{name}",
                "passed": passed,
                "path": binding["path"],
                "expected_sha256": binding["sha256"],
                "actual_sha256": actual,
            }
        )
        if not passed:
            blockers.append(f"frozen binding failed: {name}")

    audit_path = root / "artifacts/evidence/audit_all.json"
    migration_path = root / "MIGRATION_MAP.json"
    audit_pass = audit_path.is_file() and load(audit_path).get("status") == "PASS"
    migration_pass = (
        migration_path.is_file() and load(migration_path).get("status") == "PASS"
    )
    checks.extend(
        [
            {"name": "evidence_audit_status", "passed": audit_pass},
            {"name": "source_migration_status", "passed": migration_pass},
        ]
    )
    if not audit_pass:
        blockers.append("independent evidence audit is not PASS")
    if not migration_pass:
        blockers.append("source migration audit is not PASS")

    execution_path = root / freeze["execution_freeze_path"]
    execution = load(execution_path) if execution_path.is_file() else None
    required_execution_bindings = {
        "durable_provider_bridge",
        "runtime_providers",
        "lane_runner",
        "launcher",
        "independent_auditor",
    }
    required_model_trees = {
        "framesamp_policy_checkpoint",
        "symbolic_policy_checkpoint",
        "memer_adapter",
        "qwen_base",
    }
    execution_bindings = execution.get("bindings", {}) if execution else {}
    model_trees = execution.get("model_trees", {}) if execution else {}
    execution_ready = bool(
        execution
        and execution.get("status") == "EXECUTION_FROZEN_BEFORE_OUTCOMES"
        and execution.get("launch_authorized") is True
        and execution.get("integrated_outcomes_before_execution_freeze") == 0
        and execution.get("historical_result_inputs_supplied_to_runner") == 0
        and execution.get("retry_replacement_backfill_authorized") is False
        and required_execution_bindings.issubset(execution_bindings)
        and required_model_trees.issubset(model_trees)
        and all(
            len(str(execution_bindings[name].get("sha256", ""))) == 64
            for name in required_execution_bindings
        )
        and all(
            len(str(model_trees[name].get("tree_sha256", ""))) == 64
            and Path(model_trees[name].get("path", "")).is_dir()
            for name in required_model_trees
        )
    )
    checks.append(
        {
            "name": "second_layer_execution_freeze",
            "passed": execution_ready,
            "path": freeze["execution_freeze_path"],
            "execution_binding_count": len(execution_bindings),
            "model_tree_count": len(model_trees),
        }
    )
    if not execution_ready:
        blockers.append(
            "concrete RoboMME provider bridge and second-layer execution freeze are missing"
        )

    result = {
        "schema_version": "rosclaw_memory.integrated_full16_readiness.v1",
        "status": "READY_TO_LAUNCH" if not blockers else "BLOCKED_PRE_EXECUTION",
        "launch_authorized": not blockers,
        "expected_branches": 2400,
        "checks": checks,
        "blockers": blockers,
        "projection": {
            "successes": 1283,
            "trials": 2400,
            "rate": 1283 / 2400,
            "status": "PROJECTION_ONLY"
        },
        "integrated_result": None,
        "organizer_submission_eligibility": "UNRESOLVED_SYSTEM_OR_PORTFOLIO_CATEGORY",
        "claim_boundary": "No Integrated Selective Full16 result exists unless this preflight passes before outcomes and all 2400 branches run once through the frozen common runner."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if blockers:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
