#!/usr/bin/env python3
"""Run one fail-fast, process-isolated shard of Integrated Full16 attempt 4."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "scripts"))

# Reuse only the already frozen scientific/provider construction.  The V1 main,
# schedule loop, output root, and execution-boundary verifier are never called.
import run_selective_authority_integrated_full16_lane_attempt4 as v1  # noqa: E402

from rosclaw_memory.integrations.robomme import (  # noqa: E402
    IntegratedBranchRequest,
    IntegratedFull16Runner,
)
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
    tree_sha256,
)

EXECUTION_FREEZE = RELEASE_ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT4.EXECUTION.FROZEN.json"
)
DEFAULT_OUTPUT = RELEASE_ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1_attempt4"
)
ALLOWED_SEEDS = (7, 42, 123)
EPISODES_PER_SHARD = 50
FD_HARD_STOP = 768
QWEN_BASE_ENV = "ROBOMME_QWEN3_VL_BASE_MODEL"


def resolve_binding(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else RELEASE_ROOT / value


def _load_and_verify_files() -> tuple[dict[str, Any], dict[str, Any], str]:
    protocol = json.loads(v1.PROTOCOL.read_text())
    protocol_freeze = json.loads(v1.PROTOCOL_FREEZE.read_text())
    execution_freeze = json.loads(EXECUTION_FREEZE.read_text())
    if not (
        protocol.get("protocol_id") == "selective_authority_integrated_full16_v1"
        and protocol.get("status") == "FROZEN_BEFORE_INTEGRATED_OUTCOMES"
        and protocol.get("dimensions", {}).get("expected_branches") == 2400
        and protocol_freeze.get("status") == "FROZEN_BEFORE_INTEGRATED_OUTCOMES"
        and protocol_freeze.get("launch_authorized") is False
        and execution_freeze.get("status")
        == "ATTEMPT4_EXECUTION_FROZEN_BEFORE_OUTCOMES"
        and execution_freeze.get("attempt") == 4
        and execution_freeze.get("launch_authorized") is True
        and execution_freeze.get("integrated_outcomes_before_execution_freeze") == 0
        and execution_freeze.get("historical_result_inputs_supplied_to_runner") == 0
        and execution_freeze.get("retry_replacement_backfill_authorized") is False
        and execution_freeze.get("process_isolation", {}).get("shard_size")
        == EPISODES_PER_SHARD
        and execution_freeze.get("process_isolation", {}).get(
            "terminal_error_fail_fast"
        )
        is True
        and execution_freeze.get("process_isolation", {}).get("fd_hard_stop")
        == FD_HARD_STOP
        and execution_freeze.get("offline_model_binding", {}).get(
            "environment_variable"
        )
        == QWEN_BASE_ENV
        and os.environ.get(QWEN_BASE_ENV)
        == execution_freeze.get("offline_model_binding", {}).get(
            "absolute_base_model_path"
        )
    ):
        raise ValueError("attempt-4 execution boundary is not launchable")
    for name, binding in protocol_freeze["bindings"].items():
        path = resolve_binding(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"scientific binding differs: {name}/{path}")
    for name, binding in execution_freeze["bindings"].items():
        path = resolve_binding(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"attempt-4 execution binding differs: {name}/{path}")
    parent_binding = execution_freeze.get("parent_execution_freeze", {})
    parent_path = resolve_binding(str(parent_binding.get("path", "")))
    if not (
        parent_path.is_file()
        and file_sha256(parent_path) == parent_binding.get("sha256")
    ):
        raise ValueError("parent execution freeze binding differs")
    parent = json.loads(parent_path.read_text())
    if not (
        parent.get("status") == "ATTEMPT3_EXECUTION_FROZEN_BEFORE_OUTCOMES"
        and parent.get("retry_replacement_backfill_authorized") is False
        and parent.get("model_trees") == execution_freeze.get("model_trees")
    ):
        raise ValueError("parent execution freeze contract differs")
    for name, binding in parent["bindings"].items():
        path = resolve_binding(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"parent execution binding differs: {name}/{path}")
    return protocol, execution_freeze, file_sha256(EXECUTION_FREEZE)


def verify_execution_boundary(
    *,
    verify_model_trees: bool,
    runtime_preflight: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, str]]:
    protocol, execution_freeze, execution_hash = _load_and_verify_files()
    verified: dict[str, str] = {}
    if verify_model_trees:
        for name, binding in execution_freeze["model_trees"].items():
            path = Path(binding["path"])
            actual = tree_sha256(path)
            if actual != binding["tree_sha256"]:
                raise ValueError(f"model tree differs: {name}/{path}")
            verified[name] = actual
    else:
        if runtime_preflight is None or not runtime_preflight.is_file():
            raise ValueError("runtime model preflight receipt is required")
        receipt = json.loads(runtime_preflight.read_text())
        if not (
            receipt.get("schema_version")
            == "rosclaw_memory.integrated_full16_attempt4_runtime_preflight.v1"
            and receipt.get("status") == "PASS_MODEL_TREES_BEFORE_FORMAL_OUTPUT"
            and receipt.get("execution_freeze_sha256") == execution_hash
            and receipt.get("formal_branches_consumed") == 0
            and receipt.get("scientific_outcomes_observed") == 0
        ):
            raise ValueError("runtime model preflight receipt is invalid")
        verified = dict(receipt.get("verified_model_trees", {}))
        expected = {
            name: binding["tree_sha256"]
            for name, binding in execution_freeze["model_trees"].items()
        }
        if verified != expected:
            raise ValueError("runtime model preflight tree identities differ")
    return protocol, execution_freeze, execution_hash, verified


def process_fd_snapshot() -> dict[str, Any]:
    fd_root = Path("/proc/self/fd")
    descriptors = list(fd_root.iterdir())
    nvidia_or_dri = 0
    targets: dict[str, int] = {}
    for descriptor in descriptors:
        try:
            target = os.readlink(descriptor)
        except OSError:
            continue
        if target.startswith("/dev/nvidia") or target.startswith("/dev/dri/"):
            nvidia_or_dri += 1
            targets[target] = targets.get(target, 0) + 1
    return {
        "open_file_descriptors": len(descriptors),
        "nvidia_or_dri_descriptors": nvidia_or_dri,
        "device_descriptor_counts": dict(sorted(targets.items())),
    }


def _guard_fd(snapshot: dict[str, Any], *, phase: str) -> None:
    observed = int(snapshot["open_file_descriptors"])
    if observed >= FD_HARD_STOP:
        raise RuntimeError(
            f"FD_HARD_STOP before schedule continuation: phase={phase} "
            f"observed={observed} threshold={FD_HARD_STOP}"
        )


def write_runtime_preflight(path: Path) -> dict[str, Any]:
    _, _, execution_hash, verified = verify_execution_boundary(
        verify_model_trees=True
    )
    receipt = {
        "schema_version": (
            "rosclaw_memory.integrated_full16_attempt4_runtime_preflight.v1"
        ),
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_MODEL_TREES_BEFORE_FORMAL_OUTPUT",
        "execution_freeze_sha256": execution_hash,
        "verified_model_trees": verified,
        "formal_branches_consumed": 0,
        "scientific_outcomes_observed": 0,
    }
    atomic_json(path, receipt)
    return receipt


def run_shard(
    *,
    output_root: Path,
    runtime_preflight: Path,
    policy_seed: int,
    task_id: str,
    framesamp_port: int,
    symbolic_port: int,
) -> dict[str, Any]:
    protocol, _, execution_hash, _ = verify_execution_boundary(
        verify_model_trees=False,
        runtime_preflight=runtime_preflight,
    )
    mapping = json.loads(v1.MAPPING.read_text())["mapping"]
    if policy_seed not in ALLOWED_SEEDS:
        raise ValueError(f"seed is outside the frozen schedule: {policy_seed}")
    if task_id not in mapping:
        raise ValueError(f"task is outside the frozen schedule: {task_id}")
    lane_result = output_root / "lane-results" / f"seed-{policy_seed}.json"
    branch_task = output_root / "branches" / task_id / f"seed-{policy_seed}"
    receipt_task = output_root / "receipts" / f"seed-{policy_seed}" / task_id
    shard_status = (
        output_root / "shard-status" / f"seed-{policy_seed}" / f"{task_id}.json"
    )
    if any(path.exists() for path in (lane_result, branch_task, receipt_task, shard_status)):
        raise ValueError("shard is already consumed; resume/retry is forbidden")

    initial_fd = process_fd_snapshot()
    _guard_fd(initial_fd, phase="before_provider_construction")
    executors = v1.build_executors(
        output_root=output_root,
        policy_seed=policy_seed,
        framesamp_port=framesamp_port,
        symbolic_port=symbolic_port,
        execution_binding_sha256=execution_hash,
    )
    system = IntegratedFull16Runner(
        registry_path=v1.REGISTRY,
        task_mapping_path=v1.MAPPING,
        executors=executors,
    )
    started = datetime.now().astimezone()
    maximum_fd = initial_fd
    completed = 0
    for episode in range(EPISODES_PER_SHARD):
        before = process_fd_snapshot()
        _guard_fd(before, phase=f"before:{task_id}:{episode}:{policy_seed}")
        session = f"{task_id}:{episode}:{policy_seed}"
        receipt = system.run_branch(
            IntegratedBranchRequest(
                task_id=task_id,
                episode=episode,
                rollout_seed=policy_seed,
                context_session_id=session,
                memory_session_id=session,
            )
        )
        row = v1.receipt_json(receipt)
        receipt_path = (
            output_root
            / "receipts"
            / f"seed-{policy_seed}"
            / task_id
            / f"episode-{episode:02d}.json"
        )
        atomic_json(receipt_path, row)
        completed += 1
        after = process_fd_snapshot()
        if int(after["open_file_descriptors"]) > int(
            maximum_fd["open_file_descriptors"]
        ):
            maximum_fd = after
        if receipt.technical_error is not None:
            failure = {
                "schema_version": (
                    "rosclaw_memory.integrated_full16_attempt4_shard_status.v1"
                ),
                "status": "FAIL_CLOSED_FIRST_TERMINAL_ERROR",
                "task_id": task_id,
                "policy_seed": policy_seed,
                "completed_receipts": completed,
                "terminal_error_branch_id": receipt.branch_id,
                "execution_freeze_sha256": execution_hash,
                "retry_replacement_or_backfill": 0,
                "scientific_metrics_computed": [],
                "fd_initial": initial_fd,
                "fd_maximum": maximum_fd,
                "fd_at_failure": after,
            }
            atomic_json(shard_status, failure)
            raise RuntimeError(
                f"first terminal technical error; shard stopped: {receipt.branch_id}"
            )
        _guard_fd(after, phase=f"after:{task_id}:{episode}:{policy_seed}")

    finished = datetime.now().astimezone()
    status = {
        "schema_version": (
            "rosclaw_memory.integrated_full16_attempt4_shard_status.v1"
        ),
        "status": "COMPLETE_ZERO_TECHNICAL_ERROR",
        "protocol_id": protocol["protocol_id"],
        "task_id": task_id,
        "policy_seed": policy_seed,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "expected_receipts": EPISODES_PER_SHARD,
        "completed_receipts": completed,
        "terminal_errors": 0,
        "execution_freeze_sha256": execution_hash,
        "retry_replacement_or_backfill": 0,
        "scientific_metrics_computed": [],
        "fd_hard_stop": FD_HARD_STOP,
        "fd_initial": initial_fd,
        "fd_maximum": maximum_fd,
        "fd_final": process_fd_snapshot(),
    }
    atomic_json(shard_status, status)
    return status


def finalize_lane(
    *, output_root: Path, runtime_preflight: Path, policy_seed: int
) -> Path:
    protocol, _, execution_hash, _ = verify_execution_boundary(
        verify_model_trees=False,
        runtime_preflight=runtime_preflight,
    )
    mapping = json.loads(v1.MAPPING.read_text())["mapping"]
    lane_result = output_root / "lane-results" / f"seed-{policy_seed}.json"
    if lane_result.exists():
        raise ValueError("lane result already exists; refinalization is forbidden")
    rows: list[dict[str, Any]] = []
    for task_id in sorted(mapping):
        shard_status = (
            output_root / "shard-status" / f"seed-{policy_seed}" / f"{task_id}.json"
        )
        if not shard_status.is_file():
            raise ValueError(f"missing shard status: {shard_status}")
        shard = json.loads(shard_status.read_text())
        if not (
            shard.get("status") == "COMPLETE_ZERO_TECHNICAL_ERROR"
            and shard.get("completed_receipts") == EPISODES_PER_SHARD
            and shard.get("terminal_errors") == 0
            and shard.get("execution_freeze_sha256") == execution_hash
        ):
            raise ValueError(f"shard is not complete and clean: {shard_status}")
        for episode in range(EPISODES_PER_SHARD):
            path = (
                output_root
                / "receipts"
                / f"seed-{policy_seed}"
                / task_id
                / f"episode-{episode:02d}.json"
            )
            if not path.is_file():
                raise ValueError(f"missing integrated receipt: {path}")
            row = json.loads(path.read_text())
            expected_id = f"{task_id}:{episode}:{policy_seed}"
            if not (
                row.get("branch_id") == expected_id
                and row.get("task_id") == task_id
                and row.get("episode") == episode
                and row.get("rollout_seed") == policy_seed
                and row.get("technical_error") is None
            ):
                raise ValueError(f"invalid lane receipt: {path}")
            rows.append(row)
    if len(rows) != 800 or len({row["branch_id"] for row in rows}) != 800:
        raise ValueError("lane coverage is not exactly 800 unique branches")
    result = {
        "schema_version": "rosclaw_memory.integrated_full16_lane_result.v2",
        "protocol_id": protocol["protocol_id"],
        "status": "COMPLETE",
        "policy_seed": policy_seed,
        "expected_branches": 800,
        "terminal_branches": 800,
        "successes": sum(int(row["success"]) for row in rows),
        "technical_errors": 0,
        "augment_count": sum(
            int(row["route"]["decision"] == "augment") for row in rows
        ),
        "bypass_count": sum(
            int(row["route"]["decision"] == "bypass") for row in rows
        ),
        "abstain_count": sum(
            int(row["route"]["decision"] == "abstain") for row in rows
        ),
        "execution_freeze_sha256": execution_hash,
        "retry_count": 0,
        "replacement_count": 0,
        "historical_result_inputs_supplied": 0,
        "process_shards": len(mapping),
    }
    atomic_json(lane_result, result)
    return lane_result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-seed", type=int)
    parser.add_argument("--task-id")
    parser.add_argument("--framesamp-port", type=int)
    parser.add_argument("--symbolic-port", type=int)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runtime-preflight", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--write-runtime-preflight", type=Path)
    parser.add_argument("--finalize-lane", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        if args.write_runtime_preflight is None:
            parser.error("--preflight-only requires --write-runtime-preflight")
        receipt = write_runtime_preflight(args.write_runtime_preflight.resolve())
        print(
            json.dumps(
                {
                    "status": receipt["status"],
                    "execution_freeze_sha256": receipt["execution_freeze_sha256"],
                    "verified_model_tree_count": len(receipt["verified_model_trees"]),
                    "scientific_outcomes_observed": 0,
                },
                indent=2,
            )
        )
        return 0
    if args.policy_seed is None or args.runtime_preflight is None:
        parser.error("execution requires --policy-seed and --runtime-preflight")
    if args.finalize_lane:
        path = finalize_lane(
            output_root=args.output_root.resolve(),
            runtime_preflight=args.runtime_preflight.resolve(),
            policy_seed=args.policy_seed,
        )
        print(json.dumps({"status": "LANE_COMPLETE", "path": str(path)}, indent=2))
        return 0
    if (
        args.task_id is None
        or args.framesamp_port is None
        or args.symbolic_port is None
    ):
        parser.error("shard execution requires task and both policy ports")
    status = run_shard(
        output_root=args.output_root.resolve(),
        runtime_preflight=args.runtime_preflight.resolve(),
        policy_seed=args.policy_seed,
        task_id=args.task_id,
        framesamp_port=args.framesamp_port,
        symbolic_port=args.symbolic_port,
    )
    print(
        json.dumps(
            {
                "status": status["status"],
                "task_id": status["task_id"],
                "policy_seed": status["policy_seed"],
                "completed_receipts": status["completed_receipts"],
                "terminal_errors": status["terminal_errors"],
                "fd_initial": status["fd_initial"]["open_file_descriptors"],
                "fd_maximum": status["fd_maximum"]["open_file_descriptors"],
                "fd_final": status["fd_final"]["open_file_descriptors"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
