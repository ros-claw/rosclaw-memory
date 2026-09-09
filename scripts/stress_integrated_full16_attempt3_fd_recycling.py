#!/usr/bin/env python3
"""Outcome-free RoboMME environment-creation stress for attempt-3 recycling."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parent
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
POLICY_EXAMPLES = POLICY_REPO / "examples/robomme"
sys.path[:0] = [
    str(ROOT / "src"),
    str(POLICY_EXAMPLES),
    str(POLICY_REPO / "packages/openpi-client/src"),
    str(WORKSPACE_ROOT / "scripts/memory_research"),
]

from rosclaw_memory.integrations.robomme.runtime_providers import atomic_json  # noqa: E402
from run_selective_authority_integrated_full16_shard_v2 import (  # noqa: E402
    FD_HARD_STOP,
    process_fd_snapshot,
)

DEFAULT_OUTPUT = ROOT / "artifacts/smoke/integrated_full16_attempt3_fd_stress_v1"
DEFAULT_TOTAL = 120
DEFAULT_SHARD_SIZE = 40


def run_worker(
    *,
    task_id: str,
    dataset: str,
    episode_offset: int,
    count: int,
    workspace: Path,
    result_path: Path,
) -> int:
    from env_runner import EnvRunner

    started = datetime.now().astimezone()
    initial = process_fd_snapshot()
    maximum = initial
    completed = 0
    error: dict[str, str] | None = None
    workspace.mkdir(parents=True, exist_ok=False)
    for index in range(count):
        runner = EnvRunner(
            task_id,
            workspace / f"episode-{episode_offset + index:03d}" / "videos",
            max_steps=1,
            dataset=dataset,
        )
        try:
            episode = (episode_offset + index) % runner.num_episodes
            runner.make_env(episode)
            runner.get_init_obs()
            completed += 1
        except BaseException as caught:
            error = {"type": type(caught).__name__, "message": str(caught)}
            break
        finally:
            runner.close_env()
        snapshot = process_fd_snapshot()
        if int(snapshot["open_file_descriptors"]) > int(
            maximum["open_file_descriptors"]
        ):
            maximum = snapshot
        if int(snapshot["open_file_descriptors"]) >= FD_HARD_STOP:
            error = {
                "type": "FDHardStop",
                "message": (
                    f"observed {snapshot['open_file_descriptors']} descriptors at "
                    f"threshold {FD_HARD_STOP}"
                ),
            }
            break
    finished = datetime.now().astimezone()
    final = process_fd_snapshot()
    result = {
        "schema_version": "rosclaw_memory.attempt3_fd_stress_worker.v1",
        "status": "PASS" if completed == count and error is None else "FAIL",
        "task_id": task_id,
        "dataset": dataset,
        "episode_offset": episode_offset,
        "requested_environment_creations": count,
        "completed_environment_creations": completed,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "fd_hard_stop": FD_HARD_STOP,
        "fd_initial": initial,
        "fd_maximum": maximum,
        "fd_final": final,
        "technical_error": error,
        "policy_model_loaded": False,
        "policy_actions_executed": 0,
        "terminal_outcomes_observed": 0,
        "scientific_metrics_computed": [],
    }
    atomic_json(result_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 2


def run_supervisor(
    *,
    output_root: Path,
    task_id: str,
    dataset: str,
    total: int,
    shard_size: int,
    gpu: int,
    python: Path,
) -> dict[str, Any]:
    if output_root.exists():
        raise ValueError("FD stress output already exists; overwrite is forbidden")
    if total <= 100 or shard_size <= 0 or total % shard_size != 0:
        raise ValueError("stress requires total > 100 and exact positive shards")
    output_root.mkdir(parents=True, exist_ok=False)
    parent_initial = process_fd_snapshot()
    worker_results: list[dict[str, Any]] = []
    script = Path(__file__).resolve()
    for shard_index, offset in enumerate(range(0, total, shard_size)):
        result_path = output_root / f"worker-{shard_index:02d}.json"
        log_path = output_root / f"worker-{shard_index:02d}.log"
        workspace = output_root / f"worker-{shard_index:02d}-workspace"
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        command = [
            str(python),
            str(script),
            "--worker",
            "--task-id",
            task_id,
            "--dataset",
            dataset,
            "--episode-offset",
            str(offset),
            "--count",
            str(shard_size),
            "--workspace",
            str(workspace),
            "--result",
            str(result_path),
        ]
        with log_path.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                command,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if not result_path.is_file():
            raise RuntimeError(
                f"stress worker produced no result: shard={shard_index} "
                f"exit={completed.returncode}"
            )
        result = json.loads(result_path.read_text())
        worker_results.append(result)
        if completed.returncode != 0 or result.get("status") != "PASS":
            break
    parent_final = process_fd_snapshot()
    completed_creations = sum(
        int(row.get("completed_environment_creations", 0)) for row in worker_results
    )
    maximum_worker_fd = max(
        (
            int(row.get("fd_maximum", {}).get("open_file_descriptors", FD_HARD_STOP))
            for row in worker_results
        ),
        default=FD_HARD_STOP,
    )
    passed = (
        len(worker_results) == total // shard_size
        and completed_creations == total
        and all(row.get("status") == "PASS" for row in worker_results)
        and maximum_worker_fd < FD_HARD_STOP
        and int(parent_final["open_file_descriptors"])
        <= int(parent_initial["open_file_descriptors"]) + 4
    )
    result = {
        "schema_version": "rosclaw_memory.attempt3_fd_recycling_stress.v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_FD_RECYCLING_STRESS" if passed else "FAIL_FD_RECYCLING_STRESS",
        "task_id": task_id,
        "dataset": dataset,
        "requested_environment_creations": total,
        "completed_environment_creations": completed_creations,
        "process_shard_size": shard_size,
        "expected_process_shards": total // shard_size,
        "completed_process_shards": len(worker_results),
        "fd_hard_stop": FD_HARD_STOP,
        "maximum_worker_fd": maximum_worker_fd,
        "parent_fd_initial": parent_initial,
        "parent_fd_final": parent_final,
        "workers": [
            {
                "status": row.get("status"),
                "episode_offset": row.get("episode_offset"),
                "completed_environment_creations": row.get(
                    "completed_environment_creations"
                ),
                "fd_initial": row.get("fd_initial"),
                "fd_maximum": row.get("fd_maximum"),
                "fd_final": row.get("fd_final"),
                "technical_error": row.get("technical_error"),
            }
            for row in worker_results
        ],
        "policy_models_loaded": 0,
        "policy_actions_executed": 0,
        "terminal_outcomes_observed": 0,
        "scientific_metrics_computed": [],
        "claim_boundary": (
            "Non-formal train-split environment lifecycle stress only. It tests "
            "descriptor containment across fresh simulator processes and does not "
            "execute a policy or observe benchmark outcomes."
        ),
    }
    atomic_json(output_root / "FD_RECYCLING_STRESS_RESULT.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--task-id", default="BinFill")
    parser.add_argument("--dataset", default="train")
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument(
        "--python", type=Path, default=Path("/data/conda/robomme/bin/python")
    )
    args = parser.parse_args()
    if args.worker:
        if args.workspace is None or args.result is None:
            parser.error("worker requires --workspace and --result")
        return run_worker(
            task_id=args.task_id,
            dataset=args.dataset,
            episode_offset=args.episode_offset,
            count=args.count,
            workspace=args.workspace.resolve(),
            result_path=args.result.resolve(),
        )
    result = run_supervisor(
        output_root=args.output_root.resolve(),
        task_id=args.task_id,
        dataset=args.dataset,
        total=args.total,
        shard_size=args.shard_size,
        gpu=args.gpu,
        python=args.python,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS_FD_RECYCLING_STRESS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
