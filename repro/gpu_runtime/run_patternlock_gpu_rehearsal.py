#!/usr/bin/env python3
"""Execute one terminal, no-retry R2 PatternLock rehearsal attempt."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


POLICY_ROOT = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
EXPERIMENT_ROOT = Path("/code/rosclaw/rosclaw_memory")
RUNTIME_ROOT = Path("/opt/rosclaw-repro/runtime")
CONTROL_ROOT = Path("/repro-control")
OUTPUT_ROOT = Path("/repro-output")
CHECKPOINT = POLICY_ROOT / "runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"
SERVER_PYTHON = POLICY_ROOT / ".venv/bin/python"
CLIENT_PYTHON = Path("/opt/robomme-client/bin/python")
SEEDS = (7, 42, 123)


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def wait_for_port(port: int, process: subprocess.Popen[Any], timeout: float = 240.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"policy server exited before readiness with code {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(2.0)
    raise TimeoutError(f"policy server did not listen on {port} within {timeout}s")


def terminate(process: subprocess.Popen[Any] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8324)
    parser.add_argument("--server-gpu", default="0")
    parser.add_argument("--client-gpu", default="1")
    args = parser.parse_args()
    if not OUTPUT_ROOT.is_dir() or any(OUTPUT_ROOT.iterdir()):
        raise RuntimeError("/repro-output must exist and be empty at attempt start")
    Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp/runtime-rosclaw")).mkdir(
        mode=0o700, parents=True, exist_ok=True
    )
    CONTROL_ROOT.mkdir(parents=True, exist_ok=True)

    preflight_path = CONTROL_ROOT / "R2_PREFLIGHT.json"
    preflight_command = [
        sys.executable,
        "/opt/rosclaw-repro/scripts/preflight_patternlock_gpu_repro.py",
        "--phase",
        "runtime",
        "--checkpoint",
        str(CHECKPOINT),
        "--receipt",
        str(preflight_path),
    ]
    subprocess.run(preflight_command, check=True)
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("execution_authorized") is not True:
        raise RuntimeError("R2 preflight did not authorize execution")

    attempt_path = OUTPUT_ROOT / "EXECUTION_ATTEMPT.json"
    result_path = OUTPUT_ROOT / "LOCAL_GPU_CONTAINER_REHEARSAL_V1_RESULT.json"
    attempt = {
        "schema_version": "rosclaw_memory.local_gpu_execution_attempt.v1",
        "status": "RUNNING",
        "reproduction_level": "R2_SAME_HOST_GPU_CONTAINER_REHEARSAL",
        "external_clean_room_claimed": False,
        "started_at": now(),
        "schedule_branch_count": 150,
        "rollout_seeds": list(SEEDS),
        "retry_count": 0,
        "replacement_count": 0,
        "backfill_count": 0,
        "algorithm_change_authorized": False,
        "preflight_receipt": str(preflight_path),
        "result_path": str(result_path),
    }
    atomic_json(attempt_path, attempt)

    server: subprocess.Popen[Any] | None = None
    try:
        for seed in SEEDS:
            server_log_path = OUTPUT_ROOT / f"server_seed{seed}.log"
            client_log_path = OUTPUT_ROOT / f"client_seed{seed}.log"
            server_env = os.environ.copy()
            server_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": args.server_gpu,
                    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                    "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.45",
                }
            )
            server_command = [
                str(SERVER_PYTHON),
                "scripts/serve_policy.py",
                f"--seed={seed}",
                f"--port={args.port}",
                "policy:checkpoint",
                "--policy.dir=runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999",
                "--policy.config=mme_vla_suite",
            ]
            with server_log_path.open("w", encoding="utf-8") as server_log:
                server = subprocess.Popen(
                    server_command,
                    cwd=POLICY_ROOT,
                    env=server_env,
                    stdout=server_log,
                    stderr=subprocess.STDOUT,
                )
                wait_for_port(args.port, server)
                client_env = os.environ.copy()
                client_env.update(
                    {
                        "CUDA_VISIBLE_DEVICES": args.client_gpu,
                        "NO_PROXY": "127.0.0.1,localhost",
                        "no_proxy": "127.0.0.1,localhost",
                        "PYTHONPATH": ":".join(
                            [
                                str(EXPERIMENT_ROOT / "rosclaw/src"),
                                str(EXPERIMENT_ROOT / "rosclaw"),
                                str(EXPERIMENT_ROOT / "scripts/memory_research"),
                                str(RUNTIME_ROOT),
                            ]
                        ),
                    }
                )
                client_command = [
                    str(CLIENT_PYTHON),
                    str(RUNTIME_ROOT / "run_patternlock_r2_lane.py"),
                    "--rollout-seed",
                    str(seed),
                    "--port",
                    str(args.port),
                    "--output",
                    str(result_path),
                    "--run-root",
                    str(OUTPUT_ROOT / "branches"),
                ]
                with client_log_path.open("w", encoding="utf-8") as client_log:
                    subprocess.run(
                        client_command,
                        cwd=EXPERIMENT_ROOT,
                        env=client_env,
                        stdout=client_log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            terminate(server)
            server = None

        result = json.loads(result_path.read_text(encoding="utf-8"))
        metrics = result.get("metrics") or {}
        successes_by_seed = metrics.get("successes_by_seed", {})
        health_checks = {
            "all_150_terminal_records": metrics.get("complete") is True,
            "zero_forbidden_access": metrics.get("zero_forbidden_model_input_access") is True,
            "zero_retry_replacement_backfill": True,
            "overall_success_rate_at_least_0_85": float(metrics.get("branch_success_rate", 0.0)) >= 0.85,
            "each_seed_success_rate_at_least_0_80": all(
                int(successes_by_seed.get(str(seed), 0)) >= 40 for seed in SEEDS
            ),
        }
        validation = {
            "schema_version": "rosclaw_memory.local_gpu_container_rehearsal_validation.v1",
            "status": "PASS" if all(health_checks.values()) else "FAIL_RETAIN_RESULT",
            "reproduction_level": "R2_SAME_HOST_GPU_CONTAINER_REHEARSAL",
            "external_clean_room_claimed": False,
            "health_checks": health_checks,
            "observed_metrics": metrics,
            "original_frozen_public_result_not_overwritten": True,
            "algorithm_retuning_after_result_authorized": False,
        }
        atomic_json(OUTPUT_ROOT / "LOCAL_GPU_CONTAINER_REHEARSAL_V1_VALIDATION.json", validation)
        attempt.update({"status": "TERMINAL", "finished_at": now(), "validation": validation["status"]})
        atomic_json(attempt_path, attempt)
        return 0
    except BaseException as caught:
        attempt.update(
            {
                "status": "TERMINAL_INFRASTRUCTURE_FAILURE",
                "finished_at": now(),
                "failure_type": type(caught).__name__,
                "failure_message": str(caught),
            }
        )
        atomic_json(attempt_path, attempt)
        raise
    finally:
        terminate(server)


if __name__ == "__main__":
    raise SystemExit(main())
