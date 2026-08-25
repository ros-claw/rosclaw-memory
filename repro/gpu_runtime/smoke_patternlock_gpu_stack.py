#!/usr/bin/env python3
"""One non-public TRAIN-split smoke of the frozen GPU execution stack."""

from __future__ import annotations

import argparse
import json
import math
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
SERVER_PYTHON = POLICY_ROOT / ".venv/bin/python"
CLIENT_PYTHON = Path("/opt/robomme-client/bin/python")
OUTPUT_ROOT = Path("/repro-output")
CHECKPOINT = "runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"
SMOKE_SEED = 20260825


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def wait_for_port(port: int, process: subprocess.Popen[Any], timeout: float = 300.0) -> None:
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


def run_client(port: int, receipt_path: Path) -> int:
    import numpy as np

    examples = POLICY_ROOT / "examples/robomme"
    sys.path.insert(0, str(examples))
    from env_runner import EnvRunner  # type: ignore[import-not-found]
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    from utils import pack_buffer  # type: ignore[import-not-found]

    runner = EnvRunner("PatternLock", OUTPUT_ROOT / "videos", max_steps=4, dataset="train")
    try:
        runner.make_env(0)
        initial = runner.get_init_obs()
        client = MMEVLAWebsocketClientPolicy("127.0.0.1", port)
        reset = client.reset()
        reset_deadline = time.monotonic() + 60.0
        while not reset.get("reset_finished", False):
            if time.monotonic() >= reset_deadline:
                raise TimeoutError("policy reset did not finish within 60 seconds")
            time.sleep(0.1)
            reset = client.reset()

        add_buffer = client.add_buffer(
            pack_buffer(initial["images"], initial["states"], len(initial["images"]) - 1)
        )
        if not add_buffer.get("add_buffer_finished", False):
            raise RuntimeError(f"policy add_buffer did not finish: {add_buffer}")

        subgoal = runner.grounded_subgoal_oracle
        element = {
            "observation/image": initial["images"][-1],
            "observation/wrist_image": initial["wrist_images"][-1],
            "observation/state": initial["states"][-1],
            "prompt": initial["task_goal"],
            "simple_subgoal": subgoal,
            "grounded_subgoal": subgoal,
        }
        response = client.infer(element)
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[1] < 8:
            raise RuntimeError(f"unexpected action tensor shape: {actions.shape}")
        if not np.isfinite(actions).all():
            raise RuntimeError("policy returned a non-finite action")
        observation, stopped, status = runner.step(actions[0])
        image, wrist_image, state = observation
        if image is None or wrist_image is None or state is None:
            raise RuntimeError("simulator step did not return a complete observation")

        receipt = {
            "schema_version": "rosclaw_memory.patternlock_gpu_nonpublic_smoke.v1",
            "status": "PASS",
            "finished_at": now(),
            "benchmark_task": "PatternLock",
            "dataset": "train",
            "episode": 0,
            "public_test_episode_executed": False,
            "policy_seed": SMOKE_SEED,
            "checkpoint": CHECKPOINT,
            "server_metadata_keys": sorted(client.get_server_metadata()),
            "initial_history_length": len(initial["images"]),
            "action_shape": list(actions.shape),
            "first_action_finite": all(math.isfinite(float(value)) for value in actions[0]),
            "post_step_image_shape": list(image.shape),
            "post_step_wrist_image_shape": list(wrist_image.shape),
            "post_step_state_shape": list(state.shape),
            "post_step_stopped": bool(stopped),
            "post_step_status": status,
            "scope": "infrastructure_only_no_scientific_score",
        }
        atomic_json(receipt_path, receipt)
        return 0
    finally:
        runner.close_env()


def run_orchestrator(port: int, server_gpu: str, client_gpu: str) -> int:
    if not OUTPUT_ROOT.is_dir() or any(OUTPUT_ROOT.iterdir()):
        raise RuntimeError("/repro-output must exist and be empty before non-public smoke")
    Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp/runtime-rosclaw")).mkdir(
        mode=0o700, parents=True, exist_ok=True
    )
    attempt_path = OUTPUT_ROOT / "NONPUBLIC_SMOKE_ATTEMPT.json"
    receipt_path = OUTPUT_ROOT / "NONPUBLIC_SMOKE_RESULT.json"
    attempt = {
        "schema_version": "rosclaw_memory.patternlock_gpu_nonpublic_smoke_attempt.v1",
        "status": "RUNNING",
        "started_at": now(),
        "dataset": "train",
        "episode": 0,
        "public_test_episode_executed": False,
        "retry_count": 0,
    }
    atomic_json(attempt_path, attempt)
    server: subprocess.Popen[Any] | None = None
    try:
        server_environment = os.environ.copy()
        server_environment.update(
            {
                "CUDA_VISIBLE_DEVICES": server_gpu,
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.45",
            }
        )
        with (OUTPUT_ROOT / "nonpublic_smoke_server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [
                    str(SERVER_PYTHON),
                    "scripts/serve_policy.py",
                    f"--seed={SMOKE_SEED}",
                    f"--port={port}",
                    "policy:checkpoint",
                    f"--policy.dir={CHECKPOINT}",
                    "--policy.config=mme_vla_suite",
                ],
                cwd=POLICY_ROOT,
                env=server_environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            wait_for_port(port, server)
            client_environment = os.environ.copy()
            client_environment.update(
                {
                    "CUDA_VISIBLE_DEVICES": client_gpu,
                    "NO_PROXY": "127.0.0.1,localhost",
                    "no_proxy": "127.0.0.1,localhost",
                }
            )
            with (OUTPUT_ROOT / "nonpublic_smoke_client.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    [str(CLIENT_PYTHON), __file__, "--client", "--port", str(port), "--receipt", str(receipt_path)],
                    cwd=POLICY_ROOT,
                    env=client_environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        attempt.update({"status": "TERMINAL_PASS", "finished_at": now(), "result": str(receipt_path)})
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", action="store_true")
    parser.add_argument("--port", type=int, default=8324)
    parser.add_argument("--server-gpu", default="0")
    parser.add_argument("--client-gpu", default="1")
    parser.add_argument("--receipt", type=Path, default=OUTPUT_ROOT / "NONPUBLIC_SMOKE_RESULT.json")
    args = parser.parse_args()
    if args.client:
        return run_client(args.port, args.receipt)
    return run_orchestrator(args.port, args.server_gpu, args.client_gpu)


if __name__ == "__main__":
    raise SystemExit(main())
