#!/usr/bin/env python3
"""Qualify the prospective Attempt-5 three-lane model topology without episodes."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
    tree_sha256,
)

POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
POLICY_EXAMPLES = POLICY_REPO / "examples/robomme"
CLIENT_PYTHON = Path("/data/conda/robomme/bin/python")
FRAMESAMP_CHECKPOINT = Path(
    "runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999"
)
SYMBOLIC_CHECKPOINT = Path(
    "runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"
)
QWEN_BASE = Path(
    "/data/liruhao/starVLA/playground/Pretrained_model/Qwen3-VL-4B-Instruct"
)
MEMER_ADAPTER = POLICY_REPO / (
    "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
)
ATTEMPT4_FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT4.EXECUTION.FROZEN.json"
)
ATTEMPT4_FAILURE = ROOT / (
    "artifacts/evidence/"
    "integrated_full16_attempt4_seed123_policy_boot_oom_terminal_failure_v1.json"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/smoke/integrated_full16_attempt5_three_lane_capacity_v1"
)
ATTEMPT5_FORMAL_OUTPUT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1_attempt5"
)
ATTEMPT5_FORMAL_LOG = ROOT / (
    "artifacts/logs/selective_authority_integrated_full16_v1_attempt5"
)
MINIMUM_FREE_MIB = 14000


@dataclass(frozen=True)
class ServerSpec:
    seed: int
    label: str
    port: int
    gpu: int
    checkpoint: Path


SERVER_SPECS = (
    ServerSpec(7, "framesamp", 8707, 0, FRAMESAMP_CHECKPOINT),
    ServerSpec(42, "framesamp", 8742, 1, FRAMESAMP_CHECKPOINT),
    ServerSpec(123, "framesamp", 8723, 2, FRAMESAMP_CHECKPOINT),
    ServerSpec(7, "symbolic", 8807, 3, SYMBOLIC_CHECKPOINT),
    ServerSpec(42, "symbolic", 8842, 3, SYMBOLIC_CHECKPOINT),
    ServerSpec(123, "symbolic", 8823, 3, SYMBOLIC_CHECKPOINT),
)
CLIENT_GPUS = {7: 1, 42: 2, 123: 0}

CLIENT_PROBE = r'''
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, os.environ["ROBOMME_POLICY_EXAMPLES"])
from subgoal_prediction.qwenvl.api_memer_local import Qwen3VLModelMemER

model = Qwen3VLModelMemER(adapter_path=os.environ["ROBOMME_MEMER_ADAPTER"])
ready = pathlib.Path(os.environ["ROSCLAW_CAPACITY_READY"])
payload = {
    "status": "READY_MEMER_ENGINE_HELD_FOR_CAPACITY_PROBE",
    "seed": int(os.environ["ROSCLAW_CAPACITY_SEED"]),
    "visible_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
    "engine_type": type(model.engine).__name__,
}
ready.write_text(json.dumps(payload, sort_keys=True) + "\n")
time.sleep(300)
'''


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _wait_for_port(process: subprocess.Popen[Any], port: int, timeout: int = 240) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _port_open(port):
            return
        status = process.poll()
        if status is not None:
            raise RuntimeError(
                f"policy process {process.pid} exited with {status} before port {port}"
            )
        time.sleep(1)
    raise TimeoutError(f"policy port did not become ready: {port}")


def _wait_for_ready(
    process: subprocess.Popen[Any], ready: Path, timeout: int = 240
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ready.is_file():
            value = json.loads(ready.read_text())
            if value.get("status") != "READY_MEMER_ENGINE_HELD_FOR_CAPACITY_PROBE":
                raise ValueError(f"invalid client readiness record: {ready}")
            return value
        status = process.poll()
        if status is not None:
            raise RuntimeError(
                f"MemER capacity process {process.pid} exited with {status}"
            )
        time.sleep(1)
    raise TimeoutError(f"MemER capacity process did not become ready: {process.pid}")


def _gpu_rows() -> list[dict[str, int]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.total,memory.used,memory.free,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=True)
    rows: list[dict[str, int]] = []
    for line in completed.stdout.splitlines():
        index, total, used, free, temperature = (
            int(value.strip()) for value in line.split(",")
        )
        rows.append(
            {
                "index": index,
                "total_mib": total,
                "used_mib": used,
                "free_mib": free,
                "temperature_c": temperature,
            }
        )
    return rows


def _start_server(spec: ServerSpec, output: Path) -> tuple[subprocess.Popen[Any], Any]:
    log_path = output / f"server-{spec.label}-seed-{spec.seed}.log"
    log_handle = log_path.open("wb")
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(spec.gpu),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.30",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    command = [
        "uv",
        "run",
        "scripts/serve_policy.py",
        f"--seed={spec.seed}",
        f"--port={spec.port}",
        "policy:checkpoint",
        f"--policy.dir={spec.checkpoint}",
        "--policy.config=mme_vla_suite",
    ]
    process = subprocess.Popen(
        command,
        cwd=POLICY_REPO,
        env=environment,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log_handle


def _start_client(
    seed: int, gpu: int, output: Path
) -> tuple[subprocess.Popen[Any], Any, Path]:
    log_path = output / f"client-memer-seed-{seed}.log"
    ready_path = output / f"client-memer-seed-{seed}.ready.json"
    log_handle = log_path.open("wb")
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "ROBOMME_QWEN3_VL_BASE_MODEL": str(QWEN_BASE),
            "ROBOMME_MEMER_ADAPTER": str(MEMER_ADAPTER),
            "ROBOMME_POLICY_EXAMPLES": str(POLICY_EXAMPLES),
            "ROSCLAW_CAPACITY_READY": str(ready_path),
            "ROSCLAW_CAPACITY_SEED": str(seed),
        }
    )
    process = subprocess.Popen(
        [str(CLIENT_PYTHON), "-c", CLIENT_PROBE],
        cwd=ROOT,
        env=environment,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log_handle, ready_path


def _terminate_process_group(process: subprocess.Popen[Any]) -> dict[str, Any]:
    state: dict[str, Any] = {
        "pid": process.pid,
        "session_and_process_group_leader": True,
        "sigterm_sent_to_process_group": False,
        "sigkill_required": False,
        "return_code": process.poll(),
    }
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            state["sigterm_sent_to_process_group"] = True
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            state["sigkill_required"] = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=20)
    state["return_code"] = process.poll()
    state["process_group_alive_after_cleanup"] = _process_group_alive(process.pid)
    return state


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _assert_frozen_models() -> dict[str, str]:
    freeze = json.loads(ATTEMPT4_FREEZE.read_text())
    expected = freeze["model_trees"]
    actual = {
        "framesamp_policy_checkpoint": tree_sha256(
            POLICY_REPO / FRAMESAMP_CHECKPOINT
        ),
        "symbolic_policy_checkpoint": tree_sha256(
            POLICY_REPO / SYMBOLIC_CHECKPOINT
        ),
        "memer_adapter": tree_sha256(MEMER_ADAPTER),
        "qwen_base": tree_sha256(QWEN_BASE),
    }
    for name, digest in actual.items():
        if digest != expected[name]["tree_sha256"]:
            raise ValueError(f"frozen model tree differs: {name}")
    return actual


def qualify(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"capacity output already exists: {output}")
    if ATTEMPT5_FORMAL_OUTPUT.exists() or ATTEMPT5_FORMAL_LOG.exists():
        raise FileExistsError("Attempt-5 formal root already exists")
    occupied = [spec.port for spec in SERVER_SPECS if _port_open(spec.port)]
    if occupied:
        raise RuntimeError(f"prospective formal ports are occupied: {occupied}")
    output.mkdir(parents=True)
    model_trees = _assert_frozen_models()
    baseline = _gpu_rows()
    processes: list[subprocess.Popen[Any]] = []
    handles: list[Any] = []
    server_rows: list[dict[str, Any]] = []
    client_rows: list[dict[str, Any]] = []
    failure: str | None = None
    peak: list[dict[str, int]] = []
    cleanup_rows: list[dict[str, Any]] = []
    try:
        for spec in SERVER_SPECS:
            process, handle = _start_server(spec, output)
            processes.append(process)
            handles.append(handle)
            _wait_for_port(process, spec.port)
            server_rows.append(
                {
                    "seed": spec.seed,
                    "label": spec.label,
                    "port": spec.port,
                    "gpu": spec.gpu,
                    "pid": process.pid,
                    "process_group": process.pid,
                    "ready": True,
                }
            )
        client_processes: list[tuple[int, int, subprocess.Popen[Any], Path]] = []
        for seed, gpu in CLIENT_GPUS.items():
            process, handle, ready = _start_client(seed, gpu, output)
            processes.append(process)
            handles.append(handle)
            client_processes.append((seed, gpu, process, ready))
        for seed, gpu, process, ready in client_processes:
            readiness = _wait_for_ready(process, ready)
            client_rows.append(
                {
                    "seed": seed,
                    "gpu": gpu,
                    "pid": process.pid,
                    "process_group": process.pid,
                    "ready": True,
                    "engine_type": readiness["engine_type"],
                }
            )
        time.sleep(5)
        peak = _gpu_rows()
        if any(row["free_mib"] < MINIMUM_FREE_MIB for row in peak):
            raise RuntimeError(
                "capacity headroom gate failed: "
                f"minimum free MiB is {min(row['free_mib'] for row in peak)}"
            )
        if not all(process.poll() is None for process in processes):
            raise RuntimeError("a qualified model process exited before peak capture")
    except Exception as error:  # noqa: BLE001 - receipt must preserve any gate failure
        failure = f"{type(error).__name__}: {error}"
    finally:
        for process in reversed(processes):
            cleanup_rows.append(_terminate_process_group(process))
        for handle in handles:
            handle.close()
    ports_free = {str(spec.port): not _port_open(spec.port) for spec in SERVER_SPECS}
    logs = {
        path.name: file_sha256(path)
        for path in sorted(output.glob("*.log"))
        if path.is_file()
    }
    clean = (
        failure is None
        and len(server_rows) == 6
        and len(client_rows) == 3
        and len(peak) == 4
        and all(ports_free.values())
        and all(not row["process_group_alive_after_cleanup"] for row in cleanup_rows)
    )
    return {
        "schema_version": "rosclaw_memory.integrated_full16_attempt5_capacity.v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": (
            "PASS_THREE_LANE_MODEL_CAPACITY_AND_PROCESS_GROUP_CLEANUP"
            if clean
            else "FAIL_ATTEMPT5_CAPACITY_QUALIFICATION"
        ),
        "claim_boundary": "Outcome-blind infrastructure qualification only. Six frozen policy servers and three frozen MemER engines were held concurrently; no simulator episode or formal branch was run.",
        "formal_branches_consumed": 0,
        "scientific_outcomes_read_or_computed": 0,
        "formal_output_or_log_root_created": False,
        "retry_replacement_or_backfill": 0,
        "gpu_topology": {
            "servers": server_rows,
            "clients": client_rows,
            "minimum_required_free_mib_after_all_nine_models": MINIMUM_FREE_MIB,
            "baseline": baseline,
            "all_models_held_peak": peak,
        },
        "process_lifecycle": {
            "strategy": "one new POSIX session/process group per launched model",
            "cleanup": cleanup_rows,
            "ports_free_after_cleanup": ports_free,
        },
        "model_tree_sha256": model_trees,
        "parent_bindings": {
            "attempt4_execution_freeze": {
                "path": str(ATTEMPT4_FREEZE),
                "sha256": file_sha256(ATTEMPT4_FREEZE),
            },
            "attempt4_terminal_failure": {
                "path": str(ATTEMPT4_FAILURE),
                "sha256": file_sha256(ATTEMPT4_FAILURE),
            },
        },
        "logs": logs,
        "failure": failure,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    receipt = qualify(args.output.resolve())
    receipt_path = args.output.resolve() / "CAPACITY_QUALIFICATION.json"
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if receipt["status"].startswith("PASS_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
