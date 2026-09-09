#!/usr/bin/env python3
"""Qualify two fresh, network-denied MemER boots before attempt 4."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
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
MEMER_API = POLICY_EXAMPLES / "subgoal_prediction/qwenvl/api_memer_local.py"
BASE_MODEL = Path(
    "/data/liruhao/starVLA/playground/Pretrained_model/Qwen3-VL-4B-Instruct"
)
ADAPTER = POLICY_REPO / (
    "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
)
ATTEMPT3_FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/smoke/integrated_full16_attempt4_offline_task_boundary_v2"
)

PROBE = r'''
import ipaddress
import json
import os
import socket
import sys

_real_getaddrinfo = socket.getaddrinfo
_real_connect = socket.socket.connect

def _is_loopback(value):
    if value in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False

def _guarded_getaddrinfo(host, *args, **kwargs):
    if _is_loopback(str(host)):
        return _real_getaddrinfo(host, *args, **kwargs)
    raise RuntimeError(f"OUTBOUND_DNS_FORBIDDEN:{host}")

def _guarded_connect(sock, address):
    if isinstance(address, str):
        return _real_connect(sock, address)
    host = str(address[0])
    if _is_loopback(host):
        return _real_connect(sock, address)
    raise RuntimeError(f"OUTBOUND_CONNECT_FORBIDDEN:{host}")

socket.getaddrinfo = _guarded_getaddrinfo
socket.socket.connect = _guarded_connect

sys.path.insert(0, os.environ["ROBOMME_POLICY_EXAMPLES"])
from subgoal_prediction.qwenvl.api_memer_local import Qwen3VLModelMemER

model = Qwen3VLModelMemER(adapter_path=os.environ["ROBOMME_MEMER_ADAPTER"])
print(json.dumps({
    "status": "PASS_FRESH_LOCAL_MEMER_BOOT",
    "label": os.environ["ROSCLAW_BOOT_LABEL"],
    "base_model": os.environ["ROBOMME_QWEN3_VL_BASE_MODEL"],
    "adapter": os.environ["ROBOMME_MEMER_ADAPTER"],
    "engine_type": type(model.engine).__name__,
}, sort_keys=True))
'''


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _network_syscall_violations(paths: list[Path]) -> list[str]:
    violations: list[str] = []
    network_destination = re.compile(r"(?:connect|sendto)\(.*(?:AF_INET|AF_INET6)")
    for path in paths:
        for line in path.read_text(errors="replace").splitlines():
            if network_destination.search(line):
                violations.append(f"{path.name}:{line}")
    return violations


def _run_probe(label: str, output: Path, gpu: str) -> dict[str, Any]:
    prefix = output / f"{label}.strace"
    stdout_path = output / f"{label}.stdout.log"
    stderr_path = output / f"{label}.stderr.log"
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "ROBOMME_QWEN3_VL_BASE_MODEL": str(BASE_MODEL),
            "ROBOMME_MEMER_ADAPTER": str(ADAPTER),
            "ROBOMME_POLICY_EXAMPLES": str(POLICY_EXAMPLES),
            "ROSCLAW_BOOT_LABEL": label,
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    started = time.monotonic()
    completed = subprocess.run(
        [
            "strace",
            "-ff",
            "-e",
            "trace=network",
            "-s",
            "256",
            "-o",
            str(prefix),
            sys.executable,
            "-c",
            PROBE,
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    stdout_path.write_text(completed.stdout)
    stderr_path.write_text(completed.stderr)
    traces = sorted(output.glob(f"{prefix.name}*"))
    violations = _network_syscall_violations(traces)
    passed = (
        completed.returncode == 0
        and "PASS_FRESH_LOCAL_MEMER_BOOT" in completed.stdout
        and "OUTBOUND_" not in completed.stderr
        and not violations
    )
    return {
        "label": label,
        "status": "PASS" if passed else "FAIL",
        "return_code": completed.returncode,
        "duration_seconds": round(time.monotonic() - started, 3),
        "stdout": {"path": str(stdout_path), "sha256": file_sha256(stdout_path)},
        "stderr": {"path": str(stderr_path), "sha256": file_sha256(stderr_path)},
        "strace_files": [
            {"path": str(path), "sha256": file_sha256(path)} for path in traces
        ],
        "network_syscall_violations": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"qualification output already exists: {output}")
    output.mkdir(parents=True)

    freeze = _load(ATTEMPT3_FREEZE)
    expected = freeze["model_trees"]
    identities = {
        "qwen_base": tree_sha256(BASE_MODEL),
        "memer_adapter": tree_sha256(ADAPTER),
    }
    if identities != {
        "qwen_base": expected["qwen_base"]["tree_sha256"],
        "memer_adapter": expected["memer_adapter"]["tree_sha256"],
    }:
        raise ValueError("attempt-4 offline boot model trees differ from attempt 3")

    probes = [
        _run_probe("fresh_binfill_boot", output, args.gpu),
        _run_probe("fresh_buttonunmask_boot", output, args.gpu),
    ]
    passed = all(probe["status"] == "PASS" for probe in probes)
    receipt = {
        "schema_version": "rosclaw_memory.integrated_full16_attempt4_offline_boot.v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": (
            "PASS_TWO_FRESH_NETWORK_DENIED_MEMER_BOOTS"
            if passed
            else "FAIL_OFFLINE_BOOT_QUALIFICATION"
        ),
        "scientific_outcomes_observed": 0,
        "formal_branches_consumed": 0,
        "base_model": {
            "path": str(BASE_MODEL),
            "tree_sha256": identities["qwen_base"],
        },
        "memer_adapter": {
            "path": str(ADAPTER),
            "tree_sha256": identities["memer_adapter"],
        },
        "memer_api": {"path": str(MEMER_API), "sha256": file_sha256(MEMER_API)},
        "attempt3_execution_freeze": {
            "path": str(ATTEMPT3_FREEZE),
            "sha256": file_sha256(ATTEMPT3_FREEZE),
        },
        "network_policy": {
            "python_socket_guard": "deny every non-loopback DNS lookup and connect",
            "proxy": "loopback rejection endpoint",
            "strace_assertion": "zero AF_INET/AF_INET6 connect or sendto syscalls",
        },
        "fresh_processes": probes,
        "task_transition_simulated": ["BinFill", "ButtonUnmask"],
        "retry_or_replacement": False,
    }
    receipt_path = output / "OFFLINE_BOOT_QUALIFICATION.json"
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
