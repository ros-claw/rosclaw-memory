#!/usr/bin/env python3
"""Launch one hardened, no-network PatternLock GPU container stage."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
from pathlib import Path


DEFAULT_IMAGE = "rosclaw-memory:0.1.0rc1-patternlock-gpu-r2"
CONTAINER_CHECKPOINT = Path(
    "/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/"
    "runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"
)
SERVER_PYTHON = (
    "/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/.venv/bin/python"
)


def require_empty_output(path: Path) -> Path:
    if path.is_symlink():
        raise RuntimeError(f"output must not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)
    path = path.resolve(strict=True)
    if any(path.iterdir()):
        raise RuntimeError(f"output must be empty: {path}")
    path.chmod(stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
    return path


def image_labels(image: str) -> dict[str, str]:
    output = subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{json .Config.Labels}}"],
        text=True,
    )
    return json.loads(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "full"))
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-gpu", default="0")
    parser.add_argument("--client-gpu", default="1")
    parser.add_argument("--port", type=int, default=8324)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve(strict=True)
    if not checkpoint.is_dir() or checkpoint.is_symlink():
        raise RuntimeError("checkpoint must be a real directory, not a symlink")
    output = require_empty_output(args.output)
    labels = image_labels(args.image)
    expected_labels = {
        "org.rosclaw.reproduction.level": "R2-same-host-rehearsal",
        "org.rosclaw.external-clean-room": "false",
        "org.rosclaw.cuda-base-content-digest": (
            "sha256:c40d1065da90274969f9faa7fe1a7fcd1c374d5783482eec09ee5b516746088f"
        ),
    }
    mismatches = {
        key: {"expected": expected, "observed": labels.get(key)}
        for key, expected in expected_labels.items()
        if labels.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"image labels fail closed: {mismatches}")

    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--network",
        "none",
        "--hostname",
        "rosclaw-repro",
        "--add-host",
        "rosclaw-repro:127.0.0.1",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--shm-size",
        "8g",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=16g,mode=1777",
        "--tmpfs",
        "/repro-control:rw,nosuid,nodev,size=64m,mode=0770,uid=65532,gid=65532",
        "--tmpfs",
        "/home/rosclaw-repro:rw,nosuid,nodev,size=8g,mode=0700,uid=65532,gid=65532",
        "--mount",
        f"type=bind,src={checkpoint},dst={CONTAINER_CHECKPOINT},readonly",
        "--mount",
        f"type=bind,src={output},dst=/repro-output",
        "--env",
        "NO_PROXY=127.0.0.1,localhost",
        "--env",
        "no_proxy=127.0.0.1,localhost",
    ]
    if args.mode == "preflight":
        command.extend(
            [
                "--entrypoint",
                SERVER_PYTHON,
                args.image,
                "/opt/rosclaw-repro/scripts/preflight_patternlock_gpu_repro.py",
                "--phase",
                "runtime",
                "--checkpoint",
                str(CONTAINER_CHECKPOINT),
                "--receipt",
                "/repro-output/R2_RUNTIME_PREFLIGHT.json",
            ]
        )
    elif args.mode == "smoke":
        command.extend(
            [
                "--entrypoint",
                SERVER_PYTHON,
                args.image,
                "/opt/rosclaw-repro/runtime/smoke_patternlock_gpu_stack.py",
                "--port",
                str(args.port),
                "--server-gpu",
                args.server_gpu,
                "--client-gpu",
                args.client_gpu,
            ]
        )
    else:
        command.extend(
            [
                args.image,
                "--port",
                str(args.port),
                "--server-gpu",
                args.server_gpu,
                "--client-gpu",
                args.client_gpu,
            ]
        )
    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
