#!/usr/bin/env python3
"""Run the frozen PatternLock image behind machine-verifiable R3 input gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE_LAUNCHER = ROOT / "scripts/run_patternlock_gpu_container.py"
CHECKPOINT_VERIFIER = ROOT / "scripts/verify_checkpoint.py"
CHECKPOINT_MANIFEST = ROOT / "assets/checkpoints/patternlock_v1r1.manifest.json"
DEFAULT_IMAGE = "rosclaw-memory:0.1.0rc1-patternlock-gpu-r2"
EXPECTED_IMAGE_ID = (
    "sha256:9d20b7bfe87074fbd8126d4f934ae6028a55988c3de95cab14a2421100659500"
)
EXPECTED_CHECKPOINT_TREE = (
    "c2a1068196ff6bbb17fff28ec8a64db0164e0f57ac48a6253cd721d4eefd607f"
)
EXPECTED_BASE_LAUNCHER_SHA256 = (
    "322a4e6bbb096a6c10ffbe5338eb779df695a124e7d294a44fd5f0440baa7de9"
)
RECEIPT_NAME = "R3_HOST_LAUNCH_VERIFICATION.json"


def now() -> str:
    return datetime.now().astimezone().isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def inspect_image(image: str) -> dict[str, Any]:
    raw = subprocess.check_output(["docker", "image", "inspect", image], text=True)
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 1:
        raise RuntimeError("docker image inspect did not return exactly one image")
    return rows[0]


def verify_checkpoint(checkpoint: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rosclaw-r3-checkpoint-") as directory:
        receipt = Path(directory) / "checkpoint-verification.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(CHECKPOINT_VERIFIER),
                "--manifest",
                str(CHECKPOINT_MANIFEST),
                "--root",
                str(checkpoint),
                "--receipt",
                str(receipt),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
        )
        if not receipt.is_file():
            raise RuntimeError("checkpoint verifier did not write a receipt")
        result = json.loads(receipt.read_text(encoding="utf-8"))
        if completed.returncode != 0 or result.get("execution_authorized") is not True:
            raise RuntimeError(f"checkpoint verification failed: {result.get('errors')}")
        if result.get("canonical_content_set_sha256") != EXPECTED_CHECKPOINT_TREE:
            raise RuntimeError("checkpoint canonical content-set identity differs")
        return result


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

    started_at = now()
    checkpoint = args.checkpoint.resolve(strict=True)
    if not checkpoint.is_dir() or checkpoint.is_symlink():
        raise RuntimeError("checkpoint must be a real directory, not a symlink")
    if sha(BASE_LAUNCHER) != EXPECTED_BASE_LAUNCHER_SHA256:
        raise RuntimeError("frozen base launcher SHA-256 differs")

    image = inspect_image(args.image)
    image_id = image.get("Id")
    if image_id != EXPECTED_IMAGE_ID:
        raise RuntimeError(
            f"exact image content ID required: expected {EXPECTED_IMAGE_ID}, got {image_id}"
        )
    checkpoint_receipt = verify_checkpoint(checkpoint)

    command = [
        sys.executable,
        str(BASE_LAUNCHER),
        args.mode,
        "--image",
        args.image,
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(args.output),
        "--server-gpu",
        args.server_gpu,
        "--client-gpu",
        args.client_gpu,
        "--port",
        str(args.port),
    ]
    completed = subprocess.run(command, check=False)
    output = args.output.resolve()
    if not output.is_dir():
        raise RuntimeError("base launcher returned without creating the output directory")
    receipt = {
        "schema_version": "rosclaw_memory.patternlock_r3_host_launch_verification.v1",
        "status": (
            "PASS_INPUT_GATES_AND_CONTAINER_TERMINAL"
            if completed.returncode == 0
            else "INPUT_GATES_PASS_CONTAINER_FAILED_RETAIN_OUTPUT"
        ),
        "mode": args.mode,
        "started_at": started_at,
        "finished_at": now(),
        "container_exit_code": completed.returncode,
        "input_gates": {
            "exact_image_content_id": image_id,
            "exact_image_content_id_passed": image_id == EXPECTED_IMAGE_ID,
            "base_launcher_sha256": sha(BASE_LAUNCHER),
            "base_launcher_sha256_passed": True,
            "checkpoint_verification": checkpoint_receipt,
        },
        "external_clean_room_claimed_by_machine": False,
        "claim_boundary": (
            "Machine-verifiable input gate only. Different-host and operator "
            "properties require the separately sealed attestation."
        ),
    }
    atomic_json(output / RECEIPT_NAME, receipt)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
