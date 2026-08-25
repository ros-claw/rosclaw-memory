#!/usr/bin/env python3
"""Export the accepted R2 image and record a portable content identity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    archive = args.archive.resolve()
    receipt_path = args.receipt.resolve()
    if archive.exists() or archive.with_suffix(archive.suffix + ".partial").exists():
        raise RuntimeError(f"refusing to overwrite archive or partial: {archive}")
    if receipt_path.exists():
        raise RuntimeError(f"refusing to overwrite receipt: {receipt_path}")
    archive.parent.mkdir(parents=True, exist_ok=True)

    inspected = json.loads(
        subprocess.check_output(["docker", "image", "inspect", args.image], text=True)
    )[0]
    image_id = inspected.get("Id")
    labels = inspected.get("Config", {}).get("Labels") or {}
    if labels.get("org.rosclaw.external-clean-room") != "false":
        raise RuntimeError("image claim boundary label is missing or incorrect")
    if labels.get("org.rosclaw.reproduction.level") != "R2-same-host-rehearsal":
        raise RuntimeError("image reproduction-level label is missing or incorrect")

    partial = archive.with_suffix(archive.suffix + ".partial")
    subprocess.run(
        ["docker", "save", "--output", str(partial), args.image],
        check=True,
    )
    archive_sha256 = sha256_file(partial)
    archive_size = partial.stat().st_size
    os.replace(partial, archive)
    if sha256_file(archive) != archive_sha256:
        raise RuntimeError("archive SHA-256 changed after atomic promotion")

    receipt = {
        "schema_version": "rosclaw_memory.gpu_repro_image_export.v1",
        "status": "PASS_LOCAL_EXPORT",
        "recorded_at": datetime.now().astimezone().isoformat(),
        "image_reference": args.image,
        "image_content_id": image_id,
        "image_size_bytes": inspected.get("Size"),
        "archive": str(archive),
        "archive_size_bytes": archive_size,
        "archive_sha256": archive_sha256,
        "environment_manifest_sha256": labels.get(
            "org.rosclaw.environment-manifest-sha256"
        ),
        "runtime_asset_manifest_sha256": labels.get(
            "org.rosclaw.runtime-asset-manifest-sha256"
        ),
        "policy_source_tree_sha256": labels.get(
            "org.rosclaw.policy-source-tree-sha256"
        ),
        "external_clean_room_claimed": False,
        "claim_boundary": (
            "This is a same-host export receipt. External status requires loading and "
            "executing it on a different clean host under the R3 protocol."
        ),
    }
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
