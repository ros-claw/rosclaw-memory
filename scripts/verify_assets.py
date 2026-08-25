#!/usr/bin/env python3
"""Verify every required PatternLock checkpoint file against the release manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("assets/model_manifest.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    checkpoint = args.checkpoint or Path(os.environ.get("ROSCLAW_PATTERNLOCK_CHECKPOINT", ""))
    errors: list[str] = []
    if not str(checkpoint) or not checkpoint.is_dir():
        errors.append("checkpoint directory missing; set ROSCLAW_PATTERNLOCK_CHECKPOINT")
    else:
        for item in manifest["files"]:
            path = checkpoint / item["name"]
            if not path.is_file():
                errors.append(f"missing: {item['name']}")
                continue
            if path.stat().st_size != item["size_bytes"]:
                errors.append(f"size mismatch: {item['name']}")
            elif not args.metadata_only and sha256(path) != item["sha256"]:
                errors.append(f"sha256 mismatch: {item['name']}")
    print(json.dumps({
        "status": "PASS" if not errors else "FAIL",
        "mode": "metadata_only" if args.metadata_only else "full_sha256",
        "expected_files": manifest["expected_file_count"],
        "errors": errors,
    }, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
