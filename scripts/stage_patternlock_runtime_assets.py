#!/usr/bin/env python3
"""Stage exact non-checkpoint PatternLock runtime assets for a Docker build."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "assets/runtime/patternlock_v1.runtime_assets.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--paligemma-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if manifest.get("file_count") != 1 or len(files) != 1:
        raise RuntimeError("runtime asset manifest must declare exactly one file")
    item = files[0]
    if item.get("name") != "paligemma_tokenizer":
        raise RuntimeError("unexpected runtime asset identity")

    source = args.paligemma_tokenizer.resolve(strict=True)
    if not source.is_file() or source.is_symlink():
        raise RuntimeError("tokenizer source must be a real regular file")
    observed_size = source.stat().st_size
    observed_sha256 = sha256_file(source)
    if observed_size != item["size_bytes"] or observed_sha256 != item["sha256"]:
        raise RuntimeError(
            f"tokenizer identity mismatch: size={observed_size}, sha256={observed_sha256}"
        )

    output = args.output
    if output.is_symlink():
        raise RuntimeError("output must not be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    output = output.resolve(strict=True)
    if any(output.iterdir()):
        raise RuntimeError(f"output must be empty: {output}")
    target = output / item["staged_relative_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    target.chmod(0o444)
    if target.stat().st_size != item["size_bytes"] or sha256_file(target) != item["sha256"]:
        raise RuntimeError("staged tokenizer failed post-copy verification")

    receipt = {
        "schema_version": "rosclaw_memory.patternlock_runtime_asset_staging.v1",
        "status": "PASS",
        "recorded_at": datetime.now().astimezone().isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_path": str(source),
        "output_root": str(output),
        "file_count": 1,
        "total_bytes": observed_size,
        "files": [
            {
                "staged_relative_path": item["staged_relative_path"],
                "size_bytes": observed_size,
                "sha256": observed_sha256,
            }
        ],
        "historical_results_included": False,
        "network_required_at_execution": False,
    }
    atomic_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
