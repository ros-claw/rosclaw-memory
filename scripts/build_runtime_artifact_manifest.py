#!/usr/bin/env python3
"""Content-address large R2 branch artifacts that intentionally stay outside Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "artifacts/repro/local_gpu_container_rehearsal_v1/branches"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/repro/local_gpu_container_rehearsal_v1/"
            "BRANCH_ARTIFACTS_MANIFEST.json"
        ),
    )
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")

    entries: list[dict[str, object]] = []
    kind_counts: Counter[str] = Counter()
    total_bytes = 0
    tree_digest = hashlib.sha256()

    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise SystemExit(f"symlink is forbidden: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        suffix = path.suffix.lower().lstrip(".") or "none"
        kind_counts[suffix] += 1
        total_bytes += size
        tree_digest.update(f"{digest}  {size}  {relative}\n".encode())
        entries.append(
            {
                "path": relative,
                "size_bytes": size,
                "sha256": digest,
            }
        )

    payload = {
        "schema_version": "rosclaw_memory.runtime_artifact_manifest.v1",
        "status": "PASS",
        "claim_boundary": (
            "Local R2 trace/video integrity receipt; it is not an external "
            "clean-room certificate."
        ),
        "root": args.root.as_posix(),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "kind_counts": dict(sorted(kind_counts.items())),
        "content_tree_sha256": tree_digest.hexdigest(),
        "files": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps({key: payload[key] for key in (
        "status", "file_count", "total_bytes", "kind_counts",
        "content_tree_sha256",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
