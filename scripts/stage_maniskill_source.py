#!/usr/bin/env python3
"""Stage the exact ManiSkill commit as a content-addressed Docker context."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any


EXPECTED_COMMIT = "07be6fbc66350ddca200abfb0a11b692f078f7fd"
EXPECTED_GIT_TREE = "bf14f4abfa735dbdb8c6c7ed3f3ece37a20d1b1e"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.STDOUT
    ).strip()


def inventory(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def stage(source: Path, output: Path) -> dict[str, Any]:
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"staging output already exists: {output}")
    if git_output(source, "rev-parse", "HEAD") != EXPECTED_COMMIT:
        raise ValueError("ManiSkill checkout HEAD differs from frozen commit")
    if git_output(source, "rev-parse", "HEAD^{tree}") != EXPECTED_GIT_TREE:
        raise ValueError("ManiSkill Git tree differs from frozen identity")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    archive = temporary.parent / f".{output.name}.{EXPECTED_COMMIT[:12]}.tar"
    try:
        subprocess.run(
            ["git", "-C", str(source), "archive", "--format=tar", "-o", str(archive), EXPECTED_COMMIT],
            check=True,
        )
        with tarfile.open(archive) as handle:
            base = temporary.resolve()
            for member in handle.getmembers():
                target = (temporary / member.name).resolve()
                if target != base and base not in target.parents:
                    raise ValueError(f"unsafe archive member: {member.name}")
                if member.issym() or member.islnk():
                    raise ValueError(f"links forbidden in staged source: {member.name}")
            handle.extractall(temporary)
        rows = inventory(temporary)
        receipt = {
            "schema_version": "rosclaw_memory.maniskill_source_staging_receipt.v1",
            "status": "PASS",
            "source_commit": EXPECTED_COMMIT,
            "source_git_tree": EXPECTED_GIT_TREE,
            "staged_file_count": len(rows),
            "staged_total_bytes": sum(row["size_bytes"] for row in rows),
            "staged_tree_sha256": canonical_sha256(rows),
            "untracked_checkout_files_included": False,
            "network_required_at_image_build": False,
        }
        os.replace(temporary, output)
        return receipt
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    finally:
        archive.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = stage(args.source, args.output)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
