#!/usr/bin/env python3
"""Make only a verified checkpoint tree readable by a non-root container."""

from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path
from typing import Any

from verify_checkpoint import REPO_ROOT, verify_checkpoint


DEFAULT_MANIFEST = REPO_ROOT / "assets/checkpoints/patternlock_v1r1.manifest.json"


def expected_files(wrapper_path: Path) -> list[str]:
    wrapper = json.loads(wrapper_path.read_text(encoding="utf-8"))
    source = Path(str(wrapper["source_manifest"]))
    if not source.is_absolute():
        source = REPO_ROOT / source
    payload = json.loads(source.read_text(encoding="utf-8"))
    return [str(item["name"]) for item in payload["files"]]


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    manifest = args.manifest.resolve(strict=True)
    if not root.is_dir() or root.is_symlink():
        raise RuntimeError("checkpoint root must be a real directory")
    before = verify_checkpoint(manifest, root, hash_files=True)
    if not before["execution_authorized"]:
        raise RuntimeError("checkpoint content verification failed before permission change")

    names = expected_files(manifest)
    files = [root / name for name in names]
    directories = {root}
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"unsafe checkpoint file: {path}")
        parent = path.parent
        while parent != root:
            if not parent.is_dir() or parent.is_symlink():
                raise RuntimeError(f"unsafe checkpoint directory: {parent}")
            directories.add(parent)
            parent = parent.parent

    before_modes = {path.relative_to(root).as_posix(): mode(path) for path in files}
    before_mtimes = {path.relative_to(root).as_posix(): path.stat().st_mtime_ns for path in files}
    directory_before_modes = {
        "." if path == root else path.relative_to(root).as_posix(): mode(path)
        for path in directories
    }
    if args.apply:
        for path in sorted(directories):
            path.chmod(mode(path) | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        for path in files:
            path.chmod(
                (mode(path) | stat.S_IRGRP | stat.S_IROTH)
                & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            )

    after = verify_checkpoint(manifest, root, hash_files=True)
    after_modes = {path.relative_to(root).as_posix(): mode(path) for path in files}
    after_mtimes = {path.relative_to(root).as_posix(): path.stat().st_mtime_ns for path in files}
    directory_after_modes = {
        "." if path == root else path.relative_to(root).as_posix(): mode(path)
        for path in directories
    }
    checks = {
        "apply_explicitly_requested": args.apply,
        "content_verified_before": before["execution_authorized"],
        "content_verified_after": after["execution_authorized"],
        "all_19_files_other_readable": len(files) == 19
        and all(value & stat.S_IROTH for value in after_modes.values()),
        "all_19_files_non_executable": all(
            not value & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            for value in after_modes.values()
        ),
        "all_parent_directories_other_readable_and_searchable": all(
            value & stat.S_IROTH and value & stat.S_IXOTH
            for value in directory_after_modes.values()
        ),
        "file_mtimes_unchanged": before_mtimes == after_mtimes,
        "canonical_content_digest_unchanged": (
            before["canonical_content_set_sha256"]
            == after["canonical_content_set_sha256"]
        ),
        "legacy_content_digest_unchanged": (
            before["legacy_relpath_sha_root"] == after["legacy_relpath_sha_root"]
        ),
    }
    receipt: dict[str, Any] = {
        "schema_version": "rosclaw_memory.checkpoint_permission_normalization.v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checkpoint_root": str(root),
        "content_bytes_changed": False if all(checks.values()) else None,
        "checks": checks,
        "before_verification": before,
        "after_verification": after,
        "file_modes_before": {key: oct(value) for key, value in before_modes.items()},
        "file_modes_after": {key: oct(value) for key, value in after_modes.items()},
        "directory_modes_before": {
            key: oct(value) for key, value in directory_before_modes.items()
        },
        "directory_modes_after": {
            key: oct(value) for key, value in directory_after_modes.items()
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
