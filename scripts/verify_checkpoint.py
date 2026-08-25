#!/usr/bin/env python3
"""Strictly verify the exact 19-file PatternLock V1R1 checkpoint tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WRAPPER = REPO_ROOT / "assets/checkpoints/patternlock_v1r1.manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def legacy_root_sha256(files: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for item in sorted(files, key=lambda row: str(row["name"])):
        digest.update(str(item["name"]).encode("utf-8"))
        digest.update(str(item["sha256"]).encode("utf-8"))
    return digest.hexdigest()


def resolve_repo_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def verify_checkpoint(wrapper_path: Path, root: Path, *, hash_files: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    wrapper_path = wrapper_path.resolve()
    root = root.resolve()
    wrapper = json.loads(wrapper_path.read_text(encoding="utf-8"))
    source_path = resolve_repo_path(str(wrapper["source_manifest"]))
    observed_source_sha = sha256_file(source_path)
    if observed_source_sha != wrapper["source_manifest_sha256"]:
        errors.append("source manifest SHA-256 mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    files = list(source.get("files", []))
    expected_names = {str(item["name"]) for item in files}
    if len(expected_names) != len(files):
        errors.append("source manifest contains duplicate file names")

    found_names: set[str] = set()
    unsafe_entries: list[str] = []
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                unsafe_entries.append(relative)
            elif path.is_file():
                found_names.add(relative)
    else:
        errors.append("checkpoint root is not a directory")

    missing = sorted(expected_names - found_names)
    extra = sorted(found_names - expected_names)
    if missing:
        errors.extend(f"missing: {name}" for name in missing)
    if extra:
        errors.extend(f"extra: {name}" for name in extra)
    if unsafe_entries:
        errors.extend(f"symlink forbidden: {name}" for name in unsafe_entries)

    hash_matches = 0
    size_matches = 0
    observed_files: list[dict[str, Any]] = []
    for item in files:
        name = str(item["name"])
        path = root / name
        if name not in found_names or path.is_symlink():
            continue
        size = path.stat().st_size
        if size == int(item["size_bytes"]):
            size_matches += 1
        else:
            errors.append(f"size mismatch: {name}")
        observed_sha = sha256_file(path) if hash_files else str(item["sha256"])
        if hash_files and observed_sha != item["sha256"]:
            errors.append(f"sha256 mismatch: {name}")
        else:
            hash_matches += 1
        observed_files.append(
            {"name": name, "size_bytes": size, "sha256": observed_sha}
        )

    canonical = canonical_sha256(files)
    legacy = legacy_root_sha256(files)
    expected_canonical = wrapper["canonical_content_set_sha256"]["value"]
    expected_legacy = wrapper["legacy_relpath_sha_root"]["value"]
    if canonical != expected_canonical or canonical != source.get("tree_sha256"):
        errors.append("canonical content-set SHA-256 mismatch")
    if legacy != expected_legacy:
        errors.append("legacy relative-path root SHA-256 mismatch")
    total_bytes = sum(int(item["size_bytes"]) for item in files)
    if total_bytes != int(wrapper["expected_total_bytes"]):
        errors.append("expected total byte count mismatch")
    if len(files) != int(wrapper["expected_file_count"]):
        errors.append("expected file count mismatch")

    result = {
        "schema_version": "rosclaw_memory.checkpoint_verification_receipt.v1",
        "status": "PASS" if not errors else "FAIL",
        "mode": "full_sha256" if hash_files else "metadata_only_unsafe_for_execution",
        "checkpoint_root": str(root),
        "wrapper_manifest": str(wrapper_path),
        "wrapper_manifest_sha256": sha256_file(wrapper_path),
        "source_manifest": str(source_path),
        "source_manifest_sha256": observed_source_sha,
        "files_expected": len(files),
        "files_found": len(found_names),
        "size_matches": size_matches,
        "hash_matches": hash_matches,
        "missing": missing,
        "extra": extra,
        "unsafe_entries": unsafe_entries,
        "expected_total_bytes": total_bytes,
        "canonical_content_set_sha256": canonical,
        "legacy_relpath_sha_root": legacy,
        "errors": errors,
        "execution_authorized": not errors and hash_files,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_WRAPPER)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    raw_root = args.root or Path(os.environ.get("ROSCLAW_PATTERNLOCK_CHECKPOINT", ""))
    if not str(raw_root):
        parser.error("--root or ROSCLAW_PATTERNLOCK_CHECKPOINT is required")
    result = verify_checkpoint(args.manifest, raw_root, hash_files=not args.metadata_only)
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if result["execution_authorized"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
