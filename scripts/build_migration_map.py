#!/usr/bin/env python3
"""Prove which release files are exact copies of frozen experiment source."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workspace-root", type=Path, default=Path("/code/rosclaw/rosclaw_memory"))
    args = parser.parse_args()
    root = args.repo_root.resolve()
    frozen = root / "repro/frozen_source"
    entries = {}
    errors = []
    for release_path in sorted(path for path in frozen.rglob("*") if path.is_file()):
        relative = release_path.relative_to(frozen)
        original = args.workspace_root / relative
        if not original.is_file():
            errors.append(f"missing original: {relative.as_posix()}")
            continue
        original_sha = sha256(original)
        release_sha = sha256(release_path)
        if original_sha != release_sha:
            errors.append(f"copy differs: {relative.as_posix()}")
        entries[relative.as_posix()] = {
            "original_sha256": original_sha,
            "release_path": release_path.relative_to(root).as_posix(),
            "release_sha256": release_sha,
            "change_type": "copy_exact",
            "semantic_change": False,
        }
    for relative in (Path("configs/robomme/task_majority_v1_frozen.json"),):
        original = args.workspace_root / relative
        release_path = root / relative
        if not original.is_file() or not release_path.is_file():
            errors.append(f"missing explicit frozen copy: {relative.as_posix()}")
            continue
        original_sha = sha256(original)
        release_sha = sha256(release_path)
        if original_sha != release_sha:
            errors.append(f"explicit frozen copy differs: {relative.as_posix()}")
        entries[relative.as_posix()] = {
            "original_sha256": original_sha,
            "release_path": relative.as_posix(),
            "release_sha256": release_sha,
            "change_type": "copy_exact",
            "semantic_change": False,
        }
    entries["rosclaw/src/rosclaw/memory/policy/authority.py::product_api"] = {
        "original_sha256": entries["rosclaw/src/rosclaw/memory/policy/authority.py"]["original_sha256"],
        "release_path": "src/rosclaw_memory/authority/plane.py",
        "release_sha256": sha256(root / "src/rosclaw_memory/authority/plane.py"),
        "change_type": "semantic_refactor_not_experiment_identity",
        "semantic_change": True,
    }
    result = {
        "schema_version": "rosclaw_memory.migration_map.v1",
        "status": "PASS" if not errors else "FAIL",
        "exact_copy_entry_count": sum(
            entry["semantic_change"] is False for entry in entries.values()
        ),
        "errors": errors,
        "entries": entries,
        "claim_boundary": "Only copy_exact entries with semantic_change=false may be cited as the source that produced the frozen result.",
    }
    (root / "MIGRATION_MAP.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "entries": len(entries), "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
