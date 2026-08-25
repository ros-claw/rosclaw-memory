#!/usr/bin/env python3
"""Create a small, outcome-free GPU build context from frozen source bindings."""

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


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENVIRONMENT = REPO_ROOT / "repro/manifests/patternlock_gpu_environment_v1.json"
DEFAULT_FREEZE = REPO_ROOT / "release/evidence-v1/patternlock_official_test_selective_v1r1.FROZEN.json"
POLICY_PREFIX = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
FORBIDDEN_COMPONENTS = {"runs", "reports", "wandb", "__pycache__", ".pytest_cache"}
FORBIDDEN_NAME_TOKENS = ("RESULT", "VALIDATION", "FAILURE_TAXONOMY", "SUCCESS_MATRIX")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.STDOUT
    ).strip()


def extract_git_archive(repo: Path, revision: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination.parent / f".{destination.name}.{revision[:12]}.tar"
    subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", "-o", str(archive), revision],
        check=True,
    )
    try:
        with tarfile.open(archive) as handle:
            base = destination.resolve()
            for member in handle.getmembers():
                target = (destination / member.name).resolve()
                if target != base and base not in target.parents:
                    raise ValueError(f"unsafe git archive member: {member.name}")
            handle.extractall(destination)
    finally:
        archive.unlink(missing_ok=True)


def source_bindings(freeze: dict[str, Any], policy_root: Path) -> list[tuple[str, Path, str]]:
    values: dict[str, tuple[str, Path, str]] = {}
    original_prefix = str(POLICY_PREFIX) + "/"
    for name, binding in freeze["bindings"].items():
        raw = str(binding.get("path", ""))
        if not raw.startswith(original_prefix):
            continue
        relative = Path(raw.removeprefix(original_prefix))
        if relative.parts[:2] == ("runs", "ckpts"):
            continue
        source = policy_root / relative
        entry = (name, relative, str(binding["sha256"]))
        prior = values.get(relative.as_posix())
        if prior and prior[2] != entry[2]:
            raise ValueError(f"conflicting frozen hashes for {relative}")
        values[relative.as_posix()] = entry
    return [values[key] for key in sorted(values)]


def inventory(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        rows.append(
            {"path": relative, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    return rows


def stage(
    *, policy_root: Path, freeze_path: Path, environment_path: Path, output: Path
) -> dict[str, Any]:
    policy_root = policy_root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"staging output already exists: {output}")
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    policy_commit = environment["repositories"]["policy_learning"]["commit"]
    robomme_commit = environment["repositories"]["robomme_used_by_client"]["commit"]
    if git_output(policy_root, "rev-parse", "HEAD") != policy_commit:
        raise ValueError("policy-learning HEAD differs from frozen commit")
    robomme_root = policy_root / "third_party/robomme_benchmark"
    if git_output(robomme_root, "rev-parse", "HEAD") != robomme_commit:
        raise ValueError("RoboMME submodule HEAD differs from frozen client commit")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        extract_git_archive(policy_root, policy_commit, temporary)
        staged_robomme = temporary / "third_party/robomme_benchmark"
        if staged_robomme.exists() and any(staged_robomme.iterdir()):
            raise ValueError("main archive unexpectedly contains populated RoboMME submodule")
        staged_robomme.mkdir(parents=True, exist_ok=True)
        extract_git_archive(robomme_root, robomme_commit, staged_robomme)

        bindings = source_bindings(freeze, policy_root)
        for name, relative, expected_sha in bindings:
            source = policy_root / relative
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"frozen source missing or unsafe: {name}/{relative}")
            if sha256_file(source) != expected_sha:
                raise ValueError(f"frozen source hash mismatch: {name}/{relative}")
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

        for path in temporary.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"symlink forbidden in staged context: {path.relative_to(temporary)}")
            relative = path.relative_to(temporary)
            if path.is_file() and (
                FORBIDDEN_COMPONENTS.intersection(relative.parts)
                or (
                    path.suffix.lower() in {".json", ".jsonl", ".csv", ".parquet"}
                    and any(token in path.name.upper() for token in FORBIDDEN_NAME_TOKENS)
                )
            ):
                raise ValueError(f"historical/runtime artifact forbidden in source context: {relative}")

        identity_checks = {
            "Dockerfile": environment["container"]["upstream_policy_dockerfile_sha256"],
            "pyproject.toml": environment["repositories"]["policy_learning"]["pyproject_sha256"],
            "uv.lock": environment["repositories"]["policy_learning"]["uv_lock_sha256"],
            "third_party/robomme_benchmark/pyproject.toml": environment["repositories"]
            ["robomme_used_by_client"]["pyproject_sha256"],
            "third_party/robomme_benchmark/uv.lock": environment["repositories"]
            ["robomme_used_by_client"]["uv_lock_sha256"],
        }
        for relative, expected_sha in identity_checks.items():
            if sha256_file(temporary / relative) != expected_sha:
                raise ValueError(f"build input differs: {relative}")

        rows = inventory(temporary)
        receipt = {
            "schema_version": "rosclaw_memory.gpu_source_staging_receipt.v1",
            "status": "PASS",
            "policy_commit": policy_commit,
            "robomme_commit": robomme_commit,
            "freeze_sha256": sha256_file(freeze_path),
            "environment_manifest_sha256": sha256_file(environment_path),
            "verified_frozen_policy_binding_count": len(bindings),
            "staged_file_count": len(rows),
            "staged_total_bytes": sum(row["size_bytes"] for row in rows),
            "staged_tree_sha256": canonical_sha256(rows),
            "historical_results_included": False,
            "checkpoint_included": False,
            "development_workspace_runtime_mount_required": False,
        }
        os.replace(temporary, output)
        return receipt
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-worktree",
        type=Path,
        default=Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning"),
    )
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--environment", type=Path, default=DEFAULT_ENVIRONMENT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = stage(
        policy_root=args.policy_worktree,
        freeze_path=args.freeze.resolve(),
        environment_path=args.environment.resolve(),
        output=args.output,
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
