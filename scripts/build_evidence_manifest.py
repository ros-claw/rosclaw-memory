#!/usr/bin/env python3
"""Build content-addressed release and model manifests from immutable evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHECKPOINT_RELATIVE = Path(
    "robomme_policy_learning/runs/ckpts/mme_vla_suite/"
    "symbolic-grounded-subgoal/79999"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def git_sha(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def artifact_role(name: str) -> str:
    if "FAILURE" in name:
        return "terminal_failure_history"
    if "HYBRID" in name:
        return "negative_result"
    if "PRECOMMIT_FULL16" in name or "PORTFOLIO" in name or name.startswith("portfolio_"):
        return "formal_portfolio"
    if "VIDEO" in name or "ROBOMME_MEMORY_FINAL" in name:
        return "videounmask_evidence"
    if "VALIDATION" in name or name.endswith(".SEAL.json"):
        return "validation_or_seal"
    if "FROZEN" in name or name[0].islower():
        return "protocol_or_registry"
    return "patternlock_evidence"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workspace-root", type=Path, default=Path("/code/rosclaw/rosclaw_memory"))
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("/code/rosclaw_mme_vla_zero_ft") / CHECKPOINT_RELATIVE,
    )
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    evidence = repo / "release/evidence-v1"
    protocol = json.loads((evidence / "patternlock_official_test_selective_v1r1.json").read_text())
    freeze = json.loads((evidence / "patternlock_official_test_selective_v1r1.FROZEN.json").read_text())

    artifacts = []
    checksum_lines = []
    for path in sorted(evidence.glob("*")):
        if not path.is_file() or path.name in {"MANIFEST.json", "SHA256SUMS"}:
            continue
        digest = sha256(path)
        artifacts.append(
            {
                "file": path.name,
                "logical_source": (
                    f"configs/robomme/{path.name}"
                    if path.name[0].islower()
                    else f"reports/memory_research/{path.name}"
                ),
                "role": artifact_role(path.name),
                "size_bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
        checksum_lines.append(f"{digest}  {path.name}")

    checkpoint_files = []
    if args.checkpoint_root.is_dir():
        for path in sorted(item for item in args.checkpoint_root.rglob("*") if item.is_file()):
            checkpoint_files.append(
                {
                    "name": path.relative_to(args.checkpoint_root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    model_manifest = {
        "schema_version": "rosclaw_memory.model_manifest.v1",
        "asset_id": "patternlock_policy_checkpoint_79999",
        "source": "RoboMME MME-VLA policy-learning checkpoint; user-supplied asset",
        "revision": "symbolic-grounded-subgoal/79999",
        "redistribution": "not bundled; configure ROSCLAW_PATTERNLOCK_CHECKPOINT",
        "expected_file_count": 19,
        "files": checkpoint_files,
        "tree_sha256": canonical_sha256(checkpoint_files) if checkpoint_files else None,
    }
    (repo / "assets/model_manifest.json").write_text(
        json.dumps(model_manifest, ensure_ascii=False, indent=2) + "\n"
    )

    bindings = freeze["bindings"]
    compiler_bindings = {
        name: {"path": value["path"], "sha256": value["sha256"]}
        for name, value in bindings.items()
        if isinstance(value, dict)
        and str(value.get("path", "")).endswith((".py", ".sh"))
        and any(
            token in name
            for token in (
                "authority",
                "contract",
                "preflight",
                "runner",
                "validator",
                "launcher",
                "event_writer",
                "compiler",
                "branch_replay",
                "source_runtime",
            )
        )
    }
    environment_bindings = {
        name: {"path": value["path"], "sha256": value["sha256"]}
        for name, value in bindings.items()
        if isinstance(value, dict)
        and "sha256" in value
        and (
            name.startswith("policy_environment_source_")
            or name
            in {
                "patternlock_environment",
                "official_client",
                "official_env_runner",
                "official_client_utils",
                "official_subgoal_predictor",
                "policy_implementation",
                "robomme_policy_implementation",
                "policy_server",
            }
        )
    }
    versions = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": package_version("numpy"),
        "torch": package_version("torch"),
        "jax": package_version("jax"),
        "cuda_reported_by_torch_build": None,
    }
    try:
        import torch

        versions["cuda_reported_by_torch_build"] = torch.version.cuda
    except Exception:
        pass

    manifest = {
        "schema_version": "rosclaw_memory.evidence_manifest.v1",
        "status": "FROZEN_RELEASE_CANDIDATE",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "freeze_policy": "append-only; never replace original result bytes",
        "artifacts": artifacts,
        "bindings": {
            "patternlock_protocol_sha256": protocol.get("protocol_sha256")
            or json.loads((evidence / "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json").read_text())["protocol_sha256"],
            "schedule_sha256": canonical_sha256(protocol["schedule"]),
            "rollout_seeds": sorted(
                {int(row["rollout_seed"]) for row in protocol["schedule"]}
            ),
            "compiler_source_tree_sha256": canonical_sha256(compiler_bindings),
            "compiler_bindings": compiler_bindings,
            "environment_source_tree_sha256": canonical_sha256(environment_bindings),
            "environment_bindings": environment_bindings,
            "checkpoint_manifest": "assets/model_manifest.json",
            "checkpoint_tree_sha256": model_manifest["tree_sha256"],
            "checkpoint_file_count": len(checkpoint_files),
        },
        "repositories": {
            "experiment_workspace_rosclaw": git_sha(args.workspace_root / "rosclaw"),
            "experiment_robomme": git_sha(args.workspace_root / "robomme_benchmark"),
            "experiment_policy_learning": git_sha(Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")),
            "release_repository_base": git_sha(repo),
            "robomme_official_main_observed_2026_08_24": "d57969fd30f8e8318fb67c389a848b3776724470",
        },
        "environment": versions,
        "disclosures": [
            "Release worktree is an untagged rc1 until clean-room reproduction passes.",
            "The experiment policy-learning worktree was dirty; exact bound source hashes override commit identity.",
            "The bundled evidence is local public official-test evidence, not organizer-heldout or leaderboard evidence.",
            "V1 terminal preflight failure and the adapter-only V1R1 correction are retained.",
        ],
    }
    (evidence / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (evidence / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n")
    print(json.dumps({
        "status": "PASS" if len(checkpoint_files) == 19 else "PARTIAL",
        "artifact_count": len(artifacts),
        "checkpoint_file_count": len(checkpoint_files),
        "checkpoint_tree_sha256": model_manifest["tree_sha256"],
        "manifest": str(evidence / "MANIFEST.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
