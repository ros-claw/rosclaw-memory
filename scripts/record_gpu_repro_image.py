#!/usr/bin/env python3
"""Record an immutable local GPU image identity and its frozen inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_inspect(image: str) -> dict[str, Any]:
    output = subprocess.check_output(["docker", "image", "inspect", image], text=True)
    rows = json.loads(output)
    if len(rows) != 1:
        raise RuntimeError(f"expected one image inspection row, observed {len(rows)}")
    return rows[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dockerfile",
        type=Path,
        default=REPO_ROOT / "repro/Dockerfile.gpu",
    )
    parser.add_argument(
        "--environment",
        type=Path,
        default=REPO_ROOT / "repro/manifests/patternlock_gpu_environment_v1.json",
    )
    parser.add_argument(
        "--checkpoint-manifest",
        type=Path,
        default=REPO_ROOT / "assets/checkpoints/patternlock_v1r1.manifest.json",
    )
    parser.add_argument(
        "--source-receipt",
        type=Path,
        default=REPO_ROOT / "artifacts/repro/gpu_source_staging_v1_3.json",
    )
    parser.add_argument(
        "--runtime-asset-manifest",
        type=Path,
        default=REPO_ROOT / "assets/runtime/patternlock_v1.runtime_assets.json",
    )
    parser.add_argument(
        "--runtime-asset-receipt",
        type=Path,
        default=REPO_ROOT / "artifacts/repro/runtime_asset_staging_v1.json",
    )
    parser.add_argument("--export-receipt", type=Path)
    args = parser.parse_args()

    inspected = read_inspect(args.image)
    labels = inspected.get("Config", {}).get("Labels") or {}
    environment_sha = sha256_file(args.environment)
    runtime_asset_manifest_sha = sha256_file(args.runtime_asset_manifest)
    expected = {
        "org.rosclaw.environment-manifest-sha256": environment_sha,
        "org.rosclaw.external-clean-room": "false",
        "org.rosclaw.reproduction.level": "R2-same-host-rehearsal",
        "org.rosclaw.runtime-asset-manifest-sha256": runtime_asset_manifest_sha,
    }
    checks = {
        key: labels.get(key) == value
        for key, value in expected.items()
    }
    source = json.loads(args.source_receipt.read_text(encoding="utf-8"))
    runtime_assets = json.loads(args.runtime_asset_receipt.read_text(encoding="utf-8"))
    source_tree_sha = source.get("staged_tree_sha256")
    checks["source_staging_pass"] = source.get("status") == "PASS"
    checks["source_tree_sha_matches_image_label"] = (
        bool(source_tree_sha)
        and labels.get("org.rosclaw.policy-source-tree-sha256") == source_tree_sha
    )
    checks["image_id_is_sha256"] = str(inspected.get("Id", "")).startswith("sha256:")
    checks["runtime_asset_staging_pass"] = (
        runtime_assets.get("status") == "PASS"
        and runtime_assets.get("manifest_sha256") == runtime_asset_manifest_sha
        and runtime_assets.get("file_count") == 1
        and runtime_assets.get("historical_results_included") is False
        and runtime_assets.get("network_required_at_execution") is False
    )
    repo_digests = inspected.get("RepoDigests") or []
    export = None
    if args.export_receipt is not None:
        export = json.loads(args.export_receipt.read_text(encoding="utf-8"))
        checks["image_export_pass"] = (
            export.get("status") == "PASS_LOCAL_EXPORT"
            and export.get("image_content_id") == inspected.get("Id")
            and str(export.get("archive_sha256", ""))
            and len(export.get("archive_sha256", "")) == 64
        )
    receipt = {
        "schema_version": "rosclaw_memory.gpu_repro_image.v1",
        "status": "PASS_LOCAL_R2_IMAGE" if all(checks.values()) else "FAIL",
        "recorded_at": datetime.now().astimezone().isoformat(),
        "image_reference": args.image,
        "image_content_id": inspected.get("Id"),
        "repo_digests": repo_digests,
        "registry_manifest_digest": repo_digests[0].rsplit("@", 1)[-1] if repo_digests else None,
        "external_transfer_identity_status": (
            "CONTENT_ADDRESSED_REGISTRY_DIGEST_AVAILABLE"
            if repo_digests
            else "CONTENT_ADDRESSED_OCI_ARCHIVE_AVAILABLE"
            if export is not None
            else "PENDING_OCI_ARCHIVE_SHA256_OR_REGISTRY_PUSH"
        ),
        "oci_archive_sha256": export.get("archive_sha256") if export else None,
        "oci_archive_size_bytes": export.get("archive_size_bytes") if export else None,
        "created": inspected.get("Created"),
        "architecture": inspected.get("Architecture"),
        "os": inspected.get("Os"),
        "size_bytes": inspected.get("Size"),
        "rootfs_layer_sha256": inspected.get("RootFS", {}).get("Layers", []),
        "labels": labels,
        "frozen_inputs": {
            "build_dockerfile": str(args.dockerfile),
            "dockerfile_sha256": sha256_file(args.dockerfile),
            "canonical_from_scratch_dockerfile_sha256": sha256_file(
                REPO_ROOT / "repro/Dockerfile.gpu"
            ),
            "environment_manifest_sha256": environment_sha,
            "checkpoint_manifest_sha256": sha256_file(args.checkpoint_manifest),
            "policy_source_staging_receipt_sha256": sha256_file(args.source_receipt),
            "policy_source_tree_sha256": source_tree_sha,
            "runtime_asset_manifest_sha256": runtime_asset_manifest_sha,
            "runtime_asset_staging_receipt_sha256": sha256_file(args.runtime_asset_receipt),
            "image_export_receipt_sha256": (
                sha256_file(args.export_receipt) if args.export_receipt is not None else None
            ),
            "hardened_host_launcher_sha256": sha256_file(
                REPO_ROOT / "scripts/run_patternlock_gpu_container.py"
            ),
        },
        "checks": checks,
        "external_clean_room_claimed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt["status"] == "PASS_LOCAL_R2_IMAGE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
