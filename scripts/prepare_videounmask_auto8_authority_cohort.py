#!/usr/bin/env python3
"""Create a deterministic workspace-unseen VideoUnmask qualification cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
PROTOCOL_ID = "videounmask_auto8_authority_qualification_v1"
SOURCE_SPLIT = "blind_v8_auto8_authority"
DEFAULT_METADATA = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/metadata"
    / "record_dataset_VideoUnmask_metadata.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/COHORT.json"
)
SEED_MIN = 2_000_000_000
SEED_SPAN = 100_000_000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def seed_values(value: Any) -> list[int]:
    found: list[int] = []
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).lower()
            if (
                normalized == "seed" or normalized.endswith("_seed")
            ) and type(item) in {int, float}:
                integer = int(item)
                if float(item) == float(integer):
                    found.append(integer)
            found.extend(seed_values(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(seed_values(item))
    return found


def seed_inventory(
    scan_roots: tuple[Path, ...], excluded: set[Path]
) -> tuple[set[int], list[dict[str, Any]]]:
    seeds: set[int] = set()
    receipts: list[dict[str, Any]] = []
    for root in scan_roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if (
                not path.is_file()
                or path.resolve() in excluded
                or path.suffix not in {".json", ".jsonl"}
            ):
                continue
            local: list[int] = []
            try:
                if path.suffix == ".jsonl":
                    for line in path.read_text(errors="strict").splitlines():
                        if line.strip():
                            local.extend(seed_values(json.loads(line)))
                else:
                    local.extend(seed_values(json.loads(path.read_text())))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if local:
                seeds.update(local)
                receipts.append(
                    {
                        "path": str(path.resolve()),
                        "sha256": file_sha256(path),
                        "seed_value_count": len(local),
                    }
                )
    return seeds, receipts


def derive_rows(forbidden: set[int], count: int) -> list[dict[str, Any]]:
    selected: set[int] = set()
    rows: list[dict[str, Any]] = []
    for ordinal in range(count):
        nonce = 0
        while True:
            material = f"{PROTOCOL_ID}|hard-source|{ordinal}|{nonce}".encode()
            raw = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
            seed = SEED_MIN + raw % SEED_SPAN
            seed += (2 - seed) % 3
            if seed not in forbidden and seed not in selected:
                break
            nonce += 1
        selected.add(seed)
        rows.append(
            {
                "task": "VideoUnmask",
                "episode": ordinal,
                "seed": seed,
                "difficulty": "hard",
                "source_split": SOURCE_SPLIT,
                "cohort_role": "prospective_authority_qualification",
                "selection_ordinal": ordinal,
                "derivation_nonce": nonce,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    metadata_path = args.metadata.resolve()
    output_path = args.output.resolve()
    if args.count < 20:
        raise ValueError("authority qualification cohort must have at least 20 episodes")
    if metadata_path.exists() or output_path.exists():
        raise FileExistsError("authority cohort outputs already exist")
    scan_roots = (
        WORKSPACE_ROOT / "configs",
        WORKSPACE_ROOT / "runs",
        WORKSPACE_ROOT / "reports",
        REPO_ROOT / "configs",
        REPO_ROOT / "release",
        REPO_ROOT / "artifacts",
    )
    forbidden, scan_receipts = seed_inventory(
        scan_roots, {metadata_path, output_path}
    )
    rows = derive_rows(forbidden, args.count)
    selected = [int(row["seed"]) for row in rows]
    overlap = sorted(set(selected).intersection(forbidden))
    if overlap or len(set(selected)) != args.count:
        raise ValueError("workspace-unseen seed derivation failed")
    metadata = {
        "schema_version": "rosclaw_memory.videounmask_authority_metadata.v1",
        "env_id": "VideoUnmask",
        "record_count": len(rows),
        "source_split": SOURCE_SPLIT,
        "difficulty": "hard",
        "records": rows,
        "partition_policy": {
            "all_rows_primary": True,
            "failures_retained": True,
            "retry_or_replacement": False,
            "selection_uses_policy_action_or_outcome": False,
        },
    }
    atomic_json(metadata_path, metadata)
    result = {
        "schema_version": "rosclaw_memory.videounmask_authority_cohort.v1",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_METADATA_ONLY_WORKSPACE_UNSEEN_SEED_COHORT",
        "valid": True,
        "metadata_path": str(metadata_path),
        "metadata_sha256": file_sha256(metadata_path),
        "source_split": SOURCE_SPLIT,
        "episode_count": len(rows),
        "selected_seed_commitments": [
            hashlib.sha256(str(seed).encode()).hexdigest() for seed in selected
        ],
        "selected_seeds": selected,
        "forbidden_seed_count": len(forbidden),
        "forbidden_seed_inventory_sha256": canonical_sha256(sorted(forbidden)),
        "selected_forbidden_overlap_count": len(overlap),
        "scan_file_count": len(scan_receipts),
        "scan_receipts_sha256": canonical_sha256(scan_receipts),
        "generator_path": str(Path(__file__).resolve()),
        "generator_sha256": file_sha256(Path(__file__)),
        "scope_receipt": {
            "simulator_resets": 0,
            "source_pixels_observed": 0,
            "policy_models_loaded": 0,
            "policy_actions_observed": 0,
            "qualification_outcomes_observed": 0,
            "public_test_access": 0,
        },
    }
    atomic_json(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
