#!/usr/bin/env python3
"""Build an outcome-free retrieval preflight for VideoUnmask auto8 authority."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(WORKSPACE_ROOT / "rosclaw/src"))

from rosclaw.memory.policy.branch_replay import digest_nested  # noqa: E402
from rosclaw.memory_research.intervention.visual_history_capsule_v2 import (  # noqa: E402
    rank_visual_history_capsules,
    retrieval_receipt,
    write_visual_history_capsule,
)

PROTOCOL_ID = "videounmask_auto8_authority_qualification_v1"
DEFAULT_SOURCE = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/SOURCE_RESULT.json"
)
DEFAULT_SOURCE_ROOT = (
    REPO_ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/source"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/PREFLIGHT.json"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source_path = args.source.resolve()
    source_root = args.source_root.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError("authority retrieval preflight already exists")
    source = json.loads(source_path.read_text())
    if not (
        source.get("status") == "PASS_SOURCE_ONLY_CAPTURE"
        and source.get("valid") is True
        and source.get("source_reset_count") == 30
        and source.get("policy_model_load_count") == 0
        and source.get("policy_action_count") == 0
        and source.get("branch_outcome_count") == 0
        and len(source.get("receipts", [])) == 30
    ):
        raise ValueError("source-only result is not eligible for retrieval preflight")

    capsules = []
    currents: dict[int, np.ndarray] = {}
    source_checks: list[dict[str, Any]] = []
    for receipt in source["receipts"]:
        episode = int(receipt["episode"])
        manifest_path = source_root / receipt["manifest"]
        arrays_path = source_root / receipt["arrays"]
        if not (
            file_sha256(manifest_path) == receipt["manifest_sha256"]
            and file_sha256(arrays_path) == receipt["arrays_sha256"]
        ):
            raise ValueError(f"source binding differs for episode {episode}")
        manifest = json.loads(manifest_path.read_text())
        if not (
            manifest.get("episode") == episode
            and manifest.get("source_split") == "blind_v8_auto8_authority"
            and manifest.get("policy_models_loaded") == 0
            and manifest.get("policy_actions_observed") == 0
            and manifest.get("branch_outcomes_observed") == 0
        ):
            raise ValueError(f"source boundary differs for episode {episode}")
        with np.load(arrays_path, allow_pickle=False) as archive:
            history = np.ascontiguousarray(archive["history_front_rgb"])
            current = np.ascontiguousarray(archive["current_front_rgb"])
        if not (
            digest_nested(history)
            == manifest["array_inventory"]["history_front_rgb"]["sha256"]
            and digest_nested(current)
            == manifest["array_inventory"]["current_front_rgb"]["sha256"]
        ):
            raise ValueError(f"source array digest differs for episode {episode}")
        capsule = write_visual_history_capsule(
            history,
            capsule_id=hashlib.sha256(
                f"{receipt['arrays_sha256']}|auto8".encode()
            ).hexdigest()[:16],
            source_sha256=receipt["arrays_sha256"],
            provenance={
                "audit_only_source_episode": episode,
                "manifest_sha256": receipt["manifest_sha256"],
                "arrays_sha256": receipt["arrays_sha256"],
            },
            keyframe_count=8,
        )
        capsules.append(capsule)
        currents[episode] = current
        source_checks.append(
            {
                "episode": episode,
                "manifest_sha256": receipt["manifest_sha256"],
                "arrays_sha256": receipt["arrays_sha256"],
                "capsule_receipt": dict(capsule.receipt),
            }
        )

    retrievals: list[dict[str, Any]] = []
    top1_correct = 0
    all_finite = True
    all_positive_margins = True
    for episode in range(30):
        ranked = rank_visual_history_capsules(currents[episode], capsules)
        receipt = retrieval_receipt(currents[episode], ranked)
        ranked_episodes = [
            int(candidate.capsule.provenance["audit_only_source_episode"])
            for candidate in ranked
        ]
        top1_correct += int(ranked_episodes[0] == episode)
        distances = receipt["ranked_distances"]
        margin = receipt["top1_top2_distance_margin"]
        all_finite = all_finite and bool(np.isfinite(distances).all())
        all_positive_margins = all_positive_margins and margin is not None and margin > 0
        retrievals.append(
            {
                "target_episode_for_audit_only": episode,
                "ranked_source_episodes_for_audit_only": ranked_episodes,
                "top1_source_episode_for_audit_only": ranked_episodes[0],
                "receipt": receipt,
            }
        )
    result = {
        "schema_version": "rosclaw_memory.videounmask_authority_preflight.v1",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_OUTCOME_FREE_RETRIEVAL_PREFLIGHT",
        "valid": True,
        "source_result_sha256": file_sha256(source_path),
        "source_count": 30,
        "capsule_count": 30,
        "target_count": 30,
        "top1_same_session_count_for_audit_only": top1_correct,
        "top1_same_session_rate_for_audit_only": top1_correct / 30,
        "all_distances_finite": all_finite,
        "all_top1_margins_positive": all_positive_margins,
        "source_checks": source_checks,
        "retrievals": retrievals,
        "scope_receipt": {
            "source_pixels_read": True,
            "policy_models_loaded": 0,
            "policy_actions_observed": 0,
            "qualification_outcomes_observed": 0,
            "task_ids_used_for_retrieval_scoring": 0,
            "episode_ids_used_for_retrieval_scoring": 0,
            "provenance_used_for_retrieval_scoring": 0,
            "oracle_or_hidden_state_used_for_retrieval_scoring": 0,
        },
        "algorithm_path": "/code/rosclaw/rosclaw_memory/rosclaw/src/rosclaw/memory_research/intervention/visual_history_capsule_v2.py",
        "algorithm_sha256": file_sha256(
            WORKSPACE_ROOT
            / "rosclaw/src/rosclaw/memory_research/intervention/visual_history_capsule_v2.py"
        ),
    }
    if not (all_finite and all_positive_margins):
        result["status"] = "FAIL_RETRIEVAL_PREFLIGHT"
        result["valid"] = False
    atomic_json(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
