"""Task-ID-free compressed visual-history capsules and deterministic retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from rosclaw.memory.policy.branch_replay import digest_nested


FEATURE_ALGORITHM = "rgb_area_pool_16x16_l2_v1"
DEFAULT_KEYFRAME_COUNT = 8


def array_sha256(value: np.ndarray) -> str:
    """Return the project's canonical digest for an ndarray."""

    return digest_nested(np.ascontiguousarray(value))


def uniform_keyframe_indices(frame_count: int, keyframe_count: int) -> tuple[int, ...]:
    """Select a deterministic, temporally ordered uniform frame subset."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if keyframe_count <= 0 or keyframe_count > frame_count:
        raise ValueError("keyframe_count must be in [1, frame_count]")
    indices = np.rint(np.linspace(0, frame_count - 1, keyframe_count)).astype(int)
    result = tuple(int(value) for value in indices)
    if len(set(result)) != keyframe_count or tuple(sorted(result)) != result:
        raise ValueError("uniform keyframe selection produced invalid indices")
    return result


def visual_signature(image: np.ndarray, *, grid: int = 16) -> np.ndarray:
    """Build a small layout-sensitive RGB signature without learned identifiers."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("visual signature requires one HxWx3 RGB image")
    height, width, _ = array.shape
    if grid <= 0 or height < grid or width < grid:
        raise ValueError("invalid visual signature grid")
    block_h = height // grid
    block_w = width // grid
    cropped = np.asarray(
        array[: block_h * grid, : block_w * grid], dtype=np.float32
    )
    pooled = cropped.reshape(grid, block_h, grid, block_w, 3).mean(axis=(1, 3))
    feature = np.ascontiguousarray(pooled.reshape(-1) / 255.0, dtype=np.float32)
    norm = float(np.linalg.norm(feature))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("visual signature has invalid norm")
    return np.ascontiguousarray(feature / norm, dtype=np.float32)


@dataclass(frozen=True)
class VisualHistoryCapsule:
    """In-memory capsule; provenance is auditable but never used for scoring."""

    capsule_id: str
    keyframes: np.ndarray
    retrieval_anchor: np.ndarray
    retrieval_feature: np.ndarray
    receipt: Mapping[str, Any]
    provenance: Mapping[str, Any]


@dataclass(frozen=True)
class RetrievalCandidate:
    capsule: VisualHistoryCapsule
    distance: float


def write_visual_history_capsule(
    history_front_rgb: np.ndarray,
    *,
    capsule_id: str,
    source_sha256: str,
    provenance: Mapping[str, Any] | None = None,
    keyframe_count: int = DEFAULT_KEYFRAME_COUNT,
) -> VisualHistoryCapsule:
    """Compress history without task IDs, labels, outcomes, or oracle state."""

    history = np.ascontiguousarray(np.asarray(history_front_rgb, dtype=np.uint8))
    if history.ndim != 4 or history.shape[-1] != 3:
        raise ValueError("history must be TxHxWx3 RGB")
    indices = uniform_keyframe_indices(len(history), keyframe_count)
    keyframes = np.ascontiguousarray(history[list(indices)])
    # Use the middle selected keyframe, not the terminal history region.
    # RoboMME's late history frames can be pixel-identical to the current query;
    # this deliberate temporal gap prevents exact-frame hashing from
    # masquerading as retrieval generalization.
    anchor_index = indices[len(indices) // 2]
    anchor = np.ascontiguousarray(history[anchor_index])
    feature = visual_signature(anchor)
    audit_provenance = dict(provenance or {})
    receipt = {
        "schema_version": "rosclaw.visual_history_capsule.v2",
        "capsule_id": str(capsule_id),
        "source_sha256": str(source_sha256),
        "source_history_sha256": array_sha256(history),
        "source_frame_count": int(len(history)),
        "keyframe_count": int(len(keyframes)),
        "keyframe_indices": list(indices),
        "keyframes_sha256": array_sha256(keyframes),
        "retrieval_anchor_sha256": array_sha256(anchor),
        "retrieval_anchor_index": int(anchor_index),
        "terminal_frame_excluded_from_retrieval_anchor": anchor_index
        != len(history) - 1,
        "retrieval_feature_sha256": array_sha256(feature),
        "retrieval_feature_algorithm": FEATURE_ALGORITHM,
        "task_identifier_used_for_writing": False,
        "oracle_state_used_for_writing": False,
        "outcome_used_for_writing": False,
        "provenance_sha256": digest_nested(audit_provenance),
    }
    return VisualHistoryCapsule(
        capsule_id=str(capsule_id),
        keyframes=keyframes,
        retrieval_anchor=anchor,
        retrieval_feature=feature,
        receipt=receipt,
        provenance=audit_provenance,
    )


def rank_visual_history_capsules(
    current_front_rgb: np.ndarray,
    capsules: Sequence[VisualHistoryCapsule],
) -> tuple[RetrievalCandidate, ...]:
    """Rank by visual content only; IDs and provenance are deliberately ignored."""

    if not capsules:
        raise ValueError("at least one capsule is required")
    query = visual_signature(current_front_rgb)
    ranked = [
        RetrievalCandidate(
            capsule=capsule,
            distance=float(np.linalg.norm(query - capsule.retrieval_feature)),
        )
        for capsule in capsules
    ]
    # Input position is the only deterministic tie-break. It contains no semantic
    # authority and keeps ranking invariant to capsule identifier/provenance edits.
    return tuple(sorted(ranked, key=lambda candidate: candidate.distance))


def retrieval_receipt(
    current_front_rgb: np.ndarray,
    ranked: Sequence[RetrievalCandidate],
) -> dict[str, Any]:
    """Emit an auditable receipt while keeping authority fields out of scoring."""

    if not ranked:
        raise ValueError("ranked candidates cannot be empty")
    distances = [float(candidate.distance) for candidate in ranked]
    margin = None if len(distances) == 1 else distances[1] - distances[0]
    return {
        "schema_version": "rosclaw.visual_history_retrieval.v2",
        "query_current_front_rgb_sha256": array_sha256(
            np.asarray(current_front_rgb, dtype=np.uint8)
        ),
        "retrieval_feature_algorithm": FEATURE_ALGORITHM,
        "candidate_count": len(ranked),
        "ranked_capsule_ids": [candidate.capsule.capsule_id for candidate in ranked],
        "ranked_distances": distances,
        "top1_top2_distance_margin": margin,
        "task_identifier_used_for_scoring": False,
        "episode_identifier_used_for_scoring": False,
        "provenance_used_for_scoring": False,
        "oracle_state_used_for_scoring": False,
        "outcome_used_for_scoring": False,
    }
