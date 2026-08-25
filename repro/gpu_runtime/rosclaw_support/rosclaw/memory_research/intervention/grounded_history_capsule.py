"""Task-identifier-free history interventions for grounded RoboMME capsules."""

from __future__ import annotations

from typing import Any

import numpy as np

from rosclaw.memory.policy.branch_replay import digest_nested


CONDITIONS = (
    "current_only",
    "wrong_history",
    "time_shuffled",
    "correct_history",
)


def array_sha256(value: np.ndarray) -> str:
    """Use the project's canonical nested-array digest."""

    array = np.ascontiguousarray(value)
    return digest_nested(array)


def _validate_history(frames: np.ndarray, *, label: str) -> np.ndarray:
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"{label} must have shape [time, height, width, 3]")
    if array.dtype != np.uint8:
        raise ValueError(f"{label} must be uint8 RGB")
    if len(array) < 2:
        raise ValueError(f"{label} must contain at least two frames")
    return np.ascontiguousarray(array)


def temporal_permutation(frame_count: int, *, seed: int) -> np.ndarray:
    """Return one deterministic, non-identity temporal permutation."""

    if frame_count < 2:
        raise ValueError("temporal permutation requires at least two frames")
    order = np.random.default_rng(seed).permutation(frame_count)
    identity = np.arange(frame_count)
    if np.array_equal(order, identity):
        order = np.roll(order, 1)
    return order.astype(np.int64, copy=False)


def condition_history(
    condition: str,
    correct_history: np.ndarray,
    wrong_history: np.ndarray,
    *,
    shuffle_seed: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Construct a paired history intervention without accepting task metadata.

    The current observation and natural-language instruction are intentionally
    absent from this function.  Callers supply those unchanged to every arm.
    """

    if condition not in CONDITIONS:
        raise ValueError(f"unsupported grounded-history condition: {condition}")
    correct = _validate_history(correct_history, label="correct_history")
    wrong = _validate_history(wrong_history, label="wrong_history")
    if correct.shape != wrong.shape:
        raise ValueError("correct and wrong histories must have identical shapes")

    order: np.ndarray | None = None
    if condition == "current_only":
        selected = None
        source = "exact_null_no_history_video"
    elif condition == "correct_history":
        selected = correct.copy()
        source = "same_episode_real_history"
    elif condition == "wrong_history":
        selected = wrong.copy()
        source = "different_episode_real_history"
    else:
        order = temporal_permutation(len(correct), seed=shuffle_seed)
        selected = np.ascontiguousarray(correct[order])
        source = "same_episode_temporally_permuted_history"

    receipt: dict[str, Any] = {
        "condition": condition,
        "source": source,
        "frame_count": 0 if selected is None else int(len(selected)),
        "shape": None if selected is None else list(selected.shape),
        "input_sha256": None if selected is None else array_sha256(selected),
        "correct_history_sha256": array_sha256(correct),
        "wrong_history_sha256": array_sha256(wrong),
        "shuffle_seed": shuffle_seed if order is not None else None,
        "temporal_permutation": None if order is None else order.tolist(),
        "identifier_authority_access": False,
        "privileged_subgoal_access": False,
        "hidden_state_access": False,
        "result_access": False,
    }
    return selected, receipt


__all__ = [
    "CONDITIONS",
    "array_sha256",
    "condition_history",
    "temporal_permutation",
]
