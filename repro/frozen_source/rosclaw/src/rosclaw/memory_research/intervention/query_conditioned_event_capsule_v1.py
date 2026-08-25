"""Task-ID-free event capsules derived from public RGB history and instruction text."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from rosclaw.memory.policy.branch_replay import digest_nested


SCHEMA_VERSION = "rosclaw.query_conditioned_event_capsule.v1"
DEFAULT_MAX_KEYFRAMES = 8
PRIMARY_COLORS = ("red", "green", "blue")


def array_sha256(value: np.ndarray) -> str:
    return digest_nested(np.ascontiguousarray(value))


def instruction_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EventCapsule:
    """An ordered visual payload plus an auditable event-selection receipt."""

    capsule_id: str
    keyframes: np.ndarray
    events: tuple[Mapping[str, Any], ...]
    receipt: Mapping[str, Any]
    provenance: Mapping[str, Any]


def parse_memory_intent(task_instruction: str) -> dict[str, Any]:
    """Map public language to generic memory operations, never benchmark IDs."""

    normalized = " ".join(str(task_instruction).lower().split())
    colors = tuple(
        match.group(1)
        for match in re.finditer(r"\b(red|green|blue)\b", normalized)
    )
    if "right before" in normalized or re.search(r"\bbefore\b", normalized):
        family = "temporal_relation"
        temporal_relation = "before"
    elif "right after" in normalized or re.search(r"\bafter\b", normalized):
        family = "temporal_relation"
        temporal_relation = "after"
    elif "retrace" in normalized or "same pattern" in normalized:
        family = "ordered_trajectory"
        temporal_relation = None
    elif "hiding" in normalized or "hidden" in normalized or "container" in normalized:
        family = "object_permanence"
        temporal_relation = None
    else:
        family = "generic_event_history"
        temporal_relation = None
    return {
        "family": family,
        "temporal_relation": temporal_relation,
        "mentioned_primary_colors": list(dict.fromkeys(colors)),
        "parser_inputs": ["public_task_instruction"],
        "task_identifier_used": False,
        "episode_identifier_used": False,
    }


def _motion_scores(history: np.ndarray) -> np.ndarray:
    small = np.asarray(history[:, ::4, ::4], dtype=np.float32)
    scores = np.zeros(len(history), dtype=np.float64)
    scores[1:] = np.mean(np.abs(small[1:] - small[:-1]), axis=(1, 2, 3))
    return scores


def _uniform_indices(frame_count: int, count: int) -> tuple[int, ...]:
    count = min(frame_count, count)
    return tuple(
        int(value)
        for value in np.rint(np.linspace(0, frame_count - 1, count)).astype(int)
    )


def _motion_arc_indices(scores: np.ndarray, count: int) -> tuple[int, ...]:
    count = min(len(scores), count)
    mass = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    if float(mass.sum()) == 0.0:
        return _uniform_indices(len(scores), count)
    cumulative = np.cumsum(mass)
    raw = [
        int(np.searchsorted(cumulative, target, side="left"))
        for target in np.linspace(0.0, float(cumulative[-1]), count)
    ]
    raw[0] = 0
    raw[-1] = len(scores) - 1
    unique = list(dict.fromkeys(raw))
    if len(unique) < count:
        unique.extend(
            value
            for value in _uniform_indices(len(scores), count)
            if value not in unique
        )
    return tuple(sorted(unique[:count]))


def _component_centroids(
    mask: np.ndarray, *, minimum_pixels: int
) -> list[tuple[int, np.ndarray]]:
    """Return 4-connected component sizes and y/x centroids using NumPy only."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("component mask must be HxW")
    height, width = binary.shape
    seen = np.zeros_like(binary, dtype=bool)
    components: list[tuple[int, np.ndarray]] = []
    for raw_y, raw_x in np.argwhere(binary):
        y, x = int(raw_y), int(raw_x)
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack = [(y, x)]
        points: list[tuple[int, int]] = []
        while stack:
            current_y, current_x = stack.pop()
            points.append((current_y, current_x))
            for next_y, next_x in (
                (current_y - 1, current_x),
                (current_y + 1, current_x),
                (current_y, current_x - 1),
                (current_y, current_x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and binary[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    stack.append((next_y, next_x))
        if len(points) >= minimum_pixels:
            components.append(
                (len(points), np.asarray(points, dtype=np.float64).mean(axis=0))
            )
    return sorted(components, key=lambda value: value[0], reverse=True)


def _merge_centroids(
    components: Sequence[tuple[int, np.ndarray]], *, radius: float
) -> list[np.ndarray]:
    groups: list[list[Any]] = []
    for size, centroid in components:
        for group in groups:
            if float(np.linalg.norm(centroid - group[1])) <= radius:
                total = int(group[0]) + int(size)
                group[1] = (group[1] * group[0] + centroid * size) / total
                group[0] = total
                break
        else:
            groups.append([int(size), np.asarray(centroid, dtype=np.float64)])
    return [np.asarray(group[1], dtype=np.float64) for group in groups]


def _primary_color_mask(frame: np.ndarray, color: str) -> np.ndarray:
    value = np.asarray(frame, dtype=np.int16)
    red, green, blue = value[..., 0], value[..., 1], value[..., 2]
    if color == "red":
        return (red > 100) & (green < 50) & (blue < 50)
    if color == "green":
        return (green > 100) & (red < 50) & (blue < 50)
    if color == "blue":
        return (blue > 100) & (red < 50) & (green < 50)
    raise ValueError(f"unsupported primary color: {color}")


def _purple_marker_mask(frame: np.ndarray) -> np.ndarray:
    value = np.asarray(frame, dtype=np.int16)
    red, green, blue = value[..., 0], value[..., 1], value[..., 2]
    return (
        (red > 90)
        & (blue > 90)
        & (green * 5 < 4 * np.minimum(red, blue))
    )


def _intervening_control_region(frame: np.ndarray) -> np.ndarray | None:
    """Locate the largest compact neutral control below the object-marker field."""

    value = np.asarray(frame, dtype=np.int16)
    spread = value.max(axis=2) - value.min(axis=2)
    brightness = value.mean(axis=2)
    neutral = (spread < 20) & (brightness > 80) & (brightness < 245)
    candidates = [
        (size, centroid)
        for size, centroid in _component_centroids(neutral, minimum_pixels=50)
        if frame.shape[0] * 0.40 < float(centroid[0]) < frame.shape[0] * 0.75
        and 150 <= size <= 1200
    ]
    if not candidates:
        return None
    return np.asarray(max(candidates, key=lambda value: value[0])[1], dtype=np.float64)


def _trajectory_events(history: np.ndarray) -> list[dict[str, Any]]:
    """Decode the ordered first appearance of saturated highlight components."""

    discovered: list[np.ndarray] = []
    starts: list[int] = []
    for index, frame in enumerate(history):
        primary = np.zeros(frame.shape[:2], dtype=bool)
        for color in PRIMARY_COLORS:
            primary |= _primary_color_mask(frame, color)
        for size, centroid in _component_centroids(primary, minimum_pixels=20):
            if any(float(np.linalg.norm(centroid - old)) < 8.0 for old in discovered):
                continue
            discovered.append(centroid)
            starts.append(index)

    events: list[dict[str, Any]] = []
    for ordinal, (start, centroid) in enumerate(zip(starts, discovered, strict=True)):
        stop = starts[ordinal + 1] if ordinal + 1 < len(starts) else len(history)
        evidence_index = start
        evidence_pixels = -1
        y, x = int(round(float(centroid[0]))), int(round(float(centroid[1])))
        y0, y1 = max(0, y - 8), min(history.shape[1], y + 9)
        x0, x1 = max(0, x - 8), min(history.shape[2], x + 9)
        for index in range(start, stop):
            primary = np.zeros(history.shape[1:3], dtype=bool)
            for color in PRIMARY_COLORS:
                primary |= _primary_color_mask(history[index], color)
            pixels = int(primary[y0:y1, x0:x1].sum())
            if pixels > evidence_pixels:
                evidence_pixels = pixels
                evidence_index = index
        events.append(
            {
                "event_type": "ordered_chromatic_highlight",
                "event_ordinal": ordinal,
                "first_observed_frame": start,
                "evidence_frame": evidence_index,
                "centroid_yx": [float(centroid[0]), float(centroid[1])],
                "evidence_pixels": evidence_pixels,
                "detector": "public_rgb_primary_component_first_appearance_v1",
            }
        )
    return events


def _runs(values: Sequence[int | None]) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    index = 0
    while index < len(values):
        label = values[index]
        if label is None:
            index += 1
            continue
        stop = index + 1
        while stop < len(values) and values[stop] == label:
            stop += 1
        result.append((int(label), index, stop - 1))
        index = stop
    return result


def _temporal_relation_events(
    history: np.ndarray, target_color: str, motion: np.ndarray
) -> list[dict[str, Any]]:
    marker_components = _component_centroids(
        _purple_marker_mask(history[0]), minimum_pixels=8
    )
    marker_centers = _merge_centroids(marker_components, radius=8.0)
    marker_centers = [
        center for center in marker_centers if float(center[0]) < history.shape[1] * 0.72
    ]
    labels: list[int | None] = []
    visible_pixels: list[int] = []
    cube_centroids: list[np.ndarray | None] = []
    for frame in history:
        components = _component_centroids(
            _primary_color_mask(frame, target_color), minimum_pixels=20
        )
        if not components or not marker_centers:
            labels.append(None)
            visible_pixels.append(0)
            cube_centroids.append(None)
            continue
        size, cube = components[0]
        distances = [float(np.linalg.norm(cube - center)) for center in marker_centers]
        nearest = int(np.argmin(distances))
        labels.append(nearest if distances[nearest] < 18.0 else None)
        visible_pixels.append(int(size))
        cube_centroids.append(cube)

    minimum_start = int(round(len(history) * 0.12))
    minimum_duration = max(8, int(round(len(history) * 0.05)))
    stable = [
        row
        for row in _runs(labels)
        if row[1] >= minimum_start
        and row[2] - row[1] + 1 >= minimum_duration
    ]
    distinct: list[tuple[int, int, int]] = []
    for row in stable:
        if not distinct or row[0] != distinct[-1][0]:
            distinct.append(row)
        elif row[2] > distinct[-1][2]:
            distinct[-1] = (distinct[-1][0], distinct[-1][1], row[2])
    events: list[dict[str, Any]] = []
    for ordinal, (label, start, stop) in enumerate(distinct[:2]):
        evidence_index = max(
            range(start, stop + 1),
            key=lambda index: (visible_pixels[index], -float(motion[index])),
        )
        cube = cube_centroids[evidence_index]
        events.append(
            {
                "event_type": "stable_object_marker_relation",
                "event_ordinal": ordinal,
                "marker_slot": label,
                "start_frame": start,
                "stop_frame": stop,
                "evidence_frame": evidence_index,
                "target_color_from_public_instruction": target_color,
                "cube_centroid_yx": (
                    None
                    if cube is None
                    else [float(cube[0]), float(cube[1])]
                ),
                "marker_centroid_yx": [
                    float(marker_centers[label][0]),
                    float(marker_centers[label][1]),
                ],
                "detector": "public_rgb_color_to_marker_stable_relation_v1",
            }
        )
    if len(events) == 2:
        search_start = int(events[0]["start_frame"])
        search_stop = int(events[1]["start_frame"])
        control_center = _intervening_control_region(history[0])
        if search_start < search_stop and control_center is not None:
            y, x = (
                int(round(float(control_center[0]))),
                int(round(float(control_center[1]))),
            )
            radius = 20
            y0, y1 = max(0, y - radius), min(history.shape[1], y + radius + 1)
            x0, x1 = max(0, x - radius), min(history.shape[2], x + radius + 1)
            reference = np.asarray(history[0, y0:y1, x0:x1], dtype=np.float32)
            region_change = np.zeros(len(history), dtype=np.float64)
            for index in range(search_start, search_stop):
                current = np.asarray(history[index, y0:y1, x0:x1], dtype=np.float32)
                region_change[index] = float(np.mean(np.abs(current - reference)))
            proxy = max(
                range(search_start, search_stop),
                key=lambda index: region_change[index],
            )
            events.insert(
                1,
                {
                    "event_type": "intervening_control_region_change",
                    "event_ordinal": 1,
                    "start_frame": search_start,
                    "stop_frame": search_stop - 1,
                    "evidence_frame": proxy,
                    "control_centroid_yx": [
                        float(control_center[0]),
                        float(control_center[1]),
                    ],
                    "region_change_score": float(region_change[proxy]),
                    "detector": "public_rgb_neutral_control_region_change_v1",
                },
            )
            events[-1] = {**events[-1], "event_ordinal": 2}
    return events


def _permanence_events(
    history: np.ndarray, mentioned_colors: Sequence[str]
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for ordinal, color in enumerate(mentioned_colors):
        counts = np.asarray(
            [int(_primary_color_mask(frame, color).sum()) for frame in history]
        )
        maximum = int(counts.max(initial=0))
        if maximum == 0:
            continue
        threshold = max(4, int(round(maximum * 0.25)))
        candidates = np.flatnonzero(counts <= threshold)
        disappearance = next(
            (
                int(index)
                for index in candidates
                if index > 0
                and np.all(counts[index : min(len(counts), index + 3)] <= threshold)
            ),
            len(history) - 1,
        )
        events.append(
            {
                "event_type": "mentioned_object_visibility_loss",
                "event_ordinal": ordinal,
                "primary_color_from_public_instruction": color,
                "last_visible_frame": max(0, disappearance - 1),
                "evidence_frame": max(0, disappearance - 1),
                "visibility_threshold_pixels": threshold,
                "maximum_visible_pixels": maximum,
                "detector": "public_rgb_primary_visibility_transition_v1",
            }
        )
    return events


def _select_indices(
    *,
    history: np.ndarray,
    intent: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    motion: np.ndarray,
    max_keyframes: int,
) -> tuple[int, ...]:
    if intent["family"] == "ordered_trajectory" and events:
        return tuple(
            int(event["evidence_frame"]) for event in events[:max_keyframes]
        )
    priority = [int(event["evidence_frame"]) for event in events]
    if intent["family"] == "object_permanence":
        priority.insert(0, 0)
    priority.append(len(history) - 1)
    candidates = list(_motion_arc_indices(motion, max_keyframes * 2))
    candidates.extend(int(value) for value in np.argsort(motion)[::-1])
    selected = list(dict.fromkeys(priority))
    for index in candidates:
        if int(index) not in selected:
            selected.append(int(index))
        if len(selected) >= max_keyframes:
            break
    return tuple(sorted(selected[:max_keyframes]))


def write_query_conditioned_event_capsule(
    history_front_rgb: np.ndarray,
    *,
    task_instruction: str,
    capsule_id: str,
    source_sha256: str,
    provenance: Mapping[str, Any] | None = None,
    max_keyframes: int = DEFAULT_MAX_KEYFRAMES,
) -> EventCapsule:
    """Write an event capsule without task IDs, hidden state, outcomes, or labels."""

    history = np.ascontiguousarray(np.asarray(history_front_rgb, dtype=np.uint8))
    if history.ndim != 4 or history.shape[-1] != 3 or len(history) == 0:
        raise ValueError("history must be non-empty TxHxWx3 RGB")
    if max_keyframes <= 0:
        raise ValueError("max_keyframes must be positive")
    instruction = str(task_instruction).strip()
    if not instruction:
        raise ValueError("task_instruction must be non-empty")
    intent = parse_memory_intent(instruction)
    motion = _motion_scores(history)
    if intent["family"] == "ordered_trajectory":
        events = _trajectory_events(history)
    elif intent["family"] == "temporal_relation":
        colors = intent["mentioned_primary_colors"]
        events = (
            _temporal_relation_events(history, colors[0], motion) if colors else []
        )
    elif intent["family"] == "object_permanence":
        events = _permanence_events(
            history, intent["mentioned_primary_colors"]
        )
    else:
        events = []
    indices = _select_indices(
        history=history,
        intent=intent,
        events=events,
        motion=motion,
        max_keyframes=min(max_keyframes, len(history)),
    )
    if not indices or tuple(sorted(set(indices))) != indices:
        raise ValueError("event capsule selection must be unique and ordered")
    keyframes = np.ascontiguousarray(history[list(indices)])
    audit_provenance = dict(provenance or {})
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "capsule_id": str(capsule_id),
        "source_sha256": str(source_sha256),
        "source_history_sha256": array_sha256(history),
        "source_frame_count": len(history),
        "public_task_instruction_sha256": instruction_sha256(instruction),
        "intent": intent,
        "event_count": len(events),
        "event_records_sha256": digest_nested(events),
        "keyframe_count": len(indices),
        "keyframe_indices": list(indices),
        "keyframes_sha256": array_sha256(keyframes),
        "selection_algorithm": "query_conditioned_public_rgb_events_v1",
        "task_instruction_used_for_writing": True,
        "task_identifier_used_for_writing": False,
        "episode_identifier_used_for_writing": False,
        "oracle_state_used_for_writing": False,
        "outcome_used_for_writing": False,
        "policy_action_used_for_writing": False,
        "support_frame_label_used_for_writing": False,
        "provenance_used_for_selection": False,
        "provenance_sha256": digest_nested(audit_provenance),
    }
    return EventCapsule(
        capsule_id=str(capsule_id),
        keyframes=keyframes,
        events=tuple(dict(event) for event in events),
        receipt=receipt,
        provenance=audit_provenance,
    )


__all__ = [
    "DEFAULT_MAX_KEYFRAMES",
    "EventCapsule",
    "array_sha256",
    "parse_memory_intent",
    "write_query_conditioned_event_capsule",
]
