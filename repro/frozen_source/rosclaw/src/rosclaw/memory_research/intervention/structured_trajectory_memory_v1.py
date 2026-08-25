"""Compile ordered public-RGB events into an auditable planar trajectory.

The compiler is intentionally benchmark-ID-free.  It consumes only ordered
image-plane event centroids plus an explicit, public camera-plane convention.
It does not inspect simulator objects, task lists, actions, or outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from rosclaw.memory.policy.branch_replay import digest_nested


SCHEMA_VERSION = "rosclaw.structured_trajectory_memory.v1"
DEFAULT_MINIMUM_IMAGE_DISPLACEMENT = 8.0


@dataclass(frozen=True)
class StructuredTrajectoryMemory:
    """Ordered trajectory facts and a provenance/forbidden-access receipt."""

    nodes_yx: tuple[tuple[float, float], ...]
    directions: tuple[str, ...]
    subgoals: tuple[str, ...]
    segments: tuple[Mapping[str, Any], ...]
    receipt: Mapping[str, Any]


class PublicRGBTrajectoryFollower:
    """Advance a compiled trajectory only when public RGB shows its next node."""

    def __init__(
        self,
        memory: StructuredTrajectoryMemory,
        *,
        highlight_match_radius: float = 10.0,
        minimum_highlight_pixels: int = 20,
    ) -> None:
        if highlight_match_radius <= 0 or minimum_highlight_pixels <= 0:
            raise ValueError("highlight thresholds must be positive")
        if not memory.subgoals:
            raise ValueError("trajectory memory must contain at least one subgoal")
        self.memory = memory
        self.highlight_match_radius = float(highlight_match_radius)
        self.minimum_highlight_pixels = int(minimum_highlight_pixels)
        self.segment_index = 0
        self.segment_has_been_issued = False
        self.visual_sequence_completed = False
        self.trace: list[dict[str, Any]] = []

    def choose(self, frame: np.ndarray, *, step: int) -> str:
        centers = detect_red_highlight_centroids(
            frame, minimum_pixels=self.minimum_highlight_pixels
        )
        expected = np.asarray(
            self.memory.nodes_yx[self.segment_index + 1], dtype=np.float64
        )
        distances = [float(np.linalg.norm(center - expected)) for center in centers]
        matched = bool(distances) and min(distances) <= self.highlight_match_radius
        previous_index = self.segment_index
        if self.segment_has_been_issued and matched:
            if self.segment_index + 1 < len(self.memory.subgoals):
                self.segment_index += 1
                self.segment_has_been_issued = False
            else:
                self.visual_sequence_completed = True
        subgoal = self.memory.subgoals[self.segment_index]
        self.segment_has_been_issued = True
        self.trace.append(
            {
                "step": int(step),
                "segment_index_before": previous_index,
                "segment_index_after": self.segment_index,
                "expected_next_node_yx": [float(value) for value in expected],
                "observed_red_highlight_centroids_yx": [
                    [float(value) for value in center] for center in centers
                ],
                "minimum_expected_node_distance_pixels": min(distances) if distances else None,
                "expected_next_node_observed": matched,
                "visual_sequence_completed": self.visual_sequence_completed,
                "subgoal": subgoal,
            }
        )
        return subgoal


_COMPASS = {
    "forward": np.asarray([1.0, 0.0], dtype=np.float64),
    "backward": np.asarray([-1.0, 0.0], dtype=np.float64),
    "left": np.asarray([0.0, 1.0], dtype=np.float64),
    "right": np.asarray([0.0, -1.0], dtype=np.float64),
    "forward-left": np.asarray([1.0, 1.0], dtype=np.float64) / np.sqrt(2.0),
    "forward-right": np.asarray([1.0, -1.0], dtype=np.float64) / np.sqrt(2.0),
    "backward-left": np.asarray([-1.0, 1.0], dtype=np.float64) / np.sqrt(2.0),
    "backward-right": np.asarray([-1.0, -1.0], dtype=np.float64) / np.sqrt(2.0),
}


def _connected_centroids(
    mask: np.ndarray, *, minimum_pixels: int
) -> list[tuple[int, np.ndarray]]:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("highlight mask must be HxW")
    height, width = binary.shape
    seen = np.zeros_like(binary, dtype=bool)
    result: list[tuple[int, np.ndarray]] = []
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
            result.append(
                (len(points), np.asarray(points, dtype=np.float64).mean(axis=0))
            )
    return sorted(result, key=lambda row: row[0], reverse=True)


def detect_red_highlight_centroids(
    frame: np.ndarray, *, minimum_pixels: int = 20
) -> tuple[np.ndarray, ...]:
    """Detect saturated red public-RGB highlight components."""

    value = np.asarray(frame)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("frame must be HxWx3 RGB")
    if minimum_pixels <= 0:
        raise ValueError("minimum_pixels must be positive")
    rgb = value.astype(np.int16, copy=False)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (red > 100) & (green < 50) & (blue < 50)
    return tuple(
        np.asarray(center, dtype=np.float64)
        for _, center in _connected_centroids(mask, minimum_pixels=minimum_pixels)
    )


def image_delta_to_world_xy(
    delta_yx: Sequence[float],
    *,
    image_y_world_xy: Sequence[float] = (1.0, 0.0),
    image_x_world_xy: Sequence[float] = (0.0, 1.0),
) -> np.ndarray:
    """Project an image y/x displacement into a declared planar world basis."""

    delta = np.asarray(delta_yx, dtype=np.float64)
    y_basis = np.asarray(image_y_world_xy, dtype=np.float64)
    x_basis = np.asarray(image_x_world_xy, dtype=np.float64)
    if delta.shape != (2,) or y_basis.shape != (2,) or x_basis.shape != (2,):
        raise ValueError("delta and image-axis bases must be length-two vectors")
    if not np.all(np.isfinite(delta)) or not np.all(np.isfinite(y_basis)) or not np.all(np.isfinite(x_basis)):
        raise ValueError("delta and image-axis bases must be finite")
    basis = np.column_stack([y_basis, x_basis])
    if abs(float(np.linalg.det(basis))) < 1e-8:
        raise ValueError("image-axis world basis must be non-degenerate")
    return np.ascontiguousarray(basis @ delta)


def nearest_compass_direction(world_xy: Sequence[float]) -> tuple[str, float]:
    """Return the nearest of eight public language directions and its cosine."""

    vector = np.asarray(world_xy, dtype=np.float64)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError("world_xy must be a finite length-two vector")
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("world_xy displacement is zero")
    normalized = vector / norm
    name, score = max(
        ((name, float(np.dot(normalized, candidate))) for name, candidate in _COMPASS.items()),
        key=lambda row: row[1],
    )
    return name, score


def compile_structured_trajectory_memory(
    events: Sequence[Mapping[str, Any]],
    *,
    image_y_world_xy: Sequence[float] = (1.0, 0.0),
    image_x_world_xy: Sequence[float] = (0.0, 1.0),
    minimum_image_displacement: float = DEFAULT_MINIMUM_IMAGE_DISPLACEMENT,
    calibration_provenance: Mapping[str, Any] | None = None,
) -> StructuredTrajectoryMemory:
    """Compile ordered event centroids into explicit direction subgoals.

    ``calibration_provenance`` is recorded for audit only and cannot change the
    compilation.  Selection and compilation depend solely on event centroids,
    the explicit numeric basis, and the displacement threshold.
    """

    if minimum_image_displacement <= 0:
        raise ValueError("minimum_image_displacement must be positive")
    if len(events) < 2:
        raise ValueError("at least two ordered events are required")
    ordered = sorted(events, key=lambda row: int(row["event_ordinal"]))
    ordinals = [int(row["event_ordinal"]) for row in ordered]
    if ordinals != list(range(len(ordered))):
        raise ValueError("event ordinals must be contiguous and start at zero")
    nodes: list[tuple[float, float]] = []
    for event in ordered:
        centroid = np.asarray(event.get("centroid_yx"), dtype=np.float64)
        if centroid.shape != (2,) or not np.all(np.isfinite(centroid)):
            raise ValueError("every event must contain a finite centroid_yx")
        nodes.append((float(centroid[0]), float(centroid[1])))

    segments: list[dict[str, Any]] = []
    directions: list[str] = []
    for index, (start, stop) in enumerate(zip(nodes[:-1], nodes[1:], strict=True)):
        delta_yx = np.asarray(stop, dtype=np.float64) - np.asarray(start, dtype=np.float64)
        distance = float(np.linalg.norm(delta_yx))
        if distance < minimum_image_displacement:
            raise ValueError(f"trajectory segment {index} is below the image displacement threshold")
        world_xy = image_delta_to_world_xy(
            delta_yx,
            image_y_world_xy=image_y_world_xy,
            image_x_world_xy=image_x_world_xy,
        )
        direction, cosine = nearest_compass_direction(world_xy)
        directions.append(direction)
        segments.append(
            {
                "segment_ordinal": index,
                "from_event_ordinal": index,
                "to_event_ordinal": index + 1,
                "from_centroid_yx": list(start),
                "to_centroid_yx": list(stop),
                "image_delta_yx": [float(value) for value in delta_yx],
                "image_distance_pixels": distance,
                "projected_world_delta_xy": [float(value) for value in world_xy],
                "direction": direction,
                "direction_cosine": cosine,
            }
        )

    y_basis = [float(value) for value in image_y_world_xy]
    x_basis = [float(value) for value in image_x_world_xy]
    provenance = dict(calibration_provenance or {})
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": "ordered_event_centroid_planar_compass_v1",
        "event_count": len(nodes),
        "segment_count": len(segments),
        "events_sha256": digest_nested(list(ordered)),
        "nodes_yx": [list(node) for node in nodes],
        "directions": directions,
        "subgoals": [f"move {direction}" for direction in directions],
        "image_y_world_xy": y_basis,
        "image_x_world_xy": x_basis,
        "minimum_image_displacement": float(minimum_image_displacement),
        "calibration_provenance_sha256": digest_nested(provenance),
        "calibration_provenance_used_for_compilation": False,
        "compiler_inputs": [
            "ordered_public_rgb_event_centroids",
            "explicit_public_camera_plane_basis",
            "minimum_image_displacement",
        ],
        "task_identifier_used_for_compilation": False,
        "episode_identifier_used_for_compilation": False,
        "simulator_object_pose_used_for_compilation": False,
        "oracle_task_list_used_for_compilation": False,
        "hidden_state_used_for_compilation": False,
        "policy_action_used_for_compilation": False,
        "policy_outcome_used_for_compilation": False,
        "support_frame_label_used_for_compilation": False,
        "forbidden_input_access_count": 0,
    }
    return StructuredTrajectoryMemory(
        nodes_yx=tuple(nodes),
        directions=tuple(directions),
        subgoals=tuple(f"move {direction}" for direction in directions),
        segments=tuple(segments),
        receipt=receipt,
    )


__all__ = [
    "DEFAULT_MINIMUM_IMAGE_DISPLACEMENT",
    "PublicRGBTrajectoryFollower",
    "SCHEMA_VERSION",
    "StructuredTrajectoryMemory",
    "compile_structured_trajectory_memory",
    "detect_red_highlight_centroids",
    "image_delta_to_world_xy",
    "nearest_compass_direction",
]
