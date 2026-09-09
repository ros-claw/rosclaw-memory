"""Concrete RoboMME providers for the frozen Integrated Full16 execution.

This module contains the branch-local execution boundary only. Provider
selection remains exclusively in :mod:`integrated_runner`, and none of the
providers accepts historical outcomes or evaluator internals as inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rosclaw_memory.contracts.evidence import canonical_sha256
from rosclaw_memory.integrations.robomme.integrated_runner import (
    IntegratedBranchRequest,
    ProviderRoute,
)
from rosclaw_memory.integrations.robomme.provider_bridge import ProviderResult


def file_sha256(path: str | Path) -> str:
    """Hash one file without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: str | Path) -> str:
    """Hash relative names, bytes, and sizes for every file in one model tree."""

    directory = Path(root)
    if not directory.is_dir():
        raise ValueError(f"model tree is missing: {directory}")
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(directory).as_posix().encode()
        digest.update(str(len(relative)).encode() + b":" + relative)
        digest.update(file_sha256(path).encode())
        digest.update(str(path.stat().st_size).encode() + b";")
    return digest.hexdigest()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Durably replace one JSON receipt."""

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


def _single_artifact_or_marker(
    branch_directory: Path,
    *,
    pattern: str,
    marker_name: str,
    marker_reason: str,
) -> Path:
    matches = sorted(branch_directory.glob(pattern))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"provider emitted multiple artifacts for {pattern}: {matches}")
    marker = branch_directory / marker_name
    atomic_json(
        marker,
        {
            "schema_version": "rosclaw_memory.absent_rollout_artifact.v1",
            "reason": marker_reason,
        },
    )
    return marker


def _trace_steps(trace_path: Path) -> int:
    if trace_path.suffix != ".jsonl":
        return 0
    with trace_path.open("r", encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


@dataclass(frozen=True, slots=True)
class EpisodeProviderConfig:
    """Frozen policy-facing arguments shared by a provider lane."""

    provider_id: str
    policy_port: int
    policy_seed: int
    policy_name: str
    maximum_steps: int
    action_chunk_horizon: int = 16
    model_checkpoint_id: int = 79999
    dataset: str = "test"
    subgoal_type: str | None = None


class EpisodeRolloutProvider:
    """Run exactly one official RoboMME episode with an injected predictor."""

    def __init__(
        self,
        *,
        config: EpisodeProviderConfig,
        args_type: type[Any],
        evaluator_type: type[Any],
        env_runner_type: type[Any],
        predictor_factory: Callable[[Path, IntegratedBranchRequest], Any],
    ) -> None:
        self.config = config
        self.args_type = args_type
        self.evaluator_type = evaluator_type
        self.env_runner_type = env_runner_type
        self.predictor_factory = predictor_factory

    def run_branch(
        self,
        request: IntegratedBranchRequest,
        route: ProviderRoute,
        branch_directory: Path,
    ) -> ProviderResult:
        if route.provider_id != self.config.provider_id:
            raise ValueError("provider received a route for another provider")
        if request.rollout_seed != self.config.policy_seed:
            raise ValueError("branch seed differs from the provider lane seed")
        predictor = self.predictor_factory(branch_directory, request)
        args = self.args_type(
            host="127.0.0.1",
            port=self.config.policy_port,
            obs_horizon=self.config.action_chunk_horizon,
            max_steps=self.config.maximum_steps,
            save_dir=str(branch_directory),
            overwrite=False,
            use_history=True,
            policy_name=self.config.policy_name,
            model_seed=self.config.policy_seed,
            model_ckpt_id=self.config.model_checkpoint_id,
            subgoal_type=self.config.subgoal_type,
            dataset=self.config.dataset,
        )
        evaluator = self.evaluator_type(args, branch_directory)
        video_directory = branch_directory / "videos"
        env_runner = self.env_runner_type(
            request.task_id,
            video_directory,
            max_steps=self.config.maximum_steps,
            dataset=self.config.dataset,
        )
        try:
            env_runner.make_env(request.episode)
            outcome = evaluator.eval_each_episode(
                env_runner, predictor, video_directory
            )
        finally:
            env_runner.close_env()
        if outcome not in {"success", "fail", "timeout", "unknown", "error"}:
            raise ValueError(f"unrecognized official terminal outcome: {outcome!r}")

        trace = _single_artifact_or_marker(
            branch_directory,
            pattern=f"{request.task_id}_ep{request.episode}_trace.jsonl",
            marker_name="TRACE_NOT_EMITTED.json",
            marker_reason=f"official evaluator returned {outcome!r} before a trace",
        )
        video = _single_artifact_or_marker(
            branch_directory,
            pattern="videos/*.mp4",
            marker_name="VIDEO_NOT_EMITTED.json",
            marker_reason=f"official evaluator returned {outcome!r} without a video",
        )
        steps = _trace_steps(trace)
        provider_receipt = {
            "schema_version": "rosclaw_memory.robomme_provider_receipt.v1",
            "branch_id": request.branch_id,
            "provider_id": self.config.provider_id,
            "outcome": outcome,
            "success": outcome == "success",
            "steps": steps,
            "trace_path": trace.relative_to(branch_directory).as_posix(),
            "trace_sha256": file_sha256(trace),
            "video_path": video.relative_to(branch_directory).as_posix(),
            "video_sha256": file_sha256(video),
            "policy_seed": self.config.policy_seed,
            "policy_port": self.config.policy_port,
            "maximum_steps": self.config.maximum_steps,
            "dataset": self.config.dataset,
            "forbidden_state_access_count": 0,
            "retry_count": 0,
            "replacement_count": 0,
        }
        provider_receipt_sha256 = canonical_sha256(provider_receipt)
        provider_receipt["provider_receipt_sha256"] = provider_receipt_sha256
        atomic_json(branch_directory / "PROVIDER.json", provider_receipt)
        return ProviderResult(
            success=outcome == "success",
            steps=steps,
            trace_sha256=provider_receipt["trace_sha256"],
            video_sha256=provider_receipt["video_sha256"],
            provider_receipt_sha256=provider_receipt_sha256,
        )


class PersistentMemERPredictor:
    """Official MemER behavior with one model instance reused within a lane."""

    def __init__(self, *, api: Any, branch_directory: Path) -> None:
        self.api = api
        self.workspace = branch_directory / "memer-workspace"

    def start_episode(self, epstate: Any, env_runner: Any) -> None:
        self.api.start_new_episode(
            str(self.workspace),
            list(epstate.image_buffer[:-1]),
            str(env_runner.task_goal),
        )

    def step(self, epstate: Any) -> None:
        self.api.add_execution_frame(epstate.image_buffer[-1])

    def get_subgoal(
        self,
        count: int,
        current_subgoal: str | None,
        last_subgoal: str | None,
    ) -> tuple[str | None, bool]:
        del count, current_subgoal, last_subgoal
        return self.api.call(), False

    def end_episode(self, epstate: Any, success_flag: str) -> None:
        del epstate, success_flag
        if self.workspace.is_dir():
            shutil.rmtree(self.workspace)


class PatternLockPredictorFactory:
    """Construct the unchanged V1R1 PatternLock predictor from source receipts."""

    condition = "compiled_correct_public_rgb_closed_loop"

    def __init__(
        self,
        *,
        predictor_type: type[Any],
        specialist_config: Mapping[str, Any],
        source_rows: Mapping[int, Mapping[str, Any]],
        condition_rows: Mapping[int, Mapping[str, Any]],
    ) -> None:
        self.predictor_type = predictor_type
        self.specialist_config = dict(specialist_config)
        self.source_rows = {int(key): dict(value) for key, value in source_rows.items()}
        self.condition_rows = {
            int(key): dict(value) for key, value in condition_rows.items()
        }

    def __call__(
        self, branch_directory: Path, request: IntegratedBranchRequest
    ) -> Any:
        del branch_directory
        if request.task_id != "PatternLock":
            raise ValueError("PatternLock specialist was routed to another task")
        return self.predictor_type(
            config=self.specialist_config,
            condition=self.condition,
            episode=request.episode,
            source_row=self.source_rows[request.episode],
            source_rows=self.source_rows,
            expected=self.condition_rows[request.episode][self.condition],
        )
