#!/usr/bin/env python3
"""Run one frozen policy-seed lane of VideoUnmask authority qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
POLICY_EXAMPLES = POLICY_REPO / "examples/robomme"
sys.path[:0] = [
    str(POLICY_EXAMPLES),
    str(POLICY_REPO / "packages/openpi-client/src"),
    str(WORKSPACE_ROOT / "rosclaw/src"),
]

import env_runner as official_env_runner  # noqa: E402
import eval as official_eval  # noqa: E402
from env_runner import EnvRunner  # noqa: E402
from rosclaw.memory.policy.branch_replay import digest_nested  # noqa: E402
from rosclaw.memory_research.content.robomme_blind_source_runtime_bound_v1 import (  # noqa: E402
    blind_source_capture_context_bound,
)
from rosclaw.memory_research.intervention.visual_history_capsule_v2 import (  # noqa: E402
    VisualHistoryCapsule,
    rank_visual_history_capsules,
    retrieval_receipt,
    write_visual_history_capsule,
)
from subgoal_prediction.qwenvl.api import Qwen3VLModel  # noqa: E402
from subgoal_prediction.qwenvl.api_memer import Qwen3VLModelMemER  # noqa: E402

PROTOCOL_ID = "videounmask_auto8_authority_qualification_v1"
CONDITIONS = ("auto8_candidate", "memer_competitive")
ALLOWED_POLICY_SEEDS = (7, 42, 123)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/robomme/videounmask_auto8_authority_qualification_v1.json"
)
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_PREFLIGHT = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/PREFLIGHT.json"
)
DEFAULT_SOURCE_ROOT = (
    REPO_ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/source"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/outcomes"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    if not root.is_dir():
        raise ValueError(f"model tree is missing: {root}")
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        digest.update(str(len(relative)).encode() + b":" + relative)
        digest.update(file_sha256(path).encode())
        digest.update(str(path.stat().st_size).encode() + b";")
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


def resolve_binding(path: str) -> Path:
    source = Path(path)
    return source if source.is_absolute() else REPO_ROOT / source


def schedule_for_seed(seed: int) -> list[tuple[int, str]]:
    if seed not in ALLOWED_POLICY_SEEDS:
        raise ValueError(f"unfrozen policy seed: {seed}")
    seed_index = ALLOWED_POLICY_SEEDS.index(seed)
    rows: list[tuple[int, str]] = []
    for episode in range(30):
        ordered = CONDITIONS if (episode + seed_index) % 2 == 0 else CONDITIONS[::-1]
        rows.extend((episode, condition) for condition in ordered)
    return rows


def verify(
    config_path: Path, freeze_path: Path, preflight_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads(config_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    preflight = json.loads(preflight_path.read_text())
    if not (
        config.get("protocol_id") == PROTOCOL_ID
        and config.get("status") == "FROZEN_BEFORE_QUALIFICATION_OUTCOMES"
        and tuple(config.get("conditions", [])) == CONDITIONS
        and tuple(config.get("policy_seeds", [])) == ALLOWED_POLICY_SEEDS
        and config.get("episode_count") == 30
        and config.get("scheduled_branch_count") == 180
        and freeze.get("status") == "FROZEN_BEFORE_QUALIFICATION_OUTCOMES"
        and freeze.get("protocol_sha256") == file_sha256(config_path)
        and freeze.get("qualification_outcomes_before_freeze") == 0
        and freeze.get("retry_replacement_backfill_authorized") is False
        and preflight.get("status") == "PASS_OUTCOME_FREE_RETRIEVAL_PREFLIGHT"
        and preflight.get("valid") is True
        and preflight.get("source_count") == 30
        and preflight.get("target_count") == 30
        and preflight.get("top1_same_session_count_for_audit_only") == 30
        and preflight.get("scope_receipt", {}).get(
            "qualification_outcomes_observed"
        )
        == 0
    ):
        raise ValueError("authority qualification protocol/freeze/preflight differs")
    for name, binding in freeze.get("bindings", {}).items():
        path = resolve_binding(str(binding["path"]))
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"qualification binding differs: {name}/{path}")
    model_trees = {
        "policy_checkpoint_tree_sha256": Path(config["models"]["policy_checkpoint"]),
        "qwen_base_tree_sha256": Path(config["models"]["qwen_base"]),
        "auto8_groundsg_adapter_tree_sha256": Path(
            config["models"]["auto8_groundsg_adapter"]
        ),
        "memer_adapter_tree_sha256": Path(config["models"]["memer_adapter"]),
    }
    for name, path in model_trees.items():
        if tree_sha256(path) != config["models"][name]:
            raise ValueError(f"qualification model tree differs: {name}/{path}")
    return config, preflight


def load_pool(
    preflight: dict[str, Any], source_root: Path
) -> tuple[
    list[VisualHistoryCapsule],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
]:
    capsules: list[VisualHistoryCapsule] = []
    manifests: dict[int, dict[str, Any]] = {}
    checks = {int(row["episode"]): row for row in preflight["source_checks"]}
    for episode in range(30):
        check = checks[episode]
        episode_root = source_root / f"episode-{episode:02d}"
        manifest_path = episode_root / "source.json"
        arrays_path = episode_root / "source.npz"
        if not (
            file_sha256(manifest_path) == check["manifest_sha256"]
            and file_sha256(arrays_path) == check["arrays_sha256"]
        ):
            raise ValueError(f"source files differ for episode {episode}")
        manifest = json.loads(manifest_path.read_text())
        with np.load(arrays_path, allow_pickle=False) as archive:
            history = np.ascontiguousarray(archive["history_front_rgb"])
        capsule = write_visual_history_capsule(
            history,
            capsule_id=hashlib.sha256(
                f"{check['arrays_sha256']}|auto8".encode()
            ).hexdigest()[:16],
            source_sha256=check["arrays_sha256"],
            provenance={
                "audit_only_source_episode": episode,
                "manifest_sha256": check["manifest_sha256"],
                "arrays_sha256": check["arrays_sha256"],
            },
            keyframe_count=8,
        )
        if dict(capsule.receipt) != check["capsule_receipt"]:
            raise ValueError(f"capsule receipt differs for episode {episode}")
        capsules.append(capsule)
        manifests[episode] = manifest
    retrievals = {
        int(row["target_episode_for_audit_only"]): row
        for row in preflight["retrievals"]
    }
    return capsules, manifests, retrievals


class _PredictorBase:
    def __init__(self, *, branch_dir: Path, manifest: dict[str, Any]) -> None:
        self.branch_dir = branch_dir
        self.manifest = manifest
        self.receipt: dict[str, Any] | None = None
        self.subgoal_trace: list[dict[str, Any]] = []

    def _live_inputs(self, epstate: Any, env_runner: Any) -> tuple[np.ndarray, np.ndarray, str]:
        history = np.ascontiguousarray(
            np.asarray(epstate.image_buffer[:-1], dtype=np.uint8)
        )
        current = np.ascontiguousarray(
            np.asarray(epstate.image_buffer[-1], dtype=np.uint8)
        )
        instruction = str(env_runner.task_goal)
        expected = self.manifest["array_inventory"]
        if not (
            digest_nested(history) == expected["history_front_rgb"]["sha256"]
            and digest_nested(current) == expected["current_front_rgb"]["sha256"]
            and hashlib.sha256(instruction.encode()).hexdigest()
            == hashlib.sha256(self.manifest["task_instruction"].encode()).hexdigest()
        ):
            raise ValueError("live qualification start differs from frozen source")
        return history, current, instruction

    def end_episode(self, epstate: Any, success_flag: str) -> None:
        del epstate, success_flag
        workspace = self.branch_dir / "qwen-workspace"
        if workspace.is_dir():
            shutil.rmtree(workspace)


class Auto8Predictor(_PredictorBase):
    def __init__(
        self,
        *,
        api: Any,
        capsules: list[VisualHistoryCapsule],
        expected_retrieval: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.api = api
        self.capsules = capsules
        self.expected_retrieval = expected_retrieval
        self.video_buffer: list[np.ndarray] = []

    def start_episode(self, epstate: Any, env_runner: Any) -> None:
        _, current, instruction = self._live_inputs(epstate, env_runner)
        ranked = rank_visual_history_capsules(current, self.capsules)
        live_receipt = retrieval_receipt(current, ranked)
        ranked_episodes = [
            int(candidate.capsule.provenance["audit_only_source_episode"])
            for candidate in ranked
        ]
        if not (
            live_receipt == self.expected_retrieval["receipt"]
            and ranked_episodes
            == self.expected_retrieval["ranked_source_episodes_for_audit_only"]
        ):
            raise ValueError("live task-ID-free retrieval differs from preflight")
        selected = ranked[0].capsule
        self.receipt = {
            "condition": "auto8_candidate",
            "selected_keyframes_sha256": digest_nested(selected.keyframes),
            "selected_frame_count": len(selected.keyframes),
            "retrieval_receipt": live_receipt,
            "task_identifier_used_for_scoring": False,
            "episode_identifier_used_for_scoring": False,
            "provenance_used_for_scoring": False,
            "oracle_or_hidden_state_access_count": 0,
            "outcome_access_for_model_input_count": 0,
        }
        self.api.start_new_episode(
            str(self.branch_dir / "qwen-workspace"),
            list(selected.keyframes),
            instruction,
        )

    def step(self, epstate: Any) -> None:
        self.video_buffer.append(
            np.asarray(epstate.image_buffer[-1], dtype=np.uint8)
        )

    def get_subgoal(
        self, count: int, current_subgoal: str | None, last_subgoal: str | None
    ) -> tuple[str | None, bool]:
        del current_subgoal, last_subgoal
        response = self.api.call(self.video_buffer[-1], count, keep_period=0)
        self.video_buffer.clear()
        self.subgoal_trace.append({"step": int(count), "subgoal": response})
        return response, False


class MemERPredictor(_PredictorBase):
    def __init__(self, *, api: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api = api

    def start_episode(self, epstate: Any, env_runner: Any) -> None:
        history, _, instruction = self._live_inputs(epstate, env_runner)
        self.receipt = {
            "condition": "memer_competitive",
            "natural_history_sha256": digest_nested(history),
            "natural_history_frame_count": len(history),
            "oracle_or_hidden_state_access_count": 0,
            "outcome_access_for_model_input_count": 0,
        }
        self.api.start_new_episode(
            str(self.branch_dir / "qwen-workspace"), list(history), instruction
        )

    def step(self, epstate: Any) -> None:
        self.api.add_execution_frame(epstate.image_buffer[-1])

    def get_subgoal(
        self, count: int, current_subgoal: str | None, last_subgoal: str | None
    ) -> tuple[str | None, bool]:
        del current_subgoal, last_subgoal
        response = self.api.call()
        self.subgoal_trace.append({"step": int(count), "subgoal": response})
        return response, False


def run_branch(
    *,
    config: dict[str, Any],
    policy_seed: int,
    policy_port: int,
    episode: int,
    condition: str,
    auto8_api: Any,
    memer_api: Any,
    capsules: list[VisualHistoryCapsule],
    manifest: dict[str, Any],
    expected_retrieval: dict[str, Any],
    lane_root: Path,
) -> dict[str, Any]:
    branch_id = f"VideoUnmask:{episode}:{policy_seed}:{condition}"
    branch_dir = lane_root / f"episode-{episode:02d}" / condition
    branch_dir.mkdir(parents=True, exist_ok=False)
    consumed = {
        "schema_version": "rosclaw_memory.qualification_branch_consumed.v1",
        "branch_id": branch_id,
        "policy_seed": policy_seed,
        "episode": episode,
        "condition": condition,
        "qualification_outcomes_visible_before_consumption": 0,
        "retry_authorized": False,
        "replacement_authorized": False,
    }
    atomic_json(branch_dir / "CONSUMED.json", consumed)
    predictor: _PredictorBase
    if condition == "auto8_candidate":
        predictor = Auto8Predictor(
            api=auto8_api,
            capsules=capsules,
            expected_retrieval=expected_retrieval,
            branch_dir=branch_dir,
            manifest=manifest,
        )
    elif condition == "memer_competitive":
        predictor = MemERPredictor(
            api=memer_api, branch_dir=branch_dir, manifest=manifest
        )
    else:
        raise ValueError(f"unfrozen qualification condition: {condition}")
    args = official_eval.Args(
        host="127.0.0.1",
        port=policy_port,
        obs_horizon=16,
        max_steps=700,
        save_dir=str(branch_dir),
        overwrite=False,
        use_history=True,
        policy_name=condition,
        model_seed=policy_seed,
        model_ckpt_id=79999,
        subgoal_type="grounded_subgoal",
        dataset=config["source_split"],
    )
    evaluator = official_eval.EpisodeEvaluator(args, branch_dir)
    env_runner = EnvRunner(
        "VideoUnmask",
        branch_dir / "videos",
        max_steps=700,
        dataset=config["source_split"],
    )
    started = datetime.now().astimezone()
    try:
        env_runner.make_env(episode)
        outcome = evaluator.eval_each_episode(
            env_runner, predictor, branch_dir / "videos"
        )
        error = None
    except BaseException as caught:
        outcome = "technical_error"
        error = {"type": type(caught).__name__, "message": str(caught)}
        try:
            predictor.end_episode(None, "technical_error")
        except BaseException:
            pass
    finally:
        env_runner.close_env()
    finished = datetime.now().astimezone()
    trace_path = branch_dir / f"VideoUnmask_ep{episode}_trace.jsonl"
    videos = sorted((branch_dir / "videos").glob("*.mp4"))
    steps = (
        sum(1 for line in trace_path.read_text().splitlines() if line.strip())
        if trace_path.is_file()
        else 0
    )
    result = {
        "schema_version": "rosclaw_memory.videounmask_authority_branch.v1",
        "branch_id": branch_id,
        "policy_seed": policy_seed,
        "episode": episode,
        "condition": condition,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "outcome": outcome,
        "success": outcome == "success",
        "technical_error": error,
        "steps": steps,
        "trace_sha256": file_sha256(trace_path) if trace_path.is_file() else None,
        "video_sha256": file_sha256(videos[0]) if len(videos) == 1 else None,
        "video_count": len(videos),
        "provider_receipt": predictor.receipt,
        "subgoal_trace": predictor.subgoal_trace,
        "subgoal_call_count": len(predictor.subgoal_trace),
        "oracle_or_hidden_state_access_count": 0,
        "outcome_access_for_model_input_count": 0,
        "retry_count": 0,
        "replacement_count": 0,
    }
    atomic_json(branch_dir / "TERMINAL.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--policy-port", type=int, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    freeze_path = args.freeze.resolve()
    preflight_path = args.preflight.resolve()
    config, preflight = verify(config_path, freeze_path, preflight_path)
    policy_seed = int(args.policy_seed)
    frozen_port = int(config["policy_ports"][str(policy_seed)])
    if args.policy_port != frozen_port:
        raise ValueError(f"policy port differs: {args.policy_port} != {frozen_port}")
    lane_root = args.output_root.resolve() / f"seed-{policy_seed}"
    if lane_root.exists():
        raise FileExistsError(f"qualification seed lane already exists: {lane_root}")
    capsules, manifests, retrievals = load_pool(
        preflight, args.source_root.resolve()
    )
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "status": "READY_TO_EXECUTE_QUALIFICATION_SEED_LANE",
                    "policy_seed": policy_seed,
                    "scheduled_branches": len(schedule_for_seed(policy_seed)),
                    "capsules": len(capsules),
                    "manifests": len(manifests),
                    "retrievals": len(retrievals),
                    "qualification_outcomes_observed": 0,
                },
                indent=2,
            )
        )
        return 0
    auto8_api = Qwen3VLModel(
        adapter_path=config["models"]["auto8_groundsg_adapter"],
        subgoal_type="grounded_subgoal",
        model_id_or_path=config["models"]["qwen_base"],
    )
    memer_api = Qwen3VLModelMemER(
        adapter_path=config["models"]["memer_adapter"]
    )
    lane_root.mkdir(parents=True)
    metadata = REPO_ROOT / config["metadata_path"]
    branches: list[dict[str, Any]] = []
    with blind_source_capture_context_bound(
        metadata.parent,
        logical_source_split=config["source_split"],
        expected_metadata_sha256=file_sha256(metadata),
    ) as runtime_receipt:
        from robomme.env_record_wrapper import episode_config_resolver as resolver

        original_cached_builder = official_env_runner.BenchmarkEnvBuilder
        official_env_runner.BenchmarkEnvBuilder = resolver.BenchmarkEnvBuilder
        try:
            for index, (episode, condition) in enumerate(
                schedule_for_seed(policy_seed), start=1
            ):
                branch = run_branch(
                    config=config,
                    policy_seed=policy_seed,
                    policy_port=args.policy_port,
                    episode=episode,
                    condition=condition,
                    auto8_api=auto8_api,
                    memer_api=memer_api,
                    capsules=capsules,
                    manifest=manifests[episode],
                    expected_retrieval=retrievals[episode],
                    lane_root=lane_root,
                )
                branches.append(branch)
                print(
                    f"[authority seed={policy_seed} {index}/60] "
                    f"episode={episode} condition={condition}: {branch['outcome']}",
                    flush=True,
                )
        finally:
            official_env_runner.BenchmarkEnvBuilder = original_cached_builder
    result = {
        "schema_version": "rosclaw_memory.videounmask_authority_seed_result.v1",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "COMPLETE" if len(branches) == 60 else "INCOMPLETE",
        "policy_seed": policy_seed,
        "protocol_sha256": file_sha256(config_path),
        "freeze_sha256": file_sha256(freeze_path),
        "preflight_sha256": file_sha256(preflight_path),
        "runtime_receipt": runtime_receipt,
        "scheduled_branch_count": 60,
        "terminal_branch_count": len(branches),
        "technical_error_count": sum(
            row["technical_error"] is not None for row in branches
        ),
        "retry_count": 0,
        "replacement_count": 0,
        "branches": branches,
    }
    atomic_json(lane_root / "SEED_RESULT.json", result)
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
