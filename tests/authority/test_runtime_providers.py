from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rosclaw_memory.authority import MemoryAuthorityDecision
from rosclaw_memory.integrations.robomme import (
    EpisodeProviderConfig,
    EpisodeRolloutProvider,
    IntegratedBranchRequest,
    PatternLockPredictorFactory,
    ProviderRoute,
)


@dataclass
class FakeArgs:
    host: str
    port: int
    obs_horizon: int
    max_steps: int
    save_dir: str
    overwrite: bool
    use_history: bool
    policy_name: str
    model_seed: int
    model_ckpt_id: int
    subgoal_type: str | None
    dataset: str


class FakeEnv:
    closed = False

    def __init__(self, task, videos, max_steps, dataset):  # noqa: ANN001
        self.task = task
        self.videos = Path(videos)
        self.max_steps = max_steps
        self.dataset = dataset

    def make_env(self, episode):  # noqa: ANN001
        self.episode = episode

    def close_env(self):
        self.closed = True


class FakeEvaluator:
    def __init__(self, args, save_dir):  # noqa: ANN001
        self.args = args
        self.save_dir = Path(save_dir)

    def eval_each_episode(self, env, predictor, video_dir):  # noqa: ANN001
        del predictor
        trace = self.save_dir / f"{env.task}_ep{env.episode}_trace.jsonl"
        trace.write_text('{"step": 1}\n{"step": 2}\n')
        Path(video_dir).mkdir(parents=True)
        (Path(video_dir) / "terminal.mp4").write_bytes(b"video")
        return "success"


def request(task: str = "MoveCube") -> IntegratedBranchRequest:
    return IntegratedBranchRequest(
        task_id=task,
        episode=3,
        rollout_seed=7,
        context_session_id="same",
        memory_session_id="same",
    )


def route(provider_id: str = "memer") -> ProviderRoute:
    return ProviderRoute(
        decision=MemoryAuthorityDecision.BYPASS,
        provider_id=provider_id,
        specialist_id=None,
        authority_receipt_hash="a" * 64,
        authority_reason="test",
    )


def test_episode_provider_emits_content_addressed_terminal_artifacts(
    tmp_path: Path,
) -> None:
    provider = EpisodeRolloutProvider(
        config=EpisodeProviderConfig(
            provider_id="memer",
            policy_port=8001,
            policy_seed=7,
            policy_name="test",
            maximum_steps=1300,
            subgoal_type="grounded_subgoal",
        ),
        args_type=FakeArgs,
        evaluator_type=FakeEvaluator,
        env_runner_type=FakeEnv,
        predictor_factory=lambda branch, branch_request: object(),
    )
    result = provider.run_branch(request(), route(), tmp_path)
    assert result.success is True
    assert result.steps == 2
    receipt = json.loads((tmp_path / "PROVIDER.json").read_text())
    assert receipt["provider_id"] == "memer"
    assert receipt["forbidden_state_access_count"] == 0
    assert receipt["retry_count"] == 0
    assert len(receipt["trace_sha256"]) == 64
    assert len(receipt["video_sha256"]) == 64


def test_episode_provider_rejects_seed_or_route_mismatch(tmp_path: Path) -> None:
    provider = EpisodeRolloutProvider(
        config=EpisodeProviderConfig(
            provider_id="framesamp",
            policy_port=8001,
            policy_seed=42,
            policy_name="test",
            maximum_steps=1300,
        ),
        args_type=FakeArgs,
        evaluator_type=FakeEvaluator,
        env_runner_type=FakeEnv,
        predictor_factory=lambda branch, branch_request: object(),
    )
    try:
        provider.run_branch(request(), route("framesamp"), tmp_path)
    except ValueError as error:
        assert "seed" in str(error)
    else:
        raise AssertionError("provider accepted a branch from another seed lane")


class FakePatternPredictor:
    def __init__(self, **kwargs):  # noqa: ANN003
        self.kwargs = kwargs


def test_patternlock_factory_uses_only_frozen_episode_source() -> None:
    factory = PatternLockPredictorFactory(
        predictor_type=FakePatternPredictor,
        specialist_config={"frozen": True},
        source_rows={3: {"episode": 3}},
        condition_rows={
            3: {
                "compiled_correct_public_rgb_closed_loop": {"subgoals": ["a"]}
            }
        },
    )
    predictor = factory(Path("unused"), request(task="PatternLock"))
    assert predictor.kwargs["episode"] == 3
    assert predictor.kwargs["source_row"] == {"episode": 3}
    assert predictor.kwargs["expected"] == {"subgoals": ["a"]}
