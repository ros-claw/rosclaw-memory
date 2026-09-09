from __future__ import annotations

import ast
import inspect
import json
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_integrated_full16_live_integrity import audit  # noqa: E402
from rosclaw_memory.contracts.evidence import canonical_sha256  # noqa: E402


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    output = tmp_path / "output"
    freeze = tmp_path / "execution.json"
    freeze.write_text('{"frozen":true}\n')
    freeze_hash = sha256(freeze.read_bytes()).hexdigest()
    mapping = tmp_path / "mapping.json"
    _write(
        mapping,
        {"mapping": {"BinFill": "memer", **{f"Task{i}": "framesamp" for i in range(15)}}},
    )
    branch = output / "branches/BinFill/seed-7/episode-00"
    trace = branch / "trace.jsonl"
    video = branch / "videos/rollout.mp4"
    trace.parent.mkdir(parents=True, exist_ok=True)
    video.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text("{}\n")
    video.write_bytes(b"video")
    provider = {
        "schema_version": "rosclaw_memory.robomme_provider_receipt.v1",
        "branch_id": "BinFill:0:7",
        "dataset": "test",
        "provider_id": "memer",
        "success": True,
        "outcome": "success",
        "steps": 1,
        "trace_path": "trace.jsonl",
        "trace_sha256": sha256(trace.read_bytes()).hexdigest(),
        "video_path": "videos/rollout.mp4",
        "video_sha256": sha256(video.read_bytes()).hexdigest(),
        "forbidden_state_access_count": 0,
        "retry_count": 0,
        "replacement_count": 0,
    }
    provider["provider_receipt_sha256"] = canonical_sha256(provider)
    _write(branch / "PROVIDER.json", provider)
    route = {
        "decision": "bypass",
        "provider_id": "memer",
        "specialist_id": None,
        "authority_receipt_hash": "a" * 64,
        "authority_reason": "test",
    }
    consumed = {
        "schema_version": "rosclaw_memory.integrated_branch_consumed.v1",
        "branch_id": "BinFill:0:7",
        "request": {"task_id": "BinFill", "episode": 0, "rollout_seed": 7},
        "route": route,
        "execution_binding_sha256": freeze_hash,
        "outcomes_visible_before_consumption": 0,
        "retry_authorized": False,
        "replacement_authorized": False,
    }
    _write(branch / "CONSUMED.json", consumed)
    result = {
        "schema_version": "rosclaw_memory.robomme_provider_result.v1",
        "branch_id": "BinFill:0:7",
        "provider_id": "memer",
        "success": True,
        "steps": 1,
        "trace_sha256": provider["trace_sha256"],
        "video_sha256": provider["video_sha256"],
        "provider_receipt_sha256": provider["provider_receipt_sha256"],
        "forbidden_state_access_count": 0,
        "retry_count": 0,
        "replacement_count": 0,
    }
    terminal = {
        "schema_version": "rosclaw_memory.integrated_branch_execution.v1",
        "branch_id": "BinFill:0:7",
        "provider_id": "memer",
        "authority_receipt_hash": "a" * 64,
        "execution_binding_sha256": freeze_hash,
        "result": result,
    }
    terminal["execution_receipt_hash"] = canonical_sha256(terminal)
    _write(branch / "TERMINAL.json", terminal)
    _write(
        output / "receipts/seed-7/BinFill/episode-00.json",
        {
            "branch_id": "BinFill:0:7",
            "task_id": "BinFill",
            "episode": 0,
            "rollout_seed": 7,
            "route": route,
            "execution_receipt_hash": terminal["execution_receipt_hash"],
            "success": True,
            "technical_error": None,
        },
    )
    return output, freeze, mapping, trace


def test_live_integrity_passes_without_scientific_metrics(tmp_path: Path) -> None:
    output, freeze, mapping, _ = _fixture(tmp_path)
    result = audit(output, execution_freeze=freeze, mapping_path=mapping)
    assert result["status"] == "PASS_LIVE_INTEGRITY"
    assert result["valid_at_snapshot"] is True
    assert result["terminal_receipts_checked"] == 1
    assert result["scientific_outcome_values_interpreted_or_aggregated"] == 0
    assert result["scientific_metrics_computed"] == []


def test_live_integrity_detects_artifact_tampering(tmp_path: Path) -> None:
    output, freeze, mapping, trace = _fixture(tmp_path)
    trace.write_text('{"tampered":true}\n')
    result = audit(output, execution_freeze=freeze, mapping_path=mapping)
    assert result["status"] == "FAIL_CLOSED_LIVE_INTEGRITY"
    assert result["valid_at_snapshot"] is False
    assert any("trace_hash" in issue for issue in result["integrity_issues"])


def test_auditor_does_not_access_named_scientific_outcome_fields() -> None:
    tree = ast.parse(inspect.getsource(audit))
    forbidden = {"success", "outcome"}
    accessed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant):
                if node.args[0].value in forbidden:
                    accessed.add(str(node.args[0].value))
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if node.slice.value in forbidden:
                accessed.add(str(node.slice.value))
    assert accessed == set()
