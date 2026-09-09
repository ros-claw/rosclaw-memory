from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest


MEMER_API = Path(
    "/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/"
    "examples/robomme/subgoal_prediction/qwenvl/api_memer_local.py"
)


def _load_memer_module(monkeypatch: pytest.MonkeyPatch) -> tuple[types.ModuleType, list[dict]]:
    calls: list[dict] = []

    class FakePtEngine:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    fake_swift = types.ModuleType("swift")
    fake_llm = types.ModuleType("swift.llm")
    fake_llm.PtEngine = FakePtEngine
    fake_llm.InferRequest = object
    fake_llm.RequestConfig = object
    fake_swift.llm = fake_llm
    monkeypatch.setitem(sys.modules, "swift", fake_swift)
    monkeypatch.setitem(sys.modules, "swift.llm", fake_llm)

    spec = importlib.util.spec_from_file_location("attempt4_api_memer", MEMER_API)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def test_local_base_model_binding_is_passed_directly_to_ptengine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local_model = tmp_path / "qwen-base"
    local_model.mkdir()
    monkeypatch.setenv("ROBOMME_QWEN3_VL_BASE_MODEL", str(local_model))
    module, calls = _load_memer_module(monkeypatch)

    module.Qwen3VLModelMemER(adapter_path="/frozen/adapter")

    assert len(calls) == 1
    assert calls[0]["model_id_or_path"] == os.path.realpath(local_model)
    assert calls[0]["adapters"] == ["/frozen/adapter"]


@pytest.mark.parametrize("value", ["relative/model", "/missing/qwen-model"])
def test_explicit_local_binding_fails_closed_when_not_an_existing_absolute_directory(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("ROBOMME_QWEN3_VL_BASE_MODEL", value)
    module, calls = _load_memer_module(monkeypatch)

    with pytest.raises(FileNotFoundError, match="existing absolute directory"):
        module.Qwen3VLModelMemER(adapter_path="/frozen/adapter")

    assert calls == []


def test_unset_binding_preserves_original_remote_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ROBOMME_QWEN3_VL_BASE_MODEL", raising=False)
    module, calls = _load_memer_module(monkeypatch)

    module.Qwen3VLModelMemER(adapter_path="/frozen/adapter")

    assert calls[0]["model_id_or_path"] == "Qwen/Qwen3-VL-4B-Instruct"
