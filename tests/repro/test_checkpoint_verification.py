from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.verify_checkpoint import canonical_sha256, legacy_root_sha256, verify_checkpoint


def make_manifest(tmp_path: Path) -> tuple[Path, Path]:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "a.bin").write_bytes(b"alpha")
    (checkpoint / "nested").mkdir()
    (checkpoint / "nested/b.bin").write_bytes(b"beta")
    files = []
    for name in ("a.bin", "nested/b.bin"):
        payload = (checkpoint / name).read_bytes()
        files.append(
            {
                "name": name,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    source = tmp_path / "model.json"
    source.write_text(
        json.dumps({"files": files, "tree_sha256": canonical_sha256(files)}),
        encoding="utf-8",
    )
    wrapper = tmp_path / "wrapper.json"
    wrapper.write_text(
        json.dumps(
            {
                "source_manifest": str(source),
                "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "expected_file_count": 2,
                "expected_total_bytes": 9,
                "canonical_content_set_sha256": {"value": canonical_sha256(files)},
                "legacy_relpath_sha_root": {"value": legacy_root_sha256(files)},
            }
        ),
        encoding="utf-8",
    )
    return wrapper, checkpoint


def test_exact_tree_passes(tmp_path: Path) -> None:
    wrapper, checkpoint = make_manifest(tmp_path)
    receipt = verify_checkpoint(wrapper, checkpoint)
    assert receipt["status"] == "PASS"
    assert receipt["files_expected"] == receipt["files_found"] == 2
    assert receipt["hash_matches"] == 2
    assert receipt["execution_authorized"] is True


def test_extra_file_fails_closed(tmp_path: Path) -> None:
    wrapper, checkpoint = make_manifest(tmp_path)
    (checkpoint / "old_result.json").write_text("{}", encoding="utf-8")
    receipt = verify_checkpoint(wrapper, checkpoint)
    assert receipt["status"] == "FAIL"
    assert receipt["extra"] == ["old_result.json"]


def test_missing_or_changed_file_fails_closed(tmp_path: Path) -> None:
    wrapper, checkpoint = make_manifest(tmp_path)
    (checkpoint / "a.bin").write_bytes(b"ALPHA")
    (checkpoint / "nested/b.bin").unlink()
    receipt = verify_checkpoint(wrapper, checkpoint)
    assert receipt["status"] == "FAIL"
    assert receipt["missing"] == ["nested/b.bin"]
    assert "sha256 mismatch: a.bin" in receipt["errors"]
