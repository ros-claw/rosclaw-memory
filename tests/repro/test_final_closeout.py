"""Release-only gates; no simulator or optional PowerMem dependencies."""
import importlib.util
import json
from pathlib import Path
import tarfile
import io

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('final_closeout',ROOT/'scripts/build_final_closeout.py')
closeout=importlib.util.module_from_spec(spec)
spec.loader.exec_module(closeout)


def test_freeze_missing_public_file_fails_closed(tmp_path,monkeypatch):
    monkeypatch.setattr(closeout,'ROOT',tmp_path)
    freeze=tmp_path/'freeze.json'
    monkeypatch.setattr(closeout,'FREEZE',freeze)
    data={'science':{'public.json':'not-a-hash'},'paper':{},'release':{},'retained_locally':[]}
    freeze.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='public.json'):
        closeout.verify_freeze(public_only=True)


def test_private_absence_is_explicit_not_full_pass(tmp_path,monkeypatch):
    monkeypatch.setattr(closeout,'ROOT',tmp_path)
    freeze=tmp_path/'freeze.json'
    monkeypatch.setattr(closeout,'FREEZE',freeze)
    freeze.write_text(json.dumps({'science':{},'paper':{'paper/main.pdf':'hash'},
        'release':{},'retained_locally':['paper/main.pdf']}))
    assert closeout.verify_freeze(public_only=True)['status']=='PASS_PUBLIC_SUBSET'
    with pytest.raises(ValueError):
        closeout.verify_freeze()


def test_private_present_but_tampered_cannot_be_skipped(tmp_path,monkeypatch):
    monkeypatch.setattr(closeout,'ROOT',tmp_path)
    freeze=tmp_path/'freeze.json'
    monkeypatch.setattr(closeout,'FREEZE',freeze)
    (tmp_path/'private.json').write_text('{}')
    freeze.write_text(json.dumps({'science':{'private.json':'wrong'},'paper':{},
        'release':{},'retained_locally':['private.json']}))
    with pytest.raises(ValueError):
        closeout.verify_freeze(public_only=True)


def test_archive_metadata_is_deterministic(tmp_path,monkeypatch):
    monkeypatch.setattr(closeout,'ROOT',tmp_path)
    payload=tmp_path/'payload.json'
    payload.write_text('{}')
    first=closeout.archive_bytes([payload],{'SHA256SUMS':b'example\n'})
    payload.chmod(0o600)
    second=closeout.archive_bytes([payload],{'SHA256SUMS':b'example\n'})
    assert first==second
    with tarfile.open(fileobj=io.BytesIO(first),mode='r:gz') as tf:
        assert tf.getnames()==['payload.json','SHA256SUMS']
        assert all(m.uid==m.gid==m.mtime==0 and m.mode==0o644 for m in tf.getmembers())


def test_new_operator_guide_has_no_scores():
    guide=(ROOT/'repro/R3/R3_OPERATOR_README.md').read_text()
    for forbidden in ('140/150','142/150','93.33','94.67','3/23/35/43'):
        assert forbidden not in guide
    assert 'There is no score threshold' in guide
