"""Attention mode for checkpoints without an attention_version field (issue #106)."""
import os

import pytest
import torch

from equitraj.layers import (
    ATTENTION_VERSION_ENV,
    MissingAttentionVersion,
    resolve_attention_version,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V0_RELEASE = os.path.join(ROOT, "checkpoints", "argon_flow_v0.pt")


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ATTENTION_VERSION_ENV, raising=False)


def _snapshot(tmp_path):
    ck = {"model": {}, "step": 4000, "cfg": {"model": {"head": "flow"}}}
    path = tmp_path / "step004000.pt"
    torch.save(ck, path)
    return ck, str(path)


def test_training_snapshot_without_field_raises(tmp_path):
    ck, path = _snapshot(tmp_path)
    with pytest.raises(MissingAttentionVersion, match="--attention-version"):
        resolve_attention_version(ck, source=path)


@pytest.mark.parametrize("mode", ["v0", "v1"])
def test_override_and_env_pick_the_mode(tmp_path, monkeypatch, mode):
    ck, path = _snapshot(tmp_path)
    assert resolve_attention_version(ck, source=path, override=mode) == mode
    monkeypatch.setenv(ATTENTION_VERSION_ENV, mode)
    assert resolve_attention_version(ck, source=path) == mode


def test_bad_override_is_rejected(tmp_path):
    ck, path = _snapshot(tmp_path)
    with pytest.raises(ValueError):
        resolve_attention_version(ck, source=path, override="v2")


def test_explicit_field_still_wins(tmp_path):
    ck, path = _snapshot(tmp_path)
    ck["attention_version"] = "v1"
    assert resolve_attention_version(ck, source=path) == "v1"
    ck2 = {"model": {}, "step": 1, "cfg": {"model": {"attention_version": "v0"}}}
    assert resolve_attention_version(ck2, source=path) == "v0"


@pytest.mark.skipif(not os.path.isfile(V0_RELEASE), reason="release checkpoint not present")
def test_v0_release_still_loads_as_v0(capsys):
    ck = torch.load(V0_RELEASE, map_location="cpu", weights_only=False)
    assert "attention_version" not in ck
    assert resolve_attention_version(ck, source=V0_RELEASE) == "v0"
    assert "WARNING" not in capsys.readouterr().err


def test_unknown_field_less_export_warns_and_uses_v0(tmp_path, capsys):
    path = tmp_path / "other_export.pt"
    ck = {"model_cfg": {}, "train_step": 1}
    torch.save(ck, path)
    assert resolve_attention_version(ck, source=str(path)) == "v0"
    assert "no attention_version field" in capsys.readouterr().err


def test_select_and_evaluate_use_the_same_resolver():
    import inspect

    import scripts.rank_snapshots as rank
    import scripts.select_checkpoint as sel
    from equitraj import evaluation

    for mod in (sel, rank, evaluation):
        assert "resolve_attention_version" in inspect.getsource(mod)
    assert "attention_version" in inspect.signature(evaluation.load_model).parameters
