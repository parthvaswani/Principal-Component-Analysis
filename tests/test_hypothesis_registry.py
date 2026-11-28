import json

import pytest

from parallax.backtest.registry import HypothesisRegistry


def test_register_persists_to_jsonl(tmp_path):
    p = tmp_path / "hyp.jsonl"
    rec = HypothesisRegistry(p).register("curve_pca", {"window": 250, "k": 3}, dataset="synthetic")
    lines = p.read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["name"] == "curve_pca" and row["params"] == {"window": 250, "k": 3}
    assert row["id"] == rec["id"] == 1 and row["dataset"] == "synthetic"


def test_survives_restart_and_counts_trials(tmp_path):
    p = tmp_path / "hyp.jsonl"
    HypothesisRegistry(p).register("curve_pca", {"window": 250, "k": 3})
    r2 = HypothesisRegistry(p)
    r2.register("curve_pca", {"k": 3, "window": 250})          # same params, different key order
    r2.register("curve_pca", {"window": 120, "k": 3})
    assert r2.count() == 3
    assert r2.trials("curve_pca") == 3
    assert r2.trials("curve_pca", {"window": 250, "k": 3}) == 2


def test_append_only_earlier_lines_unchanged(tmp_path):
    p = tmp_path / "hyp.jsonl"
    reg = HypothesisRegistry(p)
    reg.register("a", {"x": 1})
    before = p.read_bytes()
    reg.register("b", {"x": 2})
    assert p.read_bytes().startswith(before)
    for verb in ("delete", "remove", "update", "clear", "edit"):
        assert not hasattr(reg, verb)


def test_hash_chain_detects_tampering(tmp_path):
    p = tmp_path / "hyp.jsonl"
    reg = HypothesisRegistry(p)
    for i in range(3):
        reg.register("a", {"x": i})
    assert reg.verify()
    lines = p.read_text().splitlines()
    row = json.loads(lines[1]); row["params"]["x"] = 99
    lines[1] = json.dumps(row, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    assert not HypothesisRegistry(p).verify()


def test_deleting_a_line_breaks_chain(tmp_path):
    p = tmp_path / "hyp.jsonl"
    reg = HypothesisRegistry(p)
    for i in range(3):
        reg.register("a", {"x": i})
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert not HypothesisRegistry(p).verify()


def test_params_must_be_json(tmp_path):
    with pytest.raises(TypeError):
        HypothesisRegistry(tmp_path / "h.jsonl").register("a", {"x": object()})
