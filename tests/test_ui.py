"""Smoke test: the Streamlit app renders every tab without raising."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[1] / "src" / "parallax" / "ui" / "app.py"


def test_app_renders_without_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(w.value for w in at.warning)
    assert "never places orders" in text.lower()


def _button(at, prefix):
    return next(b for b in at.button if b.label.startswith(prefix))


def test_curve_study_runs_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    _button(at, "Run study").click().run()
    assert not at.exception, at.exception
    from parallax.backtest.registry import HypothesisRegistry
    reg = HypothesisRegistry(tmp_path / "hypotheses.jsonl")
    assert reg.trials("curve_pca") == 1 and reg.verify()


def test_ticket_form_checks_and_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    _button(at, "Check ticket").click().run()
    assert not at.exception, at.exception
    assert any("thesis" in e.value for e in at.error)           # no thesis id -> rejected
    assert (tmp_path / "events.jsonl").read_text().count("pm.ticket_proposed") == 1


def test_data_tab_shows_status_and_caveats(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("survivorship" in str(df.value).lower() for df in at.dataframe)
