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


def test_equity_rv_live_on_synthetic_universe(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from equity_helpers import business_days, factor_market, price_rows, prices_from_returns

    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    names = universe.live_book()
    R, _, _ = factor_market(T=320, N=len(names), seed=2)
    days = business_days(321)
    from datetime import UTC, datetime
    SeriesStore(tmp_path / "data").append("prices_yf", price_rows(prices_from_returns(R), names, days),
                                          source="t", retrieved_at=datetime(2030, 1, 1, tzinfo=UTC))
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    _button(at, "Compute relative value").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert "research.signal_computed" in (tmp_path / "events.jsonl").read_text()


def test_backtest_tab_runs_on_synthetic_universe(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from datetime import UTC, datetime

    from equity_helpers import business_days, factor_market
    from test_backtest import ohlc_rows

    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    names = universe.live_book()
    R, _, _ = factor_market(T=300, N=len(names), seed=2)
    import numpy as np
    C = 50 * np.exp(np.vstack([np.zeros(len(names)), np.cumsum(R, axis=0)]))
    SeriesStore(tmp_path / "data").append("prices_yf", ohlc_rows(C, names, business_days(301)), source="t",
                                          retrieved_at=datetime(2030, 1, 1, tzinfo=UTC))
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    _button(at, "Run backtest").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert (tmp_path / "backtests.jsonl").exists() and "pca_rv_backtest" in (tmp_path / "hypotheses.jsonl").read_text()


def test_fixed_income_tab_with_stored_curve(tmp_path, monkeypatch):
    from datetime import UTC, date, datetime, timedelta

    import polars as pl

    from parallax.data.series_store import SeriesStore
    from parallax.fixed_income.synthetic import make_curve
    labels = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
    y = make_curve(T=600)
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(600)]
    rows = [(f"UST_PAR_{lab}", d, float(y[i, j]), datetime(2030, 1, 1, tzinfo=UTC))
            for i, d in enumerate(days) for j, lab in enumerate(labels)]
    SeriesStore(tmp_path / "data").append("treasury_par", pl.DataFrame(
        rows, schema=["series", "obs_date", "value", "known_time"], orient="row"), source="t",
        retrieved_at=datetime(2030, 1, 1, tzinfo=UTC))
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("research only" in w.value.lower() for w in at.warning)
    assert any(m.label == "Clean" for m in at.metric)


def test_vol_tab_with_synthetic_snapshot(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_vol_compare import _store
    _store(tmp_path / "data")
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    _button(at, "Record vol").click().run()
    assert any("source" in e.value.lower() for e in at.error)          # empty source is refused


def test_research_tab_lists_point_in_time_docs_without_calling_the_api(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from parallax.data.docstore import DocStore
    from parallax.data.pit_store import Doc
    DocStore(tmp_path / "data").add([
        Doc("sec:x:business", "AEVA", "10-K", datetime(2026, 3, 1, tzinfo=UTC), "We sell FMCW lidar.", "business"),
        Doc("gdelt:1", "AEVA", "headline", datetime(2026, 3, 2, tzinfo=UTC), "Aeva wins deal", "headline",
            "Aeva wins deal", "https://example.com/a")])
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    assert _button(at, "Write thesis").disabled                       # needs the cost acknowledgement


def test_quant_lab_and_ticket_tab_render_without_api(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    assert _button(at, "Propose (paid)").disabled
    assert not any(c.label == "Red-team review done" for c in at.checkbox)   # status comes from the log now


def test_brief_is_first_tab_and_queue_journal_render(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    assert at.tabs[0].label == "Brief"
    assert any("morning brief" in m.value.lower() for m in at.markdown)
    _button(at, "Build drafts").click().run()
    assert not at.exception, at.exception


def test_book_editor_saves_and_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("PARALLAX_DATA_DIR", str(tmp_path / "data"))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    box = next(t for t in at.text_area if t.label.startswith("Positions"))
    box.set_value("AEVA 100 12.5")
    _button(at, "Save book").click().run()
    assert not at.exception, at.exception
    assert "AEVA" in (tmp_path / "book.yaml").read_text()
    assert "pm.book_snapshot" in (tmp_path / "events.jsonl").read_text()
