from parallax.data import universe


def test_live_book_and_cyber_basket():
    live, cyber = universe.live_book(), universe.basket("cybersecurity")
    assert "MBLY" in live and "NVDA" in live
    assert {"CRWD", "PANW", "ZS", "OKTA"} <= set(cyber)
    assert "CYBR" not in cyber and "CYBR" in universe.basket("cybersecurity", include_verify=True)
    assert "DGS10" in universe.rates()["fred_series"]


def test_yaml_boolean_tickers_are_rejected(tmp_path):
    import pytest
    p = tmp_path / "u.yaml"
    p.write_text("sectors:\n  semis: [NVDA, ON]\n")
    with pytest.raises(ValueError, match="quote"):
        universe.live_book(p)


def test_on_semiconductor_is_a_ticker():
    assert "ON" in universe.live_book() and "TRUE" not in universe.live_book()
