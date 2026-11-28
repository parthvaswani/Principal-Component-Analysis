from parallax.data import universe


def test_live_book_and_cyber_basket():
    live, cyber = universe.live_book(), universe.basket("cybersecurity")
    assert "MBLY" in live and "NVDA" in live
    assert {"CRWD", "PANW", "ZS", "OKTA"} <= set(cyber)
    assert "CYBR" not in cyber and "CYBR" in universe.basket("cybersecurity", include_verify=True)
    assert "DGS10" in universe.rates()["fred_series"]
