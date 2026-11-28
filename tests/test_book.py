from pathlib import Path

from parallax.pm.book import load_book

EXAMPLE = Path(__file__).parents[1] / "config" / "book.example.yaml"


def test_example_book_loads_as_15k_flat_book():
    pf = load_book(EXAMPLE)
    assert pf.nav == 15_000.0 and pf.positions == {}
    assert pf.high_water_mark == 15_000.0 and pf.day_start_nav == 15_000.0


def test_book_with_positions(tmp_path):
    p = tmp_path / "book.yaml"
    p.write_text("cash: 10000\npositions: {MBLY: 100, AUR: -200}\nprices: {MBLY: 12.5, AUR: 6.0}\n"
                 "high_water_mark: 15000\nday_start_nav: 9900\n")
    pf = load_book(p)
    assert pf.nav == 10000 + 1250 - 1200
    assert pf.gross == 2450 and pf.net == 50
