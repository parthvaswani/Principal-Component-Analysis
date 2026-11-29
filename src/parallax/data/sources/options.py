"""Daily option-chain snapshots from yfinance (e.g. TLT, IEF), kept from today forward.

Free sources have no historical option data, so the only way to get a point-in-time implied-vol
history is to save a snapshot every day. known_time = when we downloaded it. Yahoo's
impliedVolatility is kept for reference only; Phase 6 recomputes IVs from mid prices.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

DEFAULT_UNDERLYINGS = ["TLT", "IEF"]


def chain_rows(ticker: str, expiry: str, calls, puts, underlying: float | None, retrieved_at: datetime) -> pl.DataFrame:
    out = []
    for right, df in (("C", calls), ("P", puts)):
        for r in df.to_dict("records"):
            bid, ask = float(r.get("bid") or 0), float(r.get("ask") or 0)
            ltd = r.get("lastTradeDate")
            out.append({
                "ticker": ticker, "expiry": date.fromisoformat(expiry), "right": right,
                "contract": r["contractSymbol"], "strike": float(r["strike"]),
                "bid": bid, "ask": ask, "mid": (bid + ask) / 2 if bid > 0 and ask > 0 else None,
                "last": float(r.get("lastPrice") or 0), "volume": float(r.get("volume") or 0),
                "open_interest": float(r.get("openInterest") or 0),
                "yahoo_iv": float(r.get("impliedVolatility") or 0),
                "last_trade": ltd.to_pydatetime().astimezone(UTC) if ltd is not None else None,
                "underlying": underlying, "known_time": retrieved_at,
            })
    return pl.DataFrame(out, schema={
        "ticker": pl.Utf8, "expiry": pl.Date, "right": pl.Utf8, "contract": pl.Utf8, "strike": pl.Float64,
        "bid": pl.Float64, "ask": pl.Float64, "mid": pl.Float64, "last": pl.Float64, "volume": pl.Float64,
        "open_interest": pl.Float64, "yahoo_iv": pl.Float64, "last_trade": pl.Datetime("us", "UTC"),
        "underlying": pl.Float64, "known_time": pl.Datetime("us", "UTC")})


def choose_expiries(expiries: list[str], today: date, near_days: int = 45, max_days: int = 400,
                    max_n: int = 20) -> list[str]:
    """All expiries within `near_days`, plus standard monthlies (third Friday) out to `max_days`.

    Taking only the first N expiries returns a cluster of weeklies and leaves no maturity past ~4
    weeks, so a 30-day constant-maturity vol cannot be interpolated.
    """
    out = []
    for e in sorted(expiries):
        d = date.fromisoformat(e)
        days = (d - today).days
        monthly = d.weekday() == 4 and 15 <= d.day <= 21
        if days <= near_days or (monthly and days <= max_days):
            out.append(e)
    return out[:max_n]


def snapshot(tickers: list[str], root: str | Path, n_expiries: int = 20) -> dict[str, int]:
    import yfinance as yf
    written: dict[str, int] = {}
    for t in tickers:
        now = datetime.now(UTC)
        tk = yf.Ticker(t)
        frames = []
        for exp in choose_expiries(list(tk.options), now.date(), max_n=n_expiries):
            ch = tk.option_chain(exp)
            und = ch.underlying.get("regularMarketPrice") if isinstance(ch.underlying, dict) else None
            frames.append(chain_rows(t.upper(), exp, ch.calls, ch.puts, und, now))
        if not frames:
            written[t] = 0
            continue
        df = pl.concat(frames)
        d = Path(root) / "options" / t.upper()
        d.mkdir(parents=True, exist_ok=True)
        df.write_parquet(d / f"{now:%Y%m%dT%H%M%SZ}.parquet")
        written[t] = df.height
    return written


def read_snapshots(root: str | Path, ticker: str, as_of: datetime) -> pl.DataFrame:
    files = sorted((Path(root) / "options" / ticker.upper()).glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in files]).filter(pl.col("known_time") <= as_of)
