from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import typer

from parallax.risk.killswitch import KillSwitch

app = typer.Typer(help="parallax: single-PM pod research system. Proposes tickets; you place trades.")

STATE = Path(os.environ.get("PARALLAX_STATE_DIR", "state"))


def _book_path() -> Path:
    p = STATE / "book.yaml"
    return p if p.exists() else Path("config/book.example.yaml")


@app.command("init-db")
def init_db() -> None:
    """Apply SQL migrations (optional Postgres backend)."""
    import psycopg
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        for f in sorted(Path("db/migrations").glob("*.sql")):
            conn.execute(f.read_text())
            typer.echo(f"applied {f.name}")


@app.command()
def brief() -> None:
    """Print the morning brief."""
    from parallax.pm.morning_brief import build
    typer.echo(build())


@app.command()
def kill(reason: str) -> None:
    """Engage the kill switch: every new-risk ticket is rejected until released."""
    KillSwitch(STATE / "KILL").engage(reason)
    typer.echo("KILL SWITCH ENGAGED")


@app.command()
def release() -> None:
    """Release the kill switch (deliberate, manual, CLI only)."""
    KillSwitch(STATE / "KILL").release()
    typer.echo("released")


@app.command("ticket-check")
def ticket_check(symbol: str, side: str, qty: float, price: float,
                 thesis_id: str = typer.Option(None, help="thesis this ticket rests on"),
                 red_team_done: bool = False, rationale: str = "") -> None:
    """Run a ticket through the deterministic risk engine and print it for manual entry."""
    from parallax.core.event_log import JsonlEventLog
    from parallax.pm.book import load_book
    from parallax.pm.tickets import propose_ticket, to_text
    from parallax.risk.engine import RiskEngine
    from parallax.risk.limits import Limits
    from parallax.risk.types import TradeTicket

    t = TradeTicket(symbol.upper(), side.lower(), qty, price, thesis_id=thesis_id,  # type: ignore[arg-type]
                    red_team_done=red_team_done, rationale=rationale, as_of=datetime.now(UTC))
    engine = RiskEngine(Limits.from_yaml("config/risk_limits.yaml"), KillSwitch(STATE / "KILL"))
    d = propose_ticket(t, engine, load_book(_book_path()), JsonlEventLog(STATE / "events.jsonl"))
    typer.echo(to_text(t))
    typer.echo(f"\nRISK: {'WITHIN LIMITS' if d.approved else 'REJECTED'} (drawdown state: {d.dd_state.value})")
    for r in d.reasons:
        typer.echo(f"  - {r}")


@app.command("curve-pca")
def curve_pca(csv_path: str = typer.Argument(None, help="Yield-curve CSV; omit to use synthetic demo data"),
              window: int = 250, k: int = 3, lookback: int = 20, threshold: float = 2.0) -> None:
    """Run the yield-curve PCA study and print rich/cheap flags (research output, not orders)."""
    from parallax.backtest.registry import HypothesisRegistry
    from parallax.fixed_income.pca_curve import (
        cumulative_residual,
        half_life,
        load_curve_csv,
        rich_cheap,
        rolling_residuals,
        zscore,
    )
    if csv_path:
        _, tenors, y = load_curve_csv(csv_path)
        dataset = Path(csv_path).name
    else:
        from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve
        tenors, y, dataset = [f"{t:g}y" for t in TENORS_YEARS], make_curve(), "synthetic"
        typer.echo("[synthetic data: residual noise is mean-reverting BY CONSTRUCTION; "
                   "this demo checks the code, not any edge]")
    reg = HypothesisRegistry(STATE / "hypotheses.jsonl")
    reg.register("curve_pca", {"window": window, "k": k, "lookback": lookback, "threshold": threshold},
                 dataset=dataset)
    c = cumulative_residual(rolling_residuals(y, window, k), lookback)
    z = zscore(c, window)
    typer.echo("half-life (obs): " + ", ".join(f"{t}={half_life(c[:, j]):.1f}" for j, t in enumerate(tenors)))
    flags = rich_cheap(z[-1], tenors, threshold)
    typer.echo("flags: " + (str(flags) if flags else "none above threshold"))
    typer.echo("A half-life under ~1 day is bid/ask-like noise, not a tradeable dislocation.")
    typer.echo(f"(logged as trial #{reg.trials('curve_pca')} of curve_pca)")


@app.command()
def ui() -> None:
    """Launch the local research UI (Streamlit). Read-only: no broker, no orders."""
    import subprocess
    import sys
    app_path = Path(__file__).parent / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path),
                    "--browser.gatherUsageStats", "false"], check=False)
