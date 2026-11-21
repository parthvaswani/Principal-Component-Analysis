from __future__ import annotations

import os
from pathlib import Path

import typer

from parallax.execution.killswitch import KillSwitch

app = typer.Typer(help="parallax: single-PM pod operating system")


@app.command("init-db")
def init_db() -> None:
    """Apply SQL migrations."""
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
    """Engage the kill switch."""
    KillSwitch().engage(reason)
    typer.echo("KILL SWITCH ENGAGED")


@app.command()
def release() -> None:
    """Release the kill switch (deliberate, manual)."""
    KillSwitch().release()
    typer.echo("released")


@app.command("curve-pca")
def curve_pca(csv_path: str = typer.Argument(None, help="Yield-curve CSV; omit to use synthetic demo data"),
              window: int = 250, k: int = 3, lookback: int = 20, threshold: float = 2.0) -> None:
    """Run the yield-curve PCA study and print rich/cheap flags (research output, not orders)."""
    import numpy as np

    from parallax.fixed_income.pca_curve import (cumulative_residual, half_life, load_curve_csv,
                                              rich_cheap, rolling_residuals, zscore)
    if csv_path:
        _, tenors, y = load_curve_csv(csv_path)
    else:
        from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve
        tenors, y = [f"{t:g}y" for t in TENORS_YEARS], make_curve()
        typer.echo("[synthetic data: residual noise is mean-reverting BY CONSTRUCTION; "
                   "this demo checks the code, not any edge]")
    c = cumulative_residual(rolling_residuals(y, window, k), lookback)
    z = zscore(c, window)
    typer.echo("half-life (obs): " + ", ".join(f"{t}={half_life(c[:, j]):.1f}" for j, t in enumerate(tenors)))
    flags = rich_cheap(z[-1], tenors, threshold)
    typer.echo("flags: " + (str(flags) if flags else "none above threshold"))
    typer.echo("A half-life under ~1 day is bid/ask-like noise, not a tradeable dislocation.")
