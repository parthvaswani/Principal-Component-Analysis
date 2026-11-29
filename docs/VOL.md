# Vol: Bachelier/Black, implied vs realized (Phase 6), research only

## Pricing and implied vol (`vol/pricing.py`, `vol/implied.py`)
Bachelier (normal) and Black-76 (lognormal) on a forward, BSM via Black-76, greeks (delta, gamma,
vega, theta with df held fixed), exact normal↔lognormal conversion by price matching. Implied-vol
solvers check no-arbitrage bounds first; impossible prices return NaN with a reason, and an option
whose time value is below double precision returns "price at intrinsic" rather than a made-up vol.

## Realized vol (`vol/realized.py`)
Close-to-close, Parkinson, Garman–Klass, EWMA(0.94) for prices; normal bp/yr vol for yields.
All trailing (value at t uses data up to t).

## Snapshots → surface (`vol/surface.py`)
Pre-registered filters (`config/signals.yaml: vol`): bid>0, ask≥bid, spread ≤ 40% of mid,
7–400 days, OTM only, |ln K/F| ≤ 0.30. Forward per expiry from put-call parity (median of the 6
strikes nearest spot), discounting at the Treasury par rate for that maturity. Black-76 implied vol.
Snapshots keep all expiries within 45 days plus monthlies to 400 days (taking the first 8 expiries
gave only weeklies, so a 30-day vol could not be interpolated).

## Implied vs realized (`vol/compare.py`)
Per snapshot: 30-day ATM implied vs trailing 20/60-day realized (price-vol space); approximate
yield view (TLT→30Y, IEF→10Y par-bond duration); `EXPOST_rv_next21` is a diagnostic using later
data and is never a signal input.

First real snapshot (Friday quotes fetched Sunday 2026-11-29): TLT 30d ATM 11.6% vs realized
11.9% (20d) / 11.4% (60d); approx yield vol 78bp vs 78bp realized on the 30Y; term structure
rising 11.3% → 13.1%. One snapshot: illustration only.

## Hand-entered vols (`vol/manual.py`)
`parallax vol-manual add ...` or the UI form. Known from the moment of entry (cannot be backdated),
source required. Public sources only; never employer data.

## Daily data job (not installed)
`scripts/daily_fetch.sh` refreshes option snapshots, TLT/IEF prices and the current-year Treasury
curve. `scripts/com.parallax.daily-fetch.plist` is a launchd template for weekdays 16:30 local.
To install (only if you choose to):
```bash
sed "s#__REPO__#$PWD#g" scripts/com.parallax.daily-fetch.plist > ~/Library/LaunchAgents/com.parallax.daily-fetch.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.parallax.daily-fetch.plist
```
To remove: `launchctl bootout gui/$(id -u)/com.parallax.daily-fetch && rm ~/Library/LaunchAgents/com.parallax.daily-fetch.plist`.

## Limits
History starts 2026-11-28; American options priced with a European model (OTM only); Yahoo
quotes can be stale and snapshot timing is when the job runs; no swaption/cap surfaces or MOVE.
