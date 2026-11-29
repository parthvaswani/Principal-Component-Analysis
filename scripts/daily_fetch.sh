#!/bin/zsh
# Daily public-data refresh for Parallax (read-only downloads; no trading of any kind).
# Builds the option-snapshot history Phase 6 needs. NOT installed automatically: see docs/VOL.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export PARALLAX_DATA_DIR="${PARALLAX_DATA_DIR:-data_cache}"
mkdir -p state/logs
{
  echo "=== $(date -u +%FT%TZ)"
  .venv/bin/parallax fetch options
  .venv/bin/parallax fetch prices TLT IEF
  .venv/bin/parallax fetch treasury --start-year "$(date +%Y)"
} >> state/logs/daily_fetch.log 2>&1
