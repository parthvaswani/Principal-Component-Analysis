"""SEC EDGAR ingestion (skeleton).

TODO:
- Use the submissions API; send SEC_USER_AGENT; respect the rate limit (<=10 req/s).
- known_time = the filing's *acceptance datetime*, NOT the period-of-report or filing date.
- Store raw filing, parsed sections (Risk Factors, MD&A), and XBRL facts separately.
- Emit a DATA_ARRIVED event for each new document.
"""
