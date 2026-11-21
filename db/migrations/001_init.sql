CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS events (
  id            uuid PRIMARY KEY,
  type          text        NOT NULL,
  event_time    timestamptz NOT NULL,
  known_time    timestamptz NOT NULL,   -- point-in-time: when we could have known
  recorded_time timestamptz NOT NULL DEFAULT now(),
  source        text        NOT NULL,
  payload       jsonb       NOT NULL
);
CREATE INDEX IF NOT EXISTS events_known_idx ON events (known_time);
CREATE INDEX IF NOT EXISTS events_type_idx  ON events (type, known_time);

-- Append-only: block UPDATE/DELETE.
CREATE OR REPLACE FUNCTION events_immutable() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION 'events is append-only'; END; $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS events_no_mutation ON events;
CREATE TRIGGER events_no_mutation BEFORE UPDATE OR DELETE ON events
  FOR EACH ROW EXECUTE FUNCTION events_immutable();

-- Documents (filings, transcripts, news) with point-in-time stamps + embeddings.
CREATE TABLE IF NOT EXISTS documents (
  doc_id        text PRIMARY KEY,         -- e.g. sec:0001318605-26-000012
  ticker        text,
  kind          text NOT NULL,            -- 10-K | 10-Q | 8-K | transcript | news
  period_end    date,                     -- what it is ABOUT
  known_time    timestamptz NOT NULL,     -- EDGAR acceptance / publish time
  body          text NOT NULL,
  embedding     vector(1024)
);
CREATE INDEX IF NOT EXISTS documents_ticker_time ON documents (ticker, known_time);

-- Market bars (hypertable).
CREATE TABLE IF NOT EXISTS bars (
  ts timestamptz NOT NULL, symbol text NOT NULL,
  open double precision, high double precision, low double precision,
  close double precision, volume double precision,
  PRIMARY KEY (symbol, ts)
);
SELECT create_hypertable('bars', 'ts', if_not_exists => TRUE);
