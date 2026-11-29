.PHONY: up install test lint db
up:      ; docker compose up -d
install: ; pip install -e ".[dev,ui,data,agents]"
db:      ; parallax init-db
test:    ; pytest -q
lint:    ; ruff check src tests
