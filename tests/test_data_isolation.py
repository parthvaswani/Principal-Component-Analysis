"""Network libraries may only be imported inside parallax/data/sources/ (plus the LLM client)."""
import ast
import socket
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "parallax"
NETWORK_LIBS = {"httpx", "requests", "urllib3", "aiohttp", "yfinance", "socket", "http"}
ALLOWED_DIRS = {SRC / "data" / "sources"}


def _imports(f: Path):
    for node in ast.walk(ast.parse(f.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def test_network_imports_only_in_sources():
    for f in SRC.rglob("*.py"):
        if any(d in f.parents for d in ALLOWED_DIRS):
            continue
        for m in _imports(f):
            root = m.split(".")[0]
            assert root not in NETWORK_LIBS and not m.startswith("urllib.request"), f"{f}: imports {m}"


def test_suite_blocks_outbound_network():
    from conftest import NetworkBlocked
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("example.com", 443), timeout=1)


def test_llm_sdk_only_in_the_llm_client_module():
    allowed = SRC / "research" / "llm.py"
    for f in SRC.rglob("*.py"):
        if f == allowed:
            continue
        for m in _imports(f):
            assert m.split(".")[0] != "anthropic", f"{f}: imports {m} (only research/llm.py may)"


def test_ollama_sdk_only_in_the_llm_client_module():
    allowed = SRC / "research" / "llm.py"
    for f in SRC.rglob("*.py"):
        if f == allowed:
            continue
        for m in _imports(f):
            assert m.split(".")[0] != "ollama", f"{f}: imports {m} (only research/llm.py may)"
