"""Guardrail: risk/ is deterministic. No LLM, no network, no research code.

Allowlist, not blocklist: a new import in risk/ must be added here deliberately.
"""
import ast
from pathlib import Path

RISK = Path(__file__).parents[1] / "src" / "parallax" / "risk"

ALLOWED_ROOTS = {
    "__future__", "dataclasses", "datetime", "enum", "math", "pathlib", "typing",
    "collections", "yaml",
}


def test_risk_imports_are_allowlisted():
    files = sorted(RISK.rglob("*.py"))
    assert files, "risk/ package not found"
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:                      # relative import inside risk/
                    continue
                mods = [node.module or ""]
            else:
                continue
            for m in mods:
                ok = m.split(".")[0] in ALLOWED_ROOTS or m.startswith("parallax.risk")
                assert ok, f"{f.name}: '{m}' is not allowed in risk/"
