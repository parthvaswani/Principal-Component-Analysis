"""What is configured on this machine (for the brief and the UI checklist). Reads env/files only."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def setup_status(config_dir: str | Path = "config") -> dict:
    from parallax.research.llm import ollama_reachable
    rc = yaml.safe_load((Path(config_dir) / "research.yaml").read_text())
    return {"SEC_USER_AGENT": "@" in os.environ.get("SEC_USER_AGENT", ""),
            "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "ollama": ollama_reachable(rc["red_team"]["host"]),
            "daily_job": Path("~/Library/LaunchAgents/com.parallax.daily-fetch.plist").expanduser().exists()}
