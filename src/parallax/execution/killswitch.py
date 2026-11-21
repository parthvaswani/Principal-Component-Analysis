"""File-backed kill switch so it survives restarts. Engage = reject all non-reducing orders."""
from __future__ import annotations

from pathlib import Path


class KillSwitch:
    def __init__(self, path: str | Path = "state/KILL") -> None:
        self.path = Path(path)

    @property
    def engaged(self) -> bool:
        return self.path.exists()

    def engage(self, reason: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(reason)

    def release(self) -> None:
        # Deliberately a separate, explicit act. Do it from the CLI, not from an agent.
        self.path.unlink(missing_ok=True)
