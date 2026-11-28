"""File-backed kill switch so it survives restarts. Engaged = reject every non-reducing ticket."""
from __future__ import annotations

from pathlib import Path


class KillSwitch:
    def __init__(self, path: str | Path = "state/KILL") -> None:
        self.path = Path(path)

    @property
    def engaged(self) -> bool:
        return self.path.exists()

    @property
    def reason(self) -> str | None:
        return self.path.read_text() if self.engaged else None

    def engage(self, reason: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(reason)

    def release(self) -> None:
        # Deliberately a separate, explicit act. Do it from the CLI, not from an agent or the UI.
        self.path.unlink(missing_ok=True)
