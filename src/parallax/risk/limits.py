from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Limits:
    max_single_name_pct: float
    max_gross_pct: float
    max_net_pct_abs: float
    max_daily_loss_pct: float
    dd_soft_pct: float
    dd_hard_pct: float
    soft_gross_multiplier: float
    red_team_required_above_pct: float
    max_adv_participation: float

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Limits":
        return cls(**yaml.safe_load(Path(path).read_text()))
