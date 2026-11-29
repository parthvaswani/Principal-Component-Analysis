"""Quant researcher: proposes research variants from a TYPED MENU; deterministic code runs them.

The agent cannot write code. Each proposal is validated against the menu and its ranges, needs a
written rationale, must end before the locked holdout, and runs only after the PM approves it.
Caps: `batch_cap` proposals per batch, `monthly_cap` runs per UTC month. Every run is a logged
hypothesis trial (via the backtester / OOS code), so the deflated Sharpe sees the growing count.
State lives in an append-only JSONL file.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .base import Agent
from .llm import LLMBadJSON, LLMError
from .schemas import FI_NOTE_SCHEMA, FINote
from .verify import verify_numbers


class QuantCapReached(RuntimeError):
    pass


class PcaRvProposal(BaseModel):
    kind: Literal["pca_rv_backtest"]
    basket: Literal["live", "cybersecurity"]
    scale: Literal["small", "large"]
    window: int = Field(ge=60, le=750)
    k: int = Field(ge=1, le=4)
    entry: float = Field(ge=0.75, le=3.0)
    exit_long: float = Field(ge=-1.5, le=0.0)
    exit_short: float = Field(ge=0.0, le=1.5)
    max_half_life_days: float = Field(ge=5, le=60)
    adf_crit: float = Field(ge=-4.0, le=-1.5)
    start: date = Field(ge=date(2000, 1, 1))
    end: date
    rationale: str = Field(min_length=20)


class CurveOosProposal(BaseModel):
    kind: Literal["curve_pca_oos"]
    window: int = Field(ge=60, le=750)
    k: int = Field(ge=1, le=5)
    lookback: int = Field(ge=5, le=60)
    horizon: int = Field(ge=5, le=60)
    start: date = Field(ge=date(2000, 1, 1))
    end: date
    rationale: str = Field(min_length=20)


MENU = {"pca_rv_backtest": PcaRvProposal, "curve_pca_oos": CurveOosProposal}
MENU_TEXT = """Allowed proposals (anything else is rejected):
- pca_rv_backtest: basket live|cybersecurity, scale small|large, window 60-750, k 1-4, entry 0.75-3.0,
  exit_long -1.5..0, exit_short 0..1.5, max_half_life_days 5-60, adf_crit -4.0..-1.5, start >= 2000-01-01,
  end before the locked holdout start.
- curve_pca_oos: window 60-750, k 1-5, lookback 5-60, horizon 5-60, start, end (before the holdout).
Every proposal needs a rationale (at least a sentence). Fewer, better-motivated trials beat many:
each trial raises the bar for all of them (deflated Sharpe)."""

_S, _N, _I = {"type": "string"}, {"type": "number"}, {"type": "integer"}
_FIELDS = {"kind": {"type": "string", "enum": list(MENU)}, "basket": _S, "scale": _S, "window": _I, "k": _I,
           "entry": _N, "exit_long": _N, "exit_short": _N, "max_half_life_days": _N, "adf_crit": _N,
           "lookback": _I, "horizon": _I, "start": _S, "end": _S, "rationale": _S}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["proposals"],
          "properties": {"proposals": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": list(_FIELDS), "properties": _FIELDS}}}}

SYSTEM = """You are the quant researcher on a small research desk. Propose a FEW research variants
from the allowed menu that test a clear idea, each with a rationale. You see only past results from
before the locked holdout. You cannot run anything: the PM approves each proposal, deterministic code
runs it, and every run counts as a trial against the deflated Sharpe."""

MEMO_SYSTEM = """Write a short research memo on the completed runs. Every number must appear in the
results provided. Say plainly when results are indistinguishable from noise (deflated Sharpe low).
No trade recommendations."""


def past_results(backtests_path: str | Path, registry_path: str | Path) -> list[dict]:
    """Past backtest trials with their params, EXCLUDING any holdout evaluation."""
    bp, rp = Path(backtests_path), Path(registry_path)
    if not bp.exists() or not rp.exists():
        return []
    reg = {r["id"]: r for r in (json.loads(x) for x in rp.read_text().splitlines() if x.strip())}
    out = []
    for r in (json.loads(x) for x in bp.read_text().splitlines() if x.strip()):
        params = reg.get(r["trial_id"], {}).get("params", {})
        if "HOLDOUT" in str(params.get("basket", "")):
            continue
        out.append({"trial_id": r["trial_id"], "params": params, "metrics": r["metrics"]})
    return out


@dataclass
class MemoResult:
    status: str
    reasons: list[str] = field(default_factory=list)
    note: FINote | None = None


class _QuantAgent(Agent):
    role = "quant_researcher"


class QuantLab:
    def __init__(self, path: str | Path, llm, log, guard, holdout_start: date, batch_cap: int = 5,
                 monthly_cap: int = 20) -> None:
        self.path, self.holdout_start = Path(path), holdout_start
        self.batch_cap, self.monthly_cap = batch_cap, monthly_cap
        self.agent = _QuantAgent(llm, log, guard)

    # ---------------------------------------------------------------- state (append-only)
    def _append(self, **row) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(UTC).isoformat(), **row}, default=str) + "\n")

    def _rows(self) -> list[dict]:
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()] if self.path.exists() else []

    def all(self) -> list[dict]:
        state: dict[str, dict] = {}
        for r in self._rows():
            ev, i = r["event"], r["id"]
            if ev in ("proposed", "invalid"):
                state[i] = {"id": i, "status": ev, "params": r.get("params"), "reason": r.get("reason", ""),
                            "result": None, "ts": r["ts"]}
            elif i in state:
                state[i]["status"] = ev
                if ev == "declined":
                    state[i]["reason"] = r.get("reason", "")
                if ev == "run":
                    state[i]["result"] = r.get("result")
        return list(state.values())

    def get(self, i: str) -> dict:
        for p in self.all():
            if p["id"] == i:
                return p
        raise KeyError(i)

    # ---------------------------------------------------------------- workflow
    def propose(self, context: str) -> list[str]:
        q = f"{MENU_TEXT}\n\nLocked holdout starts {self.holdout_start}.\n\n{context}"
        try:
            res = self.agent._call(SYSTEM, [], q, SCHEMA)
        except (LLMBadJSON, LLMError) as e:
            raise RuntimeError(f"quant researcher failed: {e}") from e
        ids = []
        for raw in (res.data.get("proposals") or [])[:self.batch_cap]:
            i = uuid.uuid4().hex[:10]
            ids.append(i)
            model = MENU.get(raw.get("kind"))
            if model is None:
                self._append(event="invalid", id=i, reason=f"unknown kind {raw.get('kind')!r}", params=raw)
                continue
            try:
                p = model.model_validate(raw)
            except ValidationError as e:
                self._append(event="invalid", id=i, reason=str(e)[:500], params=raw)
                continue
            if p.end >= self.holdout_start:
                self._append(event="invalid", id=i, params=raw,
                             reason=f"end {p.end} reaches into the locked holdout (starts {self.holdout_start})")
                continue
            self._append(event="proposed", id=i, params=p.model_dump(mode="json"))
        return ids

    def approve(self, i: str) -> None:
        if self.get(i)["status"] != "proposed":
            raise PermissionError(f"{i} is {self.get(i)['status']}, not awaiting approval")
        self._append(event="approved", id=i)

    def decline(self, i: str, reason: str) -> None:
        if not reason.strip():
            raise ValueError("say why you decline it (it helps the next batch)")
        if self.get(i)["status"] != "proposed":
            raise PermissionError(f"{i} is {self.get(i)['status']}")
        self._append(event="declined", id=i, reason=reason.strip())

    def run(self, i: str, runner) -> dict:
        p = self.get(i)
        if p["status"] != "approved":
            raise PermissionError(f"{i} is {p['status']}: only approved proposals run, once")
        month = datetime.now(UTC).strftime("%Y-%m")
        n = sum(1 for r in self._rows() if r["event"] == "run" and r["ts"][:7] == month)
        if n >= self.monthly_cap:
            raise QuantCapReached(f"monthly cap of {self.monthly_cap} quant runs reached")
        result = runner(p["params"])
        self._append(event="run", id=i, result=result)
        return result

    def memo(self, ids: list[str]) -> MemoResult:
        runs = [self.get(i) for i in ids]
        facts = {f"{p['id']}_{k}": v for p in runs if p["result"] for k, v in p["result"].items()
                 if isinstance(v, (int, float))}
        q = "Results (JSON): " + json.dumps([{"id": p["id"], "params": p["params"], "result": p["result"]}
                                             for p in runs], default=str)
        try:
            note = FINote.model_validate(self.agent._call(MEMO_SYSTEM, [], q, FI_NOTE_SCHEMA).data)
        except (LLMBadJSON, ValidationError, LLMError) as e:
            return MemoResult("error", [str(e)[:200]])
        errs = verify_numbers(" ".join([note.summary, *note.observations, *note.risks]), [], [], facts)
        return MemoResult("rejected" if errs else "ok", errs, note)
