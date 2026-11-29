"""LLM clients for research agents. Agents get text in and validated JSON out; nothing here can
place orders or touch risk. Every call is metered by SpendGuard and logged by the Agent base class.

AnthropicClient: Claude via the official SDK, structured outputs (JSON schema), adaptive thinking
(always on for Opus 5.5, so `thinking` is omitted), effort set explicitly, filings in a cached
prefix, and server-side refusal fallback (beta) on by default.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

# $ per token: (input, output, cache read). Cache writes (5-min) cost 1.25x input.
PRICES = {
    "claude-opus-5-5": (4e-6, 20e-6, 0.20e-6),
    "claude-sonnet-5-5": (2e-6, 10e-6, 0.10e-6),
    "claude-opus-4-8": (5e-6, 25e-6, 0.50e-6),
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


class LLMRefusal(LLMError):
    def __init__(self, category: str | None = None) -> None:
        super().__init__(f"model refused (category: {category})")
        self.category = category


class LLMTruncated(LLMError):
    pass


class LLMBadJSON(LLMError):
    pass


class SpendLimit(RuntimeError):
    pass


@dataclass
class LLMResult:
    data: dict
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    stop_reason: str = "end_turn"


class LLMClient(Protocol):
    model: str
    family: str          # provider/model family; the red team must differ from the analyst

    def complete_json(self, system: str, documents: list[str], question: str, schema: dict) -> LLMResult: ...


def _parse(text: str) -> dict:
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMBadJSON(f"invalid JSON from model: {e}") from e
    if not isinstance(d, dict):
        raise LLMBadJSON("model output is not a JSON object")
    return d


class FakeLLM:
    """Deterministic stand-in for tests and dry runs: replays queued responses (dict, raw str, or exception)."""

    model = "fake-model"
    family = "fake"

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete_json(self, system: str, documents: list[str], question: str, schema: dict) -> LLMResult:
        self.calls.append({"system": system, "documents": list(documents), "question": question, "schema": schema})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        text = r if isinstance(r, str) else json.dumps(r)
        return LLMResult(_parse(text), text, self.model)


class AnthropicClient:
    family = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", fallbacks: bool = True,
                 max_tokens: int = 16000, client=None) -> None:
        self.model, self.effort, self.fallbacks, self.max_tokens = model, effort, fallbacks, max_tokens
        if client is None:
            import anthropic  # credentials: ANTHROPIC_API_KEY or `ant auth login`
            client = anthropic.Anthropic()
        self._c = client

    def complete_json(self, system: str, documents: list[str], question: str, schema: dict) -> LLMResult:
        content: list[dict] = []
        if documents:                            # stable, cached prefix: the filings
            content.append({"type": "text", "text": "\n\n".join(documents), "cache_control": {"type": "ephemeral"}})
        content.append({"type": "text", "text": question})
        kw = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
              "messages": [{"role": "user", "content": content}],
              "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}}}
        if self.fallbacks:
            kw.update(betas=[FALLBACK_BETA], fallbacks="default")
        resp = self._c.beta.messages.create(**kw)
        if resp.stop_reason == "refusal":
            raise LLMRefusal(getattr(resp.stop_details, "category", None) if resp.stop_details else None)
        if resp.stop_reason == "max_tokens":
            raise LLMTruncated("output hit max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        usage = {k: int(getattr(u, k, 0) or 0) for k in ("input_tokens", "output_tokens",
                                                       "cache_creation_input_tokens", "cache_read_input_tokens")}
        return LLMResult(_parse(text), text, resp.model, usage, cost_usd(resp.model or self.model, usage),
                         resp.stop_reason)


def cost_usd(model: str, usage: dict) -> float:
    pin, pout, pread = PRICES.get(model, PRICES["claude-opus-5-5"])
    return (usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout
            + usage.get("cache_creation_input_tokens", 0) * pin * 1.25
            + usage.get("cache_read_input_tokens", 0) * pread)


class SpendGuard:
    """Hard daily caps on LLM calls and dollars (UTC day), recorded in an append-only JSONL file."""

    def __init__(self, path: str | Path, max_calls_per_day: int = 20, max_usd_per_day: float = 5.0) -> None:
        self.path, self.max_calls, self.max_usd = Path(path), max_calls_per_day, max_usd_per_day

    def today(self) -> tuple[int, float]:
        if not self.path.exists():
            return 0, 0.0
        d = datetime.now(UTC).date().isoformat()
        rows = [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]
        rows = [r for r in rows if r["ts"][:10] == d]
        return len(rows), sum(r["cost_usd"] for r in rows)

    def check(self) -> None:
        n, usd = self.today()
        if n >= self.max_calls:
            raise SpendLimit(f"daily LLM call limit reached ({n}/{self.max_calls})")
        if usd >= self.max_usd:
            raise SpendLimit(f"daily LLM spend limit reached (${usd:.2f}/${self.max_usd:.2f})")

    def record(self, model: str, cost: float, usage: dict | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(UTC).isoformat(), "model": model, "cost_usd": cost,
                                "usage": usage or {}}) + "\n")


class OllamaClient:
    """Local open-weights model served by Ollama (free, private, no API key). Used for the red team so
    it is a different model family from the Claude analyst. JSON output is constrained by the schema."""

    family = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434", num_ctx: int = 32768, client=None) -> None:
        self.model, self.num_ctx = model, num_ctx
        if client is None:
            import ollama
            client = ollama.Client(host=host)
        self._c, self.host = client, host

    def complete_json(self, system: str, documents: list[str], question: str, schema: dict) -> LLMResult:
        user = ("\n\n".join(documents) + "\n\n" if documents else "") + question
        try:
            r = self._c.chat(model=self.model, messages=[{"role": "system", "content": system},
                                                          {"role": "user", "content": user}],
                             format=schema, options={"temperature": 0, "num_ctx": self.num_ctx}, stream=False)
        except ConnectionError as e:
            raise LLMError(f"Ollama not reachable at {self.host}: install it and run `ollama serve`") from e
        if getattr(r, "done_reason", "stop") == "length":
            raise LLMTruncated("output hit the context/length limit")
        text = r.message.content or ""
        usage = {"input_tokens": int(r.prompt_eval_count or 0), "output_tokens": int(r.eval_count or 0)}
        return LLMResult(_parse(text), text, getattr(r, "model", self.model) or self.model, usage, 0.0,
                         getattr(r, "done_reason", "stop") or "stop")


def ollama_reachable(host: str = "http://localhost:11434") -> bool:
    """True if a local Ollama server answers (used only for the setup checklist)."""
    try:
        import ollama
        ollama.Client(host=host, timeout=1.0).list()
        return True
    except Exception:  # noqa: BLE001  not installed, not running, or refused: all mean "not ready"
        return False
