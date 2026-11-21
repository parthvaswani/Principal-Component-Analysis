from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    model: str
    def complete(self, system: str, user: str) -> str: ...


class AnthropicClient:
    """Thin wrapper. Pin the model string in config so runs are attributable."""

    def __init__(self, model: str) -> None:
        import anthropic
        self.model = model
        self._c = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> str:
        r = self._c.messages.create(model=self.model, max_tokens=4000, system=system,
                                    messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if b.type == "text")
