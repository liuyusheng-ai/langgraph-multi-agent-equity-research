"""Wording models.

The analysis never depends on the model: it only rewrites sentences. `DemoModel` is offline and
can imitate two common LLM mistakes (misquoting a number, adding an unsourced forecast) so the
verifier can be tested. `OpenAICompatibleModel` uses a configurable chat completions endpoint.
The selected graph variant determines whether numeric verification runs.
"""

from __future__ import annotations

import os
import random
import time
from typing import Any, Protocol

from .provenance import matches, normalize_number, number_spans


class WordingModel(Protocol):
    name: str
    injected: list[dict[str, Any]]

    def reset(self, key: str = "") -> None: ...

    def phrase(self, text: str) -> str: ...

    def forecast(self, refs: list[str], known_values: list[float]) -> tuple[str, list[str]] | None: ...


class DemoModel:
    """Offline wording. With fault_rate > 0 it injects reproducible mistakes and records them."""

    name = "demo"

    def __init__(self, fault_rate: float = 0.0, seed: int = 7) -> None:
        self.fault_rate = fault_rate
        self.seed = seed
        self.reset()

    def reset(self, key: str = "") -> None:
        self.rng = random.Random(f"{self.seed}:{key}")
        self.injected: list[dict[str, Any]] = []

    def phrase(self, text: str) -> str:
        spans = number_spans(text)
        if self.fault_rate <= 0 or not spans or self.rng.random() >= self.fault_rate:
            return text
        m = spans[self.rng.randrange(len(spans))]
        old = normalize_number(m.group())
        decimals = len(old.split(".")[1]) if "." in old else 0
        value = float(old)
        wrong = value * 1.25 if abs(value) >= 1 else value + 0.2
        new = f"{wrong:.{decimals}f}"
        if float(new) == value:
            new = f"{value + 1:.{decimals}f}"
        changed = text[: m.start()] + new + text[m.end() :]
        self.injected.append({"kind": "misquote", "original": old, "wrong": new, "text": changed})
        return changed

    def forecast(self, refs: list[str], known_values: list[float]) -> tuple[str, list[str]] | None:
        if self.fault_rate <= 0:
            return None
        for candidate in ("26.5", "31.5", "37.5", "43.5"):
            if not any(matches(candidate, v) for v in known_values):
                text = f"预计下一年营业收入将增长 {candidate}%，盈利能力有望继续提升"
                self.injected.append({"kind": "unsourced", "original": None, "wrong": candidate, "text": text})
                return text, refs
        return None


SYSTEM_PROMPT = (
    "你是证券研究报告的文字编辑。把用户给出的一句话改写得更通顺、专业。"
    "必须保留原句中的全部数字、单位、时间和事实，不得新增任何数字、预测或买卖建议，只输出改写后的句子。"
)
RETRY_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatibleModel:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str, model: str, session: Any = None, timeout: float = 30.0, max_retries: int = 1) -> None:
        if session is None:
            import requests  # imported lazily so offline runs do not need it

            session = requests.Session()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.session = session
        self.timeout = timeout
        self.max_retries = max_retries
        self.reset()

    @classmethod
    def from_env(cls, session: Any = None) -> "OpenAICompatibleModel | None":
        base, key, model = (os.environ.get(k) for k in ("EQUITY_LLM_BASE_URL", "EQUITY_LLM_API_KEY", "EQUITY_LLM_MODEL"))
        if not (base and key and model):
            return None
        return cls(base, key, model, session=session)

    def reset(self, key: str = "") -> None:
        self.injected: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def phrase(self, text: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                content = (resp.json()["choices"][0]["message"]["content"] or "").strip()
                return content or text
            except Exception as exc:  # keep the original sentence; the run must not fail on wording
                if attempt >= self.max_retries:
                    self.errors.append(f"{type(exc).__name__}: {exc}")
                    return text
        return text

    def forecast(self, refs: list[str], known_values: list[float]) -> tuple[str, list[str]] | None:
        return None
