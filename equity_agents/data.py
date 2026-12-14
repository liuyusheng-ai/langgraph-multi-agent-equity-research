"""Demo company data. Every company is fictional and every number points at a source document."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "demo"

# Categories an expert reads: financial statements, news, industry, valuation inputs.
CATEGORIES = ("fin", "news", "ind", "val")


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    kind: str
    date: str
    publisher: str = ""


@dataclass(frozen=True)
class Fact:
    """A number read directly from a source document."""

    id: str
    cat: str
    key: str
    metric: str
    period: str
    value: float
    unit: str
    doc: str
    loc: str = ""


@dataclass(frozen=True)
class Statement:
    """A qualitative item (news, policy, competition) with its tone and the facts it quotes."""

    id: str
    cat: str
    text: str
    tone: str
    topic: str
    doc: str
    facts: tuple[str, ...] = ()


@dataclass
class CompanyData:
    ticker: str
    name: str
    industry: str
    as_of: str
    fictional: bool
    documents: dict[str, Document]
    facts: dict[str, Fact]
    statements: dict[str, Statement]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CompanyData":
        # Facts and statements share a citation namespace. Check before indexing
        # so a duplicate cannot silently replace a source.
        for groups in (("documents",), ("facts", "statements")):
            ids = [item["id"] for group in groups for item in raw.get(group, [])]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate id in {groups}")
        documents = {d["id"]: Document(**d) for d in raw.get("documents", [])}
        facts = {f["id"]: Fact(**{**f, "value": float(f["value"])}) for f in raw.get("facts", [])}
        statements = {
            s["id"]: Statement(**{**s, "facts": tuple(s.get("facts", ()))}) for s in raw.get("statements", [])
        }
        for item in [*facts.values(), *statements.values()]:
            if item.doc not in documents:
                raise ValueError(f"{item.id} cites unknown document {item.doc}")
        for fact in facts.values():
            if not math.isfinite(fact.value):
                raise ValueError(f"{fact.id} has a non-finite value")
        for statement in statements.values():
            for ref in statement.facts:
                if ref not in facts:
                    raise ValueError(f"{statement.id} cites unknown fact {ref}")
        return cls(
            ticker=raw["ticker"],
            name=raw["name"],
            industry=raw.get("industry", ""),
            as_of=raw.get("as_of", ""),
            fictional=bool(raw.get("fictional", False)),
            documents=documents,
            facts=facts,
            statements=statements,
            raw=raw,
        )

    @classmethod
    def load(cls, ticker: str, data_dir: Path | str = DATA_DIR) -> "CompanyData":
        path = Path(data_dir) / f"{ticker}.json"
        if not path.exists():
            raise FileNotFoundError(f"no demo data for {ticker}: {path}")
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def series(self, key: str) -> list[Fact]:
        """Facts of one metric, oldest period first."""
        return sorted((f for f in self.facts.values() if f.key == key), key=lambda f: f.period)

    def latest(self, key: str) -> Fact | None:
        items = self.series(key)
        return items[-1] if items else None

    def items(self, cat: str) -> list[Fact | Statement]:
        facts = [f for f in self.facts.values() if f.cat == cat]
        return [*facts, *(s for s in self.statements.values() if s.cat == cat)]

    def statements_of(self, cat: str) -> list[Statement]:
        return [s for s in self.statements.values() if s.cat == cat]

    def view(self, budget: int) -> "CompanyData":
        """What a single agent sees with a fixed context budget.

        Items are taken round-robin across categories, newest periods first, so a small budget
        loses depth (earlier periods, secondary metrics) rather than whole dimensions.
        """
        queues = {cat: sorted(self.items(cat), key=_recency, reverse=True) for cat in CATEGORIES}
        chosen: list[str] = []
        while len(chosen) < budget and any(queues.values()):
            for cat in CATEGORIES:
                if queues[cat] and len(chosen) < budget:
                    chosen.append(queues[cat].pop(0).id)
        keep = set(chosen)
        return CompanyData(
            ticker=self.ticker,
            name=self.name,
            industry=self.industry,
            as_of=self.as_of,
            fictional=self.fictional,
            documents=self.documents,
            facts={k: v for k, v in self.facts.items() if k in keep},
            statements={k: v for k, v in self.statements.items() if k in keep},
            raw=self.raw,
        )


def _recency(item: Fact | Statement) -> str:
    return getattr(item, "period", "") or ""


def available_tickers(data_dir: Path | str = DATA_DIR) -> list[str]:
    return sorted(p.stem for p in Path(data_dir).glob("*.json"))
