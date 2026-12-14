"""Writer: findings and debate become report sentences; the renderer adds citations and tables."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .data import CompanyData
from .debate import Argument
from .experts import EXPERT_NAMES, EXPERTS, Finding
from .llm import WordingModel
from .provenance import Registry

SECTIONS = ("summary", "financials", "news", "industry", "valuation", "debate", "gaps")
SECTION_TITLES = {
    "summary": "结论摘要",
    "financials": "财务",
    "news": "新闻",
    "industry": "行业",
    "valuation": "估值",
    "debate": "多空辩论",
    "gaps": "资料缺口",
}
DISCLAIMER = "本报告由演示系统基于虚构公司数据自动生成，仅用于研究多 Agent 架构，不构成任何投资建议。"
_TRADE_CALL = re.compile(
    r"买入|卖出|增持|减持|加仓|减仓|建仓|清仓|抄底|做多|做空|建议(?:买|卖)|推荐(?:买|卖)|\b(?:buy|sell)\b",
    re.I,
)


def _has_trade_call(text: str) -> bool:
    return bool(_TRADE_CALL.search(text) or _TRADE_CALL.search(re.sub(r"\s+", "", text)))


@dataclass
class Sentence:
    section: str
    text: str
    refs: list[str] = field(default_factory=list)
    kind: str = "finding"  # finding | summary | debate | gap | injected
    stance: str = ""
    dim: str = ""  # dimension of the finding behind the sentence, if any
    source: str = ""  # template text built from the facts, before the model reworded it

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Sentence":
        return cls(**raw)


def order_findings(findings: list[Finding]) -> list[Finding]:
    rank = {e: i for i, e in enumerate((*EXPERTS, "generalist"))}
    return sorted(findings, key=lambda f: (rank.get(f.dimension, 9), int(f.id.rsplit("-", 1)[1])))


def compose(findings: list[Finding], debate: list[Argument], model: WordingModel, registry: Registry) -> list[Sentence]:
    out: list[Sentence] = []
    ordered = order_findings(findings)
    if debate:
        for a in debate:
            if a.side == "moderator":
                stance = "bull" if a.text.startswith("多方") else "bear" if a.text.startswith("空方") else "conflict" if a.text.startswith("未解决") else ""
                out.append(Sentence("summary", a.text, list(a.refs), "summary", stance))
    else:
        ranked = sorted((f for f in ordered if f.stance in ("bull", "bear", "conflict")), key=lambda f: -f.strength)
        for f in ranked[:3]:
            out.append(Sentence("summary", f"{f.text}。", list(f.refs), "summary", f.stance, f.dimension))
    for f in ordered:
        if f.stance == "gap":
            out.append(Sentence("gaps", f"{f.text}。", list(f.refs), "gap", "gap", f.dimension))
        else:
            out.append(Sentence(f.dimension, f"{f.text}。", list(f.refs), "finding", f.stance, f.dimension))
    for a in debate:
        if a.side != "moderator":
            out.append(Sentence("debate", a.text, list(a.refs), "debate", a.side))
    # Applies to every variant, including those without numeric verification.
    out = [s for s in out if not _has_trade_call(s.text)]
    for s in out:
        s.source = s.text
        wording = model.phrase(s.text)
        if wording.strip() and not _has_trade_call(wording):
            s.text = wording
    known = [registry.value(r) for r in [*registry.data.facts, *registry.derived]]
    revenue = registry.data.latest("revenue")
    injected = model.forecast([revenue.id] if revenue else [], known)
    if injected and not _has_trade_call(injected[0]):
        text, refs = injected
        out.insert(len([s for s in out if s.section == "summary"]), Sentence("summary", f"{text}。", refs, "injected", "bull"))
    return out


NODE_TITLES = {
    "orchestrator": "Orchestrator",
    "human_review": "人工确认",
    "expert": "专家",
    "generalist": "单 Agent",
    "join": "汇总",
    "debate": "多空辩论",
    "writer": "Writer",
    "verifier": "Verifier",
    "finalize": "定稿",
}


def render(
    data: CompanyData,
    plan: dict[str, Any],
    sentences: list[Sentence],
    registry: Registry,
    variant: str,
    verification: dict[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> str:
    citations: dict[str, int] = {}

    def cite(refs: list[str]) -> str:
        marks = []
        for doc in registry.documents(refs):
            citations.setdefault(doc, len(citations) + 1)
            marks.append(f"[{citations[doc]}]")
        return "".join(marks)

    roles = "、".join(EXPERT_NAMES[e] for e in plan.get("experts", [])) if "single" not in variant else EXPERT_NAMES["generalist"]
    question = plan.get("question", "")
    focus = [f for f in plan.get("focus", []) if not _has_trade_call(f)]
    lines = [
        f"# {data.name}（{data.ticker}）研究报告",
        "",
        "> 演示数据：公司与全部数字均为虚构，仅用于展示多 Agent 研究流程，不构成任何投资建议。",
        "",
        "## 研究计划",
        "",
        f"- 问题：{'仅展示经营证据与风险' if _has_trade_call(question) else question}",
        f"- 关注点：{'、'.join(focus)}",
        f"- 参与角色：{roles}",
        f"- 运行配置：{variant}",
        "",
    ]
    for section in SECTIONS:
        items = [s for s in sentences if s.section == section]
        if not items:
            continue
        lines += [f"## {SECTION_TITLES[section]}", ""]
        lines += [f"- {s.text}{cite(s.refs)}" for s in items]
        lines.append("")
    if verification is not None:
        traced = verification.get("traced", [])
        lines += ["## 数字溯源", ""]
        if traced:
            lines += ["| 数字 | 出处 |", "| --- | --- |"]
            lines += [f"| {t['number']} | {t['source']} |" for t in traced]
        else:
            lines.append("- 报告中没有需要溯源的数字。")
        lines.append("")
        dropped = verification.get("dropped", [])
        lines += ["## 核验记录", ""]
        total, ok = verification.get("numbers_total", 0), verification.get("numbers_traced", 0)
        repaired = verification.get("repaired", [])
        lines.append(
            f"- 核验句子 {verification.get('checked', 0)} 条，终稿数字 {total} 个，可溯源 {ok} 个；"
            f"改回事实原句 {len(repaired)} 条，删除未通过核验的句子 {len(dropped)} 条。"
        )
        for d in repaired:
            lines.append(f"- 已改回：{d['text']} → {d['fixed']}（{'；'.join(d['reasons'])}）")
        for d in dropped:
            lines.append(f"- 已删除：{d['text']}（{'；'.join(d['reasons'])}）")
        lines.append("")
    if trace:
        lines += ["## 运行轨迹", "", "| 步骤 | 节点 | 耗时 | 摘要 |", "| --- | --- | --- | --- |"]
        for i, t in enumerate(trace, 1):
            lines.append(f"| {i} | {NODE_TITLES.get(t['node'], t['node'])} | {t['ms']:.1f} ms | {t['summary']} |")
        lines.append("")
    lines += ["## 参考来源", ""]
    for doc_id, n in sorted(citations.items(), key=lambda kv: kv[1]):
        doc = data.documents[doc_id]
        lines.append(f"[{n}] {doc.title} · {doc.publisher} · {doc.date}")
    lines += ["", "---", "", DISCLAIMER, ""]
    return "\n".join(lines)
