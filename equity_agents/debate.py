"""Bull/bear debate over the experts' findings, closed by a moderator.

Each argument must stand on a finding (and so on its sources). When one side has nothing left
to answer with, it says so instead of inventing a rebuttal. The moderator lists both sides,
the conflicts and the open questions; it never gives a buy/sell call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .experts import DIMENSIONS, Finding

SIDE_NAMES = {"bull": "多方", "bear": "空方", "moderator": "主持人"}


@dataclass
class Argument:
    side: str  # bull | bear | moderator
    round: int
    text: str
    findings: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Argument":
        return cls(**raw)


def _ranked(findings: list[Finding], stance: str) -> list[Finding]:
    return sorted((f for f in findings if f.stance == stance), key=lambda f: (-f.strength, f.id))


def _pick_reply(pool: list[Finding], used: set[str], target: Finding | None) -> Finding | None:
    """Prefer an unused finding on the same dimension as the point being answered."""
    unused = [f for f in pool if f.id not in used]
    if target is not None:
        same = [f for f in unused if f.dimension == target.dimension]
        if same:
            return same[0]
    return unused[0] if unused else None


def run_debate(findings: list[Finding], rounds: int = 2) -> list[Argument]:
    pools = {"bull": _ranked(findings, "bull"), "bear": _ranked(findings, "bear")}
    used: set[str] = set()
    last: dict[str, Finding | None] = {"bull": None, "bear": None}
    args: list[Argument] = []
    for r in range(1, max(1, rounds) + 1):
        for side, other in (("bull", "bear"), ("bear", "bull")):
            target = last[other] if r > 1 else None
            pick = _pick_reply(pools[side], used, target)
            name = SIDE_NAMES[side]
            if pick is None:
                if target is None:
                    text = f"{name}：没有找到有来源支持的论据。"
                else:
                    text = f"{name}：对“{target.text}”暂无有来源的反驳。"
                args.append(Argument(side, r, text, [target.id] if target else [], list(target.refs) if target else []))
                last[side] = None
                continue
            used.add(pick.id)
            last[side] = pick
            dim = DIMENSIONS.get(pick.dimension, pick.dimension)
            if r == 1 or target is None:
                text = f"{name}（{dim}）：{pick.text}。"
            else:
                text = f"{name}回应“{target.text}”：{pick.text}。"
            # A rebuttal quotes the point it answers, so it cites that point's sources as well.
            refs = list(dict.fromkeys([*pick.refs, *(target.refs if target is not None and r > 1 else [])]))
            ids = [pick.id] + ([target.id] if target is not None and r > 1 else [])
            args.append(Argument(side, r, text, ids, refs))
    args.extend(moderate(findings, used))
    return args


def moderate(findings: list[Finding], used: set[str]) -> list[Argument]:
    out: list[Argument] = []
    bulls, bears = _ranked(findings, "bull"), _ranked(findings, "bear")
    if bulls:
        out.append(Argument("moderator", 0, f"多方最有力的证据：{bulls[0].text}。", [bulls[0].id], list(bulls[0].refs)))
    if bears:
        out.append(Argument("moderator", 0, f"空方最有力的证据：{bears[0].text}。", [bears[0].id], list(bears[0].refs)))
    for f in findings:
        if f.stance == "conflict":
            out.append(Argument("moderator", 0, f"未解决的分歧：{f.text}。", [f.id], list(f.refs)))
    gaps = [f for f in findings if f.stance == "gap"]
    if gaps:
        out.append(Argument("moderator", 0, "待补充的资料：" + "；".join(g.text for g in gaps) + "。", [g.id for g in gaps], [r for g in gaps for r in g.refs]))
    if not bulls and not bears:
        out.append(Argument("moderator", 0, "双方都缺少有来源的论据，本次不形成倾向性判断。"))
    return out
