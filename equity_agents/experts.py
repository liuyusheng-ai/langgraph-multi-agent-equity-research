"""Research plan, four expert agents and the single-agent baseline.

The analysis is deterministic: each expert turns source facts into findings and records every
derived number in the registry. Wording is applied later by the model, and the verifier checks
whatever wording comes back.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .data import CompanyData, Fact
from .provenance import Registry, fmt

EXPERTS = ("financials", "news", "industry", "valuation")
EXPERT_NAMES = {
    "financials": "财报专家",
    "news": "新闻专家",
    "industry": "行业专家",
    "valuation": "估值专家",
    "generalist": "单 Agent",
}
DIMENSIONS = {"financials": "财务", "news": "新闻", "industry": "行业", "valuation": "估值"}
# News topics that, when one is positive and the other negative, signal conflicting evidence.
CONFLICTING_TOPICS = ({"渠道", "库存"}, {"订单", "需求"}, {"需求", "库存"})

FOCUS_RULES = (
    (r"成长|增长|增速|扩张", "营收与利润增速"),
    (r"估值|市盈率|贵|便宜|溢价", "相对估值与溢价"),
    (r"现金流|回款|造血", "现金流质量"),
    (r"风险|恶化|压力|库存|负债|亏损", "经营风险信号"),
    (r"渠道|新闻|舆情|分歧", "近期新闻与分歧"),
)
FOCUS_DIMENSION = {
    "营收与利润增速": "financials",
    "相对估值与溢价": "valuation",
    "现金流质量": "financials",
    "经营风险信号": "financials",
    "近期新闻与分歧": "news",
}


@dataclass
class Finding:
    id: str
    expert: str
    dimension: str
    text: str
    stance: str  # bull | bear | neutral | gap | conflict
    refs: list[str] = field(default_factory=list)
    strength: float = 0.0
    topic: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Finding":
        return cls(**raw)


def make_plan(question: str, data: CompanyData) -> dict[str, Any]:
    focus = [label for pattern, label in FOCUS_RULES if re.search(pattern, question)]
    focus = focus or ["整体经营质量"]
    steps = {
        "financials": "拆解近三年收入、利润率、现金流、营运资本和负债",
        "news": "整理近期新闻的正负面信号，标出相互矛盾的说法",
        "industry": "核对行业规模、增速、政策与竞争格局",
        "valuation": "计算每股收益与市盈率并和可比公司比较；亏损时改用市销率",
    }
    return {
        "company": f"{data.name}（{data.ticker}）",
        "fictional": data.fictional,
        "question": question,
        "focus": focus,
        "experts": list(EXPERTS),
        "steps": [{"expert": e, "name": EXPERT_NAMES[e], "task": steps[e]} for e in EXPERTS],
    }


class _Writer:
    """Collects findings for one expert with stable ids."""

    def __init__(self, expert: str, dimension: str, focus: list[str]) -> None:
        self.expert, self.dimension = expert, dimension
        self.focus_bonus = 5.0 if any(FOCUS_DIMENSION.get(f) == dimension for f in focus) else 0.0
        self.items: list[Finding] = []

    def add(self, text: str, stance: str, refs: list[str], strength: float = 0.0, topic: str = "") -> None:
        bonus = self.focus_bonus if stance not in ("gap", "neutral") else 0.0
        self.items.append(
            Finding(
                id=f"{self.expert}-{len(self.items) + 1}",
                expert=self.expert,
                dimension=self.dimension,
                text=text,
                stance=stance,
                refs=refs,
                strength=round(strength + bonus, 4),
                topic=topic,
            )
        )


def _pair(data: CompanyData, key: str) -> tuple[Fact, Fact] | None:
    items = data.series(key)
    if len(items) < 2:
        return None
    a, b = items[-2:]
    if not (a.period.isdigit() and b.period.isdigit() and int(b.period) == int(a.period) + 1):
        return None
    return a, b


def _yoy(rate: float) -> str:
    if rate == 0:
        return "同比持平"
    verb = "增长" if rate > 0 else "下降"
    return f"同比{verb} {fmt(abs(rate), '%', preserve_nonzero=True)}"


def financials(data: CompanyData, reg: Registry, focus: list[str], expert: str = "financials") -> list[Finding]:
    w = _Writer(expert, "financials", focus)
    rev = _pair(data, "revenue")
    rev_growth, rev_growth_id = None, ""
    if rev and rev[0].value == 0:
        a, b = rev
        w.add(f"{b.period} 年营业收入 {fmt(b.value, b.unit)}", "neutral", [b.id])
        w.add("上年营业收入为零，无法计算同比增速", "gap", [a.id])
    elif rev:
        a, b = rev
        g = reg.derive("growth", "营业收入同比增速", b.period, "%", a.id, b.id)
        rev_growth, rev_growth_id = g.value, g.id
        stance = "bull" if g.value >= 10 else "bear" if g.value < 0 else "neutral"
        w.add(f"{b.period} 年营业收入 {fmt(b.value, b.unit)}，{_yoy(g.value)}", stance, [b.id, g.id], abs(g.value), "增长")
    elif data.latest("revenue"):
        b = data.latest("revenue")
        w.add(f"{b.period} 年营业收入 {fmt(b.value, b.unit)}，缺少上年数据，无法计算增速", "neutral", [b.id])
    else:
        w.add("缺少营业收入数据，无法判断经营规模与增速", "gap", [])

    gm = _pair(data, "gross_margin")
    if gm:
        a, b = gm
        d = reg.derive("change", "毛利率变动", b.period, "个百分点", a.id, b.id)
        previous, current = fmt(a.value, "%"), fmt(b.value, "%")
        if d.value == 0:
            text = f"{b.period} 年毛利率为 {current}，与上年持平"
        else:
            move, verb = ("升至", "提高") if d.value > 0 else ("降至", "下降")
            amount = fmt(abs(d.value), "个百分点", preserve_nonzero=True)
            if previous == current:
                text = f"{b.period} 年毛利率为 {current}，较上年{verb} {amount}"
            else:
                text = f"毛利率从 {previous} {move} {current}，{verb} {amount}"
        stance = "bull" if d.value >= 0.5 else "bear" if d.value <= -1.0 else "neutral"
        w.add(text, stance, [a.id, b.id, d.id], abs(d.value) * 3, "盈利能力")

    np_ = _pair(data, "net_profit")
    if np_:
        a, b = np_
        if b.value < 0:
            w.add(f"{b.period} 年归母净利润为 {fmt(b.value, b.unit)}，仍处于亏损", "bear", [b.id], 8.0, "盈利能力")
            if a.value < 0 and b.value > a.value:
                d = reg.derive("change", "归母净利润改善额", b.period, "亿元", a.id, b.id)
                w.add(f"亏损较上年收窄 {fmt(d.value, '亿元', preserve_nonzero=True)}", "neutral", [a.id, b.id, d.id])
        elif a.value > 0:
            g = reg.derive("growth", "归母净利润同比增速", b.period, "%", a.id, b.id)
            stance = "bull" if g.value >= 10 else "bear" if g.value < 0 else "neutral"
            w.add(f"{b.period} 年归母净利润 {fmt(b.value, b.unit)}，{_yoy(g.value)}", stance, [b.id, g.id], abs(g.value), "盈利能力")

    ocf, np_latest = data.latest("ocf"), data.latest("net_profit")
    if ocf and ocf.value < 0:
        w.add(f"{ocf.period} 年经营活动现金流净额为 {fmt(ocf.value, ocf.unit)}，经营回款承压", "bear", [ocf.id], 9.0, "现金流")
        cash = data.latest("cash")
        if cash:
            r = reg.derive("runway", "现金可支撑年数", cash.period, "年", cash.id, ocf.id)
            w.add(f"货币资金 {fmt(cash.value, cash.unit)}，按当年经营现金净流出测算约可支撑 {fmt(r.value, '年')}", "neutral", [cash.id, ocf.id, r.id], topic="现金流")
    elif ocf and np_latest and np_latest.value > 0:
        r = reg.derive("ratio", "经营现金流与净利润之比", ocf.period, "倍", ocf.id, np_latest.id)
        stance = "bull" if r.value >= 1.0 else "bear" if r.value < 0.7 else "neutral"
        w.add(f"经营活动现金流净额 {fmt(ocf.value, ocf.unit)}，为归母净利润的 {fmt(r.value, '倍')}", stance, [ocf.id, np_latest.id, r.id], r.value * 5, "现金流")

    for key, label in (("receivables", "应收账款"), ("inventory", "存货")):
        pair = _pair(data, key)
        if pair and rev_growth is not None:
            a, b = pair
            if a.value == 0:
                w.add(f"上年{label}为零，无法计算同比增速", "gap", [a.id])
                continue
            g = reg.derive("growth", f"{label}同比增速", b.period, "%", a.id, b.id)
            if g.value - rev_growth > 10:
                comparison = (
                    "营业收入同比持平" if rev_growth == 0
                    else f"变动率明显高于营业收入增速 {fmt(rev_growth, '%', preserve_nonzero=True)}"
                )
                w.add(
                    f"{label}{_yoy(g.value)}，{comparison}",
                    "bear",
                    [b.id, g.id, rev_growth_id],
                    g.value - rev_growth,
                    "营运资本",
                )

    debt = _pair(data, "debt_ratio")
    if debt:
        a, b = debt
        d = reg.derive("change", "资产负债率变动", b.period, "个百分点", a.id, b.id)
        if b.value >= 50 and d.value >= 3:
            w.add(f"资产负债率升至 {fmt(b.value, '%')}，较上年提高 {fmt(d.value, '个百分点')}", "bear", [b.id, d.id], d.value * 2, "负债")
        elif d.value <= -1:
            w.add(f"资产负债率降至 {fmt(b.value, '%')}，较上年下降 {fmt(abs(d.value), '个百分点')}", "bull", [b.id, d.id], abs(d.value), "负债")
        elif d.value == 0:
            w.add(f"资产负债率为 {fmt(b.value, '%')}，与上年持平", "neutral", [b.id, d.id], topic="负债")
        else:
            verb = "提高" if d.value > 0 else "下降"
            amount = fmt(abs(d.value), "个百分点", preserve_nonzero=True)
            w.add(f"资产负债率为 {fmt(b.value, '%')}，较上年{verb} {amount}", "neutral", [b.id, d.id], topic="负债")

    rnd, rev_latest = data.latest("rnd"), data.latest("revenue")
    if rnd and rev_latest and rev_latest.value == 0:
        w.add("营业收入为零，无法计算研发费用率", "gap", [rev_latest.id])
    elif rnd and rev_latest:
        r = reg.derive("ratio_pct", "研发费用率", rnd.period, "%", rnd.id, rev_latest.id)
        w.add(f"研发费用 {fmt(rnd.value, rnd.unit)}，占营业收入 {fmt(r.value, '%')}", "neutral", [rnd.id, rev_latest.id, r.id], topic="研发")
    return w.items


def news(data: CompanyData, reg: Registry, focus: list[str], expert: str = "news") -> list[Finding]:
    w = _Writer(expert, "news", focus)
    items = data.statements_of("news")
    if not items:
        w.add("未找到可核验的近期新闻资料，新闻维度资料不足", "gap", [])
        return w.items
    stance_of = {"positive": "bull", "negative": "bear", "neutral": "neutral"}
    for s in items:
        quoted = "、".join(f"{data.facts[f].metric} {fmt(data.facts[f].value, data.facts[f].unit)}" for f in s.facts if f in data.facts)
        text = f"{s.text}（{quoted}）" if quoted else s.text
        w.add(text, stance_of.get(s.tone, "neutral"), [s.id, *[f for f in s.facts if f in data.facts]], 4.0, s.topic)
    positives = [s for s in items if s.tone == "positive"]
    negatives = [s for s in items if s.tone == "negative"]
    for p in positives:
        for n in negatives:
            if {p.topic, n.topic} in CONFLICTING_TOPICS:
                w.add(f"新闻信号存在分歧：“{p.text}”与“{n.text}”方向相反，需要交叉验证", "conflict", [p.id, n.id], 6.0, "分歧")
    return w.items


def industry(data: CompanyData, reg: Registry, focus: list[str], expert: str = "industry") -> list[Finding]:
    w = _Writer(expert, "industry", focus)
    size, growth = data.latest("market_size"), data.latest("market_growth")
    if size and growth:
        stance = "bull" if growth.value >= 10 else "bear" if growth.value < 3 else "neutral"
        w.add(f"{size.period} 年行业市场规模 {fmt(size.value, size.unit)}，{_yoy(growth.value)}", stance, [size.id, growth.id], abs(growth.value) / 2, "行业景气")
    elif size:
        w.add(f"{size.period} 年行业市场规模 {fmt(size.value, size.unit)}，缺少增速数据", "neutral", [size.id])
    else:
        w.add("缺少行业规模与增速数据，行业维度资料不足", "gap", [])
    rev = data.latest("revenue")
    if size and rev and size.value == 0:
        w.add("行业市场规模为零，无法计算营收占比", "gap", [size.id])
    elif size and rev:
        r = reg.derive("ratio_pct", "营收占行业规模比例", rev.period, "%", rev.id, size.id)
        w.add(f"公司营业收入约占行业规模的 {fmt(r.value, '%')}", "neutral", [rev.id, size.id, r.id], topic="竞争格局")
    stance_of = {"positive": "bull", "negative": "bear", "neutral": "neutral"}
    for s in data.statements_of("ind"):
        w.add(s.text, stance_of.get(s.tone, "neutral"), [s.id], 3.0, s.topic)
    return w.items


def valuation(data: CompanyData, reg: Registry, focus: list[str], expert: str = "valuation") -> list[Finding]:
    w = _Writer(expert, "valuation", focus)
    price, shares, profit, rev = data.latest("price"), data.latest("shares"), data.latest("net_profit"), data.latest("revenue")
    if not (price and shares and profit):
        w.add("缺少股价、股本或净利润数据，无法估值", "gap", [])
        return w.items
    if shares.value <= 0:
        w.add("总股本小于或等于零，无法计算每股收益", "gap", [shares.id])
        return w.items
    eps = reg.derive("ratio", "每股收益", profit.period, "元", profit.id, shares.id)
    if eps.value <= 0:
        reason = "公司亏损" if eps.value < 0 else "净利润为零"
        w.add(f"{profit.period} 年每股收益为 {fmt(eps.value, '元')}，{reason}，市盈率不适用", "gap", [eps.id], topic="估值方法")
        if not rev:
            w.add("缺少营业收入，无法计算市销率", "gap", [])
        elif rev.value <= 0:
            w.add("营业收入小于或等于零，无法计算市销率", "gap", [rev.id])
        else:
            cap = reg.derive("product", "总市值", price.period, "亿元", price.id, shares.id)
            ps = reg.derive("ratio", "市销率", price.period, "倍", cap.id, rev.id)
            w.add(f"按总市值 {fmt(cap.value, '亿元')} 计算，市销率约 {fmt(ps.value, '倍')}", "neutral", [cap.id, rev.id, ps.id], topic="估值方法")
    else:
        pe = reg.derive("ratio", "市盈率", price.period, "倍", price.id, eps.id)
        peers = data.series("peer_pe")
        med = None
        if peers:
            med = reg.derive("median", "可比公司市盈率中位数", price.period, "倍", *[p.id for p in peers])
        if med and med.value > 0:
            prem = reg.derive("premium", "相对可比公司溢价", price.period, "%", pe.id, med.id)
            stance = "bear" if prem.value > 30 else "bull" if prem.value < -10 else "neutral"
            pe_text, median_text = fmt(pe.value, "倍"), fmt(med.value, "倍")
            if prem.value == 0:
                comparison = f"与可比公司中位数 {median_text}持平"
            else:
                word = "溢价" if prem.value > 0 else "折价"
                benchmark = "" if pe_text == median_text else f" {median_text}"
                comparison = f"较可比公司中位数{benchmark}{word} {fmt(abs(prem.value), '%', preserve_nonzero=True)}"
            w.add(
                f"按股价 {fmt(price.value, '元')}、每股收益 {fmt(eps.value, '元')} 计算，市盈率 {pe_text}，{comparison}",
                stance,
                [price.id, eps.id, pe.id, med.id, prem.id],
                abs(prem.value) / 5,
                "估值",
            )
        else:
            w.add(f"按股价 {fmt(price.value, '元')}、每股收益 {fmt(eps.value, '元')} 计算，市盈率 {fmt(pe.value, '倍')}", "neutral", [price.id, eps.id, pe.id], topic="估值")
            if med:
                w.add("可比公司市盈率中位数小于或等于零，无法计算溢价", "gap", [med.id])
    if not data.series("peer_pe"):
        w.add("缺少可比公司估值数据，无法做相对估值", "gap", [], topic="估值方法")
    return w.items


EXPERT_FUNCS: dict[str, Callable[..., list[Finding]]] = {
    "financials": financials,
    "news": news,
    "industry": industry,
    "valuation": valuation,
}


def run_expert(name: str, data: CompanyData, reg: Registry, focus: list[str]) -> list[Finding]:
    return EXPERT_FUNCS[name](data, reg, focus)


def run_generalist(
    data: CompanyData, reg: Registry, focus: list[str], budget: int, experts: tuple[str, ...] | list[str] = EXPERTS
) -> list[Finding]:
    """Single-agent baseline: one context budget across the approved dimensions."""
    view = data.view(budget)
    out: list[Finding] = []
    for name in experts:
        for f in EXPERT_FUNCS[name](view, reg, focus, expert="generalist"):
            f.id = f"generalist-{len(out) + 1}"
            out.append(f)
    return out
