"""Number provenance.

Derived numbers retain their formula and inputs. When enabled, the verifier
checks recognized numeric claims in body sentences against those sentences' refs.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any, Callable, Iterable

from .data import CompanyData

DECIMALS = {"%": 1, "亿元": 1, "元": 2, "倍": 1, "亿股": 1, "家": 0, "个百分点": 1, "年": 1}

FORMULAS: dict[str, Callable[..., Decimal]] = {
    "growth": lambda prev, cur: (cur / prev - 1) * 100,  # year-on-year change in %
    "change": lambda prev, cur: cur - prev,  # absolute change (percentage points for % metrics)
    "ratio": lambda a, b: a / b,
    "ratio_pct": lambda a, b: a / b * 100,
    "product": lambda a, b: a * b,
    "premium": lambda a, b: (a / b - 1) * 100,
    "runway": lambda cash, flow: cash / -flow,  # years of cash at the current operating outflow
    "median": lambda *xs: statistics.median(xs),
}


def _calculate(formula: str, inputs: Iterable[float]) -> float:
    # Use the decimal values from the dataset, never the rounded display strings.
    values = [Decimal(str(x)) for x in inputs]
    result = float(FORMULAS[formula](*values))
    if not math.isfinite(result):
        raise ValueError("non-finite formula result")
    return result


def _rounded(value: float, places: int) -> str:
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_UP
        return f"{Decimal(str(value)):.{places}f}"


def fmt(value: float, unit: str, *, preserve_nonzero: bool = False) -> str:
    text = _rounded(value, DECIMALS.get(unit, 2))
    # A directional change needs at least one significant digit. Leave
    # ordinary levels and the default precision for other callers alone.
    if preserve_nonzero and value != 0 and Decimal(text).is_zero():
        text = _rounded(value, -Decimal(str(value)).adjusted())
    return text + "%" if unit == "%" else f"{text} {unit}"


@dataclass(frozen=True)
class Derived:
    id: str
    metric: str
    period: str
    value: float
    unit: str
    formula: str
    inputs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "inputs": list(self.inputs)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Derived":
        return cls(**{**raw, "inputs": tuple(raw["inputs"])})


class Registry:
    """Everything the report may cite: source facts, statements and derived numbers."""

    def __init__(self, data: CompanyData, derived: Iterable[Derived] = ()) -> None:
        self.data = data
        self.derived: dict[str, Derived] = {}
        for item in derived:
            self._register(item)

    def _register(self, item: Derived) -> None:
        if self.exists(item.id) and self.derived.get(item.id) != item:
            raise ValueError(f"conflicting reference: {item.id}")
        self.derived[item.id] = item

    def derive(self, formula: str, metric: str, period: str, unit: str, *inputs: str) -> Derived:
        value = _calculate(formula, (self.value(i) for i in inputs))
        item = Derived(f"D:{formula}:{metric}:{period}", metric, period, value, unit, formula, tuple(inputs))
        self._register(item)
        return item

    def exists(self, ref: str) -> bool:
        return ref in self.data.facts or ref in self.data.statements or ref in self.derived

    def value(self, ref: str) -> float:
        if ref in self.data.facts:
            return self.data.facts[ref].value
        if ref in self.derived:
            return self.derived[ref].value
        raise KeyError(ref)

    def recompute(self, ref: str, *, validate: bool = False) -> float:
        """Rebuild from facts. Optionally check every stored intermediate on the path."""
        visiting: set[str] = set()
        computed: dict[str, float] = {}

        def visit(key: str) -> float:
            if key in computed:
                return computed[key]
            if key in visiting:
                raise ValueError(f"circular reference: {key}")
            if key in self.data.facts:
                value = self.data.facts[key].value
                if not math.isfinite(value):
                    raise ValueError(f"non-finite fact: {key}")
                return value
            visiting.add(key)
            item = self.derived[key]
            value = _calculate(item.formula, (visit(i) for i in item.inputs))
            if validate and value != item.value:
                raise ValueError(f"inconsistent value: {key}")
            visiting.remove(key)
            computed[key] = value
            return value

        return visit(ref)

    def expand(self, refs: Iterable[str]) -> list[str]:
        """The refs plus everything they were derived from or quote, in a stable order."""
        out: list[str] = []
        stack = list(refs)
        while stack:
            ref = stack.pop(0)
            if ref in out:
                continue
            out.append(ref)
            if ref in self.derived:
                stack.extend(self.derived[ref].inputs)
            elif ref in self.data.statements:
                stack.extend(self.data.statements[ref].facts)
        return out

    def documents(self, refs: Iterable[str]) -> list[str]:
        docs: list[str] = []
        for ref in self.expand(refs):
            doc = None
            if ref in self.data.facts:
                doc = self.data.facts[ref].doc
            elif ref in self.data.statements:
                doc = self.data.statements[ref].doc
            if doc and doc not in docs:
                docs.append(doc)
        return docs

    def describe(self, ref: str) -> str:
        """Short provenance text for the report's number table."""
        if ref in self.data.facts:
            f = self.data.facts[ref]
            doc = self.data.documents[f.doc]
            return f"{f.metric}（{f.period}）· {doc.title} · {f.loc}"
        d = self.derived[ref]
        names = "、".join(self._name(i) for i in d.inputs)
        return f"{d.metric}（{d.period}）= {d.formula}({names})"

    def _name(self, ref: str) -> str:
        if ref in self.data.facts:
            f = self.data.facts[ref]
            return f"{f.metric} {f.period}"
        return self.derived[ref].metric


# Keep original offsets for the Arabic-number tokens shared with the injector.
# Calendar qualifiers must not consume a nearby financial amount.
CITATION_RE = re.compile(r"[\[【［]\s*\d+(?:\s*[,，、\-–—]\s*\d+)*\s*[\]】］]")
_YEAR_DIGITS = str.maketrans("〇零一二三四五六七八九", "00123456789")
_CN_YEAR = r"[一二][〇零一二三四五六七八九]{3}"
# "Q1 2025家" is a count, while "Q1 2025" is a period.
_END_PERIOD = r"(?![\d.]|\s*(?:亿|万|元|倍|家|股(?!价|本)|个?基点|个百分点|bps?|[%％‰]))"
DATE_RE = re.compile(
    r"(?<![\d.])(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?!\d)"
    rf"|(?:19|20)\d{{2}}[-/](?:0?[1-9]|1[0-2]){_END_PERIOD}"
    r"|(?:\d{4}\s*年\s*)?(?:\d{1,2}\s*[-至]\s*)?\d{1,2}\s*月(?:\s*\d{1,2}\s*[日号])?)"
)
YEAR_RE = re.compile(
    r"(?<![\d.])(?:FY\s*\d{4}(?:\s*(?:H[12]|Q[1-4]))?(?!\d)"
    rf"|(?:{_CN_YEAR}\s*[-/–—~～至到]\s*)?{_CN_YEAR}\s*财?年"
    rf"|(?<![a-z])(?:H[12]|Q[1-4])\s*(?:19|20)\d{{2}}{_END_PERIOD}"
    r"|\d{4}\s*FY(?![a-z])"
    r"|(?:\d{4}\s*(?:财?年)?\s*[-/–—~～至到]\s*)?\d{4}\s*"
    r"(?:财?年(?:\s*第?\s*[1-4]\s*季度)?|H[12](?!\d)|Q[1-4](?!\d))"
    r"|(?<![a-z])(?:H[12]|Q[1-4])(?![\d.]))", re.I
)
NUMBER_RE = re.compile(r"(?:[+＋\-−－][ \t]*)?(?:(?:\d{1,3}(?:[,，]\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)")
_TOKEN_RE = re.compile(
    rf"(?P<meta>{CITATION_RE.pattern}|{DATE_RE.pattern}|{YEAR_RE.pattern})"
    rf"|(?P<range>(?<=[\d%％])\s*-\s*(?=[\d.]))|{NUMBER_RE.pattern}", re.I
)
_UNITS = r"个百分点|百分比|个点|个?基点|bps?|[%％‰]|(?:万亿|亿|万)?(?:美元|港元|欧元|日元|元)|亿股|万股|股|倍|家|年|亿"
_UNIT_RE = re.compile(rf"\s*({_UNITS})", re.I)
_FALL = r"负增长|下降|下滑|下跌|减少|降低|回落|下行|收窄|恶化"
_RISE = r"增长|上升|上涨|增加|提高|提升|上行|回升|扩大"
_DOWN = re.compile(rf"(?:{_FALL}|降幅|折价|亏损|净流出|下调)(?:了|约|为)?\s*$")
_UP = re.compile(rf"(?:{_RISE}|溢价|上调)(?:了|约|为)?\s*$")
_CHANGE_AMOUNT = re.compile(rf"(?:{_FALL}|{_RISE}|改善|增幅|降幅)(?:了|约|为)?\s*$")
_MOVE_TO = re.compile(rf"(?:(?P<up>升|{_RISE})|降|{_FALL})(?:至|到)\s*$")
_NEGATION = r"(?:未[曾能]?|没有|并未|不再|并非|并无)(?:实现|出现|呈现)?(?:大幅|明显)?"
_NORMALIZE = str.maketrans({"−": "-", "－": "-", "＋": "+", "％": "%", ",": None, "，": None, " ": None, "\t": None})


# A year stated in the sentence must be one of the cited periods (or their inputs).
def stated_years(text: str) -> set[str]:
    # Reuse the tokenizer so a range contributes both years but [2024] and
    # financial amounts never supply one. Q1 and H1 can precede the year.
    years = set()
    for m in _TOKEN_RE.finditer(text):
        if m.lastgroup == "meta" and not CITATION_RE.fullmatch(m.group()):
            years.update(re.findall(r"(?:19|20)\d{2}", m.group().translate(_YEAR_DIGITS)))
    return years


# Metric words a sentence may put in front of a number, with the name they stand for.
# Longer words first, so 净利率 wins over 净利.
METRIC_TERMS = {
    "归母净利润": "归母净利润", "经营活动现金流": "经营活动现金流净额", "资产负债率": "资产负债率",
    "营业收入": "营业收入", "研发费用": "研发费用", "应收账款": "应收账款", "货币资金": "货币资金",
    "净利润": "归母净利润", "毛利率": "毛利率", "净利率": "净利率", "市盈率": "市盈率", "市销率": "市销率",
    "营收": "营业收入", "存货": "存货", "营业利润": "营业利润", "扣非净利润": "扣非净利润",
    "经营现金流": "经营活动现金流净额", "行业市场规模": "行业市场规模", "行业规模": "行业市场规模",
    "每股收益": "每股收益", "股价": "股价", "总市值": "总市值", "总股本": "总股本",
    "净资产收益率": "净资产收益率", "ROE": "净资产收益率", "EPS": "每股收益",
    "PE": "市盈率", "PS": "市销率", "研发费用率": "研发费用率", "市净率": "市净率", "PB": "市净率",
    "利润总额": "利润总额", "利润": "利润", "净利": "归母净利润",
    "其他业务毛利率": "其他业务毛利率", "非营业收入": "非营业收入", "可比公司中位数": "市盈率",
}
_METRIC_TERM_RE = re.compile("|".join(
    rf"(?<![a-z]){term}(?![a-z])" if term.isascii() else term
    for term in sorted(METRIC_TERMS, key=len, reverse=True)
), re.I)
_CLAUSE_BREAK = re.compile(r"[，,。；;、]")


def stated_metric(clause: str) -> str | None:
    """The metric word nearest to the end of a clause, if any."""
    found = _METRIC_TERM_RE.findall(clause)
    return found[-1].upper() if found else None


def metric_compatible(term: str, metric: str) -> bool:
    if term == "利润":
        return "利润" in metric
    return any(METRIC_TERMS[word.upper()] == METRIC_TERMS[term] for word in _METRIC_TERM_RE.findall(metric))


_CN_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"〇": 0, "两": 2} | {c: i + 1 for i, c in enumerate("壹贰叁肆伍陆柒捌玖")}
_CN_UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}
_CN_NUMERAL = rf"[{''.join(_CN_DIGITS)}{''.join(_CN_UNITS)}]+(?:点[{''.join(_CN_DIGITS)}]+)?"
CN_NUMBER_RE = re.compile(
    r"(?:(?P<sign>[负正+＋\-−－])\s*)?"
    rf"(?:百分之(?P<inner>[负正])?(?P<percent>{_CN_NUMERAL})(?P<extra>个百分点|个?基点|[%％‰])?"
    rf"|(?P<amount>{_CN_NUMERAL})\s*(?P<unit>{_UNITS}|成(?!本|绩|功|不变)(?P<part>[半{''.join(_CN_DIGITS)}])?))",
    re.I,
)


def parse_chinese_number(token: str) -> Decimal | None:
    """Parse 九十九 / 玖拾玖 / 五十八点六 style numbers below ten thousand."""
    whole, point, frac = token.partition("点")
    if not whole or (point and not frac) or any(c not in _CN_DIGITS for c in frac):
        return None
    if all(c in _CN_DIGITS for c in whole):
        integer = "".join(str(_CN_DIGITS[c]) for c in whole)
    else:
        total, last_unit, current = 0, 10000, None
        for i, ch in enumerate(whole):
            if ch in _CN_DIGITS:
                if current:  # two non-placeholder digits before a unit
                    return None
                current = _CN_DIGITS[ch]
                continue
            unit = _CN_UNITS.get(ch)
            if unit is None or unit >= last_unit:
                return None
            if i == 0 and unit == 10:  # 十 / 十五
                current = 1
            if not current:
                return None
            total += current * unit
            last_unit, current = unit, None
        integer = str(total + (current or 0))
    return Decimal(integer + ("." + "".join(str(_CN_DIGITS[c]) for c in frac) if frac else ""))


# A growth rate can itself be negative. Don't read the noun 增长率 as a verb.
_BARE_DIRECTION = re.compile(
    rf"(?P<neg>{_NEGATION})?"
    rf"(?:(?P<up>{_RISE}|高于上年)|{_FALL}|少于上年|低于上年)"
    r"(?!率|幅度|\s*(?:了|约|为)?\s*[\d+＋\-−－.])"
)
_TRANSITION = re.compile(r"扭亏(?:为盈)?|转为?(?:负值?|正值?|亏损?|盈利?)|(?:增速|增长率|净利润)为[正负](?![\d零一二三四五六七八九十百])")


def number_spans(text: str) -> list[re.Match[str]]:
    return [m for m in _TOKEN_RE.finditer(text) if not m.lastgroup]


def normalize_number(token: str) -> str:
    return token.translate(_NORMALIZE)


def extract_numbers(text: str) -> list[str]:
    return [normalize_number(m.group()) for m in number_spans(text)]


def matches(number: str, value: float) -> bool:
    """Compare at the displayed precision. Only unsigned tokens may express magnitude.

    The sentence audit additionally requires a negative direction word for an
    unsigned magnitude to match a negative value.
    """
    if not NUMBER_RE.fullmatch(number) or not math.isfinite(value):
        return False
    number = normalize_number(number)
    if (number.startswith("-") and value > 0) or (number.startswith("+") and value < 0):
        return False
    places = len(number.partition(".")[2])
    expected = value if number.startswith(("-", "+")) else abs(value)
    return Decimal(number) == Decimal(_rounded(expected, places))


@dataclass
class Issue:
    text: str
    reason: str
    number: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Audit:
    issues: list[Issue]
    hits: list[tuple[str, str]]  # one entry per matched occurrence, including repeats
    total: int
    sourced: bool


def _claim_spans(text: str) -> list[re.Match[str]]:
    # DemoModel mutates Arabic tokens only. The audit sees both scripts in
    # reading order, including additions/removals in a rewritten sentence.
    spans = number_spans(text)
    for m in CN_NUMBER_RE.finditer(text):
        # 年 usually marks a calendar period. Only the runway templates
        # cite durations, e.g. 可支撑十一点三年.
        if m["unit"] == "年" and not re.search(r"(?:支撑|维持|支持|持续)(?:约|近)?\s*$", text[:m.start()]):
            continue
        spans.append(m)
    return sorted(spans, key=lambda m: m.start())


def _claim(text: str, m: re.Match[str]) -> tuple[str, str]:
    if m.re is CN_NUMBER_RE:
        parsed = parse_chinese_number(m["amount"] or m["percent"])
        unit = (m["unit"] or "%").translate(_NORMALIZE)
        if parsed is None or m["extra"] or (m["sign"] and m["inner"]):
            return "", unit
        if unit.startswith("成"):
            part = 5 if m["part"] == "半" else _CN_DIGITS.get(m["part"], 0)
            parsed, unit = parsed * 10 + part, "%"
        sign = m["sign"] or m["inner"] or ""
        number = format(parsed, "f")
    else:
        match = _UNIT_RE.match(text, m.end())
        unit = match[1].translate(_NORMALIZE) if match else ""
        number = normalize_number(m.group())
        sign = text[:m.start()].rstrip()[-1:]
        if sign not in ("正", "负"):
            sign = ""
    sign = sign.translate(_NORMALIZE).replace("负", "-").replace("正", "+")
    return sign + number, "亿元" if unit == "亿" else unit


def _direction_matches(prefix: str, number: str, value: float) -> bool:
    if re.search(rf"{_NEGATION}(?:{_FALL}|{_RISE})\s*$", prefix):
        return False
    # The magnitude of a loss moves in the opposite direction to profit.
    loss = re.search(r"亏损额?[^，,。；;：:]*$", prefix)
    if loss and (prefix.rstrip().endswith(("从", "由")) or _MOVE_TO.search(prefix)):
        return value <= 0 and not number.startswith("+")
    if _DOWN.search(prefix):
        if loss and _CHANGE_AMOUNT.search(prefix):
            return value >= 0 and not number.startswith("-")
        return value <= 0 and not number.startswith("+")
    if _UP.search(prefix):
        if loss:
            return value <= 0 and not number.startswith("+")
        return value >= 0 and not number.startswith("-")
    return value >= 0 or number.startswith("-")


def _ratio_matches(registry: Registry, item: Derived, clause: str, term: str) -> bool:
    """A ratio may be named directly, or described in terms of its operands."""
    terms = [word.upper() for word in _METRIC_TERM_RE.findall(clause.replace("占收入", "占营业收入"))]
    numerator, denominator = (registry.data.facts.get(r) or registry.derived[r] for r in item.inputs)
    if item.formula == "ratio_pct" and len(terms) == 1 and "占比" in clause:
        return metric_compatible(term, numerator.metric) or metric_compatible(term, item.metric)
    if "中" in clause and "占比" in clause and len(terms) == 2:
        terms.reverse()
    elif not (re.search(r"占(?!比)|之比|比值|相当于|的\s*约?\s*$", clause)
              or (len(terms) >= 2 and re.search(r"[/／]|为|是", clause))):
        return not re.search(r"之比|占.+比例", item.metric) and metric_compatible(term, item.metric)
    return (bool(terms) and metric_compatible(terms[-1], denominator.metric)
            and (len(terms) == 1 or metric_compatible(terms[-2], numerator.metric)))


def _supports_metric(registry: Registry, ref: str, term: str, clause: str = "") -> bool:
    item = registry.data.facts.get(ref) or registry.derived[ref]
    if METRIC_TERMS[term] == "市盈率" and not re.search(r"溢价|折价", clause):
        if ("中位数" in clause) != ("中位数" in item.metric):
            return False
        if ("可比公司" in clause) != ("可比公司" in item.metric):
            return False
    if not isinstance(item, Derived):
        if re.search(r"占比|占(?:营业收入|营收|行业)", clause):
            return False
        if re.search(r"增速|增长率", clause) and not re.search(r"增速|增长率", item.metric):
            return False
        return metric_compatible(term, item.metric)

    def input_matches(i: str) -> bool:
        return metric_compatible(term, (registry.data.facts.get(i) or registry.derived[i]).metric)

    if item.formula in ("growth", "change"):
        if clause and not re.search(rf"同比|较上年|变动|差额|改善|增速|增幅|降幅|{_RISE}|{_FALL}", clause):
            return False
        return metric_compatible(term, item.metric) or any(map(input_matches, item.inputs))
    if item.formula in ("ratio", "ratio_pct"):
        return _ratio_matches(registry, item, clause, term)
    if item.formula == "premium" and re.search(r"溢价|折价", clause):
        return any(map(input_matches, item.inputs))
    if item.formula == "runway" and re.search(r"支撑|维持|支持|持续", clause):
        return any(map(input_matches, item.inputs))
    return metric_compatible(term, item.metric)


def _period_year(registry: Registry, ref: str) -> str:
    item = registry.data.facts.get(ref) or registry.derived.get(ref)
    match = re.search(r"(?:19|20)\d{2}", item.period.translate(_YEAR_DIGITS)) if item else None
    return match.group() if match else ""


def _claim_year(parts: list[str]) -> tuple[str, bool]:
    """Return the year local to the number and whether it names a comparison base."""
    clause = parts[-1]
    years = stated_years(clause)
    if not years and len(parts) > 1:
        heading = re.sub(r"(?:度|上半年|下半年|末)$", "", parts[-2].strip())
        if YEAR_RE.fullmatch(heading):
            years = stated_years(heading)
    if len(years) != 1:
        return "", False
    if re.search(r"(?:较|(?<!同)比)\s*(?:FY\s*)?(?:\d{4}|[一二][〇零])|相比", clause):
        return next(iter(years)), True
    # "2025年营收从上年的49.5..." describes an earlier value. By contrast
    # "从2024年的49.5..." explicitly binds the year to that starting value.
    if re.search(r"上年|去年|此前|从|由", clause) and not re.search(r"(?:从|由)\s*(?:FY\s*)?(?:\d{4}|[一二][〇零])", clause):
        return "", False
    return next(iter(years)), False


def _continued_metric(prefix: str) -> str | None:
    # An immediately following 同比 clause can omit the previous subject.
    # Never carry it across a quote or a full sentence boundary.
    match = re.search(r"([^，,。；;、：:“”]+)[，,：:]\s*(?:同比|较上年)[^，,。；;、：:“”]*$", prefix)
    return stated_metric(match[1]) if match else None


def _matches_change_role(prefix: str, suffix: str, ref: str, changes: list[Derived]) -> bool:
    """Distinguish the start, the end and the amount of a change."""
    linked = [d for d in changes if ref == d.id or ref in d.inputs]
    if not linked:
        return True
    move = _MOVE_TO.search(prefix)
    if move:
        loss = re.search(r"亏损额?[^，,。；;：:]*$", prefix)
        rising = bool(move["up"]) != bool(loss)
        return any(ref == d.inputs[1] and (d.value >= 0 if rising else d.value <= 0) for d in linked)
    if re.search(r"(?:从|由)[^，,。；;：:]*$", prefix) and _MOVE_TO.fullmatch(suffix.strip()):
        return any(ref == d.inputs[0] for d in linked)
    if _CHANGE_AMOUNT.search(prefix):
        return any(ref == d.id for d in linked)
    return True


def _direction_issues(text: str, registry: Registry, refs: list[str]) -> Iterable[Issue]:
    changes = [r for r in refs if r in registry.derived and registry.derived[r].formula in ("growth", "change")]

    def changes_for(term: str | None) -> list[float]:
        return [registry.value(r) for r in changes if not term or _supports_metric(registry, r, term)]

    # A rebuttal quotes another finding. Its subject and direction must not
    # be attributed to the response, or vice versa.
    for segment in re.finditer(r"[^，,。；;、：:“”]+", text):
        clause = segment.group()
        if re.search(r"升至|降至", clause):
            values = changes_for(stated_metric(clause))
            if values and not any(values):
                yield Issue(text, "方向与引用数据不符：实际持平")
        for m in _BARE_DIRECTION.finditer(clause):
            prefix = clause[:m.start()].strip()
            term = stated_metric(prefix) or _continued_metric(text[:segment.start() + m.start()])
            loss = "亏损" in prefix
            if loss:
                term = "净利润"
            if not term:
                qualifier = YEAR_RE.sub("", DATE_RE.sub("", prefix)).strip()
                if qualifier and not qualifier.startswith(("同比", "较上年")) and qualifier not in ("大幅", "小幅", "明显", "显著", "持续"):
                    continue
            values = changes_for(term)
            if not values:
                continue
            up = bool(m["up"]) ^ bool(m["neg"]) ^ loss
            if not any(values) and not m["neg"]:
                yield Issue(text, "方向与引用数据不符：实际持平")
            elif up and all(v < 0 for v in values):
                yield Issue(text, "方向与引用数据相反：实际为下降")
            elif not up and all(v > 0 for v in values):
                yield Issue(text, "方向与引用数据相反：实际为增长")

        for m in _TRANSITION.finditer(clause):
            prefix = clause[:m.start()]
            if re.search(rf"{_NEGATION}(?:由盈(?:利)?|由亏(?:损)?)?$", prefix):
                continue
            term = stated_metric(clause[:m.end()])
            positive = m.group().endswith(("正", "正值", "盈", "盈利", "扭亏"))
            if re.search(r"增速|增长率|变动率", clause[:m.end()]) or (not term and "转" in m.group() and "盈" not in m.group() and "亏" not in m.group()):
                # Only the sign of this period's rate is available.
                rates = changes_for(term)
                if rates and all(v <= 0 if positive else v >= 0 for v in rates):
                    yield Issue(text, "方向与引用数据相反：不支持" + m.group())
                continue
            # A fall in profit is not a loss. Check cited levels only.
            if not term and ("盈" in m.group() or "亏" in m.group()):
                term = "净利润"
            if not term:
                continue
            facts = [registry.data.facts[r] for r in refs if r in registry.data.facts
                     and metric_compatible(term, registry.data.facts[r].metric)]
            values = [f.value for f in sorted(facts, key=lambda f: f.period)]
            if not values:
                continue
            sign = 1 if positive else -1
            transition = "转" in m.group() or "扭亏" in m.group()
            if values[-1] * sign <= 0 or (transition and len(values) > 1 and values[-2] * sign > 0):
                yield Issue(text, "方向与引用数据相反：不支持" + m.group())


def audit_details(text: str, refs: list[str], registry: Registry, source: str = "") -> Audit:
    """Check the reference graph and count occurrences, independently of rendering."""
    issues: list[Issue] = []
    hits: list[tuple[str, str]] = []
    pool: list[tuple[str, float, str]] = []
    invalid: set[str] = set()
    for ref in registry.expand(refs):
        if not registry.exists(ref):
            invalid.add(ref)
            issues.append(Issue(text, f"引用不存在：{ref}"))
            continue
        if ref in registry.data.statements:
            continue
        item = registry.data.facts.get(ref) or registry.derived[ref]
        try:
            value = registry.recompute(ref, validate=True)
        except (KeyError, ValueError, TypeError, ArithmeticError, RecursionError):
            invalid.add(ref)
            reason = "派生数字与公式不符" if ref in registry.derived else "来源数字无效"
            issues.append(Issue(text, f"{reason}：{item.metric}"))
            continue
        pool.append((ref, value, item.unit))

    if invalid:
        # Inputs reachable only through a broken formula are not independent citations.
        reachable = set(registry.expand(r for r in refs if r not in invalid))
        pool = [entry for entry in pool if entry[0] in reachable]
    sourced = not invalid and bool(registry.documents(refs))
    spans = _claim_spans(text)
    # Comparing the ordered template tokens prevents borrowing a different period's
    # value from the same citation pool, or turning an amount into a date/citation.
    original = None
    if source and text != source:
        original = [_claim(source, m) for m in _claim_spans(source)]
        if len(spans) != len(original):
            issues.append(Issue(text, "改写改变了数字个数"))

        def metadata(sentence: str) -> list[str]:
            return [re.sub(r"\s+", "", m.group()) for m in _TOKEN_RE.finditer(sentence) if m.lastgroup == "meta"]

        if metadata(text) != metadata(source):
            issues.append(Issue(text, "改写改变了时间或引用编号"))

    years = {ref: _period_year(registry, ref) for ref, _, _ in pool}
    cited_years = set(years.values()) - {""}
    if cited_years:
        for year in sorted(stated_years(text) - cited_years):
            issues.append(Issue(text, "句中年份与引用期间不符", year))

    changes = [registry.derived[r] for r in years if r in registry.derived
               and registry.derived[r].formula in ("growth", "change")]
    paired = []
    if len(spans) == 2 and "分别" in text[:spans[0].start()]:
        paired = [term.upper() for term in _METRIC_TERM_RE.findall(text[:spans[0].start()])]
    # A quoted finding can now end with a numberless comparison ("营收同比持平").
    # Keep that metric out of the reply without splitting labels like “净利润”：.
    reply = re.search(r"回应“[^”]*”\s*[：:]", text)
    for index, m in enumerate(spans):
        number, unit = _claim(text, m)
        chinese = m.re is CN_NUMBER_RE
        label = m.group().strip() if chinese else number
        prefix = text[:m.start()]
        end = spans[index + 1].start() if index + 1 < len(spans) else len(text)
        unit_match = None if chinese else _UNIT_RE.match(text, m.end())
        suffix = text[unit_match.end() if unit_match else m.end():end]
        candidates = [
            ref for ref, value, expected_unit in pool
            if (not unit or unit == expected_unit)
            and _direction_matches(prefix, number, value)
            and matches(number, value)
            and _matches_change_role(prefix, suffix, ref, changes)
        ]
        if not candidates:
            issues.append(Issue(text, "中文数字无来源" if chinese else "数字无来源", label))
            continue
        if original is not None and (index >= len(original) or (number, unit) != original[index]):
            issues.append(Issue(text, "数字或单位与原句不符", label))
            continue

        # Equal rounded values may come from different facts. Apply the
        # metric and period filters before choosing or crediting a hit.
        start = spans[index - 1].end() if index else 0
        if reply and reply.end() <= m.start():
            start = max(start, reply.end())
        parts = _CLAUSE_BREAK.split(text[start:m.start()])
        clause = parts[-1]
        term = paired[index] if len(paired) == 2 else stated_metric(clause) or _continued_metric(prefix)
        if term:
            trailing = re.match(rf"\s*的?(?:同比)?(?:{_RISE}|{_FALL})", suffix)
            if trailing:
                clause += trailing.group()
            candidates = [r for r in candidates if _supports_metric(registry, r, term, clause)]
            if not candidates:
                issues.append(Issue(text, "指标名与引用不符", label))
                continue
        year, comparison = _claim_year(parts)
        if year:
            def period_of(r: str) -> str:
                item = registry.derived.get(r)
                if comparison and item and item.formula in ("growth", "change"):
                    return years[item.inputs[0]]
                return years[r]

            candidates = [r for r in candidates if period_of(r) in ("", year)]
            if not candidates:
                if year in cited_years:  # a different input supplied the year
                    issues.append(Issue(text, "句中年份与引用期间不符", year))
                continue
        hits.append((label, candidates[0]))

    issues.extend(_direction_issues(text, registry, [ref for ref, _, _ in pool]))
    return Audit(issues, hits, len(spans), sourced)


def audit_sentence(text: str, refs: list[str], registry: Registry) -> tuple[list[Issue], dict[str, str]]:
    """Compatibility view for callers that only need one ref per displayed number."""
    audit = audit_details(text, refs, registry)
    traced: dict[str, str] = {}
    for number, ref in audit.hits:
        traced.setdefault(number, ref)
    return audit.issues, traced
