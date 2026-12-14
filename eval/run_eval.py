"""Offline comparison of five configurations on the demo companies.

single          one agent, one context budget, no debate, no verifier
multi           four parallel experts
multi+debate    experts + bull/bear debate
multi+verifier  experts + number verifier
full            experts + debate + verifier

The demo model can inject reproducible wording mistakes (a misquoted number, an unsourced
forecast) to imitate LLM errors. Scores exclude timing; they show what each part of the
architecture controls, not the research quality of a real model.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from equity_agents.data import CompanyData  # noqa: E402
from equity_agents.experts import EXPERTS  # noqa: E402
from equity_agents.graph import VARIANTS, EquityResearchSystem, timed_run  # noqa: E402
from equity_agents.llm import DemoModel  # noqa: E402
from equity_agents.provenance import Derived, Registry, audit_details  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent


def _can_value(data: CompanyData) -> bool:
    price, shares, profit, revenue = (data.latest(k) for k in ("price", "shares", "net_profit", "revenue"))
    if not (price and shares and shares.value > 0 and profit):
        return False
    return profit.value > 0 or bool(revenue and revenue.value > 0)


DIMENSION_DATA = {
    "financials": lambda d: bool(d.series("revenue")),
    "news": lambda d: bool(d.statements_of("news")),
    "industry": lambda d: bool(d.series("market_size")),
    "valuation": _can_value,
}


def _disclosed(s: dict[str, Any], data: CompanyData) -> bool:
    """A PE-method limitation alone does not disclose the missing peer data."""
    if s["kind"] != "gap" or s["section"] != "gaps":
        return False
    text = s["text"]
    if not any(word in text for word in ("缺少", "不足", "未找到", "没有", "缺失")):
        return False
    if s["dim"] == "valuation" and not data.series("peer_pe"):
        return "可比公司" in text
    if s["dim"] == "news":
        return "新闻" in text
    return True


def score(result: dict[str, Any], scenario: dict[str, Any], data: CompanyData, latency_ms: float) -> dict[str, Any]:
    sentences = result.get("sentences", [])
    reg = Registry(data, [Derived.from_dict(x) for x in result.get("derived", [])])
    with_data = [d for d in EXPERTS if DIMENSION_DATA[d](data)]
    sourced = []
    total = traced = 0
    for s in sentences:
        audit = audit_details(s["text"], s["refs"], reg, s.get("source", ""))
        traced += len(audit.hits)
        total += audit.total
        if audit.sourced and s["text"].strip():
            sourced.append(s)
    # These are structural measures. Number accuracy is scored separately above.
    covered = {s["dim"] for s in sourced if s["kind"] == "finding"
               and s["section"] == s["dim"] and s["dim"] in with_data}
    gap_dims = {s["dim"] for s in sentences if _disclosed(s, data)}
    summary = [s for s in sourced if s["section"] == "summary" and s["kind"] == "summary"]
    # Count each injection at most once. A repaired template or a substring
    # quoted inside a longer sentence cannot consume another injection.
    injected = Counter(x["text"].rstrip("。") for x in result.get("injected", []))
    remaining = Counter(s["text"].rstrip("。") for s in sentences if s["text"] != s.get("source"))
    return {
        "scenario": scenario["id"],
        "ticker": data.ticker,
        "fault_rate": scenario.get("fault_rate", 0),
        "coverage": len(covered) / len(with_data) if with_data else None,
        "gaps_expected": len(scenario["expect_gaps"]),
        "gaps_disclosed": len([g for g in scenario["expect_gaps"] if g in gap_dims]),
        "both_sides": int(any(s["stance"] == "bull" for s in summary) and any(s["stance"] == "bear" for s in summary)),
        "conflict_expected": int(scenario["expect_conflict"]),
        "conflict_in_summary": int(scenario["expect_conflict"] and any(s["stance"] == "conflict" for s in summary)),
        "numbers_total": total,
        "numbers_traced": traced,
        "injected": injected.total(),
        "leaked": (injected & remaining).total(),
        "sentences": len(sentences),
        "latency_ms": round(latency_ms, 1),
    }


def run_all(scenarios_path: Path = EVAL_DIR / "scenarios.json") -> dict[str, Any]:
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        data = CompanyData.load(scenario["ticker"])
        for name, config in VARIANTS.items():
            system = EquityResearchSystem(model=DemoModel(fault_rate=scenario["fault_rate"], seed=scenario["seed"]))
            result, latency = timed_run(system, scenario["ticker"], scenario["question"], config)
            rows.append({"variant": name, **score(result, scenario, data, latency)})
    return {"rows": rows, "summary": summarize(rows)}


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in VARIANTS:
        rs = [r for r in rows if r["variant"] == name]
        if not rs:
            continue
        coverage = [r["coverage"] for r in rs if r["coverage"] is not None]
        out[name] = {
            "runs": len(rs),
            "coverage": round(statistics.mean(coverage), 4) if coverage else None,
            "gap_disclosure": _ratio(sum(r["gaps_disclosed"] for r in rs), sum(r["gaps_expected"] for r in rs)),
            "both_sides": _ratio(sum(r["both_sides"] for r in rs), len(rs)),
            "conflict_in_summary": _ratio(sum(r["conflict_in_summary"] for r in rs), sum(r["conflict_expected"] for r in rs)),
            "traceable_numbers": _ratio(sum(r["numbers_traced"] for r in rs), sum(r["numbers_total"] for r in rs)),
            "injected": sum(r["injected"] for r in rs),
            "leaked": sum(r["leaked"] for r in rs),
            "latency_p50_ms": round(statistics.median(r["latency_ms"] for r in rs), 1),
        }
    return out


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def to_markdown(results: dict[str, Any]) -> str:
    s = results["summary"]
    rows = results["rows"]
    tickers = {r["ticker"] for r in rows}
    scenarios = {r["scenario"] for r in rows}
    faults = {r["scenario"] for r in rows if r["fault_rate"] > 0}
    lines = [
        "# 离线评测结果",
        "",
        f"`python eval/run_eval.py` 在 {len(tickers)} 家虚构公司上运行 {len(scenarios)} 个场景，"
        f"涵盖 {len(s)} 种配置，共 {len(rows)} 次运行。其中 {len(faults)} 个场景注入数字误引和无来源预测。",
        "每对仅核验开关不同的配置使用相同的草稿。固定种子可复现质量指标，耗时随环境变化。结果仅适用于离线演示模型。",
        "",
        "| 配置 | 维度覆盖 | 缺口披露 | 结论含多空两面 | 分歧进入结论 | 数字可溯源 | 注入错误进入终稿 | 延迟 P50 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in s.items():
        lines.append(
            f"| {name} | {_pct(m['coverage'])} | {_pct(m['gap_disclosure'])} | {_pct(m['both_sides'])} | {_pct(m['conflict_in_summary'])} | "
            f"{_pct(m['traceable_numbers'])} | {m['leaked']}/{m['injected']} | {m['latency_p50_ms']} ms |"
        )
    lines += [
        "",
        "## 指标口径",
        "",
        "- **维度覆盖**按场景取平均。财务、新闻、行业分别以完整数据中有营收、新闻陈述、行业规模为条件。估值要求能计算市盈率或市销率。对应章节须有非空结论和有效引用。",
        "- **缺口披露**按预期缺口汇总。检查资料缺口章节是否明确披露新闻或可比公司资料缺失。仅写市盈率不适用不算披露缺少可比公司。",
        "- **结论含多空两面**统计带引用的摘要条目同时标有多方和空方的运行占比。注入的预测不计入。",
        "- **分歧进入结论**只统计预期存在分歧的场景，检查带引用的摘要条目是否标有分歧。以上结构指标不判断措辞是否忠实。",
        "- **数字可溯源**按终稿正文数字出现次数汇总，重复也计数。排除日期、期间、引用编号和附表。复算、单位和改写检查与核验器共用规则。",
        "- **注入错误进入终稿**按残留数 / 注入数列示。去掉句末句号后逐条匹配完整错误句，每次只计一次，排除已还原的模板和核验记录。",
        "- **延迟 P50**为自动确认下各次图执行耗时的中位数，不含建图、人工等待和评测打分。汇总表的破折号表示分母为零。",
        "",
        "## 逐场景明细",
        "",
        "| 场景 | 配置 | 覆盖 | 缺口 | 多空 | 分歧 | 可溯源数字 | 残留/注入 | 延迟 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results["rows"]:
        lines.append(
            f"| {r['scenario']} | {r['variant']} | {_pct(r['coverage'])} | {r['gaps_disclosed']}/{r['gaps_expected']} | {r['both_sides']} | "
            f"{r['conflict_in_summary']}/{r['conflict_expected']} | {r['numbers_traced']}/{r['numbers_total']} | {r['leaked']}/{r['injected']} | {r['latency_ms']} ms |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=EVAL_DIR)
    args = parser.parse_args(argv)
    results = run_all()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "RESULTS.md").write_text(to_markdown(results), encoding="utf-8")
    for name, m in results["summary"].items():
        print(f"{name:15s} coverage={_pct(m['coverage'])} traceable={_pct(m['traceable_numbers'])} leaked={m['leaked']}/{m['injected']} both_sides={_pct(m['both_sides'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
