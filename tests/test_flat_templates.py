"""Zero change, zero bases and small nonzero changes in generated findings."""

import re
from dataclasses import replace

import pytest

from equity_agents import EquityResearchSystem, RunConfig
from equity_agents.data import CompanyData
from equity_agents.experts import run_expert
from equity_agents.provenance import Registry, audit_details


def company(ticker, changes):
    data = CompanyData.load("DEMO-" + ticker)
    for ref, value in changes.items():
        data.facts[ref] = replace(data.facts[ref], value=value)
    return data


def finding(ticker, changes, expert, metric):
    data = company(ticker, changes)
    reg = Registry(data)
    items = run_expert(expert, data, reg, [])
    ref = next((d.id for d in reg.derived.values() if d.metric == metric), metric)
    matches = [f for f in items if ref in f.refs]
    if metric == "营业收入同比增速":
        # The working-capital comparison also cites revenue growth.
        matches = [f for f in matches if f.text.startswith("2025 年营业收入")]
    assert len(matches) == 1
    return matches[0], reg, ref


@pytest.mark.parametrize(("ticker", "changes", "expert", "metric", "expected", "stance"), [
    ("A", {"A-GM-2024": 33.4}, "financials", "毛利率变动", "毛利率为 33.4%，与上年持平", "neutral"),
    ("A", {"A-DEBT-2024": 38.2}, "financials", "资产负债率变动", "资产负债率为 38.2%，与上年持平", "neutral"),
    ("A", {"A-REV-2024": 58.6}, "financials", "营业收入同比增速", "营业收入 58.6 亿元，同比持平", "neutral"),
    ("A", {"A-NP-2024": 5.2}, "financials", "归母净利润同比增速", "归母净利润 5.2 亿元，同比持平", "neutral"),
    ("A", {"A-REV-2025": 30, "A-AR-2025": 11.2}, "financials", "应收账款同比增速", "应收账款同比持平", "bear"),
    ("B", {"B-REV-2025": 22, "B-INV-2025": 5.6}, "financials", "存货同比增速", "存货同比持平", "bear"),
    ("A", {"A-MGROW": 0}, "industry", "A-MGROW", "行业市场规模 980.0 亿元，同比持平", "bear"),
    ("A", {"A-PRICE": 29.25}, "valuation", "相对可比公司溢价", "与可比公司中位数", "neutral"),
])
def test_zero_changes_are_flat_and_keep_their_evidence(ticker, changes, expert, metric, expected, stance):
    item, reg, ref = finding(ticker, changes, expert, metric)
    assert expected in item.text and "持平" in item.text
    assert not re.search("升至|降至|增长|下降|提高|溢价|折价", item.text)
    assert item.stance == stance
    assert reg.recompute(ref, validate=True) == 0
    result = audit_details(item.text, item.refs, reg)
    assert not result.issues and result.total == len(result.hits) > 0
    if metric == "毛利率变动":
        assert result.hits == [("33.4", "A-GM-2025")]
        assert {"A-GM-2024", "A-GM-2025"} <= set(reg.expand(item.refs))
    if metric == "相对可比公司溢价":
        assert any(reg.derived[r].metric == "市盈率" for _, r in result.hits if r in reg.derived)


@pytest.mark.parametrize("mode", ["multi", "single"])
def test_flat_findings_survive_the_graph(mode, monkeypatch):
    data = company("A", {"A-GM-2024": 33.4, "A-DEBT-2024": 38.2, "A-REV-2024": 58.6,
                         "A-NP-2024": 5.2, "A-MGROW": 0, "A-PRICE": 29.25})
    system = EquityResearchSystem()
    monkeypatch.setattr(system, "_load", lambda ticker: data)
    result = system.run(data.ticker, "增长和估值", RunConfig(mode=mode, auto_approve=True, context_budget=200))
    check = result["verification"]
    assert not check["dropped"] and not check["repaired"]
    assert check["numbers_traced"] == check["numbers_total"] > 0
    findings = [s["text"] for s in result["sentences"] if s["kind"] == "finding"]
    for label in ("毛利率", "营业收入", "归母净利润", "资产负债率", "行业市场规模", "市盈率"):
        assert any(label in text and "持平" in text for text in findings)
    assert any("应收账款同比增长" in text and "营业收入同比持平" in text for text in findings)


@pytest.mark.parametrize(("changes", "expert", "metric", "word"), [
    ({"A-REV-2024": 58.61}, "financials", "营业收入同比增速", "下降"),
    ({"A-GM-2024": 33.3999}, "financials", "毛利率变动", "提高"),
    ({"A-GM-2024": 33.4001}, "financials", "毛利率变动", "下降"),
    ({"A-DEBT-2025": 39.4999}, "financials", "资产负债率变动", "下降"),
    ({"A-NP-2024": 5.1999}, "financials", "归母净利润同比增速", "增长"),
    ({"A-REV-2025": 30, "A-AR-2025": 11.201}, "financials", "应收账款同比增速", "增长"),
    ({"A-MGROW": -0.001}, "industry", "A-MGROW", "下降"),
    ({"A-PRICE": 29.2501}, "valuation", "相对可比公司溢价", "溢价"),
    ({"A-PRICE": 29.2499}, "valuation", "相对可比公司溢价", "折价"),
    ({"C-NP-2025": -4.499}, "financials", "归母净利润改善额", "收窄"),
])
def test_nonzero_change_does_not_print_a_zero_magnitude(changes, expert, metric, word):
    item, reg, ref = finding(next(iter(changes))[0], changes, expert, metric)
    assert word in item.text and "持平" not in item.text
    assert not re.search(r"(?<!\d)0\.0(?:%| 个百分点| 亿元)", item.text)
    if metric == "毛利率变动":
        assert "从 33.4% " not in item.text
    result = audit_details(item.text, item.refs, reg)
    assert not result.issues and result.total == len(result.hits)
    assert any(r == ref for _, r in result.hits)


def test_zero_base_is_not_a_computable_growth_rate():
    data = company("A", {"A-REV-2024": 0, "A-REV-2025": 0})
    reg = Registry(data)
    items = run_expert("financials", data, reg, [])
    assert any("上年营业收入为零" in f.text and f.stance == "gap" for f in items)
    assert not any(d.metric == "营业收入同比增速" for d in reg.derived.values())


def test_unchanged_loss_does_not_narrow():
    data = company("C", {"C-NP-2024": -2.1})
    items = run_expert("financials", data, Registry(data), [])
    assert any("仍处于亏损" in f.text for f in items)
    assert not any("收窄" in f.text for f in items)


def test_reply_to_flat_revenue_does_not_inherit_the_quoted_metric():
    reg = Registry(CompanyData.load("DEMO-A"))
    text = "多方回应“营业收入同比持平”：公司签订框架协议（框架协议金额 6.5 亿元）。"
    result = audit_details(text, ["A-S1", "A-ORDER"], reg)
    assert not result.issues and result.hits == [("6.5", "A-ORDER")]
    assert audit_details(text.replace("框架协议金额", "净利润"), ["A-ORDER"], reg).issues
    assert audit_details("“净利润”：58.6亿元", ["A-REV-2025"], reg).issues
