"""Adversarial examples for the tokenizer and the verification of a single sentence."""

from dataclasses import replace

import pytest

from equity_agents.data import CompanyData
from equity_agents.llm import DemoModel
from equity_agents.provenance import Derived, Registry, audit_sentence, extract_numbers, fmt, matches


@pytest.mark.parametrize(("text", "numbers"), [
    ("ROE15.2%，PE20倍，EPS1.25元", ["15.2", "20", "1.25"]),
    ("营收1,234.5万元，费用-12,345,678.90元", ["1234.5", "-12345678.90"]),
    (".5个百分点，EPS-.25元", [".5", "-.25"]),
    ("EPS−1.25元，增幅＋5％，净额－0.6亿元", ["-1.25", "+5", "-0.6"]),
    ("[1, 2][3，4] [ 5 – 7 ]【8】[9-11]和[12]，保留[58.6亿元]", ["58.6"]),
    ("2025财年营收2025万元", ["2025"]),
    ("2025-2026年，2024年至2025年，2025—2026 财年", []),
    ("2025H1，2026Q3，FY2025，2025 年第 2 季度", []),
    ("2026年12月13日，12月13日和2026-06-01、2026/6/1", []),
    ("支撑1.2025年，另有12025年和2025.5元，利润2.5亿元", ["1.2025", "12025", "2025.5", "2.5"]),
    ("2025 年营业收入58.6亿元[1][2]，2026年12月13日增长-5.2%", ["58.6", "-5.2"]),
])
def test_financial_tokens(text, numbers):
    assert extract_numbers(text) == numbers


def test_faults_and_verifier_use_identical_spans():
    model = DemoModel(fault_rate=1)
    metadata = "2025H1，2026年12月13日，[1, 2][ 3-5 ]"
    assert model.phrase(metadata) == metadata
    for number in ("ROE15.2%", "EPS−.6元", "营收1,234.5万元", "增长+0.5%"):
        changed = model.phrase(metadata + number)
        assert changed.startswith(metadata)
        assert len(extract_numbers(changed)) == 1
        assert extract_numbers(changed) != extract_numbers(number)


@pytest.mark.parametrize(("number", "value", "unit"), [
    ("2.68", 2.675, "元"), ("-2.68", -2.675, "元"), ("11.3", 11.25, "年"), ("1.01", 1.005, "元"),
])
def test_format_and_match_use_decimal_half_up(number, value, unit):
    assert matches(number, value)
    assert fmt(value, unit) == f"{number} {unit}"


def test_exact_shown_precision_and_explicit_signs():
    assert not matches("1.0000000001", 1.0)
    assert not matches("+5.2", -5.2)
    assert not matches("-5.2", 5.2)
    assert not matches("2.67", 2.675)
    assert matches("5.2", -5.2)  # existing two-argument magnitude API
    assert matches("1,234.50", 1234.5)
    assert not matches("nan", float("nan"))


@pytest.mark.parametrize(("ticker", "ref", "wrong", "right"), [
    ("DEMO-B", "B-OCF-2025", "现金流净额为0.6亿元", "现金流净额为−0.6亿元"),
    ("DEMO-A", "A-NP-2025", "净利润为−5.2亿元", "净利润为+5.2亿元"),
    ("DEMO-A", "A-REV-2025", "毛利率58.6％", "营业收入58.6亿元"),
    ("DEMO-A", "A-REV-2025", "营收58.6万元", "营收58.6亿元"),
    ("DEMO-A", "A-GM-2025", "毛利率33.4个百分点", "毛利率33.4%"),
    ("DEMO-A", "A-GM-2025", "毛利率33.4‰", "毛利率33.4％"),
    ("DEMO-A", "A-REV-2025", "ROE123.45%", "营业收入58.6亿元"),
])
def test_sign_and_unit_are_part_of_the_claim(ticker, ref, wrong, right):
    reg = Registry(CompanyData.load(ticker))
    issues, hits = audit_sentence(wrong, [ref], reg)
    assert issues and not hits
    assert not audit_sentence(right, [ref], reg)[0]


def test_direction_words_only_license_the_matching_sign():
    reg = Registry(CompanyData.load("DEMO-B"))
    growth = reg.derive("growth", "净利润同比", "2025", "%", "B-NP-2024", "B-NP-2025")
    assert not audit_sentence("同比下降36.4%", [growth.id], reg)[0]
    assert not audit_sentence("同比-36.4%", [growth.id], reg)[0]
    for text in ("同比增长36.4%", "同比+36.4%", "增长-36.4%", "同比下降+36.4%"):
        assert audit_sentence(text, [growth.id], reg)[0], text
    assert audit_sentence("同比下降12.0%", ["B-RAW"], reg)[0]
    assert not audit_sentence("毛利率降至31.8%", ["B-GM-2025"], reg)[0]


def test_recompute_uses_unrounded_inputs_and_decimal_arithmetic():
    data = CompanyData.load("DEMO-A")
    data.facts["A-NP-2025"] = replace(data.facts["A-NP-2025"], value=2.3)
    data.facts["A-SHARES"] = replace(data.facts["A-SHARES"], value=2.0)
    reg = Registry(data)
    eps = reg.derive("ratio", "EPS", "2025", "元", "A-NP-2025", "A-SHARES")
    pe = reg.derive("ratio", "PE", "2025", "倍", "A-PRICE", eps.id)
    reg.derived[eps.id] = replace(eps, value=99.0)
    assert reg.recompute(pe.id) == pytest.approx(39 / 1.15)
    issues, hits = audit_sentence("PE33.9倍", [pe.id], reg)
    assert issues and not hits  # the child is invalid even though PE recomputes
    data.facts["A-NP-2025"] = replace(data.facts["A-NP-2025"], value=2.55)
    change = reg.derive("change", "变动", "2025", "元", "A-SHARES", "A-NP-2025")
    assert change.value == reg.recompute(change.id) == 0.55


@pytest.mark.parametrize(("formula", "inputs", "value"), [
    ("ratio", ("A-REV-2025", "unknown"), 2),
    ("mystery", ("A-NP-2025",), 2),
    ("ratio", ("A-PRICE",), 2),
    ("median", (), 2),
    ("ratio", ("A-PRICE", "bad"), 2),
    ("ratio", ("A-PRICE", "zero"), 2),
    ("change", ("A-REV-2024", "A-REV-2025"), float("nan")),
    ("change", ("A-REV-2024", "A-REV-2025"), 9.1000001),
    ("change", ("A-REV-2024", "A-REV-2025"), 25),
])
def test_bad_derived_refs_fail_closed_instead_of_crashing_or_scoring(formula, inputs, value):
    data = CompanyData.load("DEMO-A")
    data.facts["zero"] = replace(data.facts["A-SHARES"], id="zero", value=0)
    bad = Derived("bad", "变动", "2025", value, "亿元", formula, inputs)
    issues, hits = audit_sentence(f"变动{value}亿元", [bad.id], Registry(data, [bad]))
    assert issues and not hits


def test_broken_indirect_statement_ref_is_not_silently_ignored():
    data = CompanyData.load("DEMO-A")
    del data.facts["A-ORDER"]
    issues, _ = audit_sentence("公司有订单。", ["A-S1"], Registry(data))
    assert any("A-ORDER" in i.reason for i in issues)


@pytest.mark.parametrize(("text", "numbers"), [
    ("FY2025H1，2025年1-3月，截至2026.12.13", []),
    ("2025 年 Q1 和 2025 年 Q2，CASH1.25元", ["1.25"]),
    ("增幅1.5%-3.5%，估值15-20倍", ["1.5", "3.5", "15", "20"]),
    ("现金流− 0.6亿元，营收1，234.5万元", ["-0.6", "1234.5"]),
])
def test_ranges_and_spaced_signs(text, numbers):
    assert extract_numbers(text) == numbers


def test_invalid_branch_cannot_borrow_a_matching_leaf_as_its_own_result():
    data = CompanyData.load("DEMO-A")
    bad = Derived("bad", "变动", "2025", 58.6, "亿元", "change", ("A-REV-2024", "A-REV-2025"))
    issues, hits = audit_sentence("变动58.6亿元", [bad.id], Registry(data, [bad]))
    assert issues and not hits


def test_explicit_plus_or_grouping_alone_is_not_a_numeric_injection():
    model = DemoModel(1)
    for token in ("+1", "-1", "+0"):
        wrong = model.phrase(token)
        assert float(wrong) != float(token)


def test_basis_points_and_percent_are_distinct():
    reg = Registry(CompanyData.load("DEMO-A"))
    assert audit_sentence("毛利率33.4bp", ["A-GM-2025"], reg)[0]


@pytest.mark.parametrize("kind", ["duplicate", "overlap", "infinite", "dangling"])
def test_dataset_rejects_ambiguous_or_invalid_sources(kind):
    raw = CompanyData.load("DEMO-A").raw
    if kind == "duplicate":
        raw["facts"].append(dict(raw["facts"][0], value=10000))
    elif kind == "overlap":
        raw["statements"][0]["id"] = raw["facts"][0]["id"]
    elif kind == "infinite":
        raw["facts"][0]["value"] = float("inf")
    else:
        raw["statements"][0]["facts"] = ["unknown"]
    with pytest.raises(ValueError):
        CompanyData.from_dict(raw)


def test_a_derived_id_cannot_overwrite_a_fact_or_an_earlier_formula():
    data = CompanyData.load("DEMO-A")
    reg = Registry(data)
    first = reg.derive("change", "差额", "2025", "亿元", "A-REV-2024", "A-REV-2025")
    with pytest.raises(ValueError):
        reg.derive("change", "差额", "2025", "亿元", "A-NP-2024", "A-NP-2025")
    assert reg.derived[first.id] == first
    with pytest.raises(ValueError):
        Registry(data, [replace(first, id="A-REV-2025")])
