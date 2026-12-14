from dataclasses import replace

import pytest

from equity_agents import VARIANTS
from equity_agents.data import CompanyData
from equity_agents.provenance import Derived
from equity_agents.report import Sentence
from eval.run_eval import score, summarize, to_markdown


def measure(*sentences, ticker="DEMO-A", derived=(), injected=(), gaps=(), data=None):
    result = {"sentences": [s.to_dict() for s in sentences], "derived": [d.to_dict() for d in derived],
              "injected": list(injected)}
    scenario = {"id": "test", "expect_gaps": list(gaps), "expect_conflict": True}
    return score(result, scenario, data or CompanyData.load(ticker), 1.2)


def test_count_occurrences_including_repeats_and_invalid_values():
    row = measure(Sentence("financials", "58.6亿元，58.6亿元，88.8亿元，88.8亿元[1, 2]", ["A-REV-2025"]))
    assert (row["numbers_traced"], row["numbers_total"]) == (2, 4)


def test_scoring_invalid_formula_does_not_credit_it_even_when_text_agrees():
    d = Derived("bad", "增速", "2025", 88.8, "%", "growth", ("A-REV-2024", "A-REV-2025"))
    row = measure(Sentence("financials", "增速88.8%，收入58.6亿元", [d.id, "A-REV-2025"]), derived=[d])
    assert (row["numbers_traced"], row["numbers_total"]) == (1, 2)


def test_coverage_requires_a_finding_with_sources_in_its_section():
    row = measure(Sentence("financials", "收入", dim="financials"),
                  Sentence("news", "新闻", ["unknown"], dim="news"),
                  Sentence("industry", "", ["A-MSIZE"], dim="industry"),
                  Sentence("summary", "估值", ["A-PRICE"], dim="valuation"))
    assert row["coverage"] == 0


def test_coverage_only_requires_valuation_when_it_can_be_calculated():
    data = CompanyData.load("DEMO-A")
    del data.facts["A-SHARES"]
    row = measure(Sentence("financials", "收入", ["A-REV-2025"], dim="financials"), data=data)
    assert row["coverage"] == pytest.approx(1/3)


def test_gap_credit_requires_the_expected_disclosure_in_the_gap_section():
    wrong = Sentence("gaps", "公司亏损，市盈率不适用。", ["C-NP-2025"], "gap", "gap", "valuation")
    absent = Sentence("summary", "新闻资料不足。", [], "gap", "gap", "news")
    kwargs = dict(ticker="DEMO-C", gaps=["news", "valuation"])
    assert measure(wrong, absent, **kwargs)["gaps_disclosed"] == 0
    actual = replace(wrong, text="缺少可比公司估值数据，无法做相对估值。", refs=[])
    assert measure(actual, actual, replace(absent, section="gaps"), **kwargs)["gaps_disclosed"] == 2


def test_summary_scores_only_sourced_summary_entries():
    bull = Sentence("summary", "渠道扩张", ["B-S1"], "summary", "bull")
    bear = Sentence("summary", "库存承压", ["B-S2"], "summary", "bear")
    conflict = Sentence("summary", "渠道和库存分歧", ["B-S1", "B-S2"], "summary", "conflict")
    row = measure(bull, replace(bear, refs=[]), replace(bear, kind="injected"),
                  replace(conflict, refs=["missing"]), replace(conflict, kind="debate"), ticker="DEMO-B")
    assert (row["both_sides"], row["conflict_in_summary"]) == (0, 0)
    row = measure(bull, bear, conflict, ticker="DEMO-B")
    assert (row["both_sides"], row["conflict_in_summary"]) == (1, 1)


def test_leaks_are_one_to_one_not_substrings_or_unmodified_templates():
    injection = {"text": "价格12元。", "kind": "misquote", "wrong": "12"}
    wrong = Sentence("valuation", injection["text"], source="价格10元。")
    row = measure(wrong, replace(wrong, text="原材料价格12元。"),
                  replace(wrong, source=wrong.text), injected=[injection] * 3)
    assert (row["leaked"], row["injected"]) == (1, 3)


def test_aggregate_uses_numbers_not_mean_of_percentages_and_no_empty_denominators():
    a = measure(Sentence("news", "金额6.5亿元", ["A-ORDER"]))
    b = measure(Sentence("news", "金额7.5亿元、8.5亿元、9.5亿元", ["A-ORDER"]))
    rows = [dict(r, variant=v, conflict_expected=0) for v in VARIANTS for r in (a, b)]
    summary = summarize(rows)
    assert summary["full"]["traceable_numbers"] == .25
    assert summary["full"]["gap_disclosure"] is None
    assert summary["full"]["conflict_in_summary"] is None


def test_eval_description_and_leak_fraction_are_consistent():
    row = measure(Sentence("summary", "预测。", kind="injected"),
                  injected=[{"text": "预测"}, {"text": "预测二"}])
    rows = [dict(row, variant=v, ticker="DEMO-A", fault_rate=1) for v in VARIANTS]
    md = to_markdown({"rows": rows, "summary": summarize(rows)})
    assert "1 家虚构公司" in md and "1 个场景" in md and "共 5 次" in md
    assert "注入/残留" not in md
    assert all("1/2" in line for line in md.splitlines() if line.startswith("| test |"))


def test_paired_verifier_runs_compare_the_same_injections():
    from equity_agents import EquityResearchSystem
    from equity_agents.llm import DemoModel

    def run(variant):
        system = EquityResearchSystem(DemoModel(.3, seed=11))
        return system.run("DEMO-A", "成长质量", replace(VARIANTS[variant], auto_approve=True))

    for base, checked in (("multi", "multi+verifier"), ("multi+debate", "full")):
        raw, verified = run(base), run(checked)
        assert raw["injected"] == verified["injected"] != []


def test_no_available_dimension_does_not_score_perfect_coverage():
    data = CompanyData.load("DEMO-A")
    data.facts.clear()
    data.statements.clear()
    row = measure(data=data)
    assert row["coverage"] is None
    rows = [dict(row, variant=v) for v in VARIANTS]
    assert summarize(rows)["full"]["coverage"] is None


def test_invalid_formula_does_not_supply_a_valid_reference_for_coverage():
    bad = Derived("bad", "变动", "2025", 58.6, "亿元", "change", ("A-REV-2024", "A-REV-2025"))
    row = measure(Sentence("financials", "变动58.6亿元", [bad.id], dim="financials"), derived=[bad])
    assert row["coverage"] == 0
    assert row["numbers_traced"] == 0


def test_published_readme_table_is_copied_from_the_offline_run():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    md = (root / "eval/RESULTS.md").read_text(encoding="utf-8")
    saved = json.loads((root / "eval/results.json").read_text(encoding="utf-8"))
    assert md == to_markdown(saved)
    for variant in VARIANTS:
        row = next(line for line in md.splitlines() if line.startswith(f"| {variant} |"))
        without_latency = row.rsplit("|", 2)[0] + "|"
        assert without_latency in readme.splitlines()
