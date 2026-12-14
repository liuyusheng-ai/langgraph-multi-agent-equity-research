from dataclasses import replace

import pytest

from cli import ask
from equity_agents import VARIANTS, EquityResearchSystem, RunConfig
from equity_agents.data import CompanyData
from equity_agents.debate import run_debate
from equity_agents.experts import Finding, make_plan, run_expert
from equity_agents.llm import DemoModel
from equity_agents.provenance import Registry, audit_sentence, extract_numbers
from equity_agents.report import Sentence


def verify(*sentences):
    return EquityResearchSystem()._verifier({
        "ticker": "DEMO-A", "sentences": [s.to_dict() for s in sentences],
    })


@pytest.mark.parametrize("changed", [
    "2025年营业收入49.5亿元。",  # another cited period
    "2025年营业收入。",          # erased number
    "2026年营业收入58.6亿元。",  # silently changed year
    "2025年营业收入58.6亿元。[99]",  # fabricated citation
    "2025年营业收入58.6%。",
    "2025年营业收入58.6亿元，EPS1.25元。",
])
def test_repair_even_when_rewrite_can_borrow_another_fact_or_hide_a_number(changed):
    source = "2025年营业收入58.6亿元。"
    result = verify(Sentence("financials", changed, ["A-REV-2024", "A-REV-2025"], source=source))
    v = result["verification"]
    assert [s["text"] for s in result["sentences"]] == [source]
    assert len(v["repaired"]) == 1 and not v["dropped"]
    assert v["numbers_traced"] == v["numbers_total"] == 1


def test_drop_if_template_also_fails_and_record_both_causes():
    bad = Sentence("news", "营收88.8亿元", ["A-REV-2025"], source="营收77.7亿元")
    result = verify(bad, replace(bad, source=""), replace(bad, refs=["invalid"], source="营收58.6亿元"))
    v = result["verification"]
    assert not result["sentences"] and not v["repaired"]
    assert len(v["dropped"]) == 3 and v["numbers_total"] == 0 and not v["traced"]
    reasons = " ".join(v["dropped"][0]["reasons"])
    assert "77.7" in reasons and "88.8" in reasons


def test_repeated_mentions_count_but_the_provenance_table_is_deduplicated():
    result = verify(Sentence("financials", "营收58.6亿元，即58.6亿元", ["A-REV-2025"]))
    v = result["verification"]
    assert v["numbers_total"] == v["numbers_traced"] == 2
    assert len(v["traced"]) == 1


def test_both_sides_rebuttals_and_concessions_reference_exact_quoted_findings():
    data = CompanyData.load("DEMO-A")
    items = [
        Finding("f-1", "financials", "financials", "营收58.6亿元", "bull", ["A-REV-2025"]),
        Finding("f-2", "financials", "financials", "利润5.2亿元", "bull", ["A-NP-2025"]),
        Finding("f-3", "financials", "financials", "研发4.7亿元", "bear", ["A-RND-2025"]),
        Finding("f-4", "financials", "financials", "应收14.9亿元", "bear", ["A-AR-2025"]),
    ]
    for args in (run_debate(items, rounds=3), run_debate(items[1:], rounds=3)):
        for a in args:
            quoted = [f for f in items if f.text in a.text]
            assert set(a.findings) == {f.id for f in quoted}
            assert set(a.refs) == {r for f in quoted for r in f.refs}
            assert not audit_sentence(a.text, a.refs, Registry(data))[0]


def test_debate_does_not_concede_when_neither_side_has_a_point():
    args = run_debate([], rounds=2)
    assert not any("承认这一点成立" in a.text for a in args)


def test_approval_cannot_silently_widen_a_plan():
    system = EquityResearchSystem()
    first = system.run("DEMO-A", "现金流")
    result = system.resume(first["thread_id"], {"action": "edit", "experts": ["news", "news"]})
    assert result["plan"]["experts"] == ["news"]
    assert len({f["id"] for f in result["findings"]}) == len(result["findings"])


@pytest.mark.parametrize("answer", [{}, {"action": "typo"}, {"action": "edit", "experts": []},
                                    {"action": "edit", "experts": ["unknown"]}])
def test_bad_approval_never_dispatches_all_experts(answer):
    system = EquityResearchSystem()
    first = system.run("DEMO-A", "现金流")
    with pytest.raises(ValueError):
        system.resume(first["thread_id"], answer)
    assert system.resume(first["thread_id"], {"action": "reject"})["status"] == "rejected"


def test_cli_typo_does_not_approve_all_experts(monkeypatch):
    answers = iter(["financial", "news"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    plan = make_plan("新闻", CompanyData.load("DEMO-A"))
    assert ask({"plan": plan}) == {"action": "edit", "experts": ["news"]}


def test_single_agent_honors_plan_edits():
    system = EquityResearchSystem()
    first = system.run("DEMO-A", "新闻", VARIANTS["single"])
    result = system.resume(first["thread_id"], {"action": "edit", "experts": ["news"]})
    assert {f["dimension"] for f in result["findings"]} == {"news"}


def test_thread_reuse_cannot_merge_companies_or_leak_previous_report():
    system = EquityResearchSystem()
    system.run("DEMO-A", "A", RunConfig(auto_approve=True), "same")
    with pytest.raises(ValueError, match="thread_id"):
        system.run("DEMO-B", "B", thread_id="same")


def test_interleaved_approvals_do_not_share_faults_or_random_state():
    system = EquityResearchSystem(DemoModel(.4))
    a = system.run("DEMO-A", "A")
    b = system.run("DEMO-B", "B")
    for pending in [b, a]:
        done = system.resume(pending["thread_id"], {"action": "approve"})
        fresh = EquityResearchSystem(DemoModel(.4)).run(done["ticker"], done["question"], RunConfig(auto_approve=True))
        assert done["injected"] == fresh["injected"]


class BadWording(DemoModel):
    def phrase(self, text):
        return text + "建议买入。"

    def forecast(self, refs, known_values):
        return "立刻卖出", refs


@pytest.mark.parametrize("cfg", [VARIANTS["full"], VARIANTS["single"]])
def test_even_unverified_reports_do_not_publish_trading_calls(cfg):
    result = EquityResearchSystem(BadWording()).run("DEMO-A", "建议增持", replace(cfg, auto_approve=True))
    assert "虚构" in result["report"] and "不构成任何投资建议" in result["report"]
    assert all(word not in result["report"] for word in ["买入", "卖出", "增持"])
    assert all("买入" not in s["text"] and "卖出" not in s["text"] for s in result["sentences"])


def test_templates_and_reports_preserve_all_clean_numbers():
    for ticker in ("DEMO-A", "DEMO-B", "DEMO-C"):
        data = CompanyData.load(ticker)
        assert data.fictional and all("虚构" in doc.publisher for doc in data.documents.values())
        result = EquityResearchSystem().run(ticker, "经营风险", RunConfig(auto_approve=True))
        v = result["verification"]
        assert not v["repaired"] and not v["dropped"]
        assert v["numbers_total"] == sum(len(extract_numbers(s["text"])) for s in result["sentences"])
        assert all(word not in result["report"] for word in ["买入", "卖出", "增持", "减持"])


@pytest.mark.parametrize(("expert", "zero_ref"), [
    ("financials", "A-REV-2024"), ("financials", "A-AR-2024"),
    ("financials", "A-REV-2025"), ("industry", "A-MSIZE"), ("valuation", "A-SHARES"),
    ("valuation", "C-REV-2025"), ("valuation", "A-PEER"),
])
def test_zero_denominators_become_explicit_gaps(expert, zero_ref):
    data = CompanyData.load("DEMO-" + zero_ref[0])
    for ref in data.facts:
        if ref.startswith(zero_ref):
            data.facts[ref] = replace(data.facts[ref], value=0)
    reg = Registry(data)
    items = run_expert(expert, data, reg, [])
    assert any(f.stance == "gap" and "零" in f.text for f in items)
    assert all(not audit_sentence(f.text, f.refs, reg)[0] for f in items)


def test_break_even_is_not_a_loss():
    data = CompanyData.load("DEMO-A")
    data.facts["A-NP-2025"] = replace(data.facts["A-NP-2025"], value=0)
    items = run_expert("valuation", data, Registry(data), [])
    assert not any("亏损" in f.text for f in items)
    assert any("市盈率不适用" in f.text for f in items)


def test_stale_and_unknown_resumes_are_rejected():
    system = EquityResearchSystem()
    done = system.run("DEMO-B", "现金流", RunConfig(auto_approve=True))
    for thread_id in (done["thread_id"], "missing"):
        with pytest.raises(ValueError, match="thread_id"):
            system.resume(thread_id, {"action": "reject"})


def test_negative_growth_is_a_decline_not_growth_with_a_negative_magnitude():
    data = CompanyData.load("DEMO-A")
    data.facts["A-MGROW"] = replace(data.facts["A-MGROW"], value=-3.5)
    reg = Registry(data)
    items = run_expert("industry", data, reg, [])
    assert any("同比下降 3.5%" in f.text for f in items)
    assert all(not audit_sentence(f.text, f.refs, reg)[0] for f in items)


def test_no_yoy_claim_across_a_missing_year():
    data = CompanyData.load("DEMO-A")
    del data.facts["A-REV-2024"]
    reg = Registry(data)
    items = run_expert("financials", data, reg, [])
    assert not any("营业收入" in f.text and "同比" in f.text for f in items)
    assert any("缺少上年" in f.text for f in items)
