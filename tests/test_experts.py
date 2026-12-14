from equity_agents.data import CompanyData
from equity_agents.debate import run_debate
from equity_agents.experts import Finding, make_plan, run_expert, run_generalist
from equity_agents.provenance import Registry


def _findings(ticker: str, expert: str):
    data = CompanyData.load(ticker)
    reg = Registry(data)
    return run_expert(expert, data, reg, ["营收与利润增速"]), reg


def test_plan_lists_four_experts_and_question_focus():
    plan = make_plan("评估成长质量与估值风险", CompanyData.load("DEMO-A"))
    assert plan["experts"] == ["financials", "news", "industry", "valuation"]
    assert plan["focus"][:2] == ["营收与利润增速", "相对估值与溢价"]
    assert plan["fictional"] is True


def test_financials_expert_reads_growth_and_working_capital():
    findings, _ = _findings("DEMO-A", "financials")
    texts = {f.stance: [] for f in findings}
    for f in findings:
        texts[f.stance].append(f.text)
    assert any("同比增长 18.4%" in t for t in texts["bull"])
    assert any("应收账款同比增长 33.0%" in t for t in texts["bear"])


def test_news_expert_flags_conflicting_signals():
    findings, _ = _findings("DEMO-B", "news")
    conflicts = [f for f in findings if f.stance == "conflict"]
    assert len(conflicts) == 1 and set(conflicts[0].refs) == {"B-S1", "B-S2"}


def test_loss_making_company_gets_gaps_instead_of_a_pe():
    news, _ = _findings("DEMO-C", "news")
    assert [f.stance for f in news] == ["gap"]
    valuation, reg = _findings("DEMO-C", "valuation")
    texts = " ".join(f.text for f in valuation)
    assert "市盈率不适用" in texts and "市销率约 23.7 倍" in texts and "缺少可比公司" in texts
    assert not any(d.metric == "市盈率" for d in reg.derived.values())


def test_single_agent_with_small_budget_sees_less():
    data = CompanyData.load("DEMO-A")
    small = run_generalist(data, Registry(data), [], budget=8)
    large = run_generalist(data, Registry(data), [], budget=200)
    assert len(small) < len(large)
    assert all(f.expert == "generalist" for f in large)


def test_debate_rebuttals_cite_the_point_they_answer():
    data = CompanyData.load("DEMO-A")
    reg = Registry(data)
    findings = [f for e in ("financials", "valuation") for f in run_expert(e, data, reg, [])]
    args = run_debate(findings, rounds=2)
    sides = [a.side for a in args if a.round > 0]
    assert sides == ["bull", "bear", "bull", "bear"]
    rebuttal = next(a for a in args if a.round == 2 and a.side == "bull")
    answered = next(a for a in args if a.round == 1 and a.side == "bear")
    assert set(answered.refs) <= set(rebuttal.refs)
    assert any(a.side == "moderator" and a.text.startswith("空方最有力") for a in args)


def test_debate_concedes_when_a_side_has_no_evidence():
    only_bull = [Finding("financials-1", "financials", "financials", "营收增长", "bull", ["A-REV-2025"], 5.0)]
    args = run_debate(only_bull, rounds=2)
    bear_lines = [a.text for a in args if a.side == "bear"]
    assert bear_lines[0].startswith("空方：没有找到")
    assert not any("最有力" in a.text and a.text.startswith("空方") for a in args)
