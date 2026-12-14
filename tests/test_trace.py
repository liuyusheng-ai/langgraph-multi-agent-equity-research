from dataclasses import replace

from equity_agents import VARIANTS, EquityResearchSystem

QUESTION = "评估示例智造的成长质量与估值风险"


def nodes(result):
    return [t["node"] for t in result["trace"]]


def test_full_run_records_every_node_with_timing_and_summary():
    result = EquityResearchSystem().run("DEMO-A", QUESTION, replace(VARIANTS["full"], auto_approve=True))
    order = nodes(result)
    assert order[:2] == ["orchestrator", "human_review"]
    assert order.count("expert") == 4
    assert order[-5:] == ["join", "debate", "writer", "verifier", "finalize"]
    assert {t["agent"] for t in result["trace"] if t["node"] == "expert"} == {"financials", "news", "industry", "valuation"}
    assert all(t["ms"] >= 0 and t["summary"] for t in result["trace"])
    verifier = next(t for t in result["trace"] if t["node"] == "verifier")
    v = result["verification"]
    assert f"{v['numbers_traced']}/{v['numbers_total']}" in verifier["summary"]
    assert "## 运行轨迹" in result["report"]


def test_single_agent_trace_has_no_experts_debate_or_verifier():
    result = EquityResearchSystem().run("DEMO-B", "经营是否在恶化", replace(VARIANTS["single"], auto_approve=True))
    order = nodes(result)
    assert "generalist" in order
    assert not {"expert", "debate", "verifier"} & set(order)


def test_plan_review_is_recorded_once_after_resume():
    system = EquityResearchSystem()
    first = system.run("DEMO-A", QUESTION, VARIANTS["full"])
    assert first["status"] == "awaiting_approval"
    assert nodes(first) == ["orchestrator"]
    done = system.resume(first["thread_id"], {"action": "edit", "experts": ["financials", "valuation"]})
    order = nodes(done)
    assert order.count("human_review") == 1
    assert order.count("expert") == 2
    review = next(t for t in done["trace"] if t["node"] == "human_review")
    assert "财报专家" in review["summary"] and "估值专家" in review["summary"]


def test_rejected_run_traces_the_rejection():
    system = EquityResearchSystem()
    first = system.run("DEMO-C", "亏损阶段的现金流与估值", VARIANTS["full"])
    done = system.resume(first["thread_id"], {"action": "reject"})
    assert nodes(done) == ["orchestrator", "human_review", "finalize"]
    assert done["report"] == ""
