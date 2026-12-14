from equity_agents import VARIANTS, EquityResearchSystem, RunConfig
from equity_agents.llm import DemoModel

QUESTION = "评估示例智造的成长质量与估值风险"


def test_plan_waits_for_approval_then_runs():
    system = EquityResearchSystem()
    first = system.run("DEMO-A", QUESTION)
    assert first["status"] == "awaiting_approval"
    assert first["review"]["plan"]["experts"] == ["financials", "news", "industry", "valuation"]
    assert "report" not in first or not first["report"]
    done = system.resume(first["thread_id"], {"action": "approve"})
    assert done["status"] == "completed" and done["report"].startswith("# 示例智造")


def test_edited_plan_only_runs_the_kept_experts():
    system = EquityResearchSystem()
    first = system.run("DEMO-A", QUESTION)
    done = system.resume(first["thread_id"], {"action": "edit", "experts": ["financials", "valuation"], "focus": ["现金流质量"]})
    assert {f["dimension"] for f in done["findings"]} == {"financials", "valuation"}
    assert "现金流质量" in done["plan"]["focus"]


def test_rejected_plan_produces_no_report():
    system = EquityResearchSystem()
    first = system.run("DEMO-A", QUESTION)
    done = system.resume(first["thread_id"], {"action": "reject"})
    assert done["status"] == "rejected" and done["report"] == ""
    assert not done["findings"]


def test_experts_run_in_parallel_and_report_cites_sources():
    result = EquityResearchSystem().run("DEMO-A", QUESTION, RunConfig(auto_approve=True))
    assert {f["dimension"] for f in result["findings"]} == {"financials", "news", "industry", "valuation"}
    report = result["report"]
    for heading in ("## 结论摘要", "## 多空辩论", "## 数字溯源", "## 参考来源"):
        assert heading in report
    assert "[1]" in report and "不构成任何投资建议" in report


def test_verifier_repairs_misquotes_and_drops_unsourced_forecasts():
    model = DemoModel(fault_rate=1.0, seed=3)
    result = EquityResearchSystem(model=model).run("DEMO-A", QUESTION, RunConfig(auto_approve=True))
    v = result["verification"]
    kinds = {x["kind"] for x in result["injected"]}
    assert kinds == {"misquote", "unsourced"}
    assert v["numbers_traced"] == v["numbers_total"] > 0
    assert v["repaired"] and any("预计下一年" in d["text"] for d in v["dropped"])
    final = " ".join(s["text"] for s in result["sentences"])
    assert "预计下一年" not in final


def test_without_verifier_injected_errors_reach_the_report():
    model = DemoModel(fault_rate=1.0, seed=3)
    result = EquityResearchSystem(model=model).run("DEMO-A", QUESTION, VARIANTS["multi"].__class__(debate=False, verifier=False, auto_approve=True))
    assert "verification" not in result
    assert "预计下一年" in result["report"]


def test_single_agent_variant_uses_the_generalist():
    result = EquityResearchSystem().run("DEMO-A", QUESTION, RunConfig(mode="single", debate=False, verifier=False, auto_approve=True))
    assert result["status"] == "completed"
    assert {f["expert"] for f in result["findings"]} == {"generalist"}
    assert "单 Agent" in result["report"]


def test_every_variant_completes_on_every_demo_company():
    for ticker in ("DEMO-A", "DEMO-B", "DEMO-C"):
        for name, cfg in VARIANTS.items():
            result = EquityResearchSystem().run(ticker, "整体经营质量如何", RunConfig(**{**cfg.__dict__, "auto_approve": True}))
            assert result["status"] == "completed", (ticker, name)
