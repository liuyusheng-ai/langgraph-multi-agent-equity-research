"""LangGraph orchestration.

orchestrator → human_review (interrupt: approve / edit / reject)
  → experts in parallel (Send per expert)  or  generalist (single-agent baseline)
  → join → debate (optional) → writer → verifier (optional) → finalize
"""

from __future__ import annotations

import operator
import time
import uuid
from dataclasses import asdict, dataclass, replace
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .data import DATA_DIR, CompanyData
from .debate import Argument, run_debate
from .experts import EXPERT_NAMES, EXPERTS, Finding, make_plan, run_expert, run_generalist
from .llm import DemoModel, WordingModel
from .provenance import Derived, Issue, Registry, audit_details
from .report import Sentence, compose, render


@dataclass(frozen=True)
class RunConfig:
    mode: str = "multi"  # multi | single
    debate: bool = True
    verifier: bool = True
    rounds: int = 2
    context_budget: int = 16  # items one agent call can read; applies to the single agent
    auto_approve: bool = False

    @property
    def variant(self) -> str:
        if self.mode == "single":
            return "single"
        parts = ["multi"] + (["debate"] if self.debate else []) + (["verifier"] if self.verifier else [])
        return "full" if self.debate and self.verifier else "+".join(parts)


VARIANTS: dict[str, RunConfig] = {
    "single": RunConfig(mode="single", debate=False, verifier=False),
    "multi": RunConfig(debate=False, verifier=False),
    "multi+debate": RunConfig(debate=True, verifier=False),
    "multi+verifier": RunConfig(debate=False, verifier=True),
    "full": RunConfig(),
}


class ResearchState(TypedDict, total=False):
    ticker: str
    question: str
    config: dict[str, Any]
    plan: dict[str, Any]
    decision: dict[str, Any]
    status: str
    findings: Annotated[list[dict[str, Any]], operator.add]
    derived: Annotated[list[dict[str, Any]], operator.add]
    debate: list[dict[str, Any]]
    sentences: list[dict[str, Any]]
    injected: list[dict[str, Any]]
    verification: dict[str, Any]
    report: str
    trace: Annotated[list[dict[str, Any]], operator.add]


def _review_summary(state: dict[str, Any], update: dict[str, Any]) -> str:
    decision = update.get("decision", {})
    if decision.get("auto"):
        return "自动同意研究计划"
    action = decision.get("action", "approve")
    if action == "reject":
        return "用户取消，不再继续"
    if action == "edit":
        kept = "、".join(EXPERT_NAMES[e] for e in update["plan"]["experts"])
        return f"用户调整计划，保留：{kept}"
    return "用户同意研究计划"


def _verifier_summary(state: dict[str, Any], update: dict[str, Any]) -> str:
    v = update["verification"]
    return (
        f"核对 {v['checked']} 句：改回 {len(v['repaired'])} 句，删除 {len(v['dropped'])} 句；"
        f"数字 {v['numbers_traced']}/{v['numbers_total']} 可溯源"
    )


SUMMARIES = {
    "orchestrator": lambda s, u: f"拆出 {len(u['plan']['steps'])} 个研究步骤，关注点：{'、'.join(u['plan']['focus'])}",
    "human_review": _review_summary,
    "expert": lambda s, u: f"{EXPERT_NAMES[s['expert']]}：{len(u['findings'])} 条结论，登记 {len(u['derived'])} 个派生数字",
    "generalist": lambda s, u: f"单 Agent：{len(u['findings'])} 条结论（单次最多读 {s['config']['context_budget']} 条资料）",
    "join": lambda s, u: f"汇总 {len(s.get('findings', []))} 条结论",
    "debate": lambda s, u: f"多空双方与主持人共 {len(u['debate'])} 段发言",
    "writer": lambda s, u: f"生成 {len(u['sentences'])} 句" + (f"，演示模型注入 {len(u['injected'])} 处错误" if u["injected"] else ""),
    "verifier": _verifier_summary,
    "finalize": lambda s, u: "已取消，未生成报告" if u.get("status") == "rejected" else f"报告 {len(u['report'])} 字",
}


def traced(node: str):
    """Record each node run in state["trace"]: how long it took and what it produced.

    A node paused by interrupt() raises before returning, so it is recorded once, when it
    finishes after the resume.
    """

    def decorate(fn):
        @wraps(fn)
        def wrapper(self, state):
            start = time.perf_counter()
            update = fn(self, state)
            entry = {"node": node, "ms": round((time.perf_counter() - start) * 1000, 3), "summary": SUMMARIES[node](state, update)}
            if node == "expert":
                entry["agent"] = state["expert"]
            return {**update, "trace": [entry]}

        return wrapper

    return decorate


class EquityResearchSystem:
    def __init__(self, model: WordingModel | None = None, data_dir: Path | str = DATA_DIR, checkpointer: Any = None) -> None:
        self.model = model or DemoModel()
        self.data_dir = data_dir
        self._data: dict[str, CompanyData] = {}
        self._writer_lock = Lock()
        self.graph = self._build().compile(checkpointer=checkpointer or InMemorySaver())

    # ---- public API -------------------------------------------------------------------------
    def run(self, ticker: str, question: str, config: RunConfig | None = None, thread_id: str | None = None) -> dict[str, Any]:
        cfg = config or RunConfig()
        thread_id = thread_id or str(uuid.uuid4())
        if self.graph.get_state(self._thread(thread_id)).values:
            raise ValueError("thread_id 已使用，请用 resume 继续或为新任务指定不同的 thread_id")
        state: ResearchState = {"ticker": ticker, "question": question.strip(), "config": asdict(cfg), "findings": [], "derived": [], "trace": []}
        return self._finish(self.graph.invoke(state, self._thread(thread_id)), thread_id)

    def resume(self, thread_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        """Answer the plan review: {"action": "approve"} / {"action": "reject"} /
        {"action": "edit", "experts": [...], "focus": [...]}."""
        if not isinstance(decision, dict) or decision.get("action") not in ("approve", "reject", "edit"):
            raise ValueError("请明确选择 approve、reject 或 edit")
        if "human_review" not in self.graph.get_state(self._thread(thread_id)).next:
            raise ValueError("该 thread_id 没有等待确认的计划")
        if decision["action"] == "edit":
            experts = decision.get("experts", list(EXPERTS))
            focus = decision.get("focus", [])
            if not isinstance(experts, list) or not experts or any(e not in EXPERTS for e in experts):
                raise ValueError("需保留至少一个有效专家")
            if not isinstance(focus, list) or not all(isinstance(f, str) for f in focus):
                raise ValueError("关注点必须是字符串列表")
        return self._finish(self.graph.invoke(Command(resume=decision), self._thread(thread_id)), thread_id)

    # ---- graph ------------------------------------------------------------------------------
    def _build(self) -> StateGraph:
        g = StateGraph(ResearchState)
        g.add_node("orchestrator", self._orchestrator)
        g.add_node("human_review", self._human_review)
        g.add_node("expert", self._expert)
        g.add_node("generalist", self._generalist)
        g.add_node("join", self._join)
        g.add_node("debate", self._debate)
        g.add_node("writer", self._writer)
        g.add_node("verifier", self._verifier)
        g.add_node("finalize", self._finalize)
        g.add_edge(START, "orchestrator")
        g.add_edge("orchestrator", "human_review")
        g.add_conditional_edges("human_review", self._dispatch, ["expert", "generalist", "finalize"])
        g.add_edge("expert", "join")
        g.add_edge("generalist", "join")
        g.add_conditional_edges("join", lambda s: "debate" if s["config"]["debate"] else "writer", ["debate", "writer"])
        g.add_edge("debate", "writer")
        g.add_conditional_edges("writer", lambda s: "verifier" if s["config"]["verifier"] else "finalize", ["verifier", "finalize"])
        g.add_edge("verifier", "finalize")
        g.add_edge("finalize", END)
        return g

    @traced("orchestrator")
    def _orchestrator(self, state: ResearchState) -> dict[str, Any]:
        data = self._load(state["ticker"])
        return {"plan": make_plan(state["question"], data), "status": "planned"}

    @traced("human_review")
    def _human_review(self, state: ResearchState) -> dict[str, Any]:
        if state["config"].get("auto_approve"):
            return {"decision": {"action": "approve", "auto": True}, "status": "approved"}
        answer = interrupt({"plan": state["plan"], "ask": "请确认研究计划：approve / edit / reject"})
        decision = answer if isinstance(answer, dict) else {"action": str(answer)}
        action = decision.get("action", "approve")
        if action == "reject":
            return {"decision": decision, "status": "rejected"}
        plan = dict(state["plan"])
        if action == "edit":
            plan["experts"] = list(dict.fromkeys(decision.get("experts", plan["experts"])))
            plan["focus"] = list(dict.fromkeys([*plan["focus"], *decision.get("focus", [])]))
            plan["steps"] = [s for s in plan["steps"] if s["expert"] in plan["experts"]]
        return {"plan": plan, "decision": decision, "status": "approved"}

    def _dispatch(self, state: ResearchState):
        if state.get("status") == "rejected":
            return "finalize"
        if state["config"]["mode"] == "single":
            return "generalist"
        return [Send("expert", {"ticker": state["ticker"], "expert": e, "focus": state["plan"]["focus"]}) for e in state["plan"]["experts"]]

    @traced("expert")
    def _expert(self, task: dict[str, Any]) -> dict[str, Any]:
        data = self._load(task["ticker"])
        reg = Registry(data)
        findings = run_expert(task["expert"], data, reg, task["focus"])
        return {"findings": [f.to_dict() for f in findings], "derived": [d.to_dict() for d in reg.derived.values()]}

    @traced("generalist")
    def _generalist(self, state: ResearchState) -> dict[str, Any]:
        data = self._load(state["ticker"])
        reg = Registry(data)
        findings = run_generalist(
            data, reg, state["plan"]["focus"], state["config"]["context_budget"], state["plan"]["experts"]
        )
        return {"findings": [f.to_dict() for f in findings], "derived": [d.to_dict() for d in reg.derived.values()]}

    @traced("join")
    def _join(self, state: ResearchState) -> dict[str, Any]:
        return {"status": "researched"}

    @traced("debate")
    def _debate(self, state: ResearchState) -> dict[str, Any]:
        findings = [Finding.from_dict(f) for f in state["findings"]]
        return {"debate": [a.to_dict() for a in run_debate(findings, state["config"]["rounds"])]}

    @traced("writer")
    def _writer(self, state: ResearchState) -> dict[str, Any]:
        reg = self._registry(state)
        findings = [Finding.from_dict(f) for f in state["findings"]]
        debate = [Argument.from_dict(a) for a in state.get("debate", [])]
        # The model has a mutable RNG and injection log. Reset at use, not before an
        # interrupt that may be resumed after other threads have already finished.
        # A downstream verifier toggle must not change the writer's draft.
        variant = replace(RunConfig(**state["config"]), verifier=False).variant
        with self._writer_lock:
            self.model.reset(f"{state['ticker']}:{state['question']}:{variant}")
            sentences = compose(findings, debate, self.model, reg)
            injected = list(self.model.injected)
        return {"sentences": [s.to_dict() for s in sentences], "injected": injected}

    @traced("verifier")
    def _verifier(self, state: ResearchState) -> dict[str, Any]:
        reg = self._registry(state)
        kept, dropped, repaired, traced = [], [], [], []
        total = ok = 0
        seen: set[tuple[str, str]] = set()

        def reasons(issues: list[Issue]) -> list[str]:
            return [i.reason + (f"（{i.number}）" if i.number else "") for i in issues]

        for raw in state["sentences"]:
            s = Sentence.from_dict(raw)
            audit = audit_details(s.text, s.refs, reg, s.source)
            if audit.issues:
                record = {"text": s.text, "section": s.section, "reasons": reasons(audit.issues)}
                if not s.source or s.source == s.text:
                    dropped.append(record)
                    continue
                audit = audit_details(s.source, s.refs, reg)
                if audit.issues:
                    record["reasons"].extend("原句：" + reason for reason in reasons(audit.issues))
                    dropped.append(record)
                    continue
                repaired.append({**record, "fixed": s.source})
                s.text = s.source
            kept.append(s.to_dict())
            total += audit.total
            ok += len(audit.hits)
            for number, ref in audit.hits:
                if (number, ref) not in seen:
                    seen.add((number, ref))
                    traced.append({"number": number, "ref": ref, "source": reg.describe(ref)})
        verification = {
            "checked": len(state["sentences"]),
            "repaired": repaired,
            "dropped": dropped,
            "traced": traced,
            "numbers_total": total,
            "numbers_traced": ok,
        }
        return {"sentences": kept, "verification": verification}

    @traced("finalize")
    def _finalize(self, state: ResearchState) -> dict[str, Any]:
        if state.get("status") == "rejected":
            return {"report": "", "status": "rejected"}
        data = self._load(state["ticker"])
        reg = self._registry(state)
        cfg = RunConfig(**state["config"])
        sentences = [Sentence.from_dict(s) for s in state["sentences"]]
        report = render(data, state["plan"], sentences, reg, cfg.variant, state.get("verification"), state.get("trace"))
        return {"report": report, "status": "completed"}

    # ---- helpers ----------------------------------------------------------------------------
    def _load(self, ticker: str) -> CompanyData:
        if ticker not in self._data:
            self._data[ticker] = CompanyData.load(ticker, self.data_dir)
        return self._data[ticker]

    def _registry(self, state: ResearchState) -> Registry:
        return Registry(self._load(state["ticker"]), [Derived.from_dict(d) for d in state.get("derived", [])])

    @staticmethod
    def _thread(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def _finish(self, result: dict[str, Any], thread_id: str) -> dict[str, Any]:
        out = dict(result)
        out["thread_id"] = thread_id
        interrupts = out.pop("__interrupt__", None)
        if interrupts:
            out["status"] = "awaiting_approval"
            out["review"] = interrupts[0].value
        return out


def timed_run(system: EquityResearchSystem, ticker: str, question: str, config: RunConfig) -> tuple[dict[str, Any], float]:
    start = time.perf_counter()
    result = system.run(ticker, question, replace(config, auto_approve=True))
    return result, (time.perf_counter() - start) * 1000
