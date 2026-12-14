"""Command line entry.

    python cli.py DEMO-A "评估示例智造的成长质量与估值风险"
    python cli.py DEMO-B "经营是否在恶化" --variant single --yes
    python cli.py DEMO-A "现金流质量" --faults 0.3 --yes      # imitate LLM wording mistakes
    python cli.py DEMO-A "现金流质量" --llm openai --yes     # needs EQUITY_LLM_* environment variables
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from equity_agents import VARIANTS, EquityResearchSystem
from equity_agents.data import available_tickers
from equity_agents.experts import EXPERTS
from equity_agents.llm import DemoModel, OpenAICompatibleModel
from equity_agents.report import NODE_TITLES


def ask(review: dict) -> dict:
    plan = review["plan"]
    print(f"\n研究计划：{plan['company']}{'（虚构公司）' if plan.get('fictional') else ''}")
    print(f"问题：{plan['question']}\n关注点：{'、'.join(plan['focus'])}")
    for step in plan["steps"]:
        print(f"  - {step['name']}：{step['task']}")
    while True:
        answer = input("\n确认执行？回车或 y 同意，n 取消，或输入保留的专家（如 financials,valuation）：").strip().lower()
        if answer in ("", "y", "yes"):
            return {"action": "approve"}
        if answer in ("n", "no"):
            return {"action": "reject"}
        experts = [e.strip() for e in answer.replace("，", ",").split(",")]
        if all(e in EXPERTS for e in experts):
            return {"action": "edit", "experts": list(dict.fromkeys(experts))}
        print("无法识别，请重新确认。可选专家为 " + ", ".join(EXPERTS))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多 Agent 上市公司研究（演示数据，仅供研究，不构成投资建议）")
    parser.add_argument("ticker", choices=available_tickers())
    parser.add_argument("question")
    parser.add_argument("--variant", choices=list(VARIANTS), default="full")
    parser.add_argument("--yes", action="store_true", help="自动确认研究计划")
    parser.add_argument("--faults", type=float, default=0.0, help="演示模型的错误注入概率（0–1）")
    parser.add_argument("--llm", choices=["demo", "openai"], default="demo")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--json", action="store_true", help="同时保存完整运行状态")
    parser.add_argument("--trace", action="store_true", help="打印每个节点的耗时和产出")
    args = parser.parse_args(argv)

    if args.llm == "openai":
        model = OpenAICompatibleModel.from_env()
        if model is None:
            print("未配置 EQUITY_LLM_BASE_URL / EQUITY_LLM_API_KEY / EQUITY_LLM_MODEL，已停止。", file=sys.stderr)
            return 2
    else:
        model = DemoModel(fault_rate=args.faults)

    system = EquityResearchSystem(model=model)
    result = system.run(args.ticker, args.question, replace(VARIANTS[args.variant], auto_approve=args.yes))
    if result["status"] == "awaiting_approval":
        result = system.resume(result["thread_id"], ask(result["review"]))
    if args.trace:
        print("\n运行轨迹：")
        for i, t in enumerate(result.get("trace", []), 1):
            print(f"  {i:>2}. {NODE_TITLES.get(t['node'], t['node'])}  {t['ms']:.1f} ms  {t['summary']}")
    if result["status"] == "rejected":
        print("已取消，本次没有生成报告。")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.ticker}-{args.variant}.md"
    path.write_text(result["report"], encoding="utf-8")
    if args.json:
        path.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    v = result.get("verification")
    print(f"\n报告已写入 {path}")
    if v:
        print(f"核验：数字 {v['numbers_traced']}/{v['numbers_total']} 可溯源，改回 {len(v['repaired'])} 句，删除 {len(v['dropped'])} 句")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
