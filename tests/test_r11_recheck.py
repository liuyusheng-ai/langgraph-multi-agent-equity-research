"""Recheck the actual expert citations with equivalent and contradictory wording."""

import pytest

from equity_agents.data import CompanyData
from equity_agents.experts import EXPERTS, run_expert
from equity_agents.provenance import Registry, audit_details, extract_numbers, stated_years


def audit(company, metrics, text, source=""):
    data = CompanyData.load("DEMO-" + company)
    reg = Registry(data)
    for expert in EXPERTS:
        run_expert(expert, data, reg, [])
    derived = {item.metric: item.id for item in reg.derived.values()}
    refs = [derived.get(name, name) for name in metrics.split()]
    assert all(reg.exists(r) for r in refs)
    return audit_details(text, refs, reg, source)


def check(company, metrics, valid, invalid):
    for text in valid:
        result = audit(company, metrics, text)
        assert not result.issues and result.total == len(result.hits), (text, result)
    for text in invalid:
        result = audit(company, metrics, text)
        assert result.issues, (text, result)


def test_comparison_year_is_not_the_year_of_the_change():
    check("A", "营业收入同比增速",
          ["营收较2024年增长18.4%", "营业收入比2024年增长18.4%", "与2024年相比营收增长18.4%"],
          ["2024年营收增长18.4%", "营收较2025年增长18.4%"])
    check("A", "毛利率变动", ["毛利率较2024年提高1.4个百分点"], ["毛利率较2025年提高1.4个百分点"])


def test_explicit_year_after_from_and_year_before_pause():
    check("A", "营业收入同比增速",
          ["2025年度，营业收入为58.6亿元", "营收由2024年的49.5亿元增长至2025年的58.6亿元"],
          ["2024年度，营业收入为58.6亿元", "2024年上半年，营业收入为58.6亿元",
           "营收由2024年的58.6亿元增长至2025年的58.6亿元"])


@pytest.mark.parametrize("suffix", ["家", "股", "个百分点", "基点", "万元", "亿股"])
def test_reverse_quarter_does_not_swallow_quantities(suffix):
    text = "Q1 2025" + suffix
    assert extract_numbers(text) == ["2025"]
    assert not stated_years(text)
    assert audit("B", "B-STORES", text).issues
    wrong = audit("B", "B-STORES", "新增便利店网点Q1 2026" + suffix)
    assert wrong.total == 1 and wrong.issues


def test_short_months_and_amounts():
    for date in ["2025/06", "2025-6", "2025-06"]:
        assert stated_years(date) == {"2025"} and not extract_numbers(date)
        check("A", "A-REV-2025", [date + "营收58.6亿元"], [date.replace("2025", "2024") + "营收58.6亿元"])
    assert extract_numbers("2025-06个百分点") == ["2025", "06"]
    assert extract_numbers("2025.06亿元") == ["2025.06"]


@pytest.mark.parametrize(("metric", "text"), [
    ("研发费用率", "研发费用与营业收入之比为8.0%"),
    ("研发费用率", "研发费用/营业收入为8.0%"),
    ("研发费用率", "营业收入中研发费用占比为8.0%"),
    ("经营现金流与净利润之比", "经营现金流/净利润为1.1倍"),
    ("经营现金流与净利润之比", "经营现金流相当于归母净利润的约1.1倍"),
    ("经营现金流与净利润之比", "经营现金流为净利润1.1倍"),
])
def test_ratio_paraphrases(metric, text):
    check("A", metric, [text], [])


@pytest.mark.parametrize(("metric", "text"), [
    ("营收占行业规模比例", "净利润占行业规模的6.0%"),
    ("营收占行业规模比例", "营业收入6.0%"),
    ("营收占行业规模比例", "营业收入占行业规模980亿元"),
    ("研发费用率", "净利润占营业收入8.0%"),
    ("研发费用率", "营业收入占营收8.0%"),
    ("经营现金流与净利润之比", "营业收入为净利润的1.1倍"),
    ("经营现金流与净利润之比", "归母净利润与经营现金流之比为1.1倍"),
])
def test_ratio_checks_both_operands_in_order(metric, text):
    check("A", metric, [], [text])


def test_derived_valuation_and_runway_can_name_their_inputs():
    check("A", "相对可比公司溢价",
          ["市盈率较可比公司中位数溢价33.3%", "相对可比公司市盈率中位数溢价33.3%"],
          ["股价溢价33.3%", "市盈率为33.3%"])
    check("C", "现金可支撑年数",
          ["按经营现金流测算可支撑11.3年", "用货币资金可维持11.3年"],
          ["经营现金流11.3年", "按净利润测算可支撑11.3年"])


def test_company_pe_and_peer_median_are_distinct_even_with_the_same_unit():
    check("A", "相对可比公司溢价",
          ["公司市盈率60.0倍，较可比公司市盈率中位数45.0倍溢价33.3%"],
          ["公司市盈率45倍", "可比公司市盈率中位数60倍", "市盈率38倍", "可比公司市盈率中位数38倍"])


def test_parallel_metrics_track_display_order():
    check("A", "A-REV-2025 A-NP-2025", ["营收和净利润分别为58.6亿元和5.2亿元"],
          ["营收和净利润分别为5.2亿元和58.6亿元"])


@pytest.mark.parametrize(("company", "metric", "source", "valid", "wrong"), [
    ("B", "B-STORES", "新增便利店网点1200家", "新增便利店网点一千二百家", "新增便利店网点一千三百家"),
    ("C", "现金可支撑年数", "可支撑11.3年", "可支撑十一点三年", "可支撑十二年"),
])
def test_chinese_rewrite_has_the_same_count(company, metric, source, valid, wrong):
    result = audit(company, metric, valid, source)
    assert result.total == len(result.hits) == 1 and not result.issues
    assert audit(company, metric, wrong).issues
    assert audit("A", "A-REV-2025", "二〇二五年营收五十八点六亿").total == 1


@pytest.mark.parametrize(("metric", "text"), [
    ("A-REV-2025", "营收五十八点六亿美元"), ("A-REV-2025", "营收58.6亿港元"),
    ("A-REV-2025", "营收五十八点六万亿元"), ("A-GM-2025", "毛利率33.4亿"),
    ("A-GM-2025", "毛利率三十三点四‰"), ("A-GM-2025", "毛利率三十三点四个基点"),
    ("A-GM-2025", "毛利率百分之三十三点四个百分点"),
])
def test_unit_does_not_match_only_a_prefix(metric, text):
    result = audit("A", metric, text)
    assert result.issues and not result.hits


@pytest.mark.parametrize(("right", "wrong"), [
    ("净利润增速为百分之负三十六点四", "净利润增速为百分之正三十六点四"),
    ("净利润增速为负36.4%", "净利润增速为正36.4%"),
])
def test_sign_inside_percent_phrase(right, wrong):
    result = audit("B", "归母净利润同比增速", right)
    assert not result.issues and result.total == len(result.hits) == 1
    assert audit("B", "归母净利润同比增速", wrong).issues
    assert audit("A", "A-GM-2025", "毛利率为负33.4%").issues


@pytest.mark.parametrize("modifier", ["显著", "实现", "快速", "大幅度", "大幅回升后继续"])
def test_direction_with_an_adverb(modifier):
    check("B", "归母净利润同比增速", ["同比下降"], ["同比" + modifier + "增长"])


def test_negation_under_a_negative_growth_rate():
    check("B", "归母净利润同比增速", ["净利润未实现增长", "净利润未出现增长", "净利润同比并非增长"],
          ["净利润未出现下降"])
    check("A", "营业收入同比增速", ["营收未出现下降"], ["营收同比未增长18.4%"])


def test_transition_paraphrases_keep_level_separate_from_rate():
    check("B", "归母净利润同比增速", ["净利润未由盈转亏", "净利润增速为负", "净利润同比负增长，降幅为36.4%"],
          ["净利润由盈利转为亏损", "净利润由盈转为亏损", "净利润转为负值", "净利润扭亏", "净利润增速为正"])
    check("C", "C-NP-2025", ["净利润为负"], ["净利润转为正值"])


def test_following_clause_cannot_borrow_another_metrics_growth():
    check("B", "归母净利润同比增速 营业收入同比增速",
          ["归母净利润1.4亿元，同比下降36.4%", "营业收入：同比增长，归母净利润：同比下降"],
          ["归母净利润1.4亿元，同比增长2.4%", "营收为34.0亿元，同比下降36.4%",
           "营业收入：同比下降，归母净利润：同比增长", "营收34.0亿元，同比下降；归母净利润1.4亿元，同比增长"])


def test_level_cannot_be_reported_as_growth_or_vice_versa():
    check("A", "营业收入同比增速", ["营业收入同比增长18.4%", "营收同比增加至58.6亿元"],
          ["营收同比增长58.6亿元", "同比增长58.6亿元"])
    check("A", "毛利率变动", ["毛利率同比提高1.4个百分点"], ["毛利率同比提高33.4%"])
    check("C", "归母净利润改善额", ["净利润较上年改善2.4亿元"], ["归母净利润为2.4亿元"])


def test_moving_to_a_level_checks_both_endpoints_and_direction():
    check("A", "毛利率变动", ["毛利率从32.0%升至33.4%"],
          ["毛利率从33.4%升至32.0%", "毛利率由32.0%降至33.4%", "毛利率升至32.0%"])
    check("B", "归母净利润同比增速", ["净利润从2.2亿元降至1.4亿元"],
          ["净利润从2.2亿元升至1.4亿元", "净利润下降至2.2亿元"])


def test_a_smaller_loss_is_an_improvement_in_net_profit():
    check("C", "归母净利润改善额", ["净亏损减少了2.4亿元", "净利润亏损额减少2.4亿元", "亏损较上年收窄2.4亿元"],
          ["亏损扩大了2.4亿元", "亏损大幅扩大", "净利润较上年恶化2.4亿元"])


def test_unchanged_metric_does_not_grow_or_fall():
    data = CompanyData.load("DEMO-B")
    reg = Registry(data)
    ref = reg.derive("growth", "研发费用同比增速", "2025", "%", "B-RND-2024", "B-RND-2025").id
    assert reg.value(ref) == 0
    for text in ("研发费用大幅增长", "研发费用同比下降"):
        assert any("持平" in issue.reason for issue in audit_details(text, [ref], reg).issues)
    for text in ("研发费用同比持平", "研发费用未增长", "研发费用并未下降"):
        assert not audit_details(text, [ref], reg).issues


def test_flat_margin_template_is_a_direction_error_not_a_missing_source():
    from dataclasses import replace

    data = CompanyData.load("DEMO-A")
    data.facts["A-GM-2024"] = replace(data.facts["A-GM-2024"], value=data.facts["A-GM-2025"].value)
    reg = Registry(data)
    finding = next(f for f in run_expert("financials", data, reg, []) if "毛利率" in f.text)
    result = audit_details("毛利率从33.4%升至33.4%，提高0.0个百分点", finding.refs, reg)
    assert result.total == len(result.hits) == 3
    assert any("持平" in i.reason for i in result.issues)
    assert not audit_details("毛利率维持在33.4%，与上年持平", finding.refs, reg).issues


def test_ratio_abbreviations():
    check("A", "研发费用率", ["研发费用占比为8.0%", "研发费用占收入的比例为8.0%"], ["净利润占收入8.0%"])
    check("A", "经营现金流与净利润之比", ["经营现金流与净利润的比值1.1倍"], ["净利润与经营现金流的比值1.1倍"])


def test_peer_median_without_repeating_the_pe_label():
    check("A", "相对可比公司溢价", ["可比公司中位数为45.0倍"], ["可比公司中位数为60.0倍"])


def test_change_can_follow_a_number():
    check("A", "营业收入同比增速", ["营收实现18.4%的同比增长"], ["营收实现18.4%的同比下降", "营收同比少于上年"])


def test_loss_levels_are_unsigned_magnitudes():
    check("C", "归母净利润改善额", ["亏损由4.5亿元收窄至2.1亿元"],
          ["亏损由4.5亿元扩大至2.1亿元", "亏损由2.1亿元收窄至4.5亿元"])


@pytest.mark.parametrize(("ref", "text"), [
    ("A-GM-2025", "其他业务毛利率33.4%"), ("A-REV-2025", "非营业收入58.6亿元"),
    ("A-GM-2025", "毛利率三十三点四个点"),
])
def test_subcategories_and_points_cannot_be_inferred_from_an_aggregate(ref, text):
    assert audit("A", ref, text).issues
