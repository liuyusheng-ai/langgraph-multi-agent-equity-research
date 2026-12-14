"""Round 11: minimal counterexamples and controls for the four v0.4 checks."""

from decimal import Decimal

import pytest

from equity_agents import EquityResearchSystem, RunConfig
from equity_agents.data import CompanyData
from equity_agents.provenance import Registry, audit_details, extract_numbers, parse_chinese_number, stated_years


def registry(company="A"):
    return Registry(CompanyData.load("DEMO-" + company))


def growth(reg, key, label):
    company = reg.data.ticker[-1]
    return reg.derive("growth", label + "同比增速", "2025", "%",
                      f"{company}-{key}-2024", f"{company}-{key}-2025").id


def rejected(reg, text, refs, reason):
    result = audit_details(text, refs, reg)
    assert any(reason in i.reason for i in result.issues), (text, result)


@pytest.mark.parametrize("period", ["2024–2025年", "2024至2025年", "2024/2025财年", "二〇二四至二〇二五年"])
def test_both_endpoints_are_stated(period):
    assert stated_years(period) == {"2024", "2025"}
    assert not extract_numbers(period)
    reg = registry()
    rejected(reg, period + "营收增长", ["A-REV-2025"], "年份")
    assert not audit_details(period + "营收增长", [growth(reg, "REV", "营业收入")], reg).issues


@pytest.mark.parametrize(("right", "wrong"), [
    ("二〇二五年", "二〇二四年"), ("二零二五年", "二零二四年"),
    ("Q1 2025", "Q1 2024"), ("2025FY", "2024FY"), ("2025-06", "2024-06"),
    ("FY2025H1", "FY2024H1"), ("2025/6/1", "2024/6/1"), ("2025Q2", "2024Q2"),
])
def test_year_formats_are_metadata(right, wrong):
    reg = registry()
    refs = ["A-REV-2025"]
    assert stated_years(right + "[2024]") == {"2025"}
    assert extract_numbers(right + "营收58.6亿元") == ["58.6"]
    assert not audit_details(right + "营收58.6亿元", refs, reg).issues
    rejected(reg, wrong + "营收58.6亿元", refs, "年份")


def test_year_must_belong_to_the_claim_not_just_another_input():
    reg = registry()
    refs = [growth(reg, "REV", "营业收入")]
    rejected(reg, "2024年营收58.6亿元", refs, "年份")
    rejected(reg, "2025年营收49.5亿元，2024年营收58.6亿元", refs, "年份")
    assert not audit_details("2024年营收49.5亿元，2025年营收58.6亿元", refs, reg).issues
    assert not audit_details("2025年营收从上年的49.5亿元升至58.6亿元", refs, reg).issues


@pytest.mark.parametrize(("label", "amount", "ref"), [
    ("净利润：", "58.6亿元", "A-REV-2025"), ("净利润: ", "58.6亿元", "A-REV-2025"),
    ("营业利润", "58.6亿元", "A-REV-2025"), ("扣非净利润", "5.2亿元", "A-NP-2025"),
    ("每股收益", "39元", "A-PRICE"), ("EPS", "39元", "A-PRICE"),
    ("净资产收益率", "33.4%", "A-GM-2025"), ("ROE", "33.4%", "A-GM-2025"),
    ("行业市场规模", "58.6亿元", "A-REV-2025"), ("总市值", "58.6亿元", "A-REV-2025"),
    ("经营现金流", "58.6亿元", "A-REV-2025"), ("市净率", "38倍", "A-PEER1"),
    ("归母净利", "58.6亿元", "A-REV-2025"), ("利润总额", "58.6亿元", "A-REV-2025"), ("PB", "38倍", "A-PEER1"),
])
def test_wrong_metric_with_an_existing_number(label, amount, ref):
    rejected(registry(), label + amount, [ref], "指标名")


def test_metric_mismatch_cannot_score_as_traced():
    result = audit_details("净利率33.4%", ["A-GM-2025"], registry())
    assert result.issues and result.total == 1 and not result.hits


def test_equal_rounded_values_use_the_compatible_ref_in_either_order():
    reg = registry()
    rnd = reg.derive("ratio_pct", "研发费用率", "2025", "%", "A-RND-2025", "A-REV-2025")
    for refs in (["A-COST", rnd.id], [rnd.id, "A-COST"]):
        result = audit_details("研发费用率8.0%", refs, reg)
        assert not result.issues and result.hits == [("8.0", rnd.id)]


def test_a_ratio_does_not_authorize_relabelling_it_as_an_input():
    reg = registry()
    rnd = reg.derive("ratio_pct", "研发费用率", "2025", "%", "A-RND-2025", "A-REV-2025")
    rejected(reg, "营业收入8.0%", [rnd.id], "指标名")
    assert not audit_details("研发费用4.7亿元，占营业收入8.0%", [rnd.id], reg).issues
    eps = reg.derive("ratio", "每股收益", "2025", "元", "A-NP-2025", "A-SHARES")
    rejected(reg, "每股收益39元", ["A-PRICE", eps.id], "指标名")
    assert not audit_details("按股价39元、EPS0.65元计算", ["A-PRICE", eps.id], reg).issues


@pytest.mark.parametrize(("token", "value"), [
    ("十", "10"), ("一百零五", "105"), ("两千", "2000"), ("零点五", "0.5"),
    ("一千零一十", "1010"), ("壹佰零伍", "105"), ("一二三", "123"),
    ("伍拾捌点陆", "58.6"), ("五十八点六零", "58.60"),
])
def test_chinese_number(token, value):
    assert parse_chinese_number(token) == Decimal(value)


@pytest.mark.parametrize("token", ["", "点", "三点", "三点十", "零十", "十百", "一百百"])
def test_invalid_chinese_numbers_fail_closed(token):
    assert parse_chinese_number(token) is None


@pytest.mark.parametrize(("wrong", "right", "ref"), [
    ("五十九点六亿", "五十八点六亿", "A-REV-2025"),
    ("伍拾玖点陆亿元", "伍拾捌点陆亿元", "A-REV-2025"),
    ("百分之九十九", "百分之三十三点四", "A-GM-2025"),
    ("三十三点五％", "三十三点四％", "A-GM-2025"),
])
def test_chinese_amounts_are_checked_and_counted(wrong, right, ref):
    reg = registry()
    rejected(reg, wrong, [ref], "中文数字")
    result = audit_details(right, [ref], reg)
    assert not result.issues and result.total == len(result.hits) == 1


def test_tenths_are_percentages():
    reg = registry()
    refs = [growth(reg, "NP", "归母净利润")]
    rejected(reg, "净利润同比增长两成", refs, "中文数字")
    result = audit_details("净利润同比增长三成", refs, reg)
    assert not result.issues and result.total == len(result.hits) == 1
    rejected(reg, "营业收入同比增长三成", [growth(reg, "REV", "营业收入")], "中文数字")


def test_chinese_claims_need_matching_sign_direction_and_metric():
    reg = registry("B")
    refs = ["B-OCF-2025"]
    rejected(reg, "经营活动现金流净额零点六亿元", refs, "中文数字")
    assert not audit_details("经营活动现金流净额负零点六亿元", refs, reg).issues
    assert not audit_details("经营现金净流出零点六亿元", refs, reg).issues
    rejected(registry(), "营业收入负五十八点六亿元", ["A-REV-2025"], "中文数字")
    rejected(registry(), "净利润五十八点六亿元", ["A-REV-2025"], "指标名")


def test_adding_an_extra_chinese_amount_to_a_rewrite_is_detected():
    source = "营收58.6亿元"
    result = audit_details(source + "，即五十八点六亿元", ["A-REV-2025"], registry(), source)
    assert any("数字个数" in issue.reason for issue in result.issues)


@pytest.mark.parametrize("budget", [23, 24])
def test_demand_growth_in_debate_does_not_describe_the_quoted_decline(budget):
    system = EquityResearchSystem()
    start = system.run("DEMO-B", "整体情况", RunConfig(mode="single", context_budget=budget))
    result = system.resume(start["thread_id"], {"action": "edit", "experts": ["financials", "news", "industry"]})
    assert any("需求增长" in a["text"] and "下降" in a["text"] for a in result["debate"])
    assert not result["verification"]["dropped"]


def test_each_direction_uses_the_corresponding_metric():
    reg = registry("B")
    refs = [growth(reg, "NP", "归母净利润"), growth(reg, "REV", "营业收入")]
    rejected(reg, "净利润同比增长，营收同比下降", refs, "方向")
    assert not audit_details("净利润同比下降，营收同比增长", refs, reg).issues


@pytest.mark.parametrize("text", ["净利润同比未增长", "净利润未能增长", "净利润同比负增长", "净利润增长率为-36.4%"])
def test_negative_growth_and_growth_rate_are_not_positive_claims(text):
    reg = registry("B")
    assert not audit_details(text, [growth(reg, "NP", "归母净利润")], reg).issues


def test_other_direction_words_and_negation():
    reg = registry()
    refs = [growth(reg, "REV", "营业收入")]
    rejected(reg, "营收同比下行", refs, "方向")
    rejected(reg, "营收同比负增长", refs, "方向")
    assert not audit_details("营收同比未下降", refs, reg).issues
    reg = registry("B")
    rejected(reg, "净利润同比大幅提升", [growth(reg, "NP", "归母净利润")], "方向")


def test_turning_negative_is_not_just_a_decline():
    reg = registry("B")
    refs = [growth(reg, "NP", "归母净利润")]
    for text in ("归母净利润转负", "净利润由盈转亏", "净利润扭亏为盈", "净利润增速转正"):
        rejected(reg, text, refs, "方向")
    assert not audit_details("净利润增速转负", refs, reg).issues
    rejected(reg, "净利润由盈转亏", ["B-NP-2025"], "方向")
    ocf = reg.derive("change", "经营活动现金流变动", "2025", "亿元", "B-OCF-2024", "B-OCF-2025")
    assert not audit_details("经营现金流转负", [ocf.id], reg).issues
    rejected(reg, "经营现金流转正", [ocf.id], "方向")


def test_transition_checks_both_endpoints():
    reg = registry("C")
    diff = reg.derive("change", "归母净利润改善额", "2025", "亿元", "C-NP-2024", "C-NP-2025")
    rejected(reg, "净利润由盈转亏", [diff.id], "方向")
    rejected(reg, "净利润转正", [diff.id], "方向")
    assert not audit_details("净利润仍然为负", [diff.id], reg).issues


def test_a_pause_after_the_year_does_not_authorize_the_wrong_period():
    reg = registry()
    refs = [growth(reg, "REV", "营业收入")]
    rejected(reg, "2024年，营收为58.6亿元", refs, "年份")
    assert not audit_details("2025年，营收为58.6亿元", refs, reg).issues


def test_a_growth_rate_and_its_input_are_not_interchangeable():
    reg = registry()
    refs = [growth(reg, "REV", "营业收入")]
    rejected(reg, "营业收入增速为58.6亿元", refs, "指标名")
    rejected(reg, "营业收入18.4%", refs, "指标名")
    assert not audit_details("营业收入增长率18.4%", refs, reg).issues


def test_a_ratio_must_use_the_actual_denominator():
    reg = registry()
    rnd = reg.derive("ratio_pct", "研发费用率", "2025", "%", "A-RND-2025", "A-REV-2025")
    rejected(reg, "营业收入占研发费用8.0%", [rnd.id], "指标名")
    cash = reg.derive("ratio", "经营现金流与净利润之比", "2025", "倍", "A-OCF-2025", "A-NP-2025")
    rejected(reg, "归母净利润1.1倍", [cash.id], "指标名")
    rejected(reg, "PE1.1倍", [cash.id], "指标名")
    assert not audit_details("经营现金流为归母净利润的1.1倍", [cash.id], reg).issues


@pytest.mark.parametrize("amount", ["三成五", "三成半"])
def test_fractional_tenths_do_not_lose_the_last_digit(amount):
    reg = registry()
    rejected(reg, "净利润同比增长" + amount, [growth(reg, "NP", "归母净利润")], "中文数字")
    # 35.1% rounds to 35% at the claimed precision.
    result = audit_details("毛利率" + amount, ["B-GM-2024"], registry("B"))
    assert not result.issues and result.total == len(result.hits) == 1


@pytest.mark.parametrize("text", ["同比转负", "转负", "利润同比下降", "净利润增速转负"])
def test_positive_growth_does_not_support_a_reversal(text):
    reg = registry()
    rejected(reg, text, [growth(reg, "NP", "归母净利润")], "方向")


@pytest.mark.parametrize("word", ["下行", "负增长"])
def test_direction_keeps_its_sign_when_followed_by_digits(word):
    reg = registry()
    rejected(reg, f"营收同比{word}18.4%", [growth(reg, "REV", "营业收入")], "数字无来源")
    reg = registry("B")
    text = f"净利润同比{word}36.4%"
    assert not audit_details(text, [growth(reg, "NP", "归母净利润")], reg).issues


def test_abbreviations_do_not_mask_the_following_metric():
    reg = registry()
    rejected(reg, "2025FY净利润58.6亿元", ["A-REV-2025"], "指标名")
    assert not audit_details("2025FY营收58.6亿元", ["A-REV-2025"], reg).issues


@pytest.mark.parametrize("text", ["净利同比增长", "归母净利同比大幅增长", "2025年同比大幅增长"])
def test_an_abbreviation_or_a_date_does_not_hide_a_contradiction(text):
    reg = registry("B")
    rejected(reg, text, [growth(reg, "NP", "归母净利润")], "方向")
