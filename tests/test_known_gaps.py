"""以前的已知漏检：README「局限」曾写明的四类情况。

v0.3 时这些用例标成预期失败；v0.4 起核验器已能报出，改为正常测试，防止回退。
对照组确认正确的表述不会被误报。
"""

import pytest

from equity_agents.data import CompanyData
from equity_agents.provenance import Registry, audit_sentence

# DEMO-B 净利润 2024 → 2025 的同比，实际为下降 36.4%（见 test_number_audit.py）。
GROWTH_B = ("growth", "净利润同比", "2025", "%", "B-NP-2024", "B-NP-2025")

def _issues(ticker, text, refs=(), derive=None):
    reg = Registry(CompanyData.load(ticker))
    refs = [reg.derive(*derive).id] if derive else list(refs)
    return audit_sentence(text, refs, reg)[0]


def test_controls_are_clean():
    """对照组：同样的引用，表述正确时不报问题。下面的用例失败，不是因为引用本身有错。"""
    assert not _issues("DEMO-A", "毛利率33.4%", ["A-GM-2025"])
    assert not _issues("DEMO-A", "2025 年营业收入58.6亿元", ["A-REV-2025"])
    assert not _issues("DEMO-B", "净利润同比下降36.4%", derive=GROWTH_B)
    assert not _issues("DEMO-A", "营业收入五十八点六亿元", ["A-REV-2025"])
    assert not _issues("DEMO-B", "净利润同比下降", derive=GROWTH_B)
    assert not _issues("DEMO-A", "毛利率33.4%，营业收入58.6亿元", ["A-GM-2025", "A-REV-2025"])


def test_same_value_under_another_metric_name_is_checked():
    """v0.4 起已能识别：数字前的指标名和引用的指标不是同一个。"""
    # A-GM-2025 是毛利率 33.4%。句子说成净利率，数字和单位都对得上，所以放行。
    assert _issues("DEMO-A", "净利率33.4%", ["A-GM-2025"])


@pytest.mark.parametrize("text", ["营业收入九十九亿元", "营业收入玖拾玖亿元"], ids=["lowercase", "uppercase"])
def test_numbers_written_in_chinese_are_read(text):
    """v0.4 起已能识别：中文数词写出的数字也要有来源。"""
    # 营收实为 58.6 亿元。用中文数词写错的数字不会被识别。
    assert _issues("DEMO-A", text, ["A-REV-2025"])


def test_period_in_the_sentence_is_checked():
    """v0.4 起已能识别：句子写的年份不在引用的期间里。"""
    # 引用的是 2025 年的数据，句子写成 2024 年。
    assert _issues("DEMO-A", "2024 年营业收入58.6亿元", ["A-REV-2025"])


def test_direction_without_a_number_is_checked():
    """v0.4 起已能识别：不带数字的“增长/下降”与引用的同比方向相反。"""
    # 净利润同比实为下降。句子不带数字，只用文字说成增长。
    assert _issues("DEMO-B", "净利润同比大幅增长", derive=GROWTH_B)
