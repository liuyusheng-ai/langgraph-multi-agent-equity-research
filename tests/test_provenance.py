from equity_agents.data import CompanyData
from equity_agents.provenance import Derived, Registry, audit_sentence, extract_numbers, fmt, matches


def test_extract_numbers_skips_years_dates_and_citations():
    text = "2025 年营业收入 58.6 亿元，同比增长 18.4%（截至 2026-06-30）[1][2]"
    assert extract_numbers(text) == ["58.6", "18.4"]


def test_numbers_next_to_chinese_characters_are_found():
    assert extract_numbers("增长18.4%，为-0.6亿元") == ["18.4", "-0.6"]


def test_matches_uses_shown_precision_and_ignores_sign():
    assert matches("18.4", 18.3838)
    assert not matches("18.38", 18.3)
    assert matches("5.2", -5.2)  # "下降 5.2%"
    assert matches("1200", 1200.0)


def test_derived_values_are_recomputed_from_facts():
    data = CompanyData.load("DEMO-A")
    reg = Registry(data)
    g = reg.derive("growth", "营业收入同比增速", "2025", "%", "A-REV-2024", "A-REV-2025")
    assert fmt(g.value, "%") == "18.4%"
    assert abs(reg.recompute(g.id) - g.value) < 1e-9
    assert reg.documents([g.id]) == ["A-AR2025"]


def test_audit_flags_unsourced_numbers_and_missing_refs():
    data = CompanyData.load("DEMO-A")
    reg = Registry(data)
    issues, traced = audit_sentence("2025 年营业收入 58.6 亿元。", ["A-REV-2025"], reg)
    assert not issues and traced == {"58.6": "A-REV-2025"}
    issues, _ = audit_sentence("2025 年营业收入 73.2 亿元。", ["A-REV-2025"], reg)
    assert [i.reason for i in issues] == ["数字无来源"]
    issues, _ = audit_sentence("营业收入稳定。", ["NOPE"], reg)
    assert issues[0].reason.startswith("引用不存在")


def test_audit_catches_a_tampered_derived_number():
    data = CompanyData.load("DEMO-A")
    bad = Derived("D:growth:营业收入同比增速:2025", "营业收入同比增速", "2025", 25.0, "%", "growth", ("A-REV-2024", "A-REV-2025"))
    reg = Registry(data, [bad])
    issues, _ = audit_sentence("营业收入同比增长 25.0%。", [bad.id], reg)
    assert any("派生数字与公式不符" in i.reason for i in issues)
