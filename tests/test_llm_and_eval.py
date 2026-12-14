from eval.run_eval import run_all
from equity_agents.llm import DemoModel, OpenAICompatibleModel


class FakeResponse:
    def __init__(self, status, content="改写后的句子 58.6 亿元。"):
        self.status_code = status
        self._content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def post(self, url, json, headers, timeout):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return FakeResponse(self.statuses.pop(0))


def test_openai_compatible_model_request_and_retry():
    session = FakeSession([429, 200])
    model = OpenAICompatibleModel("https://llm.example/v1/", "test-key", "demo-model", session=session, max_retries=1)
    assert model.phrase("营业收入 58.6 亿元。") == "改写后的句子 58.6 亿元。"
    assert len(session.calls) == 2
    call = session.calls[0]
    assert call["url"] == "https://llm.example/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert call["json"]["model"] == "demo-model" and call["json"]["messages"][1]["content"] == "营业收入 58.6 亿元。"


def test_openai_compatible_model_keeps_text_on_failure():
    model = OpenAICompatibleModel("https://llm.example/v1", "k", "m", session=FakeSession([500, 500]), max_retries=1)
    assert model.phrase("原句。") == "原句。"
    assert model.errors


def test_from_env_requires_all_variables(monkeypatch):
    for key in ("EQUITY_LLM_BASE_URL", "EQUITY_LLM_API_KEY", "EQUITY_LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    assert OpenAICompatibleModel.from_env(session=FakeSession([])) is None


def test_demo_model_faults_are_reproducible():
    a, b = DemoModel(fault_rate=1.0, seed=5), DemoModel(fault_rate=1.0, seed=5)
    a.reset("x"), b.reset("x")
    text = "2025 年营业收入 58.6 亿元，同比增长 18.4%。"
    assert a.phrase(text) == b.phrase(text) != text
    assert "2025 年" in a.phrase(text)  # years are never changed


def test_eval_full_configuration_keeps_every_number_traceable():
    results = run_all()
    summary = results["summary"]
    assert set(summary) == {"single", "multi", "multi+debate", "multi+verifier", "full"}
    full = summary["full"]
    assert full["traceable_numbers"] == 1.0 and full["leaked"] == 0 and full["injected"] > 0
    assert full["both_sides"] == 1.0 and full["conflict_in_summary"] == 1.0
    assert summary["multi"]["leaked"] == summary["multi"]["injected"] > 0
