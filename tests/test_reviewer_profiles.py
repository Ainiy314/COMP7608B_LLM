from agent import llm


def test_new_profile_does_not_override_qwen_or_analyst(monkeypatch):
    def init(self, **kwargs):
        self.model = kwargs["model"]
        self.bound = kwargs
    monkeypatch.setattr(llm.OpenAICompatibleLLM, "__init__", init)
    for prefix, model in (("REVIEWER", "qwen-flash"), ("GEMINI_RELAY", "gemini-2.5-flash")):
        monkeypatch.setenv(prefix+"_API_KEY", "unit-test-only")
        monkeypatch.setenv(prefix+"_BASE_URL", "https://example.invalid/v1")
        monkeypatch.setenv(prefix+"_MODEL", model)
        monkeypatch.setenv(prefix+"_TRANSPORT", "curl")
    analyst = object()
    gemini = llm.build_reviewer_from_env(analyst, "gemini_relay")
    qwen = llm.build_reviewer_from_env(analyst, "openai_compatible")
    assert gemini.model == "gemini-2.5-flash"
    assert qwen.model == "qwen-flash"
    assert gemini.bound["base_url"] == "https://example.invalid/v1"
    assert llm.build_reviewer_from_env(analyst, "analyst") is analyst
