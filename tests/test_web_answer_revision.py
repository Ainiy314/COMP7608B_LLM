from types import SimpleNamespace

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from agent.state import AnalysisState
from tools.python_analysis import PythonAnalysisTool
from evaluation.runner import load_experiment_config


def test_web_failed_answer_gets_revision_and_computed_answer_can_pass():
    config = load_experiment_config("configs/experiment_web.json")
    for name in ("full_system", "full_system_v7_qwen_consistent"):
        spec = next(s for s in config.systems if s.name == name)
        assert spec.agent_config["answer_checks_blocking"] is True
    agent = Agent(MockLLM(["unused"]), config=AgentConfig(answer_checks_blocking=True))
    state = AnalysisState(task="What is the mean of value?", dataframe=pd.DataFrame({"value": [10, 30]}))
    state.next_step()
    result = PythonAnalysisTool().run(state, code="result = {'mean_value': float(df['value'].mean())}")
    state.record_observation("python_analysis", {"code": "result = {'mean_value': float(df['value'].mean())}"}, result)
    def decision(answer):
        return SimpleNamespace(final_answer=answer, source_steps=[1], analysis=None, data_handling=None, reason="ready")
    state.next_step()
    assert agent._handle_final_answer(state, decision("FINAL_ANSWER: 999")) is False
    assert not state.answer_attempts[-1].accepted
    state.next_step()
    assert agent._handle_final_answer(state, decision("FINAL_ANSWER: 20")) is True
    assert state.answer_attempts[-1].outcome != "failure"
