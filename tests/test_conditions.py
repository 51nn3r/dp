import pytest

from benchmarking.arithmetic import ArithmeticExample
from evaluation.conditions import (
    COT_PROMPT,
    DIRECT_PROMPT,
    predict,
    predict_cot,
    predict_direct,
)


class _StubQAModel:
    def __init__(self, replies: dict[str, str] | None = None, default: str = "0"):
        self.replies = replies or {}
        self.default = default
        self.prompts_seen: list[str] = []

    def answer(self, question: str, context: str | None = None) -> str:
        self.prompts_seen.append(question)
        return self.replies.get(question, self.default)


def _ex(query: str, answer: int | float) -> ArithmeticExample:
    return ArithmeticExample(query=query, answer=answer, metadata={"n_ops": 1})


class TestPredict:
    def test_uses_template_with_query(self):
        qa = _StubQAModel(default="3")
        examples = [_ex("(1 + 2)", 3)]
        preds = predict(qa, examples, "Q: {query}\nA:")
        assert len(preds) == 1
        assert qa.prompts_seen == ["Q: (1 + 2)\nA:"]
        assert preds[0].parsed_answer == 3
        assert preds[0].is_correct

    def test_rejects_template_without_placeholder(self):
        qa = _StubQAModel()
        with pytest.raises(ValueError):
            predict(qa, [_ex("(1 + 2)", 3)], "no placeholder here")

    def test_empty_examples(self):
        qa = _StubQAModel()
        preds = predict(qa, [], DIRECT_PROMPT)
        assert preds == []
        assert qa.prompts_seen == []


class TestPredictDirect:
    def test_uses_direct_prompt(self):
        qa = _StubQAModel(default="answer is 7")
        preds = predict_direct(qa, [_ex("(3 + 4)", 7)])
        assert preds[0].is_correct
        assert "Compute the value" in qa.prompts_seen[0]
        assert "(3 + 4)" in qa.prompts_seen[0]


class TestPredictCoT:
    def test_uses_cot_prompt(self):
        qa = _StubQAModel(default="step 1: 3+4 = 7\nAnswer: 7")
        preds = predict_cot(qa, [_ex("(3 + 4)", 7)])
        assert preds[0].is_correct
        assert "step by step" in qa.prompts_seen[0]
        assert "Reasoning" in qa.prompts_seen[0]


class TestPromptShape:
    def test_direct_prompt_has_query_placeholder(self):
        assert "{query}" in DIRECT_PROMPT

    def test_cot_prompt_has_query_placeholder(self):
        assert "{query}" in COT_PROMPT