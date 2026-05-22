from benchmarking.arithmetic import ArithmeticExample
from evaluation.metrics import AnswerExtractor, Prediction, make_prediction
from nn.providers.local.local_qa_model import LocalQAModel


DIRECT_PROMPT = (
    "Compute the value of the expression. Reply with just the integer value.\n"
    "Expression: {query}\n"
    "Answer:"
)

COT_PROMPT = (
    "Compute the value of the expression step by step. "
    "End with a line of the form 'Answer: <integer>'.\n"
    "Expression: {query}\n"
    "Reasoning:"
)


def predict(
    qa_model: LocalQAModel,
    examples: list[ArithmeticExample],
    prompt_template: str,
    extractor: AnswerExtractor | None = None,
) -> list[Prediction]:
    if "{query}" not in prompt_template:
        raise ValueError("prompt_template must contain '{query}' placeholder")

    if extractor is None:
        extractor = AnswerExtractor()

    predictions: list[Prediction] = []
    for example in examples:
        prompt = prompt_template.format(query=example.query)
        raw = qa_model.answer(prompt)
        predictions.append(make_prediction(example, raw, extractor))

    return predictions


def predict_direct(
    qa_model: LocalQAModel,
    examples: list[ArithmeticExample],
    extractor: AnswerExtractor | None = None,
) -> list[Prediction]:
    return predict(qa_model, examples, DIRECT_PROMPT, extractor)


def predict_cot(
    qa_model: LocalQAModel,
    examples: list[ArithmeticExample],
    extractor: AnswerExtractor | None = None,
) -> list[Prediction]:
    return predict(qa_model, examples, COT_PROMPT, extractor)