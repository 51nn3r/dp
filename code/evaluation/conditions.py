import time
from datetime import datetime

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
    desc: str | None = None,
    log_every: int = 0,
) -> list[Prediction]:
    if "{query}" not in prompt_template:
        raise ValueError("prompt_template must contain '{query}' placeholder")
    if log_every < 0:
        raise ValueError(f"log_every must be >= 0, got {log_every}")

    if extractor is None:
        extractor = AnswerExtractor()

    n = len(examples)
    start = time.perf_counter()
    if log_every > 0 and desc:
        print(f"[{_ts()}] {desc} starting; n={n}", flush=True)

    predictions: list[Prediction] = []
    for i, example in enumerate(examples):
        prompt = prompt_template.format(query=example.query)
        raw = qa_model.answer(prompt)
        predictions.append(make_prediction(example, raw, extractor))

        if log_every > 0 and ((i + 1) % log_every == 0 or i + 1 == n):
            elapsed = time.perf_counter() - start
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            eta = (n - i - 1) / rate if rate > 0 else 0.0
            print(
                f"[{_ts()}] {desc or 'predict'} "
                f"{i + 1}/{n} ({100.0 * (i + 1) / n:.1f}%)  "
                f"elapsed={elapsed:.1f}s  eta={eta:.1f}s  rate={rate:.2f}/s",
                flush=True,
            )

    return predictions


def predict_direct(
    qa_model: LocalQAModel,
    examples: list[ArithmeticExample],
    extractor: AnswerExtractor | None = None,
    desc: str | None = None,
    log_every: int = 0,
) -> list[Prediction]:
    return predict(qa_model, examples, DIRECT_PROMPT, extractor, desc=desc, log_every=log_every)


def predict_cot(
    qa_model: LocalQAModel,
    examples: list[ArithmeticExample],
    extractor: AnswerExtractor | None = None,
    desc: str | None = None,
    log_every: int = 0,
) -> list[Prediction]:
    return predict(qa_model, examples, COT_PROMPT, extractor, desc=desc, log_every=log_every)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")