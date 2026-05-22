import json
from pathlib import Path

from benchmarking.arithmetic import ArithmeticExample


def save_examples(examples: list[ArithmeticExample], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for ex in examples:
            record = {
                "query": ex.query,
                "answer": ex.answer,
                "metadata": ex.metadata,
            }
            f.write(json.dumps(record) + "\n")

    return out


def load_examples(path: str | Path) -> list[ArithmeticExample]:
    text = Path(path).read_text()
    examples: list[ArithmeticExample] = []
    for line_idx, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if "query" not in record or "answer" not in record:
            raise ValueError(
                f"row {line_idx} missing required keys 'query'/'answer'"
            )
        examples.append(ArithmeticExample(
            query=record["query"],
            answer=record["answer"],
            metadata=record.get("metadata", {}),
        ))

    return examples