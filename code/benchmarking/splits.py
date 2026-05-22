from dataclasses import dataclass
from pathlib import Path

from benchmarking.arithmetic import ArithmeticDatasetGenerator, ArithmeticExample
from benchmarking.jsonl_io import save_examples


@dataclass(frozen=True, slots=True, kw_only=True)
class SplitSpec:
    size: int
    n_ops_min: int
    n_ops_max: int
    operand_min: int
    operand_max: int


def build_splits(
    specs: dict[str, SplitSpec],
    seed: int = 0,
) -> dict[str, list[ArithmeticExample]]:
    splits: dict[str, list[ArithmeticExample]] = {}
    for idx, (name, spec) in enumerate(specs.items()):
        generator = ArithmeticDatasetGenerator(
            n_ops_min=spec.n_ops_min,
            n_ops_max=spec.n_ops_max,
            operand_min=spec.operand_min,
            operand_max=spec.operand_max,
            seed=seed + idx,
        )
        splits[name] = generator.generate(spec.size)

    return splits


def save_splits(
    splits: dict[str, list[ArithmeticExample]],
    out_dir: str | Path,
    filename_template: str = "arithmetic_{name}.jsonl",
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, examples in splits.items():
        paths[name] = save_examples(examples, out_dir / filename_template.format(name=name))

    return paths


SMALL_SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec(size=1000, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
    "validation": SplitSpec(size=200, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
    "test_id": SplitSpec(size=300, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
    "test_ood_depth": SplitSpec(size=300, n_ops_min=4, n_ops_max=6, operand_min=1, operand_max=9),
    "test_ood_value": SplitSpec(size=300, n_ops_min=1, n_ops_max=3, operand_min=10, operand_max=99),
    "test_ood_both": SplitSpec(size=300, n_ops_min=4, n_ops_max=6, operand_min=10, operand_max=99),
}


LARGE_SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec(size=10_000, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
    "validation": SplitSpec(size=1_000, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
    "test_id": SplitSpec(size=1_000, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
    "test_ood_depth": SplitSpec(size=1_000, n_ops_min=4, n_ops_max=6, operand_min=1, operand_max=9),
    "test_ood_value": SplitSpec(size=1_000, n_ops_min=1, n_ops_max=3, operand_min=10, operand_max=99),
    "test_ood_both": SplitSpec(size=1_000, n_ops_min=4, n_ops_max=6, operand_min=10, operand_max=99),
}