"""Run the authors' GPTQModel FOEM recipe on a local checkpoint.

From the repository root: python -m scripts.reproduction.foem --help
Reference: https://github.com/Xingyu-Zheng/FOEM
"""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from variable import variable


def quantize(source: Path, destination: Path) -> None:
    """Calibrate with the authors' ordered C4 sample and save a GPTQModel export."""
    from datasets import load_dataset
    from gptqmodel import FOEMConfig, GPTQModel, QuantizeConfig

    rows = load_dataset(
        "allenai/c4",
        data_files="en/c4-train.00001-of-01024.json.gz",
        split="train",
        streaming=True,
    )
    texts = [row["text"] for row in rows.take(256)]
    if len(texts) != 256:
        raise ValueError(f"Expected 256 calibration texts, received {len(texts)}")

    config = QuantizeConfig(
        bits=4, group_size=128, foem=FOEMConfig(alpha=0, beta=0.2, device="auto")
    )
    model = GPTQModel.load(str(source), config)
    model.quantize(texts, batch_size=4)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        export = Path(staging) / "model"
        model.save(str(export))
        export.rename(destination)


def evaluate(checkpoint: Path, dataset: str) -> None:
    """Evaluate the saved checkpoint using the authors' lm-eval vLLM settings."""
    # Replacing this process releases its CUDA context before vLLM starts.
    os.execv(
        sys.executable,
        [
            sys.executable, "-m", "lm_eval", "--model", "vllm",
            "--model_args",
            f"pretrained={checkpoint},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.6",
            "--tasks", dataset, "--batch_size", "auto",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantize", action="store_true", help="Create a FOEM checkpoint")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Local checkpoint, relative to models_dir or absolute")
    parser.add_argument("--output-dir", type=Path,
                        help="New export directory, relative to models_dir or absolute")
    parser.add_argument("--eval-dataset", default="wikitext", help="lm-eval task name")
    args = parser.parse_args()
    if not (args.quantize or args.evaluate):
        parser.error("select --quantize, --evaluate, or both")
    if args.output_dir is not None and not args.quantize:
        parser.error("--output-dir applies to --quantize")

    root = variable.get_paths()["models_dir"]
    checkpoint = (root / args.model_dir.expanduser()).resolve()
    if not (checkpoint / "config.json").is_file():
        parser.error(f"expected a local checkpoint containing config.json at {checkpoint}")

    if args.quantize:
        output = args.output_dir or Path(f"{checkpoint.name}-foem-4bit")
        destination = (root / output.expanduser()).resolve()
        if destination.exists() or checkpoint in destination.parents:
            parser.error(f"choose a new export directory outside the source checkpoint: {destination}")
        quantize(checkpoint, destination)
        checkpoint = destination
    if args.evaluate:
        evaluate(checkpoint, args.eval_dataset)


if __name__ == "__main__":
    main()
