"""Run the authors' GPTQModel FOEM recipe on a local checkpoint.

From the repository root: python -m scripts.reproduction.foem --help
Reference: https://github.com/Xingyu-Zheng/FOEM
"""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from variable import variable


# Calibration sample count and beta follow the FOEM paper (§4).
DEFAULT_CALIBRATION_SIZE = 128
DEFAULT_BITS = 4
DEFAULT_GROUP_SIZE = 128
DEFAULT_ALPHA = 0.0
DEFAULT_BETA = 0.1
DEFAULT_BATCH_SIZE = 4


def quantize(
    source: Path,
    destination: Path,
    *,
    calibration_size: int = DEFAULT_CALIBRATION_SIZE,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Calibrate with the authors' ordered C4 sample and save a GPTQModel export."""
    from datasets import load_dataset
    from gptqmodel import CalibrationConfig, FOEMConfig, GPTQModel, QuantizeConfig

    if calibration_size < 1 or batch_size < 1:
        raise ValueError("Calibration size and quantization batch size must both be positive")
    config = QuantizeConfig(
        bits=bits, group_size=group_size, foem=FOEMConfig(alpha=alpha, beta=beta, device="auto")
    )
    rows = load_dataset(
        "allenai/c4",
        data_files="en/c4-train.00001-of-01024.json.gz",
        split="train",
        streaming=True,
    )
    texts = [row["text"] for row in rows.take(calibration_size)]
    if len(texts) != calibration_size:
        raise ValueError(f"Expected {calibration_size} calibration texts, received {len(texts)}")
    model = GPTQModel.load(str(source), config)
    model.quantize(CalibrationConfig(dataset=texts, batch_size=batch_size))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        export = Path(staging) / "model"
        model.save(str(export))
        export.rename(destination)


def evaluate(
    checkpoint: Path, dataset: str, backend: str = "auto", *, output_path: Optional[Path] = None
) -> None:
    """Evaluate on the visible Colab GPU using lm-eval."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("FOEM evaluation needs a GPU. Select a GPU runtime in Colab.")
    major, minor = torch.cuda.get_device_capability(0)
    if backend == "auto":
        backend = "vllm" if major >= 8 else "hf"

    dtype = "auto" if major >= 8 else "float16"
    model_args = f"pretrained={checkpoint},dtype={dtype}"
    if backend == "hf":
        # With parallelization off, an explicit map makes lm-eval pass None.
        # lm-eval consumes dtype itself, so pass the loader dtype separately.
        model_args += f",gptqmodel=True,parallelize=False,device_map=auto,torch_dtype={dtype}"
    elif backend == "vllm":
        model_args += ",tensor_parallel_size=1,gpu_memory_utilization=0.6"
    else:
        raise ValueError(f"Unknown evaluation backend: {backend}")

    print(f"Evaluating {dataset} on {torch.cuda.get_device_name(0)} (SM {major}.{minor}) "
          f"with backend={backend}, dtype={dtype}", flush=True)
    command = [
        sys.executable, "-m", "lm_eval", "--model", backend,
        "--model_args", model_args,
        "--tasks", dataset, "--batch_size", "auto",
    ]
    if output_path is not None:
        command.extend(["--output_path", str(output_path.expanduser())])
    # Replacing this process releases the quantizer's CUDA context before evaluation.
    os.execv(sys.executable, command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantize", action="store_true", help="Create a FOEM checkpoint")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Local checkpoint, relative to models_dir or absolute")
    parser.add_argument("--output-dir", type=Path,
                        help="New export directory, relative to models_dir or absolute")
    parser.add_argument("--eval-dataset", default="wikitext", help="lm-eval task name")
    parser.add_argument("--eval-output-path", type=Path,
                        help="Save lm-eval results to this file or directory")
    parser.add_argument("--eval-backend", choices=("auto", "hf", "vllm"), default="auto",
                        help="lm-eval backend (auto: vLLM on Ampere or newer, HF on older GPUs)")
    quant = parser.add_argument_group("quantization settings")
    quant.add_argument("--calibration-size", type=int, default=DEFAULT_CALIBRATION_SIZE,
                       help="Number of C4 calibration texts (default: %(default)s)")
    quant.add_argument("--bits", type=int, default=DEFAULT_BITS,
                       help="Weight bit width (default: %(default)s)")
    quant.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE,
                       help="Quantization group size (default: %(default)s)")
    quant.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                       help="FOEM alpha coefficient (default: %(default)s)")
    quant.add_argument("--beta", type=float, default=DEFAULT_BETA,
                       help="FOEM beta coefficient (default: %(default)s)")
    quant.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                       help="Quantization batch size (default: %(default)s)")
    args = parser.parse_args()
    if not (args.quantize or args.evaluate):
        parser.error("select --quantize, --evaluate, or both")
    if args.output_dir is not None and not args.quantize:
        parser.error("--output-dir applies to --quantize")
    if args.eval_output_path is not None and not args.evaluate:
        parser.error("--eval-output-path applies to --evaluate")

    root = variable.get_paths()["models_dir"]
    checkpoint = (root / args.model_dir.expanduser()).resolve()
    if not (checkpoint / "config.json").is_file():
        parser.error(f"expected a local checkpoint containing config.json at {checkpoint}")

    if args.quantize:
        output = args.output_dir or Path(f"{checkpoint.name}-foem-{args.bits}bit")
        destination = (root / output.expanduser()).resolve()
        if destination.exists() or checkpoint in destination.parents:
            parser.error(f"choose a new export directory outside the source checkpoint: {destination}")
        quantize(
            checkpoint, destination, calibration_size=args.calibration_size,
            bits=args.bits, group_size=args.group_size, alpha=args.alpha,
            beta=args.beta, batch_size=args.batch_size,
        )
        checkpoint = destination
    if args.evaluate:
        evaluate(checkpoint, args.eval_dataset, backend=args.eval_backend,
                 output_path=args.eval_output_path)


if __name__ == "__main__":
    main()
