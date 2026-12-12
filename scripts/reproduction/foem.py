"""Quantize and evaluate a local checkpoint with GPTQModel FOEM.

From the repository root: python -m scripts.reproduction.foem --help
Reference: https://github.com/Xingyu-Zheng/FOEM
"""

import argparse
import json
import os
import subprocess
import sys
from glob import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from calibration.c4 import sample_c4_windows
from variable import variable


# Calibration window count, length, and beta follow the FOEM paper (§4).
DEFAULT_CALIBRATION_SIZE = 128
CALIBRATION_SEQUENCE_LENGTH = 2048
DEFAULT_CALIBRATION_SEED = 0
C4_CALIBRATION_SHARD = "hf://datasets/allenai/c4/en/c4-train.00001-of-01024.json.gz"
DEFAULT_BITS = 4
DEFAULT_GROUP_SIZE = 128
DEFAULT_ALPHA = 0.0
DEFAULT_BETA = 0.1
DEFAULT_BATCH_SIZE = 4
DEFAULT_CORPUS_DOCUMENTS = 1024
QUANTIZATION_SETTING_FILENAME = "quantization_setting.json"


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
    calibration_seed: int = DEFAULT_CALIBRATION_SEED,
    corpus_documents: Optional[int] = DEFAULT_CORPUS_DOCUMENTS,
) -> None:
    """Calibrate on seeded C4 token windows and save a GPTQModel export."""
    from gptqmodel import CalibrationConfig, FOEMConfig, GPTQModel, QuantizeConfig

    if calibration_size < 1 or batch_size < 1:
        raise ValueError("Calibration size and quantization batch size must both be positive")
    if corpus_documents is not None and corpus_documents < 1:
        raise ValueError("C4 corpus document count must be positive")
    config = QuantizeConfig(
        bits=bits, group_size=group_size, foem=FOEMConfig(alpha=alpha, beta=beta, device="auto")
    )
    model = GPTQModel.load(str(source), config)
    samples, offsets = sample_c4_windows(
        model.tokenizer, calibration_size, calibration_seed,
        shard=C4_CALIBRATION_SHARD, sequence_length=CALIBRATION_SEQUENCE_LENGTH,
        corpus_documents=corpus_documents,
    )
    print(f"Calibration: {len(samples)} C4 windows of {CALIBRATION_SEQUENCE_LENGTH} tokens "
          f"(seed {calibration_seed}, batch size {batch_size})", flush=True)
    model.quantize(CalibrationConfig(dataset=samples, batch_size=batch_size))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        export = Path(staging) / "model"
        model.save(str(export))
        settings = {
            "quantization_setting": {
                "method": "foem",
                "bits": bits,
                "group_size": group_size,
                "alpha": alpha,
                "beta": beta,
            },
            "calibration_setting": {
                "shard": C4_CALIBRATION_SHARD,
                "sampling": "joined_corpus",
                "corpus_document_limit": corpus_documents,
                "seed": calibration_seed,
                "sequence_length": CALIBRATION_SEQUENCE_LENGTH,
                "batch_size": batch_size,
                "calibration_size": len(samples),
                "samples": offsets,
            },
        }
        (export / QUANTIZATION_SETTING_FILENAME).write_text(
            json.dumps(settings, indent=2) + "\n", encoding="utf-8"
        )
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
        output_path = output_path.expanduser()
        command.extend(["--output_path", str(output_path)])
    settings_path = checkpoint / QUANTIZATION_SETTING_FILENAME
    if output_path is None or not settings_path.is_file():
        return os.execv(sys.executable, command)

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if output_path.suffix == ".json":
        output_dir = output_path.parent
        pattern = f"{escape(output_path.stem)}_*.json"
    else:
        output_dir = output_path
        pattern = "*/results_*.json"

    existing_reports = set(output_dir.glob(pattern))
    # Release cached CUDA allocations while this process waits for lm-eval.
    torch.cuda.empty_cache()
    process = subprocess.run(command)
    if process.returncode:
        raise SystemExit(process.returncode)

    new_reports = set(output_dir.glob(pattern)) - existing_reports
    if len(new_reports) != 1:
        raise RuntimeError(f"Expected one new lm-eval JSON report, found {len(new_reports)}")
    report = new_reports.pop()
    results = json.loads(report.read_text(encoding="utf-8"))
    results.pop("extra", None)
    results["extra"] = settings
    with TemporaryDirectory(dir=report.parent) as staging:
        updated = Path(staging) / report.name
        updated.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        updated.replace(report)
    print(f"Saved evaluation results to {report}")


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
                       help="Number of C4 calibration windows (default: %(default)s)")
    quant.add_argument("--corpus-documents", type=int, default=DEFAULT_CORPUS_DOCUMENTS,
                       help="Maximum C4 documents in the calibration corpus (default: %(default)s)")
    quant.add_argument("--calibration-seed", type=int, default=DEFAULT_CALIBRATION_SEED,
                       help="Seed for C4 document and window sampling (default: %(default)s)")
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
            beta=args.beta, batch_size=args.batch_size, calibration_seed=args.calibration_seed,
            corpus_documents=args.corpus_documents,
        )
        checkpoint = destination
    if args.evaluate:
        evaluate(checkpoint, args.eval_dataset, backend=args.eval_backend,
                 output_path=args.eval_output_path)


if __name__ == "__main__":
    main()
