"""Quantize and evaluate a local checkpoint with GPTQModel FOEM.

From the repository root: python -m scripts.reproduction.foem --help
Reference: https://github.com/Xingyu-Zheng/FOEM
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from calibration.c4 import sample_c4_windows
from evaluation.lm_eval import add_evaluation_arguments, evaluate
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
QUANTIZATION_SETTING_FILENAME = variable.get_const()["quantization_setting_filename"]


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
    samples, calibration_setting = sample_c4_windows(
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
            "calibration_setting": calibration_setting,
        }
        (export / QUANTIZATION_SETTING_FILENAME).write_text(
            json.dumps(settings, indent=2) + "\n", encoding="utf-8"
        )
        export.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantize", action="store_true", help="Create a FOEM checkpoint")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Local checkpoint, relative to models_dir or absolute")
    parser.add_argument("--output-dir", type=Path,
                        help="New export directory, relative to models_dir or absolute")
    add_evaluation_arguments(parser)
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
                       help="Calibration windows per batch during quantization (default: %(default)s)")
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
        evaluate(
            checkpoint, args.eval_dataset, backend=args.eval_backend,
            output_path=args.eval_output_path, batch_size=args.eval_batch_size,
            gptqmodel=True, settings_path=checkpoint / QUANTIZATION_SETTING_FILENAME,
        )


if __name__ == "__main__":
    main()
