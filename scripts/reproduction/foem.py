"""Weight-only FOEM quantization with the authors' LLaMA runner.

From the repository root: python -m scripts.reproduction.foem --help
Reference: https://github.com/Xingyu-Zheng/FOEM
"""

import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from variable import variable


# FOEM (AAAI 2026), §4 and Table 2, p. 28887: Llama 3 8B, 3-bit weight-only run.
DEFAULT_CALIBRATION_SIZE = 128
DEFAULT_BITS = 3
DEFAULT_GROUP_SIZE = 128
# Standalone FOEM disables GPTAQ. Section 4 specifies alpha=0.2 for GPTAQ.
DEFAULT_ALPHA = 0.0
DEFAULT_BETA = 0.1
SEQUENCE_LENGTH = 2048

# Implementation choices: the runner takes one sequence at a time; we sample this C4 shard.
DEFAULT_BATCH_SIZE = 1
C4_SHARD = "hf://datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz"


def calibration_windows(tokenizer, count: int, seed: int):
    """Sample fixed-length windows and retain their C4 document and token offsets."""
    from datasets import load_dataset

    rows = load_dataset("json", data_files=C4_SHARD, split="train")
    rng = random.Random(seed)
    batches, offsets = [], []
    while len(batches) < count:
        document = rng.randrange(len(rows))
        tokens = tokenizer(rows[document]["text"], return_tensors="pt").input_ids
        length = tokens.shape[1]
        if length <= SEQUENCE_LENGTH:
            continue
        start = rng.randrange(length - SEQUENCE_LENGTH)
        # The upstream runner reads batch[0]; it uses no labels during calibration.
        batches.append((tokens[:, start:start + SEQUENCE_LENGTH].clone(),))
        offsets.append((document, start))
    return batches, offsets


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
    seed: int = 0,
) -> None:
    if batch_size != 1 or calibration_size < 1:
        raise ValueError("Use batch size 1 and a positive calibration size for the source runner")
    if bits not in range(2, 9) or (group_size < 1 and group_size != -1):
        raise ValueError("Use 2–8 bits and a positive group size or -1")
    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"Missing local model config in {source}")
    if destination.exists() or source.resolve() in destination.resolve().parents:
        raise ValueError(f"Choose a new output directory outside the source: {destination}")

    upstream = variable.get_paths()["paper_code_dir"] / "FOEM/LLM/weight-only"
    if not (upstream / "llama_step.py").is_file():
        raise FileNotFoundError(f"Clone the official FOEM repository first: missing {upstream}")
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("FOEM's weight-only runner requires a CUDA GPU")

    # Upstream uses sibling imports (gptq, quant, utils) and module-level CLI settings.
    sys.path.insert(0, str(upstream))
    try:
        import llama_step
    finally:
        sys.path.pop(0)
    llama_step.args = argparse.Namespace(
        nsamples=calibration_size, wbits=bits, groupsize=group_size, percdamp=0.01,
        alpha=alpha, beta=beta, ours_v2=True, gptqv2=(alpha != 0), ours=False,
        true_sequential=True, act_order=True, observe=False, sym=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    batches, offsets = calibration_windows(tokenizer, calibration_size, seed)
    model = LlamaForCausalLM.from_pretrained(source, torch_dtype="auto", local_files_only=True)
    model.eval()
    model.seqlen = SEQUENCE_LENGTH
    llama_step.llama_sequential(model, batches, torch.device("cuda:0"), str(source))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        export = Path(temp) / "checkpoint"
        model.save_pretrained(export, safe_serialization=True)
        tokenizer.save_pretrained(export)
        settings = dict(vars(llama_step.args), seed=seed, source=str(source.resolve()),
                        c4_shard=C4_SHARD, sequence_length=SEQUENCE_LENGTH,
                        document_and_token_offsets=offsets, storage="dequantized")
        (export / "foem_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        export.rename(destination)
    print(f"Saved FOEM weights and tokenizer to {destination}")


def evaluate(checkpoint: Path, dataset: str, backend: str = "auto") -> None:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantize", action="store_true", help="Create a FOEM checkpoint")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Local checkpoint, relative to models_dir or absolute")
    parser.add_argument("--output-dir", type=Path,
                        help="New export directory, relative to models_dir or absolute")
    parser.add_argument("--eval-dataset", default="wikitext", help="lm-eval task name")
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
                       help="GPTAQ correction coefficient; 0 selects standalone FOEM (default: %(default)s)")
    quant.add_argument("--beta", type=float, default=DEFAULT_BETA,
                       help="FOEM beta coefficient (default: %(default)s)")
    quant.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                       help="Quantization batch size (default: %(default)s)")
    quant.add_argument("--seed", type=int, default=0, help="C4 window sampling seed")
    args = parser.parse_args()
    if not (args.quantize or args.evaluate):
        parser.error("select --quantize, --evaluate, or both")
    if args.output_dir is not None and not args.quantize:
        parser.error("--output-dir applies to --quantize")
    if args.evaluate:
        parser.error("evaluation is pending; use --quantize for this milestone")

    root = variable.get_paths()["models_dir"]
    source = (root / args.model_dir.expanduser()).resolve()
    output = args.output_dir or Path(f"{source.name}-foem-{args.bits}bit")
    quantize(source, (root / output.expanduser()).resolve(), calibration_size=args.calibration_size,
             bits=args.bits, group_size=args.group_size, alpha=args.alpha, beta=args.beta,
             batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
