"""Weight-only FOEM quantization with the authors' LLaMA runner.

From the repository root: python -m scripts.reproduction.foem --help
Reference: https://github.com/Xingyu-Zheng/FOEM
"""

import argparse
import json
import random
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from git_tools.clone import clone_repo
from variable import variable


def load_foem_runner():
    # Upstream uses sibling imports (gptq, quant, utils) and module-level CLI settings.
    sys.path.insert(0, str(FOEM_SOURCE_DIR))
    try:
        import llama_step
    finally:
        sys.path.pop(0)
    return llama_step


# FOEM (AAAI 2026), §4 and Table 2, p. 28887: Llama 3 8B, 3-bit weight-only run.
DEFAULT_CALIBRATION_SIZE = 128
DEFAULT_BITS = 3
DEFAULT_GROUP_SIZE = 128
# Standalone FOEM disables GPTAQ. Section 4 specifies alpha=0.2 for GPTAQ.
DEFAULT_ALPHA = 0.0
# Use the beta from the released Llama 3 8B launcher for this update rule.
DEFAULT_BETA = 0.0003
SEQUENCE_LENGTH = 2048

# Implementation choices: the runner takes one sequence at a time; we sample this C4 shard.
DEFAULT_BATCH_SIZE = 1
C4_SHARD = "hf://datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz"
FOEM_REPO = "https://github.com/Xingyu-Zheng/FOEM.git"
FOEM_REVISION = "5e46fa29927528444e777441919aa9165ee52452"
FOEM_CHECKOUT = variable.get_paths()["paper_code_dir"] / "FOEM"
FOEM_SOURCE_DIR = FOEM_CHECKOUT / "LLM/weight-only"


def resolve_foem_source_dir(download: bool) -> None:
    """Locate the weight-only runner, downloading the reference checkout on request."""
    repo = FOEM_CHECKOUT
    runner = (FOEM_SOURCE_DIR / "llama_step.py").relative_to(repo)
    if (repo / runner).is_file():
        return
    if not download:
        raise FileNotFoundError(f"Missing {repo / runner}. Use --download-foem to clone FOEM.")
    if repo.is_symlink() or (repo.exists() and (not repo.is_dir() or any(repo.iterdir()))):
        raise FileExistsError(f"Missing {runner} in existing path {repo}. Check its contents.")

    repo.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=repo.parent) as temp:
        checkout = clone_repo(FOEM_REPO, Path(temp) / "FOEM", revision=FOEM_REVISION)
        if not (checkout / runner).is_file():
            raise FileNotFoundError(f"Downloaded revision {FOEM_REVISION} is missing {runner}")
        checkout.rename(repo)


def load_foem_model(checkpoint: Path):
    """Load CPU decoder layers and prepare the model-level RoPE for FOEM's CUDA pass."""
    from transformers import LlamaForCausalLM

    model = LlamaForCausalLM.from_pretrained(
        checkpoint, dtype="auto", local_files_only=True
    )
    model.model.rotary_emb.to("cuda:0")
    model.seqlen = SEQUENCE_LENGTH
    return model.eval()


@contextmanager
def foem_layer_replay(model):
    """Supply the model's rotary embeddings during the upstream decoder-only passes."""
    # All calibration and scoring windows use the same positions 0..seqlen-1.
    embeddings = None

    def capture_rotary(module, inputs, output):
        nonlocal embeddings
        embeddings = output

    def supply_rotary(module, inputs, kwargs):
        if kwargs.get("position_embeddings") is None:
            if embeddings is None:
                raise RuntimeError("FOEM replay started before rotary embeddings were computed")
            kwargs["position_embeddings"] = embeddings
        return inputs, kwargs

    with ExitStack() as hooks:
        hooks.enter_context(model.model.rotary_emb.register_forward_hook(capture_rotary))
        for layer in model.model.layers:
            hooks.enter_context(layer.register_forward_pre_hook(supply_rotary, with_kwargs=True))
        yield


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

    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("FOEM's weight-only runner requires a CUDA GPU")

    llama_step = load_foem_runner()
    llama_step.args = argparse.Namespace(
        nsamples=calibration_size, wbits=bits, groupsize=group_size, percdamp=0.01,
        alpha=alpha, beta=beta, ours_v2=True, gptqv2=(alpha != 0), ours=False,
        true_sequential=True, act_order=True, observe=False, sym=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    batches, offsets = calibration_windows(tokenizer, calibration_size, seed)
    model = load_foem_model(source)
    with foem_layer_replay(model):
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


def evaluate(checkpoint: Path, dataset: str, backend: str = "source") -> None:
    """Score a local Transformers export with the source runner or lm-eval."""
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Missing local model config in {checkpoint}")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime for evaluation")
    if backend == "source":
        if dataset not in ("wikitext", "wikitext2"):
            raise ValueError("The source evaluator supports wikitext2")
        from datasets import load_dataset
        from transformers import AutoTokenizer

        runner = load_foem_runner()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        encoded = tokenizer("\n\n".join(rows["text"]), return_tensors="pt")
        windows = encoded.input_ids.numel() // SEQUENCE_LENGTH
        if windows == 0:
            raise ValueError("WikiText-2 did not yield a complete evaluation window")
        model = load_foem_model(checkpoint)
        runner.args = argparse.Namespace(nearest=False)
        print(f"WikiText-2 token perplexity | {checkpoint} | {windows} windows of {SEQUENCE_LENGTH}")
        with foem_layer_replay(model):
            runner.llama_eval(model, encoded, torch.device("cuda:0"))
        return

    major, _ = torch.cuda.get_device_capability(0)
    if backend == "auto":
        backend = "vllm" if major >= 8 else "hf"
    dtype = "auto" if major >= 8 else "float16"
    model_args = f"pretrained={checkpoint},dtype={dtype}"
    if backend == "vllm":
        model_args += ",tensor_parallel_size=1,gpu_memory_utilization=0.6"
    elif backend != "hf":
        raise ValueError(f"Unknown evaluation backend: {backend}")
    task = "wikitext" if dataset == "wikitext2" else dataset
    print(f"lm-eval | task={task} | backend={backend} | {checkpoint}", flush=True)
    subprocess.run([sys.executable, "-m", "lm_eval", "--model", backend,
                    "--model_args", model_args, "--tasks", task, "--batch_size", "auto"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantize", action="store_true", help="Create a FOEM checkpoint")
    parser.add_argument("--download-foem", action="store_true",
                        help="Clone the pinned official FOEM source if missing")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Local checkpoint, relative to models_dir or absolute")
    parser.add_argument("--output-dir", type=Path,
                        help="New export directory, relative to models_dir or absolute")
    parser.add_argument("--eval-dataset", default="wikitext", help="WikiText-2 for source evaluation, or an lm-eval task")
    parser.add_argument("--eval-backend", choices=("source", "auto", "hf", "vllm"), default="source",
                        help="Source token perplexity (default), or lm-eval with auto/hf/vllm")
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
    if args.evaluate and args.eval_backend == "source" and args.eval_dataset not in ("wikitext", "wikitext2"):
        parser.error("source evaluation supports --eval-dataset wikitext2")

    if args.quantize or args.eval_backend == "source":
        resolve_foem_source_dir(args.download_foem)
    root = variable.get_paths()["models_dir"]
    checkpoint = (root / args.model_dir.expanduser()).resolve()
    if args.quantize:
        output = args.output_dir or Path(f"{checkpoint.name}-foem-{args.bits}bit")
        destination = (root / output.expanduser()).resolve()
        quantize(checkpoint, destination, calibration_size=args.calibration_size,
                 bits=args.bits, group_size=args.group_size, alpha=args.alpha, beta=args.beta,
                 batch_size=args.batch_size, seed=args.seed)
        checkpoint = destination
    if args.evaluate:
        evaluate(checkpoint, args.eval_dataset, args.eval_backend)


if __name__ == "__main__":
    main()
