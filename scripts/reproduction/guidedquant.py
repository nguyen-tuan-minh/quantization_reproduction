"""Weight-only GuidedQuant + GPTQ for Llama, without SpinQuant rotations.

Run python -m scripts.reproduction.guidedquant --help from the repository root.
Quantization clones GuidedQuant under paper_code_dir if missing. Install its
SpinQuant dependencies (including fast-hadamard-transform). Exports a floating-point HF
checkpoint with fake-quantized weights, for accuracy evaluation.
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from calibration.wikitext2 import sample_wikitext2_windows
from evaluation.lm_eval import EvalArgs, evaluate_with_args
from git_tools import clone_repo
from variable import variable


GUIDEDQUANT_URL = "https://github.com/snu-mllab/GuidedQuant.git"
GUIDEDQUANT_REVISION = "62bf3b8d6b54693ecccca6c7bbb32b3fcaded953"

# Follow the authors' sequential GPTQ order within each Llama block.
PROJECTIONS = (
    ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"),
    ("self_attn.o_proj",),
    ("mlp.up_proj", "mlp.gate_proj"),
    ("mlp.down_proj",),
)


def ensure_guidedquant_repo() -> Path:
    """Reuse the local checkout or clone the reviewed revision when absent."""
    repo = variable.get_paths()["paper_code_dir"] / "GuidedQuant"
    if not repo.exists():
        clone_repo(GUIDEDQUANT_URL, repo, revision=GUIDEDQUANT_REVISION)

    solver = repo / "spin_quant/eval_utils/gptq_guided_utils.py"
    if not solver.is_file():
        raise FileNotFoundError(f"Incomplete GuidedQuant checkout: missing {solver}")
    return repo


def collect_saliency(model, samples, num_groups):
    """Collect grouped output gradients on the original model in calibration order."""
    import torch

    scores = {}
    block_kwargs = {}

    def capture_kwargs(module, args, kwargs):
        # All windows have identical length, positions and causal masking.
        if not block_kwargs:
            block_kwargs.update(kwargs)

    def record_gradient(module, grad_input, grad_output):
        grad = grad_output[0].float().unflatten(-1, (num_groups, -1))
        scores[module].append((grad * 1e3).square().mean(-1).cpu())

    layers = model.model.layers
    with ExitStack() as hooks:
        hooks.callback(layers[0].register_forward_pre_hook(capture_kwargs, with_kwargs=True).remove)
        for layer in layers:
            for names in PROJECTIONS:
                for name in names:
                    module = layer.get_submodule(name)
                    if module.out_features % num_groups:
                        raise ValueError(f"{name} output width must be divisible by --num-groups")
                    scores[module] = []
                    hooks.callback(module.register_full_backward_hook(record_gradient).remove)

        # Only activation gradients are needed. Avoid allocating weight gradients.
        for sample in samples:
            ids = torch.tensor([sample["input_ids"]], device=model.device)
            embeddings = model.get_input_embeddings()(ids).detach().requires_grad_()
            model(inputs_embeds=embeddings, labels=ids, use_cache=False).loss.backward()

    return scores, block_kwargs


def quantize(source: Path, destination: Path, *, bits=4, group_size=128, num_groups=1,
             calibration_size=128, calibration_seed=0):
    """Apply the official guided solver to unrotated Llama projections."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The official GuidedQuant solver needs a CUDA GPU.")
    spin = ensure_guidedquant_repo() / "spin_quant"
    # SpinQuant uses absolute imports relative to its own script directory.
    sys.path.insert(0, str(spin))
    try:
        from eval_utils.gptq_guided_utils import GPTQGuided
        from utils.quant_utils import WeightQuantizer
    finally:
        sys.path.pop(0)

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    samples, calibration = sample_wikitext2_windows(tokenizer, calibration_size, calibration_seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, local_files_only=True)
    if model.config.model_type != "llama":
        raise ValueError("This weight-only adaptation supports Llama checkpoints only")
    model.eval().requires_grad_(False).cuda()
    scores, kwargs = collect_saliency(model, samples, num_groups)
    model.cpu()

    with torch.no_grad():
        hidden = [model.get_input_embeddings()(torch.tensor([s["input_ids"]])) for s in samples]
        for index, layer in enumerate(model.model.layers):
            print(f"Quantizing Llama block {index}", flush=True)
            layer.cuda()
            for names in PROJECTIONS:
                solvers = {}
                with ExitStack() as hooks:
                    for name in names:
                        module = layer.get_submodule(name)
                        solver = GPTQGuided(module, torch.cat(scores.pop(module)), num_groups)
                        solver.quantizer = WeightQuantizer()
                        solver.quantizer.configure(bits, perchannel=True, sym=True, mse=True)
                        solvers[name] = solver
                        hooks.callback(module.register_forward_pre_hook(
                            lambda mod, args, q=solver: q.add_batch(args[0])
                        ).remove)
                    for x in hidden:
                        layer(x.cuda(), **kwargs)

                for solver in solvers.values():
                    if solver.index != len(samples):
                        raise RuntimeError("Projection inputs and calibration scores are misaligned")
                    solver.fasterquant(groupsize=group_size)
                    solver.free()

            # Feed the next block the outputs of this fully quantized block.
            for i, x in enumerate(hidden):
                output = layer(x.cuda(), **kwargs)
                hidden[i] = (output[0] if isinstance(output, tuple) else output).cpu()
            layer.cpu()

    settings = {
        "quantization_setting": {
            "method": "guidedquant_gptq", "source": str(source), "bits": bits,
            "group_size": group_size, "num_groups": num_groups, "rotation": False,
            "storage": "fake_quantized", "dtype": str(dtype), "symmetric": True, "mse_clip": True,
        },
        "calibration_setting": calibration,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        export = Path(staging) / "model"
        model.save_pretrained(export)
        tokenizer.save_pretrained(export)
        filename = variable.get_const()["quantization_setting_filename"]
        (export / filename).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        export.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    EvalArgs.add_cli_args(parser, backend="hf")
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--group-size", type=int, default=128, help="GPTQ input group size, -1 for full rows")
    parser.add_argument("--num-groups", type=int, default=4, help="Guidance groups across output channels")
    parser.add_argument("--calibration-size", type=int, default=128)
    parser.add_argument("--calibration-seed", type=int, default=0)
    args = parser.parse_args()
    if not (args.quantize or args.evaluate):
        parser.error("select --quantize, --evaluate, or both")
    if args.output_dir is not None and not args.quantize:
        parser.error("--output-dir applies to --quantize")
    if args.eval_gptqmodel:
        parser.error("This script exports ordinary HF checkpoints, use --no-eval-gptqmodel")

    root = variable.get_paths()["models_dir"]
    checkpoint = (root / args.model_dir.expanduser()).resolve()
    if not (checkpoint / "config.json").is_file():
        parser.error(f"expected a local checkpoint containing config.json at {checkpoint}")
    if args.quantize:
        if args.num_groups < 1 or args.calibration_size < 1:
            parser.error("--num-groups and --calibration-size must be positive")
        if args.group_size != -1 and args.group_size < 1:
            parser.error("--group-size must be positive or -1")
        output = args.output_dir or Path(f"{checkpoint.name}-guidedquant-{args.bits}bit")
        destination = (root / output.expanduser()).resolve()
        if destination.exists() or checkpoint in destination.parents:
            parser.error(f"choose a new export directory outside the source checkpoint: {destination}")
        quantize(checkpoint, destination, bits=args.bits, group_size=args.group_size,
                 num_groups=args.num_groups, calibration_size=args.calibration_size,
                 calibration_seed=args.calibration_seed)
        checkpoint = destination
    if args.evaluate:
        evaluate_with_args(checkpoint, EvalArgs.from_cli_args(args))


if __name__ == "__main__":
    main()
