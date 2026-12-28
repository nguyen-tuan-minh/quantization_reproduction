"""Run multimodal benchmarks with the installed lmms-eval adapters."""

from __future__ import annotations

import subprocess
import sys
from argparse import ArgumentParser, ArgumentTypeError, BooleanOptionalAction, Namespace
from dataclasses import asdict, dataclass
from os.path import expanduser
from pathlib import Path


def _parse_model_args(value: str) -> dict[str, str]:
    """Parse comma-separated scalar adapter options."""
    options = {}
    for part in value.split(","):
        key, _, item = part.partition("=")
        key, item = key.strip(), item.strip()
        if not key or not item or key in options:
            raise ArgumentTypeError("Use unique, comma-separated key=value options")
        options[key] = item
    return options


@dataclass
class EvalArgs:
    """Shared options for a single multimodal evaluation."""

    model: str = "llava_hf"
    tasks: str = "vmmu_vn"
    dtype: str = "auto"
    batch_size: int = 1
    limit: int | None = None
    output_path: Path | None = None
    log_samples: bool = False
    model_args: dict | None = None

    @staticmethod
    def add_cli_args(
        parser: ArgumentParser,
        *,
        model: str = model,
        tasks: str = tasks,
        dtype: str = dtype,
        batch_size: int = batch_size,
        limit: int | None = limit,
        output_path: Path | None = output_path,
        log_samples: bool = log_samples,
        model_args: dict | None = model_args,
    ) -> ArgumentParser:
        """Register evaluation options, using any defaults supplied by the caller."""
        group = parser.add_argument_group("multimodal evaluation")
        group.add_argument("--eval-model", default=model, help="lmms-eval adapter (default: %(default)s)")
        group.add_argument("--eval-tasks", default=tasks, help="Comma-separated tasks (default: %(default)s)")
        group.add_argument("--eval-dtype", default=dtype, help="Precision for supported adapters (default: %(default)s)")
        group.add_argument("--eval-batch-size", type=int, default=batch_size, help="Per-GPU batch size (default: %(default)s)")
        group.add_argument("--eval-limit", type=int, default=limit, help="Sample count per task for testing (default: %(default)s)")
        group.add_argument("--eval-output-path", type=Path, default=output_path, help="Results file or directory (default: %(default)s)")
        group.add_argument("--eval-log-samples", action=BooleanOptionalAction, default=log_samples,
                           help="Save individual responses (requires --eval-output-path, default: %(default)s)")
        group.add_argument("--eval-model-args", type=_parse_model_args, default=model_args,
                           help="Extra adapter options, e.g. device_map=auto,use_cache=True (default: %(default)s)")
        return parser

    @classmethod
    def from_cli_args(cls, args: Namespace) -> EvalArgs:
        return cls(model=args.eval_model, tasks=args.eval_tasks, dtype=args.eval_dtype,
                   batch_size=args.eval_batch_size, limit=args.eval_limit, output_path=args.eval_output_path,
                   log_samples=args.eval_log_samples, model_args=args.eval_model_args)


def evaluate_with_args(checkpoint: str | Path, eval_args: EvalArgs) -> None:
    evaluate(checkpoint, **asdict(eval_args))


def evaluate(
    checkpoint: str | Path,
    model: str = EvalArgs.model,
    tasks: str = EvalArgs.tasks,
    *,
    dtype: str = EvalArgs.dtype,
    batch_size: int = EvalArgs.batch_size,
    limit: int | None = None,
    output_path: str | Path | None = None,
    log_samples: bool = EvalArgs.log_samples,
    model_args: dict | None = None,
) -> None:
    """Evaluate a Hub ID or local checkpoint and propagate subprocess failures."""
    names = [name.strip() for name in tasks.split(",")]
    if not all(names):
        raise ValueError("Expected nonempty, comma-separated task names")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("batch_size and limit must be positive")
    if model == "llava_hf" and batch_size != 1:
        raise ValueError("The vendored llava_hf adapter requires batch_size=1")
    if log_samples and output_path is None:
        raise ValueError("Sample logging requires --eval-output-path")

    options = dict(model_args or {})
    if "pretrained" in options or "batch_size" in options:
        raise ValueError("Set checkpoint and batch_size separately from model_args")
    if dtype != "auto":
        if "dtype" in options:
            raise ValueError("Specify dtype only once")
        options["dtype"] = dtype
    if model in ("gemma3", "huggingface") and "dtype" in options:
        raise ValueError(f"The vendored {model} adapter fixes precision to bfloat16 and rejects dtype")

    pretrained = expanduser(checkpoint)
    if not pretrained or "," in pretrained:
        raise ValueError("Expected a checkpoint path or Hub ID without commas")
    arguments = [f"pretrained={pretrained}"]
    for key, value in options.items():
        if not key.isidentifier() or "," in str(value):
            raise ValueError("Expected scalar model options without commas")
        arguments.append(f"{key}={value}")
    command = [
        sys.executable, "-m", "lmms_eval", "--model", model,
        "--model_args", ",".join(arguments), "--tasks", ",".join(names),
        "--batch_size", str(batch_size),
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if output_path is not None:
        command.extend(["--output_path", str(Path(output_path).expanduser())])
    if log_samples:
        command.append("--log_samples")
    subprocess.run(command, check=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Hugging Face model ID or local checkpoint path")
    EvalArgs.add_cli_args(parser)
    args = parser.parse_args()
    try:
        evaluate_with_args(args.checkpoint, EvalArgs.from_cli_args(args))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
