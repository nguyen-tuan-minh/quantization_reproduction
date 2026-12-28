"""Shared lm-eval runner and command-line options."""

import json
import os
import subprocess
import sys
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from dataclasses import asdict, dataclass
from glob import escape
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from variable import variable


QUANTIZATION_SETTING_FILENAME = variable.get_const()["quantization_setting_filename"]
TASK_ALIASES = {
    "standard": ("wikitext", "piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "boolq"),
    "nlu6": ("piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "boolq"),
    "nlu5": ("piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande"),
    "wiki_nlu5": ("wikitext", "piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande"),
    "wiki_nlu6": ("wikitext", "piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "boolq"),
    "basics": ("wikitext", "piqa"),
    "nlu5-": ("wikitext", "boolq"),
    "nlu6-": ("wikitext",),
    "wiki_nlu5-": ("boolq",),
    "wiki_nlu6-": (),
    "basics-": ("hellaswag", "arc_easy", "arc_challenge", "winogrande", "boolq"),
}


@dataclass
class EvalArgs:
    """Shared settings for a single lm-eval run."""

    tasks: str = "standard"
    backend: str = "auto"
    output_path: Optional[Path] = None
    batch_size: str = "auto"
    gptqmodel: bool = False

    @staticmethod
    def add_cli_args(
        parser: ArgumentParser,
        *,
        tasks: str = tasks,
        backend: str = backend,
        output_path: Optional[Path] = output_path,
        batch_size: str = batch_size,
        gptqmodel: bool = gptqmodel,
    ) -> ArgumentParser:
        """Register evaluation options, using any defaults supplied by the caller."""
        evaluation = parser.add_argument_group("evaluation settings")
        evaluation.add_argument("--eval-tasks", default=tasks,
                                help=f"Comma-separated lm-eval tasks or one alias ({', '.join(TASK_ALIASES)}) "
                                     "(default: %(default)s)")
        evaluation.add_argument("--eval-output-path", type=Path, default=output_path,
                                help="Save lm-eval results to this file or directory (default: %(default)s)")
        evaluation.add_argument("--eval-batch-size", default=batch_size,
                                help="Batch size for all selected tasks (default: %(default)s)")
        evaluation.add_argument("--eval-backend", choices=("auto", "hf", "vllm"), default=backend,
                                help="Auto selects vLLM on Ampere or newer, HF otherwise (default: %(default)s)")
        evaluation.add_argument("--eval-gptqmodel", action=BooleanOptionalAction, default=gptqmodel,
                                help="Load the checkpoint with GPTQModel on the HF backend (default: %(default)s)")
        return parser

    @classmethod
    def from_cli_args(cls, args: Namespace) -> "EvalArgs":
        """Extract evaluation settings from a reproduction script's namespace."""
        return cls(tasks=args.eval_tasks, backend=args.eval_backend,
                   output_path=args.eval_output_path, batch_size=args.eval_batch_size,
                   gptqmodel=args.eval_gptqmodel)


def evaluate_with_args(checkpoint: Path, eval_args: EvalArgs) -> None:
    """Evaluate a checkpoint using the settings collected in EvalArgs."""
    evaluate(checkpoint, **asdict(eval_args))


def evaluate(
    checkpoint: Path,
    tasks: str,
    backend: str = "auto",
    *,
    output_path: Optional[Path] = None,
    batch_size: str = "auto",
    gptqmodel: bool = False,
) -> None:
    """Evaluate a local checkpoint on the visible GPU using lm-eval.

    Set `gptqmodel` to use GPTQModel with the HF backend. When saving a report,
    append the checkpoint's quantization settings as `extra` if available.
    """
    tasks = tasks.strip()
    if tasks in TASK_ALIASES:
        if not TASK_ALIASES[tasks]:
            raise ValueError(f"{tasks} leaves no standard tasks to evaluate")
        tasks = ",".join(TASK_ALIASES[tasks])
    else:
        names = [name.strip() for name in tasks.split(",")]
        if not all(names):
            raise ValueError("tasks must contain nonempty, comma-separated task names")
        tasks = ",".join(names)
    if backend not in ("auto", "hf", "vllm"):
        raise ValueError(f"Unknown evaluation backend: {backend}")
    if batch_size != "auto":
        try:
            if batch_size.startswith("auto:"):
                schedule = float(batch_size.removeprefix("auto:"))
                valid = isfinite(schedule) and schedule > 0
            else:
                valid = int(batch_size) > 0
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("batch_size must be a positive integer, auto, or auto:<positive schedule>")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation needs a GPU. Select a GPU runtime in Colab.")
    major, minor = torch.cuda.get_device_capability(0)
    if backend == "auto":
        backend = "vllm" if major >= 8 else "hf"

    dtype = "auto" if major >= 8 else "float16"
    model_args = f"pretrained={checkpoint},dtype={dtype}"
    if backend == "hf":
        if gptqmodel:
            # With parallelization off, an explicit map makes lm-eval pass None.
            # lm-eval consumes dtype itself, so pass the loader dtype separately.
            model_args += f",gptqmodel=True,parallelize=False,device_map=auto,torch_dtype={dtype}"
    else:
        model_args += ",tensor_parallel_size=1,gpu_memory_utilization=0.6"

    print(f"Evaluating {tasks} on {torch.cuda.get_device_name(0)} (SM {major}.{minor}) "
          f"with backend={backend}, dtype={dtype}", flush=True)
    command = [
        sys.executable, "-m", "lm_eval", "--model", backend,
        "--model_args", model_args,
        "--tasks", tasks, "--batch_size", batch_size,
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
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local checkpoint path")
    EvalArgs.add_cli_args(parser)
    args = parser.parse_args()
    try:
        evaluate_with_args(args.checkpoint.expanduser(), EvalArgs.from_cli_args(args))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
