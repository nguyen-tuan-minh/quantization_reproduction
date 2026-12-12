"""Shared lm-eval runner and command-line options."""

import json
import os
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from glob import escape
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from variable import variable


QUANTIZATION_SETTING_FILENAME = variable.get_const()["quantization_setting_filename"]


class EvaluationArgumentHandler:
    """Register and validate the shared lm-eval command-line options."""

    def add_arguments(self, parser: ArgumentParser) -> None:
        self.parser = parser
        evaluation = parser.add_argument_group("evaluation settings")
        evaluation.add_argument("--eval-dataset", default="wikitext", help="lm-eval task name")
        evaluation.add_argument("--eval-output-path", type=Path,
                                help="Save lm-eval results to this file or directory")
        evaluation.add_argument("--eval-batch-size", default="auto",
                                help="lm-eval batch size, for example 4 or auto (default: %(default)s)")
        evaluation.add_argument("--eval-backend", choices=("auto", "hf", "vllm"), default="auto",
                                help="lm-eval backend (auto: vLLM on Ampere or newer, HF on older GPUs)")

    def validate(self, args: Namespace, *, evaluating: bool = True) -> None:
        """Report invalid evaluation options through the script's parser."""
        if args.eval_output_path is not None and not evaluating:
            self.parser.error("--eval-output-path requires evaluation")
        if not args.eval_dataset.strip():
            self.parser.error("--eval-dataset must contain a task name")

        batch_size = args.eval_batch_size
        if batch_size == "auto":
            return
        try:
            if batch_size.startswith("auto:"):
                schedule = float(batch_size.removeprefix("auto:"))
                valid = isfinite(schedule) and schedule > 0
            else:
                valid = int(batch_size) > 0
        except ValueError:
            valid = False
        if not valid:
            self.parser.error("--eval-batch-size must be a positive integer, auto, or auto:<positive schedule>")


def evaluate(
    checkpoint: Path,
    dataset: str,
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
    elif backend == "vllm":
        model_args += ",tensor_parallel_size=1,gpu_memory_utilization=0.6"
    else:
        raise ValueError(f"Unknown evaluation backend: {backend}")

    print(f"Evaluating {dataset} on {torch.cuda.get_device_name(0)} (SM {major}.{minor}) "
          f"with backend={backend}, dtype={dtype}", flush=True)
    command = [
        sys.executable, "-m", "lm_eval", "--model", backend,
        "--model_args", model_args,
        "--tasks", dataset, "--batch_size", batch_size,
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
