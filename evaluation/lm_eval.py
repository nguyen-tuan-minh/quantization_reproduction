"""Shared command-line options for lm-eval."""

from argparse import ArgumentParser
from pathlib import Path


def add_evaluation_arguments(parser: ArgumentParser) -> None:
    """Register lm-eval options on a reproduction script's parser."""
    evaluation = parser.add_argument_group("evaluation settings")
    evaluation.add_argument("--eval-dataset", default="wikitext", help="lm-eval task name")
    evaluation.add_argument("--eval-output-path", type=Path,
                            help="Save lm-eval results to this file or directory")
    evaluation.add_argument("--eval-batch-size", default="auto",
                            help="lm-eval batch size, for example 4 or auto (default: %(default)s)")
    evaluation.add_argument("--eval-backend", choices=("auto", "hf", "vllm"), default="auto",
                            help="lm-eval backend (auto: vLLM on Ampere or newer, HF on older GPUs)")
