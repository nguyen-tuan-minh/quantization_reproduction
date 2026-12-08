"""Load language models and tokenizers from local checkpoint directories."""

from pathlib import Path

from .gptq import load_gptq_model
from .mamba2 import load_mamba2_model


def load_transformers_model(model_dir, *, dtype="auto", device_map=None):
    """Return (model, tokenizer) from a local Transformers causal-LM snapshot.

    Uses built-in Transformers architectures and the snapshot's tokenizer.
    An explicit device_map (such as "auto") requires Accelerate.
    """
    path = Path(model_dir).expanduser().resolve(strict=True)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError(f"Expected a local model directory containing config.json: {path}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        device_map=device_map,
        local_files_only=True,
        trust_remote_code=False,
    )
    return model.eval(), tokenizer
