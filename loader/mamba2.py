"""Local loading for original state-spaces Mamba-2 checkpoints."""

import json
from pathlib import Path


def load_mamba2_model(model_dir, tokenizer_dir, *, device="cuda", dtype=None):
    """Load native Mamba-2 weights and a local EleutherAI/gpt-neox-20b tokenizer.

    Returns (model, tokenizer). Pass a torch.dtype to select parameter precision.
    """
    model_path = Path(model_dir).expanduser().resolve(strict=True)
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    if config.get("ssm_cfg", {}).get("layer") != "Mamba2":
        raise ValueError(f"Expected a native Mamba2 config in {model_path}")
    weights = model_path / "pytorch_model.bin"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing native Mamba-2 weights: {weights}")

    tokenizer_path = Path(tokenizer_dir).expanduser().resolve(strict=True)
    if not tokenizer_path.is_dir():
        raise ValueError(f"Expected a local GPT-NeoX tokenizer directory: {tokenizer_path}")

    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    model = MambaLMHeadModel.from_pretrained(str(model_path), device=device, dtype=dtype)
    return model.eval(), tokenizer
