"""Load saved quantized checkpoints using GPTQModel."""

from pathlib import Path


def load_gptq_model(model_dir, *, device=None, backend="auto"):
    """Return the GPTQModel wrapper and tokenizer from a local quantized export."""
    path = Path(model_dir).expanduser().resolve(strict=True)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError(f"Expected a local model directory containing config.json: {path}")

    from gptqmodel import GPTQModel

    model = GPTQModel.from_quantized(
        str(path),
        device=device,
        backend=backend,
        local_files_only=True,
        trust_remote_code=False,
    )
    if model.tokenizer is None:
        raise ValueError(f"Include the matching tokenizer files in the GPTQ checkpoint: {path}")
    model.model.eval()
    return model, model.tokenizer
