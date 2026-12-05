"""Resolve short model aliases to Hugging Face repository IDs."""

import json
from pathlib import Path


ALIAS_FILE = Path(__file__).resolve().parents[1] / "configs" / "alias.json"


def resolve_model_id(name: str) -> str:
    """Return the repository ID for an alias or an explicit owner/model name."""
    if "/" in name:
        parts = name.split("/")
        if len(parts) == 2 and all(parts) and not any(c.isspace() for c in name):
            return name
        raise ValueError(f"Expected a repository ID of the form owner/model, got {name!r}")

    with ALIAS_FILE.open(encoding="utf-8") as file:
        aliases = json.load(file)
    if name not in aliases:
        raise ValueError(f"Unknown model alias {name!r}. See configs/alias.json or use owner/model.")
    return aliases[name]
