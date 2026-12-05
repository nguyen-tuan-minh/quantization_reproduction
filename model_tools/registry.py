"""Resolve short model aliases to Hugging Face repository IDs."""

from variable import variable


def resolve_model_id(name: str) -> str:
    """Return the repository ID for an alias or an explicit owner/model name."""
    if "/" in name:
        parts = name.split("/")
        if len(parts) == 2 and all(parts) and not any(c.isspace() for c in name):
            return name
        raise ValueError(f"Expected a repository ID of the form owner/model, got {name!r}")

    aliases = variable.get_alias()
    if name not in aliases:
        raise ValueError(f"Unknown model alias {name!r}. See variables/alias.json or use owner/model.")
    return aliases[name]
