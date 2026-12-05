"""Preview and download revision-specific Hugging Face model snapshots."""

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.file_download import DryRunFileInfo

from variable import variable

from .registry import resolve_model_id


DEFAULT_MODELS_DIR = variable.get_paths()["models_dir"]
IGNORE_FILES = [".gitignore", "*/.gitignore"]


@dataclass(frozen=True)
class DownloadedModel:
    repo_id: str
    commit_hash: str
    local_path: Path


def preview_download(
    name: str, *, revision: str = "main", models_dir: Path = DEFAULT_MODELS_DIR
) -> list[DryRunFileInfo]:
    """List selected files, sizes, and cache status without fetching weights."""
    return snapshot_download(
        repo_id=resolve_model_id(name),
        revision=revision,
        cache_dir=models_dir,
        ignore_patterns=IGNORE_FILES,
        dry_run=True,
    )


def download_model(
    name: str, *, revision: str = "main", models_dir: Path = DEFAULT_MODELS_DIR
) -> DownloadedModel:
    """Fetch a snapshot and return its immutable revision and local directory."""
    repo_id = resolve_model_id(name)
    snapshot = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=models_dir,
        ignore_patterns=IGNORE_FILES,
    )
    # In the Hub cache a snapshot path ends with snapshots/<resolved commit>.
    path = Path(snapshot).absolute()
    return DownloadedModel(repo_id, path.name, path)
