"""Preview and download revision-specific Hugging Face model snapshots."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi, snapshot_download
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


def _validate_local_dir(local_dir: Optional[Path]) -> Optional[Path]:
    if local_dir is None:
        return None
    path = Path(local_dir).expanduser().absolute()
    if path.is_symlink():
        raise ValueError(f"{path} is a directory link. Choose a real directory for the download.")
    return path


def preview_download(
    name: str, *, revision: str = "main", models_dir: Path = DEFAULT_MODELS_DIR,
    local_dir: Optional[Path] = None,
) -> list[DryRunFileInfo]:
    """List selected files, sizes, and cache status without fetching weights."""
    local_dir = _validate_local_dir(local_dir)
    return snapshot_download(
        repo_id=resolve_model_id(name),
        revision=revision,
        cache_dir=models_dir,
        ignore_patterns=IGNORE_FILES,
        local_dir=local_dir,
        dry_run=True,
    )


def download_model(
    name: str, *, revision: str = "main", models_dir: Path = DEFAULT_MODELS_DIR,
    local_dir: Optional[Path] = None,
) -> DownloadedModel:
    """Fetch a snapshot and return its immutable revision and local directory."""
    local_dir = _validate_local_dir(local_dir)
    repo_id = resolve_model_id(name)
    if local_dir is not None:
        # A user-chosen directory name cannot tell us which commit it contains.
        # Pin the transfer to the same commit we report to the caller.
        commit = HfApi().model_info(repo_id, revision=revision).sha
        if not commit:
            raise ValueError(f"No commit returned for {repo_id} at {revision}")
        revision = commit
    snapshot = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=models_dir,
        local_dir=local_dir,
        ignore_patterns=IGNORE_FILES,
    )
    path = Path(snapshot).absolute()
    if local_dir is None:
        # Hub cache snapshot directories are named after the resolved commit.
        revision = path.name
    return DownloadedModel(repo_id, revision, path)
