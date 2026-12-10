"""Clone Git repositories for use by project scripts."""

import subprocess
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from variable import variable


def clone_repo(repo: str, local_dir: Optional[Path] = None, *, revision: Optional[str] = None) -> Path:
    """Clone repo into local_dir, optionally checking out a specific commit."""
    if local_dir is None:
        source_path = urlsplit(repo).path if "://" in repo else repo
        # Also handle Git's SSH shorthand, such as git@github.com:owner/FOEM.git.
        name = source_path.rstrip("/").rsplit(":", 1)[-1].rsplit("/", 1)[-1].removesuffix(".git")
        if name in {"", ".", ".."}:
            raise ValueError("Specify local_dir when the source has no repository name.")
        local_dir = variable.get_paths()["paper_code_dir"] / name

    destination = Path(local_dir).expanduser().absolute()
    if not revision:
        subprocess.run(["git", "clone", "--", repo, str(destination)], check=True)
    else:
        subprocess.run(["git", "clone", "--no-checkout", "--", repo, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", revision], check=True)
    return destination
