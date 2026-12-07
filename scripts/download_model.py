"""Download a model by alias or Hugging Face repository ID."""

import argparse
from pathlib import Path

from model_tools.download import DEFAULT_MODELS_DIR, download_model, preview_download


BYTES_PER_GB = 1_000_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Model alias or owner/model ID")
    parser.add_argument("--revision", default="main", help="Branch, tag, or full commit hash")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Hub cache directory")
    parser.add_argument("--local-dir", type=Path, help="Download files directly into this directory")
    parser.add_argument("--dry-run", action="store_true", help="Preview files and bytes to download")
    args = parser.parse_args()

    if args.dry_run:
        files = preview_download(args.name, revision=args.revision, models_dir=args.models_dir,
                                 local_dir=args.local_dir)
        if args.local_dir is not None:
            print(f"Local path: {args.local_dir.expanduser().absolute()}")
        for file in sorted(files, key=lambda entry: entry.filename):
            status = "download" if file.will_download else "cached"
            print(f"{status:8} {file.file_size:14,d} bytes ({file.file_size / BYTES_PER_GB:.3f} GB)  {file.filename}")
        remaining = sum(file.file_size for file in files if file.will_download)
        print(f"{len(files)} files, {remaining:,} bytes ({remaining / BYTES_PER_GB:.3f} GB) to download")
        if files:
            print(f"Revision: {files[0].commit_hash}")
        return

    model = download_model(args.name, revision=args.revision, models_dir=args.models_dir,
                           local_dir=args.local_dir)
    print(f"Repository: {model.repo_id}\nRevision: {model.commit_hash}\nPath: {model.local_path}")


if __name__ == "__main__":
    main()
