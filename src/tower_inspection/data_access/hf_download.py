"""Download the project dataset from Hugging Face into data/raw/."""

from __future__ import annotations

import os
from pathlib import Path


def download_dataset(
    repo_id: str,
    dest: str | Path,
    token: str | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    """Download a dataset repo into ``dest`` (resumable; complete files are skipped).

    The token is read from the ``HF_TOKEN`` environment variable when not given.
    It is never written to disk by this function.
    """
    from huggingface_hub import snapshot_download

    token = token or os.environ.get("HF_TOKEN")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    local = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest),
        token=token,
        allow_patterns=allow_patterns,
    )
    return Path(local)
