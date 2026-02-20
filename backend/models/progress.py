"""Progress reporting for model downloads and loading phases."""

import logging
from typing import Callable, Protocol

from tqdm import tqdm

logger = logging.getLogger(__name__)

# Phase constants
PHASE_CHECKING = "checking"
PHASE_DOWNLOADING = "downloading"
PHASE_LOADING = "loading"
PHASE_MOVING = "moving"
PHASE_READY = "ready"
PHASE_ERROR = "error"


class ProgressCallback(Protocol):
    """Callback signature for progress reporting."""

    def __call__(self, phase: str, progress: float, detail: str) -> None: ...


class TqdmProgress(tqdm):
    """Custom tqdm that forwards download progress to a callback.

    huggingface_hub.snapshot_download() accepts a tqdm_class parameter —
    we subclass tqdm to intercept update() calls. Note: snapshot_download
    tracks FILE count (not bytes) — each update(1) means one file finished.
    """

    _callback: ProgressCallback | None = None
    _size_gb: float | None = None

    def __init__(self, *args, **kwargs):
        self._callback = kwargs.pop("callback", TqdmProgress._callback)
        super().__init__(*args, **kwargs)

    def update(self, n=1):
        super().update(n)
        if self._callback and self.total:
            progress = (self.n / self.total) * 100
            size_str = f" (~{TqdmProgress._size_gb:.1f} GB)" if TqdmProgress._size_gb else ""
            self._callback(
                PHASE_DOWNLOADING,
                progress,
                f"Downloading{size_str} ({self.n}/{self.total} files)",
            )


def _is_model_cached(repo_id: str, token: str | None = None) -> str | None:
    """Check if a model repo is already fully cached. Returns cache path or None."""
    try:
        from huggingface_hub import scan_cache_dir

        cache_info = scan_cache_dir()
        for repo_info in cache_info.repos:
            if repo_info.repo_id == repo_id:
                # Return the snapshot path for the latest revision
                for revision in repo_info.revisions:
                    return str(revision.snapshot_path)
    except Exception as e:
        logger.debug(f"Cache check failed for {repo_id}: {e}")
    return None


def download_with_progress(
    repo_id: str,
    callback: ProgressCallback | None = None,
    token: str | None = None,
    size_gb: float | None = None,
) -> str:
    """Download a model repo with progress reporting, returning the cache path.

    If already cached, skips the download phase entirely.
    """
    if callback:
        callback(PHASE_CHECKING, 0, "Checking cache...")

    # Check if already cached
    cached_path = _is_model_cached(repo_id, token=token)
    if cached_path:
        logger.info(f"Model {repo_id} found in cache at {cached_path}")
        if callback:
            callback(PHASE_DOWNLOADING, 100, "Already cached")
        return cached_path

    # Download with progress tracking
    if callback:
        size_str = f" (~{size_gb:.1f} GB)" if size_gb else ""
        callback(PHASE_DOWNLOADING, 0, f"Starting download{size_str}...")
        TqdmProgress._callback = callback
        TqdmProgress._size_gb = size_gb

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id,
        token=token,
        tqdm_class=TqdmProgress if callback else None,
    )

    # Clean up class-level state
    TqdmProgress._callback = None
    TqdmProgress._size_gb = None

    if callback:
        callback(PHASE_DOWNLOADING, 100, "Download complete")

    return path
