"""LRU generation cache -- avoids redundant computation for identical prompts."""

import logging
import threading
from collections import OrderedDict

from backend.schemas import GenerateRequest

logger = logging.getLogger(__name__)

# Default max cache size: 500 MB
DEFAULT_MAX_SIZE_BYTES = 500 * 1024 * 1024


def _cache_key(request: GenerateRequest) -> tuple:
    """Build a hashable cache key from generation parameters."""
    return (
        request.model_id,
        request.prompt,
        request.duration,
        request.guidance_scale,
        request.num_inference_steps,
        request.negative_prompt or "",
        request.speaker or "",
        request.voice_description or "",
    )


class GenerationCache:
    """Thread-safe LRU cache for generated audio WAV bytes.

    Keyed on (model_id, prompt, duration, guidance_scale, steps, negative_prompt,
    speaker, voice_description). Evicts least-recently-used entries when
    total size exceeds max_size_bytes.
    """

    def __init__(self, max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES):
        self._max_size = max_size_bytes
        self._lock = threading.Lock()
        # key -> (wav_bytes, sample_rate, duration, generation_time)
        self._store: OrderedDict[tuple, tuple[bytes, int, float, float]] = OrderedDict()
        self._current_size = 0

    @property
    def current_size(self) -> int:
        return self._current_size

    @property
    def entry_count(self) -> int:
        return len(self._store)

    def get(self, request: GenerateRequest) -> tuple[bytes, int, float, float] | None:
        """Look up a cached result. Returns (wav_bytes, sample_rate, duration, gen_time) or None."""
        key = _cache_key(request)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                logger.debug(f"Cache hit for {request.model_id}: '{request.prompt[:40]}'")
                return self._store[key]
        return None

    def put(
        self,
        request: GenerateRequest,
        wav_bytes: bytes,
        sample_rate: int,
        duration: float,
        generation_time: float,
    ) -> None:
        """Store a generation result in the cache."""
        key = _cache_key(request)
        entry_size = len(wav_bytes)

        # Don't cache entries larger than max size
        if entry_size > self._max_size:
            return

        with self._lock:
            # Remove existing entry if updating
            if key in self._store:
                old_bytes = self._store[key][0]
                self._current_size -= len(old_bytes)
                del self._store[key]

            # Evict LRU entries until there's room
            while self._current_size + entry_size > self._max_size and self._store:
                evicted_key, evicted_val = self._store.popitem(last=False)
                self._current_size -= len(evicted_val[0])
                logger.debug(f"Cache evicted entry for {evicted_key[0]}: '{evicted_key[1][:40]}'")

            self._store[key] = (wav_bytes, sample_rate, duration, generation_time)
            self._current_size += entry_size

    def clear(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._store.clear()
            self._current_size = 0
