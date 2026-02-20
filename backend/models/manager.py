"""Model lifecycle manager -- loads one model at a time with asyncio locking."""

import asyncio
import functools
import gc
import json
import logging
import uuid
from collections.abc import AsyncGenerator

import numpy as np
import torch

from backend.config import DEVICE
from backend.models.registry import get_model
from backend.models.base import BaseGenerator, GenerationProgressCallback
from backend.models.progress import PHASE_READY, PHASE_ERROR
from backend.schemas import GenerateRequest

logger = logging.getLogger(__name__)

# Phase constants for load progress
PHASE_WARMING = "warming"

# Lazy imports for generators to avoid loading all model code at startup
_GENERATOR_MAP: dict[str, tuple[str, str]] = {
    # model_id -> (module_path, class_name)
    "audioldm-s-full-v2": ("backend.models.audioldm", "AudioLDMGenerator"),
    "audioldm2": ("backend.models.audioldm", "AudioLDM2Generator"),
    "audioldm2-large": ("backend.models.audioldm", "AudioLDM2Generator"),
    "musicgen-small": ("backend.models.musicgen", "MusicGenGenerator"),
    "musicgen-medium": ("backend.models.musicgen", "MusicGenGenerator"),
    "stable-audio-open": ("backend.models.stable_audio", "StableAudioGenerator"),
    "bark": ("backend.models.bark", "BarkGenerator"),
    "bark-small": ("backend.models.bark", "BarkGenerator"),
    "parler-tts-mini": ("backend.models.parler_tts", "ParlerTTSGenerator"),
}


def _create_generator(model_id: str) -> BaseGenerator:
    """Dynamically import and instantiate a generator for the given model."""
    if model_id not in _GENERATOR_MAP:
        raise ValueError(f"No generator registered for model '{model_id}'")

    module_path, class_name = _GENERATOR_MAP[model_id]
    import importlib

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(model_id)


class ModelManager:
    """Manages loading/unloading of one audio model at a time."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._current_model_id: str | None = None
        self._generator: BaseGenerator | None = None
        self.device = DEVICE
        self._audio_store: dict[str, bytes] = {}  # audio_id -> WAV bytes

    def is_loaded(self, model_id: str) -> bool:
        return self._current_model_id == model_id

    @property
    def current_model_id(self) -> str | None:
        return self._current_model_id

    def _store_audio(self, wav_bytes: bytes) -> str:
        """Store WAV bytes and return an ID for retrieval."""
        audio_id = uuid.uuid4().hex[:12]
        self._audio_store[audio_id] = wav_bytes
        # Keep max 10 recent results to avoid unbounded memory
        if len(self._audio_store) > 10:
            oldest = next(iter(self._audio_store))
            del self._audio_store[oldest]
        return audio_id

    def get_audio(self, audio_id: str) -> bytes | None:
        """Retrieve stored audio by ID (removes it from store)."""
        return self._audio_store.pop(audio_id, None)

    def peek_audio(self, audio_id: str) -> bytes | None:
        """Retrieve stored audio by ID without removing it."""
        return self._audio_store.get(audio_id)

    async def load(self, model_id: str) -> None:
        """Load a model, unloading any previously loaded model first."""
        async with self._lock:
            if self._current_model_id == model_id:
                logger.info(f"Model '{model_id}' is already loaded")
                return

            if self._generator is not None:
                self._do_unload()

            logger.info(f"Loading model '{model_id}' on {self.device}")
            model_info = get_model(model_id)
            if not model_info:
                raise ValueError(f"Unknown model: {model_id}")

            generator = _create_generator(model_id)

            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, generator.load, self.device)

            # Warm up to eliminate cold-start penalty
            logger.info(f"Warming up model '{model_id}'")
            try:
                await loop.run_in_executor(None, generator.warm_up, self.device)
            except Exception as e:
                logger.warning(f"Warm-up failed (non-fatal): {e}")

            self._generator = generator
            self._current_model_id = model_id
            logger.info(f"Model '{model_id}' loaded successfully")

    async def load_with_progress(
        self, model_id: str
    ) -> AsyncGenerator[tuple[str, float, str], None]:
        """Load a model while yielding (phase, progress, detail) progress tuples.

        Uses an asyncio.Queue to bridge the blocking load thread to the
        async SSE generator. The load thread puts progress tuples into
        the queue; this method awaits and yields them.
        """
        async with self._lock:
            if self._current_model_id == model_id:
                logger.info(f"Model '{model_id}' is already loaded")
                yield (PHASE_READY, 100, "Model already loaded")
                return

            if self._generator is not None:
                self._do_unload()

            model_info = get_model(model_id)
            if not model_info:
                yield (PHASE_ERROR, 0, f"Unknown model: {model_id}")
                return

            logger.info(f"Loading model '{model_id}' on {self.device}")
            generator = _create_generator(model_id)

            # Queue bridges sync thread -> async generator
            queue: asyncio.Queue[tuple[str, float, str] | None] = asyncio.Queue()
            loop = asyncio.get_event_loop()

            def progress_callback(phase: str, progress: float, detail: str) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (phase, progress, detail))

            def _blocking_load():
                generator.load(self.device, progress_callback=progress_callback)

            # Start the blocking load in a thread
            load_task = loop.run_in_executor(None, _blocking_load)

            # Yield progress events until load completes
            error: Exception | None = None
            while True:
                get_task = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait(
                    [get_task, load_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if get_task in done:
                    item = get_task.result()
                    if item is not None:
                        yield item
                else:
                    get_task.cancel()

                if load_task in done:
                    try:
                        load_task.result()
                    except Exception as e:
                        error = e

                    while not queue.empty():
                        item = queue.get_nowait()
                        if item is not None:
                            yield item
                    break

            if error:
                yield (PHASE_ERROR, 0, f"Failed to load model: {error}")
                return

            # Warm up to eliminate cold-start penalty
            yield (PHASE_WARMING, 0, "Warming up model...")
            try:
                await loop.run_in_executor(None, generator.warm_up, self.device)
                yield (PHASE_WARMING, 100, "Warm-up complete")
            except Exception as e:
                logger.warning(f"Warm-up failed (non-fatal): {e}")
                yield (PHASE_WARMING, 100, f"Warm-up skipped: {e}")

            self._generator = generator
            self._current_model_id = model_id
            logger.info(f"Model '{model_id}' loaded successfully")
            yield (PHASE_READY, 100, "Model ready")

    async def unload(self) -> None:
        """Unload the current model."""
        async with self._lock:
            if self._generator is not None:
                self._do_unload()

    def _do_unload(self) -> None:
        """Internal unload (not locked)."""
        logger.info(f"Unloading model '{self._current_model_id}'")
        try:
            self._generator.unload()
        except Exception as e:
            logger.warning(f"Error during unload: {e}")

        self._generator = None
        self._current_model_id = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    async def generate(self, request: GenerateRequest) -> tuple:
        """Generate audio with the currently loaded model."""
        async with self._lock:
            if self._generator is None:
                raise RuntimeError("No model is loaded")
            if self._current_model_id != request.model_id:
                raise RuntimeError(
                    f"Model '{request.model_id}' is not loaded. "
                    f"Currently loaded: '{self._current_model_id}'"
                )

            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, self._generator.generate, request
            )
            return result

    async def generate_with_progress(
        self, request: GenerateRequest
    ) -> AsyncGenerator[dict, None]:
        """Generate audio while yielding progress dicts via SSE.

        Yields dicts like:
            {"phase": "generating", "step": 5, "total_steps": 20, "progress": 25.0}
            {"phase": "encoding", "progress": 95.0}
            {"phase": "complete", "audio_base64": "...", "duration": 5.0, ...}

        Uses the same asyncio.Queue pattern as load_with_progress().
        """
        import time
        from backend.audio_utils import numpy_to_wav_bytes, get_audio_duration

        async with self._lock:
            if self._generator is None:
                raise RuntimeError("No model is loaded")
            if self._current_model_id != request.model_id:
                raise RuntimeError(
                    f"Model '{request.model_id}' is not loaded. "
                    f"Currently loaded: '{self._current_model_id}'"
                )

            queue: asyncio.Queue[tuple[int, int] | None] = asyncio.Queue()
            loop = asyncio.get_event_loop()

            def on_progress(step: int, total_steps: int) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (step, total_steps))

            start_time = time.time()

            def _blocking_generate():
                return self._generator.generate(request, on_progress=on_progress)

            gen_task = loop.run_in_executor(None, _blocking_generate)

            # Yield progress events until generation completes
            result = None
            error: Exception | None = None

            while True:
                get_task = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait(
                    [get_task, gen_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if get_task in done:
                    item = get_task.result()
                    if item is not None:
                        step, total_steps = item
                        progress_pct = (step / total_steps * 100) if total_steps > 0 else 0
                        yield {
                            "phase": "generating",
                            "step": step,
                            "total_steps": total_steps,
                            "progress": round(progress_pct, 1),
                        }
                else:
                    get_task.cancel()

                if gen_task in done:
                    try:
                        result = gen_task.result()
                    except Exception as e:
                        error = e

                    # Drain remaining progress events
                    while not queue.empty():
                        item = queue.get_nowait()
                        if item is not None:
                            step, total_steps = item
                            progress_pct = (step / total_steps * 100) if total_steps > 0 else 0
                            yield {
                                "phase": "generating",
                                "step": step,
                                "total_steps": total_steps,
                                "progress": round(progress_pct, 1),
                            }
                    break

            if error:
                yield {"phase": "error", "detail": str(error)}
                return

            audio, sample_rate = result
            generation_time = time.time() - start_time

            yield {"phase": "encoding", "progress": 95.0}

            wav_bytes = numpy_to_wav_bytes(audio, sample_rate)
            duration = get_audio_duration(audio, sample_rate)

            # Store audio for retrieval via /api/audio/{id}
            audio_id = self._store_audio(wav_bytes)

            yield {
                "phase": "complete",
                "audio_id": audio_id,
                "duration": round(duration, 2),
                "sample_rate": sample_rate,
                "generation_time": round(generation_time, 2),
            }
