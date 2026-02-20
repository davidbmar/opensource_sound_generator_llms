"""Bark speech generator using transformers."""

import logging
import numpy as np
import torch

from backend.models.base import BaseGenerator, ProgressCallback, GenerationProgressCallback
from backend.models.progress import (
    download_with_progress,
    PHASE_LOADING,
    PHASE_MOVING,
)
from backend.models.registry import get_model
from backend.schemas import GenerateRequest

logger = logging.getLogger(__name__)

# Bark speaker presets — a subset of the available voices
BARK_SPEAKERS = {
    "en_speaker_0": "English Speaker 0 (male)",
    "en_speaker_1": "English Speaker 1 (male)",
    "en_speaker_2": "English Speaker 2 (female)",
    "en_speaker_3": "English Speaker 3 (male)",
    "en_speaker_4": "English Speaker 4 (female)",
    "en_speaker_5": "English Speaker 5 (female)",
    "en_speaker_6": "English Speaker 6 (male)",
    "en_speaker_7": "English Speaker 7 (male)",
    "en_speaker_8": "English Speaker 8 (male)",
    "en_speaker_9": "English Speaker 9 (female)",
    "zh_speaker_0": "Chinese Speaker 0",
    "fr_speaker_0": "French Speaker 0",
    "de_speaker_0": "German Speaker 0",
    "es_speaker_0": "Spanish Speaker 0",
    "ja_speaker_0": "Japanese Speaker 0",
}

# Bark generates in 3 stages: semantic, coarse acoustic, fine acoustic
_BARK_STAGES = 3


class BarkGenerator(BaseGenerator):
    """Generator for Bark and Bark-Small (suno/bark*)."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._model = None
        self._processor = None
        self._device = None

    def load(self, device: str, progress_callback: ProgressCallback | None = None) -> None:
        from transformers import AutoProcessor, BarkModel

        model_info = get_model(self.model_id)
        logger.info(f"Loading Bark from {model_info.hf_repo}")

        local_path = download_with_progress(model_info.hf_repo, callback=progress_callback, size_gb=model_info.size_gb)

        if progress_callback:
            progress_callback(PHASE_LOADING, 0, "Loading into memory...")

        self._processor = AutoProcessor.from_pretrained(local_path, local_files_only=True)
        self._model = BarkModel.from_pretrained(
            local_path,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        self._device = device

        if progress_callback:
            progress_callback(PHASE_MOVING, 0, f"Moving to {device}...")

        try:
            self._model = self._model.to(device)
        except Exception as e:
            logger.warning(f"Failed to move to {device}, falling back to CPU: {e}")
            self._model = self._model.to("cpu")
            self._device = "cpu"

    def _run_generate(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> np.ndarray:
        # Use speaker preset if provided, default to en_speaker_6
        voice_preset = request.speaker or "v2/en_speaker_6"
        if not voice_preset.startswith("v2/"):
            voice_preset = f"v2/{voice_preset}"

        inputs = self._processor(
            text=request.prompt,
            voice_preset=voice_preset,
            return_tensors="pt",
        ).to(self._device)

        # Report stage-level progress for Bark's 3-stage pipeline
        if on_progress:
            on_progress(0, _BARK_STAGES)

        with torch.no_grad():
            # Bark's generate() runs all 3 stages internally.
            # We report semantic stage start (1/3), then get full output.
            if on_progress:
                on_progress(1, _BARK_STAGES)
            output = self._model.generate(**inputs)
            if on_progress:
                on_progress(_BARK_STAGES, _BARK_STAGES)

        # Bark output: (batch, samples)
        audio = output[0].cpu().numpy()
        if audio.ndim > 1:
            audio = audio[0]

        return audio.astype(np.float32)

    def generate(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> tuple[np.ndarray, int]:
        model_info = get_model(self.model_id)

        try:
            audio = self._run_generate(request, on_progress)
        except RuntimeError as e:
            if "MPS" in str(e) and self._device != "cpu":
                logger.warning(f"MPS error during generation, falling back to CPU: {e}")
                self._model = self._model.to("cpu")
                self._device = "cpu"
                audio = self._run_generate(request, on_progress)
            else:
                raise

        return audio, model_info.sample_rate

    def warm_up(self, device: str) -> None:
        """Run a short inference to warm up JIT/shader caches.

        Routes through generate() so MPS fallback triggers here
        rather than on the user's first real generation.
        """
        logger.info(f"Warming up Bark on {device}")
        warmup_req = GenerateRequest(
            model_id=self.model_id,
            prompt="Hi",
        )
        with torch.no_grad():
            self.generate(warmup_req)

    def unload(self) -> None:
        del self._model
        del self._processor
        self._model = None
        self._processor = None
