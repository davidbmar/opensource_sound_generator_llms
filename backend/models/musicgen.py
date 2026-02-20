"""MusicGen generator using transformers."""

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


class _ProgressLogitsProcessor:
    """Logits processor that reports token generation progress via callback."""

    def __init__(self, total_tokens: int, callback: GenerationProgressCallback):
        self._total = total_tokens
        self._callback = callback
        self._step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self._step += 1
        self._callback(self._step, self._total)
        return scores


class MusicGenGenerator(BaseGenerator):
    """Generator for MusicGen Small and Medium (facebook/musicgen-*).

    Note: MusicGen has MPS compatibility issues (output channels > 65536).
    Falls back to CPU for generation if MPS fails.
    """

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._model = None
        self._processor = None
        self._device = None

    def load(self, device: str, progress_callback: ProgressCallback | None = None) -> None:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        model_info = get_model(self.model_id)
        logger.info(f"Loading MusicGen from {model_info.hf_repo}")

        local_path = download_with_progress(model_info.hf_repo, callback=progress_callback, size_gb=model_info.size_gb)

        if progress_callback:
            progress_callback(PHASE_LOADING, 0, "Loading into memory...")

        self._processor = AutoProcessor.from_pretrained(local_path, local_files_only=True)
        self._model = MusicgenForConditionalGeneration.from_pretrained(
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
        inputs = self._processor(
            text=[request.prompt],
            padding=True,
            return_tensors="pt",
        ).to(self._device)

        # MusicGen uses max_new_tokens to control duration
        # sample_rate=32000, so tokens = duration * 50 (codec frame rate)
        max_new_tokens = int(request.duration * 50)

        generate_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            guidance_scale=request.guidance_scale,
        )

        if on_progress:
            generate_kwargs["logits_processor"] = [
                _ProgressLogitsProcessor(max_new_tokens, on_progress)
            ]

        with torch.no_grad():
            audio_values = self._model.generate(**generate_kwargs)

        # Shape: (batch, channels, samples)
        audio = audio_values[0, 0].cpu().numpy()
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
        logger.info(f"Warming up MusicGen on {device}")
        warmup_req = GenerateRequest(
            model_id=self.model_id,
            prompt="test",
            duration=0.5,
        )
        with torch.no_grad():
            self.generate(warmup_req)

    def unload(self) -> None:
        del self._model
        del self._processor
        self._model = None
        self._processor = None
