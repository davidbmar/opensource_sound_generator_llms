"""AudioLDM and AudioLDM2 generators using diffusers."""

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


def _is_silent(audio: np.ndarray, threshold: float = 1e-6) -> bool:
    """Check if audio is essentially silent (all zeros or near-zero)."""
    return np.max(np.abs(audio)) < threshold


class AudioLDMGenerator(BaseGenerator):
    """Generator for AudioLDM (cvssp/audioldm-s-full-v2)."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._pipe = None
        self._device = None

    def load(self, device: str, progress_callback: ProgressCallback | None = None) -> None:
        from diffusers import AudioLDMPipeline

        model_info = get_model(self.model_id)
        logger.info(f"Loading AudioLDM from {model_info.hf_repo}")

        # Pre-download with progress
        local_path = download_with_progress(model_info.hf_repo, callback=progress_callback, size_gb=model_info.size_gb)

        if progress_callback:
            progress_callback(PHASE_LOADING, 0, "Loading into memory...")

        self._pipe = AudioLDMPipeline.from_pretrained(
            local_path,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        self._device = device

        if progress_callback:
            progress_callback(PHASE_MOVING, 0, f"Moving to {device}...")

        # MPS may produce silent output with diffusers; try MPS first, fall back to CPU
        try:
            self._pipe = self._pipe.to(device)
        except Exception as e:
            logger.warning(f"Failed to move to {device}, falling back to CPU: {e}")
            self._pipe = self._pipe.to("cpu")
            self._device = "cpu"

    def _run_pipeline(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> np.ndarray:
        kwargs = dict(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt or "low quality, noise, distortion",
            audio_length_in_s=request.duration,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
        )

        if on_progress:
            total_steps = request.num_inference_steps

            def step_callback(step, timestep, latents):
                on_progress(step + 1, total_steps)

            kwargs["callback"] = step_callback
            kwargs["callback_steps"] = 1

        result = self._pipe(**kwargs)
        audio = result.audios[0]
        if audio.ndim > 1:
            audio = audio[0]
        return audio.astype(np.float32)

    def _fallback_to_cpu(self) -> None:
        logger.warning("MPS issue detected, falling back to CPU")
        self._pipe = self._pipe.to("cpu")
        self._device = "cpu"

    def generate(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> tuple[np.ndarray, int]:
        model_info = get_model(self.model_id)

        try:
            audio = self._run_pipeline(request, on_progress)
        except RuntimeError as e:
            if "MPS" in str(e) and self._device != "cpu":
                self._fallback_to_cpu()
                audio = self._run_pipeline(request, on_progress)
            else:
                raise

        # MPS sometimes silently produces zeros; retry on CPU
        if _is_silent(audio) and self._device != "cpu":
            self._fallback_to_cpu()
            audio = self._run_pipeline(request, on_progress)

        return audio, model_info.sample_rate

    def warm_up(self, device: str) -> None:
        """Run a short inference to warm up JIT/shader caches.

        Routes through generate() so MPS fallback triggers here
        rather than on the user's first real generation.
        """
        logger.info(f"Warming up AudioLDM on {device}")
        warmup_req = GenerateRequest(
            model_id=self.model_id,
            prompt="test",
            duration=0.5,
            num_inference_steps=2,
        )
        with torch.no_grad():
            self.generate(warmup_req)

    def unload(self) -> None:
        del self._pipe
        self._pipe = None


class AudioLDM2Generator(BaseGenerator):
    """Generator for AudioLDM2 and AudioLDM2-Large."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._pipe = None
        self._device = None

    def load(self, device: str, progress_callback: ProgressCallback | None = None) -> None:
        from diffusers import AudioLDM2Pipeline

        model_info = get_model(self.model_id)
        logger.info(f"Loading AudioLDM2 from {model_info.hf_repo}")

        local_path = download_with_progress(model_info.hf_repo, callback=progress_callback, size_gb=model_info.size_gb)

        if progress_callback:
            progress_callback(PHASE_LOADING, 0, "Loading into memory...")

        self._pipe = AudioLDM2Pipeline.from_pretrained(
            local_path,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        self._device = device

        if progress_callback:
            progress_callback(PHASE_MOVING, 0, f"Moving to {device}...")

        try:
            self._pipe = self._pipe.to(device)
        except Exception as e:
            logger.warning(f"Failed to move to {device}, falling back to CPU: {e}")
            self._pipe = self._pipe.to("cpu")
            self._device = "cpu"

    def _run_pipeline(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> np.ndarray:
        kwargs = dict(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt or "low quality, noise",
            audio_length_in_s=request.duration,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
        )

        if on_progress:
            total_steps = request.num_inference_steps

            def step_callback(step, timestep, latents):
                on_progress(step + 1, total_steps)

            kwargs["callback"] = step_callback
            kwargs["callback_steps"] = 1

        result = self._pipe(**kwargs)
        audio = result.audios[0]
        if audio.ndim > 1:
            audio = audio[0]
        return audio.astype(np.float32)

    def _fallback_to_cpu(self) -> None:
        logger.warning("MPS issue detected, falling back to CPU")
        self._pipe = self._pipe.to("cpu")
        self._device = "cpu"

    def generate(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> tuple[np.ndarray, int]:
        model_info = get_model(self.model_id)

        try:
            audio = self._run_pipeline(request, on_progress)
        except RuntimeError as e:
            if "MPS" in str(e) and self._device != "cpu":
                self._fallback_to_cpu()
                audio = self._run_pipeline(request, on_progress)
            else:
                raise

        if _is_silent(audio) and self._device != "cpu":
            self._fallback_to_cpu()
            audio = self._run_pipeline(request, on_progress)

        return audio, model_info.sample_rate

    def warm_up(self, device: str) -> None:
        """Run a short inference to warm up JIT/shader caches.

        Routes through generate() so MPS fallback triggers here
        rather than on the user's first real generation.
        """
        logger.info(f"Warming up AudioLDM2 on {device}")
        warmup_req = GenerateRequest(
            model_id=self.model_id,
            prompt="test",
            duration=0.5,
            num_inference_steps=2,
        )
        with torch.no_grad():
            self.generate(warmup_req)

    def unload(self) -> None:
        del self._pipe
        self._pipe = None
