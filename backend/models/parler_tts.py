"""Parler-TTS generator -- describe the voice you want in natural language."""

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

DEFAULT_VOICE_DESCRIPTION = (
    "A clear female voice with a moderate pace, warm tone, "
    "and natural conversational style. The recording is clean "
    "with minimal background noise."
)

# Estimated tokens per word for Parler-TTS output
_TOKENS_PER_WORD_ESTIMATE = 50


class _ProgressLogitsProcessor:
    """Logits processor that reports token generation progress via callback."""

    def __init__(self, estimated_tokens: int, callback: GenerationProgressCallback):
        self._estimated = estimated_tokens
        self._callback = callback
        self._step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self._step += 1
        self._callback(self._step, self._estimated)
        return scores


class ParlerTTSGenerator(BaseGenerator):
    """Generator for Parler-TTS Mini (parler-tts/parler-tts-mini-v1)."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._model = None
        self._tokenizer = None
        self._device = None

    def load(self, device: str, progress_callback: ProgressCallback | None = None) -> None:
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        model_info = get_model(self.model_id)
        logger.info(f"Loading Parler-TTS from {model_info.hf_repo}")

        local_path = download_with_progress(model_info.hf_repo, callback=progress_callback, size_gb=model_info.size_gb)

        if progress_callback:
            progress_callback(PHASE_LOADING, 0, "Loading into memory...")

        self._model = ParlerTTSForConditionalGeneration.from_pretrained(
            local_path,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)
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
        voice_description = request.voice_description or DEFAULT_VOICE_DESCRIPTION

        description_tokens = self._tokenizer(
            voice_description, return_tensors="pt"
        ).to(self._device)

        prompt_tokens = self._tokenizer(
            request.prompt, return_tensors="pt"
        ).to(self._device)

        generate_kwargs = dict(
            input_ids=description_tokens.input_ids,
            attention_mask=description_tokens.attention_mask,
            prompt_input_ids=prompt_tokens.input_ids,
            prompt_attention_mask=prompt_tokens.attention_mask,
        )

        if on_progress:
            word_count = max(len(request.prompt.split()), 1)
            estimated_tokens = word_count * _TOKENS_PER_WORD_ESTIMATE
            generate_kwargs["logits_processor"] = [
                _ProgressLogitsProcessor(estimated_tokens, on_progress)
            ]

        with torch.no_grad():
            output = self._model.generate(**generate_kwargs)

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
                logger.warning(f"MPS error, falling back to CPU: {e}")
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
        logger.info(f"Warming up Parler-TTS on {device}")
        warmup_req = GenerateRequest(
            model_id=self.model_id,
            prompt="Hi",
        )
        with torch.no_grad():
            self.generate(warmup_req)

    def unload(self) -> None:
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
