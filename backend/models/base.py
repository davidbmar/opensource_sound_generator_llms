"""Abstract base class for all audio generators."""

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from backend.schemas import GenerateRequest

# Type alias for progress callbacks: (phase, progress_pct, detail_message)
ProgressCallback = Callable[[str, float, str], None]

# Type alias for generation progress callbacks: (step, total_steps)
GenerationProgressCallback = Callable[[int, int], None]


class BaseGenerator(ABC):
    """Base class that all model generators must implement."""

    model_id: str

    @abstractmethod
    def load(self, device: str, progress_callback: ProgressCallback | None = None) -> None:
        """Load model weights into memory on the given device."""
        ...

    @abstractmethod
    def generate(
        self,
        request: GenerateRequest,
        on_progress: GenerationProgressCallback | None = None,
    ) -> tuple[np.ndarray, int]:
        """Generate audio from a prompt.

        Args:
            request: Generation parameters.
            on_progress: Optional callback called with (step, total_steps)
                during generation to report progress.

        Returns:
            Tuple of (audio_samples as numpy array, sample_rate)
            Audio should be float32 in [-1, 1] range.
        """
        ...

    @abstractmethod
    def unload(self) -> None:
        """Free model from memory."""
        ...

    def warm_up(self, device: str) -> None:
        """Run a minimal generation to warm up JIT/shader caches.

        Override in subclasses for model-specific warm-up. Default is a no-op.
        """
        pass
