"""Tests for model warm-up functionality."""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from backend.models.manager import ModelManager, PHASE_WARMING
from backend.models.base import BaseGenerator
from backend.schemas import GenerateRequest


class FakeGenerator(BaseGenerator):
    """Minimal generator for testing warm-up."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.warm_up_called = False
        self.warm_up_device = None

    def load(self, device, progress_callback=None):
        pass

    def generate(self, request, on_progress=None):
        return np.zeros(16000, dtype=np.float32), 16000

    def unload(self):
        pass

    def warm_up(self, device):
        self.warm_up_called = True
        self.warm_up_device = device


class FailingWarmUpGenerator(BaseGenerator):
    """Generator whose warm-up fails."""

    def __init__(self, model_id: str):
        self.model_id = model_id

    def load(self, device, progress_callback=None):
        pass

    def generate(self, request, on_progress=None):
        return np.zeros(16000, dtype=np.float32), 16000

    def unload(self):
        pass

    def warm_up(self, device):
        raise RuntimeError("Warm-up failed")


@pytest.mark.asyncio
async def test_warm_up_called_during_load():
    """Warm-up should be called after model load."""
    gen = FakeGenerator("audioldm-s-full-v2")

    with patch("backend.models.manager._create_generator", return_value=gen):
        manager = ModelManager()
        await manager.load("audioldm-s-full-v2")

    assert gen.warm_up_called
    assert gen.warm_up_device is not None


@pytest.mark.asyncio
async def test_warm_up_phase_in_sse_stream():
    """Load-with-progress should include a 'warming' phase."""
    gen = FakeGenerator("audioldm-s-full-v2")

    with patch("backend.models.manager._create_generator", return_value=gen):
        manager = ModelManager()
        phases = []
        async for phase, progress, detail in manager.load_with_progress("audioldm-s-full-v2"):
            phases.append(phase)

    assert PHASE_WARMING in phases
    assert gen.warm_up_called


@pytest.mark.asyncio
async def test_warm_up_failure_non_fatal():
    """Warm-up failure should not prevent model from loading."""
    gen = FailingWarmUpGenerator("audioldm-s-full-v2")

    with patch("backend.models.manager._create_generator", return_value=gen):
        manager = ModelManager()
        await manager.load("audioldm-s-full-v2")

    # Model should still be loaded despite warm-up failure
    assert manager.is_loaded("audioldm-s-full-v2")


@pytest.mark.asyncio
async def test_warm_up_failure_non_fatal_sse():
    """Warm-up failure in SSE stream should not block model loading."""
    gen = FailingWarmUpGenerator("audioldm-s-full-v2")

    with patch("backend.models.manager._create_generator", return_value=gen):
        manager = ModelManager()
        events = []
        async for phase, progress, detail in manager.load_with_progress("audioldm-s-full-v2"):
            events.append((phase, progress, detail))

    phases = [e[0] for e in events]
    assert PHASE_WARMING in phases
    assert "ready" in phases  # Should still reach ready

    # Warm-up skipped detail should be present
    warming_events = [(p, pr, d) for p, pr, d in events if p == PHASE_WARMING]
    assert any("skipped" in d.lower() or "warm-up" in d.lower() for _, _, d in warming_events)
