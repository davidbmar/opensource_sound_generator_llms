"""Tests for /api/generate-stream SSE endpoint and progress callbacks."""

import json
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
import numpy as np

from httpx import AsyncClient, ASGITransport
from backend.main import app
from backend.models.manager import ModelManager
from backend.schemas import GenerateRequest


@pytest.fixture
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_generate_stream_no_model_loaded(client):
    """Should return 400 when no model is loaded."""
    resp = await client.post("/api/generate-stream", json={
        "model_id": "audioldm-s-full-v2",
        "prompt": "dog barking",
    })
    assert resp.status_code == 400
    assert "not loaded" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_generate_stream_event_format():
    """Verify SSE events follow the expected format."""
    mock_gen = MagicMock()
    mock_gen.load = MagicMock()
    mock_gen.unload = MagicMock()
    mock_gen.warm_up = MagicMock()

    # Simulate a generator that calls on_progress twice then returns audio
    def mock_generate(request, on_progress=None):
        if on_progress:
            on_progress(1, 5)
            on_progress(2, 5)
        audio = np.random.randn(16000).astype(np.float32) * 0.1
        return audio, 16000

    mock_gen.generate = mock_generate

    with patch("backend.models.manager._create_generator", return_value=mock_gen):
        manager = ModelManager()
        await manager.load("audioldm-s-full-v2")

    # Collect events from generate_with_progress
    request = GenerateRequest(model_id="audioldm-s-full-v2", prompt="test")
    events = []
    async for event in manager.generate_with_progress(request):
        events.append(event)

    # Should have progress events, encoding, and complete
    phases = [e["phase"] for e in events]
    assert "generating" in phases
    assert "encoding" in phases
    assert "complete" in phases

    # Verify progress event structure
    gen_events = [e for e in events if e["phase"] == "generating"]
    for e in gen_events:
        assert "step" in e
        assert "total_steps" in e
        assert "progress" in e

    # Verify complete event structure
    complete = [e for e in events if e["phase"] == "complete"][0]
    assert "audio_id" in complete
    assert "duration" in complete
    assert "sample_rate" in complete
    assert "generation_time" in complete


@pytest.mark.asyncio
async def test_generate_stream_with_callback():
    """Verify progress callbacks fire during generation."""
    mock_gen = MagicMock()
    mock_gen.load = MagicMock()
    mock_gen.unload = MagicMock()
    mock_gen.warm_up = MagicMock()

    progress_calls = []

    def mock_generate(request, on_progress=None):
        if on_progress:
            for i in range(1, 11):
                on_progress(i, 10)
                progress_calls.append((i, 10))
        audio = np.zeros(16000, dtype=np.float32)
        return audio, 16000

    mock_gen.generate = mock_generate

    with patch("backend.models.manager._create_generator", return_value=mock_gen):
        manager = ModelManager()
        await manager.load("audioldm-s-full-v2")

    request = GenerateRequest(model_id="audioldm-s-full-v2", prompt="test sound")
    events = []
    async for event in manager.generate_with_progress(request):
        events.append(event)

    # All 10 progress callbacks should have been reported
    gen_events = [e for e in events if e["phase"] == "generating"]
    assert len(gen_events) == 10

    # Verify monotonic progress
    percentages = [e["progress"] for e in gen_events]
    assert percentages == sorted(percentages)
    assert percentages[-1] == 100.0


@pytest.mark.asyncio
async def test_generate_stream_error_handling():
    """Verify error is reported in SSE stream when generation fails."""
    mock_gen = MagicMock()
    mock_gen.load = MagicMock()
    mock_gen.unload = MagicMock()
    mock_gen.warm_up = MagicMock()
    mock_gen.generate = MagicMock(side_effect=RuntimeError("GPU OOM"))

    with patch("backend.models.manager._create_generator", return_value=mock_gen):
        manager = ModelManager()
        await manager.load("audioldm-s-full-v2")

    request = GenerateRequest(model_id="audioldm-s-full-v2", prompt="test")
    events = []
    async for event in manager.generate_with_progress(request):
        events.append(event)

    assert any(e["phase"] == "error" for e in events)
    error_event = [e for e in events if e["phase"] == "error"][0]
    assert "GPU OOM" in error_event["detail"]


@pytest.mark.asyncio
async def test_generate_stream_speech_model():
    """Verify speech models return complete audio via single WAV (same as all models)."""
    mock_gen = MagicMock()
    mock_gen.load = MagicMock()
    mock_gen.unload = MagicMock()
    mock_gen.warm_up = MagicMock()

    # Return 3 seconds of audio at 24kHz (bark sample rate)
    def mock_generate(request, on_progress=None):
        audio = np.random.randn(24000 * 3).astype(np.float32) * 0.1
        return audio, 24000

    mock_gen.generate = mock_generate

    with patch("backend.models.manager._create_generator", return_value=mock_gen):
        manager = ModelManager()
        await manager.load("bark")

    request = GenerateRequest(model_id="bark", prompt="Hello world")
    events = []
    async for event in manager.generate_with_progress(request):
        events.append(event)

    phases = [e["phase"] for e in events]
    assert "encoding" in phases
    assert "complete" in phases

    # No chunk events — speech uses same single-WAV path as all models
    assert "chunk" not in phases

    complete = [e for e in events if e["phase"] == "complete"][0]
    assert "audio_id" in complete
    assert complete["sample_rate"] == 24000
    assert complete["duration"] == pytest.approx(3.0, abs=0.1)
