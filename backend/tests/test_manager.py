"""Tests for ModelManager (unit tests, no actual model loading)."""

import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch
import numpy as np

from backend.models.manager import ModelManager
from backend.schemas import GenerateRequest


@pytest.fixture
def manager():
    return ModelManager()


def test_initial_state(manager):
    """Manager should start with no model loaded."""
    assert manager.current_model_id is None
    assert not manager.is_loaded("audioldm-s-full-v2")


@pytest.mark.asyncio
async def test_unload_when_empty(manager):
    """Unloading when nothing is loaded should be a no-op."""
    await manager.unload()
    assert manager.current_model_id is None


@pytest.mark.asyncio
async def test_generate_without_model(manager):
    """Generating without a loaded model should raise."""
    request = GenerateRequest(model_id="audioldm-s-full-v2", prompt="test")
    with pytest.raises(RuntimeError, match="No model is loaded"):
        await manager.generate(request)


@pytest.mark.asyncio
async def test_load_sets_current_model(manager):
    """Loading a model should set current_model_id."""
    mock_generator = MagicMock()
    mock_generator.load = MagicMock()
    mock_generator.unload = MagicMock()

    with patch("backend.models.manager._create_generator", return_value=mock_generator):
        await manager.load("audioldm-s-full-v2")

    assert manager.current_model_id == "audioldm-s-full-v2"
    assert manager.is_loaded("audioldm-s-full-v2")
    mock_generator.load.assert_called_once()


@pytest.mark.asyncio
async def test_load_unloads_previous(manager):
    """Loading a new model should unload the previous one."""
    mock_gen1 = MagicMock()
    mock_gen1.load = MagicMock()
    mock_gen1.unload = MagicMock()

    mock_gen2 = MagicMock()
    mock_gen2.load = MagicMock()
    mock_gen2.unload = MagicMock()

    generators = iter([mock_gen1, mock_gen2])

    with patch("backend.models.manager._create_generator", side_effect=lambda _: next(generators)):
        await manager.load("audioldm-s-full-v2")
        assert manager.is_loaded("audioldm-s-full-v2")

        await manager.load("musicgen-small")
        assert manager.is_loaded("musicgen-small")
        assert not manager.is_loaded("audioldm-s-full-v2")

    mock_gen1.unload.assert_called_once()


@pytest.mark.asyncio
async def test_load_same_model_twice(manager):
    """Loading the same model again should be a no-op."""
    mock_gen = MagicMock()
    mock_gen.load = MagicMock()

    with patch("backend.models.manager._create_generator", return_value=mock_gen):
        await manager.load("audioldm-s-full-v2")
        await manager.load("audioldm-s-full-v2")  # same model

    # Should only load once
    mock_gen.load.assert_called_once()


@pytest.mark.asyncio
async def test_generate_wrong_model(manager):
    """Generating with a model ID that doesn't match the loaded model should raise."""
    mock_gen = MagicMock()
    mock_gen.load = MagicMock()
    mock_gen.generate = MagicMock(return_value=(np.zeros(16000), 16000))

    with patch("backend.models.manager._create_generator", return_value=mock_gen):
        await manager.load("audioldm-s-full-v2")

    request = GenerateRequest(model_id="musicgen-small", prompt="test")
    with pytest.raises(RuntimeError, match="not loaded"):
        await manager.generate(request)


@pytest.mark.asyncio
async def test_load_unknown_model(manager):
    """Loading an unknown model should raise ValueError."""
    with pytest.raises(ValueError, match="Unknown model"):
        await manager.load("totally-fake-model")
