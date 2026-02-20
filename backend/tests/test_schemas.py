"""Tests for Pydantic schemas and validation."""

import pytest
from pydantic import ValidationError
from backend.schemas import GenerateRequest, ModelInfo


def test_generate_request_defaults():
    """GenerateRequest should have sensible defaults."""
    req = GenerateRequest(model_id="test", prompt="hello")
    assert req.duration == 5.0
    assert req.guidance_scale == 3.5
    assert req.num_inference_steps == 20
    assert req.negative_prompt is None
    assert req.speaker is None
    assert req.voice_description is None


def test_generate_request_custom_params():
    req = GenerateRequest(
        model_id="musicgen-small",
        prompt="jazz piano",
        duration=10.0,
        guidance_scale=5.0,
        num_inference_steps=50,
    )
    assert req.duration == 10.0
    assert req.guidance_scale == 5.0


def test_generate_request_duration_too_long():
    with pytest.raises(ValidationError):
        GenerateRequest(model_id="test", prompt="hello", duration=31.0)


def test_generate_request_duration_too_short():
    with pytest.raises(ValidationError):
        GenerateRequest(model_id="test", prompt="hello", duration=0.1)


def test_generate_request_guidance_scale_bounds():
    with pytest.raises(ValidationError):
        GenerateRequest(model_id="test", prompt="hello", guidance_scale=0.5)
    with pytest.raises(ValidationError):
        GenerateRequest(model_id="test", prompt="hello", guidance_scale=20.0)


def test_model_info_defaults():
    info = ModelInfo(
        id="test",
        name="Test Model",
        category="music",
        library="transformers",
        hf_repo="org/test",
        size_gb=1.0,
        sample_rate=16000,
    )
    assert info.is_loaded is False
    assert info.description == ""
