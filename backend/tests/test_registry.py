"""Tests for model registry."""

from backend.models.registry import get_all_models, get_model, get_models_by_category, MODELS


def test_all_models_count():
    """Should have exactly 9 models registered."""
    assert len(get_all_models()) == 9


def test_all_model_ids_unique():
    """Model IDs should be unique."""
    ids = [m.id for m in get_all_models()]
    assert len(ids) == len(set(ids))


def test_get_model_by_id():
    """Should retrieve a model by its ID."""
    model = get_model("audioldm-s-full-v2")
    assert model is not None
    assert model.name == "AudioLDM"
    assert model.category == "sound_fx"
    assert model.sample_rate == 16000


def test_get_model_not_found():
    """Should return None for unknown model ID."""
    assert get_model("nonexistent-model") is None


def test_categories():
    """All models should belong to one of the three categories."""
    valid_categories = {"sound_fx", "music", "speech"}
    for model in get_all_models():
        assert model.category in valid_categories, f"{model.id} has invalid category: {model.category}"


def test_sound_fx_models():
    """Should have 3 sound FX models."""
    models = get_models_by_category("sound_fx")
    assert len(models) == 3
    ids = {m.id for m in models}
    assert "audioldm-s-full-v2" in ids
    assert "audioldm2" in ids
    assert "audioldm2-large" in ids


def test_music_models():
    """Should have 3 music models."""
    models = get_models_by_category("music")
    assert len(models) == 3
    ids = {m.id for m in models}
    assert "musicgen-small" in ids
    assert "musicgen-medium" in ids
    assert "stable-audio-open" in ids


def test_speech_models():
    """Should have 3 speech models."""
    models = get_models_by_category("speech")
    assert len(models) == 3
    ids = {m.id for m in models}
    assert "bark" in ids
    assert "bark-small" in ids
    assert "parler-tts-mini" in ids


def test_all_models_have_descriptions():
    """Every model should have a non-empty description."""
    for model in get_all_models():
        assert model.description, f"{model.id} has no description"


def test_all_models_have_hf_repos():
    """Every model should have a HuggingFace repo."""
    for model in get_all_models():
        assert "/" in model.hf_repo, f"{model.id} has invalid hf_repo: {model.hf_repo}"


def test_sample_rates_valid():
    """All sample rates should be standard audio rates."""
    valid_rates = {16000, 22050, 24000, 32000, 44100, 48000}
    for model in get_all_models():
        assert model.sample_rate in valid_rates, f"{model.id} has unusual sample rate: {model.sample_rate}"


def test_model_sizes_positive():
    """All models should have a positive size."""
    for model in get_all_models():
        assert model.size_gb > 0, f"{model.id} has invalid size: {model.size_gb}"
