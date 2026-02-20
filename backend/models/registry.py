"""Model catalog — all 9 supported audio generation models."""

from backend.schemas import ModelInfo

MODELS: dict[str, ModelInfo] = {
    "audioldm-s-full-v2": ModelInfo(
        id="audioldm-s-full-v2",
        name="AudioLDM",
        category="sound_fx",
        library="diffusers",
        hf_repo="cvssp/audioldm-s-full-v2",
        size_gb=0.8,
        sample_rate=16000,
        description="Lightweight sound effects generator. Fast inference, good for environmental sounds, foley, and simple audio textures.",
    ),
    "audioldm2": ModelInfo(
        id="audioldm2",
        name="AudioLDM 2",
        category="sound_fx",
        library="diffusers",
        hf_repo="cvssp/audioldm2",
        size_gb=3.5,
        sample_rate=16000,
        description="Improved sound effects model with better audio quality and prompt following. Uses language model conditioning.",
    ),
    "audioldm2-large": ModelInfo(
        id="audioldm2-large",
        name="AudioLDM 2 Large",
        category="sound_fx",
        library="diffusers",
        hf_repo="cvssp/audioldm2-large",
        size_gb=7.0,
        sample_rate=16000,
        description="Largest AudioLDM variant. Best sound quality but requires more memory and slower inference.",
    ),
    "musicgen-small": ModelInfo(
        id="musicgen-small",
        name="MusicGen Small",
        category="music",
        library="transformers",
        hf_repo="facebook/musicgen-small",
        size_gb=2.0,
        sample_rate=32000,
        description="Meta's music generation model (300M params). Generates mono music from text prompts with good quality.",
    ),
    "musicgen-medium": ModelInfo(
        id="musicgen-medium",
        name="MusicGen Medium",
        category="music",
        library="transformers",
        hf_repo="facebook/musicgen-medium",
        size_gb=4.0,
        sample_rate=32000,
        description="Larger MusicGen (1.5B params). Better music quality, more complex compositions, higher fidelity.",
    ),
    "stable-audio-open": ModelInfo(
        id="stable-audio-open",
        name="Stable Audio Open",
        category="music",
        library="diffusers",
        hf_repo="stabilityai/stable-audio-open-1.0",
        size_gb=2.7,
        sample_rate=44100,
        description="Stability AI's open music/sound model. 44.1kHz stereo output. Requires HF token with license acceptance.",
    ),
    "bark": ModelInfo(
        id="bark",
        name="Bark",
        category="speech",
        library="transformers",
        hf_repo="suno/bark",
        size_gb=5.0,
        sample_rate=24000,
        description="Suno's text-to-speech model. Supports multiple speakers, emotions, and non-speech sounds like laughter and music.",
    ),
    "bark-small": ModelInfo(
        id="bark-small",
        name="Bark Small",
        category="speech",
        library="transformers",
        hf_repo="suno/bark-small",
        size_gb=1.5,
        sample_rate=24000,
        description="Smaller Bark variant. Faster inference with slightly lower quality. Good for quick speech generation.",
    ),
    "parler-tts-mini": ModelInfo(
        id="parler-tts-mini",
        name="Parler-TTS Mini",
        category="speech",
        library="parler-tts",
        hf_repo="parler-tts/parler-tts-mini-v1",
        size_gb=1.0,
        sample_rate=44100,
        description="Describe the voice you want in natural language. 44.1kHz output. Control speaker style, pace, and tone via text.",
    ),
}


def get_all_models() -> list[ModelInfo]:
    """Return all models as a list."""
    return list(MODELS.values())


def get_model(model_id: str) -> ModelInfo | None:
    """Look up a model by ID."""
    return MODELS.get(model_id)


def get_models_by_category(category: str) -> list[ModelInfo]:
    """Filter models by category."""
    return [m for m in MODELS.values() if m.category == category]
