"""Tests for audio encoding utilities."""

import io
import numpy as np
import soundfile as sf

from backend.audio_utils import numpy_to_wav_bytes, get_audio_duration


def test_mono_to_wav():
    """Convert mono audio to WAV bytes."""
    sr = 16000
    duration = 1.0
    audio = np.random.randn(int(sr * duration)).astype(np.float32) * 0.5

    wav_bytes = numpy_to_wav_bytes(audio, sr)

    assert len(wav_bytes) > 0
    assert wav_bytes[:4] == b"RIFF"  # WAV header

    # Read back and verify
    data, read_sr = sf.read(io.BytesIO(wav_bytes))
    assert read_sr == sr
    assert len(data) == int(sr * duration)


def test_stereo_to_wav():
    """Convert stereo audio to WAV bytes."""
    sr = 44100
    duration = 0.5
    audio = np.random.randn(int(sr * duration), 2).astype(np.float32) * 0.5

    wav_bytes = numpy_to_wav_bytes(audio, sr)
    data, read_sr = sf.read(io.BytesIO(wav_bytes))
    assert read_sr == sr
    assert data.ndim == 2
    assert data.shape[1] == 2


def test_clipping():
    """Audio outside [-1, 1] should be clipped."""
    sr = 16000
    audio = np.array([2.0, -2.0, 0.5], dtype=np.float32)

    wav_bytes = numpy_to_wav_bytes(audio, sr)
    data, _ = sf.read(io.BytesIO(wav_bytes))

    # PCM_16 clips to [-1, 1] range
    assert np.max(np.abs(data)) <= 1.0


def test_get_duration_mono():
    sr = 16000
    audio = np.zeros(16000 * 3)  # 3 seconds
    assert get_audio_duration(audio, sr) == 3.0


def test_get_duration_stereo():
    sr = 44100
    audio = np.zeros((44100 * 2, 2))  # 2 seconds stereo
    assert get_audio_duration(audio, sr) == 2.0


def test_empty_audio():
    """Empty audio should produce valid WAV."""
    sr = 16000
    audio = np.array([], dtype=np.float32)
    wav_bytes = numpy_to_wav_bytes(audio, sr)
    assert wav_bytes[:4] == b"RIFF"
