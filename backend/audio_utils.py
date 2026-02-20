"""Audio encoding utilities — numpy arrays to WAV/MP3 bytes."""

import io
import numpy as np
import soundfile as sf


def numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert a numpy audio array to WAV bytes.

    Args:
        audio: Float32 array in [-1, 1]. Shape (samples,) or (samples, channels).
        sample_rate: Sample rate in Hz.

    Returns:
        WAV file bytes.
    """
    # Ensure float32
    audio = audio.astype(np.float32)

    # Clip to [-1, 1]
    audio = np.clip(audio, -1.0, 1.0)

    # Write to WAV in memory
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return buffer.read()


def get_audio_duration(audio: np.ndarray, sample_rate: int) -> float:
    """Get duration of audio in seconds."""
    if audio.ndim == 1:
        return len(audio) / sample_rate
    return audio.shape[0] / sample_rate
