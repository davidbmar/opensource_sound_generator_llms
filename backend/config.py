"""Application configuration via environment variables."""

import os
import torch


def get_device() -> str:
    """Detect best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Server
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# Device
DEVICE = os.getenv("DEVICE", get_device())
DTYPE = torch.float32  # float16 unreliable on MPS

# HuggingFace
HF_TOKEN = os.getenv("HF_TOKEN", None)

# Generation defaults
DEFAULT_DURATION = 5.0  # seconds
MAX_DURATION = 30.0
DEFAULT_GUIDANCE_SCALE = 3.5
DEFAULT_NUM_INFERENCE_STEPS = 20
