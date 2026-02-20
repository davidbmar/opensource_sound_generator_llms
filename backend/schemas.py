"""Pydantic request/response models for the API."""

from pydantic import BaseModel, Field
from typing import Optional


class ModelInfo(BaseModel):
    """Model metadata returned by /api/models."""

    id: str
    name: str
    category: str  # "sound_fx", "music", "speech"
    library: str  # "diffusers" or "transformers"
    hf_repo: str
    size_gb: float
    sample_rate: int
    is_loaded: bool = False
    description: str = ""


class ModelStatus(BaseModel):
    """Response for /api/models/{id}/status."""

    id: str
    is_loaded: bool
    device: Optional[str] = None


class GenerateRequest(BaseModel):
    """Request body for POST /api/generate."""

    model_id: str
    prompt: str
    duration: float = Field(default=5.0, ge=0.5, le=30.0)
    guidance_scale: float = Field(default=3.5, ge=1.0, le=15.0)
    num_inference_steps: int = Field(default=20, ge=1, le=100)
    negative_prompt: Optional[str] = None
    # Speech-specific
    speaker: Optional[str] = None  # Bark speaker preset
    voice_description: Optional[str] = None  # Parler-TTS voice description


class GenerateResponse(BaseModel):
    """Metadata returned alongside audio (in JSON mode)."""

    model_id: str
    prompt: str
    duration_seconds: float
    sample_rate: int
    generation_time_seconds: float


class SystemInfo(BaseModel):
    """Response for /api/system/info."""

    platform: str
    platform_version: str
    machine: str
    python_version: str
    torch_version: str
    device: dict
    memory: dict


class ErrorResponse(BaseModel):
    """Standard error response."""

    detail: str
