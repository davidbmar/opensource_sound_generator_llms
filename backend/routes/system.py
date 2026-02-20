"""System info endpoint."""

from fastapi import APIRouter
from backend.hardware import get_system_info

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/info")
def system_info():
    """Return system hardware info (GPU, memory, platform)."""
    return get_system_info()
