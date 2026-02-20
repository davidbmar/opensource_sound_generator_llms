"""Hardware detection for GPU/MPS/CPU info."""

import platform
import torch


def get_system_info() -> dict:
    """Return system hardware info for /api/system/info."""
    info = {
        "platform": platform.system(),
        "platform_version": platform.version(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": _detect_device(),
        "memory": _detect_memory(),
    }
    return info


def _detect_device() -> dict:
    """Detect available compute device."""
    if torch.cuda.is_available():
        return {
            "type": "cuda",
            "name": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1),
        }
    if torch.backends.mps.is_available():
        return {
            "type": "mps",
            "name": "Apple Silicon (MPS)",
            "vram_gb": None,  # MPS shares unified memory
        }
    return {
        "type": "cpu",
        "name": platform.processor() or "Unknown CPU",
        "vram_gb": None,
    }


def _detect_memory() -> dict:
    """Detect system memory."""
    try:
        import psutil

        mem = psutil.virtual_memory()
        return {
            "total_gb": round(mem.total / 1e9, 1),
            "available_gb": round(mem.available / 1e9, 1),
        }
    except ImportError:
        return {"total_gb": None, "available_gb": None}
