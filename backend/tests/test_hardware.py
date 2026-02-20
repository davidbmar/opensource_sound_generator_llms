"""Tests for hardware detection."""

from backend.hardware import get_system_info


def test_system_info_structure():
    """System info should have all expected keys."""
    info = get_system_info()
    assert "platform" in info
    assert "python_version" in info
    assert "torch_version" in info
    assert "device" in info
    assert "memory" in info


def test_device_info():
    """Device info should have type field."""
    info = get_system_info()
    device = info["device"]
    assert "type" in device
    assert device["type"] in ("cuda", "mps", "cpu")
    assert "name" in device


def test_memory_info():
    """Memory info should be populated."""
    info = get_system_info()
    mem = info["memory"]
    assert "total_gb" in mem
    # psutil should be installed, so values should be numbers
    assert isinstance(mem["total_gb"], (int, float))
    assert mem["total_gb"] > 0
