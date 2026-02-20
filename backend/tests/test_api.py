"""Tests for API endpoints (no model loading — tests run without GPU)."""

import pytest
from httpx import AsyncClient, ASGITransport
from backend.main import app


@pytest.fixture
def client():
    """Create test client."""
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_health(client):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_system_info(client):
    resp = await client.get("/api/system/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "platform" in data
    assert "torch_version" in data
    assert "device" in data
    assert data["device"]["type"] in ("cuda", "mps", "cpu")


@pytest.mark.asyncio
async def test_list_models(client):
    resp = await client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    assert len(models) == 9
    # All should be unloaded initially
    for m in models:
        assert m["is_loaded"] is False


@pytest.mark.asyncio
async def test_list_models_filter_category(client):
    resp = await client.get("/api/models?category=music")
    assert resp.status_code == 200
    models = resp.json()
    assert len(models) == 3
    assert all(m["category"] == "music" for m in models)


@pytest.mark.asyncio
async def test_list_models_filter_sound_fx(client):
    resp = await client.get("/api/models?category=sound_fx")
    assert resp.status_code == 200
    assert len(resp.json()) == 3


@pytest.mark.asyncio
async def test_list_models_filter_speech(client):
    resp = await client.get("/api/models?category=speech")
    assert resp.status_code == 200
    assert len(resp.json()) == 3


@pytest.mark.asyncio
async def test_model_status_not_loaded(client):
    resp = await client.get("/api/models/audioldm-s-full-v2/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "audioldm-s-full-v2"
    assert data["is_loaded"] is False


@pytest.mark.asyncio
async def test_model_status_not_found(client):
    resp = await client.get("/api/models/nonexistent/status")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_generate_without_loaded_model(client):
    resp = await client.post("/api/generate", json={
        "model_id": "audioldm-s-full-v2",
        "prompt": "dog barking",
    })
    assert resp.status_code == 400
    assert "not loaded" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_generate_invalid_duration(client):
    resp = await client.post("/api/generate", json={
        "model_id": "audioldm-s-full-v2",
        "prompt": "test",
        "duration": 100.0,  # exceeds max 30s
    })
    assert resp.status_code == 422  # validation error


@pytest.mark.asyncio
async def test_model_load_not_found(client):
    resp = await client.post("/api/models/nonexistent/load")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_model_unload_not_found(client):
    resp = await client.post("/api/models/nonexistent/unload")
    assert resp.status_code == 404
