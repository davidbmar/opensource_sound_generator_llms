"""Model listing, loading, and unloading endpoints."""

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.models.registry import get_all_models, get_model, MODELS
from backend.schemas import ModelInfo, ModelStatus

router = APIRouter(prefix="/api/models", tags=["models"])

# Will be set by main.py after ModelManager is created
manager = None


def set_manager(m):
    """Inject the ModelManager instance."""
    global manager
    manager = m


@router.get("", response_model=list[ModelInfo])
def list_models(category: str | None = None):
    """List all available models, optionally filtered by category."""
    models = get_all_models()
    if category:
        models = [m for m in models if m.category == category]

    # Annotate with load status
    if manager:
        for m in models:
            m.is_loaded = manager.is_loaded(m.id)
    return models


@router.get("/{model_id}/status", response_model=ModelStatus)
def model_status(model_id: str):
    """Check if a specific model is loaded."""
    model = get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    loaded = manager.is_loaded(model_id) if manager else False
    device = manager.device if (manager and loaded) else None
    return ModelStatus(id=model_id, is_loaded=loaded, device=device)


@router.post("/{model_id}/load", response_model=ModelStatus)
async def load_model(model_id: str):
    """Load a model into memory. Unloads any previously loaded model."""
    model = get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    try:
        await manager.load(model_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    return ModelStatus(id=model_id, is_loaded=True, device=manager.device)


@router.post("/{model_id}/load-stream")
async def load_model_stream(model_id: str):
    """Load a model with SSE progress streaming."""
    model = get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    async def event_stream():
        async for phase, progress, detail in manager.load_with_progress(model_id):
            data = json.dumps({"phase": phase, "progress": round(progress, 1), "detail": detail})
            yield f"data: {data}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{model_id}/unload", response_model=ModelStatus)
async def unload_model(model_id: str):
    """Unload a model from memory."""
    model = get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    await manager.unload()
    return ModelStatus(id=model_id, is_loaded=False, device=None)
