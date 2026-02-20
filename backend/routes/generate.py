"""Audio generation endpoint."""

import json
import time
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse

from backend.schemas import GenerateRequest, GenerateResponse
from backend.audio_utils import numpy_to_wav_bytes, get_audio_duration

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["generate"])

# Will be set by main.py after ModelManager is created
manager = None

# Generation cache (set by main.py if caching is enabled)
cache = None


def set_manager(m):
    """Inject the ModelManager instance."""
    global manager
    manager = m


def set_cache(c):
    """Inject the GenerationCache instance."""
    global cache
    cache = c


@router.post("/generate")
async def generate_audio(request: GenerateRequest):
    """Generate audio from a text prompt. Returns WAV binary."""
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    if not manager.is_loaded(request.model_id):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model_id}' is not loaded. Load it first via POST /api/models/{request.model_id}/load",
        )

    # Check cache first
    cache_hit = False
    if cache:
        cached = cache.get(request)
        if cached is not None:
            cache_hit = True
            wav_bytes, sample_rate, duration, generation_time = cached
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={
                    "X-Generation-Time": f"{generation_time:.2f}",
                    "X-Audio-Duration": f"{duration:.2f}",
                    "X-Sample-Rate": str(sample_rate),
                    "X-Model-Id": request.model_id,
                    "X-Cache-Hit": "true",
                },
            )

    logger.info(
        f"Generating audio: model={request.model_id}, prompt='{request.prompt[:80]}', duration={request.duration}s"
    )

    start_time = time.time()

    try:
        audio, sample_rate = await manager.generate(request)
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    generation_time = time.time() - start_time
    duration = get_audio_duration(audio, sample_rate)

    logger.info(
        f"Generated {duration:.1f}s audio in {generation_time:.1f}s "
        f"({generation_time/duration:.1f}x realtime)"
    )

    wav_bytes = numpy_to_wav_bytes(audio, sample_rate)

    # Store in cache
    if cache:
        cache.put(request, wav_bytes, sample_rate, duration, generation_time)

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Generation-Time": f"{generation_time:.2f}",
            "X-Audio-Duration": f"{duration:.2f}",
            "X-Sample-Rate": str(sample_rate),
            "X-Model-Id": request.model_id,
            "X-Cache-Hit": "false",
        },
    )


@router.post("/generate-stream")
async def generate_audio_stream(request: GenerateRequest):
    """Generate audio with SSE progress streaming.

    Yields SSE events for progress, then a complete event with audio_id.
    Fetch the audio separately via GET /api/audio/{audio_id}.
    """
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    if not manager.is_loaded(request.model_id):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model_id}' is not loaded. Load it first via POST /api/models/{request.model_id}/load",
        )

    # Check cache first -- if hit, store in audio store and return immediately
    if cache:
        cached = cache.get(request)
        if cached is not None:
            wav_bytes, sample_rate, duration, generation_time = cached
            audio_id = manager._store_audio(wav_bytes)

            async def cached_stream():
                data = json.dumps({
                    "phase": "complete",
                    "audio_id": audio_id,
                    "duration": round(duration, 2),
                    "sample_rate": sample_rate,
                    "generation_time": round(generation_time, 2),
                    "cached": True,
                })
                yield f"data: {data}\n\n"

            return StreamingResponse(
                cached_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

    logger.info(
        f"Streaming generation: model={request.model_id}, prompt='{request.prompt[:80]}'"
    )

    async def event_stream():
        last_event = None
        async for event in manager.generate_with_progress(request):
            last_event = event
            data = json.dumps(event)
            yield f"data: {data}\n\n"

        # Cache the result if generation succeeded
        if cache and last_event and last_event.get("phase") == "complete":
            audio_id = last_event.get("audio_id")
            if audio_id:
                wav_bytes = manager.peek_audio(audio_id)
                if wav_bytes:
                    cache.put(
                        request,
                        wav_bytes,
                        last_event["sample_rate"],
                        last_event["duration"],
                        last_event["generation_time"],
                    )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/audio/{audio_id}")
async def get_audio(audio_id: str):
    """Retrieve generated audio by ID. Returns WAV binary."""
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    wav_bytes = manager.get_audio(audio_id)
    if wav_bytes is None:
        raise HTTPException(status_code=404, detail="Audio not found or already retrieved")

    return Response(content=wav_bytes, media_type="audio/wav")


@router.post("/generate/json", response_model=GenerateResponse)
async def generate_audio_json(request: GenerateRequest):
    """Generate audio and return metadata as JSON (audio in base64).
    Primarily for testing -- frontend should use /api/generate for binary WAV.
    """
    if not manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")

    if not manager.is_loaded(request.model_id):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model_id}' is not loaded",
        )

    start_time = time.time()

    try:
        audio, sample_rate = await manager.generate(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    generation_time = time.time() - start_time
    duration = get_audio_duration(audio, sample_rate)

    return GenerateResponse(
        model_id=request.model_id,
        prompt=request.prompt,
        duration_seconds=duration,
        sample_rate=sample_rate,
        generation_time_seconds=round(generation_time, 2),
    )
