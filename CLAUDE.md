# CLAUDE.md

## Project: Open Source Sound Generator LLMs

Browser app for testing and comparing open-source audio generation models (sound effects, music, speech).

## Architecture

- **Backend**: Python FastAPI on port 8000 (backend/)
- **Frontend**: React/Vite/TypeScript on port 5173 (frontend/)
- **Proxy**: Frontend dev server proxies /api to backend

## Quick Commands

```bash
make dev        # Start both servers
make test       # Run backend tests
make install    # Install all deps
```

## Key Patterns

- **One model at a time**: ModelManager uses asyncio lock, auto-unloads previous model
- **Generators**: Each model has a class in backend/models/ extending BaseGenerator
- **Audio format**: WAV bytes returned from /api/generate with metadata in headers
- **Device**: MPS (Apple Silicon) with float32, CPU fallback

## Testing

- Backend tests: `pytest backend/tests/ -v` (47 tests)
- All tests run without GPU/model loading (mocked where needed)
- Test files: test_registry, test_api, test_audio_utils, test_schemas, test_hardware, test_manager

## Models (9 total)

| Category | Models |
|----------|--------|
| Sound FX | audioldm-s-full-v2, audioldm2, audioldm2-large |
| Music | musicgen-small, musicgen-medium, stable-audio-open |
| Speech | bark, bark-small, parler-tts-mini |

## Notes

- Python 3.13+ required (3.14 may have PyTorch issues)
- Stable Audio Open requires HF_TOKEN env var with accepted license
- MPS may not support all ops; generators fall back to CPU
- parler-tts pins transformers to ~4.46.x
