# Open Source Sound Generator LLMs

A browser app for testing, comparing, and benchmarking open-source audio generation models -- sound effects, music, and speech -- powered by a local Python backend (FastAPI) and React/Vite frontend.

![App Overview](docs/screenshots/app-overview.png)

## Features

- **9 audio models** across three categories: sound effects, music, and speech
- **Real-time SSE streaming** with step-by-step progress during generation
- **One-click model loading** with live download/initialization progress
- **Compare table** tracks generation time, audio duration, and real-time factor (RTF) across runs
- **Waveform visualization** and built-in audio player with WAV download
- **Model pre-warming** eliminates cold-start penalty on first generation
- **Generation caching** -- identical prompts return instantly on repeat
- **Automated benchmark script** for systematic model comparison
- **Apple Silicon optimized** -- MPS backend with float32, CPU fallback

## Supported Models

### Sound Effects
| Model | Size | Sample Rate | Library | Description |
|-------|------|-------------|---------|-------------|
| **AudioLDM** | 0.8 GB | 16 kHz | diffusers | Lightweight, fast inference. Best for environmental sounds and foley. |
| **AudioLDM 2** | 3.5 GB | 16 kHz | diffusers | Better quality with language model conditioning. |
| **AudioLDM 2 Large** | 7.0 GB | 16 kHz | diffusers | Highest quality. Requires more memory. |

### Music
| Model | Size | Sample Rate | Library | Description |
|-------|------|-------------|---------|-------------|
| **MusicGen Small** | 2.0 GB | 32 kHz | transformers | Meta's 300M param model. Good quality mono music. |
| **MusicGen Medium** | 4.0 GB | 32 kHz | transformers | 1.5B params. More complex compositions. |
| **Stable Audio Open** | 2.7 GB | 44.1 kHz | diffusers | Stability AI. 44.1kHz stereo. Requires HF license. |

### Speech
| Model | Size | Sample Rate | Library | Description |
|-------|------|-------------|---------|-------------|
| **Bark** | 5.0 GB | 24 kHz | transformers | Multiple speakers, emotions, and non-speech sounds. |
| **Bark Small** | 1.5 GB | 24 kHz | transformers | Faster variant with slightly lower quality. |
| **Parler-TTS Mini** | 1.0 GB | 44.1 kHz | parler-tts | Describe the voice you want in natural language. |

## Benchmark Results (Apple Silicon M3 Max, MPS)

![Compare Table](docs/screenshots/compare-table.png)

Results from automated benchmark (3 prompts per model, 5s target duration):

| Model | Category | Avg Gen Time | Avg Audio Duration | Avg RTF | Load Time |
|-------|----------|-------------|-------------------|---------|-----------|
| **AudioLDM** | Sound FX | 9.8s | 5.0s | **0.52x** | 4.9s |
| AudioLDM 2 | Sound FX | 16.2s | 5.0s | 0.32x | 9.0s |
| MusicGen Small | Music | 27.1s | 4.9s | 0.19x | 11.0s |
| Parler-TTS Mini | Speech | 13.3s | 2.7s | 0.30x | 20.4s |
| Bark Small | Speech | 35.3s | 8.1s | 0.27x | 19.2s |
| Bark | Speech | 49.6s | 4.0s | 0.10x | 25.8s |

> **RTF** (Real-Time Factor) = audio duration / generation time. Higher is better. >= 1.0x means faster than real-time.

Run the benchmark yourself:

```bash
# All models (skips 7GB+ and gated models by default)
python benchmark.py

# Specific models
python benchmark.py --models audioldm-s-full-v2 parler-tts-mini

# Include large/gated models
python benchmark.py --include-large --include-gated

# Control prompts per model
python benchmark.py --num-prompts 5
```

## Architecture

```
Browser (React/Vite :5173)              Python (FastAPI :8000)
+----------------------------+          +----------------------------+
| Model selector grid        |          | ModelManager (1 model at   |
| Category filters (SFX/     |--/api/-->| a time, asyncio lock)      |
|   Music/Speech)            |          |                            |
| Prompt input + params      |   SSE    | Generators:                |
| SSE progress bar with      |<---------|   AudioLDM/AudioLDM2       |
|   elapsed timer            |          |   MusicGen                 |
| Waveform + audio player    |   WAV    |   StableAudio              |
| Compare table (RTF)        |<---------|   Bark                     |
| Generation history         |          |   Parler-TTS               |
+----------------------------+          +----------------------------+
                                        | Generation Cache (LRU)     |
                                        | Audio Store (temp WAV)     |
                                        +----------------------------+
```

### Key Design Patterns

- **SSE streaming for generation**: The `/api/generate-stream` endpoint yields progress events during inference (step N/total, percentage), then a completion event with an `audio_id`. The frontend fetches the WAV binary separately via `/api/audio/{id}`, avoiding large SSE payloads that break through the Vite dev proxy.

- **SSE streaming for model loading**: The `/api/models/{id}/load-stream` endpoint streams download progress, loading steps, and warm-up status.

- **One model at a time**: GPU/MPS memory is shared. Loading a new model auto-unloads the previous one with `gc.collect()` + cache clearing.

- **Model pre-warming**: After loading, each model runs a short dummy inference to compile MPS shaders and eliminate the cold-start penalty.

- **Generation caching**: An LRU cache (keyed on model_id + prompt + parameters) stores WAV bytes. Cache hits return instantly with `X-Cache-Hit: true` header.

## Getting Started

### Prerequisites

- **Python 3.13+** (3.12 also works; 3.14 may have PyTorch issues)
- **Node.js 20+**
- **~10 GB free disk space** for model downloads (models download on first load)
- **macOS with Apple Silicon** recommended (MPS acceleration), or Linux with CUDA GPU, or CPU (slow)

### Quick Start

```bash
# Clone the repo
git clone https://github.com/davidbmar/opensource_sound_generator_llms.git
cd opensource_sound_generator_llms

# Install everything
make install

# Start both servers
make dev
```

Then open http://localhost:5173

### Manual Install

```bash
# Backend
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt

# Frontend
cd frontend && npm install
```

### Running

```bash
# Both servers (recommended)
make dev

# Or individually:
make backend   # FastAPI on :8000
make frontend  # Vite dev server on :5173
```

### Usage

1. Open http://localhost:5173
2. Select a model from the grid (start with **AudioLDM** -- smallest at 0.8 GB)
3. Click **Load Model** and watch the SSE progress (download, load, warm-up)
4. Type a prompt describing the audio you want
5. Click **Generate** (or Cmd+Enter) and watch the progress bar + elapsed timer
6. Listen with the built-in player, download as WAV, or compare in the history table
7. Try different models and prompts to build up the compare table

### Tests

```bash
make test
# or directly:
.venv/bin/python -m pytest backend/tests/ -v
```

65 tests covering API endpoints, model management, audio utilities, schemas, hardware detection, streaming generation, and caching.

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/models` | List all models with load status |
| `GET` | `/api/models?category=speech` | Filter by category |
| `GET` | `/api/models/{id}/status` | Check if a model is loaded |
| `POST` | `/api/models/{id}/load` | Load model (blocks until ready) |
| `POST` | `/api/models/{id}/load-stream` | Load with SSE progress events |
| `POST` | `/api/models/{id}/unload` | Free model from memory |
| `POST` | `/api/generate` | Generate audio, returns WAV binary |
| `POST` | `/api/generate-stream` | Generate with SSE progress, returns audio_id |
| `GET` | `/api/audio/{id}` | Fetch generated WAV by ID |
| `POST` | `/api/generate/json` | Generate and return metadata as JSON |
| `GET` | `/api/system/info` | GPU, VRAM, platform info |

### Example: Generate via curl

```bash
# Load a model
curl -X POST http://localhost:8000/api/models/audioldm-s-full-v2/load

# Generate audio (returns WAV binary with timing headers)
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model_id": "audioldm-s-full-v2", "prompt": "dog barking in a park", "duration": 5.0}' \
  --output output.wav

# Check timing from response headers
curl -v -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model_id": "audioldm-s-full-v2", "prompt": "rain on a tin roof"}' \
  --output rain.wav 2>&1 | grep X-
# X-Generation-Time: 9.12
# X-Audio-Duration: 5.00
# X-Sample-Rate: 16000
# X-Cache-Hit: false

# Play it (macOS)
afplay output.wav
```

### SSE Event Format (generate-stream)

```
data: {"phase": "generating", "step": 5, "total_steps": 20, "progress": 25.0}
data: {"phase": "generating", "step": 10, "total_steps": 20, "progress": 50.0}
data: {"phase": "encoding", "progress": 95.0}
data: {"phase": "complete", "audio_id": "abc123", "duration": 5.0, "sample_rate": 16000, "generation_time": 9.12}
```

## Configuration

| Env Variable | Default | Description |
|-------------|---------|-------------|
| `DEVICE` | Auto-detect | Force `cuda`, `mps`, or `cpu` |
| `HF_TOKEN` | -- | HuggingFace token (needed for Stable Audio Open) |
| `HOST` | `0.0.0.0` | Backend bind address |
| `PORT` | `8000` | Backend port |

## Project Structure

```
opensource_sound_generator_llms/
  backend/
    main.py              # FastAPI app setup, CORS, manager injection
    config.py            # Device detection, env vars
    schemas.py           # Pydantic request/response models
    audio_utils.py       # WAV encoding, duration calculation
    cache.py             # LRU generation cache
    models/
      base.py            # BaseGenerator abstract class
      registry.py        # Model catalog (9 models)
      manager.py         # ModelManager (load/unload/generate with locks)
      progress.py        # Progress phase constants
      audioldm.py        # AudioLDM and AudioLDM2 generators
      musicgen.py        # MusicGen generator
      stable_audio.py    # Stable Audio Open generator
      bark.py            # Bark generator
      parler_tts.py      # Parler-TTS generator
    routes/
      models.py          # /api/models endpoints
      generate.py        # /api/generate endpoints + audio store
      system.py          # /api/system/info
    tests/               # 65 tests (all run without GPU)
  frontend/
    src/
      App.tsx            # Main app layout
      lib/
        api-client.ts    # API + SSE streaming helpers
        types.ts         # TypeScript interfaces
      hooks/
        use-models.ts    # Model loading state
        use-generate.ts  # Generation state + progress
        use-system-info.ts
      components/
        models/          # Model grid, model card
        generate/        # Prompt input, param panel
        audio/           # Audio player, waveform
        history/         # Compare table + history cards
  benchmark.py           # Automated model benchmark script
  Makefile               # dev, test, install, build commands
  docs/screenshots/      # App screenshots
```

## Speech Model Tips

**Bark** supports speaker presets:
- `v2/en_speaker_0` through `v2/en_speaker_9` (English voices)
- Also supports Chinese, French, German, Spanish, Japanese speakers
- Include non-speech tokens in prompts: `[laughs]`, `[sighs]`, `[music]`

**Parler-TTS Mini** uses voice descriptions:
- "Laura speaks in a calm, clear voice with a moderate pace."
- "A young man speaks enthusiastically with a bright tone."
- Control pace, pitch, and emotion through natural language.

## Known Limitations

- **Bark is slow** (~50s for 4s audio on MPS). The progress bar shows only 3 steps (semantic/coarse/fine tokens), but the elapsed timer confirms it's still working.
- Stable Audio Open requires accepting the HuggingFace license and setting `HF_TOKEN`
- Some MPS tensor operations may not be supported; generators fall back to CPU
- `parler-tts` pins `transformers` to ~4.46.x
- First generation after model load may be 2-3x slower due to MPS shader compilation despite warm-up

## License

MIT
