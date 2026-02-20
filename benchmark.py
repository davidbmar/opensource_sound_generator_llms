#!/usr/bin/env python3
"""Automated benchmark: runs all models with multiple prompts and collects timing data.

Usage:
    python benchmark.py                    # Run all models (skips 7GB+ and HF_TOKEN-gated)
    python benchmark.py --models bark parler-tts-mini  # Run specific models
    python benchmark.py --include-large    # Include audioldm2-large (7GB)
    python benchmark.py --include-gated    # Include stable-audio-open (needs HF_TOKEN)

Requires the backend to be running on http://localhost:8000
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8000"
TIMEOUT = httpx.Timeout(300.0, connect=10.0)  # 5 min generation timeout

# ── Test prompts per category ──────────────────────────────────────────

SOUND_FX_PROMPTS = [
    "rain falling on a tin roof",
    "dog barking in a park",
    "thunder and lightning storm",
    "ocean waves crashing on rocks",
    "birds singing in a forest",
]

MUSIC_PROMPTS = [
    "upbeat electronic dance music with a driving beat",
    "calm acoustic guitar melody",
    "jazz piano trio with drums and bass",
    "cinematic orchestral soundtrack, epic and dramatic",
    "lo-fi hip hop beat, relaxing and chill",
]

SPEECH_PROMPTS = [
    "Hello, how are you doing today?",
    "The quick brown fox jumps over the lazy dog.",
    "Welcome to the open source sound generator benchmark test.",
    "I can speak with different voices and emotions.",
    "This is a test of the text to speech system.",
]

# Bark speaker presets
BARK_SPEAKERS = [
    "v2/en_speaker_0",
    "v2/en_speaker_3",
    "v2/en_speaker_6",
    "v2/en_speaker_9",
]

# Parler-TTS voice descriptions
PARLER_VOICES = [
    "Laura speaks in a calm, clear voice with a moderate pace.",
    "A young man speaks enthusiastically with a bright tone.",
    "An elderly woman speaks slowly and softly with warmth.",
    "A deep male voice speaks with authority and confidence.",
]

# ── Model config ───────────────────────────────────────────────────────

MODELS = {
    # Sound FX
    "audioldm-s-full-v2": {"category": "sound_fx", "size_gb": 0.8, "duration": 5.0},
    "audioldm2": {"category": "sound_fx", "size_gb": 3.5, "duration": 5.0},
    "audioldm2-large": {"category": "sound_fx", "size_gb": 7.0, "duration": 5.0, "large": True},
    # Music
    "musicgen-small": {"category": "music", "size_gb": 2.0, "duration": 5.0},
    "musicgen-medium": {"category": "music", "size_gb": 4.0, "duration": 5.0},
    "stable-audio-open": {"category": "music", "size_gb": 2.7, "duration": 5.0, "gated": True},
    # Speech
    "bark": {"category": "speech", "size_gb": 5.0, "duration": 5.0},
    "bark-small": {"category": "speech", "size_gb": 1.5, "duration": 5.0},
    "parler-tts-mini": {"category": "speech", "size_gb": 1.0, "duration": 5.0},
}


def check_backend():
    """Verify backend is running."""
    try:
        r = httpx.get(f"{BASE_URL}/api/models", timeout=5.0)
        r.raise_for_status()
        return True
    except Exception as e:
        print(f"ERROR: Backend not reachable at {BASE_URL}: {e}")
        return False


def load_model(client: httpx.Client, model_id: str) -> tuple[bool, float]:
    """Load a model. Returns (success, load_time_seconds)."""
    print(f"  Loading {model_id}...", end=" ", flush=True)
    start = time.time()
    try:
        r = client.post(f"{BASE_URL}/api/models/{model_id}/load", timeout=TIMEOUT)
        elapsed = time.time() - start
        if r.status_code == 200:
            print(f"OK ({elapsed:.1f}s)")
            return True, elapsed
        else:
            print(f"FAILED ({r.status_code}: {r.text})")
            return False, elapsed
    except Exception as e:
        elapsed = time.time() - start
        print(f"ERROR ({elapsed:.1f}s): {e}")
        return False, elapsed


def unload_model(client: httpx.Client, model_id: str):
    """Unload the current model."""
    try:
        client.post(f"{BASE_URL}/api/models/{model_id}/unload", timeout=30.0)
    except Exception:
        pass


def generate(client: httpx.Client, model_id: str, prompt: str,
             duration: float = 5.0, speaker: str | None = None,
             voice_description: str | None = None) -> dict | None:
    """Generate audio and return timing data, or None on failure."""
    payload = {
        "model_id": model_id,
        "prompt": prompt,
        "duration": duration,
    }
    if speaker:
        payload["speaker"] = speaker
    if voice_description:
        payload["voice_description"] = voice_description

    try:
        r = client.post(f"{BASE_URL}/api/generate", json=payload, timeout=TIMEOUT)
        if r.status_code != 200:
            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
            return {"error": detail}

        return {
            "generation_time": float(r.headers.get("X-Generation-Time", 0)),
            "audio_duration": float(r.headers.get("X-Audio-Duration", 0)),
            "sample_rate": int(r.headers.get("X-Sample-Rate", 0)),
            "cache_hit": r.headers.get("X-Cache-Hit", "false") == "true",
            "audio_size_kb": len(r.content) / 1024,
        }
    except httpx.ReadTimeout:
        return {"error": "timeout (>5min)"}
    except Exception as e:
        return {"error": str(e)}


def get_prompts_for_model(model_id: str, config: dict) -> list[dict]:
    """Return list of {prompt, speaker, voice_description} dicts for a model."""
    category = config["category"]
    runs = []

    if category == "sound_fx":
        for p in SOUND_FX_PROMPTS:
            runs.append({"prompt": p})
    elif category == "music":
        for p in MUSIC_PROMPTS:
            runs.append({"prompt": p})
    elif category == "speech":
        if model_id.startswith("bark"):
            # Pair each prompt with a different speaker
            for i, p in enumerate(SPEECH_PROMPTS):
                speaker = BARK_SPEAKERS[i % len(BARK_SPEAKERS)]
                runs.append({"prompt": p, "speaker": speaker})
        elif model_id == "parler-tts-mini":
            # Pair each prompt with a different voice description
            for i, p in enumerate(SPEECH_PROMPTS):
                voice = PARLER_VOICES[i % len(PARLER_VOICES)]
                runs.append({"prompt": p, "voice_description": voice})
        else:
            for p in SPEECH_PROMPTS:
                runs.append({"prompt": p})

    return runs


def run_benchmark(model_ids: list[str], num_prompts: int = 5):
    """Run the full benchmark."""
    results = []
    client = httpx.Client()

    total_models = len(model_ids)
    for idx, model_id in enumerate(model_ids, 1):
        config = MODELS[model_id]
        print(f"\n{'='*60}")
        print(f"[{idx}/{total_models}] {model_id} ({config['size_gb']}GB, {config['category']})")
        print(f"{'='*60}")

        # Load model
        ok, load_time = load_model(client, model_id)
        if not ok:
            results.append({
                "model_id": model_id,
                "category": config["category"],
                "size_gb": config["size_gb"],
                "load_time": load_time,
                "prompt": "N/A",
                "speaker": "",
                "voice_desc": "",
                "gen_time": 0,
                "audio_dur": 0,
                "rtf": 0,
                "sample_rate": 0,
                "error": "load_failed",
            })
            continue

        # Generate with each prompt
        runs = get_prompts_for_model(model_id, config)[:num_prompts]
        for run_idx, run in enumerate(runs, 1):
            prompt = run["prompt"]
            speaker = run.get("speaker")
            voice_desc = run.get("voice_description")

            label = f"  [{run_idx}/{len(runs)}]"
            if speaker:
                label += f" speaker={speaker.split('/')[-1]}"
            elif voice_desc:
                label += f" voice={voice_desc[:30]}..."
            print(f"{label} \"{prompt[:50]}\"...", end=" ", flush=True)

            result = generate(
                client, model_id, prompt,
                duration=config["duration"],
                speaker=speaker,
                voice_description=voice_desc,
            )

            if result and "error" not in result:
                gen_time = result["generation_time"]
                audio_dur = result["audio_duration"]
                rtf = audio_dur / gen_time if gen_time > 0 else 0
                cached = " (cached)" if result["cache_hit"] else ""
                print(f"✓ {gen_time:.1f}s gen → {audio_dur:.1f}s audio ({rtf:.2f}x RT){cached}")

                results.append({
                    "model_id": model_id,
                    "category": config["category"],
                    "size_gb": config["size_gb"],
                    "load_time": load_time,
                    "prompt": prompt,
                    "speaker": speaker or "",
                    "voice_desc": voice_desc or "",
                    "gen_time": round(gen_time, 2),
                    "audio_dur": round(audio_dur, 2),
                    "rtf": round(rtf, 3),
                    "sample_rate": result["sample_rate"],
                    "error": "",
                })
            else:
                err = result.get("error", "unknown") if result else "unknown"
                print(f"✗ {err}")
                results.append({
                    "model_id": model_id,
                    "category": config["category"],
                    "size_gb": config["size_gb"],
                    "load_time": load_time,
                    "prompt": prompt,
                    "speaker": speaker or "",
                    "voice_desc": voice_desc or "",
                    "gen_time": 0,
                    "audio_dur": 0,
                    "rtf": 0,
                    "sample_rate": 0,
                    "error": err,
                })

        # Unload before next model
        unload_model(client, model_id)

    client.close()
    return results


def print_summary_table(results: list[dict]):
    """Print a formatted summary table."""
    print(f"\n{'='*90}")
    print("BENCHMARK RESULTS")
    print(f"{'='*90}")

    # Group by model
    by_model = {}
    for r in results:
        mid = r["model_id"]
        if mid not in by_model:
            by_model[mid] = []
        by_model[mid].append(r)

    print(f"\n{'Model':<22} {'Cat':<9} {'Size':>5} {'Load':>6} {'Runs':>4} {'Avg Gen':>8} {'Avg Dur':>8} {'Avg RTF':>8} {'Errors':>6}")
    print("-" * 90)

    for model_id, runs in by_model.items():
        ok_runs = [r for r in runs if not r["error"]]
        err_count = len(runs) - len(ok_runs)

        if ok_runs:
            avg_gen = sum(r["gen_time"] for r in ok_runs) / len(ok_runs)
            avg_dur = sum(r["audio_dur"] for r in ok_runs) / len(ok_runs)
            avg_rtf = sum(r["rtf"] for r in ok_runs) / len(ok_runs)
            load_t = runs[0]["load_time"]
            print(
                f"{model_id:<22} {runs[0]['category']:<9} {runs[0]['size_gb']:>4.1f}G "
                f"{load_t:>5.1f}s {len(ok_runs):>4} {avg_gen:>7.1f}s {avg_dur:>7.1f}s "
                f"{avg_rtf:>7.2f}x {err_count:>6}"
            )
        else:
            print(f"{model_id:<22} {runs[0]['category']:<9} {runs[0]['size_gb']:>4.1f}G {'FAIL':>6} {0:>4} {'N/A':>8} {'N/A':>8} {'N/A':>8} {err_count:>6}")

    # Per-run details
    print(f"\n{'─'*90}")
    print("DETAILED RESULTS")
    print(f"{'─'*90}")
    print(f"{'Model':<22} {'Prompt':<30} {'Gen':>7} {'Dur':>7} {'RTF':>7} {'Note'}")
    print("-" * 90)

    for r in results:
        prompt_short = r["prompt"][:28]
        note = ""
        if r["speaker"]:
            note = r["speaker"].split("/")[-1]
        elif r["voice_desc"]:
            note = r["voice_desc"][:20]
        if r["error"]:
            note = f"ERR: {r['error'][:20]}"

        if r["error"]:
            print(f"{r['model_id']:<22} {prompt_short:<30} {'--':>7} {'--':>7} {'--':>7} {note}")
        else:
            print(f"{r['model_id']:<22} {prompt_short:<30} {r['gen_time']:>6.1f}s {r['audio_dur']:>6.1f}s {r['rtf']:>6.2f}x {note}")


def save_csv(results: list[dict], path: str):
    """Save results to CSV."""
    if not results:
        return
    fieldnames = results[0].keys()
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark audio generation models")
    parser.add_argument("--models", nargs="+", help="Specific model IDs to benchmark")
    parser.add_argument("--num-prompts", type=int, default=5, help="Number of prompts per model (default: 5)")
    parser.add_argument("--include-large", action="store_true", help="Include audioldm2-large (7GB)")
    parser.add_argument("--include-gated", action="store_true", help="Include stable-audio-open (needs HF_TOKEN)")
    parser.add_argument("--output", default="benchmark_results.csv", help="Output CSV path")
    args = parser.parse_args()

    if not check_backend():
        sys.exit(1)

    if args.models:
        model_ids = args.models
        for mid in model_ids:
            if mid not in MODELS:
                print(f"ERROR: Unknown model '{mid}'. Available: {', '.join(MODELS.keys())}")
                sys.exit(1)
    else:
        model_ids = []
        for mid, config in MODELS.items():
            if config.get("large") and not args.include_large:
                print(f"Skipping {mid} (7GB, use --include-large)")
                continue
            if config.get("gated") and not args.include_gated:
                print(f"Skipping {mid} (needs HF_TOKEN, use --include-gated)")
                continue
            model_ids.append(mid)

    print(f"\nBenchmark: {len(model_ids)} models × {args.num_prompts} prompts each")
    print(f"Models: {', '.join(model_ids)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    results = run_benchmark(model_ids, num_prompts=args.num_prompts)
    print_summary_table(results)
    save_csv(results, args.output)


if __name__ == "__main__":
    main()
