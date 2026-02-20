"""Tests for generation cache."""

import pytest
from backend.cache import GenerationCache
from backend.schemas import GenerateRequest


@pytest.fixture
def cache():
    return GenerationCache(max_size_bytes=1024 * 1024)  # 1 MB


@pytest.fixture
def sample_request():
    return GenerateRequest(
        model_id="audioldm-s-full-v2",
        prompt="a dog barking",
        duration=5.0,
        guidance_scale=3.5,
        num_inference_steps=20,
    )


def test_cache_miss(cache, sample_request):
    """Cache should return None for unseen requests."""
    result = cache.get(sample_request)
    assert result is None


def test_cache_hit(cache, sample_request):
    """Cache should return stored data for seen requests."""
    wav_bytes = b"fake-wav-data-here"
    cache.put(sample_request, wav_bytes, 16000, 5.0, 2.5)

    result = cache.get(sample_request)
    assert result is not None
    stored_bytes, sample_rate, duration, gen_time = result
    assert stored_bytes == wav_bytes
    assert sample_rate == 16000
    assert duration == 5.0
    assert gen_time == 2.5


def test_cache_different_prompts(cache):
    """Different prompts should be separate cache entries."""
    req1 = GenerateRequest(model_id="audioldm-s-full-v2", prompt="dog barking")
    req2 = GenerateRequest(model_id="audioldm-s-full-v2", prompt="cat meowing")

    cache.put(req1, b"audio-1", 16000, 5.0, 2.0)
    cache.put(req2, b"audio-2", 16000, 5.0, 3.0)

    result1 = cache.get(req1)
    result2 = cache.get(req2)
    assert result1[0] == b"audio-1"
    assert result2[0] == b"audio-2"


def test_cache_different_params(cache):
    """Different generation params should produce separate entries."""
    req1 = GenerateRequest(
        model_id="audioldm-s-full-v2", prompt="test", duration=5.0, num_inference_steps=20
    )
    req2 = GenerateRequest(
        model_id="audioldm-s-full-v2", prompt="test", duration=10.0, num_inference_steps=20
    )

    cache.put(req1, b"short", 16000, 5.0, 2.0)
    cache.put(req2, b"long", 16000, 10.0, 4.0)

    assert cache.get(req1)[0] == b"short"
    assert cache.get(req2)[0] == b"long"


def test_cache_eviction(sample_request):
    """Cache should evict LRU entries when max size exceeded."""
    cache = GenerationCache(max_size_bytes=100)

    req1 = GenerateRequest(model_id="m1", prompt="a")
    req2 = GenerateRequest(model_id="m2", prompt="b")
    req3 = GenerateRequest(model_id="m3", prompt="c")

    # Each entry is 60 bytes -- cache can hold 1 entry (100 bytes max)
    cache.put(req1, b"x" * 60, 16000, 1.0, 0.5)
    assert cache.entry_count == 1

    cache.put(req2, b"y" * 60, 16000, 1.0, 0.5)
    assert cache.entry_count == 1  # req1 evicted

    # req1 should be gone, req2 should be present
    assert cache.get(req1) is None
    assert cache.get(req2) is not None


def test_cache_lru_order():
    """Accessing an entry should move it to most-recently-used."""
    cache = GenerationCache(max_size_bytes=100)  # Only room for 2 entries of 50 bytes

    req1 = GenerateRequest(model_id="m1", prompt="a")
    req2 = GenerateRequest(model_id="m2", prompt="b")
    req3 = GenerateRequest(model_id="m3", prompt="c")

    cache.put(req1, b"x" * 50, 16000, 1.0, 0.5)
    cache.put(req2, b"y" * 50, 16000, 1.0, 0.5)

    # Access req1 to make it most recently used
    cache.get(req1)

    # Adding req3 should evict req2 (least recently used), not req1
    cache.put(req3, b"z" * 50, 16000, 1.0, 0.5)

    assert cache.get(req1) is not None
    assert cache.get(req2) is None
    assert cache.get(req3) is not None


def test_cache_clear(cache, sample_request):
    """Clear should remove all entries."""
    cache.put(sample_request, b"data", 16000, 5.0, 1.0)
    assert cache.entry_count == 1

    cache.clear()
    assert cache.entry_count == 0
    assert cache.current_size == 0
    assert cache.get(sample_request) is None


def test_cache_oversize_entry_rejected():
    """Entries larger than max cache size should not be stored."""
    cache = GenerationCache(max_size_bytes=100)
    req = GenerateRequest(model_id="m1", prompt="test")

    cache.put(req, b"x" * 200, 16000, 1.0, 0.5)
    assert cache.entry_count == 0
    assert cache.get(req) is None


def test_cache_update_existing(cache, sample_request):
    """Storing with same key should update the entry."""
    cache.put(sample_request, b"old", 16000, 5.0, 1.0)
    cache.put(sample_request, b"new-data", 16000, 5.0, 0.8)

    assert cache.entry_count == 1
    result = cache.get(sample_request)
    assert result[0] == b"new-data"
    assert result[3] == 0.8
