"""web/server/services/ttl_cache.py: time-bounded memoization of discovery scans."""
from types import SimpleNamespace

import pytest

from services import ttl_cache as tc


@pytest.fixture
def clock(monkeypatch):
    """Fake monotonic clock seen only by ttl_cache (the real time module is untouched)."""
    now = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(tc, "time", SimpleNamespace(monotonic=lambda: now.t))
    return now


@pytest.fixture
def cached(clock):
    calls = []

    @tc.ttl_cache(10.0)
    def double(x):
        calls.append(x)
        return 2 * x

    return double, calls


def test_hit_within_ttl(clock, cached):
    double, calls = cached
    assert double(3) == 6
    clock.t += 9.9
    assert double(3) == 6
    assert calls == [3]


def test_recompute_after_expiry(clock, cached):
    double, calls = cached
    double(3)
    clock.t += 10.0
    double(3)
    assert calls == [3, 3]


def test_keys_are_per_args(clock, cached):
    double, calls = cached
    double(1)
    double(2)
    double(1)
    assert calls == [1, 2]


def test_cache_clear(clock, cached):
    double, calls = cached
    double(1)
    double.cache_clear()
    double(1)
    assert calls == [1, 1]
