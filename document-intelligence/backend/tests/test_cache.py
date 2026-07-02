"""Tests for Milestone 7.2 — Caching Layer.

Run with ``pytest -k cache``. Fully hermetic: no live LLM, no Qdrant, no network.
Every wrapped computation is a spy (a plain counter) so we can assert it runs
exactly once on a repeat call — the DoD's "measurably fewer recomputations".

Coverage (maps to the milestone DoD + Tests):
- hit/miss for the embed, parse, summary, and retrieval wrappers (spy counts);
- retrieval keyed by doc_version: a version change misses; ``invalidate(v)`` drops
  v's entries; a new version never serves the old version's cached results;
- disk cache round-trip: a value survives a fresh Cache instance on the same dir;
- cache disabled: always recomputes, no cache side effects;
- key determinism: identical inputs → identical key.
"""

from __future__ import annotations

from pathlib import Path

from app.core.cache import (
    DiskCache,
    InMemoryCache,
    build_cache,
    hash_text,
    make_key,
    normalize_text,
)
from app.core.cache_integration import (
    cached_embed,
    cached_parse,
    cached_retrieve,
    cached_summary,
    content_hash_of,
    invalidate_doc_version,
)
from app.core.config import Settings

# ── Fixtures / helpers ─────────────────────────────────────────────────────────


def _settings(
    enabled: bool = True, backend: str = "memory", cache_dir: str = ".cache/rhp"
) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        ANTHROPIC_API_KEY="test",  # type: ignore[call-arg]
        cache_enabled=enabled,
        cache_backend=backend,
        cache_dir=cache_dir,
    )


class Spy:
    """A minimal call counter used in place of the expensive computations."""

    def __init__(self, value: object) -> None:
        self.value = value
        self.calls = 0

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls += 1
        return self.value


# ── Key determinism ─────────────────────────────────────────────────────────


def test_make_key_is_deterministic() -> None:
    k1 = make_key("retrieval", "v1", "hello", 10, True, False)
    k2 = make_key("retrieval", "v1", "hello", 10, True, False)
    assert k1 == k2
    # Different inputs → different key.
    assert k1 != make_key("retrieval", "v1", "hello", 5, True, False)
    # Dict-part ordering must not change the key.
    a = make_key("x", "s", {"b": 2, "a": 1})
    b = make_key("x", "s", {"a": 1, "b": 2})
    assert a == b


def test_normalize_text_collapses_noise() -> None:
    assert normalize_text("  Hello   World  ") == "hello world"


# ── Backend basics ─────────────────────────────────────────────────────────


def test_in_memory_hit_miss_and_none_value() -> None:
    cache = InMemoryCache()
    sentinel = object()
    assert cache.get("missing", sentinel) is sentinel
    cache.set("k", None)  # None is a legitimate stored value, not a miss
    assert cache.get("k", sentinel) is None


def test_invalidate_by_scope_only_drops_scope() -> None:
    cache = InMemoryCache()
    cache.set(make_key("retrieval", "v1", "q"), [1])
    cache.set(make_key("retrieval", "v2", "q"), [2])
    dropped = cache.invalidate("v1")
    assert dropped == 1
    assert cache.get(make_key("retrieval", "v1", "q"), None) is None
    assert cache.get(make_key("retrieval", "v2", "q"), None) == [2]


# ── Embedding wrapper ─────────────────────────────────────────────────────────


def test_cached_embed_hit_miss() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    calls = {"n": 0}

    def compute(texts: list[str]) -> list[list[float]]:
        calls["n"] += 1
        return [[float(len(t))] for t in texts]

    out1 = cached_embed(["alpha", "beta"], model="m", compute=compute, cache=cache, settings=cfg)
    assert out1 == [[5.0], [4.0]]
    assert calls["n"] == 1  # first call computed

    out2 = cached_embed(["alpha", "beta"], model="m", compute=compute, cache=cache, settings=cfg)
    assert out2 == out1
    assert calls["n"] == 1  # served entirely from cache — not called again


def test_cached_embed_partial_batch_only_computes_misses() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    seen: list[list[str]] = []

    def compute(texts: list[str]) -> list[list[float]]:
        seen.append(list(texts))
        return [[float(len(t))] for t in texts]

    cached_embed(["alpha"], model="m", compute=compute, cache=cache, settings=cfg)
    # Second batch overlaps "alpha" (cached) and adds "gamma" (new).
    out = cached_embed(["alpha", "gamma"], model="m", compute=compute, cache=cache, settings=cfg)
    assert out == [[5.0], [5.0]]
    # compute called twice total; the second call saw ONLY the miss.
    assert seen == [["alpha"], ["gamma"]]


def test_cached_embed_model_is_part_of_key() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy_a = Spy([[1.0]])
    spy_b = Spy([[2.0]])
    cached_embed(["x"], model="model-a", compute=spy_a, cache=cache, settings=cfg)
    # Same text, different model → miss (different key).
    out = cached_embed(["x"], model="model-b", compute=spy_b, cache=cache, settings=cfg)
    assert out == [[2.0]]
    assert spy_a.calls == 1
    assert spy_b.calls == 1


# ── Parse wrapper ─────────────────────────────────────────────────────────


def test_cached_parse_hit_miss_preserves_object() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    parsed = {"doc": "parsed", "pages": 3}  # stand-in provenance-bearing object
    spy = Spy(parsed)

    r1 = cached_parse(
        b"<html>doc</html>", parser_name="html", compute=spy, cache=cache, settings=cfg
    )
    assert r1 is parsed
    assert spy.calls == 1

    r2 = cached_parse(
        b"<html>doc</html>", parser_name="html", compute=spy, cache=cache, settings=cfg
    )
    assert r2 is parsed  # same object, from cache
    assert spy.calls == 1  # not re-parsed


def test_cached_parse_different_bytes_miss() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy = Spy("v")
    cached_parse(b"aaa", parser_name="html", compute=spy, cache=cache, settings=cfg)
    cached_parse(b"bbb", parser_name="html", compute=spy, cache=cache, settings=cfg)
    assert spy.calls == 2  # different content → both computed


# ── Summary wrapper ─────────────────────────────────────────────────────────


def test_cached_summary_hit_miss() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy = Spy({"summary": "text", "claims": ["cited"]})
    ch = content_hash_of("v1", "section body text")

    s1 = cached_summary(model="opus", content_hash=ch, compute=spy, cache=cache, settings=cfg)
    s2 = cached_summary(model="opus", content_hash=ch, compute=spy, cache=cache, settings=cfg)
    assert s1 is s2
    assert spy.calls == 1  # LLM summary generated once


def test_cached_summary_content_change_misses() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy = Spy("s")
    cached_summary(
        model="opus", content_hash=hash_text("a"), compute=spy, cache=cache, settings=cfg
    )
    cached_summary(
        model="opus", content_hash=hash_text("b"), compute=spy, cache=cache, settings=cfg
    )
    assert spy.calls == 2


# ── Retrieval wrapper + invalidation ─────────────────────────────────────────


def _mk_retrieve_spy(value: object) -> Spy:
    return Spy(value)


def test_cached_retrieve_hit_miss() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy = _mk_retrieve_spy(["result-obj"])  # provenance-bearing SearchResult list stand-in

    r1 = cached_retrieve(
        "What is promoter shareholding?",
        "v1",
        top_k=10,
        rerank=True,
        expand=True,
        compute=spy,
        cache=cache,
        settings=cfg,
    )
    r2 = cached_retrieve(
        "What is promoter shareholding?",
        "v1",
        top_k=10,
        rerank=True,
        expand=True,
        compute=spy,
        cache=cache,
        settings=cfg,
    )
    assert r1 == r2 == ["result-obj"]
    assert spy.calls == 1  # second identical query served from cache


def test_cached_retrieve_params_change_key() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy = _mk_retrieve_spy(["r"])
    base = dict(compute=spy, cache=cache, settings=cfg)
    cached_retrieve("q", "v1", top_k=10, rerank=True, expand=True, **base)  # type: ignore[arg-type]
    cached_retrieve("q", "v1", top_k=5, rerank=True, expand=True, **base)  # type: ignore[arg-type]  # top_k differs
    cached_retrieve("q", "v1", top_k=10, rerank=False, expand=True, **base)  # type: ignore[arg-type]  # rerank differs
    assert spy.calls == 3  # each distinct config recomputes


def test_cached_retrieve_doc_version_isolates_and_invalidates() -> None:
    cache = InMemoryCache()
    cfg = _settings()
    spy_v1 = _mk_retrieve_spy(["v1-results"])
    spy_v2 = _mk_retrieve_spy(["v2-results"])

    # Populate v1.
    assert cached_retrieve(
        "q", "v1", top_k=10, rerank=True, expand=True, compute=spy_v1, cache=cache, settings=cfg
    ) == ["v1-results"]
    # A NEW version misses (key includes doc_version) — never serves v1's results.
    assert cached_retrieve(
        "q", "v2", top_k=10, rerank=True, expand=True, compute=spy_v2, cache=cache, settings=cfg
    ) == ["v2-results"]
    assert spy_v1.calls == 1
    assert spy_v2.calls == 1

    # Invalidate v1: its entry is dropped; v2 remains.
    dropped = invalidate_doc_version("v1", cache=cache, settings=cfg)
    assert dropped == 1
    # v2 still served from cache (no recompute).
    cached_retrieve(
        "q", "v2", top_k=10, rerank=True, expand=True, compute=spy_v2, cache=cache, settings=cfg
    )
    assert spy_v2.calls == 1
    # v1 now recomputes (its cache was invalidated).
    cached_retrieve(
        "q", "v1", top_k=10, rerank=True, expand=True, compute=spy_v1, cache=cache, settings=cfg
    )
    assert spy_v1.calls == 2


# ── Disk backend round-trip ─────────────────────────────────────────────────


def test_disk_cache_round_trip_survives_fresh_instance(tmp_path: Path) -> None:
    key = make_key("embed", "m", normalize_text("Hello World"))
    value = [[0.1, 0.2, 0.3]]

    c1 = DiskCache(tmp_path)
    c1.set(key, value)

    # A fresh instance pointed at the same dir sees the value (content-addressed
    # key is stable across instances).
    c2 = DiskCache(tmp_path)
    assert c2.get(key, None) == value


def test_disk_cache_invalidate_by_scope(tmp_path: Path) -> None:
    c = DiskCache(tmp_path)
    c.set(make_key("retrieval", "v1", "q"), ["a"])
    c.set(make_key("retrieval", "v2", "q"), ["b"])
    assert c.invalidate("v1") == 1
    assert c.get(make_key("retrieval", "v1", "q"), None) is None
    assert c.get(make_key("retrieval", "v2", "q"), None) == ["b"]


def test_disk_cache_preserves_pydantic_provenance(tmp_path: Path) -> None:
    # The disk backend must round-trip full provenance-bearing objects, not text.
    from app.models.chunks import ChunkMetadata, ChunkType
    from app.models.retrieval import SearchResult

    meta = ChunkMetadata(
        doc_id="doc-1",
        doc_version="v1",
        parser="html",
        page_start=7,
        page_end=7,
        section="Risk Factors",
        content_type=ChunkType.text,
    )
    result = SearchResult(
        chunk_id="c1",
        text="promoter holds 55%",
        score=0.9,
        metadata=meta,
        source="reranked",
        rank=1,
    )
    key = make_key("retrieval", "v1", "q")
    DiskCache(tmp_path).set(key, [result])

    loaded = DiskCache(tmp_path).get(key, None)
    assert loaded is not None
    got = loaded[0]
    assert isinstance(got, SearchResult)
    assert got.metadata.page_start == 7  # provenance preserved
    assert got.metadata.section == "Risk Factors"


def test_build_cache_backend_selection(tmp_path: Path) -> None:
    assert isinstance(build_cache(_settings(backend="memory")), InMemoryCache)
    assert isinstance(build_cache(_settings(backend="disk", cache_dir=str(tmp_path))), DiskCache)
    # Unknown backend falls back to memory (never fails).
    assert isinstance(build_cache(_settings(backend="bogus")), InMemoryCache)


# ── Cache disabled ─────────────────────────────────────────────────────────


def test_cache_disabled_always_recomputes_no_side_effects() -> None:
    cache = InMemoryCache()
    cfg = _settings(enabled=False)

    embed_spy = Spy([[1.0]])
    cached_embed(["x"], model="m", compute=embed_spy, cache=cache, settings=cfg)
    cached_embed(["x"], model="m", compute=embed_spy, cache=cache, settings=cfg)
    assert embed_spy.calls == 2  # recomputed both times

    parse_spy = Spy("p")
    cached_parse(b"x", parser_name="html", compute=parse_spy, cache=cache, settings=cfg)
    cached_parse(b"x", parser_name="html", compute=parse_spy, cache=cache, settings=cfg)
    assert parse_spy.calls == 2

    ret_spy = Spy(["r"])
    cached_retrieve(
        "q", "v1", top_k=10, rerank=True, expand=True, compute=ret_spy, cache=cache, settings=cfg
    )
    cached_retrieve(
        "q", "v1", top_k=10, rerank=True, expand=True, compute=ret_spy, cache=cache, settings=cfg
    )
    assert ret_spy.calls == 2

    # No side effects: the cache stayed empty while disabled.
    assert cache.get(make_key("embed", "m", "x"), None) is None
    assert invalidate_doc_version("v1", cache=cache, settings=cfg) == 0


# ── Config invariants ─────────────────────────────────────────────────────────


def test_config_cache_defaults_and_hyde_off() -> None:
    cfg = _settings()
    assert cfg.cache_enabled is True
    assert cfg.cache_backend == "memory"
    assert cfg.cache_dir
    assert cfg.hyde_enabled is False  # HyDE default-off must remain intact


class TestSpy:
    """Guard the Spy helper itself so a false-green isn't hidden in the harness."""

    def test_counts_and_returns(self) -> None:
        s = Spy("v")
        assert s() == "v"
        assert s("ignored") == "v"
        assert s.calls == 2
