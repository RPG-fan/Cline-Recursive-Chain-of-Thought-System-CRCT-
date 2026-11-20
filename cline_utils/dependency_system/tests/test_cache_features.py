import time
import pytest
from pathlib import Path
from cline_utils.dependency_system.utils.cache_manager import (
    cache_manager,
    cached,
    invalidate_dependent_entries,
    clear_all_caches,
)
from cline_utils.dependency_system.utils.path_utils import normalize_path


@pytest.fixture
def clear_cache():
    clear_all_caches()
    yield
    clear_all_caches()


@pytest.fixture
def temp_dir(tmp_path):
    return tmp_path


def _cached(cache, key):
    """In either layer: L1 is no longer flushed to L2 on every get_cache() call."""
    return key in cache.data or key in cache.l1_data


def test_track_path_args(temp_dir, clear_cache):
    test_file = temp_dir / "test_file.txt"
    test_file.write_text("initial content")
    path_str = normalize_path(str(test_file))

    call_count = 0

    @cached("test_cache", track_path_args=[0])
    def get_content(file_path):
        nonlocal call_count
        call_count += 1
        return Path(file_path).read_text()

    # First call
    assert get_content(path_str) == "initial content"
    assert call_count == 1

    # Second call (cached)
    assert get_content(path_str) == "initial content"
    assert call_count == 1

    # Invalidate by file path using the system API
    from cline_utils.dependency_system.utils.cache_manager import file_modified

    file_modified(path_str, str(temp_dir))

    # Third call (re-run after invalidation)
    assert get_content(path_str) == "initial content"
    assert call_count == 2


def test_throttled_cleanup(clear_cache):
    # Reset last cleanup time to force the first one
    cache_manager._last_cleanup_time = 0

    @cached("throttle_test", ttl=1)  # Increased to 1s
    def func_to_cache(x):
        return x

    # Fill cache
    func_to_cache(1)
    cache = cache_manager.get_cache("throttle_test")
    assert _cached(cache, "func_to_cache::1")

    time.sleep(1.2)  # Expire key1

    # Reset last cleanup time to force cleanup on next call
    cache_manager._last_cleanup_time = 0
    func_to_cache(2)
    assert not _cached(cache, "func_to_cache::1")  # Should be cleaned up now
    time_cleanup_was_executed = cache_manager._last_cleanup_time
    assert time_cleanup_was_executed > 0

    # Create another item that will expire soon
    cache.set("manual_key", "val", ttl=1)
    time.sleep(1.2)

    # Second call within 60s should NOT trigger cleanup
    # We don't reset _last_cleanup_time here
    func_to_cache(3)
    assert _cached(cache, "manual_key")  # Still there because cleanup was throttled
    assert cache_manager._last_cleanup_time == time_cleanup_was_executed

    # Force cleanup by resetting time again
    cache_manager._last_cleanup_time = 0
    func_to_cache(4)
    assert not _cached(cache, "manual_key")
    assert cache_manager._last_cleanup_time > time_cleanup_was_executed


def test_non_persistent_cache_skipped(clear_cache):
    """Caches in NON_PERSISTENT_CACHES should never be saved to disk."""
    import os
    from cline_utils.dependency_system.utils.cache_support import (
        NON_PERSISTENT_CACHES,
    )
    from cline_utils.dependency_system.utils.cache_manager import CACHE_DIR

    # Create a non-persistent cache and add data
    for cache_name in NON_PERSISTENT_CACHES:
        cache = cache_manager.get_cache(cache_name, ttl=0)
        cache.set("test_key", "test_value", ttl=0)

    # Flush to ensure data is in L2
    for cache_name in NON_PERSISTENT_CACHES:
        cache_manager.get_cache(cache_name).flush()

    # Call save_all - should skip non-persistent caches
    cache_manager.save_all()

    # Verify no .pkl or .pkl.gz file was created for non-persistent caches
    for cache_name in NON_PERSISTENT_CACHES:
        for ext in (".pkl", ".pkl.gz"):
            p = os.path.join(CACHE_DIR, f"{cache_name}{ext}")
            assert not os.path.exists(
                p
            ), f"Non-persistent cache '{cache_name}' was saved to disk!"


def test_non_picklable_keys_stripped(clear_cache):
    """_strip_non_picklable_keys should remove _ts_tree from dict values."""
    from cline_utils.dependency_system.utils.cache_support import (
        strip_non_picklable_keys,
    )

    # Test with a dict containing _ts_tree
    test_data = {
        "imports": ["os", "sys"],
        "functions": [{"name": "foo", "line": 1}],
        "_ts_tree": "fake_tree_object",
        "classes": [{"name": "MyClass", "line": 10}],
    }

    stripped = strip_non_picklable_keys(test_data)

    # _ts_tree should be removed
    assert "_ts_tree" not in stripped
    # Other keys should be preserved
    assert "imports" in stripped
    assert "functions" in stripped
    assert "classes" in stripped
    assert stripped["imports"] == ["os", "sys"]
    assert stripped["functions"] == [{"name": "foo", "line": 1}]

    # Test with a non-dict value (should be returned unchanged)
    assert strip_non_picklable_keys("string_value") == "string_value"
    assert strip_non_picklable_keys(42) == 42
    assert strip_non_picklable_keys(["a", "b"]) == ["a", "b"]


def test_file_analysis_cache_persists_without_ts_tree(clear_cache):
    """file_analysis cache should be saveable even when entries contain _ts_tree."""
    import os
    import pickle
    import gzip
    from cline_utils.dependency_system.utils.cache_manager import (
        cache_manager,
        CACHE_DIR,
    )

    # Simulate a file_analysis entry with _ts_tree (non-picklable in real usage)
    fake_analysis = {
        "file_path": "test.py",
        "file_type": "py",
        "imports": ["os", "sys"],
        "functions": [{"name": "foo", "line": 1}],
        "_ts_tree": None,  # Simulating the key exists (real value would be a Tree object)
    }

    cache = cache_manager.get_cache("file_analysis_test", ttl=0)
    cache.set("test_key", fake_analysis, ttl=0)
    cache.flush()

    # Save the cache
    cache_manager._save_cache("file_analysis_test")

    # Verify the cache file was created
    cache_file = os.path.join(CACHE_DIR, "file_analysis_test.pkl.gz")
    if not os.path.exists(cache_file):
        cache_file = os.path.join(CACHE_DIR, "file_analysis_test.pkl")
    assert os.path.exists(cache_file), "Cache file was not created!"

    # Load and verify _ts_tree was stripped
    if cache_file.endswith(".pkl.gz"):
        with gzip.open(cache_file, "rb") as f:
            loaded = pickle.load(f)
    else:
        with open(cache_file, "rb") as f:
            loaded = pickle.load(f)

    loaded_data = loaded.get("data", {})
    assert "test_key" in loaded_data
    entry = loaded_data["test_key"]
    assert "_ts_tree" not in entry, "_ts_tree was not stripped from saved cache!"
    assert "imports" in entry, "Useful data was lost!"
    assert "functions" in entry, "Useful data was lost!"

    # Cleanup
    try:
        os.remove(cache_file)
    except OSError:
        pass


def test_grid_cache_deterministic_hash(clear_cache):
    from cline_utils.dependency_system.core.key_manager import KeyInfo
    from cline_utils.dependency_system.core.dependency_grid import (
        _deterministic_hash,
        validate_grid,
        get_dependencies_from_grid,
    )
    from cline_utils.dependency_system.utils.calculate_hash import (
        calculate_content_hash,
    )

    # 1. Define keys and grid
    keys = [
        KeyInfo("1A1", "h:/repo/src/a.py", "h:/repo/src", 1, False),
        KeyInfo("1A2", "h:/repo/src/b.py", "h:/repo/src", 1, False),
    ]
    grid = {"1A1": "o<", "1A2": ">o"}

    # 2. Check that _deterministic_hash produces the expected hash from calculate_content_hash
    expected_hash = calculate_content_hash(str(sorted(grid.items())))
    assert _deterministic_hash(grid) == expected_hash

    # 3. Verify that calling validate_grid caches the result with the deterministic key
    validate_grid(grid, keys)
    from cline_utils.dependency_system.utils.cache_manager import cache_manager

    cache = cache_manager.get_cache("grid_validation")

    # Construct expected cache key: f"validate_grid:{_deterministic_hash(grid)}:{sorted keys path list}"
    from cline_utils.dependency_system.core.key_manager import (
        sort_key_strings_hierarchically,
    )

    expected_cache_key = f"validate_grid:{expected_hash}:{':'.join(sort_key_strings_hierarchically([ki.key_string for ki in keys]))}"
    assert _cached(cache, expected_cache_key)

    # 4. Verify that calling get_dependencies_from_grid caches with deterministic key
    get_dependencies_from_grid(grid, "1A1", keys)
    cache_deps = cache_manager.get_cache("grid_dependencies")
    expected_cache_key_deps = f"grid_deps:{expected_hash}:1A1:{':'.join(sort_key_strings_hierarchically([ki.key_string for ki in keys]))}"
    assert _cached(cache_deps, expected_cache_key_deps)


def test_loaded_persistent_entries_keep_no_expiry(clear_cache):
    """Entries loaded from disk keep expiry=None and survive >600s cleanup cycles."""
    import gzip
    import os
    import pickle
    import cline_utils.dependency_system.utils.cache_manager as cm

    cache_path = os.path.join(cm.CACHE_DIR, "aggregation_v2_gi.pkl.gz")
    with gzip.open(cache_path, "wb") as f:
        pickle.dump(
            {
                "data": {"agg_v2_gi:k1": {("1A1", "1A2"): ("x", {"t.md"})}},
                "dependencies": {},
            },
            f,
        )

    cm.cache_manager._load_persistent_caches()
    loaded_cache = cm.cache_manager.caches["aggregation_v2_gi"]
    assert "agg_v2_gi:k1" in loaded_cache.data
    assert loaded_cache.data["agg_v2_gi:k1"][2] is None

    loaded_cache.cleanup_expired()
    assert "agg_v2_gi:k1" in loaded_cache.data


def test_pending_dealias_preserves_modified_flag(clear_cache, monkeypatch):
    """Trimming on load keeps modified=True across deferred project_symbol_map_data de-aliasing."""
    import gzip
    import os
    import pickle
    import cline_utils.dependency_system.utils.cache_manager as cm

    monkeypatch.setattr(cm, "dealias_data", lambda raw, _name: dict(raw))

    cache_path = os.path.join(cm.CACHE_DIR, "project_symbol_map_data.pkl.gz")
    raw_entries = {
        "project_symbol_map:100.0": {"a": 1},
        "project_symbol_map:200.0": {"b": 2},
        "project_symbol_map:300.0": {"c": 3},
        "project_symbol_map:missing": {"m": 0},
    }
    with gzip.open(cache_path, "wb") as f:
        pickle.dump({"data": raw_entries, "dependencies": {}}, f)

    cm.cache_manager._load_persistent_caches()
    loaded = cm.cache_manager.caches["project_symbol_map_data"]
    assert loaded.modified is True
    assert len(loaded.data) == 2

    rebuilt = cm.cache_manager.get_cache("project_symbol_map_data")
    assert rebuilt.modified is True
    assert set(rebuilt.data.keys()) == {
        "project_symbol_map:200.0",
        "project_symbol_map:300.0",
    }
    assert all(meta[2] is None for meta in rebuilt.data.values())


def test_deduplicate_loaded_entries_prefers_newest_timestamps(clear_cache):
    """':missing' passthrough keys and older schema versions must never displace newest valid entries."""
    symbol_map_raw = {
        "project_symbol_map:100.0": {"old": True},
        "project_symbol_map:200.0": {"mid": True},
        "project_symbol_map:missing": {"missing": True},
        "project_symbol_map:300.0": {"new": True},
    }
    dedup_sym = cache_manager._deduplicate_loaded_entries(
        "project_symbol_map_data", symbol_map_raw, max_size=2
    )
    assert dedup_sym == {
        "project_symbol_map:200.0": {"mid": True},
        "project_symbol_map:300.0": {"new": True},
    }

    file_analysis_raw = {
        "analyze_file:v2:H:/repo/a.py:999.0:False": {"v": "stale_v2_for_a"},
        "analyze_file:v2:H:/repo/deleted.py:500.0:False": {"v": "stale_v2_only"},
        "analyze_file:v3:H:/repo/a.py:0:False": {"v": "absent_mtime_zero"},
        "analyze_file:v3:H:/repo/a.py:100.0:False": {"v": 1},
        "analyze_file:v3:H:/repo/a.py:200.0:False": {"v": 2},
    }
    dedup_fa = cache_manager._deduplicate_loaded_entries(
        "file_analysis", file_analysis_raw, max_size=10
    )
    assert dedup_fa == {"analyze_file:v3:H:/repo/a.py:200.0:False": {"v": 2}}


def test_l1_max_size_capped_by_max_size_and_flush_coherence(clear_cache):
    """Caches with max_size < 10 cap l1_max_size to max_size and keep L1/L2 coherent on flush."""
    agg_cache = cache_manager.get_cache("aggregation_v2_gi")
    assert agg_cache.max_size == 1
    assert agg_cache.l1_max_size == 1

    sym_cache = cache_manager.get_cache("project_symbol_map_data")
    assert sym_cache.max_size == 2
    assert sym_cache.l1_max_size == 2

    sym_cache.set("project_symbol_map:100.0", {"v": 1})
    sym_cache.set("project_symbol_map:200.0", {"v": 2})
    sym_cache.set("project_symbol_map:300.0", {"v": 3})
    sym_cache.flush()

    assert len(sym_cache.data) <= 2
    assert len(sym_cache.l1_data) <= 2
    assert "project_symbol_map:300.0" in sym_cache.data
    assert set(sym_cache.l1_data.keys()).issubset(set(sym_cache.data.keys()))


def test_pending_dealias_preserves_raw_cache_on_dealias_error(clear_cache, monkeypatch):
    """If dealias_data raises unexpectedly, the pre-existing raw cache data is not wiped beforehand."""
    import gzip
    import os
    import pickle
    import cline_utils.dependency_system.utils.cache_manager as cm

    cache_path = os.path.join(cm.CACHE_DIR, "project_symbol_map_data.pkl.gz")
    with gzip.open(cache_path, "wb") as f:
        pickle.dump(
            {"data": {"project_symbol_map:100.0": {"1A1": {}}}, "dependencies": {}},
            f,
        )

    cm.cache_manager._load_persistent_caches()

    def boom_dealias(_raw, _name):
        raise RuntimeError("unexpected dealias failure")

    monkeypatch.setattr(cm, "dealias_data", boom_dealias)
    with pytest.raises(RuntimeError, match="unexpected dealias failure"):
        cm.cache_manager.get_cache("project_symbol_map_data")

    assert (
        "project_symbol_map:100.0"
        in cm.cache_manager.caches["project_symbol_map_data"].data
    )


def test_aggregate_all_dependencies_priority_and_origin_parity(
    clear_cache, monkeypatch
):
    """aggregate_all_dependencies resolves intra/inter-tracker priorities and merges origins."""
    from cline_utils.dependency_system.core.key_manager import KeyInfo
    import cline_utils.dependency_system.utils.tracker_utils as tu

    monkeypatch.setattr(tu, "runtime_aggregation_cache", None)

    ki1 = KeyInfo("1A1", "H:/repo/src/a.py", "H:/repo/src", 1, False)
    ki2 = KeyInfo("1A2", "H:/repo/src/b.py", "H:/repo/src", 1, False)
    ki3 = KeyInfo("1A3", "H:/repo/src/c.py", "H:/repo/src", 1, False)
    global_map = {ki.norm_path: ki for ki in (ki1, ki2, ki3)}
    pmi = {ki.norm_path: (ki.key_string, ki.key_string) for ki in (ki1, ki2, ki3)}

    fake_trackers = {
        "H:/repo/t1.md": {
            "definitions_ordered": [
                ("1A1", ki1.norm_path),
                ("1A2", ki2.norm_path),
                ("1A3", ki3.norm_path),
            ],
            "grid_headers_ordered": ["1A1", "1A2", "1A3"],
            # Row 0 (1A1): 'o', 's' to 1A2, '<' to 1A3
            # Row 1 (1A2): '>' to 1A1, 'o', 'p' to 1A3
            # Row 2 (1A3): '>' to 1A1, 'p' to 1A2, 'o'
            "grid_rows_ordered": [
                ("1A1", "os<"),
                ("1A2", ">op"),
                ("1A3", ">po"),
            ],
        },
        "H:/repo/t2.md": {
            "definitions_ordered": [
                ("1A1", ki1.norm_path),
                ("1A2", ki2.norm_path),
                ("1A3", ki3.norm_path),
            ],
            "grid_headers_ordered": ["1A1", "1A2", "1A3"],
            # Row 0 (1A1): 'o', 'x' to 1A2 (higher priority than 's'), '<' to 1A3 (same char -> union origins)
            "grid_rows_ordered": [
                ("1A1", "ox<"),
                ("1A2", "xop"),
                ("1A3", ">po"),
            ],
        },
    }

    monkeypatch.setattr(
        tu,
        "read_tracker_file_structured",
        lambda path: fake_trackers[path],
    )

    result = tu.aggregate_all_dependencies(
        {"H:/repo/t1.md", "H:/repo/t2.md"},
        pmi,
        global_map,
        show_progress=False,
    )

    # Higher priority 'x' in t2 overrides 's' in t1 for (1A1, 1A2)
    assert result[("1A1", "1A2")] == ("x", {"H:/repo/t2.md"})
    assert result[(ki1.norm_path, ki2.norm_path)] == ("x", {"H:/repo/t2.md"})

    # Identical char '<' in both t1 and t2 unions origin sets for (1A1, 1A3)
    assert result[("1A1", "1A3")] == ("<", {"H:/repo/t1.md", "H:/repo/t2.md"})
    assert result[(ki1.norm_path, ki3.norm_path)] == (
        "<",
        {"H:/repo/t1.md", "H:/repo/t2.md"},
    )


def test_decompress_cache_exception_fallback_and_wrapped(caplog, monkeypatch):
    """decompress() logs a warning and falls back to _decompress_raw on cache errors."""
    import logging
    import cline_utils.dependency_system.core.dependency_grid as dg

    assert dg.decompress.__wrapped__ is dg._decompress_raw  # type: ignore[attr-defined]

    def broken_cached(_s: str) -> str:
        raise RuntimeError("boom cache")

    monkeypatch.setattr(dg, "_decompress_cached", broken_cached)
    with caplog.at_level(logging.WARNING, logger=dg.logger.name):
        assert dg.decompress("n3p2o") == "nnnppo"

    assert any(
        "grid_decompress cache fallback triggered" in rec.message
        and rec.levelname == "WARNING"
        for rec in caplog.records
    )
