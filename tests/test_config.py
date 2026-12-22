from pathlib import Path

from finguard.config import get_settings


def test_settings_load():
    s = get_settings()
    assert s.model.name.startswith("Qwen/")
    assert s.retrieval.top_k > 0


def test_thresholds_in_valid_range():
    s = get_settings()
    assert 0 <= s.retrieval.min_similarity <= 1
    assert 0 <= s.scope.threshold <= 1


def test_chunk_overlap_smaller_than_size():
    s = get_settings()
    assert s.chunking.chunk_overlap < s.chunking.chunk_size


def test_paths_are_absolute():
    s = get_settings()
    assert Path(s.path("raw_data")).is_absolute()