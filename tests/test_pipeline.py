"""Tests for the Lance Vector Search Pipeline.

Uses temporary directories so no persistent state is needed.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.data.prepare import generate_vectors, write_lance_dataset, load_lance_dataset
from src.indexing.builder import build_index
from src.indexing.config import IndexConfig
from src.search.filter import filtered_search
from src.search.query import vector_search


@pytest.fixture
def small_dataset(tmp_path: Path):
    """Create a small Lance dataset for testing."""
    table = generate_vectors(num_vectors=1000, dimension=32, seed=0, num_categories=5)
    ds = write_lance_dataset(table, tmp_path / "test.lance")
    return ds


class TestDataPreparation:
    def test_generate_vectors_shape(self):
        table = generate_vectors(num_vectors=100, dimension=64)
        assert table.num_rows == 100
        assert "vector" in table.column_names
        assert "id" in table.column_names
        assert "category" in table.column_names
        assert "price" in table.column_names

    def test_write_and_load(self, tmp_path: Path):
        table = generate_vectors(num_vectors=50, dimension=16)
        uri = tmp_path / "ds.lance"
        ds = write_lance_dataset(table, uri)
        assert ds.count_rows() == 50

        ds2 = load_lance_dataset(uri)
        assert ds2.count_rows() == 50


class TestIndexConfig:
    def test_from_dict(self):
        cfg = {
            "type": "IVF_PQ",
            "column": "vec",
            "metric": "cosine",
            "ivf": {"num_partitions": 128},
            "pq": {"num_sub_vectors": 8},
        }
        ic = IndexConfig.from_dict(cfg)
        assert ic.index_type == "IVF_PQ"
        assert ic.column == "vec"
        assert ic.metric == "cosine"
        assert ic.num_partitions == 128
        assert ic.num_sub_vectors == 8

    def test_auto_config(self):
        ic = IndexConfig.auto(num_rows=10000, dimension=64)
        assert ic.num_partitions == 100
        assert 64 % ic.num_sub_vectors == 0

    def test_invalid_index_type(self):
        with pytest.raises(ValueError, match="Unsupported index type"):
            IndexConfig(index_type="INVALID")

    def test_invalid_metric(self):
        with pytest.raises(ValueError, match="Unsupported metric"):
            IndexConfig(metric="hamming")


class TestVectorSearch:
    def test_search_without_index(self, small_dataset):
        """Lance supports brute-force search without an index."""
        rng = np.random.default_rng(0)
        q = rng.standard_normal(32).astype(np.float32)
        results = vector_search(small_dataset, q, k=5, nprobes=1)
        assert results.num_rows == 5
        assert "_distance" in results.column_names

    def test_search_with_index(self, small_dataset):
        config = IndexConfig.auto(
            num_rows=small_dataset.count_rows(),
            dimension=32,
            replace=True,
        )
        ds = build_index(small_dataset, config)

        rng = np.random.default_rng(1)
        q = rng.standard_normal(32).astype(np.float32)
        results = vector_search(ds, q, k=5, nprobes=5)
        assert results.num_rows == 5

    def test_filtered_search(self, small_dataset):
        rng = np.random.default_rng(2)
        q = rng.standard_normal(32).astype(np.float32)
        results = filtered_search(
            small_dataset, q,
            sql_filter="category = 'cat_0'",
            k=5, nprobes=1,
        )
        # All returned rows should satisfy the filter
        cats = results.column("category").to_pylist()
        assert all(c == "cat_0" for c in cats)
