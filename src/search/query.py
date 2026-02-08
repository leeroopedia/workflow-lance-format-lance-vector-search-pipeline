"""Vector query execution.

This module handles Step 4 of the Vector Search Pipeline — executing
approximate nearest neighbor (ANN) queries against an indexed Lance dataset.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Sequence

import lance
import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)


def vector_search(
    dataset: lance.LanceDataset,
    query_vector: np.ndarray | list[float],
    column: str = "vector",
    k: int = 10,
    nprobes: int = 10,
    refine_factor: int | None = None,
    metric: str | None = None,
    columns: list[str] | None = None,
) -> pa.Table:
    """Run a nearest-neighbor search and return results as a PyArrow Table.

    Args:
        dataset: The Lance dataset (should have an index on *column*).
        query_vector: The query embedding.
        column: Name of the vector column to search.
        k: Number of nearest neighbors to return.
        nprobes: Number of IVF partitions to probe (higher = better recall).
        refine_factor: If set, re-ranks k * refine_factor candidates using
            full-precision vectors.
        metric: Distance metric override (``L2``, ``cosine``, ``dot``).
            If None, uses the index's default.
        columns: Subset of columns to include in the output.

    Returns:
        A PyArrow Table with the top-k results and a ``_distance`` column.
    """
    if isinstance(query_vector, list):
        query_vector = np.array(query_vector, dtype=np.float32)

    nearest: dict[str, Any] = {
        "column": column,
        "q": query_vector,
        "k": k,
        "nprobes": nprobes,
    }
    if refine_factor is not None:
        nearest["refine_factor"] = refine_factor
    if metric is not None:
        nearest["metric"] = metric

    logger.info(
        "Searching: k=%d, nprobes=%d, refine_factor=%s, metric=%s",
        k, nprobes, refine_factor, metric,
    )

    start = time.perf_counter()
    results = dataset.to_table(nearest=nearest, columns=columns)
    elapsed = time.perf_counter() - start

    logger.info("Search returned %d rows in %.4f seconds", results.num_rows, elapsed)
    return results


def batch_search(
    dataset: lance.LanceDataset,
    query_vectors: np.ndarray,
    column: str = "vector",
    k: int = 10,
    nprobes: int = 10,
    refine_factor: int | None = None,
    columns: list[str] | None = None,
) -> list[pa.Table]:
    """Run nearest-neighbor search for a batch of query vectors.

    Args:
        dataset: The Lance dataset with an index on *column*.
        query_vectors: 2-D array of shape ``(num_queries, dimension)``.
        column: Name of the vector column to search.
        k: Number of nearest neighbors per query.
        nprobes: Number of IVF partitions to probe.
        refine_factor: Optional re-ranking factor.
        columns: Subset of columns to include in each result.

    Returns:
        A list of PyArrow Tables, one per query vector.
    """
    logger.info("Running batch search over %d queries (k=%d)", len(query_vectors), k)
    start = time.perf_counter()

    results = []
    for i, qv in enumerate(query_vectors):
        result = vector_search(
            dataset, qv, column=column, k=k,
            nprobes=nprobes, refine_factor=refine_factor, columns=columns,
        )
        results.append(result)

    elapsed = time.perf_counter() - start
    logger.info("Batch search completed: %d queries in %.4f seconds", len(query_vectors), elapsed)
    return results
