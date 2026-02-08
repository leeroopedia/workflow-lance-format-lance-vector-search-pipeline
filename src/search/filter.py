"""Filtered and hybrid search.

This module handles Step 5 of the Vector Search Pipeline — applying
SQL predicate filters and column projections to refine vector search results.
Supports both pre-filtering (narrowing the search space before ANN) and
post-filtering (filtering after ANN).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import lance
import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)


def filtered_search(
    dataset: lance.LanceDataset,
    query_vector: np.ndarray | list[float],
    sql_filter: str,
    column: str = "vector",
    k: int = 10,
    nprobes: int = 10,
    refine_factor: int | None = None,
    prefilter: bool = False,
    columns: list[str] | None = None,
) -> pa.Table:
    """Run a vector search combined with a SQL metadata filter.

    This demonstrates Lance's ability to combine approximate nearest neighbor
    search with traditional SQL WHERE predicates. Pre-filtering narrows the
    candidate set before ANN search (accurate but potentially slower);
    post-filtering applies the predicate after retrieving ANN results
    (fast but may return fewer than *k* results).

    Args:
        dataset: Lance dataset with a vector index.
        query_vector: The query embedding.
        sql_filter: SQL WHERE clause, e.g. ``"category = 'cat_3' AND price > 100"``.
        column: Vector column name.
        k: Number of nearest neighbors.
        nprobes: IVF partitions to probe.
        refine_factor: Optional re-ranking factor.
        prefilter: If True, apply the filter before ANN search.
        columns: Optional column projection.

    Returns:
        Filtered search results as a PyArrow Table with ``_distance`` column.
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

    filter_mode = "pre-filter" if prefilter else "post-filter"
    logger.info(
        "Filtered search (%s): k=%d, nprobes=%d, filter='%s'",
        filter_mode, k, nprobes, sql_filter,
    )

    start = time.perf_counter()
    results = dataset.to_table(
        nearest=nearest,
        filter=sql_filter,
        prefilter=prefilter,
        columns=columns,
    )
    elapsed = time.perf_counter() - start

    logger.info(
        "Filtered search returned %d rows in %.4f seconds",
        results.num_rows, elapsed,
    )
    return results
