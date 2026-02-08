"""Vector data preparation: generation, writing, and loading of Lance datasets.

This module handles Step 1 of the Vector Search Pipeline — preparing a dataset
with a fixed-dimension vector column stored in Arrow FixedSizeList format.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)


def generate_vectors(
    num_vectors: int = 100_000,
    dimension: int = 128,
    dtype: str = "float32",
    seed: int = 42,
    num_categories: int = 10,
) -> pa.Table:
    """Generate a synthetic dataset with random vectors and metadata columns.

    Creates vectors drawn from a standard normal distribution along with
    integer IDs, categorical labels, and a random price column — useful
    for demonstrating filtered vector search.

    Args:
        num_vectors: Number of rows to generate.
        dimension: Dimensionality of each vector.
        dtype: NumPy dtype string for the vector values.
        seed: Random seed for reproducibility.
        num_categories: Number of distinct category labels.

    Returns:
        A PyArrow Table with columns: id, vector, category, price.
    """
    logger.info(
        "Generating %d vectors of dimension %d (dtype=%s, seed=%d)",
        num_vectors, dimension, dtype, seed,
    )
    rng = np.random.default_rng(seed)

    np_dtype = np.dtype(dtype)
    vectors = rng.standard_normal((num_vectors, dimension)).astype(np_dtype)

    ids = np.arange(num_vectors, dtype=np.int64)
    categories = [f"cat_{i % num_categories}" for i in range(num_vectors)]
    prices = rng.uniform(1.0, 1000.0, size=num_vectors).astype(np.float64)

    # Build FixedSizeList array for the vector column
    flat_values = pa.array(vectors.reshape(-1), type=pa.float32())
    vector_array = pa.FixedSizeListArray.from_arrays(flat_values, dimension)

    table = pa.table({
        "id": pa.array(ids, type=pa.int64()),
        "vector": vector_array,
        "category": pa.array(categories, type=pa.utf8()),
        "price": pa.array(prices, type=pa.float64()),
    })

    logger.info("Generated table with %d rows and schema: %s", table.num_rows, table.schema)
    return table


def write_lance_dataset(
    table: pa.Table,
    uri: str | Path,
    max_rows_per_group: int = 8192,
    max_rows_per_file: int = 1_048_576,
    overwrite: bool = True,
) -> lance.LanceDataset:
    """Write a PyArrow Table to a Lance dataset on disk.

    Args:
        table: The data to write.
        uri: Destination path for the Lance dataset.
        max_rows_per_group: Maximum rows per row group.
        max_rows_per_file: Maximum rows per data file.
        overwrite: If True, overwrite any existing dataset at uri.

    Returns:
        The newly created LanceDataset.
    """
    uri = str(uri)
    mode = "overwrite" if overwrite else "create"
    logger.info("Writing Lance dataset to %s (mode=%s, rows=%d)", uri, mode, table.num_rows)

    dataset = lance.write_dataset(
        table,
        uri,
        mode=mode,
        max_rows_per_group=max_rows_per_group,
        max_rows_per_file=max_rows_per_file,
    )

    logger.info(
        "Dataset written: %d rows, %d fragments, version %d",
        dataset.count_rows(), len(dataset.get_fragments()), dataset.version,
    )
    return dataset


def load_lance_dataset(uri: str | Path) -> lance.LanceDataset:
    """Open an existing Lance dataset.

    Args:
        uri: Path to the Lance dataset.

    Returns:
        The opened LanceDataset.

    Raises:
        FileNotFoundError: If the dataset does not exist.
    """
    uri_str = str(uri)
    if not Path(uri_str).exists():
        raise FileNotFoundError(f"Lance dataset not found at: {uri_str}")

    dataset = lance.dataset(uri_str)
    logger.info(
        "Loaded dataset from %s: %d rows, version %d",
        uri_str, dataset.count_rows(), dataset.version,
    )
    return dataset
