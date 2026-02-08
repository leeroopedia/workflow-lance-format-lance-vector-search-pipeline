"""Vector index building.

This module handles Step 3 of the Vector Search Pipeline — training and
building the configured vector index on a Lance dataset. Index training
samples data for centroid estimation, partitions vectors into IVF clusters,
and encodes vectors with the chosen quantization scheme.
"""

from __future__ import annotations

import logging
import time

import lance

from src.indexing.config import IndexConfig

logger = logging.getLogger(__name__)


def build_index(
    dataset: lance.LanceDataset,
    config: IndexConfig,
) -> lance.LanceDataset:
    """Build a vector index on the dataset.

    Calls ``dataset.create_index()`` with the parameters from *config*.
    After building, the dataset is refreshed to the latest version so
    subsequent queries can use the new index.

    Args:
        dataset: An open Lance dataset containing the vector column.
        config: Index configuration specifying type and parameters.

    Returns:
        The dataset (reopened at the post-index version).
    """
    column = config.column
    kwargs = config.to_create_kwargs()
    index_type = kwargs.pop("index_type")

    logger.info(
        "Building %s index on column '%s' (metric=%s, partitions=%d)",
        index_type, column, config.metric, config.num_partitions,
    )
    logger.info("Index parameters: %s", kwargs)

    start = time.perf_counter()
    dataset.create_index(column, index_type=index_type, **kwargs)
    elapsed = time.perf_counter() - start

    logger.info("Index built in %.2f seconds", elapsed)

    # Reopen to pick up the new index version
    dataset = lance.dataset(dataset.uri)
    indices = dataset.list_indices()
    logger.info("Dataset now has %d index(es): %s", len(indices), indices)

    return dataset
