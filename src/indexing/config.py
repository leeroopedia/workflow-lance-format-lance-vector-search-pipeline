"""Index configuration for vector indices.

This module handles Step 2 of the Vector Search Pipeline — selecting and
configuring the vector index type (IVF_PQ, IVF_HNSW_SQ, IVF_FLAT) with
appropriate parameters for the dataset.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_INDEX_TYPES = {"IVF_PQ", "IVF_HNSW_SQ", "IVF_FLAT"}
SUPPORTED_METRICS = {"L2", "cosine", "dot"}


@dataclass
class IndexConfig:
    """Configuration for a Lance vector index.

    Attributes:
        index_type: The type of vector index to build.
        column: Name of the vector column to index.
        metric: Distance metric for similarity computation.
        num_partitions: Number of IVF clusters.
        num_sub_vectors: Number of PQ sub-vectors (IVF_PQ only).
        num_bits: Bits per quantized code.
        m: Max HNSW connections per node (IVF_HNSW_SQ only).
        ef_construction: HNSW construction search width (IVF_HNSW_SQ only).
        replace: Whether to replace an existing index.
    """

    index_type: str = "IVF_PQ"
    column: str = "vector"
    metric: str = "L2"
    num_partitions: int = 256
    num_sub_vectors: int = 16
    num_bits: int = 8
    m: int = 20
    ef_construction: int = 150
    replace: bool = True

    def __post_init__(self) -> None:
        if self.index_type not in SUPPORTED_INDEX_TYPES:
            raise ValueError(
                f"Unsupported index type '{self.index_type}'. "
                f"Choose from: {SUPPORTED_INDEX_TYPES}"
            )
        if self.metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric '{self.metric}'. "
                f"Choose from: {SUPPORTED_METRICS}"
            )

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> IndexConfig:
        """Build an IndexConfig from a configuration dictionary.

        Args:
            cfg: Dictionary with keys matching the YAML ``index:`` section.

        Returns:
            A validated IndexConfig instance.
        """
        ivf = cfg.get("ivf", {})
        pq = cfg.get("pq", {})
        hnsw = cfg.get("hnsw", {})
        sq = cfg.get("sq", {})

        return cls(
            index_type=cfg.get("type", "IVF_PQ"),
            column=cfg.get("column", "vector"),
            metric=cfg.get("metric", "L2"),
            num_partitions=ivf.get("num_partitions", 256),
            num_sub_vectors=pq.get("num_sub_vectors", 16),
            num_bits=pq.get("num_bits", sq.get("num_bits", 8)),
            m=hnsw.get("m", 20),
            ef_construction=hnsw.get("ef_construction", 150),
            replace=cfg.get("replace", True),
        )

    @classmethod
    def auto(cls, num_rows: int, dimension: int, **overrides: Any) -> IndexConfig:
        """Derive sensible defaults based on dataset characteristics.

        Uses the rule of thumb ``num_partitions = sqrt(num_rows)`` and selects
        IVF_PQ for large datasets or IVF_FLAT for small ones.

        Args:
            num_rows: Number of rows in the dataset.
            dimension: Vector dimensionality.
            **overrides: Explicit parameter overrides.

        Returns:
            An IndexConfig with automatically chosen parameters.
        """
        num_partitions = max(1, int(math.sqrt(num_rows)))
        # PQ sub-vectors must evenly divide the dimension
        num_sub_vectors = min(16, dimension)
        while dimension % num_sub_vectors != 0 and num_sub_vectors > 1:
            num_sub_vectors -= 1

        if num_rows < 10_000:
            index_type = "IVF_FLAT"
        else:
            index_type = "IVF_PQ"

        defaults = dict(
            index_type=index_type,
            num_partitions=num_partitions,
            num_sub_vectors=num_sub_vectors,
        )
        defaults.update(overrides)
        config = cls(**defaults)
        logger.info("Auto-configured index: %s", config)
        return config

    def to_create_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for ``dataset.create_index()``.

        Returns:
            Dictionary of keyword arguments.
        """
        kwargs: dict[str, Any] = {
            "metric": self.metric,
            "replace": self.replace,
        }

        if self.index_type == "IVF_PQ":
            kwargs["index_type"] = "IVF_PQ"
            kwargs["num_partitions"] = self.num_partitions
            kwargs["num_sub_vectors"] = self.num_sub_vectors
            kwargs["num_bits"] = self.num_bits
        elif self.index_type == "IVF_HNSW_SQ":
            kwargs["index_type"] = "IVF_HNSW_SQ"
            kwargs["num_partitions"] = self.num_partitions
        elif self.index_type == "IVF_FLAT":
            kwargs["index_type"] = "IVF_FLAT"
            kwargs["num_partitions"] = self.num_partitions

        return kwargs
