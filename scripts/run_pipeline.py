#!/usr/bin/env python3
"""Run the full Lance Vector Search Pipeline end-to-end.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --help

Steps executed:
    1. Generate (or load) vector data
    2. Write data to a Lance dataset
    3. Build a vector index
    4. Run a sample nearest-neighbor query
    5. Run a filtered search query
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Ensure the project root is on sys.path so ``src`` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.prepare import generate_vectors, write_lance_dataset
from src.indexing.builder import build_index
from src.indexing.config import IndexConfig
from src.search.filter import filtered_search
from src.search.query import vector_search
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--skip-index", action="store_true",
        help="Skip index creation (use when the dataset already has an index).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    index_cfg = cfg.get("index", {})
    search_cfg = cfg.get("search", {})
    filter_cfg = cfg.get("filter", {})

    # --- Step 1 & 2: Prepare data and write dataset ---
    logger.info("=" * 60)
    logger.info("STEP 1-2: Data Preparation")
    logger.info("=" * 60)

    table = generate_vectors(
        num_vectors=data_cfg.get("num_vectors", 100_000),
        dimension=data_cfg.get("dimension", 128),
        dtype=data_cfg.get("dtype", "float32"),
    )

    uri = data_cfg.get("dataset_uri", "data/vectors.lance")
    dataset = write_lance_dataset(table, uri)

    # --- Step 3: Build index ---
    if not args.skip_index:
        logger.info("=" * 60)
        logger.info("STEP 3: Index Building")
        logger.info("=" * 60)

        config = IndexConfig.from_dict(index_cfg)
        dataset = build_index(dataset, config)
    else:
        logger.info("Skipping index creation (--skip-index)")

    # --- Step 4: Query execution ---
    logger.info("=" * 60)
    logger.info("STEP 4: Query Execution")
    logger.info("=" * 60)

    dimension = data_cfg.get("dimension", 128)
    rng = np.random.default_rng(99)
    query_vector = rng.standard_normal(dimension).astype(np.float32)

    results = vector_search(
        dataset,
        query_vector,
        column=index_cfg.get("column", "vector"),
        k=search_cfg.get("k", 10),
        nprobes=search_cfg.get("nprobes", 10),
        refine_factor=search_cfg.get("refine_factor"),
        columns=search_cfg.get("columns"),
    )
    logger.info("Top results:\n%s", results.to_pandas().to_string(index=False))

    # --- Step 5: Filtered search ---
    logger.info("=" * 60)
    logger.info("STEP 5: Filtered Search")
    logger.info("=" * 60)

    sql_predicate = filter_cfg.get("sql_predicate")
    if sql_predicate is None:
        sql_predicate = "category = 'cat_3' AND price > 100"

    filtered_results = filtered_search(
        dataset,
        query_vector,
        sql_filter=sql_predicate,
        column=index_cfg.get("column", "vector"),
        k=search_cfg.get("k", 10),
        nprobes=search_cfg.get("nprobes", 10),
        refine_factor=search_cfg.get("refine_factor"),
        prefilter=filter_cfg.get("prefilter", False),
    )
    logger.info("Filtered results:\n%s", filtered_results.to_pandas().to_string(index=False))

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
