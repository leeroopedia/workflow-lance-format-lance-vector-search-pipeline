#!/usr/bin/env python3
"""Run vector search queries against an indexed Lance dataset.

Usage:
    # Search with a random query vector
    python scripts/search.py --dataset data/vectors.lance --k 10 --nprobes 20

    # Search with a metadata filter
    python scripts/search.py --dataset data/vectors.lance --filter "category = 'cat_5'"

    # Search with refinement
    python scripts/search.py --dataset data/vectors.lance --refine-factor 10

    python scripts/search.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.prepare import load_lance_dataset
from src.search.filter import filtered_search
from src.search.query import vector_search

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
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to the Lance dataset.")
    parser.add_argument("--column", type=str, default="vector",
                        help="Vector column name.")
    parser.add_argument("--k", type=int, default=10,
                        help="Number of results to return.")
    parser.add_argument("--nprobes", type=int, default=10,
                        help="IVF partitions to probe.")
    parser.add_argument("--refine-factor", type=int, default=None,
                        help="Re-ranking refine factor.")
    parser.add_argument("--filter", type=str, default=None, dest="sql_filter",
                        help="SQL WHERE predicate for metadata filtering.")
    parser.add_argument("--prefilter", action="store_true",
                        help="Apply filter before ANN search (default: post-filter).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for generating a query vector.")
    args = parser.parse_args()

    dataset = load_lance_dataset(args.dataset)

    # Determine dimension from schema
    vec_field = dataset.schema.field(args.column)
    dimension = vec_field.type.list_size
    rng = np.random.default_rng(args.seed)
    query_vector = rng.standard_normal(dimension).astype(np.float32)

    if args.sql_filter:
        results = filtered_search(
            dataset, query_vector,
            sql_filter=args.sql_filter,
            column=args.column,
            k=args.k,
            nprobes=args.nprobes,
            refine_factor=args.refine_factor,
            prefilter=args.prefilter,
        )
    else:
        results = vector_search(
            dataset, query_vector,
            column=args.column,
            k=args.k,
            nprobes=args.nprobes,
            refine_factor=args.refine_factor,
        )

    print(results.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
