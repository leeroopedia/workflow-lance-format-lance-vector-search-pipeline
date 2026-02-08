#!/usr/bin/env python3
"""Build or rebuild a vector index on an existing Lance dataset.

Usage:
    python scripts/build_index.py --dataset data/vectors.lance --config config/default.yaml
    python scripts/build_index.py --dataset data/vectors.lance --type IVF_PQ --partitions 256
    python scripts/build_index.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.prepare import load_lance_dataset
from src.indexing.builder import build_index
from src.indexing.config import IndexConfig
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
        "--dataset", type=str, required=True,
        help="Path to the Lance dataset.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config. If omitted, uses CLI flags or auto-config.",
    )
    parser.add_argument("--type", type=str, default=None, dest="index_type",
                        help="Index type: IVF_PQ, IVF_HNSW_SQ, IVF_FLAT.")
    parser.add_argument("--column", type=str, default="vector",
                        help="Vector column name.")
    parser.add_argument("--metric", type=str, default="L2",
                        help="Distance metric: L2, cosine, dot.")
    parser.add_argument("--partitions", type=int, default=None,
                        help="Number of IVF partitions.")
    parser.add_argument("--sub-vectors", type=int, default=None,
                        help="Number of PQ sub-vectors.")
    args = parser.parse_args()

    dataset = load_lance_dataset(args.dataset)

    if args.config:
        cfg = load_config(args.config)
        config = IndexConfig.from_dict(cfg.get("index", {}))
    else:
        # Derive from CLI flags or auto-configure
        overrides = {"column": args.column, "metric": args.metric}
        if args.index_type:
            overrides["index_type"] = args.index_type
        if args.partitions:
            overrides["num_partitions"] = args.partitions
        if args.sub_vectors:
            overrides["num_sub_vectors"] = args.sub_vectors

        # Determine dimension from schema
        schema = dataset.schema
        vec_field = schema.field(args.column)
        dimension = vec_field.type.list_size
        config = IndexConfig.auto(
            num_rows=dataset.count_rows(),
            dimension=dimension,
            **overrides,
        )

    dataset = build_index(dataset, config)
    logger.info("Index built. Dataset version: %d", dataset.version)


if __name__ == "__main__":
    main()
