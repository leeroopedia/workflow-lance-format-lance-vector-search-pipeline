# Lance Vector Search Pipeline

> Build vector indices and run approximate nearest neighbor (ANN) search with metadata filtering on Lance datasets.

## Overview

### What is this?

A complete, runnable pipeline that demonstrates how to store vector embeddings in the Lance columnar format, build high-performance vector indices, and execute similarity search queries. It covers every step from data preparation through index construction to filtered query execution.

### Why use this?

Vector similarity search is central to recommendation systems, semantic search, image retrieval, and Retrieval-Augmented Generation (RAG). Setting up an efficient ANN search system typically requires choosing an index type, tuning clustering and quantization parameters, and understanding how filtering interacts with approximate search. This pipeline provides a working reference for all of those steps using Lance's native vector indexing.

### When to use this?

Use this workflow when you have (or plan to generate) vector embeddings and need fast approximate nearest neighbor search with optional metadata filtering.

**Example use cases:**
- Semantic search over document embeddings
- Image or audio similarity retrieval
- RAG pipelines that retrieve context chunks by embedding similarity
- Recommendation systems based on user/item embeddings
- Benchmarking recall and latency of different index configurations

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lance-format-lance-vector-search-pipeline.git
cd workflow-lance-format-lance-vector-search-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline: generate data, build index, search, filtered search
python scripts/run_pipeline.py --config config/default.yaml
```

---

## Project Structure

```
workflow-lance-format-lance-vector-search-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Pipeline parameters (index type, search tuning)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── prepare.py            # Vector generation, Lance dataset I/O
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── config.py             # Index type selection and parameter validation
│   │   └── builder.py            # Index training and building
│   ├── search/
│   │   ├── __init__.py
│   │   ├── query.py              # ANN query execution
│   │   └── filter.py             # SQL-predicate filtered search
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML configuration loader
├── scripts/
│   ├── run_pipeline.py           # End-to-end pipeline entry point
│   ├── build_index.py            # Standalone index builder
│   └── search.py                 # Standalone search CLI
└── tests/
    ├── __init__.py
    └── test_pipeline.py          # Unit and integration tests
```

**Why this structure?** The pipeline has three distinct stages — data preparation, index construction, and search — so each gets its own module under `src/`. The `scripts/` directory provides separate entry points for running the full pipeline or individual stages. Configuration is isolated in `config/` so experiments with different parameters only require editing a YAML file.

---

## Configuration

All parameters live in `config/default.yaml`. Copy it to create experiment-specific configs.

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `data.num_vectors` | Number of vectors to generate | `100000` |
| `data.dimension` | Embedding dimensionality | `128` |
| `data.dataset_uri` | Output Lance dataset path | `data/vectors.lance` |
| `index.type` | Index algorithm | `IVF_PQ` |
| `index.metric` | Distance metric | `L2` |
| `index.ivf.num_partitions` | IVF cluster count | `256` |
| `index.pq.num_sub_vectors` | PQ sub-vector count | `16` |
| `search.k` | Neighbors to return | `10` |
| `search.nprobes` | IVF partitions to probe | `10` |
| `search.refine_factor` | Re-ranking factor | `5` |
| `filter.prefilter` | Filter before or after ANN | `false` |
| `filter.sql_predicate` | SQL WHERE clause | `null` |

### Index Types

| Type | Best For | Trade-off |
|------|----------|-----------|
| `IVF_PQ` | Large datasets (1M+ vectors) | Low memory, good recall |
| `IVF_HNSW_SQ` | Balanced recall and speed | Higher memory, excellent recall |
| `IVF_FLAT` | Small datasets or exact search | High memory, perfect recall |

---

## Detailed Usage

### Step-by-Step Guide

**1. Generate and write vector data**

The pipeline generates synthetic vectors with metadata columns (`id`, `category`, `price`) for demonstrating filtered search. In production, replace this with your own embeddings.

```bash
python scripts/run_pipeline.py --config config/default.yaml
```

**2. Build an index separately**

If you already have a dataset and want to (re)build an index:

```bash
# From config file
python scripts/build_index.py --dataset data/vectors.lance --config config/default.yaml

# With explicit parameters
python scripts/build_index.py --dataset data/vectors.lance \
    --type IVF_PQ --partitions 512 --sub-vectors 16 --metric cosine
```

**3. Run search queries**

```bash
# Basic nearest-neighbor search
python scripts/search.py --dataset data/vectors.lance --k 10 --nprobes 20

# With metadata filtering
python scripts/search.py --dataset data/vectors.lance \
    --filter "category = 'cat_3' AND price > 100"

# With refinement for higher recall
python scripts/search.py --dataset data/vectors.lance --refine-factor 10
```

### Advanced Options

- **Pre-filtering vs. post-filtering**: Use `--prefilter` to narrow the candidate set before ANN search. This guarantees the filter is satisfied but may be slower. Post-filtering (the default) runs ANN first and filters afterward — faster but may return fewer than `k` results.
- **Auto-configuration**: When no config file is provided, `build_index.py` uses `IndexConfig.auto()` to derive `num_partitions = sqrt(num_rows)` and pick appropriate defaults.
- **Batch search**: Import `batch_search` from `src.search.query` for programmatic multi-query workloads.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

```bash
# Format
black src/ scripts/ tests/
# Lint
ruff check src/ scripts/ tests/
```

---

## Pipeline Steps (Reference)

| Step | Module | Description |
|------|--------|-------------|
| 1. Vector Data Preparation | `src/data/prepare.py` | Generate or load vectors as Arrow FixedSizeList columns |
| 2. Index Configuration | `src/indexing/config.py` | Select index type (IVF_PQ, IVF_HNSW_SQ, IVF_FLAT) and set parameters |
| 3. Index Training & Building | `src/indexing/builder.py` | Train centroids, partition vectors, build quantization codebooks |
| 4. Query Execution | `src/search/query.py` | Run top-k ANN queries with configurable nprobes and refinement |
| 5. Filtering & Refinement | `src/search/filter.py` | Combine ANN search with SQL WHERE predicates |

---

## References

- [Lance format repository](https://github.com/lancedb/lance)
- [Lance vector search guide](https://lancedb.github.io/lance/quickstart/vector-search/)
- [Lance vector index format specification](https://lancedb.github.io/lance/format/table/index/vector/)
- [LanceDB documentation](https://lancedb.github.io/lancedb/)

---

## License

MIT
