# Vector Database

A modular, pure-Python (NumPy-based) vector database built from scratch. It supports exact and approximate nearest neighbor (ANN) search, segment-based memory-mapped storage, metadata indexing & filtering, text auto-embedding, hybrid dense+sparse retrieval, reranking, atomic persistence, and observability utilities.

## Features

- **Multiple Vector Indexes**: Exact brute-force (`FlatIndex`), inverted file (`IVFIndex`), product quantization (`PQIndex`), hierarchical navigable small world graph (`HNSWIndex`), and automatic strategy switching (`AdaptiveIndex`).
- **Distance Metrics**: `l2` (Euclidean), `cosine`, and `dot` product.
- **Partitioning (Sharding)**: Logical partitions inside `VectorDB`, each backed by its own index sharing global vector and metadata storage.
- **Segment-Based Storage**: Fixed-size segments backed by in-memory NumPy arrays or disk-backed `np.memmap` files, with tombstone deletion support.
- **Metadata Indexing & Filtering**: Inverted `HashIndex` for O(1) equality lookups and `SortedIndex` for O(log N) range queries (`$gt`, `$lt`, `$gte`, `$lte`, `$eq`, `$ne`, `$in`).
- **Hybrid Retrieval & Reranking**: BM25 keyword search (`SparseIndex`), Reciprocal Rank Fusion (`HybridSearcher`), and two-stage exact distance reranking (`Reranker`).
- **Text Processing**: Deterministic `HashingEmbedder` (no ML model dependency), LRU `EmbeddingCache`, and sliding-window `Chunker`.
- **Atomic Persistence**: Safe directory snapshots (`config.json`, `vectors.npz`, `metadata.json`, `index.pkl`) via temporary directory writes.
- **Observability**: Function latency tracking (`LatencyMonitor` with p50/p95/avg/max) and ANN recall evaluation (`RecallEvaluator`).

## Architecture

```mermaid
flowchart TD
    User["User / Application"] --> DB["VectorDB (src/engine.py)"]
    DB --> Emb["Embedder & Cache (src/embeddings.py)"]
    DB --> Store["VectorStorage (src/storage.py)"]
    DB --> Meta["MetadataStore (src/storage.py)"]
    DB --> Part["Partitions (Dict of Indexes)"]
    DB --> Persist["PersistenceManager (src/persistence.py)"]

    Store --> Seg["Segments / memmap (src/segment.py)"]
    Meta --> MIdx["MetadataIndex: Hash & Sorted (src/indexes/metadata.py)"]

    Part --> Flat["FlatIndex"]
    Part --> IVF["IVFIndex (+ KMeans)"]
    Part --> PQ["PQIndex (+ ProductQuantizer)"]
    Part --> HNSW["HNSWIndex"]

    Hybrid["HybridSearcher (src/retrieval/hybrid.py)"] --> DB
    Hybrid --> Sparse["SparseIndex / BM25 (src/retrieval/sparse.py)"]
    Hybrid --> Rerank["Reranker (src/retrieval/rerank.py)"]
```

### Project Structure

```text
Vector-Database/
├── examples/
│   ├── benchmark.py          # Flat vs IVF speed and Recall@K benchmark
│   └── full_demo.py          # End-to-end demo (insert, filter, save/load, IVF)
├── src/
│   ├── engine.py             # Main VectorDB orchestration interface
│   ├── storage.py            # VectorStorage (segments/tombstones) & MetadataStore
│   ├── segment.py            # Fixed-size memory-mapped storage segments
│   ├── persistence.py        # Atomic save/load (config, vectors, metadata, index)
│   ├── metrics.py            # Distance/similarity metrics (l2, cosine, dot)
│   ├── filters.py            # Metadata filter evaluation helpers
│   ├── clustering.py         # K-Means clustering (used by IVF)
│   ├── quantization.py       # ProductQuantizer (used by PQIndex)
│   ├── embeddings.py         # BaseEmbedder, HashingEmbedder, EmbeddingCache, Chunker
│   ├── observability.py      # LatencyMonitor and RecallEvaluator
│   ├── utils.py              # Normalization and seeding helpers
│   ├── indexes/
│   │   ├── base.py           # Abstract BaseIndex interface
│   │   ├── flat.py           # Exact brute-force search
│   │   ├── ivf.py            # Inverted File Index (K-Means + n_probe)
│   │   ├── pq_index.py       # Product Quantization + ADC search
│   │   ├── hnsw.py           # HNSW hierarchical graph ANN search
│   │   ├── adaptive.py       # Auto-promotes FlatIndex -> HNSWIndex at threshold
│   │   └── metadata.py       # HashIndex & SortedIndex for metadata filtering
│   └── retrieval/
│       ├── sparse.py         # BM25 inverted index
│       ├── hybrid.py         # Dense + sparse fusion via Reciprocal Rank Fusion
│       └── rerank.py         # Exact two-stage reranking
├── tests/                    # Unit and integration tests
├── requirements.txt
└── README.md
```

## Supported Indexes

| Index | Class | Type | Key Parameters | Notes |
| --- | --- | --- | --- | --- |
| **Flat** | `FlatIndex` | Exact | `dimension`, `metric` | Brute-force search; 100% recall. |
| **IVF** | `IVFIndex` | Approximate | `n_clusters=100`, `n_probe=5`, `metric` | Clusters space via K-Means; searches closest `n_probe` clusters. Auto-trains in `VectorDB.add()` if initial batch `>= n_clusters`. |
| **PQ** | `PQIndex` | Compressed ANN | `m=8`, `n_bits=8`, `metric` | Compresses vectors to `uint8` codes using Product Quantization and searches via Asymmetric Distance Computation (ADC). Auto-trains if initial batch `>= 256`. |
| **HNSW** | `HNSWIndex` | Approximate (Graph) | `M=16`, `ef_construction=100`, `ef_search=50`, `metric` | Multi-layer navigable small world graph; shares global `VectorStorage` when used via `VectorDB`. |
| **Adaptive** | `AdaptiveIndex` | Hybrid Strategy | `dimension`, `metric`, `storage` | Starts as `FlatIndex` and automatically promotes to `HNSWIndex` once vector count reaches `THRESHOLD` (default `100` for demo). |
| **Metadata** | `MetadataIndex` | Filtering | `field`, `index_type` (`hash` / `sorted`) | Accelerates equality (`HashIndex`) and range (`SortedIndex`) filters. |
| **Sparse** | `SparseIndex` | Lexical (BM25) | `k1=1.5`, `b=0.75` | Tokenized inverted index for keyword search. |

> **Note:** `VectorDB` directly accepts `index_type` values `"flat"`, `"ivf"`, `"pq"`, and `"hnsw"`. `AdaptiveIndex`, `SparseIndex`, `HybridSearcher`, and `Reranker` are used directly from their modules.

## Installation

Requires Python 3.8+ and NumPy.

```bash
git clone https://github.com/Nikhil14022/Vector-Database.git
cd Vector-Database
pip install -r requirements.txt
```

## Usage Examples

### 1. Basic Vector Search & Metadata Filtering

```python
import numpy as np
from src.engine import VectorDB

dim = 128
db = VectorDB(dimension=dim, index_type="hnsw", metric="l2", M=16, ef_construction=100, ef_search=50)

vectors = np.random.rand(500, dim).astype(np.float32)
ids = [f"doc_{i}" for i in range(500)]
metadata = [
    {"category": ["A", "B", "C"][i % 3], "price": int(10 + (i % 190))}
    for i in range(500)
]

db.add(ids, vectors, metadata, partition="products")

query = np.random.rand(dim).astype(np.float32)
results = db.search(
    query,
    k=5,
    filters={"category": "A", "price": {"$lt": 100}},
    partition="products",
)

for r in results:
    print(r["id"], r["score"], r["distance"], r["metadata"])
```

Supported filter operators include direct equality, `$gt`, `$lt`, `$gte`, `$lte`, `$eq`, `$ne`, and `$in`.

### 2. Text Auto-Embedding & Caching

```python
from src.engine import VectorDB
from src.embeddings import HashingEmbedder, EmbeddingCache, Chunker

embedder = EmbeddingCache(HashingEmbedder(dimension=64), capacity=1000)
db = VectorDB(dimension=64, index_type="flat", metric="cosine", embedder=embedder)

chunker = Chunker(window_size=50, overlap=10)
texts = [
    "Vector databases enable fast semantic similarity search.",
    "HNSW builds a multi-layer graph for approximate nearest neighbors.",
    "BM25 provides strong lexical keyword matching.",
]
ids = ["d1", "d2", "d3"]

db.add_texts(texts, ids)
results = db.search("semantic graph search", k=2)
print(results)
```

### 3. Hybrid Search (Dense + BM25 via RRF)

```python
from src.engine import VectorDB
from src.embeddings import HashingEmbedder
from src.retrieval.sparse import SparseIndex
from src.retrieval.hybrid import HybridSearcher

embedder = HashingEmbedder(dimension=64)
db = VectorDB(dimension=64, index_type="flat", metric="l2", embedder=embedder)
sparse = SparseIndex()

docs = [
    ("d1", "Python vector database with HNSW and IVF indexing"),
    ("d2", "Fast approximate nearest neighbor search using product quantization"),
    ("d3", "Memory mapped segment storage for large vector collections"),
]

for doc_id, text in docs:
    sparse.add(doc_id, text)

db.add_texts([text for _, text in docs], [doc_id for doc_id, _ in docs])

searcher = HybridSearcher(db, sparse)
query_vec = embedder.embed_text("graph approximate search")
results = searcher.search(vector_query=query_vec, text_query="HNSW indexing", k=2, alpha=0.5)
print(results)
```

### 4. Persistence (Atomic Save & Load)

```python
db.save("my_vector_db")
reloaded = VectorDB.load("my_vector_db")
print(f"Loaded {reloaded.count()} vectors")
```

Saving writes a snapshot directory containing:
- `config.json` (version, dimension, metric, index type, parameters)
- `vectors.npz`
- `metadata.json`
- `index.pkl`

### 5. Segment-Based Memory-Mapped Storage

```python
import numpy as np
from src.storage import VectorStorage

storage = VectorStorage(
    dimension=128,
    initial_capacity=1000,
    use_memmap=True,
    memmap_path="data/segments",
)

vecs = np.random.rand(2500, 128).astype(np.float32)
ids = np.arange(2500)
storage.add(vecs, ids)  # Automatically creates 3 segments (1000, 1000, 500)
```

### 6. Observability (Latency & Recall)

```python
from src.observability import LatencyMonitor, RecallEvaluator

monitor = LatencyMonitor()

@monitor.measure
def run_query(q):
    return db.search(q, k=10)

# After running queries:
print(monitor.get_stats())  # {'p50': ..., 'p95': ..., 'avg': ..., 'max': ...}

# Evaluate ANN Recall@10 against brute force:
# recall = RecallEvaluator.compute_recall(index, vectors, ids, queries, k=10)
```

## Running Examples & Tests

Run the full demo and benchmark:

```bash
python examples/full_demo.py
python examples/benchmark.py
```

Run tests:

```bash
python -m unittest discover tests
```

Individual test scripts in `tests/` (such as `test_adaptive.py`, `test_embeddings.py`, `test_integrated_features.py`, `test_metadata.py`, `test_observability.py`, `test_retrieval_manual.py`, and `test_storage_segments.py`) can also be executed directly as Python scripts:

```bash
python tests/test_integrated_features.py
```
