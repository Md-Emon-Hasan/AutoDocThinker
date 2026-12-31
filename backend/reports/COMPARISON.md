# Evaluation: what each change bought

Generated 2026-12-31 21:13 from
`reports/before/evaluation_results.json`, `reports/baseline/evaluation_results.json`, `reports/improved/evaluation_results.json`.
Every number is read from a snapshot a real run wrote; nothing here is
recomputed and nothing is typed by hand.

## Snapshots

| Property | before | baseline | improved |
|---|---|---|---|
| Commit | ec07db4 | 821bd56-dirty | ec07db4 |
| Embedding | -- | -- | sentence-transformers/all-MiniLM-L6-v2 |
| Reranker | -- | -- | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Index builds | 3 | 3 | 2 |
| Wall clock (s) | 5813.7 | 217.9 | 8003.9 |
| API calls | 0 | 0 | 0 |

> Measured in some snapshots but not all, so not compared here: fiqa.

---

## Results

### scifact

> ⚠ reranker pool depth was not recorded for ['before']; it predates that field being written into snapshots.

**Components**

| Component | before | baseline | improved |
|---|---|---|---|
| `embedding_model` | -- | hashing (offline stand-in) | sentence-transformers/all-MiniLM-L6-v2 |
| `rerank_candidates` | -- | 50 | 50 |
| `reranker_model` | -- | tfidf | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| `single_chunk_ratio` | -- | 3.0 | 3.0 |
| `stemmer` | -- | porter | porter |

**nDCG@10**

| Configuration | before | baseline | improved |
|---|---|---|---|
| Random (floor) | 0.0000 | 0.0000 | 0.0000 |
| BM25 only | 0.4175 | 0.6870 | 0.6870 |
| Dense only | 0.1845 ±0.0034 | 0.1802 ±0.0048 | 0.6401 |
| RRF hybrid | 0.3312 ±0.0040 | 0.4661 ±0.0017 | 0.7135 |
| RRF + rerank | 0.3522 ±0.0014 | 0.4180 ±0.0009 | 0.6920 ±0.0001 |

**What each step bought — nDCG@10**

| Configuration | before → baseline | verdict | baseline → improved | verdict | total |
|---|---|---|---|---|---|
| Random (floor) | +0.0000 | same | +0.0000 | same | -- |
| BM25 only | +0.2695 | better | +0.0000 | same | +64.6% |
| Dense only | -0.0043 | noise | +0.4599 | better | +246.8% |
| RRF hybrid | +0.1349 | better | +0.2474 | better | +115.4% |
| RRF + rerank | +0.0658 | better | +0.2740 | better | +96.5% |

**Recall@10**

| Configuration | before | baseline | improved |
|---|---|---|---|
| Random (floor) | 0.0000 | 0.0000 | 0.0000 |
| BM25 only | 0.4911 | 0.8237 | 0.8237 |
| Dense only | 0.2678 ±0.0058 | 0.2493 ±0.0084 | 0.7800 |
| RRF hybrid | 0.5194 ±0.0059 | 0.7176 ±0.0035 | 0.8527 |
| RRF + rerank | 0.4867 ±0.0019 | 0.5792 ±0.0019 | 0.8239 |

**What each step bought — Recall@10**

| Configuration | before → baseline | verdict | baseline → improved | verdict | total |
|---|---|---|---|---|---|
| Random (floor) | +0.0000 | same | +0.0000 | same | -- |
| BM25 only | +0.3326 | better | +0.0000 | same | +67.7% |
| Dense only | -0.0185 | noise | +0.5307 | better | +191.3% |
| RRF hybrid | +0.1982 | better | +0.1351 | better | +64.2% |
| RRF + rerank | +0.0925 | better | +0.2447 | better | +69.3% |

**Query latency p95 (ms)**

| Configuration | before | baseline | improved |
|---|---|---|---|
| Random (floor) | 0.1 | 0.0 | 0.0 |
| BM25 only | 378.7 | 233.1 | 50.6 |
| Dense only | 31.2 | 41.0 | 33.9 |
| RRF hybrid | 263.8 | 134.5 | 53.1 |
| RRF + rerank | 272.7 | 188.4 | 18,010.3 |

Measured noise floor (largest per-configuration σ on nDCG@10) — before: ±0.0040, baseline: ±0.0048, improved: ±0.0001.
A change smaller than twice the relevant σ is reported as `noise`, not as a win.
