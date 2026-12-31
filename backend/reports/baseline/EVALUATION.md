# Evaluation — AutoDocThinker

Generated 2026-12-31 19:00 from
`reports/baseline/evaluation_results.json`
(commit `ec07db4-dirty`, Python 3.11.9,
seed 0, wall clock 137.6s,
**0 API calls**).

Reproduce exactly this snapshot:

```bash
cd backend
python -m evals.run --tier 0 --datasets scifact --repeats 3 --profile baseline --out reports/baseline
python -m evals.report --reports reports/baseline
```

---

## Protocol

The system under test is the project's own retrieval stack, driven through its
real components: `HybridIndex` for BM25, `ChromaStore` for the dense leg,
`reciprocal_rank_fusion` for fusion and `RetrievalService` for the shipped
end-to-end path. The corpus is chunked by the production `ChunkOptimizer`, so
one judged document can yield several chunks; documents are ranked by the best
rank any of their chunks reached (MaxP) and scored at document level, which is
where the relevance judgements live.

This snapshot covers **scifact**. The shipped protocol fixes two BEIR benchmarks in advance -- SciFact and FiQA-2018 -- precisely so that the more flattering one cannot be chosen after the fact; a snapshot holding fewer than both is a partial run and is reported as one.

**Baselines.** Every number is reported against the simple things the
architecture claims to beat: a random ranking as the floor, and BM25 alone as
the baseline. The dense leg and the fusion step are then measured separately,
so any gain can be attributed to a specific component rather than to the stack
as a whole.

**Leakage.** Queries and relevance judgements are never indexed. Only corpus
text reaches the retriever.

**Metric conventions.** Ranks are 1-indexed. nDCG uses exponential gain
(`2**rel - 1`) with `1/log2(rank+1)` discount, normalised by the ideal ranking;
both datasets ship binary judgements, where this is identical to linear gain, so
the convention cannot move these numbers relative to published results. Unjudged
documents count as non-relevant. A query the retriever failed on is scored as a
miss, never skipped.

**Reproducibility and the noise floor.** ChromaDB's HNSW index is not
reproducible across builds: building twice over identical input produces
indexes that agree at the head of the ranking and diverge in the tail, and
chromadb 1.5.0 exposes no seed. Indexes are therefore persisted, which makes a
given snapshot exactly reproducible, and every dense-dependent configuration is
run over several independent builds. The resulting standard deviation is
reported as `±` and used as the noise floor: a difference smaller than 2σ is
reported as *within noise* rather than as an improvement.

---

## Results

### scifact

| Property | Value |
|---|---|
| Documents | 5,183 |
| Chunks indexed | 5,468 |
| Scored queries | 300 |
| Relevant per query (mean / max) | 1.13 / 5 |
| Mean document length | 215 words |
| Empty documents (kept, as shipped) | 0 |
| Binary relevance judgements | True |
| Dense index builds | 3 |

Our BM25 baseline measures **0.6870** nDCG@10 against a published BEIR reference of **0.665**. The two agree closely, so the protocol is comparable.

**Retrieval quality**

| Configuration | nDCG@10 | Recall@10 | MRR | MAP | P@1 | HitRate@10 |
|---|---|---|---|---|---|---|
| Random (floor) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BM25 only (baseline) | 0.6870 | 0.8237 | 0.6501 | 0.6377 | 0.5533 | 0.8433 |
| Dense only | 0.1802 ±0.0048 | 0.2493 ±0.0084 | 0.1625 ±0.0039 | 0.1566 ±0.0038 | 0.1233 ±0.0033 | 0.2556 ±0.0084 |
| RRF hybrid | 0.4661 ±0.0017 | 0.7176 ±0.0035 | 0.3944 ±0.0031 | 0.3834 ±0.0031 | 0.2644 ±0.0051 | 0.7344 ±0.0038 |
| RRF + rerank (production) | 0.4180 ±0.0009 | 0.5792 ±0.0019 | 0.3732 ±0.0011 | 0.3642 ±0.0010 | 0.2889 ±0.0019 | 0.5922 ±0.0019 |

**What the averages hide**

| Configuration | Failure@10 | Rank p90 | Coverage | Routing AUC | Routing AUC (old) | p95 ms |
|---|---|---|---|---|---|---|
| Random (floor) | 1.0000 | 0.0 | 0.4430 | n/a | n/a | 0.0 |
| BM25 only (baseline) | 0.1567 | 5.0 | 0.3930 | 0.8093 | 0.4901 | 55.0 |
| Dense only | 0.7444 ±0.0084 | 6.3 ±0.6 | 0.3580 ±0.0005 | 0.5000 | 0.4643 ±0.0180 | 31.7 ±4.1 |
| RRF hybrid | 0.2656 ±0.0038 | 7.3 ±0.6 | 0.3857 ±0.0004 | 0.7991 ±0.0021 | 0.5402 ±0.0066 | 64.1 ±3.1 |
| RRF + rerank (production) | 0.4078 ±0.0019 | 7.0 | 0.3442 ±0.0004 | 0.7389 ±0.0064 | 0.5076 ±0.0061 | 126.7 ±6.0 |

**Lift against the baseline**

| Configuration | Δ nDCG@10 | Relative | Verdict | Δ Recall@10 | Relative | Verdict |
|---|---|---|---|---|---|---|
| Random (floor) | -0.6870 | -100.0% | worse | -0.8237 | -100.0% | worse |
| Dense only | -0.5067 | -73.8% | worse | -0.5744 | -69.7% | worse |
| RRF hybrid | -0.2209 | -32.2% | worse | -0.1061 | -12.9% | worse |
| RRF + rerank (production) | -0.2690 | -39.2% | worse | -0.2445 | -29.7% | worse |

Reported identities on this dataset: `query_failure_rate@k` = `1 - hit_rate@k`.

---

## Caveats

> - Tier 0 measures **retrieval only**. Nothing here says anything about answer
>   quality, faithfulness, safety or cost; those are separate tiers.
> - The dense leg uses a hashing-trick embedding, not a trained sentence
>   embedding model. Measured on SciFact that scores 0.1802 nDCG@10 against
>   0.6401 for MiniLM, so these dense numbers describe a deliberate offline
>   stand-in and are the "before" half of a before/after comparison.
> - The reranker is TF-IDF, not a cross-encoder. Measured on BEIR FiQA it
>   cut nDCG@10 from 0.1016 to 0.0551, i.e. it makes the pipeline worse than
>   not reranking at all.
> - Only one benchmark was run in this snapshot. A single dataset cannot
>   show whether a result generalises; the shipped protocol measures two.
> - The dense index is not bit-reproducible across rebuilds (see Protocol).
>   Differences within 2σ are not claims.
> - Published BEIR figures are quoted only as a sanity check on the protocol.
>   They were produced by other implementations and are not our results.
