# Evaluation — AutoDocThinker

Generated 2026-12-31 19:00 from
`reports/improved/evaluation_results.json`
(commit `ec07db4`, Python 3.11.9,
seed 0, wall clock 8003.9s,
**0 API calls**).

Reproduce exactly this snapshot:

```bash
cd backend
python -m evals.run --tier 0 --datasets scifact --repeats 2 --profile improved --out reports/improved
python -m evals.report --reports reports/improved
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
| Dense index builds | 2 |

Our BM25 baseline measures **0.6870** nDCG@10 against a published BEIR reference of **0.665**. The two agree closely, so the protocol is comparable.

**Retrieval quality**

| Configuration | nDCG@10 | Recall@10 | MRR | MAP | P@1 | HitRate@10 |
|---|---|---|---|---|---|---|
| Random (floor) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BM25 only (baseline) | 0.6870 | 0.8237 | 0.6501 | 0.6377 | 0.5533 | 0.8433 |
| Dense only | 0.6401 | 0.7800 | 0.5992 | 0.5903 | 0.4967 | 0.7900 |
| RRF hybrid | 0.7135 | 0.8527 | 0.6764 | 0.6628 | 0.5800 | 0.8633 |
| RRF + rerank (production) | 0.6920 ±0.0001 | 0.8239 | 0.6588 ±0.0001 | 0.6443 ±0.0001 | 0.5767 | 0.8400 |

**What the averages hide**

| Configuration | Failure@10 | Rank p90 | Coverage | Routing AUC | Routing AUC (old) | p95 ms |
|---|---|---|---|---|---|---|
| Random (floor) | 1.0000 | 0.0 | 0.4430 | n/a | n/a | 0.0 |
| BM25 only (baseline) | 0.1567 | 5.0 | 0.3930 | 0.4901 | n/a | 50.6 |
| Dense only | 0.2100 | 4.0 | 0.3821 ±0.0001 | 0.5287 ±0.0001 | n/a | 33.9 ±30.1 |
| RRF hybrid | 0.1367 | 5.0 | 0.3923 ±0.0001 | 0.5292 ±0.0004 | n/a | 53.1 ±8.5 |
| RRF + rerank (production) | 0.1600 | 5.0 | 0.3797 | 0.5018 ±0.0005 | n/a | 18010.3 ±796.9 |

**Lift against the baseline**

| Configuration | Δ nDCG@10 | Relative | Verdict | Δ Recall@10 | Relative | Verdict |
|---|---|---|---|---|---|---|
| Random (floor) | -0.6870 | -100.0% | worse | -0.8237 | -100.0% | worse |
| Dense only | -0.0469 | -6.8% | worse | -0.0437 | -5.3% | worse |
| RRF hybrid | +0.0265 | +3.9% | better | +0.0291 | +3.5% | better |
| RRF + rerank (production) | +0.0050 | +0.7% | better | +0.0002 | +0.0% | better |

Reported identities on this dataset: `query_failure_rate@k` = `1 - hit_rate@k`.

---

## Caveats

> - Tier 0 measures **retrieval only**. Nothing here says anything about answer
>   quality, faithfulness, safety or cost; those are separate tiers.
> - The cross-encoder reranker improves on TF-IDF but still ranks *below*
>   plain RRF fusion (SciFact nDCG@10 0.6920 vs 0.7135) while costing about
>   18 s per query against RRF's 53 ms. It is measured here, and is not the
>   recommended production default.
> - Only one benchmark was run in this snapshot. A single dataset cannot
>   show whether a result generalises; the shipped protocol measures two.
> - The dense index is not bit-reproducible across rebuilds (see Protocol).
>   Differences within 2σ are not claims.
> - Published BEIR figures are quoted only as a sanity check on the protocol.
>   They were produced by other implementations and are not our results.
