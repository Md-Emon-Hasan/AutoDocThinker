# Evaluation — AutoDocThinker

Generated 2026-12-31 19:00 from
`reports/before/evaluation_results.json`
(commit `ec07db4`, Python 3.11.9,
seed 0, wall clock 5813.7s,
**0 API calls**).

Reproduce exactly this snapshot:

```bash
cd backend
python -m evals.run --tier 0 --datasets fiqa,scifact --repeats 3 --out reports/before
python -m evals.report --reports reports/before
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

Evaluation runs on two public BEIR benchmarks, both fixed in advance and both
reported: **SciFact** (scientific claims, a corpus where BM25 is known to be strong) and **FiQA-2018** (financial QA, where question and answer vocabulary diverge and lexical matching is weak). Reporting only the more flattering of the two would be cherry-picking, which is why the pair is chosen in code rather than after seeing the numbers.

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

### fiqa

| Property | Value |
|---|---|
| Documents | 57,638 |
| Chunks indexed | 78,145 |
| Scored queries | 648 |
| Relevant per query (mean / max) | 2.63 / 15 |
| Mean document length | 133 words |
| Empty documents (kept, as shipped) | 38 |
| Binary relevance judgements | True |
| Dense index builds | 3 |

Our BM25 baseline measures **0.1871** nDCG@10 against a published BEIR reference of **0.236**. The two agree closely, so the protocol is comparable.

**Retrieval quality**

| Configuration | nDCG@10 | Recall@10 | MRR | MAP | P@1 | HitRate@10 |
|---|---|---|---|---|---|---|
| Random (floor) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BM25 only (baseline) | 0.1871 | 0.2371 | 0.2396 | 0.1367 | 0.1790 | 0.3981 |
| Dense only | 0.0179 ±0.0011 | 0.0229 ±0.0024 | 0.0243 ±0.0011 | 0.0118 ±0.0007 | 0.0149 ±0.0009 | 0.0530 ±0.0032 |
| RRF hybrid | 0.1016 ±0.0005 | 0.1757 ±0.0022 | 0.1097 ±0.0016 | 0.0575 ±0.0007 | 0.0360 ±0.0024 | 0.3164 ±0.0015 |
| RRF + rerank (production) | 0.0551 ±0.0008 | 0.0806 ±0.0011 | 0.0671 ±0.0004 | 0.0359 ±0.0008 | 0.0381 ±0.0009 | 0.1574 ±0.0015 |

**What the averages hide**

| Configuration | Failure@10 | Rank p90 | Coverage | Routing AUC | Routing AUC (old) | p95 ms |
|---|---|---|---|---|---|---|
| Random (floor) | 1.0000 | 0.0 | 0.1065 | n/a | n/a | 0.0 |
| BM25 only (baseline) | 0.6019 | 7.0 | 0.0896 | 0.4940 | n/a | 1524.6 |
| Dense only | 0.9470 ±0.0032 | 9.0 ±1.0 | 0.0843 ±0.0002 | 0.6219 ±0.0198 | n/a | 64.2 ±8.1 |
| RRF hybrid | 0.6836 ±0.0015 | 9.0 | 0.0897 ±0.0001 | 0.5191 ±0.0093 | n/a | 1478.4 ±376.7 |
| RRF + rerank (production) | 0.8426 ±0.0015 | 8.7 ±0.6 | 0.0787 ±0.0002 | 0.5860 ±0.0049 | n/a | 1654.6 ±604.3 |

**Lift against the baseline**

| Configuration | Δ nDCG@10 | Relative | Verdict | Δ Recall@10 | Relative | Verdict |
|---|---|---|---|---|---|---|
| Random (floor) | -0.1871 | -100.0% | worse | -0.2371 | -100.0% | worse |
| Dense only | -0.1692 | -90.5% | worse | -0.2143 | -90.4% | worse |
| RRF hybrid | -0.0855 | -45.7% | worse | -0.0614 | -25.9% | worse |
| RRF + rerank (production) | -0.1319 | -70.5% | worse | -0.1565 | -66.0% | worse |

Reported identities on this dataset: `query_failure_rate@k` = `1 - hit_rate@k`.


### scifact

| Property | Value |
|---|---|
| Documents | 5,183 |
| Chunks indexed | 11,164 |
| Scored queries | 300 |
| Relevant per query (mean / max) | 1.13 / 5 |
| Mean document length | 215 words |
| Empty documents (kept, as shipped) | 0 |
| Binary relevance judgements | True |
| Dense index builds | 3 |

Our BM25 baseline measures **0.4175** nDCG@10 against a published BEIR reference of **0.665**. They differ by 0.248, which means this protocol is **not** directly comparable with the leaderboard -- see caveats.

**Retrieval quality**

| Configuration | nDCG@10 | Recall@10 | MRR | MAP | P@1 | HitRate@10 |
|---|---|---|---|---|---|---|
| Random (floor) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BM25 only (baseline) | 0.4175 | 0.4911 | 0.4022 | 0.3888 | 0.3400 | 0.5167 |
| Dense only | 0.1845 ±0.0034 | 0.2678 ±0.0058 | 0.1609 ±0.0028 | 0.1570 ±0.0029 | 0.1133 ±0.0033 | 0.2767 ±0.0058 |
| RRF hybrid | 0.3312 ±0.0040 | 0.5194 ±0.0059 | 0.2805 ±0.0044 | 0.2691 ±0.0031 | 0.1856 ±0.0051 | 0.5367 ±0.0067 |
| RRF + rerank (production) | 0.3522 ±0.0014 | 0.4867 ±0.0019 | 0.3156 ±0.0016 | 0.3063 ±0.0017 | 0.2356 ±0.0038 | 0.5056 ±0.0019 |

**What the averages hide**

| Configuration | Failure@10 | Rank p90 | Coverage | Routing AUC | Routing AUC (old) | p95 ms |
|---|---|---|---|---|---|---|
| Random (floor) | 1.0000 | 0.0 | 0.4430 | n/a | n/a | 0.1 |
| BM25 only (baseline) | 0.4833 | 5.0 | 0.3415 | 0.4620 | n/a | 378.7 |
| Dense only | 0.7233 ±0.0058 | 8.0 | 0.3729 ±0.0015 | 0.5479 ±0.0014 | n/a | 31.2 ±19.8 |
| RRF hybrid | 0.4633 ±0.0067 | 7.7 ±0.6 | 0.3742 ±0.0006 | 0.4722 ±0.0030 | n/a | 263.8 ±154.8 |
| RRF + rerank (production) | 0.4944 ±0.0019 | 7.3 ±0.6 | 0.3307 ±0.0015 | 0.5596 ±0.0155 | n/a | 272.7 ±117.2 |

**Lift against the baseline**

| Configuration | Δ nDCG@10 | Relative | Verdict | Δ Recall@10 | Relative | Verdict |
|---|---|---|---|---|---|---|
| Random (floor) | -0.4175 | -100.0% | worse | -0.4911 | -100.0% | worse |
| Dense only | -0.2329 | -55.8% | worse | -0.2233 | -45.5% | worse |
| RRF hybrid | -0.0862 | -20.7% | worse | +0.0284 | +5.8% | better |
| RRF + rerank (production) | -0.0653 | -15.6% | worse | -0.0044 | -0.9% | worse |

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
> - FiQA ships 38 documents with empty text, one of which is judged
>   relevant. They are kept rather than removed, because the published
>   reference numbers were computed over the corpus as shipped; the
>   affected query is unanswerable by any retriever.
> - The dense index is not bit-reproducible across rebuilds (see Protocol).
>   Differences within 2σ are not claims.
> - Published BEIR figures are quoted only as a sanity check on the protocol.
>   They were produced by other implementations and are not our results.
