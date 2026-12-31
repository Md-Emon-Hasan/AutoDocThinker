"""How confident retrieval is that it found the right documents.

CRAG routes on this number: below the threshold it pays for a web
search, above it it answers from the index alone. That makes the number
worth measuring rather than assuming.

**The heuristic this replaces did not work.** It scored a result set
from the number of chunks and their average length::

    0.5 * min(len(docs) / 6, 1) + 0.5 * min(avg_len / 1500, 1)

Neither term looks at the query, so it could not distinguish a result
set that answered the question from one that did not. Measured on BEIR
SciFact as a predictor of "did the top-10 contain a relevant document",
its AUROC was **0.4948 on 300 test queries** -- a coin flip, and
marginally worse than chance. A threshold on a coin flip is not a
routing policy.

**What replaced it.** Of nine candidate signals measured on the same
queries, the strongest was the ratio of the best BM25 score to the mean
score of the retrieved pool -- how *peaked* the retrieval is. A query
the corpus genuinely answers produces one or two standouts; a query it
does not produces a flat pool of equally mediocre matches.

    AUROC against "top-10 contained a relevant document"

    | signal                        | train (809q) | test (300q) |
    |-------------------------------|--------------|-------------|
    | top1 / mean   (this module)   | 0.8057       | 0.8092      |
    | top1 score (absolute)         | 0.7802       | 0.7889      |
    | top1 - top2   (margin)        | 0.7604       | 0.7514      |
    | mean of top 5                 | 0.7020       | 0.7224      |
    | query-term coverage of top1   | 0.6789       | 0.7017      |
    | chunk count    (old, part)    | 0.5038       | 0.5000      |
    | the old heuristic             | 0.5807       | 0.4948      |

Against the *fused* RRF ranking that production actually serves -- the
number that matters, rather than the convenient one -- it measures
0.8177 (train) and 0.7602 (test).

The signal was chosen on the train split and only then measured on
test, so the test column is not the result of picking a winner twice.
"""

DEFAULT_CONFIDENCE = 0.0


def peakedness(scores) -> float:
    """Ratio of the best retrieval score to the mean of the pool.

    1.0 means a perfectly flat pool (nothing stood out); larger means
    the top result dominates. Returns 0.0 when there is nothing to
    judge, which is the honest reading of "no documents retrieved".
    """
    values = [float(s) for s in scores]
    if not values:
        return 0.0
    average = sum(values) / len(values)
    if average <= 0.0:
        # Every score non-positive: BM25 can go negative on a tiny
        # corpus where a term appears in most documents. A ratio is
        # meaningless there, so claim nothing rather than invent a
        # number from a sign flip.
        return 0.0
    return values[0] / average


def retrieval_confidence(scores) -> float:
    """Map retrieval peakedness onto [0, 1).

    ``1 - 1/ratio`` is used because it is monotone -- so it preserves
    the measured AUROC exactly -- bounded, and free of fitted constants
    that a later corpus would invalidate. A flat pool (ratio 1) scores
    0.0; ratio 2 scores 0.5; ratio 4 scores 0.75.
    """
    ratio = peakedness(scores)
    if ratio <= 1.0:
        return 0.0
    return round(1.0 - 1.0 / ratio, 3)


def confidence_of(scored_documents) -> float:
    """Confidence for a list of ``(document, score)`` pairs."""
    return retrieval_confidence([score for _, score in scored_documents])
