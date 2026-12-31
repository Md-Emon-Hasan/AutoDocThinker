from app.core.config import get_config
from app.retrieval.confidence import DEFAULT_CONFIDENCE


def retrieve_node(state: dict, retrieval) -> dict:
    """Retrieve, and record how peaked the retrieval scores were.

    The confidence is captured here rather than derived later from
    ``context_docs``, because by then the scores are gone: fusion,
    reranking and compression all discard them, and what survives is a
    list of documents whose shape says nothing about match quality.
    That is precisely why the previous heuristic -- which saw only the
    surviving documents -- could not work.
    """
    metadata_filter = state.get("metadata_filter")
    confidence = DEFAULT_CONFIDENCE
    if hasattr(retrieval, "confidence"):
        confidence = retrieval.confidence(state["input"], metadata_filter)
    return {
        **state,
        "context_docs": retrieval.retrieve(state["input"], 6, metadata_filter),
        "retrieval_confidence": confidence,
    }


def evaluate_node(state: dict) -> dict:
    """Publish the retrieval confidence as the routing signal.

    Retrieving nothing is scored 0.0 regardless: a confident-looking
    score over an empty result set would route an unanswerable query
    straight to the answer node.
    """
    if not state.get("context_docs"):
        confidence = 0.0
    else:
        confidence = float(state.get("retrieval_confidence", DEFAULT_CONFIDENCE))
    return {**state, "confidence": round(confidence, 3)}


def web_search_node(state: dict, wiki) -> dict:
    """Add a web result and mark the query as no longer low-confidence.

    The floor is the routing threshold itself, so that a query cannot
    be sent round the fallback twice; reading it from configuration
    keeps it in step with the threshold instead of drifting when that
    is retuned.
    """
    wiki_doc = wiki.search(state["input"])
    docs = [*state.get("context_docs", []), wiki_doc]
    return {
        **state,
        "context_docs": docs,
        "confidence": max(
            state.get("confidence", 0.0), get_config().crag_high_confidence
        ),
    }


def answer_node(state: dict, llm, domain_profile) -> dict:
    docs = state.get("context_docs", [])[:8]
    context, sources = state["formatter"](docs)
    return {
        **state,
        "context_docs": docs,
        "sources": sources,
        "answer": llm.answer(state["input"], context, domain_profile.system_prompt),
    }
