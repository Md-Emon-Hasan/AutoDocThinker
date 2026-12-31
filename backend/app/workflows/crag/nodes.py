from app.core.config import get_config
from app.retrieval.confidence import DEFAULT_CONFIDENCE


def retrieve_node(state: dict, retrieval) -> dict:
    """Retrieve, and record the retrieval confidence.

    Captured here because fusion, reranking and compression all discard the
    scores; by ``evaluate_node`` only the documents survive.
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
    """Publish the retrieval confidence as the routing signal."""
    if not state.get("context_docs"):
        confidence = 0.0
    else:
        confidence = float(state.get("retrieval_confidence", DEFAULT_CONFIDENCE))
    return {**state, "confidence": round(confidence, 3)}


def web_search_node(state: dict, wiki) -> dict:
    """Add a web result and clear the low-confidence flag.

    The floor is the routing threshold itself, so a query cannot go round the
    fallback twice.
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
