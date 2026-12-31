from app.core.config import get_config


def needs_web_search(state: dict, threshold: float | None = None) -> bool:
    """Should this query fall back to a web search?"""
    if threshold is None:
        threshold = get_config().crag_high_confidence
    return float(state.get("confidence", 0.0)) < threshold
