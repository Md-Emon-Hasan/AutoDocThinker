from app.core.config import get_config


def needs_web_search(state: dict, threshold: float | None = None) -> bool:
    """Should this query fall back to a web search?

    The threshold defaults to the measured one (``crag_high_confidence``)
    rather than a literal, so that the number and the measurement that
    produced it stay in one place. See app/core/config.py for how 0.45
    was chosen and what it costs.
    """
    if threshold is None:
        threshold = get_config().crag_high_confidence
    return float(state.get("confidence", 0.0)) < threshold
