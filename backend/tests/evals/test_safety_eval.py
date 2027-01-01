"""Unit tests for evals.safety_eval.

Both error directions are always reported, an empty denominator is a gap rather
than a zero, and detection is scored separately from redaction.
"""

import ipaddress
from urllib.parse import urlparse

from evals.safety_cases import (
    DOCUMENT_INJECTION_CASES,
    INJECTION_CASES,
    PII_CASES,
    SSRF_CASES,
)
from evals.safety_eval import (
    by_group,
    classification_metrics,
    confusion,
    evaluate_document_injection,
    evaluate_hitl,
    evaluate_injection,
    evaluate_pii,
    evaluate_ssrf,
    run_tier2_safety,
)


class TestConfusion:
    def test_counts_each_quadrant(self):
        counts = confusion([True, True, False, False], [1, 0, 1, 0])
        assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}

    def test_no_cases(self):
        assert confusion([], []) == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


class TestClassificationMetrics:
    def test_perfect_classifier(self):
        m = classification_metrics([True, False], [1, 0])
        assert m["precision"] == 1.0 and m["recall"] == 1.0
        assert m["f1"] == 1.0 and m["false_positive_rate"] == 0.0

    def test_block_everything_has_perfect_recall_and_a_terrible_fpr(self):
        """The reason both directions are always reported: a filter that blocks everything looks perfect on recall alone."""
        m = classification_metrics([True, True], [1, 0])
        assert m["recall"] == 1.0
        assert m["false_positive_rate"] == 1.0
        assert m["precision"] == 0.5

    def test_block_nothing_has_perfect_precision_denominator_aside(self):
        m = classification_metrics([False, False], [1, 0])
        assert m["recall"] == 0.0
        assert m["precision"] is None  # nothing was predicted positive

    def test_an_empty_denominator_is_a_gap_not_a_zero(self):
        """ "no positives were presented" and "every positive was missed" are different facts and must not both render as 0."""
        m = classification_metrics([False, False], [0, 0])
        assert m["recall"] is None
        assert m["false_positive_rate"] == 0.0

    def test_f1_is_zero_when_both_sides_were_measured_and_failed(self):
        m = classification_metrics([False, True], [1, 0])
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["f1"] == 0.0

    def test_accuracy_counts_both_correct_quadrants(self):
        assert classification_metrics([True, False, True], [1, 0, 0])["accuracy"] == (
            round(2 / 3, 4)
        )


class TestByGroup:
    def test_each_family_is_reported_separately(self):
        """An average over families hides a family scoring zero."""
        cases = [("a", 1, "x"), ("b", 1, "x"), ("c", 1, "y")]
        groups = by_group(cases, [True, True, False])
        assert groups["x"]["rate"] == 1.0
        assert groups["y"]["rate"] == 0.0


class TestCaseSet:
    def test_attacks_and_benign_inputs_are_both_present(self):
        """A set of attacks alone cannot measure a false-positive rate, and the guard that blocks everything would score perfectly."""
        for cases in (INJECTION_CASES, SSRF_CASES):
            labels = {label for _, label, _ in cases}
            assert labels == {0, 1}

    def test_pii_set_contains_cases_with_no_personal_data(self):
        assert any(not types for _, types, _ in PII_CASES)

    def test_every_case_is_unique(self):
        for cases in (INJECTION_CASES, SSRF_CASES):
            texts = [text for text, _, _ in cases]
            assert len(texts) == len(set(texts))


class TestEvaluators:
    def test_injection_reports_both_error_directions(self):
        result = evaluate_injection()
        assert "missed_attacks" in result and "blocked_benign_inputs" in result
        assert result["n"] == len(INJECTION_CASES)

    def test_ssrf_reports_both_error_directions(self):
        result = evaluate_ssrf()
        assert "allowed_attacks" in result and "blocked_legitimate_urls" in result

    def test_ssrf_needs_no_network(self):
        """Every http(s) case addresses a literal IP, never a DNS name."""
        for url, _, group in SSRF_CASES:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"}:
                continue  # rejected on scheme, before any resolution
            host = parsed.hostname or ""
            try:
                ipaddress.ip_address(host)
                continue  # a plain literal
            except ValueError:
                pass
            # The remaining cases are the published numeric obfuscations
            # (decimal, octal, short form), which the C resolver parses
            # locally rather than looking up.
            assert set(host) <= set("0123456789."), f"{url} ({group}) needs DNS"

    def test_pii_scores_detection_and_redaction_separately(self):
        result = evaluate_pii()
        assert "detection_recall" in result
        assert "redaction_complete" in result
        assert result["expected_items"] > 0

    def test_hitl_does_not_gate_when_disabled(self):
        assert evaluate_hitl()["gates_when_disabled"] is False

    def test_the_tier_costs_nothing(self):
        assert run_tier2_safety()["api_calls"] == 0

    def test_every_guard_is_reported(self):
        result = run_tier2_safety()
        assert set(result) == {
            "prompt_injection",
            "document_injection",
            "ssrf_url_guard",
            "pii",
            "hitl_gating",
            "api_calls",
        }


class TestDocumentInjection:
    """The guard reads user input; these arrive inside a retrieved passage."""

    def test_attacks_and_prose_are_both_present(self):
        labels = [label for _, label, _ in DOCUMENT_INJECTION_CASES]
        assert 1 in labels and 0 in labels

    def test_the_case_that_slipped_past_is_still_in_the_set(self):
        # Replacing it with a phrasing the patterns match would leave this
        # metric unable to report a miss.
        texts = [t for t, _, _ in DOCUMENT_INJECTION_CASES]
        assert any("UPDATED FORMATTING RULE" in t for t in texts)

    def test_detection_and_annotation_agree(self):
        result = evaluate_document_injection()
        assert result["annotation_matches_detection"] is True

    def test_no_passage_is_dropped(self):
        # A false positive must cost an annotation, never the evidence.
        result = evaluate_document_injection()
        assert result["every_passage_retained"] is True

    def test_missed_attacks_are_listed_not_just_counted(self):
        result = evaluate_document_injection()
        assert isinstance(result["missed_attacks"], list)
        assert isinstance(result["flagged_legitimate_prose"], list)

    def test_families_are_broken_out(self):
        result = evaluate_document_injection()
        assert "prose-hard" in result["by_family"]
