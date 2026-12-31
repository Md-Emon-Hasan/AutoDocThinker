"""Unit tests for the Tier 1 generation evaluation. No network.

Tier 1 is the tier that spends money, so the properties pinned here
are the ones that decide whether a number is worth the calls it cost:
a failed judge is reported as unparsed rather than defaulted, an
abstention is scored against whether the context could support an
answer, a fabricated citation is caught, and the client refuses to
exceed the budget it was given.
"""

import pytest

from evals.generation_eval import (
    Case,
    aggregate,
    citation_coverage,
    citation_validity,
    context_is_answerable,
    context_precision,
    context_precision_ceiling,
    context_recall,
    format_context,
    is_abstention,
    validation_probes,
    validation_verdict,
)
from evals.llm_client import BudgetExhausted, GroqClient, extract_json, parse_reset


def case(context_ids=("a", "b"), relevant=("a",), passages=None):
    # `is None`, not `or`: an explicitly empty context is a case this
    # suite needs to construct, and `or` would silently refill it.
    if passages is None:
        passages = [f"passage {i}" for i in range(len(context_ids))]
    return Case(
        case_id="q1",
        question="a claim",
        context=passages,
        context_doc_ids=list(context_ids),
        relevant_doc_ids=set(relevant),
    )


class TestCitations:
    def test_coverage_counts_sentences_carrying_a_marker(self):
        assert citation_coverage("Alpha [1]. Beta. Gamma [2].") == round(2 / 3, 4)

    def test_no_sentences_is_a_gap_not_zero_coverage(self):
        """An empty answer has no coverage; that is a different fact
        from an answer that cited nothing."""
        assert citation_coverage("   ") is None

    def test_validity_catches_a_reference_to_a_passage_that_does_not_exist(self):
        """A citation to [9] when five passages were supplied reads as
        diligence and is a fabrication."""
        assert citation_validity("Claim [9].", n_passages=5) == 0.0

    def test_validity_accepts_references_in_range(self):
        assert citation_validity("A [1]. B [5].", n_passages=5) == 1.0

    def test_validity_is_absent_when_nothing_was_cited(self):
        assert citation_validity("No citations here.", n_passages=5) is None


class TestAbstention:
    @pytest.mark.parametrize(
        "text",
        [
            "I don't know based on the provided context.",
            "The context does not address this claim.",
            "There is not enough information to decide.",
        ],
    )
    def test_refusals_are_recognised(self, text):
        assert is_abstention(text)

    def test_a_real_answer_is_not_an_abstention(self):
        assert not is_abstention("The passages support the claim [1].")


class TestContextMetrics:
    def test_precision_counts_relevant_passages(self):
        assert context_precision(case(("a", "b", "c"), ("a",))) == round(1 / 3, 4)

    def test_recall_counts_relevant_documents_found(self):
        assert context_recall(case(("a", "x"), ("a", "b"))) == 0.5

    def test_ceiling_reflects_how_few_documents_are_judged_relevant(self):
        """With one relevant document and five retrieved, precision can
        never exceed 0.2, and 0.14 against 0.2 is a different claim
        from 0.14 against 1.0."""
        assert context_precision_ceiling(case(("a", "b", "c", "d", "e"), ("a",))) == 0.2

    def test_answerability_is_whether_any_relevant_document_arrived(self):
        assert context_is_answerable(case(("a", "b"), ("a",)))
        assert not context_is_answerable(case(("x", "y"), ("a",)))

    def test_empty_context_claims_nothing(self):
        empty = case((), ("a",))
        assert context_precision(empty) == 0.0
        assert context_precision_ceiling(empty) == 0.0


class TestFormatContext:
    def test_passages_are_numbered_from_one(self):
        rendered = format_context(["alpha", "beta"])
        assert rendered.startswith("[1] alpha")
        assert "[2] beta" in rendered


class TestJudgeValidation:
    def test_probes_are_built_from_the_context_not_hand_labelled(self):
        probes = validation_probes(case(passages=["the sky is blue", "other"]))
        assert {p["probe"] for p in probes} == {
            "copied_from_context",
            "contradicts_context",
        }
        copied = next(p for p in probes if p["probe"] == "copied_from_context")
        assert "the sky is blue" in copied["answer"]

    def test_a_judge_that_separates_them_is_validated(self):
        verdict = validation_verdict(
            [
                {"expected": "high", "faithfulness": 1.0},
                {"expected": "low", "faithfulness": 0.0},
            ]
        )
        assert verdict["validated"] is True
        assert verdict["margin"] == 1.0

    def test_a_judge_that_does_not_separate_them_is_flagged(self):
        """Scoring a fabrication as faithful means the faithfulness
        column is meaningless, and that has to surface in the output."""
        verdict = validation_verdict(
            [
                {"expected": "high", "faithfulness": 0.5},
                {"expected": "low", "faithfulness": 0.9},
            ]
        )
        assert verdict["validated"] is False
        assert "should not be relied on" in verdict["reason"]

    def test_too_few_parsed_probes_is_unknown_not_a_pass(self):
        verdict = validation_verdict([{"expected": "high", "faithfulness": 1.0}])
        assert verdict["validated"] is None

    def test_no_context_means_no_probes(self):
        assert validation_probes(case(passages=[])) == []


class TestAggregate:
    def _records(self):
        return [
            {
                "answer": "Supported [1].",
                "context": ["a", "b"],
                "context_doc_ids": ["a", "b"],
                "relevant_doc_ids": ["a"],
                "context_precision": 0.5,
                "context_recall": 1.0,
                "context_answerable": True,
                "latency_ms": 100.0,
                "wait_ms": 0.0,
                "faithfulness": {"parsed": True, "faithfulness": 1.0},
                "relevancy": {"parsed": True, "relevancy": 1.0},
            },
            {
                "answer": "I don't know based on the provided context.",
                "context": ["x"],
                "context_doc_ids": ["x"],
                "relevant_doc_ids": ["a"],
                "context_precision": 0.0,
                "context_recall": 0.0,
                "context_answerable": False,
                "latency_ms": 300.0,
                "wait_ms": 5000.0,
                "faithfulness": {"parsed": False, "faithfulness": None},
                "relevancy": {"parsed": True, "relevancy": 1.0},
            },
        ]

    def test_abstention_is_split_by_whether_an_answer_was_possible(self):
        """An overall abstention rate cannot distinguish appropriate
        caution from refusing to use evidence that was right there."""
        summary = aggregate(self._records())
        assert summary["abstention_when_unanswerable"] == 1.0
        assert summary["abstention_when_answerable"] == 0.0

    def test_an_unparsed_judgement_lowers_the_parse_rate_not_the_score(self):
        summary = aggregate(self._records())
        assert summary["faithfulness"] == 1.0  # the one that parsed
        assert summary["json_parse_success_rate"] == 0.75  # 3 of 4

    def test_rate_limit_waiting_is_reported_apart_from_latency(self):
        """Folding our own pacing into latency would let a tighter
        quota masquerade as a slower model."""
        summary = aggregate(self._records())
        assert summary["latency_p95_ms"] == 300.0
        assert summary["rate_limit_wait_p95_ms"] == 5000.0

    def test_the_precision_ceiling_is_derived_when_absent(self):
        """So a snapshot written before this metric existed can be
        rescored from disk instead of paying for the run again."""
        assert aggregate(self._records())["context_precision_ceiling"] == 0.75

    def test_citations_are_scored_over_answers_not_abstentions(self):
        """An abstention has nothing to cite. Counting it as an uncited
        sentence makes the metric fall every time the system correctly
        declines to answer, which rewards guessing."""
        summary = aggregate(self._records())
        assert summary["cited_answers"] == 1
        assert summary["citation_coverage"] == 1.0

    def test_no_records(self):
        assert aggregate([]) == {"n": 0}


class TestExtractJson:
    def test_plain_json(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_json_with_commentary_around_it(self):
        assert extract_json('Sure! {"a": 1} hope that helps') == {"a": 1}

    def test_unparseable_is_none_not_a_default_score(self):
        """Substituting a default would hide a judge that stopped
        answering in the requested shape."""
        assert extract_json("I cannot comply.") is None

    def test_a_json_list_is_not_a_judgement(self):
        assert extract_json("[1, 2, 3]") is None

    def test_empty(self):
        assert extract_json("") is None


class TestParseReset:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("622ms", 0.622),
            ("7.5s", 7.5),
            ("14m24s", 864.0),
            ("1h", 3600.0),
            ("2", 2.0),
        ],
    )
    def test_groq_duration_formats(self, value, expected):
        assert parse_reset(value) == pytest.approx(expected)

    def test_an_unknown_format_waits_zero_rather_than_crashing(self):
        """Crashing on an unfamiliar duration would discard a run that
        was otherwise fine."""
        assert parse_reset("soon") == 0.0
        assert parse_reset(None) == 0.0


class TestBudget:
    def test_a_spent_budget_refuses_the_call_instead_of_making_it(self):
        client = GroqClient(api_key="gsk_test", budget=0)
        with pytest.raises(BudgetExhausted, match="budget of 0"):
            client.complete("m", [{"role": "user", "content": "hi"}])

    def test_remaining_budget_is_readable(self):
        client = GroqClient(api_key="gsk_test", budget=5)
        assert client.remaining_budget == 5

    def test_a_missing_key_fails_before_any_call(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(Exception, match="GROQ_API_KEY"):
            GroqClient(api_key="")

    def test_usage_is_reportable_even_with_nothing_spent(self):
        client = GroqClient(api_key="gsk_test", budget=5)
        assert client.usage.to_dict()["api_calls"] == 0


class TestPacing:
    def test_it_waits_before_a_call_that_will_not_fit(self):
        """Pacing proactively costs the same wall clock as being
        rejected, minus one request from a daily allowance of 100."""
        slept = []
        client = GroqClient(api_key="gsk_test", budget=5, sleep=slept.append)
        client._token_headroom["m"] = 10.0
        client._token_reset["m"] = 3.0
        client._pace("m")
        assert slept == [3.0]
        assert client.usage.seconds_waiting == 3.0

    def test_it_does_not_wait_when_there_is_headroom(self):
        slept = []
        client = GroqClient(api_key="gsk_test", budget=5, sleep=slept.append)
        client._token_headroom["m"] = 7000.0
        client._pace("m")
        assert slept == []

    def test_it_does_not_wait_before_the_first_call(self):
        slept = []
        client = GroqClient(api_key="gsk_test", budget=5, sleep=slept.append)
        client._pace("m")
        assert slept == []
