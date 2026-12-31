"""Tests for the lexical-search tokenizer.

``search_tokenize`` exists because a bare \\w+ split is what put our
BM25 below every published baseline. It must fold morphology and drop
stopwords, but it must NOT merge terms that mean different things --
over-stemming silently destroys precision in a way no metric on a small
golden set would catch.

``tokenize`` stays untouched on purpose: the embedding function derives
its cache key from it, so folding there would invalidate cached vectors
and change embeddings for reasons unrelated to search.
"""

from app.indexing.tokenizer import (
    MIN_TOKEN_LENGTH,
    STEMMER_NAME,
    STOPWORDS,
    builtin_stem,
    search_tokenize,
    stem,
    tokenize,
)


class TestPlainTokenizerIsUnchanged:
    def test_lowercases_and_splits(self):
        assert tokenize("Hello WORLD") == ["hello", "world"]

    def test_keeps_stopwords(self):
        assert tokenize("the cat and the hat") == ["the", "cat", "and", "the", "hat"]

    def test_does_not_stem(self):
        assert tokenize("studies reported") == ["studies", "reported"]

    def test_empty(self):
        assert tokenize("") == []


class TestBuiltinStemmer:
    """The dependency-free fallback, used when NLTK is not installed."""

    def test_plural_ies(self):
        assert builtin_stem("studies") == "study"

    def test_plural_s(self):
        assert builtin_stem("drugs") == "drug"

    def test_sses(self):
        assert builtin_stem("classes") == "class"

    def test_ing(self):
        assert builtin_stem("reporting") == "report"

    def test_ed(self):
        assert builtin_stem("reported") == "report"

    def test_ly(self):
        assert builtin_stem("quickly") == "quick"

    def test_double_s_is_not_a_plural(self):
        assert builtin_stem("class") == "class"

    def test_latin_us_is_not_a_plural(self):
        assert builtin_stem("virus") == "virus"

    def test_is_ending_is_not_a_plural(self):
        assert builtin_stem("analysis") == "analysis"

    def test_short_words_are_left_alone(self):
        assert builtin_stem("bed") == "bed"
        assert builtin_stem("gas") == "gas"


class TestActiveStemmer:
    """Properties that must hold whichever implementation is live, so
    that swapping one for the other cannot break retrieval."""

    def test_reports_which_implementation_is_active(self):
        assert STEMMER_NAME in {"porter", "builtin"}

    def test_is_idempotent(self):
        """Stemming an already-stemmed token must not keep eroding it."""
        for word in ("studies", "reported", "organization", "quickly", "classes"):
            once = stem(word)
            assert stem(once) == once

    def test_query_and_document_forms_converge(self):
        """The whole point: a query word matches its document variant."""
        assert stem("studies") == stem("study")
        assert stem("reported") == stem("report")
        assert stem("reporting") == stem("report")

    def test_words_with_different_roots_are_not_merged(self):
        assert stem("cat") != stem("dog")
        assert stem("cat") != stem("cattle")
        assert stem("patient") != stem("patent")

    def test_known_porter_conflations_are_accepted_not_bugs(self):
        """Porter merges some unrelated pairs -- 'organ'/'organism',
        'universe'/'university'. That is documented algorithm behaviour,
        not a defect, and it is accepted here because the measurement
        says the trade is worth it: on SciFact train, Porter scored
        0.6951 nDCG@10 against 0.6808 for the conservative builtin
        stemmer and 0.6555 with no stemming. The extra recall outweighs
        the precision it costs.

        This test exists so the behaviour is recorded rather than
        rediscovered as a bug and 'fixed' without re-measuring.
        """
        if STEMMER_NAME != "porter":
            return
        assert stem("organ") == stem("organism")
        assert stem("universe") == stem("university")
        # The conservative fallback keeps them apart, and scores lower.
        assert builtin_stem("organ") != builtin_stem("organism")

    def test_is_deterministic(self):
        assert stem("studies") == stem("studies")


class TestSearchTokenize:
    def test_drops_stopwords(self):
        assert search_tokenize("the effect of the drug") == ["effect", "drug"]

    def test_folds_morphology(self):
        assert search_tokenize("studies reported") == [stem("study"), stem("report")]

    def test_drops_tokens_below_the_minimum_length(self):
        assert all(len(t) >= MIN_TOKEN_LENGTH for t in search_tokenize("a b cd efg"))

    def test_lowercases(self):
        assert search_tokenize("DRUGS") == search_tokenize("drugs")

    def test_empty(self):
        assert search_tokenize("") == []

    def test_only_stopwords_yields_nothing(self):
        assert search_tokenize("the and of to") == []

    def test_query_matches_document_wording(self):
        document = search_tokenize("Several studies reported reduced mortality.")
        query = search_tokenize("Does a study report reduced mortality?")
        assert set(query) <= set(document)


class TestStopwordList:
    def test_negations_are_kept(self):
        """'no' and 'not' are load-bearing in medical and legal text; a
        stock stopword list would drop them and invert meaning."""
        for word in ("no", "not", "all", "only"):
            assert word not in STOPWORDS

    def test_common_function_words_are_dropped(self):
        for word in ("the", "of", "and", "is"):
            assert word in STOPWORDS
