"""Tokenisation for the lexical index.

``tokenize`` is a plain word split, used by the embedding function and its cache
key where folding morphology would change vectors. ``search_tokenize`` is what
BM25 scores on: stopwords dropped and suffixes stemmed, worth about +0.04
nDCG@10 on SciFact. Porter is used when NLTK imports, otherwise a small inline
stemmer; ``STEMMER_NAME`` says which, since an index built with one will not
match queries tokenised by the other.
"""

import re
from functools import lru_cache

_WORD = re.compile(r"\w+")

# Kept small on purpose: "no", "not" and "all" carry meaning in legal and
# medical queries, so they stay.
STOPWORDS = frozenset("""  # noqa: SIM905
    a an the and or but if then than that this these those
    of in on at by for from to into with within without
    is are was were be been being am
    it its he she his her they them their we us our you your i me my
    as so such there here when where which who whom whose what how why
    do does did done doing have has had having
    will would shall should can could may might must
    about after again against before below between during further
    more most other over own same some too very once
    """.split())

MIN_TOKEN_LENGTH = 2

_SUFFIX_RULES: tuple[tuple[str, str, int], ...] = (
    # (suffix, replacement, minimum length of the resulting stem)
    ("ational", "ate", 3),
    ("ization", "ize", 3),
    ("iveness", "ive", 3),
    ("fulness", "ful", 3),
    ("ousness", "ous", 3),
    ("ingly", "", 3),
    ("edly", "", 3),
    ("sses", "ss", 3),
    ("ches", "ch", 3),
    ("shes", "sh", 3),
    ("ies", "y", 2),
    ("xes", "x", 2),
    ("zes", "z", 2),
    ("ing", "", 3),
    ("ed", "", 3),
    ("ly", "", 3),
    ("es", "", 3),
)

# Words whose plural-looking ending is part of the word itself.
_NEVER_STRIP_S = ("ss", "us", "is", "as", "os")


def tokenize(text: str) -> list[str]:
    """Plain lowercase word tokens, nothing removed or folded."""
    return _WORD.findall(text.lower())


def builtin_stem(token: str) -> str:
    """Fold a common English suffix without any third-party code.

    Conservative by design: merging two genuinely different terms costs
    precision on every future query, while missing a match costs only
    that one.
    """
    for suffix, replacement, min_stem in _SUFFIX_RULES:
        if token.endswith(suffix) and len(token) - len(suffix) >= min_stem:
            return token[: -len(suffix)] + replacement
    if token.endswith("s") and not token.endswith(_NEVER_STRIP_S) and len(token) > 3:
        return token[:-1]
    return token


def _load_stemmer():
    try:
        from nltk.stem.porter import PorterStemmer
    except ImportError:
        return "builtin", builtin_stem
    porter = PorterStemmer()
    return "porter", porter.stem


STEMMER_NAME, _stem_impl = _load_stemmer()


@lru_cache(maxsize=100_000)
def stem(token: str) -> str:
    """Stem one token. Cached because the corpus repeats words heavily
    and Porter is not cheap; the cache is what keeps indexing fast."""
    return _stem_impl(token)


def search_tokenize(text: str) -> list[str]:
    """Tokens for lexical retrieval: stopwords dropped, suffixes folded."""
    tokens = []
    for token in _WORD.findall(text.lower()):
        if len(token) < MIN_TOKEN_LENGTH or token in STOPWORDS:
            continue
        tokens.append(stem(token))
    return tokens
