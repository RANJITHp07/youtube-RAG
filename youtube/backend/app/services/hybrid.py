"""Merge semantic search with keyword search, so exact names and codes are found."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

# Indian scripts write vowels as marks, which \w leaves out. These are their Unicode blocks,
# without the danda punctuation, plus the joiners used inside Malayalam words.
_LETTER = r"[\w\u0900-\u0963\u0966-\u0D7F\u200C\u200D]"
# Keeps codes and versions such as ERR_404, 0x80070005, gpt-4 and 3.12 whole.
_WORD = re.compile(rf"{_LETTER}+(?:[.-]{_LETTER}+)*")
# Question words that would otherwise make almost every chunk a keyword match.
_STOPWORDS = frozenset(
    """
    a about an and are as at be been but by can could did do does for from had has have he
    her his how i if in is it its me my of on or our s say said she should so t tell than
    that the their them then there these they this those to us video was we were what when
    where which who why will with would you your
    """.split()  # noqa: SIM905
)
# Matches taken from each ranking before merging.
_CANDIDATES = 10
# Usual Reciprocal Rank Fusion constant.
_RRF_K = 60
# Usual BM25 constants: term frequency saturation and length normalisation.
_K1 = 1.5
_B = 0.75


def _words(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


def keyword_ranking(query: str, texts: Sequence[str]) -> list[int]:
    """Return the indexes of texts sharing a word with the query, best first (BM25)."""
    documents = [Counter(_words(text)) for text in texts]
    terms = set(_words(query))
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths) if lengths else 0
    scores: dict[int, float] = {}
    for term in terms:
        matches = [index for index, document in enumerate(documents) if term in document]
        # This form stays positive even when most chunks contain the term.
        rarity = math.log(1 + (len(documents) - len(matches) + 0.5) / (len(matches) + 0.5))
        for index in matches:
            count = documents[index][term]
            norm = _K1 * (1 - _B + _B * lengths[index] / average)
            scores[index] = scores.get(index, 0.0) + rarity * count * (_K1 + 1) / (count + norm)
    return sorted(scores, key=lambda index: (-scores[index], index))


def hybrid_rank(query: str, passages: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Pick the best passages by meaning and by words.

    ``passages`` are all chunks of one video, ordered by semantic similarity.
    """
    keyword = keyword_ranking(query, [passage["text"] for passage in passages])
    semantic = range(len(passages))
    fused: dict[int, float] = {}
    # Keyword goes first, so it wins a tie.
    for ranking in (keyword[:_CANDIDATES], semantic[:_CANDIDATES]):
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (_RRF_K + rank)
    best = sorted(fused, key=lambda index: -fused[index])[:limit]
    return [passages[index] for index in best]
