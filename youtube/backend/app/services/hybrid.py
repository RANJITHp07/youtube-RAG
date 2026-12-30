"""Merge semantic search with keyword search, so exact names and codes are found."""

from collections.abc import Sequence
from typing import Any

# Matches taken from each ranking before merging.
CANDIDATES = 10
# Usual Reciprocal Rank Fusion constant.
_RRF_K = 60


def hybrid_rank(
    keyword: Sequence[dict[str, Any]], semantic: Sequence[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Pick the best passages from two rankings, each best first."""
    fused: dict[tuple[Any, ...], float] = {}
    passages: dict[tuple[Any, ...], dict[str, Any]] = {}
    # Keyword goes first, so it wins a tie.
    for ranking in (keyword, semantic):
        for rank, passage in enumerate(ranking, start=1):
            key = (passage["start_seconds"], passage["text"])
            passages[key] = passage
            fused[key] = fused.get(key, 0.0) + 1 / (_RRF_K + rank)
    best = sorted(fused, key=lambda key: -fused[key])[:limit]
    return [passages[key] for key in best]
