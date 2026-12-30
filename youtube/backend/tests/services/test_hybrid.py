from app.services.hybrid import hybrid_rank


def _passages(*texts: str) -> list[dict[str, object]]:
    return [{"text": text, "start_seconds": 0} for text in texts]


def test_keyword_match_ranked_low_by_meaning_is_kept() -> None:
    semantic = _passages("one", "two", "three", "four")
    keyword = _passages("zyntra")

    assert hybrid_rank(keyword, semantic, limit=4) == keyword + semantic[:3]


def test_passage_in_both_rankings_comes_first_and_only_once() -> None:
    semantic = _passages("one", "two", "three")

    assert hybrid_rank(semantic[2:], semantic, limit=3) == [semantic[2], *semantic[:2]]


def test_without_word_matches_keeps_semantic_order() -> None:
    passages = _passages("one", "two", "three")

    assert hybrid_rank([], passages, limit=2) == passages[:2]
    assert hybrid_rank([], [], limit=2) == []
