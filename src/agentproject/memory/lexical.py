"""Corpus-aware ranking for candidates already allowed by the memory policy."""

from collections import Counter
from math import log1p

from agentproject.memory.retrieval import QUESTION_WORDS, terms


def rank(query: str, eligible: list[dict], corpus: list[dict]) -> list[dict]:
    query_terms = terms(query) - QUESTION_WORDS
    counts = Counter(word for note in corpus for word in terms(note["content"]) & query_terms)

    def score(note: dict) -> float:
        words = terms(note["content"])
        return sum(
            log1p((len(corpus) - counts[word] + 0.5) / (counts[word] + 0.5))
            for word in words & query_terms
        ) / max(1, len(words)) ** 0.5

    return sorted(eligible, key=score, reverse=True)
