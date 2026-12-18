import re

QUESTION_WORDS = frozenset(
    "when where which how did does was were have had about with that this".split()
)
from collections.abc import Iterable
from sqlite3 import Row


def terms(text: str) -> set[str]:
    tokens = set()
    for part in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.casefold()):
        if part.isascii():
            if len(part) > 1 and part not in {"the", "is", "of", "to", "what", "my", "and"}:
                tokens.add(part)
        else:
            tokens.update(part[i:i + 2] for i in range(len(part) - 1))
    return tokens


def select_memories(query: str, candidates: Iterable[Row], limit: int = 5) -> list[Row]:
    query_terms = terms(query)
    scored = []
    for candidate in candidates:
        content_terms = terms(candidate["content"])
        overlap = len(query_terms & content_terms)
        if overlap:
            scored.append((overlap / len(content_terms) ** 0.5, candidate))
    # Stable sort preserves recency for ties.
    scored.sort(key=lambda entry: entry[0], reverse=True)
    return [candidate for _, candidate in scored[:limit]]
