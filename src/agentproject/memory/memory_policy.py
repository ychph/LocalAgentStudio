"""Local routing for notes eligible for automatic context injection."""

import re

from agentproject.memory.lexical import rank
from agentproject.memory.retrieval import QUESTION_WORDS, terms
from agentproject.memory.topics import scope_conflicts, topic_match
from agentproject.memory.scoped import identity_matches, scoped_candidates, typo_matches


def choose_notes(query: str, candidates: list[dict], limit: int, *,
                 owner: str | None = None, scopes: tuple[str, ...] = (),
                 identity_only: bool = False) -> list[dict]:
    if limit <= 0:
        return []
    exact = []
    if owner is not None:
        candidates = scoped_candidates(candidates, owner, scopes)
        exact = identity_matches(query, candidates) or typo_matches(query, candidates)
        if exact or identity_only:
            candidates = exact
        else:
            candidates = [note for note in candidates if not note.get("aliases")]
    if re.search(r"原始对话|对话原文|查(?:找|看)?归档|历史版本|\b(?:archived notes|chat transcript)\b",
                 query, re.IGNORECASE):
        return []
    query_terms = terms(query) - QUESTION_WORDS
    eligible = []
    linked = []
    for note in candidates:
        if note.get("status", "active") != "active":
            continue
        if scope_conflicts(query, note["content"]):
            continue
        overlap = query_terms & terms(note["content"])
        # A lone Chinese bigram is often incidental. Keep exact technical terms.
        if len(overlap) >= 2 or any(word.isascii() for word in overlap):
            eligible.append(note)
        elif exact or topic_match(query, note["content"]):
            linked.append(note)
    # Prefer confirmed knowledge among eligible notes. Never bypass relevance.
    ranked = rank(query, eligible, [
        note for note in candidates if note.get("status", "active") == "active"
    ])
    ranked.extend(linked)
    ranked.sort(key=lambda note: note.get("origin") == "confirmed_correction", reverse=True)
    selected = []
    seen = set()
    for note in ranked:
        key = " ".join(note["content"].casefold().split())
        if key in seen:
            continue
        seen.add(key)
        selected.append(note)
        if len(selected) == limit:
            break
    return selected
