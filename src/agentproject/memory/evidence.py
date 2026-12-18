"""Select a bounded set of evidence from the ranked memory stream."""
from collections import Counter


def cap_sources(ranked: list[dict], limit: int, per_source: int = 2) -> list[dict]:
    counts: Counter[str] = Counter()
    selected = []
    for note in ranked:
        source = note.get("session")
        if source and counts[source] >= per_source:
            continue
        if source:
            counts[source] += 1
        selected.append(note)
        if len(selected) == limit:
            break
    return selected
