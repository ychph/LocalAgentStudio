"""V4 text memory slots over the existing scoped ledger."""
import re

from agentproject.memory.scoped import identity_matches, typo_matches


EXPERIENCE_QUERY = re.compile(r"经验|教训|踩坑|排查方法|处理过|\b(?:lesson|lessons|workaround|experience)\b", re.I)
VERIFIED_EXPERIENCE = {"verified_retest", "verified_workflow", "verified_response"}


def eligible_notes(query: str, notes: list[dict], mode: str) -> list[dict]:
    """Keep the scope-filtered records that may enter the selected recall route."""
    if mode != "search":
        asks_for_experience = mode == "failure" or bool(EXPERIENCE_QUERY.search(query))
        notes = [note for note in notes
                 if (note.get("kind") == "experience" and note.get("experience_status") in VERIFIED_EXPERIENCE)
                 or (note.get("kind") != "experience" and mode != "failure")]
        if not asks_for_experience:
            notes = [note for note in notes if note.get("kind") != "experience"]
    # Apply the same entity gate before either lexical or vector ranking.
    return identity_matches(query, notes) or typo_matches(query, notes) or [
        note for note in notes if not note.get("aliases")
    ]


def slot_kind(note: dict) -> str:
    kind = note.get("kind")
    return kind if kind in {"preference", "experience"} else "facts"


def diversify(notes: list[dict]) -> list[dict]:
    """Prefill one slot per relevant kind, in ranked order, then fill remaining slots."""
    primary = []
    remaining = []
    seen = set()
    for note in notes:
        key = slot_kind(note)
        if key in seen:
            remaining.append(note)
        else:
            primary.append(note)
            seen.add(key)
    return primary + remaining


def group_notes(notes: list[dict]) -> dict[str, list[dict]]:
    groups = {}
    for note in notes:
        groups.setdefault(slot_kind(note), []).append(note)
    return groups
