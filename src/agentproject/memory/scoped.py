"""Apply explicit memory boundaries before ranking."""
import re


def identity_matches(query, candidates):
    def normalize(text):
        return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))

    words = f" {normalize(query)} "
    folded = query.casefold()
    matched = []
    for note in candidates:
        for alias in note.get("aliases", ()):
            cleaned = normalize(alias)
            if re.search(r"[\u3400-\u9fff]", alias):
                hit = len(alias.strip()) >= 2 and alias.strip().casefold() in folded
            else:
                hit = bool(cleaned and f" {cleaned} " in words)
            if hit:
                matched.append(note)
                break
    return matched


def typo_matches(query, candidates):
    words = set(re.findall(r"[a-z0-9]+", query.casefold()))
    matches = []
    for note in candidates:
        for name in note.get("aliases", ()):
            alias = name.casefold().strip()
            if len(alias) < 5 or not re.fullmatch(r"[a-z0-9]+", alias):
                continue
            for word in words:
                if word[:2] != alias[:2]:
                    continue
                short, long = sorted((alias, word), key=len)
                if len(short) == len(long):
                    differences = [i for i, (a, b) in enumerate(zip(short, long)) if a != b]
                    close = len(differences) == 1
                    if len(differences) == 2:
                        a, b = differences
                        close = b == a + 1 and short[a] == long[b] and short[b] == long[a]
                else:
                    close = len(long) == len(short) + 1 and any(
                        long[:i] + long[i + 1:] == short for i in range(len(long))
                    )
                if close:
                    matches.append(note)
                    break
            else:
                continue
            break
    return matches if len(matches) == 1 else []

def scoped_candidates(notes, owner, scopes):
    allowed = set(scopes) | {"user:universal"}
    return [
        note for note in notes
        if note.get("owner") == owner
        and note.get("status") == "active"
        and not note.get("resolved_at")
        and not note.get("superseded_by")
        and note.get("kind") != "open_question"
        and allowed.intersection(note.get("scopes", ()))
    ]
