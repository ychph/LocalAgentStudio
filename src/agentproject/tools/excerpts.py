"""Character-based pagination and literal search shared by document tools."""

import re

PAGE_SIZE = 1800


def page(text: str, offset: int) -> tuple[str, int | None]:
    stop = min(len(text), offset + PAGE_SIZE)
    if stop < len(text):
        boundary = text.rfind("\n", offset + PAGE_SIZE // 2, stop)
        if boundary >= 0:
            stop = boundary + 1
    return text[offset:stop], stop if stop < len(text) else None


def excerpts(text: str, query: str, offset: int = 0) -> tuple[list[dict], int | None]:
    matches = re.compile(re.escape(query.strip()), re.IGNORECASE).finditer(text, offset)
    results = []
    for match in matches:
        if results and match.start() < results[-1]["end"]:
            continue
        if len(results) == 3:
            return results, match.start()
        start = max(offset, match.start() - 95)
        end = min(len(text), match.end() + 170)
        results.append({"offset": start, "end": end, "match_offset": match.start(), "text": text[start:end]})
    return results, None
