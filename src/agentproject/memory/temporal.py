"""Recognize explicitly requested calendar dates."""
import re
from datetime import date


def dates(text: str) -> set[date]:
    result = set()
    for year, month, day in re.findall(r"\b(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})\b", text):
        try:
            result.add(date(int(year), int(month), int(day)))
        except ValueError:
            continue
    return result


def prefer_dates(query: str, ranked: list[dict], limit: int) -> list[dict]:
    requested = dates(query)
    if not requested:
        return ranked[:limit]
    return sorted(ranked, key=lambda note: bool(
        requested & dates(note.get("evidence_date", ""))
    ), reverse=True)[:limit]
