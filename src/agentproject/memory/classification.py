"""Versioned labeled-example memory for explicitly registered classification tasks."""

import itertools
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nlargest
from math import log1p, sqrt
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from agentproject.memory.rule_memory import Key, RuleProgram, RuleSpec

TASK_ID = r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"
MAX_PROFILE_BYTES = 8 * 1024 * 1024
NEIGHBORS = 8
HAN_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
WORD_OR_HAN = re.compile(rf"{HAN_RUN.pattern}|(?:(?!{HAN_RUN.pattern})[^\W_])+")


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)
    text: str = Field(min_length=1, max_length=1000)
    label: str = Field(min_length=1, max_length=64, pattern=r"^[\w.-]+$")


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    revision: str = Field(min_length=1, max_length=80)
    # Set only after evaluating the cutoff on held-out queries for this profile.
    threshold: float | None = Field(default=None, gt=0.5, le=1)
    allow_remote_examples: bool = False
    examples: tuple[Example, ...] = Field(min_length=1, max_length=50000)
    rules: tuple[RuleSpec, ...] = Field(default=(), max_length=64)
    rule_hints: dict[Key, Annotated[str, Field(min_length=1, max_length=480)]] = Field(
        default_factory=dict, max_length=32,
    )


def _terms(text: str) -> list[str]:
    words = WORD_OR_HAN.findall(unicodedata.normalize("NFC", text).casefold())
    terms = []
    for word in words:
        if HAN_RUN.fullmatch(word):
            terms.extend(word)
            terms.extend(a + b for a, b in itertools.pairwise(word))
        else:
            terms.append(word)
    return terms


def _exact_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


class ExampleIndex:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.labels = sorted({example.label for example in profile.examples})
        self.rule_program = RuleProgram(profile.rules) if profile.rules else None
        heads = self.rule_program.by_head if self.rule_program else {}
        if any(label not in self.labels or label not in heads for label in profile.rule_hints):
            raise ValueError("each rule hint needs a labeled example and an executable rule")
        self.postings = defaultdict(list)
        self.exact = defaultdict(set)
        counts = []
        # Duplicate copies of one training example count as a single vote.
        for i, example in enumerate(profile.examples):
            key = _exact_key(example.text)
            if example.label in self.exact[key]:
                continue
            self.exact[key].add(example.label)
            counts.append((i, Counter(_terms(example.text))))
        self.size = len(counts)
        average = sum(sum(words.values()) for _, words in counts) / self.size
        for i, words in counts:
            denominator = 1.2 * (0.25 + 0.75 * sum(words.values()) / max(1, average))
            for word, count in words.items():
                self.postings[word].append((i, 2.2 * count / (count + denominator)))

    def find(self, text: str) -> tuple[list[int], str | None, float, str]:
        scores = defaultdict(float)
        for word in sorted(set(_terms(text))):
            postings = self.postings.get(word, ())
            idf = log1p((self.size - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, weight in postings:
                scores[i] += weight * idf
        ids = nlargest(NEIGHBORS, scores, key=lambda i: (scores[i], -i))
        exact = self.exact.get(_exact_key(text), ())
        if len(exact) > 1:
            return ids, None, 0.0, "conflicting_exact_examples"
        if not ids:
            return ids, None, 0.0, "no_neighbors"
        label = self.profile.examples[ids[0]].label
        weights = [1 / sqrt(rank + 1) for rank in range(len(ids))]
        agreement = sum(w for i, w in zip(ids, weights) if self.profile.examples[i].label == label)
        agreement /= sum(weights)
        if len(ids) < 2 or (scores[ids[0]] == scores[ids[1]]
                            and label != self.profile.examples[ids[1]].label):
            return ids, label, agreement, "weak_or_tied_neighbors"
        if self.profile.threshold is None or agreement < self.profile.threshold:
            return ids, label, agreement, "below_threshold"
        return ids, label, agreement, "threshold_met"


@lru_cache(maxsize=6)
def _load_index(path: Path, fingerprint: tuple[int, int, int]) -> ExampleIndex:
    with path.open("rb") as handle:
        raw = handle.read(MAX_PROFILE_BYTES + 1)
    if len(raw) > MAX_PROFILE_BYTES:
        raise ValueError("Classification profile is too large")
    return ExampleIndex(Profile.model_validate_json(raw))


def load_index(directory: Path, task_id: str) -> ExampleIndex:
    path = directory / f"{task_id}.json"
    if path.is_reserved() or not path.is_file():
        raise FileNotFoundError(task_id)
    stat = path.stat()
    return _load_index(path, (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
