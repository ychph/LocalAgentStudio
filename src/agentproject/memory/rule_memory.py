"""Versioned observations and incremental evaluation of scoped positive Horn rules."""

import json
import sqlite3
from collections import defaultdict
from hashlib import sha256
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from agentproject.memory.lifecycle import now
from agentproject.storage.db import connect

Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rule_observations (
    version INTEGER PRIMARY KEY, task TEXT NOT NULL, subject TEXT NOT NULL,
    predicate TEXT NOT NULL, source TEXT NOT NULL, asserted INTEGER NOT NULL,
    current INTEGER NOT NULL, revised_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS rule_current_observation
    ON rule_observations(task, subject, predicate, source) WHERE current=1;
CREATE INDEX IF NOT EXISTS rule_present_observations
    ON rule_observations(task, subject, predicate, version) WHERE current=1 AND asserted=1;
CREATE TABLE IF NOT EXISTS rule_materializations (
    task TEXT NOT NULL, subject TEXT NOT NULL, fingerprint TEXT NOT NULL,
    PRIMARY KEY(task, subject)
);
CREATE TABLE IF NOT EXISTS rule_supports (
    task TEXT NOT NULL, subject TEXT NOT NULL, rule TEXT NOT NULL, head TEXT NOT NULL,
    PRIMARY KEY(task, subject, rule)
);
CREATE INDEX IF NOT EXISTS rule_supports_by_head ON rule_supports(task, subject, head, rule);
"""


def initialize_rule_memory(path):
    with connect(path) as db:
        db.executescript(_SCHEMA)


class RuleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: Key
    head: Key
    requires: tuple[Key, ...] = Field(min_length=1, max_length=8)


class RuleMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Key
    subject: Key


class ObservationChange(RuleMemoryRequest):
    predicate: Key
    source: Key
    asserted: StrictBool
    expected_version: int | None = Field(ge=1)


class StaleObservation(ValueError):
    def __init__(self, version: int | None):
        super().__init__("证据版本已变更。")
        self.version = version


class RuleProgram:
    """An acyclic, fixed-size program with an index from premises to rules."""

    def __init__(self, rules: tuple[RuleSpec, ...]):
        self.rules = {rule.id: rule for rule in rules}
        if len(self.rules) != len(rules):
            raise ValueError("duplicate rule IDs")
        self.by_head = defaultdict(list)
        self.by_premise = defaultdict(list)
        for rule in rules:
            self.by_head[rule.head].append(rule.id)
            for predicate in set(rule.requires):
                self.by_premise[predicate].append(rule.id)
        ordered = []
        pending = list(rules)
        while pending:
            heads = {rule.head for rule in pending}
            ready = [rule for rule in pending if heads.isdisjoint(rule.requires)]
            if not ready:
                raise ValueError("rule dependencies must be acyclic")
            ordered.extend(rule.id for rule in ready)
            done = {rule.id for rule in ready}
            pending = [rule for rule in pending if rule.id not in done]
        self.order = {rule: i for i, rule in enumerate(ordered)}
        self.fingerprint = sha256(json.dumps(
            [rule.model_dump() for rule in rules], sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()

    def _present(self, db: sqlite3.Connection, key: tuple[str, str], predicate: str) -> bool:
        return db.execute("""SELECT EXISTS (
            SELECT 1 FROM rule_observations WHERE task=? AND subject=? AND predicate=?
                AND current=1 AND asserted=1
            UNION ALL
            SELECT 1 FROM rule_supports WHERE task=? AND subject=? AND head=?
            )""", (*key, predicate, *key, predicate)).fetchone()[0] == 1

    def _recompute(self, db, key, pending: set[str]) -> int:
        visited = 0
        while pending:
            rule_id = min(pending, key=self.order.__getitem__)
            pending.remove(rule_id)
            rule = self.rules[rule_id]
            before = self._present(db, key, rule.head)
            if all(self._present(db, key, predicate) for predicate in rule.requires):
                db.execute("INSERT OR IGNORE INTO rule_supports VALUES(?,?,?,?)",
                           (*key, rule_id, rule.head))
            else:
                db.execute("DELETE FROM rule_supports WHERE task=? AND subject=? AND rule=?",
                           (*key, rule_id))
            if before != self._present(db, key, rule.head):
                pending.update(self.by_premise.get(rule.head, ()))
            visited += 1
        return visited

    def _refresh(self, db, key) -> int:
        saved = db.execute("SELECT fingerprint FROM rule_materializations WHERE task=? AND subject=?",
                           key).fetchone()
        if saved and saved["fingerprint"] == self.fingerprint:
            return 0
        db.execute("DELETE FROM rule_supports WHERE task=? AND subject=?", key)
        count = self._recompute(db, key, set(self.rules))
        db.execute("""INSERT INTO rule_materializations VALUES(?,?,?)
                     ON CONFLICT(task,subject) DO UPDATE SET fingerprint=excluded.fingerprint""",
                   (*key, self.fingerprint))
        return count

    def correct(self, path, change: ObservationChange) -> dict:
        if change.predicate not in self.by_premise or change.predicate in self.by_head:
            raise ValueError("只能写入规则引用的原始证据。")
        key = (change.task, change.subject)
        address = (*key, change.predicate, change.source)
        with connect(path) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("""SELECT version, asserted FROM rule_observations
                WHERE task=? AND subject=? AND predicate=? AND source=? AND current=1""", address).fetchone()
            previous = existing["version"] if existing else None
            if previous != change.expected_version:
                raise StaleObservation(previous)
            recomputed = self._refresh(db, key)
            if existing and bool(existing["asserted"]) == change.asserted:
                return {"version": previous, "asserted": change.asserted, "rules_recomputed": recomputed}
            before = self._present(db, key, change.predicate)
            if previous is not None:
                db.execute("UPDATE rule_observations SET current=0 WHERE version=?", (previous,))
            version = db.execute("""INSERT INTO rule_observations
                (task,subject,predicate,source,asserted,current,revised_at) VALUES(?,?,?,?,?,1,?)""",
                (*address, change.asserted, now())).lastrowid
            if before != self._present(db, key, change.predicate):
                recomputed += self._recompute(db, key, set(self.by_premise[change.predicate]))
        return {"version": version, "supersedes": previous, "asserted": change.asserted,
                "rules_recomputed": recomputed}

    def describe(self, path, task: str, subject: str, candidate: str, outputs) -> dict:
        key = (task, subject)
        # Most reads share an SQLite snapshot; a changed rulebook needs one atomic refresh.
        with connect(path) as db:
            db.execute("BEGIN")
            saved = db.execute("SELECT fingerprint FROM rule_materializations WHERE task=? AND subject=?",
                               key).fetchone()
            if saved and saved["fingerprint"] == self.fingerprint:
                return self._describe(db, key, candidate, outputs)
        with connect(path) as db:
            db.execute("BEGIN IMMEDIATE")
            self._refresh(db, key)
            return self._describe(db, key, candidate, outputs)

    def _describe(self, db, key, candidate, outputs):
        rows = db.execute("SELECT rule, head FROM rule_supports WHERE task=? AND subject=?", key).fetchall()
        supported = defaultdict(list)
        for row in rows:
            supported[row["head"]].append(row["rule"])
        conclusions = sorted(label for label in outputs if supported.get(label))
        status = "conflict" if len(conclusions) > 1 else (
            "supported" if conclusions == [candidate] else "unsupported")
        if status != "supported":
            return {"status": status, "active_conclusions": conclusions, "proof": []}
        proof = []
        pending = [candidate]
        seen = set()
        while pending:
            predicate = pending.pop()
            if predicate in seen:
                continue
            seen.add(predicate)
            rules = sorted(supported[predicate])
            observations = [dict(row) for row in db.execute("""SELECT version,source FROM rule_observations
                WHERE task=? AND subject=? AND predicate=? AND current=1 AND asserted=1
                ORDER BY version LIMIT 8""", (*key, predicate))]
            proof.append({"predicate": predicate, "rules": rules, "observations": observations})
            for rule in rules:
                pending.extend(self.rules[rule].requires)
        return {"status": status, "active_conclusions": conclusions, "proof": proof}
