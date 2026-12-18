"""Mem0 vector index for the current, authoritative SQLite memory records."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from threading import RLock

from agentproject.config import Settings
from agentproject.storage.db import connect

_open_lock = RLock()


class Mem0Index:
    def __init__(self, path: Path, embed_url: str, embed_model: str, dimensions: int,
                 embed_key: str, llm_url: str, llm_model: str, llm_key: str):
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MEM0_DIR", str(path.parent))
        os.environ["MEM0_TELEMETRY"] = "false"
        from mem0 import Memory

        self._lock = RLock()
        self.memory = Memory.from_config({
            "vector_store": {"provider": "qdrant", "config": {
                "collection_name": "agentproject", "path": str(path / "qdrant"),
                "embedding_model_dims": dimensions, "on_disk": True,
            }},
            "embedder": {"provider": "openai", "config": {
                "openai_base_url": embed_url, "model": embed_model,
                "api_key": embed_key or "local", "embedding_dims": dimensions,
            }},
            "llm": {"provider": "openai", "config": {
                "openai_base_url": llm_url, "model": llm_model, "api_key": llm_key or "local",
            }},
            "history_db_path": str(path / "history.sqlite3"),
        })
        embedder = self.memory.embedding_model
        embedder.client = embedder.client.with_options(timeout=3.0, max_retries=0)

    def close(self) -> None:
        with self._lock:
            self.memory.vector_store.client.close()
            self.memory.db.connection.close()
            self.memory.embedding_model.client.close()

    def add(self, note: dict) -> str:
        with self._lock:
            response = self.memory.add(note["content"], user_id="local", run_id=note["scope"],
                                       metadata={"ledger_id": note["id"], "kind": note["kind"],
                                                 "ledger_scope": note["scope"]},
                                       infer=False)
        return response["results"][0]["id"]

    def update(self, vector_id: str, content: str) -> None:
        with self._lock:
            self.memory.update(vector_id, content)

    def delete(self, vector_id: str) -> None:
        with self._lock:
            if self.memory.get(vector_id):
                self.memory.delete(vector_id)

    def search(self, query: str, scopes: tuple[str, ...], limit: int) -> list[dict]:
        # Mem0 v2 validates core IDs as strings; use a separate metadata key for OR.
        with self._lock:
            response = self.memory.search(query, filters={
                "user_id": "local", "ledger_scope": {"in": list(scopes)},
            }, top_k=limit, rerank=False)
        return response["results"]


@lru_cache(maxsize=8)
def _index(*args) -> Mem0Index:
    return Mem0Index(*args)


def index_profile(settings: Settings) -> str:
    return sha256(f"{settings.memory_embedding_url}|{settings.memory_embedding_model}|"
                  f"{settings.memory_embedding_dimensions}".encode()).hexdigest()[:16]


def get_index(settings: Settings) -> Mem0Index:
    path = settings.database_path.resolve()
    with _open_lock:
        return _index(
            path.parent / "mem0" / path.name / index_profile(settings),
            settings.memory_embedding_url, settings.memory_embedding_model, settings.memory_embedding_dimensions,
            settings.memory_embedding_key.get_secret_value(), settings.memory_llm_url,
            settings.memory_llm_model, settings.memory_llm_key.get_secret_value(),
        )


def memory_scopes(settings: Settings, scope: str, conversation_id: str | None) -> tuple[str, ...]:
    project = scope if scope.startswith("project:") else settings.memory_project_scope
    return tuple(dict.fromkeys([
        "user:universal", project, *([f"conversation:{conversation_id}"] if conversation_id else []),
    ]))


def sync_index(settings: Settings, limit: int = 12) -> int:
    profile = index_profile(settings)
    with connect(settings.database_path) as db:
        rows = [dict(row) for row in db.execute("""
            SELECT m.id,m.kind,m.content,m.status,coalesce(md.scope,'user:universal') AS scope,
                i.vector_id,i.profile,
                m.updated_at || '|' || m.status || '|' || coalesce(md.scope,'user:universal') AS version
            FROM current_memories m LEFT JOIN memory_metadata md ON md.memory_id=m.id
            LEFT JOIN memory_index i ON i.memory_id=m.id
            WHERE (m.status='active' OR i.vector_id IS NOT NULL) AND
                  (i.memory_id IS NULL OR i.profile<>? OR i.fingerprint<>(
                   m.updated_at || '|' || m.status || '|' || coalesce(md.scope,'user:universal')))
            ORDER BY m.updated_at,m.id LIMIT ?
        """, (profile, limit))]
    if not rows:
        return 0
    engine = get_index(settings)
    for note in rows:
        vector_id = note["vector_id"] if note["profile"] == profile else None
        if note["status"] != "active":
            if vector_id:
                engine.delete(vector_id)
            vector_id = None
        elif vector_id:
            engine.update(vector_id, note["content"])
        else:
            vector_id = engine.add(note)
        with connect(settings.database_path) as db:
            db.execute("""INSERT INTO memory_index VALUES(?,?,?,?)
                ON CONFLICT(memory_id) DO UPDATE SET vector_id=excluded.vector_id,
                fingerprint=excluded.fingerprint, profile=excluded.profile""",
                (note["id"], vector_id, note["version"], profile))
    return len(rows)
