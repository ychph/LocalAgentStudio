import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        yield db


def ensure_support_tables(path: Path) -> None:
    """Create the attachment/MCP tables for databases built before V13.1."""
    with connect(path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS attachments (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, suffix TEXT NOT NULL,
              size INTEGER NOT NULL, content_type TEXT NOT NULL DEFAULT '',
              path TEXT NOT NULL, conversation_id TEXT, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS attachments_created ON attachments(created_at);
            CREATE TABLE IF NOT EXISTS mcp_servers (
              name TEXT PRIMARY KEY, transport TEXT NOT NULL, command TEXT NOT NULL DEFAULT '',
              args_json TEXT NOT NULL DEFAULT '[]', url TEXT NOT NULL DEFAULT '',
              headers_json TEXT NOT NULL DEFAULT '{}', enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL
            );
            """
        )


_DREAM_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS dream_runs (
  id TEXT PRIMARY KEY,
  scope TEXT NOT NULL,
  status TEXT NOT NULL,
  watermark_rowid INTEGER NOT NULL DEFAULT 0,
  model TEXT NOT NULL DEFAULT '',
  ops_json TEXT NOT NULL DEFAULT '[]',
  applied_json TEXT NOT NULL DEFAULT '{}',
  conflicts_json TEXT NOT NULL DEFAULT '[]',
  previous_digest_json TEXT,
  error TEXT,
  created_at TEXT NOT NULL,
  finished_at TEXT
);
CREATE INDEX IF NOT EXISTS dream_runs_scope ON dream_runs(scope, created_at);
CREATE TABLE IF NOT EXISTS memory_digests (
  scope TEXT PRIMARY KEY,
  digest_text TEXT NOT NULL,
  source_ids_json TEXT NOT NULL DEFAULT '[]',
  source_fingerprints_json TEXT NOT NULL DEFAULT '{}',
  dream_run_id TEXT,
  updated_at TEXT NOT NULL
);
"""

_CURRENT_MEMORIES_VIEW_SQL = """
DROP VIEW IF EXISTS current_memories;
CREATE VIEW current_memories AS
SELECT m.id,m.kind,m.source_message_id,m.created_at,
  COALESCE(k.content,m.content) AS content,
  COALESCE(k.created_at,m.updated_at) AS updated_at,
  COALESCE((SELECT CASE
    WHEN reason IN ('user-restored','dream-rollback-restore') THEN 'active'
    WHEN reason='user-archived' OR reason LIKE 'dream-archived:%'
         OR reason LIKE 'dream-merged:%' OR reason LIKE 'dream-superseded:%' THEN 'archived'
    ELSE 'inactive' END
    FROM memory_revisions WHERE memory_id=m.id
    AND (reason IN ('user-restored','user-archived','user-deactivated',
                    'dream-rollback-restore','dream-rollback-deactivate')
         OR reason LIKE 'dream-archived:%' OR reason LIKE 'dream-merged:%'
         OR reason LIKE 'dream-superseded:%')
    ORDER BY id DESC LIMIT 1),m.status) AS status
FROM memories m LEFT JOIN knowledge k ON k.id=(
  SELECT MAX(id) FROM knowledge WHERE memory_id=m.id
);
"""


def ensure_dream_tables(path: Path) -> None:
    """Create dream consolidation tables and upgrade current_memories view for existing DBs."""
    with connect(path) as db:
        db.executescript(_DREAM_TABLES_SQL)
        columns = {row["name"] for row in db.execute("PRAGMA table_info(memory_digests)").fetchall()}
        if "source_fingerprints_json" not in columns:
            db.execute("ALTER TABLE memory_digests ADD COLUMN source_fingerprints_json TEXT NOT NULL DEFAULT '{}'")
        has_memories = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'"
        ).fetchone()
        if has_memories:
            db.executescript(_CURRENT_MEMORIES_VIEW_SQL)


def invalidate_digests(db: sqlite3.Connection, *, memory_ids: list[str] | tuple[str, ...] = (),
                       scopes: list[str] | tuple[str, ...] = ()) -> int:
    """Drop cached digests affected by archived, superseded, or revised memories."""
    has_digests = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_digests'"
    ).fetchone()
    if not has_digests:
        return 0
    target_scopes = {scope for scope in scopes if scope}
    ids = [mid for mid in memory_ids if mid]
    if ids:
        placeholders = ",".join("?" for _ in ids)
        for row in db.execute(
            f"SELECT coalesce(md.scope, 'user:universal') AS scope FROM memories m "
            f"LEFT JOIN memory_metadata md ON md.memory_id=m.id WHERE m.id IN ({placeholders})",
            tuple(ids),
        ):
            target_scopes.add(row["scope"])
        id_set = set(ids)
        for row in db.execute("SELECT scope, source_ids_json FROM memory_digests"):
            try:
                referenced = json.loads(row["source_ids_json"] or "[]")
            except ValueError:
                continue
            if id_set.intersection(referenced):
                target_scopes.add(row["scope"])
    if not target_scopes:
        return 0
    placeholders = ",".join("?" for _ in target_scopes)
    return db.execute(
        f"DELETE FROM memory_digests WHERE scope IN ({placeholders})",
        tuple(target_scopes),
    ).rowcount


def initialize(path: Path) -> None:
    with connect(path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
              id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
              id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id),
              role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS workbench_conversations (
              conversation_id TEXT PRIMARY KEY REFERENCES conversations(id),
              model_id TEXT, archived INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS interrupted_tasks (
              request_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
              root TEXT, progress_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS context_excerpts (
              message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
              body TEXT NOT NULL, tokens INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS task_snapshots (
              request_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
              mode TEXT NOT NULL, payload TEXT NOT NULL, parent_run TEXT
            );
            CREATE TABLE IF NOT EXISTS workbench_runs (
              assistant_id TEXT PRIMARY KEY REFERENCES messages(id),
              request_id TEXT NOT NULL REFERENCES messages(id),
              details_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memories (
              id TEXT PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
              source_message_id TEXT REFERENCES messages(id), status TEXT NOT NULL DEFAULT 'active',
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_revisions (
              id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id TEXT NOT NULL REFERENCES memories(id),
              old_content TEXT, new_content TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              memory_id TEXT NOT NULL REFERENCES memories(id),
              content TEXT NOT NULL, previous_content TEXT NOT NULL,
              source TEXT NOT NULL CHECK(source = 'user-confirmed'),
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_metadata (
              memory_id TEXT PRIMARY KEY REFERENCES memories(id),
              scope TEXT NOT NULL,
              aliases_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_jobs (
              id TEXT PRIMARY KEY REFERENCES messages(id), scope TEXT NOT NULL,
              context_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
              attempts INTEGER NOT NULL DEFAULT 0, ready_at REAL NOT NULL DEFAULT 0,
              error TEXT, written INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS memory_jobs_ready ON memory_jobs(status,ready_at);
            CREATE TABLE IF NOT EXISTS memory_index (
              memory_id TEXT PRIMARY KEY REFERENCES memories(id),
              vector_id TEXT, fingerprint TEXT NOT NULL, profile TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_provenance (
              memory_id TEXT PRIMARY KEY REFERENCES memories(id),
              provenance TEXT NOT NULL, detail_json TEXT NOT NULL,
              usage_count INTEGER NOT NULL DEFAULT 0, last_used_at TEXT
            );
            CREATE TABLE IF NOT EXISTS attachments (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, suffix TEXT NOT NULL,
              size INTEGER NOT NULL, content_type TEXT NOT NULL DEFAULT '',
              path TEXT NOT NULL, conversation_id TEXT, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS attachments_created ON attachments(created_at);
            CREATE TABLE IF NOT EXISTS mcp_servers (
              name TEXT PRIMARY KEY, transport TEXT NOT NULL, command TEXT NOT NULL DEFAULT '',
              args_json TEXT NOT NULL DEFAULT '[]', url TEXT NOT NULL DEFAULT '',
              headers_json TEXT NOT NULL DEFAULT '{}', enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS knowledge_memory ON knowledge(memory_id,id);
            CREATE INDEX IF NOT EXISTS revisions_memory ON memory_revisions(memory_id,id);
            CREATE INDEX IF NOT EXISTS messages_scope ON messages(conversation_id,created_at);
            CREATE INDEX IF NOT EXISTS workbench_runs_request ON workbench_runs(request_id);
            """
            + _DREAM_TABLES_SQL
            + _CURRENT_MEMORIES_VIEW_SQL
            + """
            CREATE TRIGGER IF NOT EXISTS memory_no_update BEFORE UPDATE ON memories
              BEGIN SELECT RAISE(ABORT,'Memory records are append only'); END;
            CREATE TRIGGER IF NOT EXISTS memory_no_delete BEFORE DELETE ON memories
              BEGIN SELECT RAISE(ABORT,'Memory records are append only'); END;
            CREATE TRIGGER IF NOT EXISTS message_no_update BEFORE UPDATE ON messages
              BEGIN SELECT RAISE(ABORT,'Messages are append only'); END;
            CREATE TRIGGER IF NOT EXISTS message_no_delete BEFORE DELETE ON messages
              BEGIN SELECT RAISE(ABORT,'Messages are append only'); END;
            """
        )
