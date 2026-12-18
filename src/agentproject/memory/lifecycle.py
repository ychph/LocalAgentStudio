from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from agentproject.storage.db import connect, invalidate_digests


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def archive_expired(path: Path, age_days: int) -> int:
    if not age_days:
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=age_days)).isoformat()
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(
            """SELECT m.id,m.content FROM current_memories m
               WHERE m.status='active' AND MAX(m.updated_at,COALESCE(
                 (SELECT MAX(r.created_at) FROM memory_revisions r
                  WHERE r.memory_id=m.id AND r.reason='user-restored'),m.updated_at)) < ?""",
            (cutoff,),
        ).fetchall()
        if not rows:
            return 0
        stamp = now()
        for row in rows:
            db.execute(
                "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                "VALUES(?,?,?,'user-archived',?)",
                (row["id"], row["content"], row["content"], stamp),
            )
        invalidate_digests(db, memory_ids=[row["id"] for row in rows])
        return len(rows)


def change_status(path: Path, memory_id: str, action: Literal["archived", "restored", "deactivated"]):
    required, status = {
        "archived": ("active", "archived"),
        "restored": ("archived", "active"),
        "deactivated": ("active", "inactive"),
    }[action]
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT content FROM current_memories WHERE id=? AND status=?", (memory_id, required)
        ).fetchone()
        if row is None:
            return None
        db.execute(
            "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
            "VALUES(?,?,?,?,?)",
            (memory_id, row["content"], row["content"], f"user-{action}", now()),
        )
        invalidate_digests(db, memory_ids=[memory_id])
    return {"id": memory_id, "status": status}


def search_records(path: Path, query: str, conversation_id: str | None = None) -> list[dict]:
    query = query.strip()
    if not query:
        return []
    with connect(path) as db:
        if conversation_id:
            rows = db.execute(
                "SELECT id,role,content,created_at FROM messages WHERE conversation_id=? "
                "AND instr(lower(content),lower(?))>0 ORDER BY created_at DESC LIMIT 30",
                (conversation_id, query),
            )
        else:
            rows = db.execute(
                "SELECT id,kind,content,status FROM current_memories WHERE status='archived' "
                "AND instr(lower(content),lower(?))>0 ORDER BY updated_at DESC LIMIT 30",
                (query,),
            )
        return [dict(row) for row in rows]
