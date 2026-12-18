"""Offline memory consolidation ("Dreaming") over the authoritative SQLite ledger."""

from datetime import UTC, datetime
import json
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agentproject.config import Settings
from agentproject.memory.engine import sync_index
from agentproject.memory.lifecycle import now
from agentproject.memory.long_term import NO_MEMORY, SECRET
from agentproject.runtime.audit import audit_scope, credential_values
from agentproject.runtime.llm import complete
from agentproject.runtime.protocol import json_payload
from agentproject.runtime.workbench import resolve
from agentproject.storage.db import connect, ensure_dream_tables


class DreamMergeOp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["merge"]
    source_ids: list[str] = Field(min_length=2, max_length=8)
    kind: Literal["preference", "fact", "project", "experience"]
    content: str = Field(min_length=2, max_length=500)
    reason: str = Field(default="", max_length=240)


class DreamPromoteOp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["promote"]
    memory_id: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=2, max_length=500)
    reason: str = Field(default="", max_length=240)


class DreamSupersedeOp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["supersede"]
    old_id: str = Field(min_length=1, max_length=80)
    new_content: str = Field(min_length=2, max_length=500)
    reason: str = Field(default="", max_length=240)


class DreamArchiveOp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["archive"]
    memory_id: str = Field(min_length=1, max_length=80)
    reason: str = Field(default="", max_length=240)


class DreamConflictOp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["flag_conflict"]
    memory_ids: list[str] = Field(min_length=2, max_length=6)
    reason: str = Field(default="", max_length=240)


DreamOperation = Annotated[
    DreamMergeOp | DreamPromoteOp | DreamSupersedeOp | DreamArchiveOp | DreamConflictOp,
    Field(discriminator="op"),
]


class DreamPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operations: list[DreamOperation] = Field(default_factory=list, max_length=24)
    digest: str = Field(default="", max_length=1200)


def active_dream_scopes(settings: Settings) -> list[str]:
    """Return user/project scopes eligible for offline consolidation (never conversation-only scopes)."""
    if not settings.database_path.exists():
        return []
    ensure_dream_tables(settings.database_path)
    with connect(settings.database_path) as db:
        rows = db.execute("""
            SELECT DISTINCT coalesce(md.scope, 'user:universal') AS scope
            FROM current_memories m
            LEFT JOIN memory_metadata md ON md.memory_id = m.id
            WHERE m.status = 'active'
              AND (coalesce(md.scope, 'user:universal') = 'user:universal'
                   OR md.scope LIKE 'project:%')
            ORDER BY scope
        """).fetchall()
    return [row["scope"] for row in rows]


def dream_model_allowed(settings: Settings, target: Settings) -> tuple[bool, str]:
    """Ensure remote/cloud models only receive dream packets when history/remote sharing is enabled."""
    if target.provider in {"deepseek", "glm"}:
        if not target.includes_saved_context():
            return False, "cloud_context_disabled"
        return True, "ok"
    host = urlsplit(target.base_url).hostname
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True, "ok"
    if not settings.memory_auto_capture_remote:
        return False, "cloud_context_disabled"
    return True, "ok"


def _fingerprint(row) -> str:
    return f"{row['updated_at']}|{row['status']}|{row['scope']}"


def _contains_secret(text: str, secrets: tuple[str, ...]) -> bool:
    return bool(SECRET.search(text) or any(len(sec) >= 8 and sec in text for sec in secrets))


def should_dream(settings: Settings, scope: str, *, active_tasks: int = 0,
                 model_settings: Settings | None = None) -> tuple[bool, str]:
    """Check the four gating conditions and cloud-sharing policy before running an offline dream cycle."""
    if active_tasks > 0:
        return False, "active_tasks"
    try:
        target = model_settings or resolve_dream_model(settings)
    except ValueError:
        return False, "model_not_configured"
    allowed, gate_reason = dream_model_allowed(settings, target)
    if not allowed:
        return False, gate_reason
    if not (scope == "user:universal" or scope.startswith("project:")):
        return False, "unsupported_scope"
    if not settings.database_path.exists():
        return False, "no_database"
    ensure_dream_tables(settings.database_path)
    with connect(settings.database_path) as db:
        running = db.execute(
            "SELECT 1 FROM dream_runs WHERE scope=? AND status='running' LIMIT 1",
            (scope,),
        ).fetchone()
        if running:
            return False, "already_running"
        last = db.execute(
            "SELECT watermark_rowid, finished_at, created_at FROM dream_runs "
            "WHERE scope=? AND status='done' ORDER BY rowid DESC LIMIT 1",
            (scope,),
        ).fetchone()
        watermark = int(last["watermark_rowid"]) if last else 0
        if last and settings.memory_dream_interval_hours > 0:
            stamp = last["finished_at"] or last["created_at"]
            try:
                elapsed_hours = (datetime.now(UTC) - datetime.fromisoformat(stamp)).total_seconds() / 3600
            except ValueError:
                elapsed_hours = float("inf")
            if elapsed_hours < settings.memory_dream_interval_hours:
                return False, "interval_not_elapsed"
        new_messages = db.execute("""
            SELECT COUNT(*) FROM messages req
            LEFT JOIN workbench_runs w ON w.request_id = req.id
            LEFT JOIN memory_jobs mj ON mj.id = req.id
            WHERE req.role = 'user' AND req.rowid > ?
              AND coalesce(json_extract(w.details_json, '$.memory_scope'), mj.scope) = ?
        """, (watermark, scope)).fetchone()[0]
        raw_notes = db.execute("""
            SELECT COUNT(*) FROM current_memories m
            LEFT JOIN memory_metadata md ON md.memory_id = m.id
            LEFT JOIN memory_provenance p ON p.memory_id = m.id
            WHERE m.status = 'active'
              AND coalesce(md.scope, 'user:universal') = ?
              AND coalesce(json_extract(p.detail_json, '$.tier'), 'raw') != 'consolidated'
        """, (scope,)).fetchone()[0]
    if new_messages < settings.memory_dream_min_new_messages and raw_notes < settings.memory_dream_min_raw_notes:
        return False, "insufficient_new_material"
    return True, "ready"


def _parse_detail(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def gather_scope_packet(settings: Settings, scope: str) -> dict:
    """Gather current active memories, protected flags, and scope-isolated run summaries after watermark."""
    ensure_dream_tables(settings.database_path)
    secrets = tuple(credential_values(settings))
    with connect(settings.database_path) as db:
        last = db.execute(
            "SELECT watermark_rowid FROM dream_runs WHERE scope=? AND status='done' ORDER BY rowid DESC LIMIT 1",
            (scope,),
        ).fetchone()
        last_watermark = int(last["watermark_rowid"]) if last else 0
        max_rowid = int(db.execute("""
            SELECT coalesce(MAX(req.rowid), ?)
            FROM messages req
            LEFT JOIN workbench_runs w ON w.request_id = req.id
            LEFT JOIN memory_jobs mj ON mj.id = req.id
            WHERE req.role = 'user'
              AND coalesce(json_extract(w.details_json, '$.memory_scope'), mj.scope) = ?
        """, (last_watermark, scope)).fetchone()[0])

        rows = db.execute("""
            SELECT m.id, m.kind, m.content, m.created_at, m.updated_at,
                   coalesce(md.scope, 'user:universal') AS scope,
                   coalesce(md.aliases_json, '[]') AS aliases_json,
                   coalesce(p.provenance, '') AS provenance,
                   coalesce(p.detail_json, '{}') AS detail_json,
                   coalesce(p.usage_count, 0) AS usage_count,
                   p.last_used_at,
                   EXISTS(SELECT 1 FROM knowledge k WHERE k.memory_id=m.id AND k.source='user-confirmed') AS has_confirmed,
                   EXISTS(SELECT 1 FROM memory_revisions r WHERE r.memory_id=m.id
                          AND r.reason IN ('user-created', 'user-corrected')) AS user_authored
            FROM current_memories m
            LEFT JOIN memory_metadata md ON md.memory_id = m.id
            LEFT JOIN memory_provenance p ON p.memory_id = m.id
            WHERE m.status = 'active' AND coalesce(md.scope, 'user:universal') = ?
            ORDER BY m.updated_at DESC, m.id
            LIMIT 120
        """, (scope,)).fetchall()

        consolidated = []
        raw_notes = []
        notes_by_id = {}
        for row in rows:
            if _contains_secret(row["content"], secrets):
                continue
            detail = _parse_detail(row["detail_json"])
            aliases = json.loads(row["aliases_json"] or "[]")
            protected = bool(row["has_confirmed"] or row["user_authored"] or row["provenance"] == "manual")
            tier = "consolidated" if detail.get("tier") == "consolidated" else "raw"
            entry = {
                "id": row["id"],
                "kind": row["kind"],
                "content": row["content"],
                "tier": tier,
                "protected": protected,
                "aliases": aliases,
                "usage_count": row["usage_count"],
                "last_used_at": row["last_used_at"],
                "created_at": row["created_at"][:10],
                "updated_at": row["updated_at"][:10],
                **({"verification_status": detail["verification_status"]}
                   if detail.get("verification_status") else {}),
            }
            notes_by_id[row["id"]] = entry
            if tier == "consolidated":
                consolidated.append(entry)
            else:
                raw_notes.append(entry)

        recent_runs = []
        msg_rows = db.execute("""
            SELECT req.rowid AS rowid, req.content AS query, req.created_at, w.details_json
            FROM messages req
            LEFT JOIN workbench_runs w ON w.request_id = req.id
            LEFT JOIN memory_jobs mj ON mj.id = req.id
            WHERE req.role = 'user' AND req.rowid > ?
              AND coalesce(json_extract(w.details_json, '$.memory_scope'), mj.scope) = ?
            ORDER BY req.rowid DESC LIMIT 20
        """, (last_watermark, scope)).fetchall()
        for row in reversed(msg_rows):
            text = (row["query"] or "").strip()
            if not text or NO_MEMORY.search(text) or _contains_secret(text, secrets):
                continue
            summary = {"date": row["created_at"][:10], "query": text[:180]}
            if row["details_json"]:
                details = _parse_detail(row["details_json"])
                summary["outcome"] = details.get("outcome") or details.get("goal_status")
                if changed := details.get("changed_files"):
                    summary["changed_files"] = [
                        item.get("path") for item in changed[:6] if isinstance(item, dict) and item.get("path")
                    ]
                if details.get("reason"):
                    summary["reason"] = str(details["reason"])[:120]
            recent_runs.append(summary)

        digest_row = db.execute(
            "SELECT digest_text, source_ids_json, source_fingerprints_json, dream_run_id, updated_at "
            "FROM memory_digests WHERE scope=?",
            (scope,),
        ).fetchone()
        previous_digest = dict(digest_row) if digest_row else None

    return {
        "scope": scope,
        "today": datetime.now(UTC).strftime("%Y-%m-%d"),
        "last_watermark": last_watermark,
        "watermark_rowid": max(last_watermark, max_rowid),
        "consolidated": consolidated,
        "raw": raw_notes,
        "notes_by_id": notes_by_id,
        "recent_runs": recent_runs,
        "previous_digest": previous_digest,
    }


def resolve_dream_model(settings: Settings) -> Settings:
    model_id = (settings.memory_dream_model_id or "").strip()
    try:
        return resolve(settings, model_id) if model_id else settings.for_model()
    except KeyError as exc:
        raise ValueError("AGENT_MEMORY_DREAM_MODEL_ID 不是可用的模型 ID。") from exc


async def plan_dream_ops(settings: Settings, packet: dict,
                         model_settings: Settings | None = None) -> tuple[DreamPlan, str]:
    """Ask the configured model to propose bounded consolidation operations and a compact digest."""
    target = model_settings or resolve_dream_model(settings)
    allowed, _ = dream_model_allowed(settings, target)
    if not allowed:
        raise PermissionError("当前远端模型已关闭历史上下文共享，禁止向其发送记忆进行整理。")
    payload = {
        "scope": packet["scope"],
        "today": packet["today"],
        "consolidated_memories": packet["consolidated"],
        "raw_memories": packet["raw"],
        "recent_runs": packet["recent_runs"],
        "previous_digest": (packet["previous_digest"] or {}).get("digest_text", ""),
    }
    messages = [
        {"role": "system", "content": (
            "你是离线记忆整理器（Dreaming Consolidator）。任务是整理同一作用域内的长期记忆：\n"
            "1. merge: 把多条重复、碎片化的同主题 raw 记忆合并为 1 条高密度 consolidated 规则。\n"
            "2. promote: 把高价值的单条 raw 记忆规范化（将相对时间固化为 YYYY-MM-DD）升格为 consolidated。\n"
            "3. supersede: 当新记忆明确推翻旧的 raw 记忆时，用 new_content 替代 old_id。\n"
            "4. archive: 归档过时、无效或已被满足的噪音 raw 记忆。\n"
            "5. flag_conflict: 当两条记忆存在语义矛盾（或涉及 protected=true 的用户记忆需要更改）时标记冲突，不要静默修改。\n"
            "硬性约束：\n"
            "- 绝对不要对 protected=true 的条目执行 merge/supersede/archive/promote；如与新事实冲突只能使用 flag_conflict。\n"
            "- 仅引用输入中实际存在的 id；不要编造记忆，不要写入任何密钥或敏感口令。\n"
            "- 同时输出紧凑的 digest（<= 800 字），作为下轮对话启动时的记忆索引目录。"
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    model = target.model_copy(update={
        "max_output_tokens": max(target.max_output_tokens, 1800),
        "temperature": 0,
    })
    with audit_scope(stage="memory_dream", scope=packet["scope"]):
        raw = await complete(messages, model, schema=DreamPlan.model_json_schema())
    plan = DreamPlan.model_validate_json(json_payload(raw))
    return plan, target.model


def _build_fallback_digest(notes: list[dict], max_chars: int) -> str:
    if not notes:
        return ""
    ordered = sorted(
        notes,
        key=lambda n: (n.get("tier") == "consolidated", n.get("protected", False), n.get("usage_count", 0)),
        reverse=True,
    )
    lines = []
    used = 0
    for note in ordered:
        line = f"- [{note['kind']}] {note['content'].strip()}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _merge_aliases(notes_by_id: dict[str, dict], ids: list[str]) -> list[str]:
    merged = []
    seen = set()
    for nid in ids:
        for alias in notes_by_id.get(nid, {}).get("aliases", []):
            key = str(alias).strip()
            if key and key not in seen:
                seen.add(key)
                merged.append(key)
    return merged


def apply_dream_ops(settings: Settings, scope: str, packet: dict, plan: DreamPlan, *,
                    dry_run: bool = False, model_name: str = "") -> dict:
    """Validate DreamPlan against guardrails and atomically apply (or preview if dry_run=True)."""
    ensure_dream_tables(settings.database_path)
    notes_by_id = packet["notes_by_id"]
    run_id = f"dream-{uuid4().hex[:12]}"
    stamp = now()

    consumed: set[str] = set()
    to_create: list[dict] = []
    to_archive: list[tuple[str, str]] = []  # (memory_id, reason_prefix)
    conflicts: list[dict] = []
    skipped: list[dict] = []

    def reject(op_dump: dict, why: str) -> None:
        skipped.append({"op": op_dump, "reason": why})

    for op in plan.operations:
        op_dump = op.model_dump()
        if op.op == "flag_conflict":
            valid_ids = [mid for mid in dict.fromkeys(op.memory_ids) if mid in notes_by_id]
            if len(valid_ids) < 2:
                reject(op_dump, "冲突记忆不足两条有效记录")
                continue
            conflicts.append({"memory_ids": valid_ids, "reason": op.reason})
            continue

        if op.op == "merge":
            sids = list(dict.fromkeys(op.source_ids))
            if len(sids) < 2 or any(mid not in notes_by_id for mid in sids):
                reject(op_dump, "merge 包含不存在或跨作用域的记忆 ID")
                continue
            if any(mid in consumed for mid in sids):
                reject(op_dump, "merge 引用了已被本轮其他操作处理的记忆 ID")
                continue
            if SECRET.search(op.content):
                reject(op_dump, "新内容包含敏感凭据模式")
                continue
            if any(notes_by_id[mid]["protected"] for mid in sids):
                conflicts.append({
                    "memory_ids": sids,
                    "reason": f"[保护用户记忆转人工确认] {op.reason}",
                    "proposed_content": op.content,
                })
                continue
            consumed.update(sids)
            to_create.append({
                "id": str(uuid4()),
                "kind": op.kind,
                "content": op.content.strip(),
                "aliases": _merge_aliases(notes_by_id, sids),
                "detail": {"tier": "consolidated", "dream_run_id": run_id,
                           "merged_from": sids, "reason": op.reason},
            })
            for mid in sids:
                to_archive.append((mid, f"dream-merged:{run_id}"))
            continue

        if op.op == "promote":
            mid = op.memory_id
            if mid not in notes_by_id or mid in consumed:
                reject(op_dump, "promote 目标不存在或已被处理")
                continue
            if SECRET.search(op.content):
                reject(op_dump, "新内容包含敏感凭据模式")
                continue
            target_note = notes_by_id[mid]
            if target_note["protected"]:
                conflicts.append({
                    "memory_ids": [mid],
                    "reason": f"[保护用户记忆转人工确认] {op.reason}",
                    "proposed_content": op.content,
                })
                continue
            consumed.add(mid)
            to_create.append({
                "id": str(uuid4()),
                "kind": target_note["kind"],
                "content": op.content.strip(),
                "aliases": list(target_note.get("aliases", [])),
                "detail": {"tier": "consolidated", "dream_run_id": run_id,
                           "promoted_from": mid, "reason": op.reason},
            })
            to_archive.append((mid, f"dream-merged:{run_id}"))
            continue

        if op.op == "supersede":
            mid = op.old_id
            if mid not in notes_by_id or mid in consumed:
                reject(op_dump, "supersede 目标不存在或已被处理")
                continue
            if SECRET.search(op.new_content):
                reject(op_dump, "新内容包含敏感凭据模式")
                continue
            target_note = notes_by_id[mid]
            if target_note["protected"]:
                conflicts.append({
                    "memory_ids": [mid],
                    "reason": f"[保护用户记忆转人工确认] {op.reason}",
                    "proposed_content": op.new_content,
                })
                continue
            consumed.add(mid)
            to_create.append({
                "id": str(uuid4()),
                "kind": target_note["kind"],
                "content": op.new_content.strip(),
                "aliases": list(target_note.get("aliases", [])),
                "detail": {"tier": "consolidated", "dream_run_id": run_id,
                           "supersedes": mid, "reason": op.reason},
            })
            to_archive.append((mid, f"dream-superseded:{run_id}"))
            continue

        if op.op == "archive":
            mid = op.memory_id
            if mid not in notes_by_id or mid in consumed:
                reject(op_dump, "archive 目标不存在或已被处理")
                continue
            if notes_by_id[mid]["protected"]:
                conflicts.append({
                    "memory_ids": [mid],
                    "reason": f"[保护用户记忆禁止自动归档] {op.reason}",
                })
                continue
            consumed.add(mid)
            to_archive.append((mid, f"dream-archived:{run_id}"))

    # Compute resulting active view for digest compilation.
    archived_set = {mid for mid, _ in to_archive}
    resulting_notes = [note for mid, note in notes_by_id.items() if mid not in archived_set]
    resulting_notes.extend(
        {"id": item["id"], "kind": item["kind"], "content": item["content"],
         "tier": "consolidated", "protected": False, "usage_count": 0}
        for item in to_create
    )
    max_digest = settings.memory_dream_digest_chars
    digest_text = (plan.digest or "").strip()
    if not digest_text or SECRET.search(digest_text):
        digest_text = _build_fallback_digest(resulting_notes, max_digest)
    else:
        digest_text = digest_text[:max_digest]

    if dry_run:
        return {
            "run_id": None,
            "status": "dry_run",
            "scope": scope,
            "model": model_name,
            "watermark_rowid": packet["watermark_rowid"],
            "would_create": [{"kind": c["kind"], "content": c["content"], "detail": c["detail"]} for c in to_create],
            "would_archive": [{"id": mid, "content": notes_by_id[mid]["content"], "reason": reason}
                              for mid, reason in to_archive],
            "conflicts": conflicts,
            "skipped": skipped,
            "digest": digest_text,
        }

    created_ids: list[str] = []
    archived_ids: list[str] = []
    with connect(settings.database_path) as db:
        db.execute("BEGIN IMMEDIATE")
        # Re-check live active status inside transaction before applying mutations.
        live_rows = {
            r["id"]: r["content"]
            for r in db.execute(
                "SELECT m.id, m.content FROM current_memories m "
                "LEFT JOIN memory_metadata md ON md.memory_id=m.id "
                "WHERE m.status='active' AND coalesce(md.scope,'user:universal')=?",
                (scope,),
            ).fetchall()
        }
        valid_archive = [(mid, reason) for mid, reason in to_archive if mid in live_rows]
        valid_archive_ids = {mid for mid, _ in valid_archive}
        for item in to_create:
            refs = (item["detail"].get("merged_from")
                    or ([item["detail"]["promoted_from"]] if item["detail"].get("promoted_from") else [])
                    or ([item["detail"]["supersedes"]] if item["detail"].get("supersedes") else []))
            if refs and not all(rid in valid_archive_ids for rid in refs):
                continue
            db.execute(
                "INSERT INTO memories(id,kind,content,status,created_at,updated_at,source_message_id) "
                "VALUES(?,?,?,'active',?,?,NULL)",
                (item["id"], item["kind"], item["content"], stamp, stamp),
            )
            db.execute(
                "INSERT INTO memory_metadata VALUES(?,?,?)",
                (item["id"], scope, json.dumps(item["aliases"], ensure_ascii=False)),
            )
            db.execute(
                "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                "VALUES(?,NULL,?,?,?)",
                (item["id"], item["content"], f"dream-created:{run_id}", stamp),
            )
            db.execute(
                "INSERT INTO memory_provenance(memory_id,provenance,detail_json) VALUES(?,?,?)",
                (item["id"], "dream", json.dumps(item["detail"], ensure_ascii=False)),
            )
            created_ids.append(item["id"])

        for mid, reason in valid_archive:
            old_text = live_rows[mid]
            db.execute(
                "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                "VALUES(?,?,?,?,?)",
                (mid, old_text, old_text, reason, stamp),
            )
            archived_ids.append(mid)

        prev_row = db.execute(
            "SELECT scope, digest_text, source_ids_json, source_fingerprints_json, dream_run_id, updated_at "
            "FROM memory_digests WHERE scope=?",
            (scope,),
        ).fetchone()
        previous_digest_json = json.dumps(dict(prev_row), ensure_ascii=False) if prev_row else None
        live_after = db.execute(
            "SELECT m.id, m.updated_at, m.status, coalesce(md.scope, 'user:universal') AS scope "
            "FROM current_memories m LEFT JOIN memory_metadata md ON md.memory_id=m.id "
            "WHERE m.status='active' AND coalesce(md.scope, 'user:universal')=?",
            (scope,),
        ).fetchall()
        source_ids = [row["id"] for row in live_after]
        source_fingerprints = {row["id"]: _fingerprint(row) for row in live_after}
        db.execute("""
            INSERT INTO memory_digests(
              scope, digest_text, source_ids_json, source_fingerprints_json, dream_run_id, updated_at
            ) VALUES(?,?,?,?,?,?)
            ON CONFLICT(scope) DO UPDATE SET
              digest_text=excluded.digest_text,
              source_ids_json=excluded.source_ids_json,
              source_fingerprints_json=excluded.source_fingerprints_json,
              dream_run_id=excluded.dream_run_id,
              updated_at=excluded.updated_at
        """, (
            scope,
            digest_text,
            json.dumps(source_ids, ensure_ascii=False),
            json.dumps(source_fingerprints, ensure_ascii=False),
            run_id,
            stamp,
        ))

        applied_payload = {"created_ids": created_ids, "archived_ids": archived_ids}
        db.execute("""
            INSERT INTO dream_runs(
              id, scope, status, watermark_rowid, model, ops_json, applied_json,
              conflicts_json, previous_digest_json, error, created_at, finished_at
            ) VALUES(?, ?, 'done', ?, ?, ?, ?, ?, ?, NULL, ?, ?)
        """, (
            run_id,
            scope,
            packet["watermark_rowid"],
            model_name,
            json.dumps([op.model_dump() for op in plan.operations], ensure_ascii=False),
            json.dumps(applied_payload, ensure_ascii=False),
            json.dumps(conflicts, ensure_ascii=False),
            previous_digest_json,
            stamp,
            now(),
        ))

    if settings.memory_backend == "mem0":
        try:
            sync_index(settings)
        except Exception:
            pass

    return {
        "run_id": run_id,
        "status": "done",
        "scope": scope,
        "model": model_name,
        "watermark_rowid": packet["watermark_rowid"],
        "created_ids": created_ids,
        "archived_ids": archived_ids,
        "conflicts": conflicts,
        "skipped": skipped,
        "digest": digest_text,
    }


def rollback_dream(settings: Settings, run_id: str) -> dict:
    """Undo a completed dream run by appending rollback revisions and restoring the previous digest."""
    ensure_dream_tables(settings.database_path)
    stamp = now()
    deactivated: list[str] = []
    restored: list[str] = []
    with connect(settings.database_path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM dream_runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Dream run not found: {run_id}")
        if row["status"] != "done":
            raise ValueError(f"Dream run {run_id} has status={row['status']!r}, cannot rollback")
        scope = row["scope"]
        applied = json.loads(row["applied_json"] or "{}")
        for cid in applied.get("created_ids", []):
            mem = db.execute("SELECT content, status FROM current_memories WHERE id=?", (cid,)).fetchone()
            if mem and mem["status"] == "active":
                db.execute(
                    "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                    "VALUES(?,?,?,?,?)",
                    (cid, mem["content"], mem["content"], "dream-rollback-deactivate", stamp),
                )
                deactivated.append(cid)
        for aid in applied.get("archived_ids", []):
            mem = db.execute("SELECT content, status FROM current_memories WHERE id=?", (aid,)).fetchone()
            if mem and mem["status"] != "active":
                db.execute(
                    "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                    "VALUES(?,?,?,?,?)",
                    (aid, mem["content"], mem["content"], "dream-rollback-restore", stamp),
                )
                restored.append(aid)

        if row["previous_digest_json"]:
            prev = json.loads(row["previous_digest_json"])
            db.execute("""
                INSERT INTO memory_digests(
                  scope, digest_text, source_ids_json, source_fingerprints_json, dream_run_id, updated_at
                ) VALUES(?,?,?,?,?,?)
                ON CONFLICT(scope) DO UPDATE SET
                  digest_text=excluded.digest_text,
                  source_ids_json=excluded.source_ids_json,
                  source_fingerprints_json=excluded.source_fingerprints_json,
                  dream_run_id=excluded.dream_run_id,
                  updated_at=excluded.updated_at
            """, (
                scope,
                prev["digest_text"],
                prev["source_ids_json"],
                prev.get("source_fingerprints_json") or "{}",
                prev.get("dream_run_id"),
                prev["updated_at"],
            ))
        else:
            db.execute("DELETE FROM memory_digests WHERE scope=?", (scope,))

        db.execute("UPDATE dream_runs SET status='rolled_back', finished_at=? WHERE id=?", (stamp, run_id))

    if settings.memory_backend == "mem0":
        try:
            sync_index(settings)
        except Exception:
            pass

    return {
        "run_id": run_id,
        "scope": scope,
        "status": "rolled_back",
        "deactivated_ids": deactivated,
        "restored_ids": restored,
    }


async def run_dream(settings: Settings, scope: str, *, dry_run: bool = False,
                    force: bool = False, model_settings: Settings | None = None) -> dict:
    """Execute a full dream consolidation cycle for one scope."""
    try:
        target = model_settings or resolve_dream_model(settings)
    except ValueError as exc:
        return {"run_id": None, "status": "skipped", "scope": scope, "reason": str(exc)}
    allowed, gate_reason = dream_model_allowed(settings, target)
    if not allowed:
        return {"run_id": None, "status": "blocked", "scope": scope, "reason": gate_reason}
    if not force:
        ok, gate_reason = should_dream(settings, scope, model_settings=target)
        if not ok:
            return {"run_id": None, "status": "skipped", "scope": scope, "reason": gate_reason}
    packet = gather_scope_packet(settings, scope)
    if not packet["raw"] and not packet["consolidated"]:
        return {"run_id": None, "status": "skipped", "scope": scope, "reason": "no_active_memories"}
    plan, model_name = await plan_dream_ops(settings, packet, model_settings=target)
    return apply_dream_ops(settings, scope, packet, plan, dry_run=dry_run, model_name=model_name)


def list_dreams(settings: Settings, scope: str | None = None, limit: int = 20) -> list[dict]:
    if not settings.database_path.exists():
        return []
    ensure_dream_tables(settings.database_path)
    with connect(settings.database_path) as db:
        if scope:
            rows = db.execute(
                "SELECT id, scope, status, watermark_rowid, model, applied_json, conflicts_json, "
                "error, created_at, finished_at FROM dream_runs WHERE scope=? ORDER BY rowid DESC LIMIT ?",
                (scope, limit),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT id, scope, status, watermark_rowid, model, applied_json, conflicts_json, "
                "error, created_at, finished_at FROM dream_runs ORDER BY rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["applied"] = json.loads(item.pop("applied_json") or "{}")
        item["conflicts"] = json.loads(item.pop("conflicts_json") or "[]")
        items.append(item)
    return items


def load_digests(settings: Settings, scopes: tuple[str, ...]) -> str:
    """Load pre-compiled memory digests after verifying every cited source note is active and unchanged."""
    if not scopes or not settings.database_path.exists():
        return ""
    ensure_dream_tables(settings.database_path)
    placeholders = ",".join("?" for _ in scopes)
    by_scope: dict[str, str] = {}
    stale_scopes: list[str] = []
    with connect(settings.database_path) as db:
        rows = db.execute(
            f"SELECT scope, digest_text, source_ids_json, source_fingerprints_json "
            f"FROM memory_digests WHERE scope IN ({placeholders})",
            tuple(scopes),
        ).fetchall()
        for row in rows:
            scope = row["scope"]
            try:
                source_ids = json.loads(row["source_ids_json"] or "[]")
                source_fps = json.loads(row["source_fingerprints_json"] or "{}")
            except ValueError:
                stale_scopes.append(scope)
                continue
            if source_ids:
                id_placeholders = ",".join("?" for _ in source_ids)
                live = {
                    item["id"]: item
                    for item in db.execute(
                        f"SELECT m.id, m.updated_at, m.status, coalesce(md.scope, 'user:universal') AS scope "
                        f"FROM current_memories m LEFT JOIN memory_metadata md ON md.memory_id=m.id "
                        f"WHERE m.id IN ({id_placeholders})",
                        tuple(source_ids),
                    ).fetchall()
                }
                valid = all(
                    (entry := live.get(sid)) is not None
                    and entry["status"] == "active"
                    and entry["scope"] == scope
                    and (sid not in source_fps or _fingerprint(entry) == source_fps[sid])
                    for sid in source_ids
                )
                if not valid:
                    stale_scopes.append(scope)
                    continue
            text = (row["digest_text"] or "").strip()
            if text:
                by_scope[scope] = text
        if stale_scopes:
            stale_placeholders = ",".join("?" for _ in stale_scopes)
            db.execute(
                f"DELETE FROM memory_digests WHERE scope IN ({stale_placeholders})",
                tuple(stale_scopes),
            )
    parts = [f"[{s}]\n{by_scope[s]}" for s in scopes if by_scope.get(s)]
    if not parts:
        return ""
    return "\n\n".join(parts)[:settings.memory_dream_digest_chars]
