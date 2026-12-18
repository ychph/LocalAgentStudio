"""Per-turn history budgeting. Excerpts are derived data, never user memories."""

import json
import os
import re
import tempfile
from collections import OrderedDict
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha1
from pathlib import Path
from time import monotonic

from agentproject.runtime.audit import credential_values, redact

active: ContextVar[dict | None] = ContextVar("active_context", default=None)
previews = OrderedDict()


@lru_cache(maxsize=1)
def tokenizer():
    try:
        import tiktoken

        cache = os.getenv(
            "TIKTOKEN_CACHE_DIR",
            os.getenv("DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")),
        )
        url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        if (
            not cache
            or not (Path(cache) / sha1(url.encode(), usedforsecurity=False).hexdigest()).is_file()
        ):
            return None
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 - optional offline tokenizer
        return None


def count(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    enc = tokenizer()
    return len(enc.encode_ordinary(text)) if enc else (len(text.encode()) + 1) // 2


def window(s):
    fallback = (
        s.lm_studio_context_length
        if s.provider == "lm_studio"
        else 32768
    )
    return max(512, s.context_windows.get(s.model, fallback))


def excerpt(text):
    if len(text) <= 180:
        return text
    lines = re.split(r"(?<=[。！？!?])|(?<=\.)(?=\s)|\n", text)
    unique = list(dict.fromkeys(line.strip() for line in lines if line.strip()))

    def priority(line):
        if re.search(r"必须|禁止|不要|不能|不得|must|never|avoid", line, re.IGNORECASE):
            return 3
        if re.search(r"决定|要求|保留|待办|修复|未完成|优先|需要|请|should", line, re.IGNORECASE):
            return 2
        return int(bool(re.search(r"\d|[a-zA-Z]{3,}", line)))

    ranked = sorted(enumerate(unique), key=lambda pair: -priority(pair[1]))
    selected = sorted(
        (i, line) for i, line in ranked[:3] if priority(line) or line not in (unique[0], unique[-1])
    )
    return " … ".join(dict.fromkeys([text[:48], *(line[:92] for _, line in selected), text[-40:]]))


HISTORY_QUERY = """SELECT m.id,m.role,m.content,e.tokens,e.body FROM messages m LEFT JOIN workbench_runs w ON w.assistant_id=m.id
                LEFT JOIN context_excerpts e ON e.message_id=m.id
                WHERE m.conversation_id=? AND m.rowid<=(SELECT rowid FROM messages WHERE id=?)
                AND NOT EXISTS (SELECT 1 FROM task_snapshots t
                    WHERE t.request_id=coalesce(w.request_id,m.id) AND
                    (t.mode!='general' OR json_extract(t.payload,'$.classification_task') IS NOT NULL))
                AND NOT EXISTS (SELECT 1 FROM workbench_runs old
                    WHERE old.request_id=coalesce(w.request_id,m.id) AND
                    (json_extract(old.details_json,'$.agent_mode')='paper_review'
                     OR json_type(old.details_json,'$.classification')='object'))
                AND coalesce(json_extract(w.details_json,'$.outcome'),'') NOT IN ('failed','partial')
                ORDER BY m.rowid DESC"""


def load_history(db, conversation_id, user_message_id):
    """Load only saved general-dialogue context, scope-filtered by current message."""
    return db.execute(HISTORY_QUERY, (conversation_id, user_message_id)).fetchall()


def prepare(db, rows, req, s):
    rows = list(rows)
    if rows:
        rows.pop(0)  # current request
    limit = max(128, int((window(s) - s.max_output_tokens - count(req.message)) * 0.45))
    recent, older = [], []
    original = 0
    for row in rows:
        cost = row["tokens"] or count({"role": row["role"], "content": row["content"]})
        original += cost
        if (
            not older
            and not req.compact_context
            and original <= limit
            and len(recent) < s.history_messages
        ):
            recent.append({"role": row["role"], "content": row["content"]})
        else:
            older.append(row)
    if req.compact_context:
        # Keep a contiguous prefix of short, recent messages verbatim.
        while older and len(recent) < s.history_messages:
            row = older[0]
            cost = row["tokens"] or count({"role": row["role"], "content": row["content"]})
            if cost > limit or cost > count(
                {
                    "id": row["id"],
                    "role": row["role"],
                    "text": row["body"] or excerpt(row["content"]),
                }
            ):
                break
            recent.append({"role": row["role"], "content": row["content"]})
            older.pop(0)
    if older:
        while recent and sum(count(r["content"]) + 8 for r in recent) > limit * 0.7:
            older.insert(0, rows[len(recent) - 1])
            recent.pop()
    remaining = limit - sum(count(r["content"]) + 8 for r in recent)
    summary = []
    for row in older:
        body = row["body"] or excerpt(row["content"])
        full_cost = row["tokens"] or count({"role": row["role"], "content": row["content"]})
        if row["body"] is None:
            db.execute(
                "INSERT OR IGNORE INTO context_excerpts VALUES(?,?,?)", (row["id"], body, full_cost)
            )
        if remaining < 25:
            continue
        item = {"id": row["id"], "role": row["role"], "text": body}
        if count(item) >= full_cost:
            item = {"role": row["role"], "text": row["content"]}
        cost = count(item)
        if cost <= remaining:
            summary.append(item)
            remaining -= cost
    return {
        "recent": recent[::-1],
        "summary": summary[::-1],
        "original": original,
        "total": len(rows),
        "manual": req.compact_context,
    }


def lookup(history, query, offset):
    hits = [
        r
        for r in reversed(history)
        if query == r.get("id") or query.casefold() in r["content"].casefold()
    ]
    results = []
    for row in hits[:3]:
        text = row["content"]
        start = offset or max(0, text.casefold().find(query.casefold()) - 160)
        results.append(
            {
                "id": row["id"],
                "role": row["role"],
                "offset": start,
                "text": text[start : start + 1000],
                "more": start + 1000 < len(text),
            }
        )
    return {
        "status": "ok",
        "has_data": bool(results),
        "count": len(results),
        "stdout": json.dumps(results, ensure_ascii=False),
    }


def measure(payload, s):
    turn = active.get()
    if turn is None:
        return
    safe = redact(payload, "")
    for secret in credential_values(s):
        safe = redact(safe, secret)
    total = window(s)
    reserve = payload.get("max_tokens", s.max_output_tokens)
    budget = total - reserve
    messages = safe["messages"]
    used = count(safe)
    info = turn["info"]
    info.pop("reported", None)
    info.update(recent_count=0, summary_count=0, history_tokens=0)
    if len(messages) > 1 and messages[1].get("role") == "user":
        try:
            base = json.loads(messages[1]["content"])
        except (ValueError, TypeError):
            base = None
        if isinstance(base, dict) and "request" in base:
            # Only update original payload from the unredacted version.
            base = json.loads(payload["messages"][1]["content"])

            def update():
                payload["messages"] = [*payload["messages"]]
                payload["messages"][1] = {
                    **payload["messages"][1],
                    "content": json.dumps(base, ensure_ascii=False, separators=(",", ":")),
                }
                messages[1]["content"] = payload["messages"][1]["content"]
                return count(safe)

            if used > budget * 0.8:
                for receipt in base.get("execution_state", {}).get("receipts", [])[:-1]:
                    for field in ("stdout", "stderr"):
                        if len(receipt.get(field) or "") > 320:
                            receipt[field] = receipt[field][:150] + " … " + receipt[field][-150:]
                used = update()
            # Preserve the newest material, trim older entries in batches.
            if used > budget and base.get("recent_context") and turn.get("archive"):
                # Preserve IDs when the actual tool contract leaves less room than estimated.
                earlier = list(turn.get("archive", []))
                while used > budget and base["recent_context"]:
                    first = base["recent_context"][0]
                    if not isinstance(first, dict):
                        break
                    match = next(
                        (
                            r
                            for r in earlier
                            if r["role"] == first["role"] and r["content"] == first["content"]
                        ),
                        None,
                    )
                    if match:
                        earlier.remove(match)
                        brief = {
                            "role": first["role"],
                            "id": match["id"],
                            "text": match["body"] or excerpt(match["content"]),
                        }
                        if count(brief) < count(first):
                            base.setdefault("history_summary", []).append(brief)
                        else:
                            base.setdefault("history_summary", []).append(first)
                    base["recent_context"].pop(0)
                    used = update()
            for key in ("history_summary", "recent_context"):
                while used > budget and base.get(key):
                    excess = used - budget
                    while base[key] and excess > 0:
                        excess -= count(base[key].pop(0))
                    used = update()
            info.update(
                recent_count=len(base.get("recent_context", [])),
                summary_count=len(base.get("history_summary", [])),
                history_tokens=count(
                    [base.get("recent_context", []), base.get("history_summary", [])]
                ),
            )
    info.update(
        tokens=used,
        window=total,
        reserve=reserve,
        over_budget=used > budget,
        counter="cl100k_base" if tokenizer() else "bytes/2",
    )
    for secret in credential_values(s):
        safe = redact(safe, secret)
    turn["payload"] = redact(safe, "")


def publish(turn, key):
    preview(key)
    if "payload" not in turn:
        return
    previews[key] = (monotonic(), turn["payload"])
    while len(previews) > 8:
        previews.popitem(last=False)


def preview(key):
    now = monotonic()
    for old, (stamp, _) in list(previews.items()):
        if now - stamp > 900:
            previews.pop(old)
    return previews.get(key, (None, None))[1]
