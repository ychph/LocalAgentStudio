import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.memory.engine import index_profile
from agentproject.memory.long_term import recall
from agentproject.runtime.agent_loop import context
from agentproject.storage.db import connect, initialize


def note(identity, kind, content, **fields):
    scope = fields.pop("scope", "user:universal")
    return {"id": identity, "kind": kind, "content": content, "scope": scope, "scopes": [scope],
            "owner": "local", "status": "active", **fields}


class MemorySlotsTests(TestCase):
    def test_vector_hit_cannot_bypass_explicit_alias(self):
        with TemporaryDirectory() as tmp:
            settings = Settings(_env_file=None, loop_version="v4", memory_backend="mem0",
                                database_path=Path(tmp) / "memories.sqlite")
            initialize(settings.database_path)
            with connect(settings.database_path) as db:
                db.execute("INSERT INTO memories(id,kind,content,status,created_at,updated_at) "
                           "VALUES('private','project','service port 7134','active','now','now')")
                db.execute("INSERT INTO memory_metadata VALUES('private', 'project:alpha', '[\"Nimbus\"]')")
                db.execute("INSERT INTO memory_index VALUES('private', 'vector', 'now|active|project:alpha', ?)",
                           (index_profile(settings),))
            keyed = note("private", "project", "service port 7134", scope="project:alpha", aliases=["Nimbus"])
            other = note("general", "fact", "service port documentation")
            hit = {"id": "vector", "metadata": {"ledger_id": "private"}, "score": .99}
            with patch("agentproject.memory.long_term.get_index") as index:
                index.return_value.search.return_value = [hit]
                baseline = settings.model_copy(update={"loop_version": "v2"})
                query = "service port"
                self.assertEqual(recall(baseline, query, "project:alpha", None, [keyed, other], mode="search")[0]["id"],
                                 "private")
                self.assertEqual([n["id"] for n in recall(settings, query, "project:alpha", None, [keyed, other],
                                                         mode="search")], ["general"])
                self.assertEqual([n["id"] for n in recall(settings, "Nimbus service port", "project:alpha", None,
                                                         [keyed, other], mode="search")], ["private"])

    def test_verified_experience_is_selected_for_failure_or_explicit_request(self):
        settings = Settings(_env_file=None, loop_version="v4")
        rows = [
            note("unverified", "experience", "sqlite locked：临时删除文件", experience_status="unverified"),
            note("verified", "experience", "sqlite locked：等待事务结束并复测", experience_status="verified_retest"),
            note("fact", "fact", "sqlite locked 日志在本地"),
        ]
        def ids(query, mode, error=""):
            return [r["id"] for r in recall(settings, query, "user:universal", None, rows, mode=mode, error=error)]
        self.assertEqual(ids("sqlite locked", "preview"), ["fact"])
        self.assertCountEqual(ids("sqlite locked 经验", "preview"), ["fact", "verified"])
        self.assertEqual(ids("继续", "failure", "sqlite locked"), ["verified"])
        self.assertIn("unverified", ids("sqlite locked", "search"))

    def test_v4_keeps_multiple_current_sources_and_respects_version(self):
        settings = Settings(_env_file=None, loop_version="v4")
        receipts = []
        for i, path in enumerate(("store.py", "checkout.py", "app.py"), 1):
            receipts.extend([
                {"id": 2 * i - 1, "tool": "apply_patch", "status": "failed", "path": path, "error": "mismatch"},
                {"id": 2 * i, "tool": "read_file", "status": "ok", "path": path, "file_read_key": path,
                 "file_read_version": 0, "stdout": "import sqlite3\n# relevant source\n", "start_line": 1},
            ])
        state = {"query": "fix the project", "settings": settings, "candidates": [], "history": [],
                 "require_project_verification": True, "receipts": receipts,
                 "file_revisions": {"store.py": 1}}
        messages, _ = context(state, native=False)
        excerpts = json.loads(messages[1]["content"])["execution_state"]["repair_sources"]
        self.assertEqual([(e["path"], e["receipt"], e["version"]) for e in excerpts],
                         [("app.py", 6, 0), ("checkout.py", 4, 0)])
        state["settings"] = settings.model_copy(update={"loop_version": "v2"})
        messages, _ = context(state, native=False)
        self.assertEqual(json.loads(messages[1]["content"])["execution_state"]["repair_source"]["path"], "app.py")


class MemorySlotsWebTests(TestCase):
    def test_real_api_uses_scoped_slots_and_observes_archival_on_next_turn(self):
        with TemporaryDirectory() as directory:
            settings = Settings(_env_file=None, database_path=Path(directory) / "memory.db", log_enabled=False,
                                memory_backend="sqlite", mcp_enabled=False)
            model = AsyncMock(return_value='{"answer":"ok"}')
            with (patch("agentproject.main.get_settings", return_value=settings),
                  patch("agentproject.runtime.agent_loop.complete", model), TestClient(app) as client):
                def create(kind, content, scope="project:alpha", aliases=()):
                    return client.post("/api/memories", json={"kind": kind, "content": content,
                        "scope": scope, "aliases": list(aliases)}).raise_for_status().json()["id"]
                fact = create("project", "sqlite schema fixture")
                pref = create("preference", "sqlite schema output uses plain text")
                outside = create("project", "sqlite schema port 9212", "project:beta")
                keyed = create("project", "sqlite schema port 8140", aliases=("Nimbus",))
                for text in ("sqlite schema naming", "sqlite schema version", "sqlite schema table"):
                    create("fact", text)
                def ask(query, version="v4"):
                    response = client.post("/api/chat", json={"message": query, "model_id": "lm_studio",
                        "loop_version": version, "memory_scope": "project:alpha"}).raise_for_status().json()
                    return response, json.loads(model.await_args.args[0][1]["content"])

                response, prompt = ask("sqlite schema")
                self.assertEqual(response["loop_version"], "v4")
                ids = {r["id"] for r in response["used_memories"]}
                self.assertIn(pref, ids)
                self.assertNotIn(outside, ids)
                self.assertNotIn(keyed, ids)
                self.assertLessEqual(len(ids), 3)
                self.assertIn("facts", prompt["memory_slots"])
                self.assertEqual(prompt["memory_slots"]["preference"][0]["id"], pref)
                matched, _ = ask("Nimbus sqlite schema")
                self.assertEqual([m["id"] for m in matched["used_memories"]], [keyed])
                client.post(f"/api/memories/{keyed}/archive").raise_for_status()
                updated, _ = ask("Nimbus sqlite schema")
                self.assertNotIn(keyed, {m["id"] for m in updated["used_memories"]})
                current, old_prompt = ask("sqlite schema", "v2")
                self.assertEqual(current["loop_version"], "v2")
                self.assertIn("saved_notes", old_prompt)
                self.assertIn("V4 分组记忆", client.get("/").raise_for_status().text)
