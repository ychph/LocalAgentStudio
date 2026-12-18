import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.storage.db import connect

HINT = "Inspect the first bytes and use utf-8-sig if the signature is confirmed."
PROMPT = "The vendor export text has a missing first field."
RULE_REQUEST = {"task": "imports", "subject": "vendor"}
HEADERS = {"X-Agent-Permission-Admin": "test-admin"}


def configure(tmp_path):
    profile = {
        "revision": "2026-12-05",
        "threshold": 0.58,
        "examples": [
            {"text": "Vendor export text missing first field", "label": "bom"},
            {"text": "The first field is missing on vendor text export", "label": "bom"},
            {"text": "Filesystem access denied", "label": "access"},
            {"text": "Permission failure on directory", "label": "access"},
        ],
        "rules": [
            {"id": "read-bytes", "head": "signature-confirmed", "requires": ["byte-probe"]},
            {"id": "read-parser", "head": "signature-confirmed", "requires": ["parser-probe"]},
            {"id": "encoding-hint", "head": "bom", "requires": ["signature-confirmed", "plain-works"]},
            {"id": "permission-hint", "head": "access", "requires": ["denied"]},
        ],
        "rule_hints": {"bom": HINT, "access": "Check the readable file path."},
    }
    (tmp_path / "imports.json").write_text(json.dumps(profile), encoding="utf8")
    return Settings(_env_file=None, database_path=tmp_path / "agent.sqlite3",
                    classification_profiles_dir=tmp_path, permission_admin_token="test-admin",
                    log_enabled=False, mcp_enabled=False, memory_auto_capture=False)


def observation(client, predicate, *, source="receipt", asserted=True, version=None):
    return client.put("/api/rule-memory/observation", headers=HEADERS,
                      json={**RULE_REQUEST, "predicate": predicate, "source": source,
                            "asserted": asserted, "expected_version": version})


def read_chat(client, model, *, enabled=True):
    body = {"message": PROMPT, "loop_version": "v2.1",
            **({"rule_memory": RULE_REQUEST} if enabled else {})}
    result = client.post("/api/chat", json=body).raise_for_status().json()
    sent = json.dumps(model.await_args.args[0], ensure_ascii=False)
    return result.get("rule_memory"), sent


def test_rule_execution_persists_and_correction_updates_only_dependents(tmp_path):
    settings = configure(tmp_path)
    model = AsyncMock(return_value='{"answer":"Rechecking the current file."}')
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.agent_loop.complete", model)):
        with TestClient(app) as client:
            denied = client.put("/api/rule-memory/observation", json={
                **RULE_REQUEST, "predicate": "byte-probe", "source": "probe",
                "asserted": True, "expected_version": None,
            })
            assert denied.status_code == 403
            a = observation(client, "byte-probe").raise_for_status().json()
            b = observation(client, "parser-probe").raise_for_status().json()
            observation(client, "plain-works").raise_for_status()
        # Fresh app lifespan, the same configured rulebook and the same on-disk database.
        with TestClient(app) as client:
            decision, prompt = read_chat(client, model)
            assert decision["status"] == "supported" and HINT in prompt
            evidence = {node["predicate"]: node for node in decision["proof"]}
            assert evidence["signature-confirmed"]["rules"] == ["read-bytes", "read-parser"]
            assert evidence["byte-probe"]["observations"][0]["version"] == a["version"]
            change = observation(client, "byte-probe", asserted=False, version=a["version"])
            changed = change.raise_for_status().json()
            assert changed["rules_recomputed"] == 1
            stale = observation(client, "byte-probe", version=a["version"])
            assert stale.status_code == 409
            assert stale.json()["detail"]["current_version"] == changed["version"]
            decision, prompt = read_chat(client, model)
            assert decision["status"] == "supported" and HINT in prompt
            evidence = {node["predicate"]: node for node in decision["proof"]}
            assert "byte-probe" not in evidence
            assert evidence["signature-confirmed"]["rules"] == ["read-parser"]
            change = observation(client, "parser-probe", asserted=False, version=b["version"])
            assert change.raise_for_status().json()["rules_recomputed"] == 2
            decision, prompt = read_chat(client, model)
            assert decision["status"] == "unsupported" and HINT not in prompt
            assert decision["proof"] == []
            decision, prompt = read_chat(client, model, enabled=False)
            assert decision is None and HINT not in prompt
        with connect(settings.database_path) as db:
            versions = db.execute("""SELECT asserted,current FROM rule_observations
                WHERE predicate='byte-probe' ORDER BY version""").fetchall()
            assert [tuple(row) for row in versions] == [(1, 0), (0, 1)]


def test_conflicting_conclusions_suppress_the_hint(tmp_path):
    settings = configure(tmp_path)
    model = AsyncMock(return_value='{"answer":"Rechecking the current file."}')
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.agent_loop.complete", model), TestClient(app) as client):
        for name in ("byte-probe", "plain-works", "denied"):
            observation(client, name).raise_for_status()
        decision, prompt = read_chat(client, model)
        assert decision["status"] == "conflict"
        assert decision["active_conclusions"] == ["access", "bom"]
        assert HINT not in prompt
