import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.runtime import paper_facts
from agentproject.storage.db import connect, initialize


def config(tmp_path):
    return Settings(
        _env_file=None,
        database_path=tmp_path / "db.sqlite",
        mcp_enabled=False,
        memory_dream_enabled=False,
        memory_backend="sqlite",
        log_enabled=False,
    )


def unit(i, text):
    return {
        "id": str(i),
        "text": text,
        "location": f"chapter {i}",
        "attachment_id": f"file{i}",
        "sha256": str(i),
        "section": f"section {i}",
    }


def test_evidence_exact_and_scope_aware_conflicts():
    text = "dataset:A method:M mIoU 76.9%\n术语：X：原义"
    model_rows = [
        {
            "unit_id": "1",
            "kind": "claim",
            "name": "claim",
            "value": "原义",
            "measurement_unit": "",
            "quote": "术语：X：原义",
        },
        {
            "unit_id": "1",
            "kind": "metric",
            "name": "hallucinated",
            "value": "100",
            "measurement_unit": "%",
            "quote": "never here",
        },
    ]
    index, reused, scanned = paper_facts.index_units(
        [
            unit(1, text),
            unit(2, "dataset:A method:M mIoU 77.9%"),
            unit(3, "dataset:B method:M mIoU 80.9%"),
        ],
        {},
        model_rows,
    )
    assert (reused, scanned) == (0, 3)
    assert all(
        text[f["offset"] : f["offset"] + len(f["quote"])] == f["quote"] for f in index[0]["facts"]
    )
    assert any(f["origin"] == "model" for f in index[0]["facts"] if "origin" in f)
    assert not any(f["name"] == "hallucinated" for f in index[0]["facts"])
    candidates = paper_facts.conflicts(index)
    assert len(candidates) == 1
    assert candidates[0]["status"] == "uncertain"
    assert {f["attachment_id"] for f in candidates[0]["evidence"]} == {"file1", "file2"}


def upload(client, name, text):
    return (
        client.post("/api/files", files={"file": (name, text.encode("utf-8"))})
        .raise_for_status()
        .json()["id"]
    )


def test_incremental_reuses_unchanged_batch_and_not_other_conversation(tmp_path):
    s = config(tmp_path)
    model = AsyncMock(return_value='{"candidates":[]}')
    with (
        patch("agentproject.main.get_settings", return_value=s),
        patch("agentproject.runtime.paper_review.complete", model),
        patch("agentproject.main.enqueue", return_value="skipped"),
        TestClient(app) as client,
    ):
        data = {"agent_mode": "paper_review", "message": "检查实验数据"}
        texts = [
            "dataset:A method:M mIoU 76.9%",
            "术语：X：原义",
            "内容三",
            "内容四",
            "dataset:A method:M mIoU 77.9%",
        ]
        ids = [upload(client, f"part{i}.tex", t) for i, t in enumerate(texts)]
        first = (
            client.post("/api/chat", json={**data, "attachment_ids": ids}).raise_for_status().json()
        )
        cid = first["conversation_id"]
        next_request = {"agent_mode": "paper_review", "message": "继续", "conversation_id": cid}
        old = client.post("/api/chat", json=next_request).raise_for_status().json()["paper_review"]
        assert old["fact_coverage"] == 5 and len(old["consistency"]) == 1
        assert model.await_count == 2
        texts[-1] = texts[0]
        changed = [upload(client, f"part{i}.tex", t) for i, t in enumerate(texts)]
        payload = {**data, "paper_action": "incremental", "attachment_ids": changed}
        assert client.post("/api/chat", json=payload).status_code == 422
        refresh = (
            client.post("/api/chat", json={**payload, "conversation_id": cid})
            .raise_for_status()
            .json()["paper_review"]
        )
        assert refresh["review_batches_reused"] == 1 and model.await_count == 2
        new = client.post("/api/chat", json=next_request).raise_for_status().json()["paper_review"]
        assert new["fact_coverage"] == 5 and not new["consistency"]
        assert new["facts_reused"] == 5 and model.await_count == 3
        assert new["manifest"][-1]["id"] == changed[-1]
        assert new["reuse_facts"] == [] and new["reuse_reviews"] == {}
        with connect(s.database_path) as db:
            assert db.execute("SELECT count(*) FROM memories").fetchone()[0] == 0


def test_deep_reviews_conflicts_with_exact_sources(tmp_path):
    s = config(tmp_path)

    async def response(messages, settings, *, schema):
        if schema["title"] == "ConsistencyReview":
            group = json.loads(messages[-1]["content"])
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "id": row["id"],
                            "status": "confirmed",
                            "reason": "same dataset and method",
                        }
                        for row in group
                    ]
                }
            )
        return '{"candidates":[]}'

    model = AsyncMock(side_effect=response)
    with (
        patch("agentproject.main.get_settings", return_value=s),
        patch("agentproject.runtime.paper_review.complete", model),
        TestClient(app) as client,
    ):
        ids = [
            upload(client, "a.tex", "dataset:A method:M mIoU 76.9%"),
            upload(client, "b.tex", "dataset:A method:M mIoU 77.9%"),
        ]
        result = (
            client.post(
                "/api/chat",
                json={
                    "agent_mode": "paper_review",
                    "message": "review",
                    "paper_deep": True,
                    "attachment_ids": ids,
                },
            )
            .raise_for_status()
            .json()["paper_review"]
        )
        assert len(result["consistency"]) == 1
        assert result["consistency"][0]["status"] == "confirmed"
        assert result["consistency"][0]["reviewed"]
        assert model.await_count == 3


def test_history_index_migration(tmp_path):
    s = config(tmp_path)
    initialize(s.database_path)
    with connect(s.database_path) as db:
        db.execute("DROP INDEX workbench_runs_request")
    initialize(s.database_path)
    with connect(s.database_path) as db:
        assert db.execute(
            "SELECT name FROM sqlite_master WHERE name='workbench_runs_request'"
        ).fetchone()
