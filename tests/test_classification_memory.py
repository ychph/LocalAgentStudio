import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.memory.classification import load_index


@pytest.fixture
def classification(tmp_path):
    profile = tmp_path / "queue.json"
    rows = [{"text": text, "label": label} for text, label in [
        ("charged duplicate refund", "billing"), ("refund charged twice", "billing"),
        ("refund on repeated purchase", "billing"), ("reset password login", "access"),
        ("password login failed", "access"),
    ]]
    data = {"revision": "1", "threshold": 0.8, "examples": rows}

    def write(**updates):
        data.update(updates)
        replacement = profile.with_suffix(".tmp")
        replacement.write_text(json.dumps(data), encoding="utf8")
        replacement.replace(profile)

    write()
    cfg = Settings(_env_file=None, database_path=tmp_path / "agent.sqlite3",
                   classification_profiles_dir=tmp_path, log_enabled=False, mcp_enabled=False,
                   memory_dream_enabled=False, memory_backend="sqlite", glm_api_key="test")
    with patch("agentproject.main.get_settings", return_value=cfg), TestClient(app) as client:
        yield client, cfg, write, rows


def payload(text, version="v2.1", **extra):
    return {"message": text, "loop_version": version, "classification_task": "queue", **extra}


def test_v21_skips_llm_and_v2_uses_same_chat_endpoint(classification):
    client, _, _, _ = classification
    with patch("agentproject.runtime.classification.complete",
               new_callable=AsyncMock, return_value="billing") as model:
        new = client.post("/api/chat", json=payload("refund charged")).raise_for_status().json()
        model.assert_not_awaited()
        old = client.post("/api/chat", json=payload("refund charged", "v2")).raise_for_status().json()
        model.assert_awaited_once()
    assert new["answer"] == old["answer"] == "billing"
    assert new["classification"]["route"] == "example_memory"
    assert old["classification"]["route"] == "model"
    assert new["memory_write"] == "skipped"
    assert not new["tool_runs"]


def test_fallback_keeps_profile_examples_local_by_default(classification):
    client, _, _, _ = classification
    with patch("agentproject.runtime.classification.complete",
               new_callable=AsyncMock, return_value="billing") as model:
        result = client.post("/api/chat", json=payload("refund charged password", model_id="glm-5.3-flash"))
        result.raise_for_status()
    assert result.json()["classification"]["reason"] == "below_threshold"
    supplied = json.loads(model.await_args.args[0][-1]["content"])
    assert supplied == {"allowed_labels": ["access", "billing"], "examples": [],
                        "input": "refund charged password"}


def test_revision_refresh_and_exact_conflict(classification):
    client, cfg, write, rows = classification
    initial = load_index(cfg.classification_profiles_dir, "queue")
    write(revision="2", examples=[*rows, {"text": "refund charged twice", "label": "access"}])
    assert load_index(cfg.classification_profiles_dir, "queue") is not initial
    with patch("agentproject.runtime.classification.complete",
               new_callable=AsyncMock, return_value="invented"):
        result = client.post("/api/chat", json=payload("refund charged twice")).raise_for_status().json()
    assert result["classification"]["revision"] == "2"
    assert result["classification"]["reason"] == "conflicting_exact_examples"
    assert not result["classification"]["valid_label"]
    assert result["outcome"] == "failed"


def test_stream_and_retry_preserve_classification(classification):
    client, _, _, _ = classification
    with patch("agentproject.runtime.classification.complete", new_callable=AsyncMock) as model:
        response = client.post("/api/chat/stream", json=payload("refund charged")).raise_for_status()
        result = json.loads(response.text.split("event: done\ndata: ")[1].splitlines()[0])
        retry = client.post("/api/chat", json={"message": "ignored", "conversation_id": result["conversation_id"],
                                             "retry_message_id": result["turn_id"]}).raise_for_status().json()
        model.assert_not_awaited()
    assert result["classification"] == retry["classification"]
    assert result["answer"] == retry["answer"] == "billing"


def test_gate_is_explicit_and_disallows_action_bundles(classification):
    client, _, _, _ = classification
    for body in (
        payload("refund", require_project_verification=True),
        payload("refund", attachment_ids=["file"]),
        payload("refund", version="v4"),
        {**payload("refund"), "classification_task": "../queue"},
    ):
        assert client.post("/api/chat", json=body).status_code == 422
    with patch("agentproject.runtime.agent_loop.complete", new_callable=AsyncMock,
               return_value='{"answer":"normal reply"}') as normal:
        result = client.post("/api/chat", json={"message": "what is a refund?",
                                                "loop_version": "v2.1"}).raise_for_status().json()
    normal.assert_awaited_once()
    assert "classification" not in result

def test_chinese_paraphrase_uses_labeled_examples(classification):
    client, _, write, _ = classification
    write(examples=[
        {"text": "同一笔账单重复扣款", "label": "billing"},
        {"text": "消费重复扣款申请退款", "label": "billing"},
        {"text": "无法登录账户", "label": "access"},
    ])
    with patch("agentproject.runtime.classification.complete", new_callable=AsyncMock) as model:
        result = client.post("/api/chat", json=payload("这笔消费为何重复扣款")).raise_for_status().json()
    model.assert_not_awaited()
    assert result["answer"] == "billing"


def test_model_error_keeps_task_for_retry(classification):
    from agentproject.runtime.llm import ModelError

    client, _, _, _ = classification
    with patch("agentproject.runtime.classification.complete", new_callable=AsyncMock,
               side_effect=[ModelError("模型连接失败。"), "billing"]):
        failed = client.post("/api/chat", json=payload("unknown words")).raise_for_status().json()
        assert failed["outcome"] == "failed"
        assert failed["classification"]["route"] == "model"
        retried = client.post("/api/chat", json={
            "message": "ignored", "conversation_id": failed["conversation_id"],
            "retry_message_id": failed["turn_id"],
        }).raise_for_status().json()
    assert retried["classification"]["task"] == "queue"
    assert retried["answer"] == "billing"
