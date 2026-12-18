"""MCP 服务配置、工具命名与结果转换（不启动真实进程）。"""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agentproject import mcp_bridge
from agentproject.config import Settings
from agentproject.main import app
from agentproject.storage.db import initialize


@pytest.fixture()
def settings(tmp_path):
    value = Settings(database_path=tmp_path / "agent.sqlite3")
    initialize(value.database_path)
    return value


def test_add_list_remove(settings):
    row = mcp_bridge.add_server(settings, "filesystem", "stdio", command="npx", args=["-y", "server"])
    assert row["transport"] == "stdio" and row["args"] == ["-y", "server"]
    assert [item["name"] for item in mcp_bridge.list_servers(settings)] == ["filesystem"]
    mcp_bridge.set_enabled(settings, "filesystem", False)
    assert mcp_bridge.list_servers(settings)[0]["enabled"] is False
    mcp_bridge.remove_server(settings, "filesystem")
    assert mcp_bridge.list_servers(settings) == []
    with pytest.raises(mcp_bridge.McpError):
        mcp_bridge.remove_server(settings, "filesystem")


@pytest.mark.parametrize("kwargs", [
    {"name": "bad name", "transport": "stdio", "command": "x"},
    {"name": "no-command", "transport": "stdio"},
    {"name": "bad-url", "transport": "http", "url": "ftp://x"},
    {"name": "sse", "transport": "sse", "command": "x"},
])
def test_add_validates(settings, kwargs):
    with pytest.raises(mcp_bridge.McpError):
        mcp_bridge.add_server(settings, **kwargs)


def test_tool_naming_roundtrip():
    name = mcp_bridge.tool_name("files", "read_file")
    assert name.startswith("mcp__files__") and len(name) <= 64
    assert mcp_bridge.split_tool(name) == ("files", "read_file")
    weird = mcp_bridge.tool_name("my server", "工具/一")
    assert all(ch.isalnum() or ch in "_-" for ch in weird)


def test_as_text_extracts_and_reports_errors():
    block = SimpleNamespace(type="text", text="结果正文")
    assert mcp_bridge._as_text(SimpleNamespace(content=[block])) == "结果正文"
    with pytest.raises(mcp_bridge.McpError):
        mcp_bridge._as_text(SimpleNamespace(content=[SimpleNamespace(type="text", text="boom")],
                                            isError=True))
    structured = SimpleNamespace(content=[], isError=False, structuredContent={"a": 1})
    assert '"a": 1' in mcp_bridge._as_text(structured)


def test_catalogue_skips_unreachable(settings):
    mcp_bridge.add_server(settings, "dead", "http", url="http://127.0.0.1:9/mcp")
    settings.mcp_timeout_seconds = 0.5
    assert mcp_bridge.catalogue.__name__ == "catalogue"
    assert asyncio.run(mcp_bridge.catalogue(settings)) == []


def test_probe_reports_failure(settings):
    mcp_bridge.add_server(settings, "dead", "http", url="http://127.0.0.1:9/mcp")
    settings.mcp_timeout_seconds = 0.5
    result = mcp_bridge.probe(settings, "dead")
    assert result["ok"] is False and result["tools"] == []


def test_api_crud(tmp_path, monkeypatch):
    value = Settings(database_path=tmp_path / "agent.sqlite3")
    initialize(value.database_path)
    monkeypatch.setattr("agentproject.main.get_settings", lambda: value)
    client = TestClient(app)
    created = client.post("/api/mcp", json={"name": "files", "transport": "stdio", "command": "npx",
                                            "args": ["-y", "server"]})
    assert created.status_code == 201, created.text
    rows = client.get("/api/mcp").json()
    assert rows[0]["name"] == "files" and rows[0]["command"] == "npx"
    assert client.delete("/api/mcp/files").json()["deleted"] == "files"
    assert client.get("/api/mcp").json() == []
