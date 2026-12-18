"""Model Context Protocol bridge: user-defined servers become agent tools.

Servers are configured from the web UI/API and stored in SQLite. Two transports
are supported: ``stdio`` (a local process started by the service) and ``http``
(Streamable HTTP endpoint). The agent sees each remote tool as
``mcp__<server>__<tool>``; arguments are forwarded as JSON and the textual result
becomes a normal tool receipt.

Design notes:

* Connections are opened per call, so a crashed server never leaves the service
  with a half-open pipe.
* ``stdio`` servers run local programs, so the execution loop requires at least
  the ``workspace`` permission. ``http`` servers are remote and stay available in
  ``restricted`` mode.
* Tool schemas are cached per server definition to keep prompts stable between
  turns; ``refresh`` clears the cache.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from hashlib import sha256

from agentproject.config import Settings
from agentproject.storage.db import connect, ensure_support_tables

TOOL_PREFIX = "mcp__"
MAX_RESULT_CHARS = 12_000
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
_cache: dict[str, dict] = {}
_ERRLOG = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - process-wide sink


class McpError(RuntimeError):
    """Raised when a server cannot be reached or a tool call fails."""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _row(row) -> dict:
    item = dict(row)
    item["args"] = json.loads(item.pop("args_json") or "[]")
    item["headers"] = json.loads(item.pop("headers_json") or "{}")
    item["enabled"] = bool(item["enabled"])
    return item


def list_servers(settings: Settings) -> list[dict]:
    ensure_support_tables(settings.database_path)
    with connect(settings.database_path) as db:
        rows = db.execute("SELECT * FROM mcp_servers ORDER BY name").fetchall()
    return [_row(row) for row in rows]


def get_server(settings: Settings, name: str) -> dict:
    ensure_support_tables(settings.database_path)
    with connect(settings.database_path) as db:
        row = db.execute("SELECT * FROM mcp_servers WHERE name=?", (name,)).fetchone()
    if row is None:
        raise McpError(f"没有名为「{name}」的 MCP 服务。")
    return _row(row)


def add_server(settings: Settings, name: str, transport: str, *, command: str = "",
               args: list[str] | None = None, url: str = "",
               headers: dict[str, str] | None = None, enabled: bool = True) -> dict:
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise McpError("服务名称只能包含字母、数字、下划线、点和连字符，最长 48 个字符。")
    if transport not in {"stdio", "http"}:
        raise McpError("传输方式只支持 stdio 或 http。")
    if transport == "stdio" and not command.strip():
        raise McpError("stdio 服务需要填写启动命令。")
    if transport == "http" and not url.startswith(("http://", "https://")):
        raise McpError("http 服务需要填写 http(s) 地址。")
    ensure_support_tables(settings.database_path)
    with connect(settings.database_path) as db:
        db.execute(
            """INSERT INTO mcp_servers(name,transport,command,args_json,url,headers_json,enabled,created_at)
               VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(name) DO UPDATE SET transport=excluded.transport,command=excluded.command,
                 args_json=excluded.args_json,url=excluded.url,headers_json=excluded.headers_json,
                 enabled=excluded.enabled""",
            (name, transport, command.strip(), json.dumps(args or []), url.strip(),
             json.dumps(headers or {}), 1 if enabled else 0, _now()),
        )
    _cache.pop(name, None)
    return get_server(settings, name)


def remove_server(settings: Settings, name: str) -> bool:
    with connect(settings.database_path) as db:
        cursor = db.execute("DELETE FROM mcp_servers WHERE name=?", (name,))
    _cache.pop(name, None)
    if not cursor.rowcount:
        raise McpError(f"没有名为「{name}」的 MCP 服务。")
    return True


def set_enabled(settings: Settings, name: str, enabled: bool) -> dict:
    with connect(settings.database_path) as db:
        db.execute("UPDATE mcp_servers SET enabled=? WHERE name=?", (1 if enabled else 0, name))
    _cache.pop(name, None)
    return get_server(settings, name)


def tool_name(server: str, tool: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", f"{TOOL_PREFIX}{server}__{tool}")
    return safe[:64]


def split_tool(name: str) -> tuple[str, str]:
    server, _, tool = name[len(TOOL_PREFIX):].partition("__")
    return server, tool


@asynccontextmanager
async def open_session(server: dict, timeout: float) -> AsyncIterator[object]:
    """Yield an initialized MCP ``ClientSession`` for one server definition."""
    from mcp import ClientSession, StdioServerParameters

    if server["transport"] == "stdio":
        from mcp.client.stdio import stdio_client
        params = StdioServerParameters(command=server["command"], args=server["args"] or [])
        async with stdio_client(params, errlog=_ERRLOG) as (read, write), \
                ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout)
            yield session
    else:
        from mcp.client.streamable_http import streamablehttp_client
        async with streamablehttp_client(server["url"], headers=server["headers"] or None,
                                         timeout=timeout) as (read, write, _), \
                ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout)
            yield session


def _definition(server: dict) -> str:
    payload = {key: server.get(key) for key in ("name", "transport", "command", "args", "url", "headers")}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


async def _list(server: dict, timeout: float) -> list[dict]:
    async with open_session(server, timeout) as session:
        listed = await asyncio.wait_for(session.list_tools(), timeout)
    tools = []
    for item in getattr(listed, "tools", []) or []:
        tools.append({
            "name": getattr(item, "name", ""),
            "description": (getattr(item, "description", "") or "").strip()[:600],
            "inputSchema": getattr(item, "inputSchema", None) or {"type": "object", "properties": {}},
        })
    return [tool for tool in tools if tool["name"]]


def _reason(exc: BaseException) -> str:
    """Unwrap anyio/trio ``ExceptionGroup`` so the message names the real cause."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    text = str(exc) or exc.__class__.__name__
    return text.strip()[:300]


async def tools_for(settings: Settings, server: dict) -> list[dict]:
    """Return cached tool descriptors, discovering them on first use."""
    key = _definition(server)
    cached = _cache.get(server["name"])
    if cached and cached["key"] == key:
        return cached["tools"]
    try:
        tools = await _list(server, settings.mcp_timeout_seconds)
    except Exception as exc:
        raise McpError(f"MCP 服务「{server['name']}」不可用：{_reason(exc)}") from exc
    _cache[server["name"]] = {"key": key, "tools": tools}
    return tools


def refresh(settings: Settings, name: str) -> list[dict]:
    _cache.pop(name, None)
    return asyncio.run(tools_for(settings, get_server(settings, name)))


def _as_text(result) -> str:
    chunks = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        chunks.append(text if text else f"[{getattr(block, 'type', 'block')}]")
    text = "\n".join(chunks).strip()
    if not text and getattr(result, "structuredContent", None):
        text = json.dumps(result.structuredContent, ensure_ascii=False)
    if getattr(result, "isError", False):
        raise McpError(text or "MCP 工具返回错误。")
    return text[:MAX_RESULT_CHARS]


async def _call(server: dict, tool: str, arguments: dict, timeout: float) -> object:
    async with open_session(server, timeout) as session:
        result = await asyncio.wait_for(session.call_tool(tool, arguments), timeout)
    return result


def store_images(settings: Settings, result) -> list[dict]:
    """Keep bounded inline MCP images locally; never follow remote image URLs."""
    images = []
    for block in getattr(result, "content", []) or []:
        if getattr(block, "type", None) != "image":
            continue
        mime = getattr(block, "mimeType", "")
        encoded = getattr(block, "data", "")
        if mime not in {"image/png", "image/jpeg", "image/webp"}:
            raise McpError("MCP 图片只支持 PNG、JPEG、WebP。")
        if len(images) >= 2 or not isinstance(encoded, str) or len(encoded) > 5_592_408:
            raise McpError("MCP 图片超过限制：每次最多两张，每张最多 4MiB。")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise McpError("MCP 图片的 Base64 数据无效。") from exc
        signatures = {"image/png": data.startswith(b"\x89PNG\r\n\x1a\n"),
                      "image/jpeg": data.startswith(b"\xff\xd8\xff"),
                      "image/webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP"}
        if not signatures[mime] or len(data) > 4 * 1024 * 1024:
            raise McpError("MCP 图片内容与类型不匹配或超过 4MiB。")
        digest = sha256(data).hexdigest()
        folder = settings.database_path.resolve().parent / "mcp-images"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / digest).write_bytes(data)
        images.append({"id": digest, "mime_type": mime, "bytes": len(data)})
    return images


async def call_tool(settings: Settings, server_name: str, tool: str, arguments: dict) -> dict:
    server = get_server(settings, server_name)
    if not server["enabled"]:
        raise McpError(f"MCP 服务「{server_name}」已停用。")
    known = {item["name"] for item in await tools_for(settings, server)}
    if tool not in known:
        raise McpError(f"服务「{server_name}」没有工具「{tool}」。")
    try:
        result = await _call(server, tool, arguments, settings.mcp_timeout_seconds)
        text = _as_text(result)
        images = store_images(settings, result)
    except McpError:
        raise
    except Exception as exc:
        raise McpError(f"调用 MCP 工具失败：{_reason(exc)}") from exc
    return {"status": "ok", "has_data": bool(text or images), "server": server_name, "remote_tool": tool,
            "chars": len(text), "stdout": text, **({"images": images} if images else {})}


async def catalogue(settings: Settings, *, allow_stdio: bool = True) -> list[dict]:
    """Tool descriptors for every enabled server, tolerating unreachable ones."""
    entries = []
    if not settings.mcp_enabled:
        return entries
    for server in list_servers(settings):
        if not server["enabled"] or (server["transport"] == "stdio" and not allow_stdio):
            continue
        try:
            tools = await tools_for(settings, server)
        except McpError:
            continue
        for tool in tools[: settings.mcp_max_tools]:
            entries.append({"server": server["name"], "transport": server["transport"], "tool": tool})
    return entries


def probe(settings: Settings, name: str) -> dict:
    _cache.pop(name, None)
    try:
        tools = refresh(settings, name)
    except McpError as exc:
        return {"ok": False, "error": str(exc), "tools": []}
    return {"ok": True, "tools": [{"name": item["name"], "description": item["description"]}
                                  for item in tools]}
