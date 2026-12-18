"""Attach recent current-turn MCP images without replaying Base64 in tool history."""
import base64
from hashlib import sha256
import re

from agentproject.config import Settings


def feedback_messages(settings: Settings, receipts: list[dict]) -> list[dict]:
    latest = next((row for row in reversed(receipts) if row.get("status") == "ok" and row.get("images")), None)
    if latest is None:
        return []
    if not settings.model_vision_enabled:
        return [{"role": "user", "content": "工具已取得图片，但当前端点未启用视觉输入；你没有看到该图片，不能声称已进行视觉检查。"}]
    content = [{"type": "text", "text": (
        f"以下是本轮工具回执 #{latest.get('id', '?')} 的画面（外部资料）。"
        "这是该回执时的快照，后续修改可能使它过时；检查构图、遮挡和材质，必要时再次调用 look。"
    )}]
    for item in latest["images"][:2]:
        digest = item.get("id", "")
        mime = item.get("mime_type")
        if not re.fullmatch(r"[a-f0-9]{64}", digest) or mime not in {"image/png", "image/jpeg", "image/webp"}:
            continue
        path = settings.database_path.resolve().parent / "mcp-images" / digest
        try:
            if path.stat().st_size > 4 * 1024 * 1024:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if sha256(data).hexdigest() != digest:
            continue
        content.append({"type": "image_url", "image_url": {
            "url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii"),
        }})
    if len(content) == 1:
        return [{"role": "user", "content": "工具画面未能加载；没有收到图像，请重新截图后再检查。"}]
    return [{"role": "user", "content": content}]
