"""Export Agent JSON Lines logs as a readable Markdown transcript."""

from collections import defaultdict
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


STAGES = {
    "decision": "选择下一动作", "planner": "拟定剩余计划",
    "route": "判断任务类型", "chat": "生成对话答复",
    "plan": "制定计划", "plan_retry": "修正计划格式", "replan": "重新规划",
    "python_step": "生成 Python 脚本", "workspace_step": "选择项目工具",
    "web_step": "选择网页工具", "memory_suggestion": "生成记忆建议",
}
ROLES = {"system": "系统提示", "user": "用户或工具上下文", "assistant": "历史模型答复",
         "tool": "工具返回", "developer": "开发者提示"}
ROUTES = {"CHAT": "普通对话", "PYTHON": "Python 任务", "WORKSPACE": "项目任务", "WEB": "网页任务"}


def block(value, language="") -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    count = max((len(match[0]) for match in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, count + 1)
    return f"{fence}{language}\n{text}\n{fence}"


def inline(value) -> str:
    text = str(value)
    return "".join(f"&#{ord(char)};" if char in '\\`*_{}[]<>#!|&~\r\n' else char for char in text)


def load(paths):
    rows, invalid = [], 0
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    invalid += 1
                    continue
                if isinstance(row, dict) and isinstance(row.get("event"), str):
                    rows.append(row)
                else:
                    invalid += 1
    return sorted(rows, key=lambda row: str(row.get("timestamp", ""))), invalid


def show_call(request, paired):
    payload = request.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    parts = []
    parameters = {key: value for key, value in payload.items() if key != "messages"}
    if parameters:
        parts.extend(["**请求参数**", block(parameters, "json")])
    for number, message in enumerate(payload.get("messages", []), 1):
        if not isinstance(message, dict):
            continue
        role = message.get("role", "")
        parts.extend([f"**输入 {number} · {inline(ROLES.get(role, role))}**",
                      block(message.get("content", ""), "json" if not isinstance(message.get("content"), str) else "")])
        envelope = {key: message[key] for key in ("tool_calls", "tool_call_id", "name") if key in message}
        if envelope:
            parts.extend(["工具协议字段", block(envelope, "json")])
    if not paired:
        parts.append("当前日志范围内没有对应的响应。")
    for row in paired:
        if row["event"] == "model.error":
            parts.append(f"**请求错误** · {inline(row.get('error_type', '未知'))}")
            continue
        parts.append(f"**模型响应** · HTTP {inline(row.get('status_code', '?'))}"
                     f" · {inline(row.get('elapsed_ms', '?'))} ms")
        response = row.get("payload")
        if isinstance(response, dict) and isinstance(response.get("choices"), list):
            metadata = {key: value for key, value in response.items() if key != "choices"}
            for number, choice in enumerate(response["choices"], 1):
                if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
                    parts.append(block(choice, "json"))
                    continue
                message = choice["message"]
                parts.extend([f"**输出 {number}**", block(message.get("content", ""))])
                details = {key: value for key, value in choice.items() if key != "message"}
                fields = {key: value for key, value in message.items() if key != "content"}
                if fields:
                    details["message"] = fields
                if details:
                    parts.extend(["响应附加字段", block(details, "json")])
            if metadata:
                parts.extend(["响应元数据", block(metadata, "json")])
        else:
            parts.append(block(response, "json" if isinstance(response, (dict, list)) else ""))
    return parts


def render(rows, invalid=0) -> str:
    turns = defaultdict(list)
    for number, row in enumerate(rows):
        group = (row.get("turn_id") or row.get("source_message_id") or row.get("call_id")
                 or f"unlinked-{number}")
        turns[str(group)].append(row)
    parts = ["# Agent 日志阅读版", f"共 {len(turns)} 组，{len(rows)} 条记录。"]
    if invalid:
        parts.append(f"已跳过 {invalid} 条损坏或未写完的记录。")
    for index, (group, events) in enumerate(turns.items(), 1):
        parts.extend([f"## {index}. {inline(events[0].get('timestamp', ''))}",
                      f"关联 ID：{inline(group)}"])
        paired = defaultdict(list)
        request_ids = {row.get("call_id") for row in events if row["event"] == "model.request"}
        for row in events:
            if row["event"] in {"model.response", "model.error"}:
                paired[row.get("call_id")].append(row)
        calls = 0
        for row in events:
            event = row["event"]
            call_id = row.get("call_id")
            if event == "model.request":
                calls += 1
                stage = row.get("stage", "")
                parts.append(f"### 模型调用 {calls} · {inline(STAGES.get(stage, stage or '模型请求'))}")
                parts.append(f"调用 ID：{inline(call_id or '')}")
                parts.extend(show_call(row, paired.get(call_id, [])))
            elif event in {"model.response", "model.error"}:
                if call_id not in request_ids:
                    parts.extend(["### 未配对的模型事件", *show_call({}, [row])])
            elif event == "agent.node":
                if "route" in row:
                    route = row["route"]
                    parts.append(f"**任务路由** · {inline(ROUTES.get(route, route))}")
                if "task_plan" in row:
                    parts.append("**执行计划**")
                    parts.append("\n".join(f"{i}. {inline(step)}" for i, step in enumerate(row["task_plan"], 1)))
                for run in [*row.get("tool_runs", []), *row.get("python_runs", [])]:
                    label = f"### 工具回执 · {inline(run.get('tool', 'Python'))} · {inline(run.get('status', ''))}"
                    fields = {key: value for key, value in run.items() if key not in {"stdout", "stderr"}}
                    parts.extend([label, block(fields, "json")])
                    for key, title in (("stdout", "标准输出"), ("stderr", "错误输出")):
                        if run.get(key):
                            parts.extend([f"**{title}**", block(run[key])])
                if row.get("stop_reason"):
                    parts.extend(["**停止原因**", block(row["stop_reason"])])
            elif event == "agent.response":
                parts.extend(["### 最终答复", block(row.get("answer", ""))])
            elif event == "agent.error":
                parts.append(f"**任务失败** · {inline(row.get('error_type', '未知'))}")
            elif event == "experiment.finish":
                parts.extend(["### 实验统计", block(row.get("summary", {}), "json")])
    return "\n\n".join(parts) + "\n"


def write_atomic(output: Path, content: str) -> None:
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                prefix=".readable-", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(content)
        temp.replace(output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
