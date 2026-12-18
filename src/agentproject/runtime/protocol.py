import ast
import json
import re


def task_context(state: dict) -> str:
    history = state["history"]
    while history and history[-1]["role"] == "user" and history[-1]["content"] == state["query"]:
        history = history[:-1]
    unique = []
    for item in history:
        if not unique or (item["role"], item["content"]) != (unique[-1]["role"], unique[-1]["content"]):
            unique.append(item)
    history = unique
    if "has_archive" in state:
        return json.dumps({"recent_context": history, "request": state["query"]}, ensure_ascii=False)
    remaining = 2300
    recent = []
    for item in reversed(history[-6:]):
        if not remaining:
            break
        limit = min(850, remaining)
        content = item["content"]
        if len(content) > limit:
            head = limit // 2
            content = content[:head] + "…" + content[-(limit - head - 1):] if limit > 2 else content[:limit]
        recent.append({"role": item["role"], "content": content})
        remaining -= len(content)
    return json.dumps({
        "recent_context": recent[::-1],
        "request": state["query"],
    }, ensure_ascii=False)


def visible_text(reply: str) -> str:
    return re.sub(r"\A<think>.*?</think>\s*", "", reply.strip(), count=1, flags=re.S)


def json_payload(reply: str) -> str:
    payload = visible_text(reply)
    fenced = re.fullmatch(r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n?```", payload, re.S | re.I)
    if fenced:
        return fenced[1].strip()
    return payload


def repair_source(source: str) -> str:
    """Repair double-escaped line breaks only outside Python string literals."""
    if "\\n" not in source:
        return source
    fixed = source
    for _ in range(60):
        try:
            ast.parse(fixed)
        except SyntaxError as exc:
            if "line continuation character" not in exc.msg or not exc.lineno or not exc.offset:
                return source
            lines = fixed.splitlines(keepends=True)
            pos = sum(map(len, lines[:exc.lineno - 1])) + exc.offset - 2
            if pos < 0 or fixed[pos:pos + 2] != "\\n":
                return source
            fixed = fixed[:pos] + "\n" + fixed[pos + 2:]
        else:
            return fixed
    return source
