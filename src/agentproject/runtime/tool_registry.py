"""Wire action types and dispatch to the existing tool implementations."""

import asyncio
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field

from agentproject.config import Settings
from agentproject.models import PythonAction
from agentproject.tools.python_runner import run_python
from agentproject.tools.web_tools import WebAction, execute_web
from agentproject.tools.workspace import Action, execute


ToolName = Literal[
    "run_python", "list_files", "search_text", "read_file", "apply_patch",
    "git_diff", "run_tests", "search_web", "read_web", "search_in_page", "read_document",
]


class PythonCall(PythonAction):
    kind: Literal["ACT"]
    tool: Literal["run_python"]
    required_tools: list[ToolName] = Field(default_factory=list, max_length=9)


class ProjectCall(Action):
    kind: Literal["ACT"]
    required_tools: list[ToolName] = Field(default_factory=list, max_length=9)


class WebCall(WebAction):
    kind: Literal["ACT"]
    required_tools: list[ToolName] = Field(default_factory=list, max_length=9)


ToolCall = PythonCall | ProjectCall | WebCall
PROTECTED_TOOLS = {"apply_patch", "run_tests", "search_web", "read_web", "search_in_page"}


@dataclass(frozen=True)
class ToolSpec:
    description: str
    required: tuple[str, ...] = ()


REGISTRY = {
    "run_python": ToolSpec("Run small Python scripts. Use print(value); no imports, f-strings, attributes, comprehensions or file I/O.", ("filename", "source")),
    "list_files": ToolSpec("List project files; optional extension; next_offset continues."),
    "search_text": ToolSpec("Find literal text and lines; optional path, extension, context (0–3), offset.", ("query",)),
    "read_file": ToolSpec("Read a project file; optional start/end lines.", ("path",)),
    "read_document": ToolSpec("Read local PDF, TXT or MD. PDF: page (1-based). Use offset or query.", ("path",)),
    "apply_patch": ToolSpec("Replace unique old text in an existing file; read it first.", ("path", "old", "new")),
    "git_diff": ToolSpec("Inspect actual edits made this turn."),
    "run_tests": ToolSpec("Run the project's fixed unittest command."),
    "search_web": ToolSpec("Search public web; title, URL and summary; optional limit. No private data.", ("query",)),
    "read_web": ToolSpec("Read public HTTPS page text; continue with next_offset.", ("url",)),
    "search_in_page": ToolSpec("Find literal keyword in an already read page; optional offset.", ("url", "query")),
}


def available(settings: Settings) -> set[str]:
    host = urlsplit(settings.base_url).hostname
    if settings.provider == "lm_studio" and host in {"127.0.0.1", "localhost", "::1"}:
        return set(REGISTRY)
    return {"run_python", "search_web", "read_web", "search_in_page"}


def catalogue(settings: Settings, selected: set[str] | None = None) -> str:
    names = available(settings)
    if selected is not None:
        names &= selected
    return "\n".join(
        f"{name}({', '.join(spec.required)}): {spec.description}"
        for name, spec in REGISTRY.items() if name in names
    )


def validate_parameters(action: ToolCall) -> None:
    values = action.model_dump()
    for name in REGISTRY[action.tool].required:
        value = values.get(name)
        if value is None or (name != "new" and isinstance(value, str) and not value.strip()):
            raise ValueError(f"{action.tool} 缺少参数 {name}。")
    if action.tool == "apply_patch" and "new" not in action.model_fields_set:
        raise ValueError("请显式指定替换文本 new。")


async def dispatch(action: ToolCall, originals: dict[str, str],
                   settings: Settings | None = None) -> tuple[dict, dict[str, str]]:
    values = action.model_dump(exclude={"kind", "required_tools"})
    if isinstance(action, PythonCall):
        values.pop("tool")
        receipt = await asyncio.to_thread(run_python, PythonAction.model_validate(values))
        return receipt, originals
    if isinstance(action, WebCall):
        receipt = await asyncio.to_thread(execute_web, WebAction.model_validate(values), settings)
        return receipt, originals
    return await asyncio.to_thread(execute, Action.model_validate(values), originals)
