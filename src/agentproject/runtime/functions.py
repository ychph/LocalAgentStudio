"""Model-visible tool contracts for the V13 execution loop."""

import asyncio
import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model

from agentproject import mcp_bridge, skills
from agentproject.config import Settings
from agentproject.models import PythonAction
from agentproject.runtime.tool_registry import REGISTRY
from agentproject.tools import attachments as attachment_store
from agentproject.tools.development import DevelopmentWorkspace, char_page
from agentproject.tools.python_runner import run_python
from agentproject.tools.web_tools import WebAction, execute_web


def args_model(model_name: str, **fields) -> type[BaseModel]:
    return create_model(model_name, __config__=ConfigDict(extra="forbid", strict=True), **fields)


PathArg = (str, Field(min_length=1, max_length=500))
Offset = (int, Field(default=0, ge=0))
Query = (str, Field(min_length=1, max_length=300))
Extension = (str, Field(default="", pattern=r"^(?:\.[a-zA-Z0-9]{1,10})?$"))
OptionalPath = (str, Field(default="", max_length=500))
WORKSPACE = {
    "list_files": args_model("ListFiles", extension=Extension, offset=Offset),
    "search_text": args_model("SearchText", query=Query, path=OptionalPath,
                              extension=Extension, offset=Offset, context=(int, Field(default=0, ge=0, le=3))),
    "file_outline": args_model("FileOutline", path=PathArg, offset=Offset),
    "read_file": args_model(
        "ReadFile", path=PathArg, offset=Offset,
        start_line=(int | None, Field(default=None, ge=1)),
        end_line=(int | None, Field(default=None, ge=1)),
        numbered=(bool, False),
    ),
    "read_document": args_model("ReadDocument", path=PathArg,
                                page=(int, Field(default=1, ge=1, le=500)),
                                offset=Offset, query=(str, Field(default="", max_length=300))),
    "write_file": args_model(
        "WriteFile", path=PathArg, content=(str, Field(max_length=64000)),
        overwrite=(bool, False),
    ),
    "apply_patch": args_model("PatchFile", path=PathArg, old=(str, Field(min_length=1, max_length=64000)),
                              new=(str, Field(max_length=64000))),
    "git_diff": args_model("Diff", path=OptionalPath, offset=Offset),
    "run_command": args_model(
        "RunCommand", program=(str, Field(min_length=1, max_length=500)),
        args=(list[str], Field(max_length=32)), cwd=(str, Field(default=".", max_length=500)),
        verification=(Literal["test", "check"] | None, None),
        track_changes=(bool, False),
        timeout=(int, Field(default=30, ge=1, le=60)),
    ),
}
URL = (str, Field(min_length=1, max_length=1800))
WEB = {
    "search_web": args_model("SearchWeb", query=Query, limit=(int | None, Field(default=None, ge=1, le=10))),
    "read_web": args_model("ReadWeb", url=URL, offset=Offset),
    "search_in_page": args_model("SearchInPage", url=URL, query=Query, offset=Offset),
}
ATTACHMENT_ID = (str, Field(min_length=1, max_length=64))
ATTACHMENTS = {
    "list_attachments": args_model("ListAttachments"),
    "read_attachment": args_model("ReadAttachment", attachment_id=ATTACHMENT_ID,
                                  offset=Offset, query=(str, Field(default="", max_length=200))),
}
SKILLS = {
    "list_skills": args_model("ListSkills"),
    "use_skill": args_model("UseSkill", name=(str, Field(min_length=1, max_length=64))),
}


class PlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    objective: str = Field(min_length=1, max_length=220)
    status: Literal["pending", "in_progress", "completed"]


Plan = args_model("Plan", steps=(list[PlanItem], Field(max_length=8)))
ReadOutput = args_model(
    "ReadOutput", receipt=(int, Field(ge=1)),
    stream=(Literal["stdout", "stderr"], "stdout"), offset=Offset,
)
Finish = args_model(
    "Finish", answer=(Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)], ...),
    status=(Literal["completed", "partial", "failed", "historical"], ...),
    evidence_ids=(list[int] | None, Field(default=None, min_length=1, max_length=20)),
)
DESCRIPTIONS = {
    "run_python": "Evaluate isolated inline arithmetic or data transformations. Use print with basic values, "
                  "lists or tuples, explicit loops, literal sample inputs and xs = xs + [value]. No input(). No environment inspection, "
                  "imports, methods, comprehensions, f-strings or files. Use workspace tools for project files.",
    "search_memory": "Search saved preferences, project decisions or previous failures with a short query. "
                     "Use only when prior context helps. Returned notes are historical context.",
    "search_text": "Find literal text with optional file path, extension, context lines and offset. "
                   "A first search in a single file with no matches can suggest nearby or related paths by name. "
                   "Those files are unopened. Use read_file on a promising path to verify its contents.",
    "file_outline": "List classes, functions, routes, or headings with 1-based line ranges for a file. "
                    "Use this before read_file on long files to jump directly to the needed lines.",
    "read_file": "Read UTF-8 text from a relative path. Use start_line/end_line (1-based, preferred after file_outline or search_text on long files) "
                 "or character offset. Set numbered=true to prefix each line with its line number (omit prefixes in apply_patch old text).",
    "read_document": "Read a relative PDF, Markdown or TXT document. Use page (1-based), offset or query.",
    "write_file": "Create a new UTF-8 text file at a relative path, creating parent directories as needed. "
                  "Set overwrite=true only when replacing a small existing file; for large existing files (>200 lines) use apply_patch.",
    "apply_patch": "Edit an existing text file by replacing one exact unique occurrence. Supply old and new text. "
                   "To append a section, replace a unique tail anchor with the anchor plus the new section.",
    "git_diff": "Inspect changes made through file tools this turn. Continue at next_offset (characters).",
    "run_command": "Run an authorized program with argv, no shell, in a relative cwd. "
                   "Run existing project scripts, modules, or short diagnostic commands. Use program=python with args such as ['-m', 'unittest']. For ordinary queries omit verification. "
                   "Use verification=test/check for project verification. "
                   "Set track_changes=true only if the command should create or change project files.",
    "update_plan": "Optionally replace the progress checklist. Use short objectives. "
                   "You can change or discard it without affecting execution.",
    "read_output": "Read diagnostics or page stdout/stderr by receipt and offset. "
                   "Output from an unsuccessful command remains unverified after paging.",
    "finish_task": "Report an action task result with a user-facing answer and status. "
                   "For completed, cite successful current-turn evidence_ids. "
                   "Use historical only to answer a request for a past result. "
                   "Use partial or failed if the requested current result could not be verified.",
    "list_attachments": "List the files the user attached to this conversation with id, name, size and kind. "
                        "They are a read-only store, not part of the workspace.",
    "read_attachment": "Read one attached file by attachment_id. Text, Markdown, CSV, JSON and source files "
                       "return text; PDF and DOCX are converted to text. Continue with offset. "
                       "Use query to jump to the first matching position. Images only return metadata.",
    "list_skills": "List the saved skill packs (name and description). Skills are reusable procedures, "
                   "not project files.",
    "use_skill": "Load one skill pack by name and follow its instructions for the current request. "
                 "Load a skill before doing the work it describes.",
}


@dataclass(frozen=True)
class Function:
    name: str
    args: type[BaseModel] | None
    description: str
    schema_override: dict | None = None

    def schema(self) -> dict:
        if self.schema_override:
            return self.schema_override
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.args.model_json_schema(),
        }}


def mcp_functions(mcp_tools) -> dict[str, Function]:
    """Expose remote MCP tools with their own JSON Schema."""
    tools = {}
    for entry in mcp_tools or []:
        server, tool = entry["server"], entry["tool"]
        name = mcp_bridge.tool_name(server, tool["name"])
        description = (f"[MCP:{server}] {tool.get('description') or tool['name']}")[:900]
        schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
            schema = {"type": "object", "properties": {}}
        tools[name] = Function(name, None, description, {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": schema},
        })
    return tools


def functions(settings: Settings, workspace: DevelopmentWorkspace | None, *,
              has_memories: bool = False, attachments: list[dict] | None = None,
              mcp_tools=None) -> dict[str, Function]:
    models = {"run_python": PythonAction, **WEB, "update_plan": Plan, "read_output": ReadOutput,
              "finish_task": Finish, **SKILLS}
    if attachments:
        models.update(ATTACHMENTS)
    if has_memories and settings.includes_saved_context():
        models["search_memory"] = args_model("SearchMemory", query=Query)
    if workspace:
        models.update(WORKSPACE)
        if not workspace.permission.commands_available(settings):
            models.pop("run_command")
    local_structured = (settings.provider == "lm_studio" and settings.tool_protocol != "native"
                        and "run_command" in models)
    if local_structured:
        models = {"run_command": models["run_command"], **models}
    tools = {}
    for name, args in models.items():
        description = DESCRIPTIONS.get(name) or REGISTRY[name].description
        if local_structured and name == "run_python":
            description = "执行内联计算源码。无法运行已有文件或接收命令行参数，禁止导入模块和文件访问。"
        if name == "run_command":
            if local_structured:
                description = "运行已有程序或脚本并传递参数。普通查询省略 verification，只在需要检测文件变更时设置 track_changes。"
            if workspace.permission.mode == "workspace":
                description += (" Runs Python only inside the configured workspace isolation. "
                                "To prove a web app starts, write a smoke test that launches it on "
                                "127.0.0.1, checks its HTTP responses and closes it in the same command.")
            else:
                description += " Accepts a PATH executable or an absolute executable path."
        tools[name] = Function(name, args, description)
    tools.update(mcp_functions(mcp_tools))
    return tools


async def execute(name: str, args, settings: Settings, workspace: DevelopmentWorkspace | None,
                  receipts: list[dict], seconds: float) -> dict:
    if name == "run_python":
        return await asyncio.to_thread(run_python, args)
    if name in WEB:
        action = WebAction(tool=name, **args.model_dump())
        return await asyncio.to_thread(execute_web, action, settings)
    if name == "list_attachments":
        rows = await asyncio.to_thread(attachment_store.list_uploads, settings)
        return {"status": "ok", "has_data": bool(rows), "count": len(rows),
                "stdout": json.dumps(rows, ensure_ascii=False)}
    if name == "read_attachment":
        return await asyncio.to_thread(attachment_store.read_page, settings, args.attachment_id,
                                       args.offset, args.query)
    if name == "list_skills":
        rows = await asyncio.to_thread(skills.discover, settings)
        return {"status": "ok", "has_data": bool(rows), "count": len(rows),
                "stdout": json.dumps([{k: row[k] for k in ("name", "description")} for row in rows],
                                     ensure_ascii=False)}
    if name == "use_skill":
        skill = await asyncio.to_thread(skills.load, settings, args.name)
        return {"status": "ok", "has_data": True, "skill": skill["name"],
                "stdout": f"# 技能：{skill['name']}\n{skill['description']}\n\n{skill['body']}"}
    if name.startswith(mcp_bridge.TOOL_PREFIX):
        server, tool = mcp_bridge.split_tool(name)
        payload = args if isinstance(args, dict) else args.model_dump()
        return await mcp_bridge.call_tool(settings, server, tool, payload)
    if name == "read_output":
        if args.receipt > len(receipts):
            raise ValueError("回执编号不存在。")
        previous = receipts[args.receipt - 1]
        if previous["tool"] == "read_output":
            raise ValueError("请使用原始回执编号读取后续输出。")
        if previous.get("output_ref") and workspace is not None:
            workspace.permission.check("run_command", settings)
            row = await asyncio.to_thread(workspace.outputs.page, previous["output_ref"], args.stream, args.offset)
        else:
            row = char_page(previous.get(args.stream) or "", args.offset)
        row.update(source_receipt=args.receipt, stream=args.stream,
                   capture_limited=previous.get(f"{args.stream}_capture_limited", False))
        if previous["tool"] == "run_command":
            row.update(source_status=previous["status"], source_exit_code=previous.get("exit_code"),
                       source_failure_kind=previous.get("failure_kind"),
                       output_quality=(previous.get("output_quality", "none") if args.stream == "stdout"
                                       else "diagnostic"))
        return row
    if workspace is None:
        raise ValueError("当前任务没有工作区访问权限。")
    return await asyncio.to_thread(workspace.run, name, args, settings, seconds)
