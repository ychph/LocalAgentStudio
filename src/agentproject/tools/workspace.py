"""Bounded project tools used by the workspace branch of the graph."""

from difflib import unified_diff
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from agentproject.tools.excerpts import excerpts, page


ROOT = Path(__file__).resolve().parents[3]
AREAS = ("src", "tests", "docs")
SUFFIXES = {".py", ".md", ".html", ".css", ".js", ".toml", ".txt", ".pdf"}
ROOT_FILES = ("README.md", "AGENTS.md", "pyproject.toml",
              "start-studio.cmd", "start-qwen.cmd", "start-web.cmd")
MAX_FILE = 128_000
MAX_OUTPUT = 6500
FILE_PAGE = 35
HELP = """
{"tool":"list_files"}
{"tool":"search_text","query":"literal substring"}
{"tool":"search_text","query":"literal substring","path":"src/agentproject/config.py"}
{"tool":"read_file","path":"src/agentproject/config.py","start":1,"end":40}
{"tool":"apply_patch","path":"path","old":"exact unique text","new":"replacement"}
{"tool":"git_diff"}
{"tool":"run_tests"}
"""


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: Literal["list_files", "search_text", "read_file", "apply_patch", "git_diff", "run_tests", "read_document"]
    path: str = Field(default="", max_length=240)
    query: str = Field(default="", max_length=200)
    start: int = Field(default=1, ge=1)
    end: int = Field(default=40, ge=1)
    old: str = Field(default="", max_length=6000)
    new: str = Field(default="", max_length=6000)
    offset: int = Field(default=0, ge=0, le=600_000)
    page: int = Field(default=1, ge=1, le=500)
    extension: str = Field(default="", pattern=r"^(?:\.[a-zA-Z0-9]{1,10})?$")
    context: int = Field(default=0, ge=0, le=3)


def file_path(root: Path, name: str) -> Path:
    parts = name.split("/")
    if not name or any(
        not part or part.startswith(".") or part.endswith((".", " "))
        or "\\" in part or ":" in part or PureWindowsPath(part).is_reserved()
        for part in parts
    ):
        raise ValueError("请使用项目内的相对路径，例如 src/agentproject/config.py。")
    if not (name in ROOT_FILES
            or (len(parts) > 1 and parts[0] in AREAS)):
        raise ValueError("路径不在可访问的项目范围内。")
    path = root.joinpath(*parts)
    if (path.resolve() != path or not path.is_file()
            or (path.suffix.lower() not in SUFFIXES and not (name in ROOT_FILES and path.suffix.lower() == ".cmd"))):
        raise ValueError("目标必须是项目内的受支持文本文件。")
    return path


def files(root: Path):
    for name in ROOT_FILES:
        if (root / name).is_file() and (root / name).resolve() == root / name:
            yield name
    for area in AREAS:
        if (root / area).resolve() != root / area:
            continue
        for directory, subdirs, names in os.walk(root / area):
            folder = Path(directory)
            subdirs[:] = sorted(
                d for d in subdirs if not d.startswith((".", "_"))
                and not d.endswith(".egg-info") and (folder / d).resolve() == folder / d
            )
            for name in sorted(names):
                rel = (folder / name).relative_to(root).as_posix()
                try:
                    file_path(root, rel)
                except ValueError:
                    continue
                yield rel


def read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        raise ValueError("PDF 请使用 read_document。")
    if path.stat().st_size > MAX_FILE:
        raise ValueError("文件超过大小限制。")
    return path.read_bytes().decode("utf-8")


def read_document(action: Action, root: Path, *, checked_path: Path | None = None) -> dict:
    path = checked_path if checked_path is not None else file_path(root, action.path)
    suffix = path.suffix.lower()
    metadata = {"format": suffix[1:], "offset": action.offset}
    if suffix == ".pdf":
        if path.stat().st_size > 8_000_000:
            raise ValueError("PDF 超过 8 MB。")
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP") if k in os.environ}
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(Path(__file__).with_name("pdf_page.py")), str(action.page)],
                input=path.read_bytes(), capture_output=True, timeout=6, env=env, cwd=root, check=True,
            )
            data = json.loads(process.stdout)
        except subprocess.TimeoutExpired:
            return {"status": "failed", "stderr": "PDF 页面解析超时。", "failure_kind": "timeout", "retryable": False}
        except (subprocess.CalledProcessError, ValueError):
            raise ValueError("无法解析 PDF 页面。") from None
        if "error" in data:
            raise ValueError(data["error"])
        text = data["text"]
        metadata.update(page=action.page, total_pages=data["pages"], source_truncated=data["truncated"])
        if not text:
            return {**metadata, "has_data": False, "stderr": "此页没有文本层；不支持 OCR。"}
    elif suffix in {".md", ".txt"} and action.page == 1:
        text = read(path).removeprefix("\ufeff")
        metadata["headings"] = [line[:150] for line in text.splitlines()
                                if line.lstrip("#").startswith(" ") and line.startswith("#")][:8]
    else:
        raise ValueError("read_document 支持 PDF、Markdown、TXT；文本文件不使用页码。")
    if action.query.strip():
        matches, next_offset = excerpts(text, action.query, action.offset)
        return {**metadata, "has_data": bool(matches), "matches": matches, "next_offset": next_offset,
                "stdout": "\n\n".join(f"[{m['offset']}] {m['text']}" for m in matches)}
    visible, next_offset = page(text, action.offset)
    return {**metadata, "has_data": bool(visible.strip()), "stdout": visible, "next_offset": next_offset}


def execute(action: Action, originals: dict[str, str], root: Path = ROOT) -> tuple[dict, dict]:
    originals = originals.copy()
    result = {"tool": action.tool, "status": "ok"}
    if action.path:
        result["path"] = action.path
    try:
        output = dispatch(action, originals, root.resolve())
    except (OSError, ValueError) as exc:
        error = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, UnicodeError) else "无法访问此文件。"
        return {**result, "status": "failed", "stderr": error}, originals
    if isinstance(output, dict):
        return {**result, **output}, originals
    suffix = "\n[输出已截断]" if len(output) > MAX_OUTPUT else ""
    return {**result, "stdout": output[:MAX_OUTPUT] + suffix}, originals


def dispatch(action: Action, originals: dict[str, str], root: Path) -> str | dict:
    match action.tool:
        case "list_files":
            entries = [name for name in files(root) if (not action.extension
                       or Path(name).suffix.lower() == action.extension.lower())]
            stop = action.offset + FILE_PAGE
            batch = entries[action.offset:stop]
            return {"stdout": "\n".join(batch), "has_data": bool(batch),
                    "count": len(entries), "next_offset": stop if stop < len(entries) else None}
        case "read_document":
            return read_document(action, root)
        case "search_text":
            if not action.query.strip():
                raise ValueError("请输入搜索文本。")
            if action.path:
                file_path(root, action.path)
            query = action.query.casefold()
            matches = []
            skipped, size = 0, 0
            for name in [action.path] if action.path else files(root):
                if action.extension and Path(name).suffix.lower() != action.extension.lower():
                    continue
                try:
                    content = read(file_path(root, name))
                except (ValueError, OSError):
                    if action.path:
                        raise
                    continue
                lines = content.removeprefix("\ufeff").splitlines()
                for number, line in enumerate(lines, 1):
                    if query in line.casefold():
                        if skipped < action.offset:
                            skipped += 1
                            continue
                        context = range(max(1, number-action.context), min(len(lines), number+action.context)+1)
                        excerpt = "\n".join(f"{name}:{i}: {lines[i-1][:220]}" for i in context)
                        if matches and (len(matches) == 25 or size + len(excerpt) > MAX_OUTPUT):
                            return {"stdout": "\n".join(matches), "has_data": True,
                                    "next_offset": action.offset + len(matches)}
                        matches.append(excerpt)
                        size += len(excerpt) + 1
            return {"stdout": "\n".join(matches) or "无匹配。", "has_data": bool(matches), "next_offset": None}
        case "read_file":
            source = read(file_path(root, action.path)).removeprefix("\ufeff").splitlines()
            if action.end < action.start:
                raise ValueError("结束行不能小于起始行。")
            end = min(action.end, action.start + 59)
            return "\n".join(
                f"{number}: {line}" for number, line in
                enumerate(source[action.start - 1:end], action.start)
            ) or "指定范围内没有内容。"
        case "apply_patch":
            path = file_path(root, action.path)
            before = read(path)
            newline = "\r\n" if "\r\n" in before else "\n"
            old = action.old.replace("\r\n", "\n").replace("\n", newline)
            new = action.new.replace("\r\n", "\n").replace("\n", newline)
            if not old or before.count(old) != 1 or old == new:
                raise ValueError("原文必须在文件中恰好匹配一次，且替换内容必须不同。")
            after = before.replace(old, new, 1)
            if len(after.encode("utf-8")) > MAX_FILE:
                raise ValueError("修改后的文件超过大小限制。")
            with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                staging = Path(temp.name)
                try:
                    temp.write(after.encode("utf-8"))
                    temp.close()
                    if read(file_path(root, action.path)) != before:
                        raise ValueError("文件已被其他操作修改，请重新读取。")
                    staging.replace(path)
                finally:
                    staging.unlink(missing_ok=True)
            originals.setdefault(action.path, before)
            return f"已修改 {action.path}。"
        case "git_diff":
            result = []
            for name, before in originals.items():
                after = read(file_path(root, name))
                for line in unified_diff(
                    before.splitlines(keepends=True), after.splitlines(keepends=True),
                    fromfile=f"a/{name}", tofile=f"b/{name}",
                ):
                    result.append(line.rstrip("\r\n"))
                    if not line.endswith(("\r", "\n")):
                        result.append("\\ No newline at end of file")
            return "\n".join(result) or "本轮没有文件变更。"
        case "run_tests":
            return run_tests(root)
    raise ValueError("未知工具。")


def run_tests(root: Path) -> dict:
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "TEMP", "TMP")
           if key in os.environ}
    env["PYTHONPATH"] = str(root / "src")
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "unittest", "discover", "-s", "tests"],
            cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"status": "failed", "stderr": "测试超过 30 秒。"}
    return {"status": "ok" if result.returncode == 0 else "failed",
            "exit_code": result.returncode, "stdout": result.stdout[-MAX_OUTPUT:],
            "stderr": result.stderr[-MAX_OUTPUT:]}
