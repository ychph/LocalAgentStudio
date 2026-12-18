"""Filesystem operations and explicitly trusted subprocesses for one turn."""

import ast
from difflib import unified_diff
from hashlib import sha256
from heapq import nsmallest
from itertools import islice
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryFile
from threading import Lock
from time import monotonic
from agentproject.config import Settings
from agentproject.permissions import Permission, hidden, is_reparse
from agentproject.tools.command_output import CommandOutputs
from agentproject.tools.command_process import run_process
from agentproject.tools.workspace_container import run_container
from agentproject.tools.workspace import MAX_FILE, SUFFIXES, read, read_document

TEXT_SUFFIXES = SUFFIXES | {
    ".cfg", ".cmd", ".cpp", ".csv", ".go", ".h", ".ini", ".java", ".json", ".jsonl",
    ".jsx", ".log", ".ps1", ".rs", ".sh", ".sql", ".ts", ".tsx", ".xml", ".yaml", ".yml",
}
_workspace_operations = Lock()


class DevelopmentWorkspace:
    def __init__(self, permission: Permission) -> None:
        self.permission = permission
        self.root = permission.root
        self.originals: dict[str, str | None] = {}
        self.changes: dict[str, dict] = {}
        self.outputs = CommandOutputs()

    def path(self, value: str, *, directory: bool = False) -> Path:
        path = self.permission.path(value)
        if not directory and path.suffix.lower() not in TEXT_SUFFIXES and self.permission.mode != "full-access":
            raise ValueError("文件类型不在支持的文本或 PDF 范围内。")
        if not directory and path.exists() and not path.is_file():
            raise ValueError("目标必须是普通文件。")
        return path

    def display_path(self, path: Path) -> str:
        return (path.relative_to(self.root) if path.is_relative_to(self.root) else path).as_posix()

    def entries(self, deadline: float | None = None):
        for folder, dirs, names in os.walk(self.root):
            base = Path(folder)
            if self.permission.cancelled:
                raise PermissionError("本轮权限已撤销。")
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError
            dirs[:] = sorted(name for name in dirs if not hidden(name)
                             and not is_reparse((base / name).lstat()))
            for name in sorted(names):
                if deadline is not None and monotonic() >= deadline:
                    raise TimeoutError
                if hidden(name) or is_reparse((base / name).lstat()):
                    continue
                relative = (base / name).relative_to(self.root).as_posix()
                try:
                    path = self.path(relative)
                except (OSError, ValueError):
                    continue
                if path.is_file():
                    yield relative

    def run(self, tool: str, args, settings: Settings, seconds: float) -> dict:
        self.permission.check(tool, settings)
        if self.permission.requested != "workspace":
            return self._run(tool, args, settings, seconds)
        deadline = monotonic() + seconds
        while not _workspace_operations.acquire(timeout=max(0, min(0.1, deadline - monotonic()))):
            self.permission.check(tool, settings)
            if monotonic() >= deadline:
                return {"status": "failed", "stderr": "等待工作区操作超时。", "failure_kind": "timeout"}
        try:
            self.permission.check(tool, settings)
            return self._run(tool, args, settings, deadline - monotonic())
        finally:
            _workspace_operations.release()

    def _run(self, tool: str, args, settings: Settings, seconds: float) -> dict:
        if tool == "list_files":
            names = (name for name in self.entries() if not args.extension or name.endswith(args.extension))
            return batch(list(islice(names, args.offset, args.offset + 41)), args.offset, 40)
        if tool == "search_text":
            deadline = monotonic() + seconds
            names = [args.path] if args.path else self.entries()
            def hits():
                for name in names:
                    if args.extension and not name.endswith(args.extension):
                        continue
                    try:
                        lines = read(self.path(name)).splitlines()
                    except (ValueError, OSError):
                        if args.path:
                            raise
                        continue
                    needle = args.query.casefold()
                    for index, line in enumerate(lines):
                        if needle in line.casefold():
                            span = range(max(0, index - args.context), min(len(lines), index + args.context + 1))
                            yield "\n".join(f"{name}:{i + 1}: {lines[i][:350]}" for i in span)
            result = batch(list(islice(hits(), args.offset, args.offset + 16)), args.offset, 15)
            if args.path and args.offset == 0 and not result["has_data"]:
                source = self.path(args.path)
                try:
                    candidates = self.search_filename_candidates(source, args.query, args.extension, deadline)
                except TimeoutError:
                    result["stdout"] = "指定范围没有文本匹配。查找候选文件名超时。"
                else:
                    result["stdout"] = "指定范围没有文本匹配。"
                    if candidates:
                        result["stdout"] += "\n仅按名称匹配的候选路径（可用 read_file 核实）：\n" + "\n".join(candidates)
                    else:
                        result["stdout"] += " 未找到与搜索词相关的文件名或目录名。"
            return result
        if tool == "read_document":
            return read_document(args, self.root, checked_path=self.path(args.path))
        if tool == "file_outline":
            path = self.path(args.path)
            source = read(path).removeprefix("\ufeff")
            body = outline_text(path, source)
            result = char_page(body, args.offset)
            result["path"] = args.path
            result["total_lines"] = len(source.splitlines())
            result["total_chars"] = len(source)
            return result
        if tool == "read_file":
            path = self.path(args.path)
            source = read(path).removeprefix("\ufeff")
            lines = source.splitlines(keepends=True)
            total_lines = len(lines)
            total_chars = len(source)
            numbered = bool(getattr(args, "numbered", False))
            if getattr(args, "start_line", None) is not None:
                if args.end_line is not None and args.end_line < args.start_line:
                    raise ValueError("end_line 不能小于 start_line。")
                start_idx = args.start_line - 1
                if start_idx >= total_lines:
                    return {
                        "stdout": "", "has_data": False, "offset": total_chars, "next_offset": None,
                        "path": args.path, "start_line": args.start_line, "end_line": args.start_line - 1,
                        "total_lines": total_lines, "total_chars": total_chars,
                        **({"numbered": True} if numbered else {}),
                    }
                char_offset = sum(len(line) for line in lines[:start_idx])
                end_limit = min(args.end_line or (start_idx + 150), total_lines)
                collected = []
                used_chars = 0
                for idx in range(start_idx, end_limit):
                    line = lines[idx]
                    step_chars = len(line) + (len(f"{idx + 1}: ") if numbered else 0)
                    if collected and used_chars + step_chars > 3000:
                        break
                    collected.append(line)
                    used_chars += step_chars
                raw_chunk = "".join(collected)
                if not numbered and len(raw_chunk) > 3000:
                    raw_chunk = raw_chunk[:3000]
                actual_end_line = args.start_line + len(collected) - 1
                next_pos = char_offset + len(raw_chunk)
                stdout = ("".join(f"{args.start_line + i}: {line}" for i, line in enumerate(collected))[:3000]
                          if numbered else raw_chunk)
                return {
                    "stdout": stdout, "has_data": bool(stdout), "offset": char_offset,
                    "next_offset": next_pos if next_pos < total_chars else None,
                    "path": args.path, "start_line": args.start_line, "end_line": actual_end_line,
                    "total_lines": total_lines, "total_chars": total_chars,
                    **({"numbered": True, "raw_chars": len(raw_chunk)} if numbered else {}),
                }
            offset = char_page(source, args.offset)
            offset["path"] = args.path
            start_line = source.count("\n", 0, args.offset) + 1
            text_chunk = offset.get("stdout") or ""
            if numbered and text_chunk:
                chunk_lines = text_chunk.splitlines(keepends=True)
                formatted = []
                raw_used = 0
                out_used = 0
                for idx, line in enumerate(chunk_lines):
                    prefixed = f"{start_line + idx}: {line}"
                    if formatted and out_used + len(prefixed) > 3000:
                        break
                    formatted.append(prefixed)
                    raw_used += len(line)
                    out_used += len(prefixed)
                offset["stdout"] = "".join(formatted)[:3000]
                offset["raw_chars"] = raw_used
                offset["numbered"] = True
                next_pos = args.offset + raw_used
                offset["next_offset"] = next_pos if next_pos < total_chars else None
                end_line = start_line + max(0, len(formatted) - 1)
            else:
                newline_count = text_chunk.count("\n")
                end_line = start_line + max(0, newline_count - (1 if text_chunk.endswith("\n") else 0)) if text_chunk else start_line - 1
            offset["start_line"] = start_line
            offset["end_line"] = end_line
            offset["total_lines"] = total_lines
            offset["total_chars"] = total_chars
            return offset
        if tool in {"write_file", "apply_patch"}:
            return self.edit(tool, args)
        if tool == "git_diff":
            names = [self.display_path(self.path(args.path))] if args.path else self.originals
            chunks = []
            for name in names:
                if name not in self.originals:
                    continue
                path = self.path(name)
                before = self.originals[name]
                after = read(path) if path.exists() else None
                if before != after:
                    chunks.extend(unified_diff(
                        (before or "").splitlines(), (after or "").splitlines(),
                        fromfile=f"a/{name}" if before is not None else "/dev/null",
                        tofile=f"b/{name}" if after is not None else "/dev/null", lineterm="",
                    ))
            return char_page("\n".join(chunks), args.offset)
        if tool == "run_command":
            return self.command(args, settings, seconds)
        raise PermissionError("未知本地工具。")

    def search_filename_candidates(self, source: Path, query: str, extension: str,
                                   deadline: float) -> list[str]:
        def words(value: str) -> list[str]:
            separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
            return re.findall(r"[^\W_]+", separated.casefold())

        query_words = words(query)
        terms = {word for word in query_words if len(word) >= (3 if word.isascii() else 2)}
        if not terms:
            return []
        query_name = "".join(query_words)
        source_path = Path(self.display_path(source))
        preferred_extension = (extension or source.suffix).casefold()

        def match_count(value: str) -> int:
            parts = set(words(value))
            return sum(term in parts if term.isascii() else term in value.casefold() for term in terms)

        def ranked_names():
            for name in self.entries(deadline):
                path = Path(name)
                if path == source_path:
                    continue
                stem_words = words(path.stem)
                stem = "".join(stem_words)
                whole_name = query_name == stem
                name_matches = match_count(path.stem)
                folder_matches = match_count(path.parent.as_posix())
                if whole_name or name_matches or folder_matches:
                    yield (-int(whole_name), -name_matches, -folder_matches,
                           path.parent != source_path.parent, path.suffix.casefold() != preferred_extension, name)

        return [rank[-1] for rank in nsmallest(6, ranked_names())]

    def edit(self, tool: str, args) -> dict:
        path = self.path(args.path)
        name = self.display_path(path)
        if path.suffix.lower() == ".pdf":
            raise ValueError("PDF 仅支持读取。")
        if tool == "write_file":
            if path.exists() and not getattr(args, "overwrite", False):
                raise FileExistsError("目标文件已存在。修改现有文件请用 apply_patch，或显式设置 overwrite=true。")
            before = read(path) if path.exists() else None
            after = args.content
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            before = read(path)
            newline = "\r\n" if "\r\n" in before else "\n"
            old = args.old.replace("\r\n", "\n").replace("\n", newline)
            new = args.new.replace("\r\n", "\n").replace("\n", newline)
            if old == new:
                raise ValueError("new 内容与 old 相同，无需替换。")
            count = before.count(old)
            if count == 0:
                raise ValueError("未在文件中找到完全匹配的 old 原文（请先用 read_file 核对目标行号与缩进）。")
            if count > 1:
                raise ValueError(f"old 原文在文件中出现 {count} 次，请补充前后上下文使其唯一。")
            after = before.replace(old, new, 1)
        payload = after.encode("utf-8")
        if len(payload) > MAX_FILE:
            raise ValueError("写入超过文件大小上限。")
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            staging = Path(stream.name)
            try:
                stream.write(payload)
                stream.close()
                if self.path(args.path) != path:
                    raise ValueError("目标路径已变化。")
                if before is None:
                    if os.name == "nt":
                        staging.rename(path)
                    else:
                        os.link(staging, path)
                else:
                    if read(path) != before:
                        raise ValueError("文件已被其他操作修改，请重新读取。")
                    staging.replace(path)
            finally:
                staging.unlink(missing_ok=True)
        self.originals.setdefault(name, before)
        row = change_record(name, before, after)
        if path.suffix.lower() == ".py" and (symbols := python_symbols(after)):
            row["symbols"] = symbols
        self.changes[name] = row
        return {"path": name, "changes": [row], "has_data": True}

    def snapshot(self, deadline: float) -> tuple[dict[str, str], bool]:
        files = {}
        size = 0
        complete = True
        try:
            for name in self.entries(deadline):
                if Path(name).suffix.lower() not in TEXT_SUFFIXES - {".pdf"}:
                    continue
                try:
                    content = read(self.path(name))
                except (OSError, ValueError):
                    complete = False
                    continue
                size += len(content.encode("utf-8"))
                if len(files) >= 600 or size > 8_000_000:
                    return files, False
                files[name] = content
        except TimeoutError:
            complete = False
        return files, complete

    def command(self, args, settings: Settings, seconds: float) -> dict:
        self.permission.check("run_command", settings)
        deadline = monotonic() + min(seconds, args.timeout)
        use_container = self.permission.requested == "workspace"
        use_windows = use_container and os.name == "nt" and settings.workspace_windows_python is not None
        cwd = self.path(args.cwd, directory=True)
        if not cwd.is_dir():
            raise ValueError("命令工作目录不存在。")
        if any("\0" in arg or len(arg) > 16000 for arg in args.args):
            raise ValueError("命令参数含空字符或长度超限。")
        if use_windows:
            command = [str(settings.workspace_windows_python), args.program, *args.args]
        elif use_container:
            command = [settings.workspace_container_image, args.program, *args.args]
        elif args.program == "python":
            command = [sys.executable, "-B", "-X", "utf8", *args.args]
        else:
            if any(char in args.program for char in ("/", "\\", ":")):
                executable = self.permission.path(args.program, base=cwd)
            else:
                found = shutil.which(args.program)
                executable = Path(found) if found else None
            if executable is None or not executable.is_file():
                raise ValueError("可执行程序不存在。")
            if executable.suffix.lower() in {".bat", ".cmd", ".ps1"}:
                raise ValueError("请通过 cmd.exe 或 PowerShell 显式调用脚本。")
            command = [str(executable.resolve()), *args.args]
        env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "TEMP", "TMP", "PATH", "LANG")
               if name in os.environ}
        env["PYTHONPATH"] = str(self.root / "src")
        track_changes = args.track_changes
        before, before_complete = self.snapshot(deadline) if track_changes else ({}, True)
        with TemporaryFile() as stdout, TemporaryFile() as stderr:
            duration = deadline - monotonic()
            if use_windows:
                from agentproject.tools.workspace_windows import run_windows_workspace

                code, failure = run_windows_workspace(settings, self.permission, args, cwd, stdout, stderr, duration)
            elif use_container:
                code, failure = run_container(settings, self.permission, args, cwd, env, stdout, stderr, duration)
            else:
                code, failure = run_process(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                            seconds=duration, cancelled=lambda: self.permission.cancelled)
            failure = failure or ("nonzero_exit" if code != 0 else "")
            captured = {}
            if not self.permission.cancelled:
                try:
                    captured = self.outputs.capture(stdout, stderr, settings)
                except OSError:
                    captured["output_error"] = "无法保存命令输出。"
        if self.permission.cancelled:
            code, failure = None, "revoked"
            captured = {"stdout": "", "stderr": "权限已撤销，已请求终止本轮进程。"}
        try:
            after, after_complete = (self.snapshot(deadline) if track_changes and not self.permission.cancelled
                                     else ({}, not track_changes))
        except PermissionError:
            if not self.permission.cancelled:
                raise
            code, failure = None, "revoked"
            captured = {"stdout": "", "stderr": "权限已撤销，已请求终止本轮进程。"}
            after, after_complete = {}, False
        comparable = before.keys() | after.keys() if before_complete and after_complete else before.keys() & after.keys()
        changes = []
        for name in sorted(comparable):
            old, new = before.get(name), after.get(name)
            if old == new:
                continue
            self.originals.setdefault(name, old)
            change = change_record(name, old, new)
            self.changes[name] = change
            changes.append(change)
        details = {
            "timeout": "进程达到超时上限，已停止执行。",
            "nonzero_exit": f"进程以非零状态 {code} 退出。",
            "revoked": "权限已撤销，已请求终止本轮进程。",
            "isolation_unavailable": "无法创建隔离执行环境。",
        }
        return {
            **captured, "status": "ok" if not failure else "failed",
            "has_data": not failure and "output_error" not in captured,
            "output_quality": ("partial" if failure else "complete") if captured.get("stdout_chars", 0) else "none",
            "exit_code": code, "failure_kind": failure or None, "error": details.get(failure),
            "verification": args.verification,
            "cwd": str(cwd), "program": args.program, "argv": args.args, "changes": changes,
            "command_key": sha256(json.dumps([str(cwd), command], ensure_ascii=False).encode()).hexdigest(),
            "changes_tracked": track_changes,
            "change_scan_limited": not (before_complete and after_complete),
        }

    def verified_changes(self) -> list[dict]:
        rows = []
        for name in self.changes:
            try:
                path = self.path(name)
                content = read(path) if path.exists() else None
                if self.originals[name] != content:
                    current = change_record(name, self.originals[name], content)
                    expected = self.changes[name]
                    if current.get("sha256") != expected.get("sha256"):
                        current["changed_since_receipt"] = True
                    rows.append(current)
            except (OSError, ValueError):
                continue
        return rows


def _func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    names = [arg.arg for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
    if args.vararg:
        names.append("*" + args.vararg.arg)
    if args.kwarg:
        names.append("**" + args.kwarg.arg)
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{node.name}({', '.join(names)})"[:110]


def outline_text(path: Path, source: str) -> str:
    """Summarize top-level symbols, routes, or headings with 1-based line ranges."""
    lines = source.splitlines()
    header = f"{path.name} ({len(lines)} lines, {len(source)} chars)"
    suffix = path.suffix.lower()
    items = []
    if suffix == ".py":
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            pending_dec = ""
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("@"):
                    pending_dec = stripped[:60]
                elif re.match(r"^(?:async\s+def|def|class)\s+\w+", stripped):
                    prefix = f"{pending_dec} -> " if pending_dec else ""
                    items.append(f"L{idx}: {prefix}{stripped[:100]}")
                    pending_dec = ""
                elif stripped:
                    pending_dec = ""
        else:
            for node in tree.body:
                end = getattr(node, "end_lineno", node.lineno) or node.lineno
                if isinstance(node, ast.ClassDef):
                    items.append(f"L{node.lineno}-L{end}: class {node.name}")
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            c_end = getattr(child, "end_lineno", child.lineno) or child.lineno
                            items.append(f"L{child.lineno}-L{c_end}:   {_func_signature(child)}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    dec = ""
                    if node.decorator_list:
                        try:
                            dec = f"@{ast.unparse(node.decorator_list[-1])[:60]} -> "
                        except Exception:
                            dec = ""
                    items.append(f"L{node.lineno}-L{end}: {dec}{_func_signature(node)}")
    elif suffix in {".js", ".jsx", ".ts", ".tsx"}:
        pattern = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+function\s+\w+|function\s+\w+|class\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)")
        for idx, line in enumerate(lines, 1):
            if pattern.match(line):
                items.append(f"L{idx}: {line.strip()[:120]}")
    elif suffix == ".html":
        pattern = re.compile(r"^\s*(?:<script\b|<style\b|<form\b|<(?:h[1-3]|section|main)\b|(?:async\s+)?function\s+\w+)", re.I)
        for idx, line in enumerate(lines, 1):
            if pattern.match(line):
                items.append(f"L{idx}: {line.strip()[:120]}")
    elif suffix == ".md":
        for idx, line in enumerate(lines, 1):
            if re.match(r"^#{1,4}\s+\S", line):
                items.append(f"L{idx}: {line.strip()[:120]}")
    if not items:
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped:
                items.append(f"L{idx}: {stripped[:120]}")
            if len(items) >= 20:
                break
    if not items:
        return header + "\n(empty file)"
    return header + "\n" + "\n".join(items[:200])


def python_symbols(source: str) -> list[str]:
    """Describe the public entry points of a changed Python file without executing it."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    symbols = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            names = [arg.arg for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
            if args.vararg:
                names.append("*" + args.vararg.arg)
            if args.kwarg:
                names.append("**" + args.kwarg.arg)
            symbols.append(f"{node.name}({', '.join(names)})"[:100])
        elif isinstance(node, ast.ClassDef):
            symbols.append(f"class {node.name}"[:100])
        if len(symbols) == 12:
            break
    return symbols


def change_record(name: str, before: str | None, after: str | None) -> dict:
    if after is None:
        return {"path": name, "operation": "deleted"}
    data = after.encode("utf-8")
    return {"path": name, "operation": "created" if before is None else "modified",
            "bytes": len(data), "sha256": sha256(data).hexdigest()}


def char_page(content: str, offset: int, size: int = 3000) -> dict:
    end = offset + size
    return {"stdout": content[offset:end], "has_data": bool(content[offset:end]),
            "offset": offset, "next_offset": end if end < len(content) else None}


def batch(items: list[str], offset: int, size: int) -> dict:
    return {"stdout": "\n".join(items[:size]), "has_data": bool(items),
            "next_offset": offset + size if len(items) > size else None}
