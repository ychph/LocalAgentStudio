"""Run a small, explicitly allowed subset of Python in a child process."""

import ast
import operator
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentproject.models import PythonAction


_BUILTINS = {"print", "range", "abs", "min", "max", "len", "sum"}
_ALLOWED = {
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.Tuple, ast.List, ast.Subscript, ast.Slice, ast.BinOp,
    ast.UnaryOp, ast.BoolOp, ast.Compare, ast.If, ast.IfExp, ast.For, ast.While,
    ast.Break, ast.Continue, ast.Pass, ast.FunctionDef, ast.arguments, ast.arg,
    ast.Return, ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
}


def _compile(source: str, filename: str):
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    if len(nodes) > 600:
        raise ValueError("程序结构太大。")
    for node in nodes:
        if type(node) not in _ALLOWED:
            raise ValueError(f"不支持的语法：{type(node).__name__}。")
        if isinstance(node, ast.Constant):
            if type(node.value) not in {str, int, float, bool, type(None)}:
                raise ValueError("不支持的字面量。")
            if isinstance(node.value, str) and len(node.value) > 500:
                raise ValueError("字符串字面量太长。")
            if isinstance(node.value, int) and node.value.bit_length() > 256:
                raise ValueError("整数字面量太大。")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") and node.id != "_":
                raise ValueError("禁止访问内部名称。")
        if isinstance(node, (ast.arg, ast.FunctionDef)):
            name = node.arg if isinstance(node, ast.arg) else node.name
            if name.startswith("_") and name != "_":
                raise ValueError("禁止定义内部名称。")
            if isinstance(node, ast.FunctionDef) and (node.returns or node.decorator_list):
                raise ValueError("不支持装饰器或返回类型标注。")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            if isinstance(node.func, ast.Attribute):
                raise ValueError(f"不支持 .{node.func.attr}() 方法调用。请改用显式循环、普通赋值或受支持的函数。")
            raise ValueError("只支持直接调用命名函数，例如 print(value)。")
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            raise ValueError("不支持修改列表元素。")
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            raise ValueError("只支持对变量使用复合赋值。")
    tree = _BoundArithmetic().visit(tree)
    return compile(ast.fix_missing_locations(tree), filename, "exec")


class _BoundArithmetic(ast.NodeTransformer):
    def visit_AugAssign(self, node: ast.AugAssign) -> ast.Assign:
        value = ast.BinOp(ast.Name(node.target.id, ast.Load()), node.op, node.value)
        return ast.copy_location(ast.Assign([node.target], self.visit(value)), node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.Call:
        self.generic_visit(node)
        return ast.copy_location(ast.Call(
            func=ast.Name(id="_binary", ctx=ast.Load()),
            args=[node.left, node.right, ast.Constant(type(node.op).__name__)],
            keywords=[],
        ), node)


def _number(value):
    return type(value) in (int, bool, float)


def _numeric(a, b, op):
    if not (_number(a) and _number(b)):
        raise TypeError("该运算只支持数字。")
    result = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul,
              "Div": operator.truediv, "FloorDiv": operator.floordiv,
              "Mod": operator.mod}[op](a, b)
    if isinstance(result, int) and result.bit_length() > 4096:
        raise ValueError("计算产生的整数太大。")
    return result


def _add(a, b, op):
    if type(a) is type(b) and type(a) in (str, list, tuple):
        if len(a) + len(b) > 2048:
            raise ValueError("序列太长。")
        return a + b
    return _numeric(a, b, op)


def _mul(a, b, op):
    if type(b) in (str, list, tuple):
        a, b = b, a
    if type(a) in (str, list, tuple) and type(b) is int:
        if b > 2048 or len(a) * b > 2048:
            raise ValueError("序列太长。")
        return a * b
    return _numeric(a, b, op)


def _range(*args):
    values = range(*args)
    if len(values) > 10000:
        raise ValueError("range 最多允许 10000 项。")
    return values


def _worker(path: Path) -> int:
    remaining = 6000

    def bounded_print(*values):
        nonlocal remaining
        parts = []
        size = 0

        def append(text):
            nonlocal size
            size += len(text.encode("utf-8", errors="backslashreplace"))
            if size > remaining:
                raise ValueError("输出超过 6000 字节。")
            parts.append(text)

        def render(value, nested=False):
            kind = type(value)
            if kind in (str, int, float, bool, type(None), range):
                append(repr(value) if nested else str(value))
                return
            if kind not in (list, tuple):
                raise ValueError("print 只支持基础值、range、列表和元组。")
            # Render each item within the output budget, including shared nested containers.
            begin, end = ("[", "]") if kind is list else ("(", ")")
            append(begin)
            for index, item in enumerate(value):
                if index:
                    append(", ")
                render(item, nested=True)
            if kind is tuple and len(value) == 1:
                append(",")
            append(end)

        for index, value in enumerate(values):
            if index:
                append(" ")
            render(value)
        append("\n")
        remaining -= size
        sys.stdout.write("".join(parts))

    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace", write_through=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    builtins = {name: getattr(__import__("builtins"), name) for name in _BUILTINS}
    builtins.update(print=bounded_print, range=_range)
    steps = 0
    allocated = 0

    def binary(a, b, op):
        nonlocal allocated
        result = {"Add": _add, "Mult": _mul}.get(op, _numeric)(a, b, op)
        allocated += len(result) if type(result) in (str, list, tuple) else 1
        if allocated > 200000:
            raise ValueError("计算量超限。")
        return result

    def tick(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename == path.name:
            steps += 1
            if steps > 20000:
                raise ValueError("执行步数超限。")
        return tick

    try:
        code = _compile(path.read_text(encoding="utf-8"), path.name)
        sys.settrace(tick)
        exec(code, {"__builtins__": builtins, "_binary": binary})
    except Exception as exc:
        print(f"{type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
        return 1
    finally:
        sys.settrace(None)
    return 0


def run_python(action: "PythonAction", project: Path | None = None) -> dict:
    project = (project or Path(__file__).resolve().parents[3]).resolve()
    root = project / ".data" / "python-jobs"
    filename = action.filename
    if (not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}\.py", filename)
            or filename.split(".")[0].upper() in
            {"CON", "PRN", "AUX", "NUL", *(f"{prefix}{i}" for prefix in ("COM", "LPT")
                                           for i in range(1, 10))}):
        return {"status": "rejected", "failure_kind": "invalid_arguments", "stderr": "文件名无效。"}
    try:
        _compile(action.source, filename)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {"status": "rejected", "failure_kind": "unsupported_syntax", "stderr": str(exc)[:500]}
    try:
        if root.resolve() != root:
            return {"status": "error", "failure_kind": "permission", "stderr": "运行目录不能经过链接。"}
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="job-", dir=root))
        file = work / filename
        file.write_text(action.source, encoding="utf-8")
        receipt = {"path": file.relative_to(project).as_posix()}
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), filename],
            cwd=work, stdin=subprocess.DEVNULL, capture_output=True,
            encoding="utf-8", errors="replace", timeout=3,
            env={k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ},
        )
    except subprocess.TimeoutExpired:
        return {**receipt, "status": "timeout", "failure_kind": "timeout", "stderr": "运行超过 3 秒。"}
    except OSError:
        return {"status": "error", "failure_kind": "execution", "stderr": "无法写入脚本或启动 Python。"}
    return {**receipt, "status": "ok" if result.returncode == 0 else "failed",
            "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


if __name__ == "__main__":
    raise SystemExit(_worker(Path(sys.argv[1])))
