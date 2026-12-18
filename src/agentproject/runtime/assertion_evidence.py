"""Connect a reported Python assertion to a function or HTTP handler in observed code."""
import ast
import builtins
from pathlib import Path
import re


_ASSERTION = re.compile(
    r"^[ \t>]*(?P<expression>(?:self\.assert\w+\(|assert[ \t]+)[^\n]{1,600})\n"
    r"(?:[ \t~^]+\n)?(?:AssertionError:[ \t]*|E[ \t]+(?:AssertionError:[ \t]*)?)"
    r"(?P<comparison>[^\n]{1,450})", re.MULTILINE)
_ROUTE = re.compile(r"""^\s*@[\w.]+\.(get|post|put|patch|delete|head|options)\(\s*["']([^"']+)["']""")
_DEF = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)\s*\(")
_METHODS = {"get", "post", "put", "patch", "delete", "head", "options"}


def assertion_target(node):
    calls = [child for child in ast.walk(node) if isinstance(child, ast.Call)]
    for call in calls:
        if isinstance(call.func, ast.Attribute) and call.func.attr in _METHODS and call.args:
            arg = call.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("/"):
                return "route", f"{call.func.attr.upper()} {arg.value.split('?')[0]}"
    for call in calls:
        if isinstance(call.func, ast.Name) and not hasattr(builtins, call.func.id):
            return "symbol", call.func.id
    return None


def route_matches(template, path):
    parts = template.strip("/").split("/")
    actual = path.strip("/").split("/")
    return len(parts) == len(actual) and all(
        pattern == value or (value and re.fullmatch(r"\{[^/{}]+\}|<[^/<>]+>", pattern))
        for pattern, value in zip(parts, actual))


def observed_lines(row):
    text = row["stdout"]
    if span := row.get("read_span"):
        text = text[:span[1] - span[0]]
    return text.splitlines()


def observed_definitions(reads, target):
    kind, value = target
    matches = {}
    for row in reads:
        path = Path(row["path"])
        if (path.suffix != ".py" or "tests" in path.parts or path.name.startswith("test_")
                or path.stem.endswith("_test")):
            continue
        lines = observed_lines(row)
        for i, line in enumerate(lines):
            if kind == "route":
                route = _ROUTE.match(line)
                method, url = value.split(" ", 1)
                if not route or route[1].upper() != method or not route_matches(route[2], url):
                    continue
            elif not (definition := _DEF.match(line)) or definition[1] != value:
                continue
            end = i + 1
            while end < min(i + 16, len(lines)):
                if (_DEF.match(lines[end]) and not (kind == "route" and end == i + 1)
                        or lines[end].lstrip().startswith(("@", "class "))):
                    break
                end += 1
            snippet = {"receipt": row["id"], "path": row["path"], "version": row["file_read_version"],
                       "start_line": row.get("start_line", 1) + i, "source": "\n".join(lines[i:end])[:1100]}
            key = (path, snippet["start_line"])
            if key not in matches or len(snippet["source"]) > len(matches[key]["source"]):
                matches[key] = snippet
    return next(iter(matches.values())) if len(matches) == 1 else None


def linked_body(reads, route, name):
    local = [row for row in reads if row["path"] == route["path"]]
    if body := observed_definitions(local, ("symbol", name)):
        return body
    # A same-named function elsewhere is insufficient. Follow an observed import.
    for row in local:
        for line in observed_lines(row):
            if not line.startswith("from ") or " import " not in line:
                continue
            try:
                statement = ast.parse(line).body[0]
            except (SyntaxError, ValueError):
                continue
            if not isinstance(statement, ast.ImportFrom) or not statement.module:
                continue
            for alias in statement.names:
                if (alias.asname or alias.name) != name:
                    continue
                module = Path(*statement.module.split("."))
                if statement.level:
                    parent = Path(route["path"]).parent
                    for _ in range(statement.level - 1):
                        parent = parent.parent
                    module = parent / module
                files = {module.with_suffix(".py").as_posix(), (module / "__init__.py").as_posix()}
                candidates = [r for r in reads if any(Path(r["path"]).match(f) for f in files)]
                if body := observed_definitions(candidates, ("symbol", alias.name)):
                    return body
    return None


def equality_values(node, comparison):
    """Label the two values only when one side of the original equality is a known literal."""
    if (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)):
        operands = [node.test.left, node.test.comparators[0]]
        values = comparison.removeprefix("assert ").split(" == ", 1)
    elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
          and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "assertEqual"):
        operands = node.value.args[:2]
        values = comparison.split(" != ", 1)
    else:
        return {}
    literals = [i for i, operand in enumerate(operands) if isinstance(operand, ast.Constant)]
    if len(operands) != 2 or len(values) != 2 or len(literals) != 1:
        return {}
    index = literals[0]
    if values[index] != repr(operands[index].value):
        return {}
    return {"expected": values[index][:120], "actual": values[1 - index][:120]}


def assertion_evidence(failure, reads):
    """Keep expression and comparison from the same output block. Prefer a traceable action."""
    candidates = []
    for stream in ("stderr", "stderr_tail", "stdout", "stdout_tail"):
        for match in _ASSERTION.finditer(failure.get(stream) or ""):
            expression, comparison = (part.strip() for part in match.groups())
            try:
                node = ast.parse(expression).body[0]
            except (SyntaxError, ValueError):
                node = None
            target = assertion_target(node) if node else None
            evidence = {"issue": failure["id"], "assertion": expression[:350], "comparison": comparison[:240]}
            evidence.update(equality_values(node, comparison))
            if not target:
                frame = re.search(r", in (\w+)\s*$", (failure[stream][:match.start()]).rstrip().split("\n")[-1])
                evidence["lookup"] = (f"查找 {frame[1]} 中产生断言输入的调用" if frame
                                      else "从断言中的输入变量定位产生该值的调用")
            item = (target, evidence)
            if item not in candidates:
                candidates.append(item)
    if not candidates:
        return {}
    # Prefer an explicit endpoint or called function over an assertion on an intermediate value.
    candidates.sort(key=lambda item: 0 if item[0] and item[0][0] == "route" else 1 if item[0] else 2)
    fallback = {}
    for target, evidence in candidates:
        if target:
            evidence["lookup"] = target[1]
            source = observed_definitions(reads, target)
            if source:
                if target[0] == "route" and (delegate := re.search(
                        r"^[ \t]*(?:async )?def [^\n]+\n[ \t]+return (?:await )?(\w+)\(", source["source"], re.MULTILINE)):
                    evidence["lookup"] = delegate[1]
                    if body := linked_body(reads, source, delegate[1]):
                        evidence["via"] = {k: source[k] for k in ("path", "start_line", "receipt")}
                        source = body
                return {**evidence, **source}
        if not fallback:
            fallback = evidence
    return fallback
