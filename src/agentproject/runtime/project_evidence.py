"""Compact, versioned project evidence. Reads only existing receipts."""
import os
from pathlib import Path
import re

from agentproject.runtime.assertion_evidence import assertion_evidence


def acceptance_state(state: dict) -> list[dict]:
    root = getattr(state.get("permission"), "root", None) or state.get("workdir")
    if not root or not state.get("require_project_verification"):
        return []
    results = []
    for check in state.get("acceptance_checks", []):
        row = next((r for r in reversed(state.get("receipts", []))
                    if r["tool"] == "run_command" and r.get("verification") == "test"
                    and r.get("program") == check["program"] and r.get("argv") == check["args"]
                    and os.path.normcase(os.path.normpath(r.get("cwd") or "")) ==
                        os.path.normcase(os.path.normpath(root))), None)
        status = "pending"
        if row:
            if row["revision"] != state.get("revision", 0):
                status = "needs_retest"
            else:
                status = "passed" if row["status"] == "ok" and row.get("evidence") and row.get("exit_code") == 0 else "failed"
        results.append({**check, "status": status, **({"receipt": row["id"]} if row else {})})
    return results


def traceback_locations(row: dict):
    diagnostic = "\n".join(row[key] for key in ("stdout", "stderr", "stderr_tail") if row.get(key))
    for filename, line in reversed(re.findall(r'File "([^"\n]+)", line (\d+)', diagnostic)):
        yield Path(row.get("cwd") or ".") / filename, int(line)


def current_reads(state: dict):
    versions = state.get("file_revisions", {})
    return [row for row in reversed(state.get("receipts", []))
            if row["tool"] == "read_file" and row["status"] == "ok" and row.get("path") and row.get("stdout")
            and not row.get("numbered")
            and row.get("file_read_version") == versions.get(row.get("file_read_key"), 0)]


def recovery_location(state: dict, recovery: list[dict]) -> dict:
    root = Path(state.get("workdir") or ".")
    rows = {row["id"]: row for row in state.get("receipts", [])}
    for issue in recovery:
        if issue["phase"] != "needs_repair":
            continue
        if issue.get("path"):
            return {"path": issue["path"], "diagnosis": issue.get("error"), "receipt": issue["receipt"]}
        failure = rows[issue["receipt"]]
        if failure.get("verification") == "test" and (focus := assertion_evidence(failure, current_reads(state))):
            return {**{key: focus[key] for key in ("path", "assertion", "comparison", "lookup") if key in focus},
                    "line": focus.get("start_line"), "receipt": issue["receipt"], "command_key": failure.get("command_key")}
        for path, line in traceback_locations(failure):
            if path.is_relative_to(root):
                return {"path": path.relative_to(root).as_posix(), "line": line,
                        "diagnosis": issue["error"], "receipt": issue["receipt"],
                        "command_key": rows[issue["receipt"]].get("command_key")}
    return {}


def repair_excerpt(state: dict, recovery: list[dict]) -> dict:
    """Return a few already-read lines for an unresolved location; never open a file here."""
    return next(repair_excerpts(state, recovery), {})


def repair_excerpts(state: dict, recovery: list[dict]):
    rows = state.get("receipts", [])
    reads = current_reads(state)
    targets = []
    for issue in recovery:
        if issue["phase"] != "needs_repair":
            continue
        if issue.get("path"):
            targets.append((issue["path"], None, issue["receipt"]))
            continue
        failure = next((r for r in rows if r["id"] == issue["receipt"]), {})
        if failure.get("verification") == "test" and (focus := assertion_evidence(failure, reads)):
            targets.append(focus)
            continue
        targets.extend((str(path), line, issue["receipt"]) for path, line in traceback_locations(failure))
    previous = state.get("previous_task", {}).get("location") or {}
    prior_key = previous.get("command_key")
    if previous.get("path") and not any(prior_key and r.get("command_key") == prior_key for r in rows):
        targets.append((previous["path"], previous.get("line"), "previous_turn"))
    root = Path(state.get("workdir") or ".")
    supplied = set()
    for entry in targets:
        if isinstance(entry, dict):
            if entry.get("path"):
                target = root / entry["path"]
                if target in supplied:
                    continue
                supplied.add(target)
            yield entry
            continue
        filename, line, issue_id = entry
        target = root / filename
        if target in supplied:
            continue
        for row in reads:
            if target != root / row["path"]:
                continue
            version = row["file_read_version"]
            if issue_id == "previous_turn" and version:
                continue
            start = row.get("start_line", 1)
            lines = row["stdout"].splitlines()
            center = line - start if isinstance(line, int) else 0
            if 0 <= center < len(lines):
                begin = max(0, center - 2)
                yield {"issue": issue_id, "receipt": row["id"], "path": row["path"], "version": version,
                       "start_line": start + begin, "source": "\n".join(lines[begin:center + 3])[:1100]}
                supplied.add(target)
                break
