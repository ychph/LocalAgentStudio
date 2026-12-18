"""Reusable skill packs: Markdown instructions the model can load on demand.

A skill is a directory with ``SKILL.md``. The file may start with a small
front matter block::

    ---
    name: report-writer
    description: 用中文写实验报告并核对数据
    ---
    # 步骤
    ...

Skills are discovered from ``<agentproject>/skills`` (bundled), the optional
``AGENT_SKILLS_DIR`` and ``~/.agentproject/skills`` (user). They are plain text:
nothing is executed, so loading a skill is always allowed, even in restricted
mode. The model can call ``list_skills``/``use_skill``; the web client can also
pin skills to a turn.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from agentproject.config import Settings

SKILL_FILE = "SKILL.md"
MAX_SKILL_CHARS = 24_000
NAME_RE = re.compile(r"^[\w\u4e00-\u9fff][\w\u4e00-\u9fff .-]{0,63}$")
SERVICE_ROOT = Path(__file__).resolve().parents[2]


class SkillError(ValueError):
    """Raised when a skill cannot be found or is malformed."""


def roots(settings: Settings) -> list[Path]:
    found = []
    if settings.skills_dir:
        found.append(Path(settings.skills_dir))
    found.extend([SERVICE_ROOT / "skills", Path.home() / ".agentproject" / "skills"])
    unique = []
    seen = set()
    for item in found:
        resolved = item.expanduser()
        key = str(resolved).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(resolved)
    return unique


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    header = text[3:end]
    body = text[end + 4:].lstrip("\n")
    fields: dict[str, str] = {}
    for line in header.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            fields[key.strip().lower()] = value.strip().strip('"').strip("'")
    return fields, body


def _read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    fields, body = _front_matter(text)
    return {
        "name": fields.get("name") or path.parent.name,
        "description": fields.get("description") or "",
        "body": body[:MAX_SKILL_CHARS],
        "path": str(path),
        "source": path.parent.parent.name,
        "chars": len(body),
    }


def discover(settings: Settings) -> list[dict]:
    skills: dict[str, dict] = {}
    for root in roots(settings):
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            file = folder / SKILL_FILE
            if not folder.is_dir() or not file.is_file():
                continue
            try:
                skill = _read(file)
            except OSError:
                continue
            skills.setdefault(skill["name"], skill)
    return sorted(skills.values(), key=lambda item: item["name"].casefold())


def find(settings: Settings, name: str) -> dict:
    wanted = (name or "").strip()
    if not wanted:
        raise SkillError("请提供技能名称。")
    for skill in discover(settings):
        if skill["name"].casefold() == wanted.casefold():
            return skill
    raise SkillError(f"没有找到技能「{wanted}」。可先用 list_skills 查看可用技能。")


def load(settings: Settings, name: str) -> dict:
    return find(settings, name)


def write_root(settings: Settings) -> Path:
    if settings.skills_dir:
        return Path(settings.skills_dir).expanduser()
    return Path.home() / ".agentproject" / "skills"


def create(settings: Settings, name: str, description: str, body: str) -> dict:
    name = (name or "").strip()
    if not NAME_RE.match(name) or name in {".", ".."}:
        raise SkillError("技能名称只能包含字母、数字、汉字、空格、点、下划线和连字符，最长 64 个字符。")
    body = (body or "").strip()
    if not body:
        raise SkillError("技能内容不能为空。")
    if len(body) > MAX_SKILL_CHARS:
        raise SkillError(f"技能内容不能超过 {MAX_SKILL_CHARS} 个字符。")
    folder = write_root(settings) / name
    folder.mkdir(parents=True, exist_ok=True)
    text = f"---\nname: {name}\ndescription: {description.strip()[:300]}\n---\n\n{body}\n"
    (folder / SKILL_FILE).write_text(text, encoding="utf-8")
    return find(settings, name)


def delete(settings: Settings, name: str) -> bool:
    skill = find(settings, name)
    path = Path(skill["path"])
    root = path.parent.parent.resolve()
    if not any(root == candidate.expanduser().resolve() for candidate in roots(settings)
               if candidate.expanduser().is_dir()):
        raise SkillError("只能删除技能目录中的技能。")
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError:
        pass
    return True


def selection(settings: Settings, names: list[str] | None) -> list[dict]:
    """Resolve client-selected skill names into loaded skills."""
    chosen = []
    for name in names or []:
        try:
            chosen.append(find(settings, name))
        except SkillError:
            continue
    return chosen


def stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def link(name: str) -> str:
    return "skill:" + quote(name)
