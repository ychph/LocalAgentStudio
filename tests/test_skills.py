"""技能目录：发现、加载、创建与删除。"""

import pytest
from fastapi.testclient import TestClient

from agentproject import skills
from agentproject.config import Settings
from agentproject.main import app
from agentproject.storage.db import initialize


@pytest.fixture()
def settings(tmp_path):
    value = Settings(database_path=tmp_path / "agent.sqlite3", skills_dir=tmp_path / "skills")
    initialize(value.database_path)
    return value


def write(settings, name, text):
    folder = settings.skills_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / skills.SKILL_FILE).write_text(text, encoding="utf-8")


def test_front_matter_parsed(settings):
    write(settings, "report", "---\nname: 报告助手\ndescription: 写实验报告\n---\n\n# 步骤\n1. 收集数据\n")
    found = {item["name"]: item for item in skills.discover(settings)}
    assert "报告助手" in found
    assert found["报告助手"]["description"] == "写实验报告"
    body = skills.load(settings, "报告助手")["body"]
    assert body.startswith("# 步骤")


def test_plain_markdown_without_header(settings):
    write(settings, "plain", "# 只有正文\n")
    found = {item["name"]: item for item in skills.discover(settings)}
    assert "plain" in found
    assert found["plain"]["description"] == ""


def test_create_and_delete_roundtrip(settings):
    created = skills.create(settings, "paper-check", "核对论文数据", "# 核对\n逐项比对")
    assert created["name"] == "paper-check"
    assert (settings.skills_dir / "paper-check" / skills.SKILL_FILE).is_file()
    assert skills.load(settings, "paper-check")["description"] == "核对论文数据"
    skills.delete(settings, "paper-check")
    assert not (settings.skills_dir / "paper-check").exists()


@pytest.mark.parametrize("name", ["", "../escape", "bad/name", "x" * 90])
def test_create_rejects_bad_names(settings, name):
    with pytest.raises(skills.SkillError):
        skills.create(settings, name, "", "body")


def test_selection_skips_unknown(settings):
    write(settings, "known", "---\nname: known\ndescription: d\n---\nbody")
    chosen = skills.selection(settings, ["known", "missing"])
    assert [item["name"] for item in chosen] == ["known"]


def test_api_list_create_read_delete(tmp_path, monkeypatch):
    value = Settings(database_path=tmp_path / "agent.sqlite3", skills_dir=tmp_path / "skills")
    initialize(value.database_path)
    monkeypatch.setattr("agentproject.main.get_settings", lambda: value)
    client = TestClient(app)
    assert "demo" not in [row["name"] for row in client.get("/api/skills").json()]
    created = client.post("/api/skills", json={"name": "demo", "description": "演示", "body": "# 做这个"})
    assert created.status_code == 201, created.text
    assert "demo" in [row["name"] for row in client.get("/api/skills").json()]
    assert client.get("/api/skills/demo").json()["body"].strip() == "# 做这个"
    assert client.delete("/api/skills/demo").json()["deleted"] == "demo"
    assert client.get("/api/skills/demo").status_code == 404
