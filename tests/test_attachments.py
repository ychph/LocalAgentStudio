"""附件存储、文本抽取与 API 行为。"""

import zipfile
from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.storage.db import initialize
from agentproject.tools import attachments as store


@pytest.fixture()
def settings(tmp_path):
    value = Settings(database_path=tmp_path / "agent.sqlite3")
    initialize(value.database_path)
    return value


def test_save_and_list(settings):
    row = store.save_upload(settings, "报告 v1.md", "# 标题\n内容".encode(), "text/markdown")
    assert row["name"] == "报告 v1.md"
    assert row["size"] > 0
    rows = store.list_uploads(settings)
    assert [item["name"] for item in rows] == ["报告 v1.md"]
    assert rows[0]["kind"] == "text"
    assert "path" not in rows[0]


def test_read_pages_and_query(settings):
    body = ("第一段内容。" * 800) + "\n关键结论：应使用 8 层编码。\n" + ("尾段。" * 50)
    row = store.save_upload(settings, "notes.md", body.encode("utf-8"))
    first = store.read_page(settings, row["id"])
    assert first["status"] == "ok" and first["offset"] == 0
    assert first["next_offset"] == len(first["stdout"])
    second = store.read_page(settings, row["id"], offset=first["next_offset"])
    assert second["offset"] == first["next_offset"] and second["stdout"] != first["stdout"]
    found = store.read_page(settings, row["id"], query="关键结论")
    assert "关键结论" in found["stdout"]


def test_gbk_text_is_decoded(settings):
    row = store.save_upload(settings, "旧编码.txt", "中文内容".encode("gb18030"))
    page = store.read_page(settings, row["id"])
    assert "中文内容" in page["stdout"]


def test_docx_is_converted(settings):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml",
                         "<w:document><w:body><w:p><w:r><w:t>实验结论</w:t></w:r></w:p>"
                         "<w:p><w:r><w:t>准确率提升</w:t></w:r></w:p></w:body></w:document>")
    row = store.save_upload(settings, "报告.docx", buffer.getvalue(),
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    page = store.read_page(settings, row["id"])
    assert "实验结论" in page["stdout"] and "准确率提升" in page["stdout"]


@pytest.mark.parametrize("name,data", [
    ("tool.exe", b"MZ"), ("empty.txt", b""), ("payload.bin", b"\x00\x01"),
])
def test_rejects_unsafe_or_empty(settings, name, data):
    with pytest.raises(store.AttachmentError):
        store.save_upload(settings, name, data)


def test_rejects_oversized(settings):
    with pytest.raises(store.AttachmentError):
        store.save_upload(settings, "big.txt", b"a" * (store.MAX_UPLOAD_BYTES + 1))


def test_delete_removes_file(settings):
    row = store.save_upload(settings, "a.txt", b"hello")
    path = store.get(settings, row["id"])["path"]
    assert store.delete(settings, row["id"]) is True
    assert not store.list_uploads(settings)
    from pathlib import Path
    assert not Path(path).exists()


def test_api_upload_and_read(tmp_path, monkeypatch):
    value = Settings(database_path=tmp_path / "agent.sqlite3")
    initialize(value.database_path)
    monkeypatch.setattr("agentproject.main.get_settings", lambda: value)
    client = TestClient(app)
    response = client.post("/api/files", files={"file": ("demo.md", b"# demo\nline", "text/markdown")})
    assert response.status_code == 201, response.text
    attachment_id = response.json()["id"]
    listing = client.get("/api/files").json()
    assert listing and listing[0]["id"] == attachment_id
    text = client.get(f"/api/files/{attachment_id}/text").json()
    assert "demo" in text["stdout"]
    assert client.delete(f"/api/files/{attachment_id}").json()["deleted"] == attachment_id
    assert client.get(f"/api/files/{attachment_id}/text").status_code == 404
