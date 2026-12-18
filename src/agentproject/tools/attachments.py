"""User-uploaded attachments: storage, text extraction and bounded paging.

The web client posts a file to ``POST /api/files``. The record is kept in the
application database, the bytes live under ``<data dir>/uploads``. The agent
loop reads them through the ``read_attachment`` tool, which never touches the
workspace permission system: uploads are a sandboxed, read-only store owned by
the service.
"""

from __future__ import annotations

import re
import zipfile
from datetime import datetime
from html import unescape
from io import BytesIO
from pathlib import Path

from agentproject.config import Settings
from agentproject.storage.db import connect, ensure_support_tables

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 400_000
PAGE_CHARS = 3_000
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".log", ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp",
    ".go", ".rs", ".rb", ".php", ".sql", ".sh", ".bat", ".ps1", ".xml", ".html", ".htm",
    ".css", ".tex", ".r", ".m", ".swift", ".kt",
}
DOCUMENT_SUFFIXES = {".pdf", ".docx"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}
BLOCKED_SUFFIXES = {".exe", ".dll", ".msi", ".scr", ".com", ".bat", ".cmd", ".ps1", ".sh",
                    ".jar", ".app", ".so", ".dylib"}
ALLOWED_SUFFIXES = TEXT_SUFFIXES | DOCUMENT_SUFFIXES | IMAGE_SUFFIXES | {".zip", ""}


class AttachmentError(ValueError):
    """Raised when an upload or a read request cannot be served."""


def upload_dir(settings: Settings) -> Path:
    return Path(settings.database_path).parent / "uploads"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def clean_name(value: str) -> str:
    name = Path(value.replace("\\", "/")).name.strip()
    name = re.sub(r"[\x00-\x1f<>:\"|?*]", "_", name)
    name = name.lstrip(".") or "upload"
    if len(name) > 120:
        stem, dot, suffix = name.rpartition(".")
        name = (stem[: 118 - len(suffix)] + dot + suffix) if dot else name[:120]
    return name


def _check(name: str, size: int) -> None:
    if size <= 0:
        raise AttachmentError("上传内容为空。")
    if size > MAX_UPLOAD_BYTES:
        raise AttachmentError(f"单个文件不能超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB。")
    suffix = Path(name).suffix.lower()
    if suffix in BLOCKED_SUFFIXES:
        raise AttachmentError("出于安全考虑，不允许上传可执行文件或脚本。")
    if suffix not in ALLOWED_SUFFIXES:
        raise AttachmentError("暂不支持该文件类型，请上传文本、PDF、Word 文档或图片。")


def save_upload(settings: Settings, filename: str, data: bytes,
                content_type: str = "", conversation_id: str | None = None) -> dict:
    name = clean_name(filename or "upload")
    _check(name, len(data))
    from uuid import uuid4
    attachment_id = uuid4().hex
    folder = upload_dir(settings) / attachment_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    record = {
        "id": attachment_id, "name": name, "suffix": Path(name).suffix.lower(), "size": len(data),
        "content_type": (content_type or "").split(";")[0].strip()[:120],
        "path": str(path), "conversation_id": conversation_id, "created_at": _now(),
    }
    ensure_support_tables(settings.database_path)
    with connect(settings.database_path) as db:
        db.execute(
            """INSERT INTO attachments(id,name,suffix,size,content_type,path,conversation_id,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (record["id"], record["name"], record["suffix"], record["size"], record["content_type"],
             record["path"], record["conversation_id"], record["created_at"]),
        )
    return record


def _row(row) -> dict:
    item = dict(row)
    item["kind"] = kind_of(item["suffix"])
    item.pop("path", None)
    return item


def kind_of(suffix: str) -> str:
    suffix = (suffix or "").lower()
    if suffix in TEXT_SUFFIXES:
        return "text"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".docx":
        return "docx"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    return "binary"


def list_uploads(settings: Settings, conversation_id: str | None = None, limit: int = 100) -> list[dict]:
    ensure_support_tables(settings.database_path)
    with connect(settings.database_path) as db:
        if conversation_id:
            rows = db.execute(
                """SELECT * FROM attachments WHERE conversation_id IS NULL OR conversation_id=?
                   ORDER BY created_at DESC, rowid DESC LIMIT ?""",
                (conversation_id, limit)).fetchall()
        else:
            rows = db.execute("SELECT * FROM attachments ORDER BY created_at DESC, rowid DESC LIMIT ?",
                              (limit,)).fetchall()
        return [_row(row) for row in rows]


def get_many(settings: Settings, attachment_ids: list[str]) -> list[dict]:
    """One connection for a batch; preserve requested order and missing-ID semantics."""
    ensure_support_tables(settings.database_path)
    rows = []
    with connect(settings.database_path) as db:
        for attachment_id in attachment_ids:
            row = db.execute("SELECT * FROM attachments WHERE id=?", (attachment_id,)).fetchone()
            if row is None:
                raise AttachmentError("找不到该附件，可能已被删除。")
            rows.append(dict(row))
    return rows


def get(settings: Settings, attachment_id: str) -> dict:
    return get_many(settings, [attachment_id])[0]


def get_meta(settings: Settings, attachment_id: str) -> dict:
    """Metadata only; the on-disk path stays inside the service."""
    return _row(get(settings, attachment_id))


def delete(settings: Settings, attachment_id: str) -> bool:
    row = get(settings, attachment_id)
    ensure_support_tables(settings.database_path)
    with connect(settings.database_path) as db:
        db.execute("DELETE FROM attachments WHERE id=?", (attachment_id,))
    path = Path(row["path"])
    try:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
    except OSError:
        pass
    return True


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(BytesIO(data), strict=False)
    except Exception as exc:
        raise AttachmentError("无法解析该 PDF 文件。") from exc
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise AttachmentError("不支持加密的 PDF 文件。") from exc
    parts = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - a broken page should not drop the document
            text = ""
        parts.append(f"\n[第 {number} 页]\n{text.strip()}")
    return "".join(parts).strip()


def _docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            xml = archive.read("word/document.xml").decode("utf-8", errors="replace")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise AttachmentError("无法解析该 Word 文档，请另存为 .docx 后重试。") from exc
    xml = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    return unescape(text).strip()


def _html_text(raw: str) -> str:
    from bs4 import BeautifulSoup
    return BeautifulSoup(raw, "html.parser").get_text("\n", strip=True)


def extract(settings: Settings, attachment_id: str) -> dict:
    """Return metadata plus extracted text for one attachment."""
    row = get(settings, attachment_id)
    path = Path(row["path"])
    if not path.is_file():
        raise AttachmentError("附件文件已丢失。")
    kind = kind_of(row["suffix"])
    data = path.read_bytes()
    if kind == "text":
        text = _decode(data)
        if row["suffix"] in {".html", ".htm"}:
            text = _html_text(text)
    elif kind == "pdf":
        text = _pdf_text(data)
    elif kind == "docx":
        text = _docx_text(data)
    elif kind == "image":
        text = ""
    else:
        text = ""
    return {"id": row["id"], "name": row["name"], "kind": kind, "size": row["size"],
            "pages": text.count("[第 ") or None, "text": text[:MAX_TEXT_CHARS]}


def read_page(settings: Settings, attachment_id: str, offset: int = 0, query: str = "") -> dict:
    """Build a tool receipt for one page of an attachment."""
    doc = extract(settings, attachment_id)
    text = doc["text"]
    if doc["kind"] == "image":
        return {"status": "ok", "has_data": True, "attachment_id": doc["id"], "path": doc["name"],
                "stdout": f"图片文件 {doc['name']}（{doc['size']} 字节）。当前模型无法查看图像内容，"
                          "只能确认其存在与大小。", "chars": 0}
    if not text.strip():
        raise AttachmentError("该文件没有可提取的文本，可能是扫描件或纯二进制格式。")
    if query:
        hits = [m.start() for m in re.finditer(re.escape(query), text, flags=re.IGNORECASE)]
        if not hits:
            raise AttachmentError(f"附件中没有找到「{query}」。")
        offset = max(0, hits[0] - 200)
    offset = max(0, min(offset, len(text)))
    page = text[offset: offset + PAGE_CHARS]
    following = offset + len(page) if offset + len(page) < len(text) else None
    return {"status": "ok", "has_data": True, "attachment_id": doc["id"], "path": doc["name"],
            "kind": doc["kind"], "chars": len(text), "offset": offset, "stdout": page,
            "next_offset": following}
