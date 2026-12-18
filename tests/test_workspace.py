from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agentproject.tools.workspace import Action, execute


class WorkspaceTests(TestCase):
    def test_document_extracts_local_pdf_page_and_searches_markdown(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs").mkdir()
            pdf = PdfWriter()
            sheet = pdf.add_blank_page(300, 300)
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            sheet[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
                DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 14 Tf 30 200 Td (Catalyst result: 42) Tj ET")
            sheet.replace_contents(stream)
            pdf.write(root / "docs" / "sample.pdf")
            (root / "docs" / "notes.txt").write_text("前文\n催化反应结束\n", encoding="utf-8")
            found, _ = execute(Action(tool="read_document", path="docs/sample.pdf", query="result"), {}, root)
            self.assertTrue(found["has_data"], found)
            self.assertEqual(found["total_pages"], 1)
            self.assertIn("Catalyst result: 42", found["stdout"])
            found, _ = execute(Action(tool="read_document", path="docs/notes.txt", query="催化"), {}, root)
            self.assertTrue(found["has_data"], found)
            blocked, _ = execute(Action(tool="read_document", path="../sample.pdf"), {}, root)
            self.assertEqual(blocked["status"], "failed")
    def test_scoped_search_and_read_handle_utf8_bom(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("中文 A", encoding="utf-8-sig")
            (root / "AGENTS.md").write_text("中文 B", encoding="utf-8")
            result, _ = execute(Action(tool="search_text", query="中文", path="README.md"), {}, root)
            self.assertEqual(result["stdout"], "README.md:1: 中文 A")
            result, _ = execute(Action(tool="read_file", path="README.md"), {}, root)
            self.assertEqual(result["stdout"], "1: 中文 A")

    def test_diff_reports_removed_final_newline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_bytes(b"text")
            result, _ = execute(Action(tool="git_diff"), {"README.md": "text\n"}, root)
            self.assertIn("-text\n+text\n\\ No newline at end of file", result["stdout"])

    def test_edit_requires_unique_context_and_diff_uses_original(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "README.md"
            path.write_bytes(b"before\r\nline\r\n")
            read, _ = execute(Action(tool="read_file", path="README.md"), {}, root)
            self.assertEqual(read["stdout"], "1: before\n2: line")
            result, originals = execute(Action(
                tool="apply_patch", path="README.md", old="before\nline", new="after\nline",
            ), {}, root)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(path.read_bytes(), b"after\r\nline\r\n")
            rejected, originals = execute(Action(
                tool="apply_patch", path="README.md", old="before", new="stale",
            ), originals, root)
            self.assertEqual(rejected["status"], "failed")
            diff, _ = execute(Action(tool="git_diff"), originals, root)
            self.assertIn("-before\n+after", diff["stdout"])

    def test_hidden_files_and_parent_paths_are_blocked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text("needle", encoding="utf-8")
            for path in (".env", "src/../.env", "src/config.py:secret"):
                receipt, _ = execute(Action(tool="read_file", path=path), {}, root)
                self.assertEqual(receipt["status"], "failed")
            receipt, _ = execute(Action(tool="search_text", query="needle"), {}, root)
            self.assertEqual(receipt["stdout"], "无匹配。")
