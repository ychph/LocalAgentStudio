"""Extract one text page from PDF bytes in a short-lived process."""
from io import BytesIO
import json
import sys

from pypdf import PdfReader


def main() -> None:
    try:
        pdf = PdfReader(BytesIO(sys.stdin.buffer.read()), strict=True)
        if pdf.is_encrypted:
            print(json.dumps({"error": "不支持加密 PDF。"}))
            return
        requested = int(sys.argv[1])
        total = len(pdf.pages)
        if requested > total:
            print(json.dumps({"error": "页码超出 PDF 范围。"}))
            return
        text = pdf.pages[requested - 1].extract_text().strip()
        print(json.dumps({"text": text[:120_000], "pages": total, "truncated": len(text) > 120_000}))
    except Exception:
        print(json.dumps({"error": "无法解析 PDF 页面。"}))


if __name__ == "__main__":
    main()
