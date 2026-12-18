"""Capture searchable command output separately from model context and JSONL logs."""

import codecs
import ctypes
import io
import locale
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from agentproject.runtime.audit import credential_values

BLOCK = 64 * 1024
SUMMARY = 3000
TAIL = 350
TOKEN = r"[A-Za-z0-9._~+/=-]"


def decodes(stream, encoding: str) -> bool:
    stream.seek(0)
    try:
        decoder = codecs.getincrementaldecoder(encoding)()
        while block := stream.read(BLOCK):
            decoder.decode(block)
        decoder.decode(b"", final=True)
        return True
    except (LookupError, UnicodeDecodeError):
        return False


def encoding_for(stream) -> str:
    stream.seek(0)
    sample = stream.read(4096)
    if sample.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if sample.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if len(sample) >= 4 and sample.count(b"\0") > len(sample) // 4:
        even, odd = sample[::2].count(b"\0"), sample[1::2].count(b"\0")
        if odd > 3 * even:
            return "utf-16-le"
        if even > 3 * odd:
            return "utf-16-be"
    fallback = locale.getencoding()
    candidates = ["utf-8"]
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        candidates.extend(f"cp{codepage}" for codepage in (kernel.GetOEMCP(), kernel.GetACP()) if codepage)
    candidates.append(fallback)
    return next((encoding for encoding in dict.fromkeys(candidates) if decodes(stream, encoding)), fallback)


def redacted_chunks(source, secrets: tuple[str, ...]):
    literals = "|".join(re.escape(s) for s in secrets)
    bearer = rf"(?P<prefix>(?i:\bbearer)\s{{1,128}}){TOKEN}+"
    pattern = re.compile(bearer + ("|" + literals if literals else ""))
    overlap = max(144, *(len(s) for s in secrets)) if secrets else 144
    pending = ""
    in_token = False
    while True:
        chunk = source.read(BLOCK)
        if in_token:
            token = re.match(TOKEN + "+", chunk)
            if token:
                chunk = chunk[token.end():]
                if not chunk:
                    continue
            in_token = False
        pending += chunk
        end = max(0, len(pending) - overlap) if chunk else len(pending)
        start = 0
        for match in pattern.finditer(pending):
            if match.start() >= end:
                break
            yield pending[start:match.start()]
            yield (match["prefix"] or "") + "[REDACTED]"
            start = match.end()
            end = max(end, start)
            in_token = bool(chunk and match["prefix"] and start == len(pending))
        yield pending[start:end]
        pending = pending[end:]
        if not chunk:
            return


class CommandOutputs:
    def __init__(self):
        self._temp = None
        self._paths: dict[str, Path] = {}

    def close(self) -> None:
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def capture(self, stdout, stderr, settings) -> dict:
        if settings.log_enabled:
            root = settings.log_dir / "command-output"
        else:
            if self._temp is None:
                self._temp = TemporaryDirectory(prefix="v13-output-", ignore_cleanup_errors=True)
            root = Path(self._temp.name)
        identity = uuid4().hex
        target = root / identity
        target.mkdir(parents=True, exist_ok=False)
        secrets = credential_values(settings)
        result = {"output_ref": identity, "output_persisted": settings.log_enabled}
        for name, stream in (("stdout", stdout), ("stderr", stderr)):
            result[f"{name}_bytes"] = stream.seek(0, os.SEEK_END)
            encoding = encoding_for(stream)
            stream.seek(0)
            source = io.TextIOWrapper(stream, encoding=encoding, errors="replace", newline=None)
            head, tail, count = "", "", 0
            try:
                with (target / f"{name}.txt").open("w", encoding="utf-8", newline="\n") as output:
                    for chunk in redacted_chunks(source, secrets):
                        output.write(chunk)
                        count += len(chunk)
                        if len(head) < SUMMARY:
                            head += chunk[:SUMMARY - len(head)]
                        tail = (tail + chunk[-TAIL:])[-TAIL:]
            finally:
                source.detach()
            result.update({name: head, f"{name}_encoding": encoding, f"{name}_chars": count})
            if count > len(head):
                result[f"{name}_tail"] = tail
        self._paths[identity] = target
        return result

    def page(self, identity: str, stream: str, offset: int, limit: int = 3000) -> dict:
        if stream not in {"stdout", "stderr"} or identity not in self._paths:
            raise ValueError("当前回合没有对应的命令输出。")
        with (self._paths[identity] / f"{stream}.txt").open(encoding="utf-8") as source:
            remaining = offset
            while remaining > 0 and (block := source.read(min(BLOCK, remaining))):
                remaining -= len(block)
            text = source.read(limit + 1)
        return {"stdout": text[:limit], "offset": offset, "has_data": bool(text),
                "next_offset": offset + limit if len(text) > limit else None}
