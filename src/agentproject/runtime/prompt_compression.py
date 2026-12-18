import logging
import re
from pathlib import Path
from threading import Lock

from agentproject.config import Settings
from agentproject.memory.long_term import summarize_notes

LOGGER = logging.getLogger(__name__)
MODEL_ID = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
HAN_GAP = re.compile(r"(?<=[\u3400-\u9fff，。！？；：、])[ \t]+(?=[\u3400-\u9fff，。！？；：、])")
PROTECTED = re.compile(
    r"不|别|勿|无|禁止|严禁|仅|只|必须|除非|否则|务必|应当|需要|请"
    r"|\b(?:no|not|never|only|must|unless|without|read-only|required|should|always)\b"
    r"|[\d`/\\]|\b\w+n['’]t\b",
    re.IGNORECASE,
)


class LocalCompressor:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.lock = Lock()
        self.model = None

    def compress(self, text: str, rate: float) -> str:
        with self.lock:
            if self.model is None:
                from llmlingua import PromptCompressor

                if not (self.model_dir / "model.safetensors").is_file():
                    raise FileNotFoundError("Missing local LLMLingua-2 weights")
                model = PromptCompressor(
                    model_name=str(self.model_dir),
                    device_map="cpu",
                    use_llmlingua2=True,
                    model_config={
                        "local_files_only": True, "trust_remote_code": False, "use_safetensors": True,
                    },
                )
                model.model_name = MODEL_ID
                self.model = model
            result = self.model.compress_prompt(text, rate=rate, force_tokens=["。", "，", "\n"])
            candidate = result["compressed_prompt"].strip()
            if not HAN_GAP.search(text):
                candidate = HAN_GAP.sub("", candidate)
            encode = self.model.oai_tokenizer.encode_ordinary
            return candidate if candidate and len(encode(candidate)) < len(encode(text)) else text


_compressor: LocalCompressor | None = None
_model_lock = Lock()


def memory_prompt_preview(notes: list[dict], settings: Settings) -> list[dict]:
    preview = summarize_notes(notes, 160)
    if not settings.prompt_compression_enabled or not settings.includes_saved_context():
        return preview
    global _compressor
    revised = []
    for note, item in zip(notes, preview, strict=True):
        text = item["content"]
        if (note["kind"] == "fact" and note.get("origin") != "confirmed_correction"
                and len(text) >= 120 and not PROTECTED.search(note["content"])):
            try:
                model_dir = settings.prompt_compression_model_dir.resolve()
                with _model_lock:
                    if _compressor is None or _compressor.model_dir != model_dir:
                        _compressor = LocalCompressor(model_dir)
                    compressor = _compressor
                text = compressor.compress(text, settings.prompt_compression_rate)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                LOGGER.warning("LLMLingua-2 fallback to uncompressed memory preview (%s)",
                               type(error).__name__)
                return preview
        revised.append({**item, "content": text})
    return revised
