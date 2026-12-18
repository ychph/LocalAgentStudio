from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from agentproject.runtime.log_schedule import export_hour, next_tick, target_hour


class ReadableLogScheduleTests(TestCase):
    def test_boundaries_and_midnight(self):
        self.assertEqual(next_tick(datetime(2026, 11, 17, 7, 58)), datetime(2026, 11, 17, 8))
        self.assertEqual(target_hour(datetime(2026, 11, 17, 8)), datetime(2026, 11, 17, 7))
        self.assertEqual(target_hour(datetime(2026, 11, 17, 8, 10)), datetime(2026, 11, 17, 8))
        self.assertEqual(target_hour(datetime(2026, 11, 18)), datetime(2026, 11, 17, 23))

    def test_overwrites_transcript_and_preserves_jsonl(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "2026-11-17-07.log"
            result = source.with_suffix(".readable.md")
            hour = datetime(2026, 11, 17, 7)
            export_hour(root, hour)
            self.assertFalse(result.exists())
            line = '{"event":"agent.response","answer":"一条答复"}\n'
            source.write_text(line, encoding="utf-8")
            result.write_text("旧内容", encoding="utf-8")
            export_hour(root, hour)
            self.assertIn("一条答复", result.read_text(encoding="utf-8"))
            self.assertNotIn("旧内容", result.read_text(encoding="utf-8"))
            self.assertEqual(source.read_text(encoding="utf-8"), line)
