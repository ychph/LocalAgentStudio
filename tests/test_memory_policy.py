import unittest

from agentproject.memory.memory_policy import choose_notes
from agentproject.memory.retrieval import select_memories


class MemoryPolicyTests(unittest.TestCase):
    def test_historical_request_does_not_inject_current_facts(self):
        notes = [{"content": "port 8001"}]
        self.assertEqual(choose_notes("查归档 port", notes, 5), [])

    def test_incidental_overlap_is_skipped(self):
        notes = [{"content": "网页配色用蓝色"}]
        self.assertEqual(len(select_memories("网页怎么启动", notes)), 1)
        self.assertEqual(choose_notes("网页怎么启动", notes, 5), [])

    def test_relevant_correction_and_archive(self):
        notes = [
            {"content": "alpha 8000", "status": "archived"},
            {"content": "alpha 8001", "origin": "confirmed_correction"},
            {"content": "alpha local server uses 8001"},
            {"content": "beta 9000", "origin": "confirmed_correction"},
        ]
        self.assertEqual(choose_notes("alpha", notes, 1), [notes[1]])

    def test_deduplication_precedes_limit(self):
        notes = [{"content": "port 8001"}, {"content": "PORT  8001"}, {"content": "port 8002"}]
        self.assertEqual(choose_notes("port", notes, 2), [notes[0], notes[2]])
