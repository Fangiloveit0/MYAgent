"""線CC255：回放 JSON 損壞/截斷載入稽核測試。"""
import glob
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import match_report as mr  # noqa: E402
import replay_query as rq  # noqa: E402
import sandbox_replay as sr  # noqa: E402

GOOD = json.dumps({"version": 1, "replays": [
    {"id": "a", "seq": 1, "steps": [{"label": "x"}]},
    {"id": "b", "seq": 2, "steps": []}]}).encode()


class ReplayCorruptLoadTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, "data"))
        self.path = sr.replay_path(self.dir)

    def write(self, data, suffix=""):
        with open(self.path + suffix, "wb") as f:
            f.write(data)

    def test_bom_loads(self):
        self.write(b"\xef\xbb\xbf" + GOOD)
        self.assertEqual([r["id"] for r in
                          sr.load_replays(self.dir)], ["b", "a"])

    def test_truncated_salvages_complete_replay(self):
        self.write(GOOD[:len(GOOD) - 30])  # 第二局截斷
        self.assertEqual([r["id"] for r in
                          sr.load_replays(self.dir)], ["a"])

    def test_deep_nesting_no_crash(self):
        self.write(("[" * 20000 + "]" * 20000).encode())
        self.assertEqual(sr.load_replays(self.dir), [])

    def test_tmp_fallback_and_empty_not_resurrected(self):
        self.write(GOOD, suffix=".tmp")  # 主檔缺失
        self.assertEqual(len(sr.load_replays(self.dir)), 2)
        self.write(b'{"version":1,"replays":[]}')  # 合法空清單
        self.assertEqual(sr.load_replays(self.dir), [])

    def test_append_preserves_corrupt_original(self):
        self.write(GOOD[:50])
        sr.append_replays([{"id": "new", "steps": []}],
                          base_dir=self.dir)
        backups = glob.glob(self.path + ".corrupt-*")
        self.assertEqual(len(backups), 1)
        with open(backups[0], "rb") as f:
            self.assertEqual(f.read(), GOOD[:50])
        self.assertEqual([r["id"] for r in
                          sr.load_replays(self.dir)], ["new"])

    def test_save_over_valid_no_backup(self):
        self.write(GOOD)
        sr.save_replays([], base_dir=self.dir)
        self.assertEqual(glob.glob(self.path + ".corrupt-*"), [])


class JsonlCorruptLoadTest(unittest.TestCase):
    def test_bad_utf8_line_counted_not_crash(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "m.jsonl")
        with open(p, "wb") as f:
            f.write(b'{"a":1}\n\xff\xfe bad\n{"a":2}\n{"a":3')
        for loader in (rq._read_jsonl, mr.load_match_records):
            records, bad = loader(p)
            self.assertEqual([r["a"] for r in records], [1, 2])
            self.assertEqual(bad, 2)

    def test_directory_path_no_crash(self):
        d = tempfile.mkdtemp()
        self.assertEqual(rq._read_jsonl(d), ([], 0))
        self.assertEqual(mr.load_match_records(d), ([], 0))


if __name__ == "__main__":
    unittest.main()
