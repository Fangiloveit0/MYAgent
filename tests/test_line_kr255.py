"""線KR255：主流專用每套多副本。

每職業 AI 數量分給該職業主流套牌作副本（20名/職業、
每職業2套 -> 每套10副本、共140名），牌組相同、CR/
戰績獨立、無變體淘汰；舊14名狀態自動擴充且保留戰績；
存讀檔不被指紋去重誤刪。
"""
import os
import sys
import tempfile
import unittest
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import ladder_sandbox as ls  # noqa: E402
try:
    from tests.test_line_kq255 import META, make_db  # noqa: E402
except ImportError:  # 直接以檔案執行時
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_line_kq255 import META, make_db  # noqa: E402

SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()


class TestLineKR255(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()

    def _meta_state(self, per_class=20):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=per_class,
            base_dir=self.base, sandbox_mode="meta_only")
        return state

    def test_copies_total_140_same_deck_independent(self):
        state = self._meta_state(20)
        self.assertEqual(len(state["agents"]), 140)
        per_slug = Counter(a["slug"] for a in state["agents"])
        self.assertEqual(len(per_slug), 14)
        self.assertEqual(set(per_slug.values()), {10})
        self.assertEqual({a["origin"] for a in state["agents"]},
                         {"representative"})
        # 同套副本牌組相同、id/名稱各異、CR 可獨立變動
        copies = [a for a in state["agents"]
                  if a["slug"] == "m1_0"]
        self.assertEqual(len({tuple(a["deck_ids"])
                              for a in copies}), 1)
        self.assertEqual(len({a["id"] for a in copies}), 10)
        self.assertEqual(len({a["name"] for a in copies}), 10)
        copies[0]["cr"] = 1800.0
        self.assertEqual(copies[1]["cr"], ls.INITIAL_CR)
        self.assertEqual(state["agents_per_class"], 20)
        self.assertEqual(set(ls.roster_counts(state).values()),
                         {20})

    def test_old_14_state_auto_expands_keeps_record(self):
        state = self._meta_state(2)
        self.assertEqual(len(state["agents"]), 14)
        veteran = state["agents"][0]
        veteran["cr"] = 1750.0
        veteran["games"] = 174
        veteran["wins"] = 90
        info = ls.ensure_roster(
            state, self.db, meta_pool=META, agents_per_class=20,
            base_dir=self.base, sandbox_mode="meta_only")
        self.assertEqual(len(state["agents"]), 140)
        self.assertEqual(len(info["added"]), 126)
        kept = next(a for a in state["agents"]
                    if a["id"] == veteran["id"])
        self.assertEqual((kept["cr"], kept["games"]), (1750.0, 174))

    def test_resize_down_archives_excess_copies(self):
        state = self._meta_state(20)
        for i, agent in enumerate(state["agents"]):
            agent["cr"] = 1500.0 + i
        info = ls.resize_roster(
            state, self.db, meta_pool=META, agents_per_class=4,
            base_dir=self.base, sandbox_mode="meta_only")
        self.assertEqual(len(state["agents"]), 28)
        self.assertEqual(len(info["retired"]), 112)
        per_slug = Counter(a["slug"] for a in state["agents"])
        self.assertEqual(set(per_slug.values()), {2})

    def test_save_load_keeps_copies_no_dedup(self):
        state = self._meta_state(20)
        ls.save_state(state, self.base, "meta_only")
        loaded = ls.load_state(self.base, "meta_only")
        self.assertEqual(len(loaded["agents"]), 140)
        # 一般模式去重行為不變
        general = ls.default_state()
        general["agents"] = [dict(a) for a in state["agents"][:3]]
        removed = ls.deduplicate_agents(general)
        self.assertEqual(len(removed), 2)

    def test_no_elimination_with_copies(self):
        state = self._meta_state(20)
        for agent in state["agents"]:
            agent["cr"] = 1000.0
            agent["games"] = 100
        outcome = ls.eliminate_and_refill(
            state, self.db, meta_pool=META, agents_per_class=20,
            base_dir=self.base, sandbox_mode="meta_only")
        self.assertEqual(outcome["eliminated"], [])
        self.assertEqual(len(state["agents"]), 140)

    def test_ui_hint_mentions_copies(self):
        # 線MB255：每套相同副本數下拉取代每職業分套
        self.assertIn("每套副本數（主流專用）", SRC)
        self.assertIn("每套10副本", SRC)


if __name__ == "__main__":
    unittest.main()
