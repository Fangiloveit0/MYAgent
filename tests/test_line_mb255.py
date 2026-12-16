"""線MB255：每套相同副本數 + 第6頁整合。

Nai截圖偏科：夢魘1套拿20副本、巫師3套每套約7副本，
訓練量差近3倍。改主流專用每套副本拉齊（下拉選單），
排行榜/配對/弱套權重一致；第6頁分區、危險按鈕區隔。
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
    from tests.test_line_kq255 import deck, make_db
except ImportError:
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_line_kq255 import deck, make_db

SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()

# 不均套數：夢魘(5)1套、巫師(3)3套、其餘2套 = 14套
_COUNTS = {1: 2, 2: 2, 3: 3, 4: 2, 5: 1, 6: 2, 7: 2}
META_UNEVEN = [
    {"name": f"Meta{c}-{j}", "slug": f"u{c}_{j}",
     "class_id": c, "deck_ids": deck(c * 1000 + j * 100),
     "prior": 1.0, "variants": []}
    for c, n in _COUNTS.items() for j in range(n)]


class TestLineMB255(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()

    def test_equal_copies_uneven_classes(self):
        state, info = ls.create_sandbox_state(
            self.db, meta_pool=META_UNEVEN, copies_per_deck=10,
            base_dir=self.base, sandbox_mode="meta_only")
        per_slug = Counter(a["slug"] for a in state["agents"])
        self.assertEqual(len(per_slug), 14)
        self.assertEqual(set(per_slug.values()), {10})
        self.assertEqual(len(state["agents"]), 140)
        self.assertEqual(state["copies_per_deck"], 10)
        # 職業總數依套數不同（夢魘10、巫師30），套牌拉齊
        counts = ls.roster_counts(state)
        self.assertEqual(counts[5], 10)
        self.assertEqual(counts[3], 30)
        # 排行榜彙總副本數一致
        rows = ls.meta_deck_standings(state)
        self.assertEqual({r["copies_count"] for r in rows}, {10})

    def test_legacy_state_equalizes_keeps_high_cr(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META_UNEVEN, copies_per_deck=20,
            base_dir=self.base, sandbox_mode="meta_only")
        # 模擬舊偏科：夢魘20、巫師每套7（手刪多餘）
        keep, seen = [], Counter()
        for a in state["agents"]:
            cap = 20 if a["class_id"] == 5 else (
                7 if a["class_id"] == 3 else 10)
            if seen[a["slug"]] < cap:
                keep.append(a)
                seen[a["slug"]] += 1
        state["agents"] = keep
        del state["copies_per_deck"]
        state["agents_per_class"] = 20
        veteran = next(a for a in keep if a["class_id"] == 5)
        veteran["cr"] = 1900.0
        info = ls.ensure_roster(
            state, self.db, meta_pool=META_UNEVEN,
            agents_per_class=20, base_dir=self.base,
            sandbox_mode="meta_only")
        per_slug = Counter(a["slug"] for a in state["agents"])
        self.assertEqual(set(per_slug.values()), {10})
        self.assertEqual(state["copies_per_deck"], 10)
        kept = next(a for a in state["agents"]
                    if a["id"] == veteran["id"])
        self.assertEqual(kept["cr"], 1900.0)
        self.assertTrue(info["pruned"])  # 夢魘超額封存
        self.assertTrue(info["added"])   # 巫師不足補齊

    def test_resize_copies_dropdown_values(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META_UNEVEN, copies_per_deck=10,
            base_dir=self.base, sandbox_mode="meta_only")
        info = ls.resize_roster(
            state, self.db, meta_pool=META_UNEVEN,
            base_dir=self.base, sandbox_mode="meta_only",
            copies_per_deck=5)
        self.assertEqual(len(state["agents"]), 70)
        self.assertEqual(info["copies_per_deck"], 5)
        self.assertEqual(
            set(Counter(a["slug"]
                        for a in state["agents"]).values()), {5})
        with self.assertRaises(ValueError):
            ls.parse_copies_per_deck(0)
        with self.assertRaises(ValueError):
            ls.parse_copies_per_deck(51)
        self.assertEqual(ls.derive_copies_per_deck(20), 10)
        self.assertEqual(ls.derive_copies_per_deck(100), 50)

    def test_pairing_games_per_deck_equal(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META_UNEVEN, copies_per_deck=5,
            base_dir=self.base, sandbox_mode="meta_only")
        pairs = ls.schedule_round(state["agents"], 6)
        games = Counter()
        slug_of = {a["id"]: a["slug"] for a in state["agents"]}
        for pair in pairs:
            games[slug_of[pair["a_id"]]] += 1
            games[slug_of[pair["b_id"]]] += 1
        self.assertEqual(set(games.values()), {30})

    def test_ui_dropdown_sections_danger(self):
        for text in ("每套副本數（主流專用）",
                     "_sandbox_copies_selector",
                     "SANDBOX_COPIES_PER_DECK_OPTIONS",
                     "① 訓練設定", "② 訓練模型", "③ 控制",
                     "④ 進度", "⑤ 排行榜", "⑥ 回放",
                     "危險區", "dangerLabel", "dangerButton",
                     "copies_per_deck=copies_per_deck"):
            self.assertIn(text, SRC)
        self.assertNotIn("每職業名額分給各套", SRC)

    def test_params_sanitize_copies(self):
        import control_panel as cp
        out = cp.sanitize_sandbox_params(
            {"copies_per_deck": "15", "sandbox_mode": "meta_only"})
        self.assertEqual(out["copies_per_deck"], "15")
        out = cp.sanitize_sandbox_params({"copies_per_deck": "7"})
        self.assertEqual(out["copies_per_deck"], "10")


if __name__ == "__main__":
    unittest.main()
