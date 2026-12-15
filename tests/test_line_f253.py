# -*- coding: utf-8 -*-
"""線F253：回放/UI 顯示——紋章雙重前綴與法術體質顯示。

Nai 截圖：敵方紋章顯示「紋章：紋章：扭轉厄運‧格莫瑞」。
根因在顯示層：sim gain_emblem 的 name 已含單層「紋章：」
（線H11），sandbox_replay view 的 short_name 原樣帶前綴，
control_panel 再組「紋章：」標籤；舊回放存雙層名更變三層。
文字版 _snapshot_lines 同病。本線只修顯示層正規化。

天劍的深淵（法術）場上 1/1 則是 sim 本體把生成卡當從者
進場（env.boards 真有該實體），快照只是忠實記錄；
手牌顯示對真法術（type=4）本就不標體質，測試鎖住此區分。
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import sandbox_replay as sr  # noqa: E402

BARE = "扭轉厄運‧格莫瑞"


def _replay_with_emblem(name, countdown=None):
    player = {"hp": 20, "cur_pp": 2, "max_pp": 5, "ep": 2,
              "sep": 2, "hand": [], "hand_count": 0, "board": [],
              "amulets": [],
              "emblems": [{"card_id": "emblem", "name": name,
                           "countdown": countdown}],
              "deck_count": 28, "graveyard": 4, "combo": 0,
              "earth_sigils": 0, "evidence": 0, "rally": 0,
              "fusion": 0}
    return {"player_names": ["皇家", "夢魘"], "steps": [],
            "initial": {"turn": 5, "active": 0,
                        "players": [player, dict(
                            player, emblems=[])]}}


class TestEmblemPrefix(unittest.TestCase):
    def test_bare_and_display_name(self):
        for name in (BARE, f"紋章：{BARE}", f"紋章：紋章：{BARE}"):
            self.assertEqual(sr.emblem_bare_name(name), BARE)
            self.assertEqual(sr.emblem_display_name(name),
                             f"紋章：{BARE}")
        self.assertEqual(sr.emblem_bare_name(""), "")
        self.assertEqual(sr.emblem_bare_name("紋章"), "")
        self.assertEqual(sr.emblem_display_name(""), "紋章")
        self.assertEqual(sr.emblem_display_name(None), "紋章")

    def test_snapshot_emblem_single_prefix(self):
        for name in (BARE, f"紋章：{BARE}", f"紋章：紋章：{BARE}"):
            snap = sr.snapshot_emblem(
                {"id": "emblem", "name": name, "countdown": 2})
            self.assertEqual(snap["name"], f"紋章：{BARE}")
            self.assertEqual(snap["countdown"], 2)
        self.assertEqual(sr.snapshot_emblem({})["name"], "紋章")

    def test_board_view_old_double_prefix(self):
        # 舊回放存雙前綴：view name 收斂單層，short_name 裸名
        # 且不被前綴吃掉截斷額度（裸名 8 字完整顯示）
        view = sr.replay_board_view(
            _replay_with_emblem(f"紋章：紋章：{BARE}"), -1)
        emblem = view["bottom"]["emblems"][0]
        self.assertEqual(emblem["name"], f"紋章：{BARE}")
        self.assertEqual(emblem["short_name"], BARE)
        # control_panel 組法：「紋章：」+ 裸名，恰一層
        self.assertEqual("紋章：" + emblem["short_name"],
                         f"紋章：{BARE}")

    def test_format_step_no_double_prefix(self):
        for name in (f"紋章：{BARE}", f"紋章：紋章：{BARE}"):
            text = sr.format_replay_step(
                _replay_with_emblem(name, countdown=2), -1)
            self.assertIn(f"紋章：{BARE}（倒數 2）", text)
            self.assertNotIn("紋章：紋章：", text)


class TestSpellStatsDisplay(unittest.TestCase):
    def test_spell_hand_no_stats_board_faithful(self):
        # 真法術（type=4）在手牌：不標體質；場面只來自
        # env.boards，法術不在場上就不會被顯示成從者。
        env = types.SimpleNamespace(
            hp=[20, 20], cur_pp=[2, 0], max_pp=[5, 0],
            ep=[2, 2], sep=[2, 2], combo_count=[0, 0],
            earth_sigils=[0, 0], graveyard=[0, 0],
            evidence_count=[0, 0], rally_count=[0, 0],
            fusion_count=[0, 0],
            hands=[[{"id": "x", "name": "天劍的深淵", "cost": 0,
                     "type": 4, "atk": 0, "hp": 0}], []],
            boards=[[], []], decks=[[], []], turn=5, active=0,
            done=False, winner=-1,
            amulet_entities=[[], []], emblems=[[], []])
        replay = {"player_names": ["皇家", "夢魘"], "steps": [],
                  "initial": sr.snapshot_env(env)}
        view = sr.replay_board_view(replay, -1)
        hand = view["bottom"]["hand"][0]
        self.assertEqual(hand["type_label"], "法術")
        self.assertEqual(hand["stats_text"], "")
        self.assertEqual(view["bottom"]["board"], [])


if __name__ == "__main__":
    unittest.main()
