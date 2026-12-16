# -*- coding: utf-8 -*-
"""線KA255：回放文字裁切（Nai截圖）。

根因：QDialog blanket QLabel 18px 覆寫卡片 12/13px 字級，
固定列高下垂直裁切；信仰短名截斷完整顯示名後 UI 再補
信仰值造成重複。鎖定：無 blanket 覆寫、列高容兩行、
信仰標籤不重複且長度有上限、總高進 1260x882。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import sandbox_replay as sr  # noqa: E402
import control_panel as cp  # noqa: E402


class TestReplayClipping(unittest.TestCase):
    def test_no_dialog_blanket_font_override(self):
        self.assertNotIn("QDialog#replayDialog QLabel {", cp.LIGHT_THEME_QSS)
        self.assertIn("QLabel#replayPosition", cp.LIGHT_THEME_QSS)
        # 卡片字級維持 12/13px
        self.assertIn("QLabel#handCard { color:#1c1c1e; font-size:12px",
                      cp.LIGHT_THEME_QSS)
        self.assertIn("QLabel#emblemCard { color:#1c1c1e; font-size:13px",
                      cp.LIGHT_THEME_QSS)

    def test_row_heights_fit_two_lines_and_budget(self):
        h = cp.REPLAY_BOARD_ROW_HEIGHTS
        # 13px 字行距約18px，兩行+padding12=48；hand/board
        # 另容卡名折行+體質行三行（3*16+8=56）
        self.assertGreaterEqual(h["hand"], 56)
        self.assertGreaterEqual(h["board"], 56)
        self.assertGreaterEqual(h["emblem"], 40)
        self.assertGreaterEqual(h["delta"], 40)
        board = (h["title"] + h["action"] + h["banner"]
                 + 2 * h["delta"]
                 + 2 * (h["leader"] + h["hand"] + h["board"]
                        + h["emblem"]) + h["center"])
        # 線MJ255：真實總高（列+間隔+邊距）不超過修復前722
        self.assertLessEqual(
            board + cp.REPLAY_BOARD_ROW_SPACING * 14
            + cp.REPLAY_BOARD_VERTICAL_MARGINS, 722)
        self.assertEqual(cp.REPLAY_DIALOG_FIXED_SIZE, (1260, 882))

    def test_faith_short_name_no_duplicate(self):
        snap = {"players": [
            {"hand": [], "board": [], "amulets": [], "emblems": [
                {"name": "信仰：古老天劍‧伊朵梅塔",
                 "is_faith": True, "faith_value": 0,
                 "countdown": None}]},
            {"hand": [], "board": [], "amulets": [], "emblems": []}],
            "active": 0}
        replay = {"player_names": ["A", "B"],
                  "steps": [{"snapshot": snap, "action": 158,
                             "player": 0}]}
        view = sr.replay_board_view(replay, 0)
        faith = [e for e in view["bottom"]["emblems"]
                 + view["top"]["emblems"] if e.get("is_faith")][0]
        self.assertLessEqual(len(faith["short_name"]), 18)
        self.assertNotIn("…", faith["short_name"])
        text = cp.ControlPanel._emblem_text(faith)
        self.assertEqual(text.count("信仰值"), 1, text)
        self.assertNotIn("…", text)
        self.assertIn("古老天劍", text)

    def test_emblem_text_dedupes_old_truncated(self):
        # 舊快照截斷殘段不得再疊加
        text = cp.ControlPanel._emblem_text(
            {"name": "信仰：古老天劍‧伊朵梅塔",
             "short_name": "信仰：古老天劍‧伊朵梅塔（信仰…",
             "is_faith": True, "faith_value": 5,
             "countdown": None})
        self.assertEqual(text, "信仰：古老天劍‧伊朵梅塔（信仰值 5）")

    def test_longest_labels_bounded(self):
        # 最長手牌/護符標籤長度有上限（short_name 截斷）
        snap = {"players": [
            {"hand": [{"name": "金銀絢爛‧璐米歐兒＆雅爾貞特",
                       "cost": 5, "type": 1, "atk": 4, "hp": 4}],
             "board": [],
             "amulets": [{"name": "神域的物證", "evidence": 2,
                          "countdown": None}],
             "emblems": []},
            {"hand": [], "board": [], "amulets": [], "emblems": []}],
            "active": 0}
        replay = {"player_names": ["A", "B"],
                  "steps": [{"snapshot": snap, "action": 158,
                             "player": 0}]}
        view = sr.replay_board_view(replay, 0)
        hand = (view["bottom"]["hand"] + view["top"]["hand"])[0]
        self.assertLessEqual(len(hand["short_name"]), 9)
        amulet = (view["bottom"]["amulets"]
                  + view["top"]["amulets"])[0]
        text = "護符：" + cp.ControlPanel._amulet_text(amulet)
        self.assertIn("證據 2", text)
        self.assertLessEqual(len(text), 16)


if __name__ == "__main__":
    unittest.main()
