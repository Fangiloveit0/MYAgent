# -*- coding: utf-8 -*-
"""線A35：compile 抽牌句式五輪稽核。

抽N張「X」原 draw+tutor 雙計（抽兩倍）；將「X」加入手牌
（無張數）原無動作；墓地回手卡片/從者卡原生成佔位+回收
雙計；皇家護衛殘字誤作特徵；攻防最高/最低、同名、進化
原誤作特徵或靜默丟棄；倒數護符誤作特徵；具有【策動】
filter 遺失；抽N張卡片M次/該卡片費用-N 原靜默遺失。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _acts(text):
    r = C(text)
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestA35(unittest.TestCase):
    def test_named_draw_not_double_counted(self):
        for text, tgt in (("入場曲 抽1張「妖精」。", None),
                          ("入場曲 抽2張「妖精」。", None),
                          ("入場曲 雙方各抽1張「妖精」。", "both_players"),
                          ("入場曲 使敵方抽1張「妖精」。", "opp_leader")):
            r, a = _acts(text)
            self.assertEqual(len(a), 1, text)
            self.assertEqual((a[0]["action_type"], a[0].get("filter_name"),
                              a[0].get("target")),
                             ("tutor", "妖精", tgt), text)
            self.assertFalse(r["needs_llm"], text)
        _, a = _acts("入場曲 檢索1張「妖精」，抽1張卡片。")
        self.assertEqual(sorted(x["action_type"] for x in a),
                         ["draw", "tutor"])

    def test_add_named_no_count_and_graveyard(self):
        r, a = _acts("入場曲 將「妖精」加入手牌。")
        self.assertEqual([(x["action_type"], x["value"],
                           x.get("token_name")) for x in a],
                         [("add_to_hand", 1, "妖精")])
        self.assertFalse(r["needs_llm"])
        for text, ftype in (
                ("入場曲 從墓地將1張卡片加入手牌。", ""),
                ("入場曲 從自己的墓地將1張從者卡加入手牌。", "follower"),
                ("入場曲 從墓地將1張法術卡加入手牌。", "spell"),
                ("入場曲 從墓地將1張護符卡加入手牌。", "amulet")):
            r, a = _acts(text)
            self.assertEqual(len(a), 1, text)
            self.assertEqual((a[0]["action_type"], a[0].get("source"),
                              a[0].get("filter_type") or ""),
                             ("add_to_hand", "graveyard", ftype), text)
            self.assertFalse(r["needs_llm"], text)

    def test_class_name_and_unmodeled_qualifiers(self):
        for text in ("入場曲 抽1張皇家護衛卡。",
                     "入場曲 抽1張皇家護衛從者卡。"):
            r, a = _acts(text)
            self.assertEqual(a[0].get("filter_class_id"), 2, text)
            self.assertFalse(a[0].get("filter_trait"), text)
            self.assertFalse(r["needs_llm"], text)
        for text in ("入場曲 抽1張攻擊力最高的從者卡。",
                     "入場曲 檢索1張攻擊力最高的從者卡。",
                     "入場曲 抽1張生命值最低的從者卡。",
                     "入場曲 抽2張同名卡片。",
                     "入場曲 抽1張與自己手牌同名的卡片。",
                     "入場曲 檢索1張同名的卡片。",
                     "入場曲 抽1張進化從者卡。",
                     "入場曲 抽1張已進化的從者卡。"):
            r, a = _acts(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual(len(a), 1, text)
            self.assertFalse(a[0].get("filter_trait"), text)

    def test_countdown_and_act_filter(self):
        for text in ("入場曲 抽1張倒數護符卡。",
                     "入場曲 檢索1張倒數護符卡。"):
            r, a = _acts(text)
            self.assertEqual(a[0].get("filter_type"),
                             "countdown_amulet", text)
            self.assertFalse(a[0].get("filter_trait"), text)
            self.assertFalse(r["needs_llm"], text)
        r, a = _acts("入場曲 抽1張具有【策動】的護符卡。")
        self.assertEqual(a[0].get("filter_keyword"), "act")
        self.assertFalse(r["needs_llm"])
        ok = SVHeadlessEnv._card_filter_ok
        cd = {"filter_type": "countdown_amulet"}
        self.assertTrue(ok(cd, {"type": 3, "name": "x"}))
        self.assertTrue(ok(cd, {"type": "amulet", "countdown": 2}))
        self.assertFalse(ok(cd, {"type": 2, "name": "x"}))
        act = {"filter_keyword": "act"}
        self.assertTrue(ok(act, {"effects_v2": {"branches": [
            {"trigger": "act", "actions": []}]}}))
        self.assertFalse(ok(act, {"effects_v2": {"branches": [
            {"trigger": "fanfare", "actions": []}]}}))

    def test_repeat_and_drawn_cost_marked(self):
        for text in ("入場曲 抽1張卡片2次。",
                     "入場曲 重複抽1張卡片2次。",
                     "入場曲 抽1張卡片並使該卡片費用-1。",
                     "入場曲 抽1張卡片並使抽到的卡片費用-1。"):
            r, a = _acts(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual([x["action_type"] for x in a],
                             ["draw"], text)
        r, _ = _acts("入場曲 抽1張卡片。")
        self.assertFalse(r["needs_llm"])


if __name__ == "__main__":
    unittest.main()
