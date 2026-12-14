# -*- coding: utf-8 -*-
"""線A29：compile 檢索三輪稽核。"""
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


class TestA29(unittest.TestCase):
    def test_multiple_tutors_kept(self):
        _, a = _acts("入場曲 檢索1張從者卡，檢索1張法術卡。")
        self.assertEqual([(x["action_type"], x.get("filter_type")) for x in a],
                         [("tutor", "follower"), ("tutor", "spell")])
        _, a = _acts("入場曲 抽出1張從者卡，抽出1張法術卡。")
        self.assertEqual([x.get("filter_type") for x in a], ["follower", "spell"])
        self.assertTrue(all(x.get("counts_as_draw") for x in a))
        _, a = _acts("入場曲 抽取1張卡片。")
        self.assertEqual([x["action_type"] for x in a], ["draw"])

    def test_tutor_beneficiary(self):
        _, a = _acts("入場曲 使敵方檢索1張從者卡。")
        self.assertEqual(a[0].get("target"), "opp_leader")
        _, a = _acts("入場曲 雙方各檢索1張從者卡。")
        self.assertEqual(a[0].get("target"), "both_players")

        def run(target):
            e = SVHeadlessEnv([], [], seed=29)
            e.hands = [[], []]
            e.decks = [[{"name": "m", "type": "follower", "cost": 1}],
                       [{"name": "o", "type": "follower", "cost": 1}]]
            e.boards = [[], []]; e.active = 0
            e.execute_compiled_branches(
                {"name": "x", "effects_v2": {"branches": [
                    {"trigger": "fanfare", "actions": [
                        {"action_type": "tutor", "value": 1,
                         "filter_type": "follower", "target": target}]}]}},
                trigger="fanfare", owner=0)
            return ([c["name"] for c in e.hands[0]],
                    [c["name"] for c in e.hands[1]])
        self.assertEqual(run("opp_leader"), ([], ["o"]))
        self.assertEqual(run("both_players"), (["m"], ["o"]))
        self.assertEqual(run(""), (["m"], []))

    def test_named_tutor_not_generated(self):
        for text in ("入場曲 檢索1張「妖精」。",
                     "入場曲 從牌組中將1張「妖精」加入手牌。",
                     "入場曲 將1張「妖精」從牌組加入手牌。"):
            r, a = _acts(text)
            self.assertEqual([(x["action_type"], x.get("filter_name"),
                               x.get("source")) for x in a],
                             [("tutor", "妖精", "deck")], text)
            self.assertFalse(r["needs_llm"], text)

    def test_qualifiers_trait_fusion_last_words(self):
        _, a = _acts("入場曲 檢索1張具有「士兵」特徵的從者卡。")
        self.assertEqual((a[0].get("filter_trait"), a[0].get("filter_type")),
                         ("士兵", "follower"))
        _, a = _acts("入場曲 檢索1張具有【融合】的卡片。")
        self.assertTrue(a[0].get("filter_fusion"))
        for text in ("入場曲 檢索1張具有謝幕曲的從者卡。",
                     "入場曲 檢索1張擁有【謝幕曲】的從者卡。"):
            r, a = _acts(text)
            self.assertEqual(r["branches"][0]["trigger"], "fanfare")
            self.assertEqual((a[0].get("filter_keyword"),
                              a[0].get("filter_type")),
                             ("last_words", "follower"), text)
            self.assertFalse(r["needs_llm"], text)
        r, _ = _acts("謝幕曲 抽1張牌。")
        self.assertEqual(r["branches"][0]["trigger"], "last_words")

    def test_deck_to_hand_qualifiers(self):
        for text in ("入場曲 從自己的牌組中隨機將2張不同名稱的從者卡加入手牌。",
                     "入場曲 將隨機2張不同名稱的從者卡從牌組加入手牌。"):
            r, a = _acts(text)
            self.assertEqual([(x["action_type"], x.get("value"),
                               x.get("filter_type"), x.get("distinct_name"))
                              for x in a],
                             [("tutor", 2, "follower", True)], text)
            self.assertFalse(r["needs_llm"], text)

    def test_unmodeled_marked_needs_llm(self):
        for text in ("入場曲 檢索1張與此卡相同名稱的卡片。",
                     "入場曲 檢索1張從者或法術卡。",
                     "入場曲 檢索1張非從者卡。",
                     "入場曲 從敵方牌組中檢索1張從者卡。"):
            r, a = _acts(text)
            self.assertEqual([x["action_type"] for x in a], ["tutor"], text)
            self.assertTrue(r["needs_llm"], text)

    def test_sim_stat_filter(self):
        e = SVHeadlessEnv([], [], seed=29)
        e.hands = [[], []]
        e.decks = [[{"name": "small", "type": "follower", "cost": 1,
                     "atk": 1, "hp": 1},
                    {"name": "big", "type": "follower", "cost": 1,
                     "atk": 5, "hp": 5}], []]
        e.boards = [[], []]; e.active = 0
        e.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [
                {"trigger": "fanfare", "actions": [
                    {"action_type": "tutor", "value": 1,
                     "filter_type": "follower", "filter_atk_min": 3}]}]}},
            trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in e.hands[0]], ["big"])


if __name__ == "__main__":
    unittest.main()
