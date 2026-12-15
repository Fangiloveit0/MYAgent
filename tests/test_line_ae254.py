# -*- coding: utf-8 -*-
"""線AE254：變身/複製稽核——護符變身、變身為牌堆複本。

官方依據：WB 術語表「変身する」不繼承受傷/效果/攻擊狀態
（Step211 定版）；變身非破壞/消失，謝幕曲不發動
（shadowverse.gg Glossary: Transform / Last Words）。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=254)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 7; e.cur_pp = [10, 10]
    e.max_pp = [10, 10]; e.hp = [20, 20]
    return e


def _card(name, atk=2, hp=5, kw=(), branches=(), cost=2,
          typ="follower"):
    return {"name": name, "type": typ, "cost": cost, "atk": atk,
            "hp": hp, "keywords": list(kw),
            "effects_v2": {"branches": list(branches),
                           "keywords": list(kw),
                           "target_mode": "none"}}


def _src(actions):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": actions}], "keywords": [],
                "target_mode": "none"}}


class TestAE254(unittest.TestCase):
    def test_transform_amulet_entity(self):
        e = _env()
        amu = _card("神域的物證", atk=0, hp=0, cost=1, typ="amulet",
                    branches=[{
                        "trigger": "last_words",
                        "condition_type": "none",
                        "actions": [{"action_type": "dmg_face",
                                     "value": 5,
                                     "target": "opp_leader"}]}])
        amu["tribes"] = [21]
        e._enter_amulet_entity(1, amu)
        self.assertEqual(e.evidence_count[1], 1)
        e.execute_compiled_branches(_src([{
            "action_type": "transform_follower",
            "target": "chosen_any_card", "value": 3, "hp_value": 3,
            "keyword": "rush", "token_name": "伊萬里的小鬼"}]),
            trigger="fanfare", owner=0)
        self.assertEqual(e.amulet_entities[1], [])
        self.assertEqual(e.evidence_count[1], 0)
        self.assertEqual(len(e.boards[1]), 1)
        nf = e.boards[1][0]
        self.assertEqual((nf.name, nf.atk, nf.hp),
                         ("伊萬里的小鬼", 3, 3))
        self.assertTrue(nf.can_attack)       # 突進例外
        self.assertFalse(nf.can_face)
        self.assertEqual(e.hp[1], 20)        # 謝幕曲不發動

    def test_transform_into_deck_copy_all(self):
        e = _env()
        e.boards[0] = [Follower(_card("a"), summon_sick=False),
                       Follower(_card("b"), summon_sick=False)]
        deck_card = _card("牌堆從者", atk=6, hp=6, kw=["ward"],
                          cost=5)
        deck_card["cost_reduction"] = 3
        e.decks[0] = [deck_card, _card("法術", typ="spell")]
        e.execute_compiled_branches(_src([{
            "action_type": "transform_follower",
            "target": "all_my_followers", "value": 0,
            "source": "deck_copy"}]),
            trigger="fanfare", owner=0)
        self.assertEqual([f.name for f in e.boards[0]],
                         ["牌堆從者", "牌堆從者"])
        for f in e.boards[0]:
            self.assertEqual((f.atk, f.hp), (6, 6))
            self.assertTrue(f.ward)
            self.assertFalse(f.can_attack)   # 變身召喚失調
            self.assertTrue(f.entered_this_turn)
            self.assertNotIn("cost_reduction", f.card_data)
        self.assertEqual(len(e.decks[0]), 2)  # 複製不移除真卡
        # 兩複本 card_data 獨立
        e.boards[0][0].card_data["cost"] = 99
        self.assertEqual(e.boards[0][1].card_data["cost"], 5)

    def test_transform_into_deck_copy_empty_noop(self):
        e = _env()
        e.boards[0] = [Follower(_card("a"), summon_sick=False)]
        e.decks[0] = [_card("法術", typ="spell")]
        e.execute_compiled_branches(_src([{
            "action_type": "transform_follower",
            "target": "all_my_followers", "value": 0,
            "source": "deck_copy"}]),
            trigger="fanfare", owner=0)
        self.assertEqual(e.boards[0][0].name, "a")

    def test_compile_sentences(self):
        r = C("進化時 自己戰場上的從者全體分別變身為"
              "自己牌堆中隨機1張從者卡的複製。", "測試")
        self.assertFalse(r["needs_llm"])
        acts = [a for b in r["branches"] for a in b["actions"]]
        self.assertEqual(acts[0]["target"], "all_my_followers")
        self.assertEqual(acts[0]["source"], "deck_copy")
        r = C("入場曲 指定1張戰場上的卡片，"
              "使其變身為「伊萬里的小鬼」。", "測試")
        self.assertFalse(r["needs_llm"])
        acts = [a for b in r["branches"] for a in b["actions"]]
        self.assertEqual(acts[0]["target"], "chosen_any_card")
        self.assertEqual(acts[0]["token_name"], "伊萬里的小鬼")


if __name__ == "__main__":
    unittest.main()
