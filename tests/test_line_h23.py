# -*- coding: utf-8 -*-
"""線H23：謝幕曲二輪（self 目標/授予判定/compile 句式）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")


class _BM:
    def __init__(self, **k):
        for kk, v in k.items():
            setattr(self, kk, v)


_p.BaseModel = _BM
_p.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def acts(t):
    r = C(t)
    return r, [(b.get("trigger"), a["action_type"], a.get("target"))
               for b in r["branches"] for a in b["actions"]]


def env0():
    e = SVHeadlessEnv([], [], seed=23)
    e.boards = [[], []]
    e.hands = [[], []]
    e.decks = [[{"name": "d%d" % i, "type": "spell", "cost": 1}
                for i in range(10)],
               [{"name": "e%d" % i, "type": "spell", "cost": 1}
                for i in range(10)]]
    e.hp = [20, 20]
    e.active = 0
    return e


def lw_card(name, action, atk=2, hp=2):
    return {"name": name, "type": "follower", "cost": 3, "atk": atk,
            "hp": hp, "keywords": [], "effects_v2": {"branches": [
                {"trigger": "last_words", "actions": [action]}]}}


class TestH23(unittest.TestCase):
    def test_compile_trigger_markers(self):
        # 此護符/此卡被破壞=自身謝幕曲（原 unsupported）；
        # 我方從者/護符被破壞監視（原 unsupported）
        for t, trig in (
                ("此護符被破壞時，抽1張牌。", "last_words"),
                ("這張護符被破壞時，抽1張牌。", "last_words"),
                ("此卡被破壞時，抽1張牌。", "last_words"),
                ("我方從者被破壞時，抽1張牌。",
                 "ally_follower_destroyed"),
                ("我方從者卡被破壞時，抽1張牌。",
                 "ally_follower_destroyed"),
                ("我方護符被破壞時，抽1張牌。",
                 "ally_amulet_destroyed"),
                ("我方護符卡被破壞時，抽1張牌。",
                 "ally_amulet_destroyed")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(a[0][0], trig, t)
        # 無主體維持 unsupported 安全抑制
        r, a = acts("護符被破壞時，抽1張牌。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(a[0][0], "unsupported")

    def test_compile_heal_and_copy_phrasing(self):
        # 回復自己主戰者N點原漏解析，同段抽牌時靜默遺失
        r, a = acts("謝幕曲 抽1張牌，回復自己主戰者2點生命。")
        self.assertFalse(r["needs_llm"])
        self.assertIn(("last_words", "heal", "my_leader"), a)
        self.assertIn(("last_words", "draw", None), a)
        # 召喚N張與此卡相同能力的複製（張/此卡原漏解析）
        for t in ("謝幕曲 召喚1張與此從者相同能力的複製。",
                  "謝幕曲 召喚1張與此卡相同能力的複製。",
                  "謝幕曲 召喚1個與此從者相同能力的複製。"):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertIn(("last_words", "copy_follower", "self"), a)

    def test_sim_last_words_copy_self(self):
        # 謝幕曲複製自身原落空（eligible hp<=0 擋 self）
        e = env0()
        a = Follower(lw_card("亡靈", {"action_type": "copy_follower",
                                      "value": 1, "target": "self"}))
        e.boards[0] = [a]
        a.hp = 0
        e._cleanup_dead_followers(0)
        self.assertEqual(len(e.boards[0]), 1)
        clone = e.boards[0][0]
        self.assertEqual((clone.atk, clone.hp), (2, 2))
        # 複製體帶謝幕曲，再死再複製
        clone.hp = 0
        e._cleanup_dead_followers(0)
        self.assertEqual(len(e.boards[0]), 1)

    def test_sim_last_words_bounce_and_copy_to_hand_self(self):
        e = env0()
        a = Follower(lw_card("不死鳥",
                             {"action_type": "bounce_follower",
                              "target": "self"}))
        e.boards[0] = [a]
        a.hp = 0
        e._cleanup_dead_followers(0)
        self.assertEqual([c["name"] for c in e.hands[0]], ["不死鳥"])
        self.assertEqual(e.graveyard[0], 1)  # 破壞登記不回滾
        e = env0()
        a = Follower(lw_card("亡靈", {"action_type": "copy_to_hand",
                                      "value": 1, "target": "self"}))
        e.boards[0] = [a]
        a.hp = 0
        e._cleanup_dead_followers(0)
        self.assertEqual([c["name"] for c in e.hands[0]], ["亡靈"])

    def test_sim_granted_last_words_filter_and_metric(self):
        # 授予謝幕曲計入 filter/metric；沉默者不計
        e = env0()
        a = Follower({"name": "A", "type": "follower", "cost": 2,
                      "atk": 5, "hp": 5, "keywords": []})
        a.granted_branches = [{"trigger": "last_words", "actions": [
            {"action_type": "draw", "value": 1}]}]
        b = Follower({"name": "B", "type": "follower", "cost": 2,
                      "atk": 1, "hp": 1, "keywords": [],
                      "effects_v2": {"branches": [
                          {"trigger": "last_words", "actions": [
                              {"action_type": "draw", "value": 1}]}]}})
        e.boards[0] = [a, b]
        self.assertEqual(
            e._metric("my_last_words_board_count", 0), 2)
        e.boards[0] = []
        e.boards[1] = [a, b]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "fanfare", "actions": [
                        {"action_type": "destroy_follower",
                         "target": "chosen_opp_follower",
                         "filter_keyword": "last_words"}]}]}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        # 授予者合格且身材較大被選中破壞，謝幕曲抽牌
        self.assertEqual([f.card_data["name"] for f in e.boards[1]],
                         ["B"])
        self.assertEqual(len(e.hands[1]), 1)
        # 沉默的印刷謝幕曲者不合格
        e = env0()
        a = Follower({"name": "A", "type": "follower", "cost": 2,
                      "atk": 5, "hp": 5, "keywords": [],
                      "effects_v2": {"branches": [
                          {"trigger": "last_words", "actions": [
                              {"action_type": "draw", "value": 1}]}]}})
        a.silenced = True
        e.boards[1] = [a]
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(e.boards[1]), 1)


if __name__ == "__main__":
    unittest.main()
