# -*- coding: utf-8 -*-
"""線AN254：手牌觸發/捨棄稽核。

指定/選擇棄牌句式（官方「指定1張自己手牌中的卡片。將其
捨棄。」型）原 compile 靜默漏解析、收益免費且不標
needs_llm；補齊後 discard_hand 承載（指定棄僅己手，sim
啟發式選牌近似玩家指定，Step161）。sim 捨棄時效果
（discarded）與敵方被迫捨棄觸發一併鎖定。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _discards(text):
    r = C(text, "測試", "follower")
    return [a for b in r.get("branches", [])
            for a in b.get("actions", [])
            if a.get("action_type") == "discard_hand"], r


class TestChosenDiscardCompile(unittest.TestCase):
    def test_official_chosen_phrasing(self):
        acts, _ = _discards(
            "入場曲：指定1張自己手牌中的卡片。將其捨棄。抽1張牌。")
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0]["value"], 1)
        self.assertFalse(acts[0].get("random_choice"))

    def test_chosen_variants(self):
        for text, val in (
                ("入場曲 指定自己手牌1張捨棄，抽1張牌。", 1),
                ("入場曲 指定捨棄手牌2張，抽1張牌。", 2),
                ("入場曲 選擇1張自己的手牌捨棄，抽1張牌。", 1),
                ("入場曲 選擇自己的1張手牌，將其捨棄，抽1張牌。", 1)):
            acts, _ = _discards(text)
            self.assertEqual([a["value"] for a in acts], [val], text)

    def test_chosen_typed_filter(self):
        acts, _ = _discards(
            "入場曲 指定1張手牌中的法術卡捨棄，抽1張牌。")
        self.assertEqual(acts[0].get("filter_type"), "spell")
        acts, _ = _discards(
            "入場曲 指定1張自己手牌中的從者卡。將其捨棄。抽1張牌。")
        self.assertEqual(acts[0].get("filter_type"), "follower")

    def test_random_and_opp_unchanged(self):
        acts, _ = _discards("入場曲 使敵方隨機捨棄1張手牌。")
        self.assertEqual(acts[0].get("target"), "opp_leader")
        self.assertTrue(acts[0].get("random_choice"))


class TestDiscardedTriggerSim(unittest.TestCase):
    def _env(self):
        e = SVHeadlessEnv([], [], seed=9)
        e.hands = [[], []]; e.boards = [[], []]
        e.decks = [[], []]; e.hp = [20, 20]
        return e

    def test_opp_forced_discard_fires_discarded(self):
        e = self._env()
        e.hands[1] = [{"name": "天刀的深淵", "type": "spell",
                       "cost": 2, "effects_v2": {"branches": [{
                           "trigger": "discarded", "actions": [
                               {"action_type": "dmg_face",
                                "target": "opp_leader", "value": 1},
                               {"action_type": "heal",
                                "target": "my_leader", "value": 1}]}]}}]
        e.hp = [20, 15]
        e.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "discard_hand", "value": 1,
                    "target": "opp_leader",
                    "random_choice": True}]}]}},
            trigger="fanfare", owner=0)
        self.assertEqual(e.hands[1], [])
        # 捨棄者為玩家2：敵主戰（玩家1）-1、己主戰 +1
        self.assertEqual(e.hp, [19, 16])
        self.assertEqual(e.last_discarded_count, [0, 1])


if __name__ == "__main__":
    unittest.main()
