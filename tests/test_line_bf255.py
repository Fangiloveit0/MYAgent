# -*- coding: utf-8 -*-
"""線BF255：+X/+Y 雙變量與費用-X compile/sim 承載。

原缺漏：+X/+Y、+0/+Y、攻擊力+X生命值+Y、費用-X/-Y
整段靜默遺失且不標 needs_llm（僅自身 +X/+X 等三式有解析）。
sim 通用 val/sec 已支援 value_source/secondary_source。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _acts(text):
    acts, nl = _extract_actions(text)
    return acts, nl


class TestDualVarCompile(unittest.TestCase):
    def test_self_xy(self):
        acts, nl = _acts(
            "使這張卡片獲得+X/+Y。X為自己的手牌張數，Y為連擊數。")
        self.assertFalse(nl)
        a = acts[0]
        self.assertEqual(
            (a["action_type"], a["target"], a["value_source"],
             a["secondary_source"]),
            ("buff_self", "self", "my_hand_count", "combo_count"))

    def test_chosen_and_all_and_negative(self):
        acts, _ = _acts(
            "使自己的1個從者獲得+X/+Y。X為連擊數，Y為自己的墓地數量。")
        self.assertEqual((acts[0]["action_type"], acts[0]["target"]),
                         ("buff_follower", "chosen_my_follower"))
        acts, _ = _acts(
            "使自己的所有從者獲得+X/+Y。X為連擊數，Y為連携數。")
        self.assertEqual((acts[0]["action_type"], acts[0]["target"]),
                         ("buff_all_ally", "all_my_followers"))
        acts, _ = _acts(
            "使敵方的1個從者獲得-X/-Y。X為連擊數，Y為連携數。")
        self.assertEqual(
            (acts[0]["target"], acts[0]["value"],
             acts[0]["secondary_value"]),
            ("chosen_opp_follower", -1, -1))

    def test_y_only_and_axis_words(self):
        acts, nl = _acts("使這張卡片獲得+0/+Y。Y為連擊數。")
        self.assertFalse(nl)
        self.assertEqual(acts[0]["secondary_source"], "combo_count")
        acts, _ = _acts(
            "使自己的1個從者攻擊力+X、生命值+Y。X為連擊數，Y為連携數。")
        self.assertEqual(
            (acts[0]["value_source"], acts[0]["secondary_source"]),
            ("combo_count", "rally_count"))

    def test_cost_minus_x(self):
        acts, nl = _acts("使自己的1張手牌費用-X。X為連擊數。")
        self.assertFalse(nl)
        self.assertEqual(
            (acts[0]["action_type"], acts[0]["secondary_value"],
             acts[0]["value_source"]),
            ("cost_reduce_hand", 1, "combo_count"))
        acts, _ = _acts("使自己的所有手牌費用-X。X為連擊數。")
        self.assertEqual(acts[0]["secondary_value"], 0)
        acts, _ = _acts("使這張卡片的費用-X。X為連擊數。")
        self.assertEqual(acts[0]["action_type"], "cost_reduce_self")

    def test_undefined_not_silent(self):
        _, nl = _acts("使這張卡片獲得+X/+Y。")
        self.assertTrue(nl)


class TestDualVarSim(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=3)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[], []]; env.active = 0
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        env.hp = [20, 20]
        return env

    def test_sim_dual_buff_and_cost(self):
        env = self._env()
        env.combo_count = [2, 0]
        env.rally_count = [3, 0]
        card = {"name": "測試", "type": "follower", "cost": 5,
                "atk": 1, "hp": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "actions": [
                        {"action_type": "buff_self", "value": 1,
                         "secondary_value": 1, "target": "self",
                         "value_source": "combo_count",
                         "secondary_source": "rally_count"},
                        {"action_type": "cost_reduce_hand",
                         "value": 1, "secondary_value": 1,
                         "value_source": "combo_count"}]}]}}
        env.hands[0] = [card,
                        {"name": "手牌", "type": "spell", "cost": 4,
                         "effects_v2": {"branches": []}}]
        self.assertTrue(env.step(0))
        f = env.boards[0][0]
        self.assertEqual((f.atk, f.hp), (4, 5))  # combo含本卡3、連携含進場4
        self.assertEqual(env._effective_cost(env.hands[0][0]), 1)  # 4-3


if __name__ == "__main__":
    unittest.main()
