# -*- coding: utf-8 -*-
"""線A36 compile 費用/觸發邊界稽核。

- 費用變為N倍/一半原誤作 set_cost_hand=N/1 靜默執行。
- 回復自己/敵方/雙方N點PP、自己的PP+N 原無解析；
  使敵方回復N點PP 原誤歸自己（side 遺失靜默反轉）。
- 攻擊主戰者時/攻擊從者時原只剩 strike，攻擊對象限定
  遺失（打從者亦觸發打臉效果）。
- 友方從者進化/超進化/攻擊時原誤歸自身 evolve/
  super_evolve/strike 執行（僅標 needs_llm）。
- 手牌費用最低原無承載只標 needs_llm（limit 固定取
  最高）；新增 pick_lowest_cost 承載並實跑 sim。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(t, kind=None):
    return [a for b in C(t)["branches"] for a in b["actions"]
            if kind is None or a["action_type"] == kind]


class TestA36(unittest.TestCase):
    def test_cost_multiplier_not_set_cost(self):
        for t in ("入場曲 使自己手牌中所有卡片的費用變為2倍。",
                  "入場曲 使敵方手牌中所有卡片的費用變為2倍。",
                  "入場曲 使自己手牌中所有卡片的費用變為一半。",
                  "入場曲 將自己手牌中1張卡片的費用變為2倍。"):
            r = C(t)
            self.assertTrue(r["needs_llm"], t)
            self.assertEqual(acts(t, "set_cost_hand"), [], t)
        # 一般變為N不受影響
        self.assertEqual(
            [(a["value"]) for a in acts(
                "入場曲 使自己手牌中所有卡片的費用變為1。",
                "set_cost_hand")], [1])

    def test_restore_pp_subjects(self):
        cases = [
            ("入場曲 回復自己2點PP。", [(2, "")]),
            ("入場曲 回復敵方2點PP。", [(2, "opp")]),
            ("入場曲 回復雙方2點PP。", [(2, ""), (2, "opp")]),
            ("入場曲 使敵方回復2點PP。", [(2, "opp")]),
            ("入場曲 使自己回復2點PP。", [(2, "")]),
            ("入場曲 自己的PP+2。", [(2, "")]),
            ("入場曲 敵方的PP+1。", [(1, "opp")]),
            ("入場曲 回復2點PP。", [(2, "")]),
        ]
        for t, exp in cases:
            r = C(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(
                [(a["value"], a.get("side", ""))
                 for a in acts(t, "restore_pp")], exp, t)

    def test_strike_target_condition(self):
        for t, cond in (
                ("此從者攻擊主戰者時，抽1張卡片。",
                 "strike_vs_leader"),
                ("此從者攻擊敵方主戰者時，抽1張卡片。",
                 "strike_vs_leader"),
                ("此從者攻擊從者時，抽1張卡片。",
                 "strike_vs_follower"),
                ("此從者攻擊敵方從者時，抽1張卡片。",
                 "strike_vs_follower")):
            r = C(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(
                [(b["trigger"], b["condition_type"])
                 for b in r["branches"]], [("strike", cond)], t)
        # 裸攻擊時不加條件
        r = C("此從者攻擊時，抽1張卡片。")
        self.assertEqual(r["branches"][0]["condition_type"], "none")

    def test_ally_subject_triggers(self):
        for t, trig in (
                ("友方從者進化時，抽1張卡片。", "ally_evolved"),
                ("友方從者超進化時，抽1張卡片。",
                 "ally_super_evolved"),
                ("友方其他從者進化時，抽1張卡片。", "ally_evolved"),
                ("友方從者攻擊時，抽1張卡片。", "ally_attack"),
                ("友方其他從者攻擊時，抽1張卡片。", "ally_attack")):
            r = C(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(r["branches"][0]["trigger"], trig, t)
        r = C("友方其他從者進化時，抽1張卡片。")
        self.assertTrue(r["branches"][0].get("event_other"))

    def test_lowest_hand_cost(self):
        for t, kind in (
                ("入場曲 使自己手牌中費用最低的卡片費用-1。",
                 "cost_reduce_hand"),
                ("入場曲 使自己手牌中費用最低的法術卡費用-1。",
                 "cost_reduce_hand"),
                ("入場曲 將自己手牌中費用最低的卡片費用變為0。",
                 "set_cost_hand"),
                ("入場曲 使敵方手牌中費用最低的卡片費用+1。",
                 "cost_increase_hand")):
            r = C(t)
            self.assertFalse(r["needs_llm"], t)
            a = acts(t, kind)
            self.assertEqual(len(a), 1, t)
            self.assertTrue(a[0].get("pick_lowest_cost"), t)
            self.assertEqual(a[0].get("secondary_value"), 1, t)
        # sim：只減最低費用者，不減最高
        env = SVHeadlessEnv([], [], seed=36)
        env.hands = [[{"name": "便宜", "type": "follower", "cost": 2,
                       "atk": 2, "hp": 2, "keywords": []},
                      {"name": "貴卡", "type": "follower", "cost": 8,
                       "atk": 8, "hp": 8, "keywords": []}],
                     []]
        env.boards = [[], []]; env.active = 0
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
        src = {"name": "施放者", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "cost_reduce_hand", "value": 1,
                       "secondary_value": 1,
                       "pick_lowest_cost": True}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        costs = {c["name"]: env._effective_cost(c)
                 for c in env.hands[0]}
        self.assertEqual(costs, {"便宜": 1, "貴卡": 8})


if __name__ == "__main__":
    unittest.main()
