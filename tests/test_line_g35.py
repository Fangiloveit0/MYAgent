# -*- coding: utf-8 -*-
"""線G35 compile費用七輪：界詞變體、PP陣營、過濾全體雙計、裸N費。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import compile_effects_llm as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(text):
    r = C.compile_with_local_heuristic(text)
    return r, [a for b in r.get("branches", [])
               for a in b.get("actions", [])]


class TestG35(unittest.TestCase):
    def test_bound_words_tutor(self):
        # 原不少於/低於/高於/小於等於/大於等於/或更低/
        # 在A到B之間/A~B 檢索丟過濾誤抽全費用
        for text, key, val in (
                ("費用不少於3", "filter_cost_min", 3),
                ("費用低於3", "filter_cost_max", 2),
                ("費用高於3", "filter_cost_min", 4),
                ("費用小於等於3", "filter_cost_max", 3),
                ("費用大於等於3", "filter_cost_min", 3),
                ("費用3或更低", "filter_cost_max", 3),
                ("費用3或更高", "filter_cost_min", 3)):
            t = f"入場曲：從自己的牌組中將1張{text}的從者卡加入手牌。"
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(a[0]["action_type"], "tutor", t)
            self.assertEqual(a[0].get(key), val, t)
            self.assertEqual(a[0].get("filter_type"), "follower", t)
        for text in ("費用在2到4之間", "費用2~4", "費用2-4"):
            t = f"入場曲：從自己的牌組中將1張{text}的從者卡加入手牌。"
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual((a[0].get("filter_cost_min"),
                              a[0].get("filter_cost_max")), (2, 4), t)
        # 檢索形原誤抽全費用且不標 needs_llm
        r, a = acts("入場曲：檢索1張費用不少於3的從者卡。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0].get("filter_cost_min"), 3)

    def test_bound_words_target(self):
        # 原破壞指定整段無解析、牌組召喚丟過濾
        _, a = acts("入場曲：破壞1個費用不少於3的敵方從者。")
        self.assertEqual(a[0].get("filter_cost_min"), 3)
        _, a = acts("入場曲：破壞1個費用低於3的敵方從者。")
        self.assertEqual(a[0].get("filter_cost_max"), 2)
        _, a = acts("入場曲：從自己的牌組中召喚1個費用不少於3的從者。")
        self.assertEqual(a[0].get("filter_cost_min"), 3)

    def test_bare_n_fee(self):
        # 原裸N費檢索丟過濾、指定破壞/傷害整段無解析
        r, a = acts("入場曲：檢索1張3費的從者卡。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual((a[0].get("filter_cost"),
                          a[0].get("filter_type")), (3, "follower"))
        _, a = acts("入場曲：從自己的牌組中將1張3費以下的從者卡加入手牌。")
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        _, a = acts("入場曲：破壞1個3費的敵方從者。")
        self.assertEqual(a[0].get("filter_cost"), 3)
        _, a = acts("入場曲：給予1個3費的敵方從者2點傷害。")
        self.assertEqual(a[0].get("filter_cost"), 3)

    def test_pp_side_not_reversed(self):
        # 原敵方/雙方 PP side 遺失誤歸自己、不標 needs_llm
        for text, atype in (
                ("入場曲：敵方回復2點PP。", "restore_pp"),
                ("入場曲：敵方的PP最大值+1。", "ramp"),
                ("入場曲：敵方的PP回復至最大值。", "restore_pp"),
                ("入場曲：回復敵方1點PP。", "restore_pp"),
                ("入場曲：使敵方獲得1個PP最大值。", "ramp")):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((a[0]["action_type"], a[0].get("side")),
                             (atype, "opp"), text)
        for text in ("入場曲：雙方回復2點PP。",
                     "入場曲：雙方的PP最大值+1。"):
            _, a = acts(text)
            self.assertEqual(len(a), 2, text)
            self.assertEqual(a[1].get("side"), "opp", text)
        # 原無解析變體（同段抽牌時靜默遺失）
        for text in ("入場曲：抽1張牌，回復1個PP。",
                     "入場曲：抽1張牌，PP回復1。"):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[1]["action_type"], "restore_pp", text)
        # 裸PP減少語意不明明示 needs_llm，不靜默丟棄
        r, a = acts("入場曲：抽1張牌，PP減少1。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual([x["action_type"] for x in a], ["draw"])

    def test_filtered_all_not_double_counted(self):
        # 原過濾全體傷害=全體+指定雙計；破壞全體誤作指定
        _, a = acts("入場曲：給予費用3以下的敵方從者全體2點傷害。")
        self.assertEqual([(x["action_type"], x.get("target"))
                          for x in a],
                         [("dmg_all_opp", "all_opp_followers")])
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        _, a = acts("入場曲：給予攻擊力3以下的敵方從者全體2點傷害。")
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0].get("filter_atk_max"), 3)
        _, a = acts("入場曲：給予費用3以下的從者全體2點傷害。")
        self.assertEqual([(x.get("target"),
                           x.get("filter_cost_max")) for x in a],
                         [("all_followers", 3)])
        _, a = acts("入場曲：破壞費用3以下的敵方從者全體。")
        self.assertEqual(a[0].get("target"), "all_opp_followers")
        self.assertEqual(a[0].get("filter_cost_max"), 3)

    def test_sim_pp_side(self):
        # sim ramp/restore_pp side=opp 只動敵方
        env = SVHeadlessEnv([], [], seed=35)
        env.hands = [[], []]; env.boards = [[], []]
        env.active = 0; env.turn = 5
        env.cur_pp = [1, 1]; env.max_pp = [5, 5]
        src = {"name": "施放者", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "restore_pp", "value": 2,
                        "side": "opp"},
                       {"action_type": "ramp", "value": 1,
                        "side": "opp"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual((env.cur_pp, env.max_pp), ([1, 3], [5, 6]))


if __name__ == "__main__":
    unittest.main()
