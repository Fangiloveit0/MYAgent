# -*- coding: utf-8 -*-
"""線G36 compile破壞八輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions, _target_mode_of  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def dest(seg):
    acts, nl = _extract_actions(seg)
    return ([(a["action_type"], a.get("target"), a.get("target_count"))
             for a in acts if "destroy" in a["action_type"]], nl, acts)

class TestG36(unittest.TestCase):
    def test_postfix_count(self):
        # 後置數量原漏解析；護符後置 target_count 原遺失
        self.assertEqual(dest("破壞敵方從者1個")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(_target_mode_of("破壞敵方從者1個"), "opp_follower")
        self.assertEqual(dest("破壞敵方從者2個")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(dest("破壞自己的從者1個")[0],
            [("destroy_follower", "chosen_my_follower", None)])
        self.assertEqual(_target_mode_of("破壞自己的從者1個"), "my_follower")
        self.assertEqual(dest("破壞從者1個")[0],
            [("destroy_follower", "chosen_any_follower", None)])
        self.assertEqual(dest("隨機破壞敵方從者1個")[0],
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("隨機破壞敵方護符1個")[0],
            [("destroy_amulet", "random_opp_follower", None)])
        self.assertEqual(dest("破壞自己的護符2個")[0],
            [("destroy_amulet", "chosen_my_follower", 2)])
        self.assertEqual(dest("破壞護符2個")[0],
            [("destroy_amulet", "chosen_any_follower", 2)])
        self.assertEqual(dest("破壞敵方從者卡1張")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("消滅敵方從者1個")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        d, _, acts = dest("抽1張牌，破壞敵方從者1個")
        self.assertEqual(d, [("destroy_follower", "chosen_opp_follower", None)])
        self.assertTrue(any(a["action_type"] == "draw" for a in acts))
        # 後置卡片指定
        self.assertEqual(dest("破壞敵方卡片1張")[0],
            [("destroy_follower", "chosen_opp_card", None)])
        self.assertEqual(dest("破壞卡片1張")[0],
            [("destroy_follower", "chosen_any_card", None)])
        self.assertTrue(dest("隨機破壞敵方卡片1張")[1])

    def test_measure_words_and_zhang_de(self):
        for seg in ("破壞1隻敵方從者", "破壞1名敵方從者",
                    "破壞一名敵方從者", "破壞1位敵方從者",
                    "破壞1張敵方的從者卡"):
            self.assertEqual(dest(seg)[0],
                [("destroy_follower", "chosen_opp_follower", None)], seg)
            self.assertEqual(_target_mode_of(seg), "opp_follower", seg)
        self.assertEqual(dest("破壞2隻敵方從者")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(dest("破壞1張自己的從者卡")[0],
            [("destroy_follower", "chosen_my_follower", None)])
        self.assertEqual(_target_mode_of("破壞1張自己的從者卡"), "my_follower")
        self.assertEqual(dest("隨機破壞1張敵方的護符卡")[0],
            [("destroy_amulet", "random_opp_follower", None)])

    def test_fronted_all_and_ling_rang(self):
        self.assertEqual(dest("將敵方從者全體破壞")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("使敵方從者全體破壞")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("使自己的從者全體破壞")[0],
            [("destroy_follower", "all_my_followers", None)])
        self.assertEqual(dest("令敵方護符全體破壞")[0],
            [("destroy_amulet", "all_opp_followers", None)])
        self.assertEqual(dest("讓自己的護符全體破壞")[0],
            [("destroy_amulet", "all_my_followers", None)])
        self.assertEqual(dest("令1個敵方從者破壞")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(_target_mode_of("令1個敵方從者破壞"), "opp_follower")
        self.assertEqual(dest("讓1個敵方從者破壞")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("令2個敵方從者破壞")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(dest("破壞場上全部的從者")[0],
            [("destroy_follower", "all_followers", None)])
        self.assertEqual(dest("破壞敵方場上全部的從者")[0],
            [("destroy_follower", "all_opp_followers", None)])

    def test_other_variants(self):
        self.assertEqual(dest("破壞其他1個敵方從者")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞1個敵方的其他從者")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞2個其他敵方從者")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(dest("破壞2個敵方的其他從者")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        # 1個其他敵方原既有句式不雙計
        self.assertEqual(dest("破壞1個其他敵方從者")[0],
            [("destroy_opp_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞全部其他敵方從者")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞全部其他自己的從者")[0],
            [("destroy_follower", "all_other_my_followers", None)])
        # 隨機其他原誤作指定其他
        self.assertEqual(dest("隨機破壞其他1個從者")[0],
            [("destroy_follower", "random_other_any_follower", None)])
        self.assertEqual(dest("隨機破壞其他2個自己的從者")[0],
            [("destroy_follower", "random_other_my_follower", 2)])

    def test_stat_point_and_same_name_and_markers(self):
        d, _, acts = dest("破壞1個攻擊力3點以下的敵方從者")
        self.assertEqual(d, [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(acts[0].get("filter_atk_max"), 3)
        d, _, acts = dest("破壞1個生命值為3點的敵方從者")
        self.assertEqual(acts[0].get("filter_hp_min"), 3)
        self.assertEqual(acts[0].get("filter_hp_max"), 3)
        d, _, acts = dest("破壞攻擊力3點以下的全部敵方從者")
        self.assertEqual(d, [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(acts[0].get("filter_atk_max"), 3)
        # 指定者同名全部（sim destroy_same_name_opp）
        for seg in ("指定1個敵方從者，破壞敵方與其同名的全部從者",
                    "破壞敵方與指定從者同名的全部從者",
                    "破壞與指定敵方從者同名的全部從者"):
            self.assertEqual(dest(seg)[0],
                [("destroy_same_name_opp", "chosen_opp_follower", None)], seg)
            self.assertEqual(_target_mode_of(seg), "opp_follower", seg)
        # 自身同名/主戰者/證據無承載明示 needs_llm，不靜默丟棄
        for seg in ("破壞與自身同名的敵方從者全部",
                    "破壞敵方與自身同名的從者", "破壞敵方主戰者",
                    "破壞1個主戰者", "破壞自己的證據", "破壞敵方的證據"):
            self.assertTrue(dest(seg)[1], seg)
        # 既有句式不回歸
        self.assertEqual(dest("破壞1個敵方從者")[0],
            [("destroy_opp_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞全部敵方從者")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("隨機破壞1個敵方從者")[0],
            [("destroy_follower", "random_opp_follower", None)])

    def test_sim_same_name_destroy(self):
        e = SVHeadlessEnv([], [], seed=1)
        e.hands = [[], []]; e.boards = [[], []]
        e.decks = [[{"name": "d", "type": "spell", "cost": 1}] * 5,
                   [{"name": "d", "type": "spell", "cost": 1}] * 5]
        e.active = 0; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
        e.hp = [20, 20]; e.turn = 5
        for name, atk in (("twin", 5), ("twin", 5), ("other", 1)):
            e.boards[1].append(Follower(
                {"name": name, "type": "follower", "cost": 3,
                 "atk": atk, "hp": 5}, summon_sick=False))
        acts, _ = _extract_actions(
            "指定1個敵方從者，破壞敵方與其同名的全部從者")
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "fanfare", "actions": acts}]}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual([f.name for f in e.boards[1]], ["other"])

if __name__ == "__main__":
    unittest.main()
