# -*- coding: utf-8 -*-
"""線G32 compile 破壞六輪。"""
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

class TestG32(unittest.TestCase):
    def test_board_prefix_and_designate(self):
        for seg, exp, tm in [
            ("破壞場上的1個敵方從者",
             ("destroy_follower", "chosen_opp_follower", None), "opp_follower"),
            ("破壞敵方場上的1個從者",
             ("destroy_follower", "chosen_opp_follower", None), "opp_follower"),
            ("破壞自己場上1個從者",
             ("destroy_follower", "chosen_my_follower", None), "my_follower"),
            ("破壞場上的1個護符",
             ("destroy_amulet", "chosen_any_follower", None), "none"),
            ("指定1個敵方從者並破壞",
             ("destroy_follower", "chosen_opp_follower", None), "opp_follower"),
            ("選擇1個敵方從者，破壞之",
             ("destroy_follower", "chosen_opp_follower", None), "opp_follower"),
            ("選擇2個敵方從者並破壞",
             ("destroy_follower", "chosen_opp_follower", 2), "none"),
            ("指定1個敵方從者，破壞該從者",
             ("destroy_follower", "chosen_opp_follower", None), "opp_follower"),
            ("指定1張敵方卡片，將其破壞",
             ("destroy_follower", "chosen_opp_card", None), "opp_card"),
            ("指定1張卡片並破壞",
             ("destroy_follower", "chosen_any_card", None), "any_card"),
        ]:
            self.assertEqual(dest(seg)[0], [exp], seg)
            self.assertEqual(_target_mode_of(seg), tm, seg)

    def test_fronted_and_self_except(self):
        # 自身以外原誤只破壞自身
        self.assertEqual(dest("破壞自身以外的全部從者")[0],
            [("destroy_follower", "all_other_followers", None)])
        self.assertEqual(dest("破壞除自身以外的全部護符")[0],
            [("destroy_amulet", "all_other_followers", None)])
        self.assertEqual(dest("破壞此從者以外的全部從者")[0],
            [("destroy_follower", "all_other_followers", None)])
        self.assertEqual(dest("破壞自身以外的1個從者")[0],
            [("destroy_follower", "chosen_other_any_follower", None)])
        self.assertEqual(dest("破壞自身")[0],
            [("destroy_follower", "self", None)])
        self.assertEqual(dest("將敵方1個從者破壞")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(_target_mode_of("將敵方1個從者破壞"),
                         "opp_follower")
        self.assertEqual(dest("將隨機2個敵方從者破壞")[0],
            [("destroy_follower", "random_opp_follower", 2)])
        self.assertEqual(dest("將1個隨機敵方從者破壞")[0],
            [("destroy_follower", "random_opp_follower", None)])

    def test_other_amulet_and_random_other(self):
        self.assertEqual(dest("破壞1個其他護符")[0],
            [("destroy_amulet", "chosen_other_any_follower", None)])
        self.assertEqual(dest("破壞自己的其他1個護符")[0],
            [("destroy_amulet", "chosen_other_my_follower", None)])
        self.assertEqual(dest("破壞其他1個自己的護符")[0],
            [("destroy_amulet", "chosen_other_my_follower", None)])
        self.assertEqual(dest("破壞1個其他敵方護符")[0],
            [("destroy_amulet", "chosen_opp_follower", None)])
        # 隨機其他原誤作指定其他
        self.assertEqual(dest("隨機破壞1個其他從者")[0],
            [("destroy_follower", "random_other_any_follower", None)])
        self.assertEqual(dest("破壞隨機1個其他自己的從者")[0],
            [("destroy_follower", "random_other_my_follower", None)])

    def test_evolved_and_filtered_all(self):
        d, _, acts = dest("破壞1個已進化的敵方從者")
        self.assertEqual(d, [("destroy_follower",
                              "chosen_opp_follower", None)])
        self.assertEqual(acts[0].get("filter_evolved"), 1)
        self.assertEqual(_target_mode_of("破壞1個已進化的敵方從者"),
                         "opp_follower")
        d, _, acts = dest("破壞1個未進化的敵方從者")
        self.assertEqual(acts[0].get("filter_evolved"), 0)
        d, _, acts = dest("破壞全部已進化的敵方從者")
        self.assertEqual(d, [("destroy_follower",
                              "all_opp_followers", None)])
        self.assertEqual(acts[0].get("filter_evolved"), 1)
        d, _, acts = dest("隨機破壞1個已進化的敵方從者")
        self.assertEqual(d, [("destroy_follower",
                              "random_opp_follower", None)])
        d, _, acts = dest("破壞全部費用3以下的敵方從者")
        self.assertEqual(d, [("destroy_follower",
                              "all_opp_followers", None)])
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        d, _, acts = dest("破壞敵方全部攻擊力3以上的從者")
        self.assertEqual(d, [("destroy_follower",
                              "all_opp_followers", None)])
        self.assertEqual(acts[0].get("filter_atk_min"), 3)
        d, _, acts = dest("破壞攻擊力3以上的全部從者")
        self.assertEqual(d, [("destroy_follower",
                              "all_followers", None)])
        self.assertEqual(acts[0].get("filter_atk_min"), 3)

    def test_parallel_second_and_card_or(self):
        self.assertEqual(dest("破壞1個敵方從者及1個自己的從者")[0],
            [("destroy_opp_follower", "chosen_opp_follower", None),
             ("destroy_follower", "chosen_my_follower", None)])
        self.assertEqual(dest("破壞1個敵方從者、1個敵方護符")[0],
            [("destroy_opp_follower", "chosen_opp_follower", None),
             ("destroy_amulet", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞全部敵方從者及全部敵方護符")[0],
            [("destroy_follower", "all_opp_followers", None),
             ("destroy_amulet", "all_opp_followers", None)])
        self.assertEqual(dest("破壞所有敵方護符與從者")[0],
            [("destroy_amulet", "all_opp_followers", None),
             ("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞1個敵方從者或1個敵方護符")[0],
            [("destroy_follower", "chosen_opp_card", None)])
        self.assertEqual(
            _target_mode_of("破壞1個敵方從者或1個敵方護符"), "opp_card")
        self.assertEqual(dest("破壞1個自己的從者或1個自己的護符")[0],
            [("destroy_follower", "chosen_my_card", None)])
        # 雙方各/使敵方破壞：對方選擇無承載，明示 needs_llm
        self.assertTrue(dest("雙方各破壞1個自己的從者")[1])
        self.assertTrue(dest("使敵方破壞1個自己的從者")[1])

    def test_sim_amulet_other_and_evolved(self):
        def env():
            e = SVHeadlessEnv([], [], seed=1)
            e.hands = [[], []]; e.boards = [[], []]
            e.decks = [[{"name": "d", "type": "spell", "cost": 1}] * 5,
                       [{"name": "d", "type": "spell", "cost": 1}] * 5]
            e.active = 0; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
            e.hp = [20, 20]; e.turn = 5
            return e
        def amulet(e, side, name):
            c = {"name": name, "type": "amulet", "cost": 2,
                 "effects_v2": {"branches": []}}
            e.amulet_entities[side].append({"card": c})
            e.amulet_count[side] += 1
        def run(e, act):
            card = {"name": "x", "type": "spell", "cost": 1,
                    "effects_v2": {"branches": [
                        {"trigger": "fanfare", "actions": [act]}]}}
            e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        # 自身以外全部護符：雙方皆拆（原只拆自己）
        e = env(); amulet(e, 0, "mine"); amulet(e, 1, "opp")
        run(e, {"action_type": "destroy_amulet",
                "target": "all_other_followers"})
        self.assertEqual(len(e.amulet_entities[0]), 0)
        self.assertEqual(len(e.amulet_entities[1]), 0)
        # 其他任一護符：優先敵方（原只拆自己）
        e = env(); amulet(e, 0, "mine"); amulet(e, 1, "opp")
        run(e, {"action_type": "destroy_amulet",
                "target": "chosen_other_any_follower"})
        self.assertEqual(len(e.amulet_entities[0]), 1)
        self.assertEqual(len(e.amulet_entities[1]), 0)
        # 進化過濾破壞：只破壞已進化者
        e = env()
        for name, ev in (("evo", True), ("plain", False)):
            f = Follower({"name": name, "type": "follower", "cost": 2,
                          "atk": 2, "hp": 5}, summon_sick=False)
            f.evolved = ev
            e.boards[1].append(f)
        run(e, {"action_type": "destroy_follower",
                "target": "all_opp_followers", "filter_evolved": 1})
        self.assertEqual([f.name for f in e.boards[1]], ["plain"])

if __name__ == "__main__":
    unittest.main()
