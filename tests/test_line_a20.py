# -*- coding: utf-8 -*-
"""線A20：compile 融合句式（標頭/觸發/素材類型/條件）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


class TestA20(unittest.TestCase):
    def test_header_and_hand_fusion_not_fanfare(self):
        r = C("【融合】卡片。與此卡進行融合時，抽1張卡片。")
        self.assertEqual(r["fusion_target"], "卡片")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([b["trigger"] for b in r["branches"]],
                         ["hand_fusion"])

    def test_amulet_fusion_trigger(self):
        r = C("【融合】護符卡。當自己將護符卡進行融合時，"
              "對敵方全體從者造成1點傷害。")
        self.assertEqual(r["fusion_target"], "護符卡")
        self.assertEqual(r["branches"][0]["trigger"],
                         "amulet_fusion")

    def test_material_core_unusable(self):
        r = C("【融合】創造物・護符卡。無法使用。"
              "此卡被當作融合素材消耗時，抽1張卡片。")
        self.assertEqual(r["fusion_target"], "創造物‧護符卡")
        self.assertTrue(r["unusable"])
        self.assertEqual(r["branches"][0]["trigger"],
                         "hand_fused_as_material")
        self.assertFalse(r["needs_llm"])

    def test_named_materials_expand_suffix(self):
        r = C("【融合】破滅的創造物β或γ。"
              "與此卡進行融合時，若融合種類數為2，抽1張卡片。")
        self.assertEqual(r["fusion_target_names"],
                         ["破滅的創造物β", "破滅的創造物γ"])
        br = r["branches"][0]
        self.assertEqual((br["condition_metric"],
                          br["condition_threshold"],
                          br["condition_op"]),
                         ("self_fusion_kind_count", 2, "=="))

    def test_opp_fusion_unsupported(self):
        r = C("敵方進行融合時，抽1張卡片。")
        self.assertEqual(r["branches"][0]["trigger"],
                         "unsupported")
        self.assertTrue(r["needs_llm"])

    def test_fuse_action_filter_type(self):
        r = C("入場曲：將手牌中2張護符卡與此卡進行融合。")
        act = r["branches"][0]["actions"][0]
        self.assertEqual((act["action_type"], act["value"],
                          act["filter_type"]),
                         ("fuse", 2, "amulet"))

    def test_fused_count_conditions(self):
        r = C("入場曲：若已有卡片與此卡融合，抽1張卡片。")
        br = r["branches"][0]
        self.assertEqual((br["condition_metric"],
                          br["condition_threshold"]),
                         ("fused_count", 1))
        r = C("入場曲：融合_2時，抽1張卡片。")
        br = r["branches"][0]
        self.assertEqual((br["trigger"], br["condition_type"],
                          br["condition_threshold"]),
                         ("fanfare", "fusion", 2))

    def test_hand_fusion_target_not_pollute_target_mode(self):
        r = C("【融合】卡片。與此卡進行融合時，"
              "破壞1個敵方從者。")
        self.assertEqual(r["target_mode"], "none")

    def test_sim_fuse_amulet_material(self):
        env = SVHeadlessEnv([], [], seed=20)
        card = {"name": "融合者", "type": "follower", "cost": 3,
                "atk": 2, "hp": 2, "effects_v2": {"branches": [{
                    "trigger": "fanfare", "actions": [{
                        "action_type": "fuse", "value": 1,
                        "filter_type": "amulet"}]}]}}
        amulet = {"name": "護符素材", "type": "amulet",
                  "cost": 1, "effects_v2": {"branches": []}}
        follower = {"name": "從者素材", "type": "follower",
                    "cost": 1, "atk": 1, "hp": 1,
                    "effects_v2": {"branches": []}}
        env.hands[0] = [card, amulet, follower]
        env.decks[0] = [{"name": "牌", "type": "spell",
                         "cost": 1,
                         "effects_v2": {"branches": []}}]
        env.execute_compiled_branches(card, "fanfare", 0)
        names = [c["name"] for c in env.hands[0]]
        self.assertNotIn("護符素材", names)
        self.assertIn("從者素材", names)
        self.assertEqual(card["fused_count"], 1)


if __name__ == "__main__":
    unittest.main()
