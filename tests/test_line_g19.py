# -*- coding: utf-8 -*-
"""線G19 compile策動句式：官方消費句式/不可重複/自毀。"""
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


def _act(text):
    r = C(text)
    assert not r["needs_llm"], text
    brs = [b for b in r["branches"] if b["trigger"] == "act"]
    assert len(brs) == 1, (text, r["branches"])
    return brs[0]


class TestG19(unittest.TestCase):
    def test_official_cost_phrasings_not_fanfare(self):
        for text, cost in (
                ("【策動】消費1：抽1張牌。", 1),
                ("策動 消費2：抽1張牌。", 2),
                ("消費1策動：抽1張牌。", 1),
                ("策動（消費1）：抽1張牌。", 1),
                ("策動（支付1點PP）：抽1張牌。", 1),
                ("入場曲：抽1張牌。【策動】消費2："
                 "給予敵方主戰者2點傷害。", 2)):
            br = _act(text)
            self.assertEqual(br.get("act_cost"), cost, text)
            self.assertNotIn("act_repeatable", br, text)

    def test_zero_cost_nonrepeatable_and_repeatable_paren(self):
        br = _act("策動（0費，不可重複）：破壞這張卡片，抽1張牌。")
        self.assertNotIn("act_repeatable", br)
        self.assertIn("destroy_amulet",
                      [a["action_type"] for a in br["actions"]])
        self.assertEqual(
            [a for a in br["actions"]
             if a["action_type"] == "destroy_amulet"][0]["target"],
            "self")
        br = _act("策動_1（可重複策動）：抽1張牌。")
        self.assertEqual((br["act_cost"], br["act_repeatable"]),
                         (1, True))
        br = _act("策動（可重複策動）：抽1張牌。")
        self.assertTrue(br["act_repeatable"])

    def test_nonrepeatable_not_inverted(self):
        br = _act("策動：抽1張牌（不可重複策動）。")
        self.assertNotIn("act_repeatable", br)
        br = _act("策動_1：抽1張牌（可重複策動）。")
        self.assertTrue(br["act_repeatable"])

    def test_self_destroy_identity_guard(self):
        env = SVHeadlessEnv([], [], seed=19)
        amu = {"name": "別的護符", "type": "amulet", "cost": 1,
               "effects_v2": {"branches": []}}
        env._enter_amulet_entity(0, amu, countdown=3)
        other = {"name": "從者", "type": "follower", "cost": 1,
                 "atk": 1, "hp": 1, "effects_v2": {"branches": []}}
        env.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [{"action_type": "destroy_amulet",
                             "target": "self"}]}]}},
            trigger="fanfare", owner=0)
        # 執行卡非護符實體：不誤拆別的護符
        self.assertEqual(len(env.amulet_entities[0]), 1)
        env.execute_compiled_branches(
            amu, trigger="fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)


if __name__ == "__main__":
    unittest.main()
