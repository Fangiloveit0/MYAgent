# -*- coding: utf-8 -*-
"""線JX255：第二輪實跑稽核修復。

1. compile _act 保留 target_count=None，孤高的鍛鍊打出即
   TypeError 崩潰（meta+隨機 440 局實跑重現 8 次）。
2. sim _resolve_targets 對 None 防禦。
3. 回放策動 160-164／融合 165-245 標籤原全為「保留動作」。
python tests/test_line_jx255.py
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import _act, compile_card_rule_based  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
import sandbox_replay as SR  # noqa: E402


class TestJX255(unittest.TestCase):
    def test_act_drops_none(self):
        a = _act("buff_ally", 2, 2, target="chosen_my_follower",
                 target_count=None)
        self.assertNotIn("target_count", a)

    def test_lonely_training_no_none(self):
        card = {"card_id": 11061310, "name": "孤高的鍛鍊",
                "type": "spell", "cost": 3, "atk": 0, "hp": 0,
                "skill_text": "指定1張自己戰場上的從者卡。"
                              "使其+2/+2。使其獲得【障壁】。",
                "evo_skill_text": ""}
        comp = compile_card_rule_based(card)
        for br in comp["branches"]:
            for a in br["actions"]:
                self.assertNotIn(None, a.values(), a)

    def test_sim_target_count_none_defensive(self):
        env = SVHeadlessEnv([], [], seed=1)
        env.boards[0] = [Follower({"id": "x", "name": "甲",
                                   "type": "follower", "cost": 1,
                                   "atk": 1, "hp": 1})]
        f = env.boards[0][0]
        got = env._resolve_targets(
            {"target": "chosen_my_follower", "target_count": None},
            0, 8, None, 0, None, None, "")
        self.assertEqual(len(got), 1)

    def test_engage_fusion_labels(self):
        env = SVHeadlessEnv([], [], seed=1)
        env.boards[0] = [Follower({"id": "x", "name": "甲",
                                   "type": "follower", "cost": 1,
                                   "atk": 1, "hp": 1})]
        env.amulet_entities[0] = [{"card": {"name": "乙護符"},
                                   "countdown": 3}]
        env.hands[0] = [{"name": "融合體"}, {"name": "素材"}]
        self.assertEqual(SR.describe_replay_action(env, 160),
                         "策動：甲")
        self.assertEqual(SR.describe_replay_action(env, 161),
                         "策動：乙護符")
        self.assertEqual(SR.describe_replay_action(env, 165 + 1),
                         "融合：融合體 ← 素材")


if __name__ == "__main__":
    unittest.main()
