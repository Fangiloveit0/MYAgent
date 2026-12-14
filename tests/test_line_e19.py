# -*- coding: utf-8 -*-
"""線E19 潛行/威壓稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa

def _card(name, kw=None):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 3, "keywords": kw or [],
            "effects_v2": {"keywords": kw or [], "branches": []}}

class TestE19(unittest.TestCase):
    def test_grant_duration_variants(self):
        for text, dur in (
                ("入場曲：給予自己的全體從者【威壓】直到敵方回合結束。",
                 "until_opp_end_of_turn"),
                ("入場曲：給予1個自己的從者【潛行】直到下個自己回合結束。",
                 "until_next_turn_end"),
                ("入場曲：給予1個自己的從者【潛行】直到回合結束。",
                 "until_end_of_turn")):
            acts = C(text)["branches"][0]["actions"]
            self.assertEqual(acts[0].get("duration"), dur, text)

    def test_intimidate_targetable_not_attackable(self):
        e = SVHeadlessEnv([], [], seed=19)
        e.hands = [[{"name": "s", "type": "spell", "cost": 1,
                     "effects_v2": {"target_mode": "opp_follower",
                                    "branches": []}}], []]
        e.boards = [[], [Follower(_card("威壓", ["intimidate"]))]]
        e.active = 0; e.cur_pp = [10, 10]; e.turn = 8
        self.assertEqual(e.get_legal_mask()[2], 1.0)

    def test_ambush_lost_on_ability_damage(self):
        e = SVHeadlessEnv([], [], seed=19)
        src = Follower(_card("潛行", ["ambush"]))
        src.card_data["effects_v2"]["branches"] = [{
            "trigger": "fanfare", "actions": [{
                "action_type": "dmg_face", "value": 1}]}]
        e.boards = [[src], []]; e.hands = [[], []]
        e.execute_compiled_branches(
            src.card_data, "fanfare", owner=0, self_follower=src)
        self.assertFalse(src.ambush)

if __name__ == "__main__":
    unittest.main()
