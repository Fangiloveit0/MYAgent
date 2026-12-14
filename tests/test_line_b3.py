# -*- coding: utf-8 -*-
"""線B3：連携/連擊計數稽核。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from config import FUSION_ACTION_BASE  # noqa: E402


def _env():
    e = SVHeadlessEnv([], [], seed=3)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.turn = 5
    return e


class TestRallyCombo(unittest.TestCase):
    def test_combo_includes_self_all_types(self):
        for ctype in ("spell", "amulet", "follower"):
            e = _env()
            e.hands[0] = [{"name": "卡", "type": ctype, "cost": 1,
                           "atk": 1, "hp": 1, "keywords": [],
                           "effects_v2": {"branches": [{
                               "trigger": "fanfare",
                               "condition_type": "combo",
                               "condition_threshold": 1,
                               "actions": [{"action_type": "draw",
                                            "value": 1}]}],
                               "keywords": [],
                               "target_mode": "none"}}]
            e.decks[0] = [{"name": "抽到", "type": "spell",
                           "cost": 1}]
            self.assertTrue(e.step(0), ctype)
            self.assertEqual([c["name"] for c in e.hands[0]],
                             ["抽到"], ctype)
            self.assertEqual(e.combo_count[0], 1, ctype)

    def test_amulet_enter_trigger_sees_combo(self):
        # 證據護符打出合併舊者，舊者 banished 分支讀連擊
        # 應含本卡（修正前 combo=0 不觸發）
        e = _env()
        old = {"name": "神域的物證", "type": "amulet", "cost": 1,
               "tribes": [21], "keywords": [],
               "effects_v2": {"branches": [{
                   "trigger": "banished",
                   "condition_type": "combo",
                   "condition_threshold": 1,
                   "actions": [{"action_type": "draw",
                                "value": 1}]}],
                   "keywords": [], "target_mode": "none"}}
        e._enter_amulet_entity(0, old)
        e.hands[0] = [{"name": "神域的物證", "type": "amulet",
                       "cost": 1, "tribes": [21], "keywords": [],
                       "effects_v2": {"branches": [],
                                      "keywords": [],
                                      "target_mode": "none"}}]
        e.decks[0] = [{"name": "抽到", "type": "spell",
                       "cost": 1}]
        self.assertTrue(e.step(0))
        self.assertIn("抽到", [c["name"] for c in e.hands[0]])

    def test_rally_only_followers(self):
        e = _env()
        e.hands[0] = [{"name": "護符", "type": "amulet",
                       "cost": 1, "keywords": []},
                      {"name": "兵", "type": "follower",
                       "cost": 1, "atk": 1, "hp": 1,
                       "keywords": []}]
        e.step(0); e.step(0)
        self.assertEqual(e.rally_count[0], 1)
        self.assertEqual(e.rally_this_turn[0], 1)
        self.assertEqual(e.combo_count[0], 2)

    def test_fusion_engage_evolve_no_combo(self):
        e = _env()
        e.hands[0] = [
            {"name": "融合卡", "type": "follower", "cost": 5,
             "atk": 4, "hp": 4, "keywords": [],
             "effects_v2": {"branches": [], "keywords": [],
                            "target_mode": "none",
                            "fusion_target": "卡片"}},
            {"name": "素材", "type": "spell", "cost": 1}]
        self.assertTrue(e.step(FUSION_ACTION_BASE + 1))
        self.assertEqual(e.combo_count[0], 0)
        e = _env()
        e.boards[0] = [Follower(
            {"name": "策動兵", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": [],
             "effects_v2": {"branches": [{
                 "trigger": "act", "act_cost": 1,
                 "actions": [{"action_type": "draw",
                              "value": 1}]}],
                 "keywords": [], "target_mode": "none"}},
            summon_sick=False)]
        e.decks[0] = [{"name": "抽到", "type": "spell",
                       "cost": 1}]
        self.assertTrue(e.step(160))
        self.assertEqual(e.combo_count[0], 0)

    def test_turn_switch_resets(self):
        e = _env()
        e.combo_count = [3, 2]; e.rally_this_turn = [2, 1]
        e.rally_count = [5, 4]
        e.step(158)
        self.assertEqual(e.combo_count, [0, 0])
        self.assertEqual(e.rally_this_turn, [0, 0])
        self.assertEqual(e.rally_count, [5, 4])


if __name__ == "__main__":
    unittest.main()
