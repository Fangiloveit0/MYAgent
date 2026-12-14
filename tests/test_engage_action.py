# -*- coding: utf-8 -*-
"""策動獨立補丁：160-164 主動策動。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from config import ACTION_SIZE, ENGAGE_ACTION_BASE  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _amulet(name="策動護符", cost=1, repeatable=False,
            evidence=False):
    actions = [{"action_type": "draw", "value": 1}]
    if evidence:
        actions.append({"action_type": "gain_evidence",
                        "value": -1})
    card = {"name": name, "type": "amulet", "cost": 2,
            "atk": 0, "hp": 0, "keywords": [],
            "tribes": [21] if evidence else [],
            "effects_v2": {"branches": [{
                "trigger": "act", "act_cost": cost,
                "act_repeatable": repeatable,
                "actions": actions}],
                "keywords": [], "target_mode": "none"}}
    return {"card": card, "countdown": None,
            **({"evidence": 2} if evidence else {})}


def _env(pp=5):
    env = SVHeadlessEnv([], [], seed=7)
    env.hands = [[], []]; env.decks = [[{"name": f"牌{i}",
        "type": "spell", "cost": 1} for i in range(10)],
        [{"name": "敵牌", "type": "spell", "cost": 1}] * 10]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [pp, 5]; env.max_pp = [5, 5]
    env.amulet_entities = [[], []]
    return env


class TestEngageAction(unittest.TestCase):
    def test_action_size(self):
        self.assertEqual((ACTION_SIZE, ENGAGE_ACTION_BASE),
                         (165, 160))
        env = _env()
        self.assertEqual(len(env.get_legal_mask()), 165)

    def test_manual_engage_pays_and_draws_once(self):
        env = _env()
        env.amulet_entities[0] = [_amulet()]
        self.assertEqual(env.get_legal_mask()[160], 1.0)
        self.assertTrue(env.step(160))
        self.assertEqual(env.cur_pp[0], 4)
        self.assertEqual(len(env.hands[0]), 1)
        # 非重複：本回合不可再策動
        self.assertEqual(env.get_legal_mask()[160], 0.0)
        self.assertFalse(env.step(160))

    def test_repeatable_and_pp_gate(self):
        env = _env(pp=2)
        env.amulet_entities[0] = [_amulet(repeatable=True)]
        self.assertTrue(env.step(160))
        self.assertTrue(env.step(160))
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(env.get_legal_mask()[160], 0.0)

    def test_evidence_engage(self):
        env = _env()
        env.amulet_entities[0] = [_amulet(
            name="神域的物證", repeatable=True, evidence=True)]
        env.evidence_count = [2, 0]
        self.assertTrue(env.step(160))
        self.assertEqual(env.evidence_count[0], 1)
        self.assertEqual(env.evidence_acted_this_turn[0], 1)
        self.assertEqual(env.amulet_acted_this_turn[0], 1)

    def test_no_auto_engage_at_turn_start(self):
        env = _env()
        env.amulet_entities[0] = [_amulet(repeatable=True)]
        env.pending_act[0] = [env.amulet_entities[0][0]["card"]]
        env.step(158)  # 結束回合 -> 敵方
        env.step(158)  # 敵方結束 -> 回我方回合開始
        self.assertEqual(len(env.hands[0]), 1)  # 只有回合抽牌
        self.assertEqual(env.get_legal_mask()[160], 1.0)

    def test_describe_and_validate(self):
        env = _env()
        env.amulet_entities[0] = [_amulet()]
        self.assertEqual(env.describe_action(160)["type"],
                         "engage")
        self.assertTrue(env.validate_action(160)[0])
        self.assertFalse(env.validate_action(159)[0])
        self.assertFalse(env.validate_action(165)[0])


if __name__ == "__main__":
    unittest.main()
