# -*- coding: utf-8 -*-
"""進化收益評估融合斬殺線（Nai 2026-12-16 截圖：
恩愛的大地 5/5 攻擊完才超進化，根本沒用）。

收益=即時直傷+增攻×剩餘打臉（斬殺口徑）+突進交換+
效果；攻擊完無效果進化 masking+扣分，教師不教，
斬殺估計納入進化時直傷/增益與突進候選。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from lethal import (evolution_assessment, find_lethal_line,
                    lethal_estimate, wasteful_evolution_actions)
from shared_model import mask_wasteful_evolutions


def _fol(name, atk, hp, kw=(), branches=None, sevo_face=0):
    card = {"name": name, "type": "follower", "cost": 5,
            "atk": atk, "hp": hp, "keywords": list(kw),
            "effects_v2": {"branches": branches or []}}
    if sevo_face:
        card["effects"] = {"sevo_face": sevo_face}
    f = Follower(card)
    f.can_attack = True; f.can_face = True
    f.entered_this_turn = False
    if sevo_face:
        f.sevo_face = sevo_face
    return f


def _env(hp=(20, 20), turn=8):
    e = SVHeadlessEnv([], [], seed=255)
    e.hands = [[], []]; e.boards = [[], []]
    e.active = 0; e.hp = list(hp); e.turn = turn
    e.cur_pp = [8, 8]; e.max_pp = [8, 8]
    e.ep = [2, 2]; e.sep = [2, 2]
    e.decks = [[{"name": "抽", "type": "spell", "cost": 1,
                 "effects_v2": {"branches": []}}] * 20,
               [{"name": "抽", "type": "spell", "cost": 1,
                 "effects_v2": {"branches": []}}] * 20]
    return e


class TestEvolutionAssessment(unittest.TestCase):
    def test_super_evolve_after_attack_wasteful(self):
        # 截圖局面：5/5 已攻擊，超進化只剩身材
        e = _env()
        f = _fol("恩愛的大地", 5, 5)
        f.attacks_used = 1; f.can_attack = False
        e.boards = [[f], []]
        a = evolution_assessment(e, 122)
        self.assertTrue(a["wasteful"])
        self.assertEqual(a["face_gain"], 0)
        self.assertLess(a["adjust"], 0)
        mask = e.get_legal_mask()
        self.assertIn(122, wasteful_evolution_actions(e, 0, mask))
        self.assertEqual(mask_wasteful_evolutions(e, 0, mask)[122], 0)

    def test_evolve_before_attack_face_gain(self):
        e = _env(hp=(20, 8), turn=7)
        e.ep = [0, 0]
        e.boards = [[_fol("a", 5, 5)], []]
        a = evolution_assessment(e, 122)
        self.assertFalse(a["wasteful"])
        self.assertEqual(a["face_gain"], 3)
        self.assertTrue(a["closes_lethal"])
        self.assertGreater(a["adjust"], 0)
        self.assertNotIn(
            122, wasteful_evolution_actions(
                e, 0, e.get_legal_mask()))

    def test_evolve_effect_after_attack_not_wasteful(self):
        branches = [{"trigger": "evolve",
                     "condition_type": "none",
                     "actions": [{"action_type": "dmg_face",
                                  "value": 3,
                                  "target": "opp_leader"}]}]
        e = _env()
        f = _fol("效果", 5, 5, branches=branches)
        f.attacks_used = 1; f.can_attack = False
        e.boards = [[f], []]
        a = evolution_assessment(e, 117)
        self.assertFalse(a["wasteful"])
        self.assertEqual(a["face_gain"], 3)
        self.assertNotIn(
            117, wasteful_evolution_actions(
                e, 0, e.get_legal_mask()))

    def test_ward_after_attack_not_masked(self):
        e = _env()
        f = _fol("守護", 3, 5, kw=["ward"])
        f.ward = True
        f.attacks_used = 1; f.can_attack = False
        e.boards = [[f], []]
        self.assertNotIn(
            122, wasteful_evolution_actions(
                e, 0, e.get_legal_mask()))

    def test_rush_evolve_entered_this_turn(self):
        e = _env(turn=5)
        e.sep = [0, 0]
        f = _fol("新兵", 4, 4)
        f.can_attack = False; f.can_face = False
        f.entered_this_turn = True
        e.boards = [[f], [_fol("敵", 1, 6)]]
        a = evolution_assessment(e, 117)
        self.assertFalse(a["wasteful"])
        self.assertEqual(a["remaining_attacks"], 1)
        self.assertEqual(a["trade_gain"], 2)

    def test_lethal_estimate_includes_evolve_direct(self):
        branches = [{"trigger": "evolve",
                     "condition_type": "none",
                     "actions": [{"action_type": "dmg_face",
                                  "value": 3,
                                  "target": "opp_leader"}]}]
        e = _env(hp=(20, 10), turn=5)
        e.sep = [0, 0]
        e.boards = [[_fol("a", 5, 5, branches=branches)], []]
        est = lethal_estimate(e)
        # 場攻5 + 進化增攻2 + 進化直傷3 = 10
        self.assertEqual(est["evo_bonus"], 5)
        self.assertEqual(est["potential"], 10)
        line = find_lethal_line(e)
        self.assertIsNotNone(line)
        for act in line:
            e.step(act)
        self.assertTrue(e.done and e.winner == 0)

    def test_teacher_does_not_evolve_after_attack(self):
        from evolution import make_heuristic_greedy_policy
        e = _env()
        f = _fol("恩愛的大地", 5, 5)
        f.attacks_used = 1; f.can_attack = False
        e.boards = [[f], []]
        policy = make_heuristic_greedy_policy()
        self.assertNotIn(policy(e, 0), (117, 122))


if __name__ == "__main__":
    unittest.main()
