import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import shared_model as sm
from evolution import make_heuristic_greedy_policy

def mask(*acts):
    m = np.zeros(246); m[158] = 1
    for a in acts: m[a] = 1
    return m

class F:
    def __init__(self, **kw):
        self.atk = 5; self.hp = 5; self.ward = False
        self.attacks_used = 1; self.attack_count = 1
        self.can_attack = False; self.can_face = True
        self.cannot_attack = False; self.sevo_face = 0
        self.card_data = {"effects_v2": {"branches": []}}
        for k, v in kw.items(): setattr(self, k, v)

class Env:
    done = False; winner = -1; turn = 8
    def __init__(self, board):
        self.boards = [board, []]; self.hands = [[], []]
        self.decks = [[], []]; self.hp = [20, 18]
        self.emblems = [[], []]
    def get_legal_mask(self): return mask(117, 122)
    def clone(self):
        import copy; return copy.deepcopy(self)
    def step(self, a):
        if a == 117:
            self.boards[0][0].atk += 2; self.boards[0][0].hp += 2
        elif a == 122:
            self.boards[0][0].atk += 3; self.boards[0][0].hp += 3
        return True

class T(unittest.TestCase):
    def test_attacked_no_effect_masked(self):
        e = Env([F()])
        self.assertEqual(sm.wasteful_evolution_actions(e, 0, mask(117, 122)), [117, 122])
        m = sm.mask_wasteful_evolutions(e, 0, mask(117, 122))
        self.assertEqual((m[117], m[122], m[158]), (0, 0, 1))
    def test_not_attacked_or_summoning_not_masked(self):
        e = Env([F(attacks_used=0)])
        self.assertEqual(sm.wasteful_evolution_actions(e, 0, mask(117, 122)), [])
    def test_effect_ward_watcher_not_masked(self):
        eff = F(card_data={"effects_v2": {"branches": [{"trigger": "super_evolve", "actions": []}]}})
        self.assertEqual(sm.wasteful_evolution_actions(Env([eff]), 0, mask(117, 122)), [117])
        self.assertEqual(sm.wasteful_evolution_actions(Env([F(ward=True)]), 0, mask(117, 122)), [])
        e = Env([F()]); e.hands[0] = [{"effects_v2": {"branches": [{"trigger": "hand_ally_evolved"}]}}]
        self.assertEqual(sm.wasteful_evolution_actions(e, 0, mask(117, 122)), [])
    def test_teacher_no_stat_only_evolve(self):
        # 未攻擊純身材進化：老師計 EP/SEP 成本後選結束
        e = Env([F(attacks_used=0, can_attack=True)])
        self.assertEqual(make_heuristic_greedy_policy()(e, 0), 158)
        # 攻完：遮罩後結束
        e2 = Env([F()])
        self.assertEqual(make_heuristic_greedy_policy()(e2, 0), 158)
    def test_teacher_evolve_effect_kept(self):
        eff = F(attacks_used=0, can_attack=True,
                card_data={"effects_v2": {"branches": [{"trigger": "evolve", "actions": []}]}})
        self.assertIn(make_heuristic_greedy_policy()(Env([eff]), 0), (117, 122))

if __name__ == "__main__":
    unittest.main()
