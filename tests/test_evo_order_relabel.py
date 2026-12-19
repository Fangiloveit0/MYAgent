import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import shared_model as sm
from parallel_arms import KNOB_OPTIONS, knob_by_key

def mask(*acts):
    m = np.zeros(246); m[158] = 1
    for a in acts: m[a] = 1
    return m

class F:
    def __init__(self, atk=4):
        self.atk = atk; self.hp = 7; self.ward = True
        self.attacks_used = 0; self.attack_count = 1
        self.can_attack = True; self.can_face = True
        self.cannot_attack = False; self.sevo_face = 0
        self.card_data = {"effects_v2": {"branches": []}}

class Env:
    def __init__(self, board, turn=9):
        self.boards = [board, []]; self.turn = turn
        self.hp = [19, 20]

def traj(pi=None):
    return [("state", pi if pi is not None else np.zeros(246, np.float32), 0, 127)]

class T(unittest.TestCase):
    def test_super_evo_after_face_relabeled(self):
        # Nai 例：4/7 守護打臉 127 後超進化 122
        e = Env([F()]); pending = {}; tr = traj()
        self.assertTrue(sm.record_evo_order_pending(
            pending, e, 0, 127, mask(127, 117, 122), 0))
        ev, rel, lost = sm.apply_evo_order_relabel(
            tr, pending, e, 0, 122, enabled=True)
        self.assertEqual((ev, rel, lost), (True, True, 3))
        pi = tr[0][1]
        self.assertEqual(int(np.argmax(pi)), 122)
        self.assertGreater(float(pi[122]), 0.85)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertEqual(tr[0][3], 127)  # AWR act 不變

    def test_evolve_after_face_relabeled_gain2(self):
        e = Env([F()]); pending = {}; tr = traj()
        sm.record_evo_order_pending(pending, e, 0, 127, mask(127, 117), 0)
        self.assertEqual(sm.apply_evo_order_relabel(
            tr, pending, e, 0, 117, enabled=True), (True, True, 2))
        self.assertEqual(int(np.argmax(tr[0][1])), 117)

    def test_disabled_counts_event_only(self):
        e = Env([F()]); pending = {}
        orig = np.zeros(246, np.float32); orig[127] = 1.0
        tr = traj(orig.copy())
        sm.record_evo_order_pending(pending, e, 0, 127, mask(127, 122), 0)
        self.assertEqual(sm.apply_evo_order_relabel(
            tr, pending, e, 0, 122, enabled=False), (True, False, 3))
        self.assertEqual(float(tr[0][1][127]), 1.0)

    def test_no_pending_no_relabel(self):
        # 先進化（無打臉登記）或未進化：不強迫花 EP/SEP
        e = Env([F()])
        self.assertEqual(sm.apply_evo_order_relabel(
            traj(), {}, e, 0, 122, enabled=True), (False, False, 0))
        # 打臉時進化不合法（EP/SEP 已花）不登記
        pending = {}
        self.assertFalse(sm.record_evo_order_pending(
            pending, e, 0, 127, mask(127), 0))

    def test_other_follower_and_next_turn_no_match(self):
        a, b = F(), F(); e = Env([a, b]); pending = {}; tr = traj()
        sm.record_evo_order_pending(pending, e, 0, 127, mask(127, 122, 123), 0)
        self.assertEqual(sm.apply_evo_order_relabel(
            tr, pending, e, 0, 123, enabled=True), (False, False, 0))
        pending = {}
        sm.record_evo_order_pending(pending, e, 0, 127, mask(127, 122), 0)
        e.turn = 10
        self.assertEqual(sm.apply_evo_order_relabel(
            tr, pending, e, 0, 122, enabled=True), (False, False, 0))

    def test_board_shift_uses_old_action(self):
        a, b = F(), F(); e = Env([b, a]); pending = {}; tr = traj()
        # a 在索引1打臉 133、超進化 123；b 離場後 a 移到索引0
        tr[0] = ("state", tr[0][1], 0, 133)
        sm.record_evo_order_pending(pending, e, 0, 133, mask(133, 123), 0)
        e.boards[0] = [a]
        ev, rel, lost = sm.apply_evo_order_relabel(
            tr, pending, e, 0, 122, enabled=True)
        self.assertEqual((ev, rel, lost), (True, True, 3))
        self.assertEqual(int(np.argmax(tr[0][1])), 123)

    def test_knob_rollback_and_default_on(self):
        # Step357：兩臂預設都開，card_id 升首選，
        # 重標保留回退對照旋鈕。
        self.assertEqual(KNOB_OPTIONS[0][0], "card_id")
        self.assertEqual(
            knob_by_key("evo_order_relabel_off")["env"],
            {"SV_EVO_ORDER_RELABEL": "0"})
        self.assertEqual(sm.EVO_ORDER_RELABEL, 1.0)

if __name__ == "__main__":
    unittest.main()
