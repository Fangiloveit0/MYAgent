# -*- coding: utf-8 -*-
"""留牌合法化（Nai 核准）：meaningful 排除法術出牌。

payoff 法術留待增幅/門檻是合法忍住，guard 不再逼提前丟；
從者/護符舖場、打臉攻擊、滿 PP 真閒置維持遮罩。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa


def _mask(*acts):
    m = np.zeros(246); m[list(acts)] = 1.0
    return m


class HoldSpellTest(unittest.TestCase):
    def test_meaningful_excludes_spell_play(self):
        # slot0 法術出牌(0)、slot1 從者出牌(13)、攻擊127、策動160
        m = _mask(0, 13, 127, 160, 158)
        self.assertEqual(
            sm.meaningful_actions(m, ["spell", "follower"]),
            [13, 127, 160])
        self.assertEqual(
            sm.meaningful_actions(m, [{"type": 4}, {"type": 2}]),
            [13, 127, 160])  # 數字型別 4法術/2護符
        # 型別未知（None）維持舊語意，不捏造
        self.assertEqual(sm.meaningful_actions(m), [0, 13, 127, 160])

    def test_guard_allows_holding_spell(self):
        logits = np.zeros(246); logits[158] = 10.0
        m = _mask(0, 158)  # 僅法術可打
        self.assertEqual(
            sm.choose_model_action(logits, m, guard=1.0,
                                   hand_types=["spell"]), 158)
        # 從者可舖仍擋結束
        self.assertEqual(
            sm.choose_model_action(logits, _mask(0, 158), guard=1.0,
                                   hand_types=["follower"]), 0)
        # 護符可舖仍擋
        self.assertEqual(
            sm.choose_model_action(logits, _mask(0, 158), guard=1.0,
                                   hand_types=["amulet"]), 0)

    def test_face_attack_still_masked(self):
        logits = np.zeros(246); logits[158] = 10.0
        m = _mask(0, 127, 158)  # 法術 + 打臉攻擊
        self.assertNotEqual(
            sm.choose_model_action(logits, m, guard=1.0,
                                   hand_types=["spell"]), 158)

    def test_training_pi_no_cap_for_spell_hold(self):
        logits = np.zeros(246); logits[158] = 10.0
        pi = sm.training_pi(logits, _mask(0, 158), guard=1.0,
                            hand_types=["spell"])
        self.assertGreater(float(pi[158]), 0.5)
        pi2 = sm.training_pi(logits, _mask(0, 158), guard=1.0,
                             hand_types=["follower"])
        self.assertLessEqual(float(pi2[158]), 0.051)

    def test_idle_full_pp_unchanged(self):
        class Env:
            turn = 6
            cur_pp = [6, 6]; max_pp = [6, 6]
            hands = [[{"type": "spell", "cost": 3}], []]
            def get_legal_mask(self):
                return _mask(0, 158)
        # 滿 PP 僅法術：留牌合法，非真閒置
        self.assertFalse(sm.idle_pass_state(Env(), 0))
        Env.hands = [[{"type": "follower", "cost": 3}], []]
        # 滿 PP 有從者可舖：真閒置仍擋
        self.assertTrue(sm.idle_pass_state(Env(), 0))

    def test_pass_sample_flags_exclude_spell(self):
        pi = np.zeros((2, 246), dtype=np.float32)
        pi[0, [0, 158]] = 0.5   # 法術可打卻結束
        pi[1, [0, 158]] = 0.5   # 從者可打卻結束
        hand = np.zeros((2, 9, 24), dtype=np.float32)
        hand[0, 0, 3] = 0.25    # 法術型別碼
        hand[1, 0, 3] = 1.0     # 從者型別碼
        flags, atk = sm.pass_sample_flags(pi, [158, 158], hand=hand)
        self.assertEqual(flags.tolist(), [False, True])
        self.assertEqual(atk.tolist(), [False, False])
        # 無 hand 維持舊語意
        flags2, _ = sm.pass_sample_flags(pi, [158, 158])
        self.assertEqual(flags2.tolist(), [True, True])


if __name__ == "__main__":
    unittest.main()
