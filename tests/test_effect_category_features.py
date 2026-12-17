import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from effect_features import (EFFECT_BITS, board_category_channels,
                             effect_category, hand_category_channels,
                             has_enhance, has_fusion)

def card(branches, **v2):
    return {"effects_v2": {"branches": branches, **v2},
            "effects": {}, "keywords": []}

class TestEffectCategory(unittest.TestCase):
    def test_spellboost_payoff_visible(self):
        # 恩愛的大地形狀：fanfare + spellboost 條件，legacy 全零
        c = card([{"trigger": "fanfare", "condition_type": "spellboost",
                   "condition_threshold": 10,
                   "actions": [{"action_type": "add_to_hand", "value": 1}]}])
        bits, mag = effect_category(c)
        self.assertTrue(bits >> EFFECT_BITS.index("conditional") & 1)
        self.assertTrue(bits >> EFFECT_BITS.index("spellboost") & 1)
        chans = hand_category_channels(c, {}, False, False, 0)
        self.assertTrue(any(chans))

    def test_fusion_material_visible(self):
        c = card([{"trigger": "hand_fused_as_material",
                   "condition_type": "none",
                   "actions": [{"action_type": "cost_reduce_self",
                                "value": 1}]}])
        self.assertTrue(has_fusion(c))
        bits, _ = effect_category(c)
        self.assertTrue(bits >> EFFECT_BITS.index("fusion") & 1)

    def test_enhance_is_condition_not_trigger(self):
        c = card([{"trigger": "fanfare", "condition_type": "enhance",
                   "condition_threshold": 7,
                   "actions": [{"action_type": "dmg_face", "value": 3,
                                "target": "opp_leader"}]}])
        self.assertTrue(has_enhance(c))

    def test_conditional_removal_magnitude(self):
        c = card([{"trigger": "fanfare", "condition_type": "threshold",
                   "actions": [{"action_type": "destroy_follower"}]}])
        bits, mag = effect_category(c)
        self.assertGreater(mag[2], 0)
        self.assertTrue(bits >> EFFECT_BITS.index("conditional") & 1)

    def test_no_branches_falls_back_legacy(self):
        chans = hand_category_channels(
            {"effects_v2": {"branches": []}},
            {"draw": 2, "sevo_face": 5}, False, False, 0)
        self.assertAlmostEqual(chans[0], 2 / 3)
        self.assertAlmostEqual(chans[6], 1.0)

    def test_unknown_and_empty_card_no_crash(self):
        for c in ({}, {"effects_v2": None}, None,
                  {"effects_v2": {"branches": [{"trigger": "???",
                   "actions": [{"action_type": "???"}]}]}}):
            bits, mag = effect_category(c)
            self.assertEqual(len(mag), 7)
            lo, hi = board_category_channels(c)
            self.assertTrue(0 <= lo < 1 and 0 <= hi < 1)

    def test_board_channels_decode_bits(self):
        c = card([{"trigger": "last_words", "condition_type": "none",
                   "actions": [{"action_type": "summon_follower",
                                "value": 3}]}])
        lo, hi = board_category_channels(c)
        self.assertGreater(lo, 0)  # last_words 在低半
        self.assertGreater(hi, 0)  # summon 在高半

    def test_shape_unchanged(self):
        # 契約形狀：hand 通道仍 7 個（9-15），位數固定 14
        self.assertEqual(len(EFFECT_BITS), 14)
        chans = hand_category_channels(card([]), {}, True, True, 15)
        self.assertEqual(len(chans), 7)

if __name__ == "__main__":
    unittest.main()
