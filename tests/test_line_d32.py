# -*- coding: utf-8 -*-
"""線D32 compile增益七輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa


def _buffs(text):
    acts, needs = _extract_actions(text)
    return needs, [(a["action_type"], a.get("value"),
                    a.get("secondary_value"), a.get("target"),
                    a.get("target_count"), a.get("side"),
                    a.get("filter_cost_max"), a.get("filter_cost_min"))
                   for a in acts if a["action_type"].startswith("buff")]


class TestD32(unittest.TestCase):
    def test_each_is_all(self):
        # 每個/每1個原無解析或誤作指定1個
        self.assertEqual(_buffs("給予每個自己的從者+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予每1個自己的從者+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予每個敵方從者-1/-1。"),
            (False, [("buff_follower", -1, -1, "all_opp_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予每個自己的從者攻擊力+1。"),
            (False, [("buff_all_ally", 1, 0, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予每1個敵方從者攻擊力-1。"),
            (False, [("buff_follower", -1, 0, "all_opp_followers",
                      None, None, None, None)]))

    def test_field_all_and_bare_all(self):
        # 自己/敵方戰場上・場上的從者全體原無解析；裸從者全體原無解析
        self.assertEqual(_buffs("給予自己戰場上的從者全體+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予敵方戰場上的從者全體-1/-1。"),
            (False, [("buff_follower", -1, -1, "all_opp_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予敵方場上的從者全體生命值-1。"),
            (False, [("buff_follower", 0, -1, "all_opp_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予從者全體+1/+1。"),
            (False, [("buff_follower", 1, 1, "all_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予從者全體攻擊力+1。"),
            (False, [("buff_follower", 1, 0, "all_followers",
                      None, None, None, None)]))

    def test_zhang_unit_and_card_all(self):
        # 張單位指定/多指定原無解析；從者卡全體原無解析或誤作指定
        self.assertEqual(_buffs("給予1張自己的從者卡+2/+2。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予2張自己的從者卡+1/+1。"),
            (False, [("buff_ally", 1, 1, "chosen_my_follower",
                      2, None, None, None)]))
        self.assertEqual(_buffs("給予1張敵方從者卡-2/-2。"),
            (False, [("buff_follower", -2, -2, "chosen_opp_follower",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予自己的從者卡全體+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予敵方從者卡全體-1/-1。"),
            (False, [("buff_follower", -1, -1, "all_opp_followers",
                      None, None, None, None)]))
        # 手牌/牌庫中自己的從者卡全體不另生場上全體
        self.assertEqual(_buffs("給予牌庫中自己的從者卡全體+1/+1。"),
            (False, [("buff_deck_followers", 1, 1, None,
                      None, None, None, None)]))

    def test_dual_axis_variants_and_self_names(self):
        # 攻擊力及/生命值原丟攻擊軸；攻擊力/生命值各原無解析；
        # 與生命值-1 原丟攻擊軸；此卡/此卡片/這張從者卡原無解析
        self.assertEqual(_buffs("給予自己的從者全體攻擊力及生命值+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予自己的從者全體攻擊力/生命值各+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("使敵方從者全體攻擊力與生命值-1。"),
            (False, [("buff_follower", -1, -1, "all_opp_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("自身攻擊力及生命值+2。"),
            (False, [("buff_self", 2, 2, "self",
                      None, None, None, None)]))
        for text in ("此卡+2/+2。", "此卡片+2/+2。", "這張從者卡+2/+2。"):
            self.assertEqual(_buffs(text),
                (False, [("buff_self", 2, 2, "self",
                          None, None, None, None)]))

    def test_other_all_cost_no_de_hand_side(self):
        # 其他所有/全部自己的原無解析；其他所有敵方原誤作敵方全體
        # 且不標 needs_llm；費用N以上/以下無「的」原過濾遺失；
        # 敵方的手牌/牌庫原 side 遺失誤加自己
        self.assertEqual(_buffs("給予其他所有自己的從者+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_other_my_followers",
                      None, None, None, None)]))
        self.assertEqual(_buffs("給予其他全部自己的從者攻擊力+1。"),
            (False, [("buff_all_ally", 1, 0, "all_other_my_followers",
                      None, None, None, None)]))
        needs, buffs = _buffs("給予其他所有敵方從者-1/-1。")
        self.assertTrue(needs)
        self.assertEqual(_buffs("給予費用5以上自己的從者全體+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None, 5)]))
        self.assertEqual(_buffs("給予費用3以下1個自己的從者+2/+2。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower",
                      None, None, 3, None)]))
        self.assertEqual(_buffs("給予敵方的手牌中的從者卡-1/-1。"),
            (False, [("buff_hand_follower", -1, -1, None,
                      None, "opp", None, None)]))
        self.assertEqual(_buffs("給予敵方的牌庫中的從者卡攻擊力-1。"),
            (False, [("buff_deck_followers", -1, 0, None,
                      None, "opp", None, None)]))


if __name__ == "__main__":
    unittest.main()
