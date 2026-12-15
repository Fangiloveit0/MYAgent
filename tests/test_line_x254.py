# -*- coding: utf-8 -*-
"""線X254：信仰/連携/連擊計數稽核。

缺漏（探測重現）：敵方連携條件/數值來源誤讀自己連携、
本回合連携N次誤歸累計連携、連携/協作未滿無條件被抑制、
敵方連携數+N 誤加自己。信仰（敵方 metric/消耗）與連擊
（敵方 metric/含本卡）前線已修，本檔鎖連携對齊。
官方依據：連携=本場累計進場從者數、本回合連携只計
入場從者（Step217 Nai 確認）；信仰值由各卡條件累積、
發動效果時消耗（GameWith Faith 機制說明）；連擊=本回合
已使用卡片數含本卡（Step220 Nai 確認）。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")


class _BM:
    def __init__(self, **k):
        for kk, v in k.items():
            setattr(self, kk, v)


_p.BaseModel = _BM
_p.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _env():
    deck = [{"name": f"F{i}", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": [],
             "effects_v2": {"branches": []}} for i in range(40)]
    return SVHeadlessEnv(list(deck), list(deck), seed=1)


def _branch(text):
    r = C(text)
    assert not r["needs_llm"], text
    return r["branches"][0]


class TestX254(unittest.TestCase):
    def test_sim_opp_rally_metrics(self):
        e = _env()
        e.rally_count = [12, 7]
        e.rally_this_turn = [3, 1]
        self.assertEqual(e._metric("rally_count", 0), 12)
        self.assertEqual(e._metric("opp_rally_count", 0), 7)
        self.assertEqual(e._metric("rally_this_turn", 0), 3)
        self.assertEqual(e._metric("opp_rally_this_turn", 0), 1)
        br = {"condition_type": "threshold", "condition_threshold": 10,
              "condition_metric": "opp_rally_count",
              "condition_op": ">="}
        self.assertFalse(e._condition_met(br, 0, {}))
        e.rally_count[1] = 10
        self.assertTrue(e._condition_met(br, 0, {}))

    def test_compile_opp_rally_conditions(self):
        for text, op in (
                ("入場曲 若敵方連携數為10以上，抽1張卡。", ">="),
                ("入場曲 若敵方連携_10，抽1張卡。", ">="),
                ("入場曲 若敵方連携數為10時，抽1張卡。", "=="),
                ("入場曲 若敵方連携未滿10，抽1張卡。", "<"),
                ("入場曲 若敵方連携數為10以下，抽1張卡。", "<=")):
            b = _branch(text)
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_op"], b["condition_threshold"]),
                ("threshold", "opp_rally_count", op, 10), text)

    def test_compile_rally_below_and_this_turn(self):
        b = _branch("入場曲 若連携未滿10，抽1張卡。")
        self.assertEqual(
            (b["condition_metric"], b["condition_op"]),
            ("rally_count", "<"))
        b = _branch("入場曲 若協作未滿10，抽1張卡。")
        self.assertEqual(
            (b["condition_metric"], b["condition_op"]),
            ("rally_count", "<"))
        # 本回合連携N次不得誤歸累計連携
        for text in ("入場曲 若本回合連携3次以上，抽1張卡。",
                     "入場曲 若本回合已進行連携3次，抽1張卡。"):
            b = _branch(text)
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_threshold"]),
                ("threshold", "rally_this_turn", 3), text)
        b = _branch("入場曲 若敵方本回合連携3次以上，抽1張卡。")
        self.assertEqual(b["condition_metric"], "opp_rally_this_turn")
        b = _branch("入場曲 若本回合連携未滿3次，抽1張卡。")
        self.assertEqual(
            (b["condition_metric"], b["condition_op"]),
            ("rally_this_turn", "<"))

    def test_compile_opp_rally_value_and_gain(self):
        b = _branch("入場曲 對敵方主戰者造成等同於敵方連携數的傷害。")
        self.assertEqual(b["actions"][0]["value_source"],
                         "opp_rally_count")
        b = _branch("入場曲 敵方連携數+2。")
        act = b["actions"][0]
        self.assertEqual((act["action_type"], act["value"],
                          act.get("side")), ("gain_rally", 2, "opp"))

    def test_sim_execute_opp_rally(self):
        e = _env()
        e.rally_count = [12, 7]
        card = {"name": "X", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [
                        {"action_type": "dmg_face", "value": 1,
                         "value_source": "opp_rally_count"},
                        {"action_type": "gain_rally", "value": 2,
                         "side": "opp"}]}]}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(e.hp[1], 20 - 7)
        self.assertEqual(e.rally_count, [12, 9])
        # 連携數+N 不計入本回合連携（Step217）
        self.assertEqual(e.rally_this_turn, [0, 0])


if __name__ == "__main__":
    unittest.main()
