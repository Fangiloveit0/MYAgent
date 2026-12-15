# -*- coding: utf-8 -*-
"""線C36：敵方信仰/連擊計數邊界（原誤讀自己計數）。"""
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


class TestC36(unittest.TestCase):
    def test_sim_opp_metrics(self):
        e = _env()
        e.faith_count = [7, 3]
        e.combo_count = [5, 2]
        self.assertEqual(e._metric("opp_faith_count", 0), 3)
        self.assertEqual(e._metric("opp_combo_count", 0), 2)
        self.assertEqual(e._metric("faith_count", 0), 7)
        self.assertEqual(e._metric("combo_count", 0), 5)
        br = {"condition_type": "threshold", "condition_threshold": 3,
              "condition_metric": "opp_faith_count", "condition_op": "=="}
        self.assertTrue(e._condition_met(br, 0, {}))
        br2 = dict(br, condition_metric="opp_combo_count",
                   condition_threshold=2)
        self.assertTrue(e._condition_met(br2, 0, {}))

    def test_compile_opp_faith_conditions(self):
        for text, op in (("入場曲 若敵方信仰值為3時，抽1張卡。", "=="),
                         ("入場曲 若敵方信仰值為3以上，抽1張卡。", ">="),
                         ("入場曲 若敵方信仰值小於3，抽1張卡。", "<"),
                         ("入場曲 若敵方信仰值為3以下，抽1張卡。", "<=")):
            b = _branch(text)
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_op"]), ("threshold", "opp_faith_count", op),
                text)
        b = _branch("入場曲 若自己信仰值為3以上，抽1張卡。")
        self.assertEqual(b["condition_metric"], "faith_count")

    def test_compile_opp_combo_conditions(self):
        for text, op in (("入場曲 若敵方連擊數為2時，抽1張卡。", "=="),
                         ("入場曲 若敵方連擊數為2以上，抽1張卡。", ">="),
                         ("入場曲 若敵方連擊數小於2，抽1張卡。", "<"),
                         ("入場曲 若敵方連擊數為2以下，抽1張卡。", "<=")):
            b = _branch(text)
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_op"]), ("threshold", "opp_combo_count", op),
                text)
        b = _branch("入場曲 連擊_2 抽1張卡。")
        self.assertEqual(b["condition_type"], "combo")

    def test_compile_opp_value_sources(self):
        b = _branch("入場曲 對敵方主戰者造成等同於敵方信仰值的傷害。")
        self.assertEqual(b["actions"][0]["value_source"],
                         "opp_faith_count")
        b = _branch("入場曲 對敵方主戰者造成等同於敵方連擊數的傷害。")
        self.assertEqual(b["actions"][0]["value_source"],
                         "opp_combo_count")
        b = _branch("入場曲 對敵方主戰者造成等同於連擊數的傷害。")
        self.assertEqual(b["actions"][0]["value_source"], "combo_count")

    def test_sim_execute_opp_value_source(self):
        e = _env()
        e.faith_count = [7, 3]
        e.combo_count = [5, 2]
        card = {"name": "X", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [{"action_type": "dmg_face", "value": 1,
                                 "value_source": "opp_faith_count"},
                                {"action_type": "dmg_face", "value": 1,
                                 "value_source": "opp_combo_count"}]}]}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(e.hp[1], 20 - 3 - 2)


if __name__ == "__main__":
    unittest.main()
