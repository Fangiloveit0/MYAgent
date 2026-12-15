"""線BM255：感知 faith/emblems/evolved 追蹤守衛。

原缺漏：MatchLifecycleTracker 無 faith_count/emblems/
evolve_count，card_counter_effects 不計 gain_faith/
gain_emblem，resource_state/apply_snapshot_state 不傳遞，
live env 信仰恆 0、紋章恆空、進化次數恆 0；一般進化無
記錄入口、第二次超進化不扣 SEP。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")))
import test_step1  # noqa: F401,E402  stub 安裝

_r = sys.modules.get("rapidocr_onnxruntime")
if _r is not None and not hasattr(_r, "RapidOCR"):
    _r.RapidOCR = object
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, apply_snapshot_state, card_counter_effects)


class _Belief:
    db = None

    def reset_for_new_match(self, *a):
        pass


def _card(cid, branches, name=None):
    return {"id": cid, "name": name or cid, "type": "follower",
            "effects_v2": {"branches": branches}}


def _branch(trigger, actions, condition="none"):
    return {"trigger": trigger, "condition_type": condition,
            "actions": actions}


FAITH_EMBLEM = _card("x1", [_branch("fanfare", [
    {"action_type": "gain_faith", "value": 3},
    {"action_type": "gain_emblem", "token_name": "紋章：測試",
     "emblem_countdown": 2,
     "emblem_branches": [_branch(
         "end_of_turn", [{"action_type": "draw", "value": 1}])]},
])])


class TestFaithEmblem(unittest.TestCase):
    def setUp(self):
        self.fsm = MatchLifecycleTracker(_Belief())

    def test_counter_effects_faith_emblem(self):
        eff = card_counter_effects(FAITH_EMBLEM)
        self.assertEqual(eff["gain_faith"], 3)
        self.assertEqual(len(eff["emblems"]), 1)
        emblem = eff["emblems"][0]["emblem"]
        self.assertEqual(emblem["name"], "紋章：測試")
        self.assertEqual(emblem["countdown"], 2)
        self.assertTrue(emblem["effects_v2"]["is_emblem"])
        # 非 fanfare 預設不計，指定 trigger 才計
        evo = _card("x2", [_branch(
            "evolve", [{"action_type": "gain_faith", "value": 1}])])
        self.assertEqual(card_counter_effects(evo)["gain_faith"], 0)
        self.assertEqual(
            card_counter_effects(evo, "evolve")["gain_faith"], 1)

    def test_record_card_applies_and_dedupes(self):
        self.fsm.register_cards([FAITH_EMBLEM])
        self.fsm._record_counter_card("x1", 0, "test")
        self.fsm._record_counter_card("x1", 0, "test")
        self.assertEqual(self.fsm.faith_count, [6, 0])
        # 同名紋章不重複獲得
        self.assertEqual(len(self.fsm.emblems[0]), 1)
        state = self.fsm.resource_state()
        self.assertEqual(state["faith_count"], 6)
        self.assertEqual(state["emblems"][0]["name"], "紋章：測試")

    def test_faith_clamp_and_opp_side(self):
        card = _card("x3", [_branch("fanfare", [
            {"action_type": "gain_faith", "value": 99},
            {"action_type": "gain_faith", "value": 2,
             "side": "opp"}])])
        self.fsm.register_cards([card])
        self.fsm._record_counter_card("x3", 0, "test")
        self.assertEqual(self.fsm.faith_count, [99, 2])  # JZ255無上限
        spend = _card("x4", [_branch("fanfare", [
            {"action_type": "gain_faith", "value": -99}])])
        self.fsm.register_cards([spend])
        self.fsm._record_counter_card("x4", 0, "test")
        self.assertEqual(self.fsm.faith_count[0], 0)

    def test_emblem_cap_five(self):
        for i in range(7):
            card = _card(f"e{i}", [_branch("fanfare", [
                {"action_type": "gain_emblem",
                 "token_name": f"紋章{i}"}])])
            self.fsm.register_cards([card])
            self.fsm._record_counter_card(f"e{i}", 1, "test")
        self.assertEqual(len(self.fsm.emblems[1]), 5)

    def test_explicit_obs_overrides_faith(self):
        self.fsm.update_resources(
            {"faith_count": 4, "opp_faith_count": 99})
        self.assertEqual(self.fsm.faith_count, [4, 99])  # JZ255無上限
        self.assertEqual(
            self.fsm.counter_confidence["faith"], "high")
        # 低信心值不覆寫
        self.fsm.update_resources(
            {"faith_count": 9, "faith_count_ok": False})
        self.assertEqual(self.fsm.faith_count[0], 4)


class TestEvolved(unittest.TestCase):
    def setUp(self):
        self.fsm = MatchLifecycleTracker(_Belief())

    def test_record_evolve_counts_and_deducts(self):
        self.fsm.record_evolve(0)
        self.assertEqual(self.fsm.evolve_count, [1, 0])
        self.assertEqual(self.fsm.ep, 1)
        self.assertTrue(self.fsm.evolved_this_turn[0])
        self.fsm.record_evolve(0, super_evolve=True)
        self.fsm.record_evolve(0, super_evolve=True)
        self.assertEqual(self.fsm.evolve_count[0], 3)
        self.assertEqual(self.fsm.super_evolve_count[0], 2)
        self.assertEqual(self.fsm.sep, 0)
        self.assertTrue(self.fsm.has_super_evolved)

    def test_record_super_evolve_snapshot_idempotent(self):
        # 紫框重複偵測不灌水
        self.fsm.record_super_evolve(1)
        self.fsm.record_super_evolve(1)
        self.assertEqual(self.fsm.evolve_count[1], 1)
        self.assertEqual(self.fsm.opp_sep, 1)

    def test_evolve_branch_faith_emblem(self):
        card = _card("x5", [
            _branch("evolve", [
                {"action_type": "gain_faith", "value": 1},
                {"action_type": "gain_emblem",
                 "token_name": "進化紋章"}]),
            _branch("super_evolve", [
                {"action_type": "gain_emblem",
                 "token_name": "超進化紋章"}])])
        self.fsm.register_cards([card])
        self.fsm.record_evolve(0, card_id="x5")
        self.assertEqual(self.fsm.faith_count[0], 1)
        self.assertEqual(
            [e["name"] for e in self.fsm.emblems[0]],
            ["紋章：進化紋章"])
        self.fsm.record_evolve(0, super_evolve=True, card_id="x5")
        self.assertEqual(len(self.fsm.emblems[0]), 2)


class TestApplySnapshot(unittest.TestCase):
    def test_faith_emblems_evolve_into_env(self):
        env = SVHeadlessEnv()
        apply_snapshot_state(env, {
            "faith_count": 5, "opp_faith_count": 99,
            "emblems": [{"name": "紋章：A"}, {"name": "A"},
                        {"name": "紋章：B"}, "垃圾"],
            "opp_emblems": [{"name": "紋章：C"}],
            "evolve_count": 3, "opp_evolve_count": 2,
            "evolved_this_turn": True})
        self.assertEqual(env.faith_count, [5, 99])  # JZ255無上限
        self.assertEqual([e["name"] for e in env.emblems[0]],
                         ["紋章：A", "紋章：B"])
        self.assertEqual(len(env.emblems[1]), 1)
        self.assertEqual(env.evolve_count, [3, 2])
        self.assertEqual(env.evolved_this_turn, [True, False])

    def test_resource_state_roundtrip(self):
        fsm = MatchLifecycleTracker(_Belief())
        fsm.register_cards([FAITH_EMBLEM])
        fsm._record_counter_card("x1", 0, "test")
        fsm.record_evolve(1, super_evolve=True)
        env = SVHeadlessEnv()
        apply_snapshot_state(env, fsm.resource_state())
        self.assertEqual(env.faith_count, [3, 0])
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(env.evolve_count, [0, 1])
        self.assertEqual(env.has_super_evolved, [False, True])
        # env 紋章為複本，改動不回寫 FSM
        env.emblems[0][0]["name"] = "改"
        self.assertEqual(fsm.emblems[0][0]["name"], "紋章：測試")

    def test_reset_clears(self):
        fsm = MatchLifecycleTracker(_Belief())
        fsm.faith_count = [5, 5]
        fsm.emblems = [[{"name": "紋章：A"}], []]
        fsm.evolve_count = [2, 2]
        fsm.reset_match("test")
        self.assertEqual(fsm.faith_count, [0, 0])
        self.assertEqual(fsm.emblems, [[], []])
        self.assertEqual(fsm.evolve_count, [0, 0])


if __name__ == "__main__":
    unittest.main()
