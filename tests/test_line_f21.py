# -*- coding: utf-8 -*-
"""線F21：即時建議二輪——非有限票數/Q/勝率與壞參數守衛。"""
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(__file__))
import test_step18  # noqa 安裝 torch 等 stub
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
from bench import synthetic_db, synthetic_env, _StubBelief, make_stub_evaluator
from explain import (annotate_action, format_reason, format_win_prob,
                     is_value_saturated, value_to_win_prob)
from ismcts_config import (adapt_sims, clamp_sims, load_ismcts_config,
                           recommend_sims, save_ismcts_config)
from live_assistant import (LiveAssistantProcess, format_live_status,
                            live_command, live_readiness)
from module_4_brain import TacticalBrainV2, choose_planned_action

NAN, INF = float("nan"), float("inf")


class _Env:
    active = 0
    hp = [20, 20]
    boards = [[], []]
    hands = [[], []]


class TestF21(unittest.TestCase):
    def test_explain_nonfinite(self):
        self.assertEqual(value_to_win_prob(NAN), 50.0)
        self.assertEqual(value_to_win_prob(INF), 50.0)
        self.assertFalse(is_value_saturated(NAN))
        self.assertEqual(format_win_prob(NAN), "50.0%")
        self.assertNotIn("nan", format_reason([], 50, NAN))
        info = annotate_action({}, _Env(), 158, _Env(), NAN, NAN)
        self.assertEqual(info["win_prob"], 50.0)
        self.assertIsNone(info["win_prob_delta"])
        self.assertNotIn(">", info["win_prob_display"])

    def test_ismcts_config_nonfinite(self):
        self.assertEqual(clamp_sims(INF), 48)
        self.assertEqual(clamp_sims(True), 48)
        self.assertEqual(recommend_sims(NAN), 48)
        self.assertEqual(recommend_sims(100, 48, NAN), 48)
        self.assertEqual(recommend_sims(INF), 48)
        self.assertEqual(adapt_sims(48, 100, INF, planned_steps=7), 48)
        self.assertEqual(adapt_sims(48, 100, 500, planned_steps=INF), 48)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.json")
            save_ismcts_config({"sims": INF, "target_ms": NAN,
                                "measured_ms": INF}, p)
            cfg = load_ismcts_config(p)
            self.assertEqual(cfg["target_ms"], 500.0)
            self.assertNotIn("measured_ms", cfg)

    def test_live_assistant_bad_inputs(self):
        self.assertNotIn("--sims", live_command("/tmp", sims=NAN))
        self.assertIn("64", live_command("/tmp", sims=10000))
        self.assertIn("4", live_command("/tmp", sims=-5))
        self.assertNotIn("nan", format_live_status(
            {"state": "running", "uptime_sec": NAN}))
        self.assertNotIn("-", format_live_status(
            {"state": "running", "uptime_sec": -10}).split("已運行")[0]
            if "已運行" in format_live_status(
                {"state": "running", "uptime_sec": -10}) else "")
        r = live_readiness("/nonexistent", active_deck_name="  ",
                           active_deck_count=40)
        self.assertFalse(r["active_deck"]["ok"])
        r = live_readiness("/nonexistent", active_deck_name="x",
                           active_deck_count=40.0)
        self.assertTrue(r["active_deck"]["ok"])
        self.assertEqual(r["active_deck"]["count"], 40)

        class P:
            pid = 1
            def poll(self): return None
            def terminate(self): pass
            def kill(self): pass
            def wait(self, timeout=None):
                assert timeout == 5.0, timeout
        proc = LiveAssistantProcess(popen=lambda *a, **k: P())
        proc.start()
        self.assertTrue(proc.stop(timeout=NAN)["ok"])

    def test_choose_planned_nonfinite(self):
        mask = np.zeros(246, bool); mask[0] = mask[158] = True
        votes = np.zeros(246); votes[0] = 1; votes[158] = INF
        act, info = choose_planned_action(
            votes, mask, action_q={0: 0.0, 158: INF},
            action_visits={0: 10, 158: INF})
        self.assertEqual(act, 0)  # Inf 票/Q 不得證明結束最佳
        self.assertNotIn("nan", info["reason"] or "")
        votes[158] = 10
        act, info = choose_planned_action(
            votes, mask, action_q={0: NAN, 158: 0.5},
            action_visits={0: 10, 158: 10})
        self.assertEqual(act, 0)
        self.assertIsNone(info["proof_q"])

    def test_plan_num_trees_bad(self):
        for nt in (0, -1, NAN, "x"):
            db = synthetic_db()
            brain = object.__new__(TacticalBrainV2)
            brain.db, brain.model, brain.device = db, None, None
            brain.sims, brain.target_ms = 8, NAN
            actions, win = brain.plan_turn_safe(
                synthetic_env(db), _StubBelief(db), num_trees=nt,
                evaluator=make_stub_evaluator())
            self.assertTrue(actions)
            self.assertTrue(0.0 <= win <= 100.0)


if __name__ == "__main__":
    unittest.main()
