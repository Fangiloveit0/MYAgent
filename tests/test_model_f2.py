# -*- coding: utf-8 -*-
"""模型線F2：Alt+S 時間預算截斷/evaluator重用/熱鍵防抖。"""
import os, sys, time, unittest
sys.path.insert(0, os.path.dirname(__file__))
import test_step18  # noqa 安裝 torch 等 stub
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from bench import synthetic_db, synthetic_env, _StubBelief, make_stub_evaluator  # noqa
from module_4_brain import TacticalBrainV2  # noqa

class TestF2(unittest.TestCase):
    def _brain(self, target_ms):
        db=synthetic_db()
        brain=object.__new__(TacticalBrainV2)
        brain.db,brain.model,brain.device=db,None,None
        brain.sims,brain.target_ms=8,target_ms
        return db,brain
    def test_deadline_truncates_plan(self):
        db,brain=self._brain(0.001)
        base=make_stub_evaluator()
        def slow(states):
            time.sleep(0.01)
            return base(states)
        actions,_=brain.plan_turn_safe(
            synthetic_env(db),_StubBelief(db),num_trees=2,
            evaluator=slow)
        self.assertTrue(actions)
        self.assertTrue(brain.last_plan_truncated)
        self.assertLess(len(actions),7)
    def test_manual_sims_no_truncate(self):
        db,brain=self._brain(0.001)
        actions,_=brain.plan_turn_safe(
            synthetic_env(db),_StubBelief(db),num_trees=2,
            evaluator=make_stub_evaluator(),sims=8)
        self.assertFalse(brain.last_plan_truncated)
    def test_hotkey_debounce_after_analysis(self):
        src=open(os.path.join(os.path.dirname(__file__),"..",
            "sv_ai_v2","main.py"),encoding="utf-8").read()
        self.assertIn("last_trigger = time.time()\n          except",src)

if __name__=="__main__":
    unittest.main()
