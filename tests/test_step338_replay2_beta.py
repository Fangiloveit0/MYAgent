# -*- coding: utf-8 -*-
"""Step338：replay2 併主線、AWR beta 臂、搜尋 IndexError 修復。

replay2 雙臂判讀 inconclusive（啟發式 B-A +1.5pp、快照
-0.5pp）無傷害，預設 ratio 1→2；下一臂 AWR beta 0.5→1.0
（beta 0.5 的 awr_ess 約 0.29-0.52 太陡）。搜尋蒸餾監控
IndexError（A2/B12）：chance 重播種後子節點在不同隨機
未來重訪，槽位動作指向空槽使 sim.step 內部 IndexError，
原整棵搜尋失敗標籤全丟，改記低值不崩樹。
"""
import os, random, subprocess, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import numpy as np  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
import alphazero_search as az  # noqa: E402


def _card(cid):
    return {"card_id": cid, "id": str(cid), "name": f"c{cid}",
            "type": "follower", "cost": 1, "atk": 3, "hp": 3,
            "keywords": [], "effects_v2": {"branches": [],
            "keywords": [], "target_mode": "none"}}


class Step338Test(unittest.TestCase):
    def test_replay_ratio_default_two(self):
        code = ("import shared_model as sm;"
                "print(sm.SANDBOX_REPLAY_RATIO,"
                "sm.planned_train_steps(8192,128),"
                "sm.planned_train_steps(512,128))")
        env = {k: v for k, v in os.environ.items()
               if k != "SV_REPLAY_RATIO"}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env,
            cwd=os.path.join(ROOT, "sv_ai_v2"),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(out.stdout.strip(), "2.0 128 8",
                         out.stderr)

    def test_knob_first_is_awr_beta_1(self):
        from parallel_arms import KNOB_OPTIONS, knob_by_key
        self.assertEqual(KNOB_OPTIONS[0][0], "search_evo_x6")
        self.assertEqual(knob_by_key("awr_beta_1")["env"],
                         {"SV_AWR_BETA": "1.0"})
        # replay 回退對照保留
        self.assertEqual(knob_by_key("replay1")["env"],
                         {"SV_REPLAY_RATIO": "1"})

    def test_search_step_indexerror_does_not_kill_tree(self):
        deck = [_card(i) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck), seed=3)
        env.turn = 5; env.cur_pp = [5, 5]; env.max_pp = [5, 5]
        db = types.SimpleNamespace(
            cards={}, card_to_feature_vector=
            lambda c: np.zeros(24, np.float32))
        ev = lambda st: (np.zeros((len(st), 246)),
                         np.zeros(len(st)))
        orig_step = SVHeadlessEnv.step
        calls = {"n": 0}

        def flaky_step(self, action, skip_validation=False):
            calls["n"] += 1
            if calls["n"] % 3 == 0:
                raise IndexError("list index out of range")
            return orig_step(self, action,
                             skip_validation=skip_validation)
        SVHeadlessEnv.step = flaky_step
        try:
            pi, _v, info = az.search_policy(
                env, db, ev, prior_cards=deck, sims=24,
                trees=2, rng=random.Random(1))
        finally:
            SVHeadlessEnv.step = orig_step
        self.assertGreater(calls["n"], 0)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertEqual(info["trees_done"], 2)


if __name__ == "__main__":
    unittest.main()
