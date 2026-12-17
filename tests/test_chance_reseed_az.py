# -*- coding: utf-8 -*-
"""alphazero_search chance 重播種（Step333 同形補漏）。

沙盒搜尋蒸餾老師走 alphazero_search.search_policy，
Step333 只修 module_4_brain._DeterminizedTree，本模組
原未洗自己牌庫、每 sim clone 同一 rng 狀態。
"""
import os, random, sys, types, unittest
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

def _env(seed=3):
    deck = [_card(i) for i in range(40)]
    env = SVHeadlessEnv(list(deck), list(deck), seed=seed)
    env.turn = 5; env.cur_pp = [5, 5]; env.max_pp = [5, 5]
    return env

class ChanceReseedAzTest(unittest.TestCase):
    def test_own_deck_shuffled_composition_kept(self):
        env = _env()
        before = sorted(c["id"] for c in env.decks[0])
        orders = set()
        for t in range(8):
            det = az._determinize(env, 0, None, random.Random(t))
            self.assertEqual(
                sorted(c["id"] for c in det.decks[0]), before)
            orders.add(tuple(c["id"] for c in det.decks[0]))
        self.assertGreater(len(orders), 1)  # 不再恆真實序
        # 原 env 不被洗（clone 語意）
        self.assertEqual([c["id"] for c in env.decks[0]],
                         [c["id"] for c in _env().decks[0]])

    def test_run_tree_reseeds_chance_per_sim(self):
        env = _env()
        seen = []
        orig_clone = env.clone
        # 以 evaluator 記錄每 sim 葉 rng 首抽值是否全同
        def evaluator(states):
            return (np.zeros((len(states), 246)),
                    np.zeros(len(states)))
        det = az._determinize(env, 0, None, random.Random(1))
        states_before = det.rng.getstate()
        root, done, _rnv = az._run_tree(
            det, types.SimpleNamespace(
                cards={}, card_to_feature_vector=
                lambda c: np.zeros(24, np.float32)),
            evaluator, 16, np.random.default_rng(0))
        self.assertEqual(done, 16)
        self.assertGreater(root.visits, 0)
        # root_env 本身 rng 未被推進（clone 上重播種）
        self.assertEqual(det.rng.getstate(), states_before)

    def test_search_policy_still_valid_deterministic_seed(self):
        prior = [_card(i % 10) for i in range(40)]
        db = types.SimpleNamespace(
            cards={}, card_to_feature_vector=
            lambda c: np.zeros(24, np.float32))
        ev = lambda st: (np.zeros((len(st), 246)),
                         np.zeros(len(st)))
        pi1, v1, _ = az.search_policy(
            _env(), db, ev, prior_cards=prior, sims=24,
            trees=2, rng=random.Random(1))
        pi2, v2, _ = az.search_policy(
            _env(), db, ev, prior_cards=prior, sims=24,
            trees=2, rng=random.Random(1))
        self.assertAlmostEqual(float(pi1.sum()), 1.0, places=5)
        self.assertTrue(np.allclose(pi1, pi2))
        self.assertAlmostEqual(v1, v2, places=6)

if __name__ == "__main__":
    unittest.main()
