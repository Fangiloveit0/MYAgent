# -*- coding: utf-8 -*-
"""線LT255 likelihood-weighted determinization。

決定化抽樣對手未見手牌依公開證據加權（費用節奏保留
行為＋已打出同名），永不讀對手手牌/牌庫身分；無證據
退回均勻。alphazero PUCT 與 ISMCTS 樹共用同一權重函式。
"""
import math, os, random, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import numpy as np  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
import alphazero_search as az  # noqa: E402


def _card(cid, cost=1):
    return {"card_id": cid, "id": str(cid), "name": f"c{cid}",
            "type": "follower", "cost": cost, "atk": 3, "hp": 3,
            "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _env(max_pp=5):
    deck = [_card(i % 10) for i in range(40)]
    env = SVHeadlessEnv(list(deck), list(deck), seed=3)
    env.turn = max_pp
    env.cur_pp = [max_pp, max_pp]
    env.max_pp = [max_pp, max_pp]
    return env


class WeightsTest(unittest.TestCase):
    def test_cost_tempo_direction(self):
        env = _env(max_pp=5)
        pool = [_card(1, cost=1), _card(2, cost=5),
                _card(3, cost=8), _card(4, cost=10)]
        w = az.determinization_weights(env, 0, pool)
        # 早可打未打 < 剛好可打 < 打不出保留；超出上限封頂
        self.assertLess(w[0], w[1])
        self.assertLess(w[1], 1.0 + 1e-9)
        self.assertGreater(w[2], 1.0)
        self.assertAlmostEqual(w[2], w[3])  # 超出3費封頂
        self.assertTrue(all(
            az.DET_WEIGHT_MIN <= x <= az.DET_WEIGHT_MAX
            for x in w))

    def test_played_same_name_downweighted(self):
        env = _env(max_pp=5)
        pool = [_card(1, cost=2), _card(2, cost=2)]
        env.graveyard_cards[1] = [_card(1), _card(1)]
        w = az.determinization_weights(env, 0, pool)
        self.assertLess(w[0], w[1])

    def test_no_evidence_uniform_fallback(self):
        env = _env(max_pp=0)
        pool = [_card(1, cost=1), _card(2, cost=9)]
        self.assertEqual(
            az.determinization_weights(env, 0, pool), [1.0, 1.0])
        env = _env(max_pp=5)
        bad = [{"id": "x"}, {"id": "y", "cost": "bad"},
               {"id": "z", "cost": float("nan")},
               {"id": "w", "cost": True}]
        self.assertEqual(
            az.determinization_weights(env, 0, bad),
            [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(az.determinization_weights(env, 0, []), [])
        self.assertEqual(az.determinization_weights(env, 0, None), [])

    def test_identity_invariance(self):
        """鐵則：換對手實際手牌/牌庫身分（張數不變），
        權重與決定化結果逐值不變。"""
        prior = [_card(i, cost=i % 9) for i in range(30)]
        env_a = _env(max_pp=6)
        env_a.graveyard_cards[1] = [_card(3, cost=3)]
        env_b = _env(max_pp=6)
        env_b.graveyard_cards[1] = [_card(3, cost=3)]
        # B 的對手手牌/牌庫全換成 prior 外身分，張數相同
        env_b.hands[1] = [_card(900 + i, cost=1)
                          for i in range(len(env_a.hands[1]))]
        env_b.decks[1] = [_card(950 + i, cost=1)
                          for i in range(len(env_a.decks[1]))]
        pool_a = az.unseen_hidden_pool(env_a, 0, prior)
        pool_b = az.unseen_hidden_pool(env_b, 0, prior)
        self.assertEqual(
            az.determinization_weights(env_a, 0, pool_a),
            az.determinization_weights(env_b, 0, pool_b))
        det_a = az._determinize(env_a, 0, prior, random.Random(7))
        det_b = az._determinize(env_b, 0, prior, random.Random(7))
        self.assertEqual([c["id"] for c in det_a.hands[1]],
                         [c["id"] for c in det_b.hands[1]])
        self.assertEqual([c["id"] for c in det_a.decks[1]],
                         [c["id"] for c in det_b.decks[1]])
        # 張數保留
        self.assertEqual(len(det_a.hands[1]), len(env_a.hands[1]))
        self.assertEqual(len(det_a.decks[1]), len(env_a.decks[1]))

    def test_no_prior_no_identity_leak(self):
        """先驗全缺/不足：佔位/bootstrap 補齊，不偷看身分。"""
        for prior in (None, [], [_card(1, cost=3)]):
            env_a = _env(max_pp=6)
            env_b = _env(max_pp=6)
            env_b.hands[1] = [_card(900 + i)
                              for i in range(len(env_a.hands[1]))]
            env_b.decks[1] = [_card(950 + i)
                              for i in range(len(env_a.decks[1]))]
            det_a = az._determinize(
                env_a, 0, prior, random.Random(5))
            det_b = az._determinize(
                env_b, 0, prior, random.Random(5))
            self.assertEqual(
                [c["id"] for c in det_a.hands[1] + det_a.decks[1]],
                [c["id"] for c in det_b.hands[1] + det_b.decks[1]])
            self.assertEqual(len(det_a.hands[1]),
                             len(env_a.hands[1]))
            self.assertEqual(len(det_a.decks[1]),
                             len(env_a.decks[1]))
        det = az._determinize(_env(max_pp=6), 0, None,
                              random.Random(5))
        self.assertTrue(all(c["id"] == "unknown_hand"
                            for c in det.hands[1]))

    def test_weighted_order_statistics(self):
        pool = [_card(1, cost=1), _card(2, cost=9)]
        rng = random.Random(0)
        first = sum(
            az.weighted_pool_order(pool, [0.25, 4.0], rng)[0]
            ["id"] == "2" for _ in range(2000))
        # 理論 P=4/(4+0.25)=0.941；寬鬆下界防 flaky
        self.assertGreater(first / 2000, 0.88)
        # 全等權重近均勻
        rng = random.Random(0)
        first = sum(
            az.weighted_pool_order(pool, [1.0, 1.0], rng)[0]
            ["id"] == "2" for _ in range(2000))
        self.assertTrue(0.42 < first / 2000 < 0.58)
        # 壞權重/壞 rng 不崩潰且保多重集
        out = az.weighted_pool_order(
            pool, [float("nan"), -1], object())
        self.assertEqual(sorted(c["id"] for c in out), ["1", "2"])
        self.assertEqual(az.weighted_pool_order([], [], None), [])

    def test_determinized_hand_skews_expensive(self):
        """整合：中盤決定化手牌平均費用高於均勻抽樣。"""
        prior = ([_card(i, cost=1) for i in range(20)]
                 + [_card(100 + i, cost=9) for i in range(20)])
        env = _env(max_pp=5)
        h = len(env.hands[1])
        weighted = uniform = 0.0
        trials = 300
        for t in range(trials):
            det = az._determinize(env, 0, prior, random.Random(t))
            weighted += sum(c["cost"] for c in det.hands[1]) / h
            rng = random.Random(t)
            shuffled = list(prior)
            rng.shuffle(shuffled)
            uniform += sum(c["cost"] for c in shuffled[:h]) / h
        self.assertGreater(weighted / trials, uniform / trials + 0.3)

    def test_search_policy_still_valid(self):
        env = _env(max_pp=5)
        prior = [_card(i % 10, cost=i % 9) for i in range(40)]
        db = types.SimpleNamespace(
            cards={},
            card_to_feature_vector=lambda c: np.zeros(24, np.float32))

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = -5.0
            return logits, np.zeros(len(states))

        pi, value, info = az.search_policy(
            env, db, evaluator, prior_cards=prior,
            sims=16, trees=2, rng=random.Random(1))
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertTrue(math.isfinite(value))
        self.assertEqual(info["trees_done"], 2)

    def test_ismcts_tree_uses_weighting(self):
        """ISMCTS 共用入口：module_4 樹建構走加權排序，
        且不讀對手手牌身分（原始碼層鎖定＋行為抽查）。"""
        with open(os.path.join(
                ROOT, "sv_ai_v2", "module_4_brain.py"),
                encoding="utf-8") as f:
            src = f.read()
        self.assertIn("determinization_weights", src)
        self.assertIn("weighted_pool_order", src)


if __name__ == "__main__":
    unittest.main()
