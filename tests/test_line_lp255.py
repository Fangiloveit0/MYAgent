# -*- coding: utf-8 -*-
"""線LP255：AlphaZero 混合式搜尋蒸餾。

不全改 AlphaGo/AlphaZero（不完美資訊/隨機/246動作/
沙盒吞吐），抽樣狀態決定化 PUCT，visit 分布蒸餾進 pi。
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


def _card(cid, cost=1, atk=3, hp=3):
    return {"card_id": cid, "id": str(cid), "name": f"c{cid}",
            "type": "follower", "cost": cost, "atk": atk, "hp": hp,
            "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _env(seed=3):
    deck = [_card(i % 10) for i in range(40)]
    env = SVHeadlessEnv(list(deck), list(deck), seed=seed)
    env.turn = 5
    env.cur_pp = [5, 5]
    env.max_pp = [5, 5]
    return env


def _db():
    return types.SimpleNamespace(
        cards={},
        card_to_feature_vector=lambda c: np.zeros(24, np.float32))


def _evaluator(states):
    logits = np.zeros((len(states), 246))
    logits[:, 158] = -5.0  # 不偏好空過
    return logits, np.zeros(len(states))


class SearchTest(unittest.TestCase):
    def test_unseen_pool_deducts_public_seen_only(self):
        env = _env()
        prior = [_card(1), _card(1), _card(2)]
        env.graveyard_cards[1] = [_card(1)]
        pool = az.unseen_hidden_pool(env, 0, prior)
        self.assertEqual([c["id"] for c in pool], ["1", "2"])
        # 換對手實際手牌身分不影響未見池（不偷看）
        env.hands[1] = [_card(99)]
        self.assertEqual(
            [c["id"] for c in az.unseen_hidden_pool(env, 0, prior)],
            ["1", "2"])

    def test_search_policy_visit_distribution(self):
        env = _env()
        prior = [_card(i % 10) for i in range(40)]
        pi, value, info = az.search_policy(
            env, _db(), _evaluator, prior_cards=prior,
            sims=24, trees=2, rng=random.Random(1))
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertTrue(-1.0 <= value <= 1.0)
        self.assertEqual(info["trees_done"], 2)
        self.assertGreater(info["sims_done"], 0)
        # 合法動作才有質量
        mask = np.asarray(env.get_legal_mask())
        self.assertTrue(np.all(pi[mask <= 0] == 0))
        # 不偏好空過的 evaluator 下，搜尋不把質量全給結束回合
        self.assertLess(float(pi[158]), 0.5)

    def test_blend_search_pi_respects_mask(self):
        model_pi = np.zeros(246, dtype=np.float32)
        model_pi[158] = 1.0
        search_pi = np.zeros(246, dtype=np.float32)
        search_pi[158] = 0.5
        search_pi[0] = 0.5
        mask = np.ones(246)
        mask[158] = 0.0  # idle 空過已遮
        out = az.blend_search_pi(model_pi, search_pi, mask, mix=0.5)
        self.assertAlmostEqual(float(out.sum()), 1.0, places=5)
        self.assertGreater(float(out[0]), 0.4)


class IntegrationTest(unittest.TestCase):
    def test_sandbox_search_distill_metrics_and_cap(self):
        import shared_model as sm
        cards = {f"1{i:04d}": {"name": f"c{i}", "cost": 1,
                                "class_id": 1, "type": 1,
                                "atk": 3, "hp": 3, "keywords": [],
                                "effects_v2": {"branches": [],
                                               "keywords": []}}
                 for i in range(60)}
        db = types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(24, np.float32))
        deck = [f"1{i % 60:04d}" for i in range(40)]
        match = {"deck_ids_a": deck, "deck_ids_b": deck,
                 "a_is_first": True, "seed": 11}
        out = sm.play_model_games_batched(
            [match], cards, db, _evaluator, batch_size=1,
            collect_training=True, search_distill_rate=1.0,
            search_distill_max=3, search_distill_sims=8,
            search_distill_trees=1)
        m = out["metrics"]
        self.assertLessEqual(m["search_distill_queries"], 3)
        self.assertGreater(m["search_distill_applied"], 0)
        self.assertEqual(m["search_distill_failed"], 0)
        self.assertGreater(m["search_distill_sims"], 0)
        self.assertTrue(out["samples"])


if __name__ == "__main__":
    unittest.main()
