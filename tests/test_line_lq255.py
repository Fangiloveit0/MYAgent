# -*- coding: utf-8 -*-
"""線LQ255 打牌模型設計參考：DouZero action encoding +
ByteRL OSFP 歷史對手混合（論文出處見 action_features
與 shared_model OSFP 註解）。"""
import os, random, sys, tempfile, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import numpy as np  # noqa: E402
import action_features as af  # noqa: E402
import shared_model as sm  # noqa: E402


def _state():
    g = np.zeros(32, np.float32)
    g[0] = 6 / 15; g[1] = 10 / 20; g[2] = 5 / 20
    g[3] = 0.6; g[4] = 0.6; g[5] = 0.5; g[7] = 3 / 9; g[8] = 4 / 9
    hand = np.zeros((9, 24), np.float32)
    hand[0, 0] = 0.3; hand[0, 1] = 5 / 12; hand[0, 2] = 5 / 12
    hand[0, 3] = 1.0
    my = np.zeros((5, 24), np.float32)
    my[0, 1] = 5 / 12; my[0, 2] = 6 / 12; my[0, 3] = 1.0
    opp = np.zeros((5, 24), np.float32)
    opp[0, 1] = 4 / 12; opp[0, 2] = 5 / 12; opp[0, 3] = 1.0
    return g, hand, my, opp


class TestActionEncoding(unittest.TestCase):
    def test_descriptors_cover_246(self):
        desc = af.action_descriptors()
        self.assertEqual(len(desc), 246)
        # play 手牌0打敵場0 = 0*13+2；attack 攻擊者0打臉=127
        self.assertEqual(desc[2], (0, 1, 0, 3, 0))
        self.assertEqual(desc[127], (3, 2, 0, 4, 0))
        self.assertEqual(desc[158][0], 5)
        self.assertEqual(desc[165], (8, 1, 0, 1, 0))

    def test_features_shape_and_interactions(self):
        feats = af.build_action_features(*_state())
        self.assertEqual(feats.shape, (246, af.ACTION_FEATURE_DIM))
        # 打臉 127：攻5 >= 敵血5 斬殺旗標 inter[4]=列63+4
        self.assertEqual(feats[127, 67], 1.0)
        # 攻擊敵場0 128：攻5>=血5 擊殺、血6>攻4 存活
        self.assertEqual(feats[128, 68], 1.0)
        self.assertEqual(feats[128, 69], 1.0)
        # 出牌手牌0無目標 0：費用3 PP6 利用比0.5
        self.assertAlmostEqual(float(feats[0, 64]), 0.5, places=5)
        # 空槽來源存在旗標 0
        self.assertEqual(feats[13, 70], 0.0)

    def test_slot_permutation_invariance(self):
        # 同一張卡換手牌槽，描述子特徵隨之搬移（泛化核心）
        g, hand, my, opp = _state()
        f1 = af.build_action_features(g, hand, my, opp)
        hand2 = np.zeros_like(hand); hand2[4] = hand[0]
        f2 = af.build_action_features(g, hand2, my, opp)
        np.testing.assert_allclose(f1[0], f2[4 * 13])

    def test_adapter_zero_init_and_old_weights(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "module_4_brain.py"),
            encoding="utf-8").read()
        self.assertIn("class ActionFeatureAdapter", src)
        self.assertIn("self.fc2.weight.zero_()", src)
        self.assertIn('"action_adapter."', src)
        self.assertIn("self.action_adapter = "
                      "ActionFeatureAdapter()", src)


class TestOSFP(unittest.TestCase):
    def test_assignments_rate_and_sides(self):
        out = sm.osfp_assignments(
            1000, 4, rng=random.Random(7), rate=0.35)
        hist = [o for o in out if o[0] >= 0]
        self.assertTrue(280 < len(hist) < 420, len(hist))
        self.assertTrue(all(0 <= o[0] < 4 for o in hist))
        self.assertTrue(all(o[1] in ("a", "b") for o in hist))
        self.assertEqual(
            sm.osfp_assignments(10, 0, rng=random.Random(1)),
            [(-1, None)] * 10)

    def test_snapshot_pool_cap_and_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "data"))
            w = os.path.join(td, "data", "model.pt")
            with open(w, "wb") as f:
                f.write(b"weights-v1")
            info = sm.osfp_maybe_snapshot(
                base_dir=td, weights_path=w, total_steps=0)
            self.assertTrue(info["snapshotted"])
            # 同指紋不重存
            info2 = sm.osfp_maybe_snapshot(
                base_dir=td, weights_path=w, total_steps=9999)
            self.assertFalse(info2["snapshotted"])
            # 步距不足不存
            with open(w, "wb") as f:
                f.write(b"weights-v2")
            info3 = sm.osfp_maybe_snapshot(
                base_dir=td, weights_path=w, total_steps=100)
            self.assertFalse(info3["snapshotted"])
            info4 = sm.osfp_maybe_snapshot(
                base_dir=td, weights_path=w, total_steps=600)
            self.assertTrue(info4["snapshotted"])
            self.assertEqual(info4["pool_size"], 2)

    def test_historical_samples_excluded(self):
        # 合成對局：歷史方決策不入 samples，當前方照入
        from module_2_simulator import SVHeadlessEnv  # noqa
        cards = {}
        deck = []
        for i in range(40):
            cid = f"c{i % 10}"
            cards[cid] = {
                "card_id": cid, "id": cid, "name": cid,
                "type": "follower", "cost": 1, "atk": 3,
                "hp": 3, "keywords": [],
                "effects_v2": {"branches": [], "keywords": [],
                               "target_mode": "none"}}
            deck.append(cid)
        db = types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(
                24, np.float32))

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = -5.0
            return logits, np.zeros(len(states))
        matches = [{"deck_ids_a": deck, "deck_ids_b": deck,
                    "a_is_first": True, "seed": 11 + i}
                   for i in range(6)]
        base = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=6,
            collect_training=True, osfp_rate=0.0)
        hist = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=6,
            collect_training=True,
            opponent_evaluators=[evaluator], osfp_rate=1.0)
        self.assertEqual(hist["metrics"]["osfp_games"], 6)
        self.assertGreater(
            hist["metrics"]["osfp_historical_decisions"], 0)
        # 歷史方樣本被濾掉，總樣本約減半
        self.assertLess(len(hist["samples"]),
                        len(base["samples"]) * 0.75)
        self.assertGreater(len(hist["samples"]), 0)


if __name__ == "__main__":
    unittest.main()


class TestLossAlignment(unittest.TestCase):
    def test_masked_policy_and_pi_distill(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "shared_model.py"),
            encoding="utf-8").read()
        self.assertIn("PI_DISTILL_COEF = 0.15", src)
        self.assertIn("_support.scatter_(1, act.unsqueeze(1), True)",
                      src)
        self.assertIn("PI_DISTILL_COEF * _pi_ce", src)
        brain = open(os.path.join(
            ROOT, "sv_ai_v2", "module_4_brain.py"),
            encoding="utf-8").read()
        self.assertIn("_model_state[_k] = copy.deepcopy(_v)",
                      brain)
