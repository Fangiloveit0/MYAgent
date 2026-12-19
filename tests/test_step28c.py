"""Step28C 測試：訓練速度優化（語意等價）。

涵蓋：encode 手牌特徵快取（命中/指紋失效/不同 db 隔離）、
clone RNG 序列等價、Follower clone/write 直接存取與缺欄位
fallback、_ensure_state 旗標、_metric 惰性化全表等價、
_effective_cost 順序、_fanfare_target_filters 快取、
format_train_progress episodes/sec、evaluator 緩衝重用、
bench_train_stub。契約不變：ACTION_SIZE=165（Step202 策動編碼，Nai 採用）、GLOBAL_DIM=18、
hand (9,16)、board (5,16)。
執行：python3 tests/test_step28c.py（在 step28/ 目錄下）
本環境無 torch/cv2，以 stub import（同既有測試模式）；
完整訓練 episodes/sec 需實機 torch 環境量測。
"""
import contextlib
import inspect
import os
import random
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash",
                 "rapidocr_onnxruntime", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["cv2"].cvtColor = lambda img, code: img
    # Step 107 A 組：不可寫成 Client = object——全 discover 執行時
    # 此行會直接覆寫 test_step1.py 已安裝的共用 stub，後面
    # test_step32_gemini 的 crawl_via_playwright 呼叫
    # httpx.Client(timeout=15.0) 會 TypeError: object() takes
    # no arguments。改用接受 kwargs、可作 context manager 的替身。
    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **k):
            return None

    sys.modules["httpx"].Client = _Client
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace()
    qt_gui = types.ModuleType("PyQt6.QtGui")
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    if "torch" in sys.modules:
        return
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None,
            param_groups=[{"lr": 0.001}]))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional


_install_stubs()

import bench as bench_mod  # noqa: E402
import module_4_brain as brain_mod  # noqa: E402
from bench import bench_micro, bench_train_stub, synthetic_db  # noqa: E402
from config import (ACTION_SIZE, GLOBAL_DIM, ITEM_DIM,  # noqa: E402
                    MAX_BOARD, MAX_HAND)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_4_brain import (evaluate_states_batch,  # noqa: E402
                            format_train_progress)


def card(cid="c1", cost=3, atk=3, hp=4, ctype="follower",
         keywords=None, target="none", effects=None, v2=None):
    c = {"id": cid, "name": cid, "class_id": 5, "cost": cost,
         "atk": atk, "hp": hp, "type": ctype, "target": target,
         "keywords": list(keywords or []),
         "effects": dict(effects or {}), "phash": ""}
    if v2 is not None:
        c["effects_v2"] = v2
    return c


def make_env(hand0=None, board0=None, board1=None):
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    env.turn, env.active = 6, 0
    env.hp = [16, 14]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.ep, env.sep = [2, 2], [2, 2]
    env.extra_pp_used = [False, False]
    env.combo_count = [1, 0]
    env.earth_sigils = [2, 0]
    env.graveyard = [5, 7]
    env.has_super_evolved = [False, True]
    env.hands = [list(hand0 or []), [card("o1"), card("o2")]]
    env.decks = [[card(f"d{i}") for i in range(10)],
                 [card(f"e{i}") for i in range(9)]]
    env.boards = [list(board0 or []), list(board1 or [])]
    env.done, env.winner = False, -1
    env.last_illegal_action, env.illegal_count = None, 0
    env._ensure_state()
    env.evidence_count = [3, 2]
    env.rally_count = [4, 1]
    env.rally_this_turn = [2, 0]
    env.fusion_count = [1, 0]
    return env


class TestContract(unittest.TestCase):
    def test_contract_unchanged(self):
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM, ITEM_DIM),
                         (246, 18, 16))
        self.assertEqual((MAX_HAND, MAX_BOARD), (9, 5))
        env = make_env(hand0=[card()],
                       board0=[Follower(card("b"))])
        g, hand, my, opp, _ids = env.encode_structured_state(synthetic_db())
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my.shape, (5, 24))
        self.assertEqual(opp.shape, (5, 24))


class TestEncodeCache(unittest.TestCase):
    def test_encode_matches_direct_feature_vector(self):
        db = synthetic_db()
        cards = [card("a", cost=2, atk=2, hp=3, keywords=["ward"]),
                 card("b", cost=5, atk=0, hp=0, ctype="spell",
                      effects={"draw": 2}),
                 card("c", cost=1, atk=1, hp=1, keywords=["storm"])]
        env = make_env(hand0=cards)
        for _ in range(3):  # 首呼叫建快取、後續命中，結果相同
            _, hand, _, _, _ids = env.encode_structured_state(db)
            for i, c in enumerate(cards):
                expected = db.card_to_feature_vector(c)
                expected[0] = env._effective_cost(c) / 10.0
                np.testing.assert_array_equal(hand[i], expected)

    def test_cache_invalidation_on_mutation(self):
        db = synthetic_db()
        c = card("m", cost=3, atk=3, hp=4)
        env = make_env(hand0=[c])
        _, hand1, _, _, _ids = env.encode_structured_state(db)
        c["atk"] = 9
        c["keywords"].append("ward")
        c["cost"] = 7
        _, hand2, _, _, _ids = env.encode_structured_state(db)
        expected = db.card_to_feature_vector(c)
        expected[0] = env._effective_cost(c) / 10.0
        np.testing.assert_array_equal(hand2[0], expected)
        self.assertFalse(np.array_equal(hand1[0], hand2[0]))

    def test_cache_not_polluted_by_returned_array(self):
        db = synthetic_db()
        env = make_env(hand0=[card("p")])
        _, hand1, _, _, _ids = env.encode_structured_state(db)
        hand1[0, :] = 99.0
        _, hand2, _, _, _ids = env.encode_structured_state(db)
        self.assertFalse(np.any(hand2[0] == 99.0))

    def test_different_db_not_shared(self):
        c = card("q")
        env = make_env(hand0=[c])
        _, hand_real, _, _, _ids = env.encode_structured_state(
            synthetic_db())
        fake = types.SimpleNamespace(
            card_to_feature_vector=lambda _c: np.zeros(
                ITEM_DIM, dtype=np.float32))
        _, hand_fake, _, _, _ids = env.encode_structured_state(fake)
        self.assertTrue(np.all(hand_fake[0, 1:] == 0))
        self.assertFalse(np.all(hand_real[0, 1:] == 0))


class TestCloneEquivalence(unittest.TestCase):
    def test_clone_rng_sequence_identical_and_independent(self):
        env = make_env()
        env.rng.seed(1234)
        [env.rng.random() for _ in range(5)]
        clone = env.clone()
        seq_clone = [clone.rng.random() for _ in range(10)]
        seq_orig = [env.rng.random() for _ in range(10)]
        self.assertEqual(seq_clone, seq_orig)
        # 獨立：推進 clone 不影響原 env 後續序列
        [clone.rng.random() for _ in range(3)]
        clone2 = env.clone()
        self.assertEqual(clone2.rng.random(), env.rng.random())

    def test_clone_follower_fields_and_independence(self):
        f = Follower(card("f", keywords=["ward", "ambush"]))
        f.temp_keywords.append("drain")
        f.temp_buffs.append((1, 1))
        f.evolved = True
        env = make_env(board0=[f])
        clone = env.clone()
        cf = clone.boards[0][0]
        self.assertEqual(
            (cf.atk, cf.hp, cf.ward, cf.ambush, cf.evolved,
             cf.temp_keywords, cf.temp_buffs),
            (f.atk, f.hp, True, True, True, ["drain"], [(1, 1)]))
        cf.temp_keywords.append("bane")
        cf.hp -= 1
        self.assertEqual(f.temp_keywords, ["drain"])
        self.assertNotEqual(cf.hp, f.hp)

    def test_handcrafted_follower_fallback(self):
        f = Follower.__new__(Follower)
        f.card_id, f.name = "h", "h"
        f.atk, f.hp, f.max_hp = 2, 3, 5
        f.can_attack, f.can_face = True, False
        f.ward, f.bane, f.drain = True, False, False
        f.immune_turn, f.sevo_face = False, 0
        f.card_data = card("h", cost=2)
        clone = f.clone()
        self.assertFalse(clone.ambush)
        self.assertEqual(clone.temp_keywords, [])
        vec = f.to_feature_vector()
        self.assertEqual(vec[9], 0.0)
        self.assertAlmostEqual(float(vec[13]), 1.0 - 3 / 5,
                               places=6)

    def test_handcrafted_env_ensure_and_clone(self):
        env = make_env()
        del env._state_ready
        env.rng = None
        env.evidence_count = None
        env._ensure_state()
        self.assertIsNotNone(env.rng)
        self.assertEqual(env.evidence_count, [0, 0])
        env._ensure_state()  # 旗標快速路徑，不覆寫
        self.assertEqual(env.evidence_count, [0, 0])
        clone = env.clone()
        self.assertTrue(clone._state_ready)
        clone._ensure_state()
        self.assertEqual(clone.evidence_count, [0, 0])


class TestMetricAndCost(unittest.TestCase):
    def test_metric_all_names(self):
        env = make_env(
            board0=[Follower(card("w", keywords=["ward"]))],
            board1=[Follower(card("x")), Follower(card("y"))])
        env.max_hp_leader = [20, 20]
        expected = {
            "my_hp": 16, "opp_hp": 14, "my_hand": 0, "opp_hand": 2,
            "my_board": 1, "opp_board": 2, "my_board_count": 1,
            "opp_board_count": 2, "all_board_count": 3,
            "my_hand_count": 0, "opp_hand_count": 2,
            "my_graveyard": 5, "opp_graveyard": 7,
            "earth_sigils": 2, "combo_count": 1,
            "evidence_count": 3, "rally_count": 4,
            "rally_this_turn": 2, "fusion_count": 1,
            "max_pp": 6, "turn": 6, "opp_ward": 0, "my_ward": 1,
            "hp_missing": 4, "unknown_metric": 0, "": 0,
        }
        for name, want in expected.items():
            self.assertEqual(env._metric(name, 0), want, name)

    def test_effective_cost_cases(self):
        env = make_env()
        self.assertEqual(env._effective_cost(card(cost=4)), 4)
        c = card(cost=4)
        c["cost_reduction"] = 1
        c["cost_reduction_temp"] = 2
        self.assertEqual(env._effective_cost(c), 1)
        c2 = card(cost=1)
        c2["cost_reduction"] = 5
        self.assertEqual(env._effective_cost(c2), 0)  # 夾 0
        # set_cost 先行再扣減費/靜態減費（Step23 順序）
        v2 = {"branches": [
            {"trigger": "fanfare", "condition_type": "none",
             "condition_threshold": 0,
             "actions": [{"action_type": "set_cost_self",
                          "value": 6}]},
            {"trigger": "fanfare", "condition_type": "none",
             "condition_threshold": 0,
             "actions": [{"action_type": "cost_reduce_self",
                          "value": 2}]},
        ]}
        c3 = card(cost=9, v2=v2)
        c3["cost_reduction"] = 1
        self.assertEqual(env._effective_cost(c3), 3)  # 6-1-2
        # spellboost：有機制才扣
        sb_v2 = {"branches": [
            {"trigger": "fanfare", "condition_type": "spellboost",
             "condition_threshold": 1, "actions": []}]}
        c4 = card(cost=5, ctype="spell", v2=sb_v2)
        c4["spellboost_count"] = 2
        self.assertEqual(env._effective_cost(c4), 5)  # 門檻型增幅不減費
        c5 = card(cost=5, ctype="spell")
        c5["spellboost_count"] = 2
        self.assertEqual(env._effective_cost(c5), 5)


class TestFanfareFilterCache(unittest.TestCase):
    def _filtered_card(self, condition="none", threshold=0):
        v2 = {"branches": [{
            "trigger": "fanfare", "condition_type": condition,
            "condition_threshold": threshold,
            "actions": [{"action_type": "destroy_follower",
                         "target": "chosen_opp_follower",
                         "filter_cost_max": 3}]}]}
        return card("s", cost=2, ctype="spell",
                    target="opp_follower", v2=v2)

    def test_filtered_targets_repeated(self):
        foe_low = Follower(card("low", cost=2))
        foe_high = Follower(card("high", cost=6))
        env = make_env(hand0=[self._filtered_card()],
                       board1=[foe_low, foe_high])
        for _ in range(3):  # 快取命中結果不變
            mask = env.get_legal_mask()
            self.assertEqual(mask[0 * 13 + 2], 1.0)   # 低費可選
            self.assertEqual(mask[0 * 13 + 3], 0.0)   # 高費不可選
            self.assertEqual(mask[158], 1.0)

    def test_condition_state_change_not_cached(self):
        # 條件未滿足時不產生約束；狀態改變後約束生效，
        # 證明快取只存靜態結構、條件逐次評估。
        c = self._filtered_card(condition="combo", threshold=3)
        env = make_env(hand0=[c],
                       board1=[Follower(card("high", cost=6))])
        env.combo_count = [0, 0]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13 + 2], 1.0)
        env.combo_count = [3, 0]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13 + 2], 0.0)


class TestWriteFeatureVector(unittest.TestCase):
    def test_matches_old_formula(self):
        f = Follower(card("f", cost=12, atk=20, hp=3,
                          keywords=["storm", "ward", "drain",
                                    "ambush", "intimidate"]))
        f.max_hp = 6
        f.super_evolved = True
        f.untargetable = True
        f.cannot_attack = True
        f.double_attack = True
        f.immune_damage = True
        f.sevo_face = 5
        vec = f.to_feature_vector()
        expected = np.array([
            1.0, 15 / 12, 3 / 12, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0,
            1.0, 1.0, 1.0, (4 + 2 + 1) / 7, 0.5, 1.0, 1.0],
            dtype=np.float32)
        np.testing.assert_array_equal(vec, expected)


class TestTrainProgressAndBuffers(unittest.TestCase):
    def test_format_train_progress_eps_per_sec(self):
        line = format_train_progress(2, 5, 120.0, 300, steps=45)
        self.assertIn("訓練進度 2/5", line)
        self.assertIn("0.017 episodes/sec", line)
        self.assertIn("預估剩餘 180s", line)
        line0 = format_train_progress(0, 5, 0.0, 0)
        self.assertIn("0.000 episodes/sec", line0)

    def test_evaluate_buffer_reuse_equivalence(self):
        rng = np.random.RandomState(7)
        states = [(rng.rand(18).astype(np.float32),
                   rng.rand(9, 24).astype(np.float32),
                   rng.rand(5, 24).astype(np.float32),
                   rng.rand(5, 24).astype(np.float32))
                  for _ in range(3)]

        def forward(stacked):
            g, hm, mb, ob, _ids = stacked
            logits = np.repeat(g[:, :1], ACTION_SIZE, axis=1) \
                + hm.sum(axis=(1, 2))[:, None]
            return logits.astype(np.float32), \
                (mb.sum(axis=(1, 2)) + ob.sum(axis=(1, 2))
                 ).astype(np.float32)

        plain = evaluate_states_batch(forward, states)
        buffers = [None, None, None, None]
        first = evaluate_states_batch(forward, states[:1], buffers)
        reused = evaluate_states_batch(forward, states, buffers)
        np.testing.assert_array_equal(reused[0], plain[0])
        np.testing.assert_array_equal(reused[1], plain[1])
        self.assertEqual(first[0].shape, (1, ACTION_SIZE))

    def test_train_loop_reuses_evaluator(self):
        src = inspect.getsource(brain_mod.train_offline_v2)
        # Step54：主方仍重用 train_evaluator，league 歷史局
        # 對手改用凍結快照 opponent_evaluator（同樣重用物件）
        self.assertIn("train_evaluator = make_torch_evaluator", src)
        self.assertIn("else train_evaluator", src)
        self.assertIn("opponent_evaluator if _is_opponent_turn", src)
        self.assertIn("del buffer[:len(buffer) - REPLAY_BUFFER_CAP]", src)
        self.assertIn("episodes/sec", src)


class TestBenchTrainStub(unittest.TestCase):
    def test_bench_train_stub(self):
        result = bench_train_stub(episodes=2, sims=4, seed=1)
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["sims"], 4)
        self.assertFalse(result["includes_nn"])
        self.assertGreater(result["episodes_per_sec"], 0)
        self.assertGreater(result["avg_steps"], 0)

    def test_bench_micro_keys(self):
        micro = bench_micro(iters=50)
        for key in ("clone_us", "legal_mask_us", "encode_us",
                    "clone_step_us"):
            self.assertIn(key, micro)
            self.assertGreater(micro[key], 0)

    def test_legal_mask_deterministic(self):
        db = synthetic_db()
        env = bench_mod.synthetic_env(db)
        m1 = env.get_legal_mask()
        m2 = env.get_legal_mask()
        np.testing.assert_array_equal(m1, m2)
        self.assertEqual(m1.shape, (ACTION_SIZE,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
