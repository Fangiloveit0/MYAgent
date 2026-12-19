"""Step36 架構優化測試：io_utils 原子寫入/備份回退、FastRNG、
belief fallback 懶建、感知手牌張數傳入/換牌空位跳過、契約不變。
執行：python3 tests/test_step36.py（在 step36/ 目錄下）
"""
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

# 無 cv2/httpx/PIL/imagehash/PyQt6/rapidocr 環境 stub（比照既有測試）
for _name in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_qt = types.ModuleType("PyQt6")
_qtw = types.ModuleType("PyQt6.QtWidgets")
_qtw.QApplication = object
sys.modules.setdefault("PyQt6", _qt)
sys.modules.setdefault("PyQt6.QtWidgets", _qtw)
_ro = types.ModuleType("rapidocr_onnxruntime")
_ro.RapidOCR = object
sys.modules.setdefault("rapidocr_onnxruntime", _ro)

from io_utils import atomic_write_json, read_json_with_backup  # noqa: E402
from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM  # noqa: E402


class TestIoUtils(unittest.TestCase):
    def test_atomic_write_and_backup(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", "x.json")
            atomic_write_json(p, {"a": 1})
            self.assertEqual(json.load(open(p, encoding="utf-8")),
                             {"a": 1})
            atomic_write_json(p, {"a": 2}, backup=True)
            self.assertEqual(json.load(open(p, encoding="utf-8")),
                             {"a": 2})
            self.assertEqual(
                json.load(open(p + ".bak", encoding="utf-8")),
                {"a": 1})
            # 無 temp 殘留
            self.assertEqual(
                [f for f in os.listdir(os.path.dirname(p))
                 if f.startswith(".tmp-")], [])

    def test_failed_write_keeps_original(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            atomic_write_json(p, {"a": 1})
            with self.assertRaises(TypeError):
                atomic_write_json(p, {"a": object()})
            self.assertEqual(json.load(open(p, encoding="utf-8")),
                             {"a": 1})

    def test_read_backup_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            atomic_write_json(p, {"a": 1})
            atomic_write_json(p, {"a": 2}, backup=True)
            data, src = read_json_with_backup(p)
            self.assertEqual((data, src), ({"a": 2}, "main"))
            open(p, "w").write("{broken")
            data, src = read_json_with_backup(p)
            self.assertEqual((data, src), ({"a": 1}, "backup"))
            open(p + ".bak", "w").write("{broken")
            with self.assertRaises(ValueError):
                read_json_with_backup(p)


class TestFastRNG(unittest.TestCase):
    def test_deterministic_and_clone_independent(self):
        from module_2_simulator import FastRNG, SVHeadlessEnv
        a, b = FastRNG(7), FastRNG(7)
        self.assertEqual([a.random() for _ in range(5)],
                         [b.random() for _ in range(5)])
        c = a.clone()
        self.assertEqual([c.random() for _ in range(3)],
                         [a.random() for _ in range(3)])
        # clone 後互不干擾：c 推進不影響 a 的下一個值預期
        d = a.clone()
        [c.random() for _ in range(10)]
        self.assertEqual(d.random(), a.random())

    def test_sample_shuffle_randrange(self):
        from module_2_simulator import FastRNG
        r = FastRNG(42)
        s = r.sample(range(10), 4)
        self.assertEqual(len(set(s)), 4)
        self.assertTrue(all(0 <= x < 10 for x in s))
        lst = list(range(20))
        r.shuffle(lst)
        self.assertEqual(sorted(lst), list(range(20)))
        self.assertTrue(all(0 <= r.randrange(6) < 6
                            for _ in range(200)))
        with self.assertRaises(ValueError):
            r.randrange(0)

    def test_env_clone_rng_sequence(self):
        from module_2_simulator import SVHeadlessEnv
        card = {"id": "1", "name": "x", "cost": 1, "atk": 1,
                "hp": 1, "type": "follower"}
        env = SVHeadlessEnv([dict(card) for _ in range(40)],
                            [dict(card) for _ in range(40)], seed=9)
        clone = env.clone()
        self.assertEqual([clone.rng.random() for _ in range(5)],
                         [env.rng.random() for _ in range(5)])

    def test_contract_shapes(self):
        from module_2_simulator import SVHeadlessEnv
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM, ITEM_DIM),
                         (246, 32, 24))
        card = {"id": "1", "name": "x", "cost": 1, "atk": 1,
                "hp": 1, "type": "follower", "keywords": [],
                "effects": {}}
        env = SVHeadlessEnv([dict(card) for _ in range(40)],
                            [dict(card) for _ in range(40)], seed=1)

        class FakeDB:
            def card_to_feature_vector(self, c):
                import numpy as np
                return np.zeros(16, dtype=np.float32)
        g, hand, my_b, opp_b, _ids = env.encode_structured_state(FakeDB())
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my_b.shape, (5, 24))
        self.assertEqual(opp_b.shape, (5, 24))
        self.assertEqual(env.get_legal_mask().shape, (160,))


class TestBeliefLazyFallback(unittest.TestCase):
    def test_fallback_not_built_when_posts_ok(self):
        # 直接驗證原始碼懶建結構 + 行為：posts 正常且 pool 滿
        # 40 時不呼叫 deck_cards
        import module_3_belief_tracker as bt
        tracker = bt.OpponentBeliefTracker.__new__(
            bt.OpponentBeliefTracker)
        calls = []

        class FakeDB:
            cards = {str(i): {"id": str(i)} for i in range(50)}

            def deck_cards(self, class_id=None):
                calls.append(class_id)
                return [{"id": "0"}]
        tracker.db = FakeDB()
        tracker.active_class_id = "2"
        tracker.exposed_cards = {}
        tracker.known_hand_tokens = []
        arch = {"name": "t", "deck_ids": [str(i % 50)
                                          for i in range(40)]}
        tracker._deck_counter = lambda a: __import__(
            "collections").Counter(a["deck_ids"])
        pool = tracker._sample_hidden_pool_locked(
            posts=[(arch, 1.0)])
        self.assertEqual(len(pool), 40)
        self.assertEqual(calls, [])  # 未掃全池
        # 無後驗才建 fallback
        pool2 = tracker._sample_hidden_pool_locked(posts=[])
        self.assertEqual(len(calls), 1)
        self.assertTrue(pool2)


class TestPerceptionOptimizations(unittest.TestCase):
    def test_hand_count_info_skips_recount(self):
        import inspect
        import module_5_perception as mp
        sig = inspect.signature(
            mp.ScreenPerception.extract_all_hand_cards)
        self.assertIn("hand_count_info", sig.parameters)
        src = inspect.getsource(
            mp.ScreenPerception._background_tick_locked)
        self.assertIn('_kw["hand_count_info"]', src)
        snap = inspect.getsource(
            mp.ScreenPerception._capture_full_snapshot_locked)
        self.assertEqual(snap.count("get_legal_mask()"), 1)

    def test_mulligan_empty_skips_identify(self):
        import inspect
        import module_5_perception as mp
        src = inspect.getsource(
            mp.ScreenPerception.identify_mulligan_slots)
        self.assertIn('occupancy == "empty"', src)
        self.assertIn("empty_stats", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
