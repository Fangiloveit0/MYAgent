"""Step 18 測試：建議品質與訓練強化。

執行：python3 tests/test_step18.py（在 step18/ 目錄下）
stub 模式同 test_step9。
"""
import contextlib
import json
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image, ImageDraw

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.cvtColor = lambda img, code: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        def __init__(self, bits):
            self.bits = tuple(bits)

        def __sub__(self, other):
            return sum(a != b for a, b in zip(self.bits, other.bits))

        def __str__(self):
            value = 0
            for b in self.bits:
                value = (value << 1) | int(b)
            return format(value, "016x")

    def phash(img, hash_size=8):
        small = img.convert("L").resize((hash_size, hash_size))
        pixels = list(small.getdata())
        mean = sum(pixels) / len(pixels)
        return FakeHash([p > mean for p in pixels])

    def hex_to_hash(text):
        value = int(text, 16)
        return FakeHash([(value >> (63 - i)) & 1 for i in range(64)])

    imagehash.phash = phash
    imagehash.hex_to_hash = hex_to_hash
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0),
    )
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore = qt_core
    pyqt6.QtGui = qt_gui
    pyqt6.QtWidgets = qt_widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)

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
    functional.softmax = lambda x, dim=-1: x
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
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

from bench import make_stub_evaluator, run_bench, synthetic_db, synthetic_env  # noqa: E402
from explain import annotate_action, format_reason, tag_action  # noqa: E402
from ismcts_config import (  # noqa: E402
    adapt_sims, clamp_sims, load_ismcts_config, recommend_sims,
    save_ismcts_config,
)
from module_1_database import (  # noqa: E402
    CardDatabase, board_query_fractions, score_board_candidates,
    stat_match_bonus,
)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_4_brain import TacticalBrainV2  # noqa: E402
from module_6_overlay import action_label_lines  # noqa: E402
from train_eval import (  # noqa: E402
    append_train_eval, evaluate_policies, is_regression,
    make_greedy_policy, make_random_policy,
)


def _card(cid, cost=2, atk=2, hp=2, **kw):
    card = {"id": cid, "name": f"卡{cid}", "class_id": 5,
            "cost": cost, "atk": atk, "hp": hp,
            "type": "follower", "target": "none",
            "keywords": [], "effects": {}}
    card.update(kw)
    return card


def _env():
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    env.turn, env.active = 6, 0
    env.hp = [16, 14]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.ep, env.sep = [2, 2], [2, 2]
    env.extra_pp_used = [False, False]
    env.combo_count = [0, 0]
    env.earth_sigils = [0, 0]
    env.graveyard = [0, 0]
    env.has_super_evolved = [False, False]
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.done, env.winner = False, -1
    env.last_illegal_action, env.illegal_count = None, 0
    return env


class TestTrainEval(unittest.TestCase):
    def test_random_vs_random_completes(self):
        deck = [_card(f"c{i}", cost=1 + i % 5, atk=2, hp=2)
                for i in range(40)]
        res = evaluate_policies(
            [deck], make_random_policy(random.Random(1)),
            make_random_policy(random.Random(2)), games=6, seed=7)
        self.assertEqual(res["games"], 6)
        self.assertEqual(res["wins"] + res["losses"] + res["draws"], 6)
        self.assertIsNotNone(res["winrate"])

    def test_greedy_policy_legal_and_eval(self):
        db = synthetic_db()
        decks = [[_card(f"d{i}", cost=1 + i % 4) for i in range(40)]]
        policy = make_greedy_policy(make_stub_evaluator(), db)
        env = synthetic_env(db)
        action = policy(env, 0)
        self.assertGreater(env.get_legal_mask()[action], 0)
        res = evaluate_policies(
            decks, policy, make_random_policy(random.Random(3)),
            games=4, seed=5)
        self.assertEqual(res["games"], 4)

    def test_illegal_policy_action_no_deadlock(self):
        deck = [_card(f"c{i}", cost=2) for i in range(40)]
        res = evaluate_policies(
            [deck], lambda env, p: 999,
            make_random_policy(random.Random(1)), games=2, seed=1,
            max_steps=50)
        self.assertEqual(res["games"], 2)

    def test_regression_threshold_and_min_games(self):
        # Step 21 B2 兩階段（Step 26C 校準）：30 局 <45%
        # 待加跑不判退步，累計 120 局總勝率 <43% 才判退步。
        self.assertFalse(is_regression(
            {"games": 30, "winrate": 0.40}))
        self.assertTrue(is_regression(
            {"games": 120, "winrate": 0.40}))
        self.assertFalse(is_regression(
            {"games": 20, "winrate": 0.50}))
        self.assertFalse(is_regression(
            {"games": 4, "winrate": 0.0}))
        self.assertFalse(is_regression(None))

    def test_append_train_eval_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train_eval.jsonl")
            append_train_eval({"episodes": 500, "regression": False},
                              path=path)
            append_train_eval({"episodes": 1000, "regression": True},
                              path=path)
            lines = open(path, encoding="utf-8").read().strip().splitlines()
            self.assertEqual(len(lines), 2)
            rec = json.loads(lines[1])
            self.assertEqual(rec["episodes"], 1000)
            self.assertIn("time", rec)

    def test_empty_decks_no_eval(self):
        res = evaluate_policies([], lambda e, p: 158,
                                lambda e, p: 158, games=10)
        self.assertEqual(res["games"], 0)
        self.assertIsNone(res["winrate"])


class TestAdaptiveSims(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp_sims(1), 4)
        self.assertEqual(clamp_sims(999), 64)
        self.assertEqual(clamp_sims("x"), 48)  # Step23 預設
        self.assertEqual(clamp_sims(20), 20)

    def test_recommend_scales_down_when_slow(self):
        # 20 sims 花 2000ms -> 目標 1000 留邊際約 9
        self.assertEqual(recommend_sims(2000, 20, 1000), 9)

    def test_recommend_scales_up_capped(self):
        # 很快時上調但至多 +50%
        self.assertEqual(recommend_sims(100, 20, 1000), 30)

    def test_recommend_invalid_keeps_current(self):
        self.assertEqual(recommend_sims(0, 20), 20)
        self.assertEqual(recommend_sims(None, 16), 16)

    def test_adapt_down_up_and_hold(self):
        self.assertLess(adapt_sims(20, 2000, 1000), 20)
        # Step 21 S1: 上調僅規劃步數 >=4
        self.assertGreater(
            adapt_sims(20, 300, 1000, planned_steps=5), 20)
        self.assertEqual(
            adapt_sims(20, 300, 1000, planned_steps=2), 20)
        self.assertEqual(adapt_sims(20, 800, 1000), 20)
        self.assertEqual(adapt_sims(4, 5000, 1000), 4)

    def test_config_roundtrip_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ismcts_config.json")
            self.assertEqual(load_ismcts_config(path)["sims"], 48)  # Step23 預設
            save_ismcts_config({"sims": 12, "source": "bench-real",
                                "measured_ms": 1500.0}, path=path)
            cfg = load_ismcts_config(path)
            self.assertEqual(cfg["sims"], 12)
            self.assertEqual(cfg["source"], "bench-real")
            open(path, "w").write("{broken")
            self.assertEqual(load_ismcts_config(path)["sims"], 48)  # Step23 預設

    def test_bench_writes_recommended_config(self):
        # Step 21 S2: stub 不寫設定；以假真實模型量測驗證寫入路徑，
        # 推薦以 p95（2000ms）計算。
        import bench as bench_mod
        orig = bench_mod.bench_real_model
        bench_mod.bench_real_model = lambda iters=5, sims=20: {
            "n": iters, "median_ms": 500.0, "p95_ms": 2000.0,
            "min_ms": 400.0, "max_ms": 2100.0, "avg_steps": 5.0,
            "sims": sims, "device": "cpu", "weights_loaded": False}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "ismcts_config.json")
                result = run_bench(iters=2, sims=20, write_config=True,
                                   config_path=path)
                self.assertIn("recommended_sims", result)
                self.assertTrue(result["config_written"])
                cfg = load_ismcts_config(path)
                self.assertEqual(cfg["sims"],
                                 result["recommended_sims"])
                self.assertEqual(cfg["source"], "bench-real")
                self.assertEqual(cfg["measured_ms"], 2000.0)
        finally:
            bench_mod.bench_real_model = orig

    def test_plan_adapts_sims_after_slow_plan(self):
        db = synthetic_db()
        brain = object.__new__(TacticalBrainV2)
        brain.db, brain.model, brain.device = db, None, None
        brain.sims, brain.target_ms = 20, 0.001  # 極小目標必超時
        from bench import _StubBelief
        actions, _ = brain.plan_turn_safe(
            synthetic_env(db), _StubBelief(db), num_trees=2,
            evaluator=make_stub_evaluator())
        self.assertLess(brain.sims, 20)
        self.assertIsNotNone(brain.last_plan_ms)
        self.assertTrue(actions)


class TestExplain(unittest.TestCase):
    def test_lethal_tag(self):
        before, after = _env(), _env()
        before.hp, after.hp = [16, 3], [16, 0]
        self.assertIn("斬殺", tag_action(before, 127, after))

    def test_removal_and_face_tags(self):
        before, after = _env(), _env()
        before.boards[1] = [Follower(_card("a", atk=2, hp=2),
                                     summon_sick=False)]
        after.boards[1] = []
        after.hp = [16, 12]
        tags = tag_action(before, 127, after)
        self.assertIn("解場", tags)
        self.assertIn("打臉", tags)

    def test_develop_ward_draw_tags(self):
        before, after = _env(), _env()
        ward = _card("w", keywords=["ward"])
        before.hands[0] = [ward]
        after.boards[0] = [Follower(ward, summon_sick=True)]
        after.hands[0] = [_card("x"), _card("y")]
        tags = tag_action(before, 0, after)
        self.assertIn("鋪場", tags)
        self.assertIn("守護", tags)

    def test_evolve_and_end_turn_tags(self):
        env = _env()
        self.assertIn("進化", tag_action(env, 117, env))
        self.assertIn("超進化", tag_action(env, 122, env))
        self.assertIn("結束回合", tag_action(env, 158, env))

    def test_format_reason_and_annotate(self):
        self.assertEqual(format_reason(["解場"], 62.0, 3.5),
                         "解場 勝率62.0%(+3.5)")
        self.assertEqual(format_reason([], 50.0), "勝率50.0%")
        info = annotate_action({"label": "x"}, _env(), 158, _env(),
                               55.0, 50.0)
        self.assertEqual(info["win_prob_delta"], 5.0)
        self.assertIn("結束回合", info["tags"])

    def test_plan_actions_have_reason(self):
        db = synthetic_db()
        brain = object.__new__(TacticalBrainV2)
        brain.db, brain.model, brain.device = db, None, None
        brain.sims, brain.target_ms = 8, 100000.0
        from bench import _StubBelief
        actions, win_prob = brain.plan_turn_safe(
            synthetic_env(db), _StubBelief(db), num_trees=2,
            evaluator=make_stub_evaluator(), sims=8)
        self.assertTrue(actions)
        for act in actions:
            self.assertIn("tags", act)
            self.assertIn("reason", act)
            self.assertIn("勝率", act["reason"])
        self.assertEqual(actions[0]["win_prob"], win_prob)

    def test_overlay_label_lines(self):
        self.assertEqual(
            action_label_lines({"label": "[1] 打出：x",
                                "reason": "鋪場 勝率55.0%"}),
            ["[1] 打出：x", "鋪場 勝率55.0%"])
        self.assertEqual(action_label_lines({"label": "y"}), ["y"])


class TestBoardIdentify(unittest.TestCase):
    def test_board_fractions_cover_shifts(self):
        fracs = board_query_fractions()
        self.assertGreaterEqual(len(fracs), 6)
        self.assertIn((0.18, 0.22, 0.82, 0.76), fracs)
        for fx1, fy1, fx2, fy2 in fracs:
            self.assertTrue(0 <= fx1 < fx2 <= 1)
            self.assertTrue(0 <= fy1 < fy2 <= 1)

    def test_stat_bonus_exact_evo_and_mismatch(self):
        card = _card("a", atk=2, hp=3, evo_atk=4, evo_life=5)
        self.assertEqual(stat_match_bonus(card, 2, 3), -6.0)
        self.assertEqual(stat_match_bonus(card, 4, 5), -6.0)
        self.assertEqual(stat_match_bonus(card, 2, 1), -3.0)
        self.assertEqual(stat_match_bonus(card, 5, 2), -1.5)
        self.assertEqual(stat_match_bonus(card, 1, 1), 4.0)
        self.assertEqual(stat_match_bonus(card, None, None), 0.0)
        self.assertEqual(stat_match_bonus(card, None, None, 2), -2.0)
        self.assertEqual(stat_match_bonus(card, None, None, 7), 3.0)

    def test_score_candidates_excludes_spells_and_reranks(self):
        ranked = [
            {"id": "spell1", "name": "法術", "dist": 2,
             "card": _card("spell1", type="spell", atk=0, hp=0)},
            {"id": "wrong", "name": "錯卡", "dist": 6,
             "card": _card("wrong", atk=5, hp=5)},
            {"id": "right", "name": "正卡", "dist": 9,
             "card": _card("right", atk=2, hp=3)},
        ]
        scored = score_board_candidates(ranked, ocr_atk=2, ocr_hp=3)
        self.assertEqual([s["id"] for s in scored], ["right", "wrong"])
        self.assertEqual(scored[0]["adj_dist"], 3.0)

    def _db_with_hashes(self):
        import imagehash
        from PIL import Image, ImageDraw
        db = object.__new__(CardDatabase)
        db.db_path = ""
        cards = {}
        # 兩張插畫不同的從者 + 一張同插畫法術（應被排除）
        for cid, color, ctype, atk, hp in (
                ("f1", (220, 30, 30), "follower", 3, 3),
                ("f2", (30, 30, 220), "follower", 5, 5),
                ("s1", (220, 30, 30), "spell", 0, 0)):
            cards[cid] = _card(cid, atk=atk, hp=hp, type=ctype)
            img = Image.new("RGB", (190, 220), color)
            draw = ImageDraw.Draw(img)
            draw.ellipse([40, 30, 150, 140], fill=(240, 240, 240))
            from module_1_database import crop_art_region
            cards[cid]["_img"] = img
            cards[cid]["phash"] = str(imagehash.phash(
                crop_art_region(img), hash_size=8))
        db.cards = cards
        db.hash_index = [
            (cid, imagehash.hex_to_hash(c["phash"]), c)
            for cid, c in cards.items()]
        return db

    def test_identify_board_crop_with_stats(self):
        db = self._db_with_hashes()
        img = np.asarray(db.cards["f1"]["_img"])[:, :, ::-1].copy()
        found = db.identify_board_crop_detailed(
            img, ocr_atk=3, ocr_hp=3)
        self.assertIsNotNone(found)
        self.assertEqual(found["card"]["id"], "f1")
        self.assertLess(found["stat_bonus"], 0)

    def test_identify_board_crop_unknown_when_far(self):
        db = self._db_with_hashes()
        rng = np.random.RandomState(0)
        noise = rng.randint(0, 255, (220, 190, 3), dtype=np.uint8)
        found = db.identify_board_crop_detailed(
            noise, ocr_atk=9, ocr_hp=9)
        # 噪聲圖不應被亂猜（距離或 margin 門檻擋下）
        if found is not None:
            self.assertLessEqual(found["dist"], 14)
            self.assertLess(found["stat_bonus"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
