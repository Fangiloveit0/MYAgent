"""Step 14 測試：品質與穩定性強化。

執行：python3 tests/test_step13.py（在 step14/ 目錄下）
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

_pydantic = types.ModuleType("pydantic")
class _BaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
_pydantic.BaseModel = _BaseModel
_pydantic.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _pydantic)



from build_meta import (  # noqa: E402
    build_name_index, fuzzy_name_candidates, has_kana, map_draft,
    pick_card_id, validate_mapped,
)
from module_1_database import normalize_card_name, parse_raw_card  # noqa: E402
from module_3_belief_tracker import parse_deck_text  # noqa: E402


def _card(cid, name, class_id=1, name_ja=None, **kw):
    card = {"id": cid, "name": name, "class_id": class_id,
            "cost": 1, "atk": 1, "hp": 1, "type": "follower", **kw}
    if name_ja:
        card["name_ja"] = name_ja
    return card


def _draft():
    # 兩種卡各 20 張份額改以 3+... 組成 40：13 種 x3 + 1 種 x1
    entries = [{"name_ja": f"テストカード{i}", "count": 3,
                "card_id": None, "status": "待對應 card_id"}
               for i in range(13)]
    entries.append({"name_ja": "制限カード", "count": 1,
                    "card_id": None, "status": "待對應 card_id"})
    return {"1": [{"name": "Test Forest", "prior": 1.0,
                   "deck_ids": [], "deck_cards": entries}]}


def _cards():
    cards = {}
    for i in range(13):
        cid = str(10100000 + i)
        cards[cid] = _card(cid, f"測試卡{i}", name_ja=f"テストカード{i}")
    cards["10199910"] = _card("10199910", "限制卡",
                              name_ja="制限カード",
                              deck_enabled_num=1)
    return cards



import threading
from compile_effects_llm import compile_with_local_heuristic, effects_coverage
from module_2_simulator import SVHeadlessEnv, Follower
from module_3_belief_tracker import OpponentBeliefTracker
from module_4_brain import (lr_for_episode, deck_pair_indices,
                            checkpoint_path, TacticalBrainV2)
from module_7_calibrator import format_diag_summary
from config import ACTION_SIZE, GLOBAL_DIM


def acts(compiled):
    return [a for br in compiled["branches"] for a in br["actions"]]


def card(cid="1", cost=1, typ="follower", **kw):
    d = {"id": cid, "name": f"卡{cid}", "cost": cost, "atk": 2, "hp": 2,
         "type": typ, "target": "none", "keywords": [], "effects": {}}
    d.update(kw)
    return d


class TestEffects14(unittest.TestCase):
    def test_chinese_numerals_and_multi(self):
        c = compile_with_local_heuristic("入場曲 抽兩張卡片。抽取1張卡片。")
        self.assertEqual([a["value"] for a in acts(c) if a["action_type"] == "draw"], [2, 1])
        self.assertFalse(c["needs_llm"])

    def test_damage_variants(self):
        c = compile_with_local_heuristic("對敵方全體從者造成3點傷害。對敵方主戰者造成2點傷害。")
        types = [(a["action_type"], a["value"]) for a in acts(c)]
        self.assertIn(("dmg_all_opp", 3), types)
        self.assertIn(("dmg_face", 2), types)
        c2 = compile_with_local_heuristic("謝幕曲 給予隨機1個敵方從者4點傷害。")
        self.assertEqual(c2["branches"][0]["trigger"], "last_words")
        self.assertEqual(acts(c2)[0]["action_type"], "dmg_follower")

    def test_heal_ramp_buff_keyword_summon(self):
        c = compile_with_local_heuristic(
            "入場曲 自己的主戰者回復3點生命值。使自己的PP最大值增加1。"
            "給予自己的全體從者+1/+1並獲得【守護】。召喚2個2/2的衍生物。")
        types = [a["action_type"] for a in acts(c)]
        for t in ("heal", "ramp", "buff_all_ally", "gain_keyword", "summon_follower"):  # Step16 全體增益獨立
            self.assertIn(t, types)
        # Step22: gain_keyword 已有全體 target，不再標 needs_llm
        self.assertFalse(c["needs_llm"])

    def test_unexpressible_still_needs_llm(self):
        # Step22: 自傷/全體破壞/回復PP/召喚HP 已支援；身材未知仍標記
        for text in ("入場曲 給予自己的主戰者2點傷害。",
                     "破壞所有敵方從者。",
                     "入場曲 回復2點PP。",
                     "入場曲 召喚1個3/5的衍生物。"):
            self.assertFalse(compile_with_local_heuristic(text)["needs_llm"], text)
        self.assertTrue(compile_with_local_heuristic(
            "召喚1個「鋼鐵巨像」。")["needs_llm"])

    def test_coverage_improves(self):
        cards = [{"skill_text": t} for t in (
            "入場曲 抽兩張卡片。", "對敵方全體從者造成2點傷害。",
            "守護", "入場曲 將這張卡複製到手牌。")]
        cov = effects_coverage(cards)
        # Step22: 複製已支援，四張全解析
        self.assertEqual(cov["fully_parsed"], 4)
        self.assertEqual(cov["needs_llm"], 0)


class TestSimulatorLegality(unittest.TestCase):
    def make_env(self):
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        env.turn, env.active = 1, 0
        env.hp, env.max_pp, env.cur_pp = [20, 20], [1, 0], [1, 0]
        env.ep, env.sep = [2, 2], [2, 2]
        env.extra_pp_used = [False, False]
        env.combo_count, env.earth_sigils = [0, 0], [0, 0]
        env.graveyard, env.has_super_evolved = [0, 0], [False, False]
        env.hands = [[card("a", cost=5)], []]
        env.decks = [[], []]
        env.boards = [[], []]
        env.done, env.winner = False, -1
        env.last_illegal_action, env.illegal_count = None, 0
        return env

    def test_illegal_noop(self):
        env = self.make_env()
        self.assertFalse(env.step(0))          # 費用不足
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.cur_pp[0], 1)
        self.assertEqual(env.illegal_count, 1)
        self.assertFalse(env.step(159))
        self.assertFalse(env.step(999))
        self.assertFalse(env.step("x"))
        self.assertFalse(env.step(127))        # 無攻擊者
        self.assertFalse(env.step(117))        # 無從者/回合不足

    def test_legal_step_returns_true(self):
        env = self.make_env()
        env.hands[0] = [card("a", cost=1)]
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.boards[0]), 1)
        self.assertTrue(env.step(158))

    def test_validate_reason(self):
        env = self.make_env()
        ok, reason = env.validate_action(0)
        self.assertFalse(ok)
        self.assertIn("非法", reason)
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM), (165, 18))


class TestThreading(unittest.TestCase):
    def test_belief_concurrent_record(self):
        belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
        belief.db = type("DB", (), {"cards": {"1": card("1")}})()
        belief.all_archetypes = {"2": [{"name": "A", "prior": 1.0,
                                        "deck_ids": ["1"] * 3 + ["x"] * 37}]}
        belief.active_class_id = "2"
        from collections import Counter
        belief.exposed_cards = Counter()
        belief.known_hand_tokens = []
        belief._prev_board_counter = Counter()
        belief._lock = threading.RLock()
        threads = [threading.Thread(target=belief.observe_opponent_board,
                                     args=(["1"],)) for _ in range(10)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        snap = belief.snapshot_state()
        self.assertLessEqual(snap["exposed_cards"].get("1", 0), 3)
        self.assertEqual(snap["posteriors"][0][0], "A")


class TestTrainHelpers(unittest.TestCase):
    def test_lr_decay(self):
        self.assertAlmostEqual(lr_for_episode(1e-3, 1, 100), 1e-3)
        self.assertLess(lr_for_episode(1e-3, 100, 100), 2e-4)
        self.assertGreater(lr_for_episode(1e-3, 50, 100),
                           lr_for_episode(1e-3, 100, 100))

    def test_deck_pair_rotation_covers(self):
        pairs = [deck_pair_indices(ep, 8) for ep in range(1, 65)]
        self.assertTrue(all(i != j for i, j in pairs))
        self.assertEqual({i for i, _ in pairs}, set(range(8)))
        self.assertGreater(len(set(pairs)), 20)

    def test_checkpoint_path(self):
        self.assertTrue(checkpoint_path("/tmp/w.pt").endswith(".checkpoint.pt"))


class TestDiagSummary(unittest.TestCase):
    def test_summary_lines(self):
        db = type("DB", (), {"cards": {"1": {"skill_text": "入場曲 抽1張卡片。"}}})()
        belief = type("B", (), {"snapshot_state": lambda self: {
            "active_class_id": "5", "exposed_cards": {"1": 2},
            "posteriors": [("中速夜魔", 0.8), ("其他", 0.2)]}})()
        text = "\n".join(format_diag_summary(db, belief))
        self.assertIn("覆蓋率", text)
        self.assertIn("中速夜魔 80.0%", text)
        self.assertIn("已曝光: 2 張", text)

    def test_summary_degrades(self):
        text = "\n".join(format_diag_summary(None, None))
        self.assertIn("無卡片資料庫", text)


class TestPlanBoxShift(unittest.TestCase):
    def test_hand_boxes_shift_after_play(self):
        import module_4_brain as brain_mod
        env = TestSimulatorLegality().make_env()
        env.cur_pp[0] = env.max_pp[0] = 10
        env.hands[0] = [card("a", cost=1), card("b", cost=1)]
        env.decks = [[card("x")], [card("y")]]
        brain = TacticalBrainV2.__new__(TacticalBrainV2)
        brain.db, brain.model, brain.device = None, None, "cpu"
        calls = {"n": 0}
        orig = brain_mod.run_parallel_determinized_trees
        def fake(sim_env, model, db, device, pools, sims=20, evaluator=None):
            import numpy as np
            pi = np.zeros(ACTION_SIZE, dtype=np.float32)
            # 兩步都打目前手牌第 0 格
            pi[0] = 1.0
            calls["n"] += 1
            return [(pi, 0.0)]
        brain_mod.run_parallel_determinized_trees = fake
        try:
            belief = type("B", (), {"sample_hidden_pool": lambda self: []})()
            boxes = [(0.0, 0.0, 0.1, 0.1), (0.2, 0.0, 0.3, 0.1)]
            actions, _ = brain.plan_turn_safe(env, belief, boxes, num_trees=1)
        finally:
            brain_mod.run_parallel_determinized_trees = orig
        self.assertGreaterEqual(len(actions), 2)
        self.assertEqual(actions[0]["box"], boxes[0])
        # 第二步打原第 2 張，框應為原 boxes[1] 而非過期的 boxes[0]
        self.assertEqual(actions[1]["box"], boxes[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
