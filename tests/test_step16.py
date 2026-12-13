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



# ---- Step 16 ----
import glob
import re
from collections import Counter
from startup_check import check_startup, format_startup_report

META_DIR = os.path.join(SRC, "meta_decks")


def acts(compiled):
    return [a for br in compiled["branches"] for a in br["actions"]]


def card(cid="1", cost=1, typ="follower", **kw):
    d = {"id": cid, "name": f"卡{cid}", "cost": cost, "atk": 2, "hp": 2,
         "type": typ, "target": "none", "keywords": [], "effects": {}}
    d.update(kw)
    return d


class TestMetaDecks16(unittest.TestCase):
    def test_fourteen_decks_total_40(self):
        files = sorted(glob.glob(os.path.join(META_DIR, "[0-9][0-9]_*.txt")))
        self.assertEqual(len(files), 14)
        for f in files:
            total = 0
            for line in open(f, encoding="utf-8"):
                m = re.search(r"x(\d+)\s*$", line.strip())
                if m and not line.startswith("#"):
                    total += int(m.group(1))
                    self.assertLessEqual(int(m.group(1)), 3, f)
            self.assertEqual(total, 40, f)

    def test_draft_priors_sum_one_and_totals(self):
        draft = json.load(open(os.path.join(
            META_DIR, "meta_archetypes_draft.json"), encoding="utf-8"))
        self.assertEqual(sum(len(v) for v in draft.values()), 14)
        for cid, archs in draft.items():
            self.assertAlmostEqual(sum(a["prior"] for a in archs), 1.0,
                                   places=6, msg=cid)
            for a in archs:
                self.assertEqual(sum(c["count"] for c in a["deck_cards"]), 40,
                                 a["name"])


class TestGeminiFixes16(unittest.TestCase):
    def make_env(self):
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        env.turn, env.active = 3, 0
        env.hp, env.max_pp, env.cur_pp = [20, 20], [3, 0], [3, 0]
        env.ep, env.sep = [2, 2], [2, 2]
        env.extra_pp_used = [False, False]
        env.combo_count, env.earth_sigils = [0, 0], [0, 0]
        env.graveyard, env.has_super_evolved = [0, 0], [False, False]
        env.hands, env.decks, env.boards = [[], []], [[], []], [[], []]
        env.done, env.winner = False, -1
        env.last_illegal_action, env.illegal_count = None, 0
        return env

    def test_buff_all_ally_compile_and_sim(self):
        compiled = compile_with_local_heuristic(
            "入場曲 自己的全體從者獲得+1/+1。")
        types_ = [a["action_type"] for a in acts(compiled)]
        self.assertIn("buff_all_ally", types_)
        self.assertNotIn("buff_ally", types_)
        env = self.make_env()
        env.boards[0] = [Follower(card("a")), Follower(card("b"))]
        env.hands[0] = [card("c", cost=1, effects_v2=compiled)]
        self.assertTrue(env.step(0))
        self.assertEqual([f.atk for f in env.boards[0]], [3, 3, 3])

    def test_skip_validation_hot_path(self):
        env = self.make_env()
        env.hands[0] = [card("a", cost=1)]
        self.assertTrue(env.step(0, skip_validation=True))
        self.assertEqual(len(env.boards[0]), 1)
        # 外部路徑仍驗證
        env2 = self.make_env()
        env2.hands[0] = [card("a", cost=9)]
        self.assertFalse(env2.step(0))

    def test_belief_class_mismatch_fallback(self):
        belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
        belief.db = type("DB", (), {"cards": {
            "9": card("9", class_id=6), "0": card("0", class_id=0)}})()
        belief.all_archetypes = {}
        belief.active_class_id = "2"
        belief.exposed_cards = Counter()
        belief.known_hand_tokens = []
        belief._prev_board_counter = Counter()
        import threading as _t
        belief._lock = _t.RLock()
        belief.record_opponent_card("0")   # 中立不觸發
        self.assertEqual(belief.active_class_id, "2")
        belief.record_opponent_card("9")
        # Step 24 取代 Step 16 的 unknown 重置：曝光證據多數
        # （主教）直接設定職業並標記不確定，不再停留 prior。
        self.assertEqual(belief.active_class_id, "6")
        self.assertTrue(belief.class_uncertain)
        self.assertEqual(belief.class_source, "exposed_cards")

    def test_degraded_banner_and_weights_only(self):
        with tempfile.TemporaryDirectory() as d:
            results = check_startup(
                cards_path=os.path.join(d, "c.json"),
                meta_path=os.path.join(d, "m.json"),
                decks_dir=os.path.join(d, "decks"),
                weights_path=os.path.join(d, "w.pt"))
            text = "\n".join(format_startup_report(results))
            self.assertIn("降級模式", text)
            self.assertIn("品質不可信", text)
        src = open(os.path.join(SRC, "module_4_brain.py"),
                   encoding="utf-8").read()
        self.assertNotIn("weights_only=False", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
