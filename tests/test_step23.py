"""Step 23 測試：使用者牌組訓練配對、sims 預設、match-report。"""
import contextlib, json, os, sys, tempfile, types, unittest
import numpy as np
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))
for _m in ("cv2", "httpx", "imagehash", "rapidocr_onnxruntime"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
try:
    import pydantic  # noqa
except ModuleNotFoundError:
    s = types.ModuleType("pydantic")
    class _BM:
        def __init__(self, **k): self.__dict__.update(k)
        def model_dump(self): return dict(self.__dict__)
    s.BaseModel = _BM
    s.Field = lambda default=None, default_factory=None, description="": default_factory() if default_factory else default
    sys.modules["pydantic"] = s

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

from ismcts_config import DEFAULT_SIMS, DEFAULT_TARGET_MS, default_config
from match_report import format_match_report, load_match_records, summarize_matches


class TestSimsDefault(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(DEFAULT_SIMS, 48)
        self.assertEqual(DEFAULT_TARGET_MS, 500.0)
        self.assertEqual(default_config()["sims"], 48)


class TestMatchReport(unittest.TestCase):
    def recs(self):
        return [
            {"result": "win", "final_turn": 8, "opp_archetypes": [{"name": "跳費龍", "prob": .8}],
             "recognition": {"high": 10, "low": 2}, "analysis_avg_ms": 100},
            {"result": "lose", "final_turn": 10, "opp_archetypes": [{"name": "跳費龍", "prob": .6}],
             "recognition": {"high": 5}, "analysis_avg_ms": 200},
            {"result": "unknown", "opp_archetypes": [], "recognition": {}},
        ]
    def test_summary(self):
        s = summarize_matches(self.recs())
        self.assertEqual((s["total"], s["win"], s["lose"], s["unknown"]), (3, 1, 1, 1))
        self.assertEqual(s["winrate"], 0.5)
        self.assertEqual(s["opp_archetypes"][0], ("跳費龍", 2))
        self.assertEqual(s["recognition"]["high"], 15)
        self.assertEqual(s["analysis_avg_ms"], 150.0)
        self.assertIn("已判定勝率 50.0%", format_match_report(s))
    def test_empty_and_bad_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.recs()[0]) + "\nnot json\n\n")
            recs, bad = load_match_records(p)
            self.assertEqual((len(recs), bad), (1, 1))
            self.assertEqual(load_match_records(p + ".none"), ([], 0))
        self.assertIn("尚無對局紀錄", format_match_report(summarize_matches([])))


class TestUserDeck(unittest.TestCase):
    def test_load_user_deck_japanese_names(self):
        from module_4_brain import load_user_deck
        cards = {}
        # 以 nai_deck.txt 16 種卡名建假卡池（name_ja）
        names = []
        with open(os.path.join(SRC, "examples", "nai_deck.txt"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    names.append(line.rsplit(" x", 1)[0])
        for i, n in enumerate(names):
            cid = str(10000000 + i)
            cards[cid] = {"id": cid, "name": f"中文{i}", "name_ja": n,
                          "type": "follower", "cost": 1, "atk": 1, "hp": 1,
                          "class_id": 2, "is_token": False}
        db = types.SimpleNamespace(cards=cards)
        deck, warns = load_user_deck(db)
        self.assertEqual(warns, [])
        self.assertEqual(len(deck), 40)
    def test_missing_file_warns(self):
        from module_4_brain import load_user_deck
        deck, warns = load_user_deck(types.SimpleNamespace(cards={}),
                                     path="/nonexistent/nai.txt")
        self.assertIsNone(deck); self.assertTrue(warns)




class TestGeminiFixes(unittest.TestCase):
    def env(self):
        from module_2_simulator import SVHeadlessEnv
        e = SVHeadlessEnv.__new__(SVHeadlessEnv)
        e.turn, e.active = 3, 0
        e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
        e.ep, e.sep = [2, 2], [2, 2]
        e.extra_pp_used = [False, False]
        e.combo_count, e.earth_sigils = [0, 0], [0, 0]
        e.graveyard, e.has_super_evolved = [0, 0], [False, False]
        e.hands, e.boards = [[], []], [[], []]
        e.decks = [[{"id": "d", "name": "d", "type": "follower", "cost": 1, "atk": 1, "hp": 1}] * 5,
                   [{"id": "e", "name": "e", "type": "follower", "cost": 1, "atk": 1, "hp": 1}] * 5]
        e.done, e.winner = False, -1
        e.last_illegal_action, e.illegal_count = None, 0
        e._ensure_state()
        return e

    def test_unknown_condition_false_and_pp_lock(self):
        e = self.env()
        self.assertFalse(e._condition_met({"condition_type": "bogus"}, 0, {}))
        e.pp_lock_next[1] = 2
        e.step(158)
        self.assertEqual(e.active, 1)
        self.assertEqual(e.cur_pp[1], e.max_pp[1] - 2)
        self.assertEqual(e.pp_lock_next[1], 0)

    def test_evidence_symmetry_init(self):
        # Step136：證據為場上證據護符攜帶數，開局雙方皆 0，
        # 不再先手 1、每回合 +1。
        from module_2_simulator import SVHeadlessEnv
        card = {"id": "x", "name": "x", "type": "follower", "cost": 1, "atk": 1, "hp": 1}
        e = SVHeadlessEnv([dict(card) for _ in range(10)],
                          [dict(card) for _ in range(10)], seed=1)
        self.assertEqual(e.evidence_count, [0, 0])

if __name__ == "__main__":
    unittest.main()
