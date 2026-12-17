"""chance 修復測試：每 sim 重播種＋自己牌庫 determinized 洗牌。

舊版 base_sim.rng 永不推進、每 sim clone 同一 chance 序列，
且自己牌庫保留 env 真實序（偷看抽牌）。本測試以 fake env
驗證：同種子可重現、不同 sim chance 序列不同、自己牌庫
被洗但組成/手牌不變、對手 pool 語意不變、root env 不被污染。
"""
import contextlib, os, random, sys, types, unittest
import numpy as np
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0, os.path.join(ROOT,"sv_ai_v2"))
def _install_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        mod = types.ModuleType(name)
        if name == "keyboard":
            mod.is_pressed = lambda key: False
        sys.modules.setdefault(name, mod)
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0))
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    rapid = types.ModuleType("rapidocr_onnxruntime")
    rapid.RapidOCR = object
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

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
from module_2_simulator import FastRNG
from module_4_brain import _DeterminizedTree, _derive_chance_rng

def _cards(prefix,n): return [{"id":f"{prefix}{i}"} for i in range(n)]

class FakeEnv:
    def __init__(self, seed=123):
        self.active=0; self.done=False; self.winner=None
        self.hands=[_cards("h",3),_cards("o",2)]
        self.decks=[_cards("d",20),_cards("e",18)]
        self.rng=FastRNG(seed); self.chance=[]
    def clone(self):
        e=FakeEnv.__new__(FakeEnv); e.active=self.active
        e.done=self.done; e.winner=self.winner
        e.hands=[list(h) for h in self.hands]
        e.decks=[list(d) for d in self.decks]
        e.rng=self.rng.clone(); e.chance=list(self.chance); return e
    def step(self, act, skip_validation=False):
        self.chance.append(self.rng.random())
        self.done=True; self.winner=0 if self.chance[-1]<0.5 else 1
    def get_legal_mask(self):
        m=np.zeros(246); m[157]=1; m[158]=1; return m
    def encode_structured_state(self, db): return ("leaf",)

def _tree(seed=7, sims=32):
    env=FakeEnv()
    pool=env.hands[1]+env.decks[1]
    return env,_DeterminizedTree(env,None,pool,sims=sims,
                                 rng=random.Random(seed))

def _run(tree):
    while not tree.done:
        leaf=tree.request_leaf()
        if leaf is not None:
            tree.apply_leaf(np.zeros(246),0.0)
    return tree.result()

class TestChanceReseed(unittest.TestCase):
    def test_own_deck_shuffled_composition_kept(self):
        env,tree=_tree()
        ids=[c["id"] for c in tree.base_sim.decks[0]]
        self.assertEqual(sorted(ids),sorted(c["id"] for c in env.decks[0]))
        self.assertNotEqual(ids,[c["id"] for c in env.decks[0]])
        self.assertEqual([c["id"] for c in tree.base_sim.hands[0]],
                         [c["id"] for c in env.hands[0]])
    def test_root_env_not_polluted(self):
        env,tree=_tree(); _run(tree)
        self.assertEqual([c["id"] for c in env.decks[0]],
                         [f"d{i}" for i in range(20)])
    def test_same_seed_reproducible(self):
        _,a=_tree(); _,b=_tree()
        self.assertEqual([c["id"] for c in a.base_sim.decks[0]],
                         [c["id"] for c in b.base_sim.decks[0]])
        pa,_=_run(a); pb,_=_run(b)
        np.testing.assert_array_equal(pa,pb)
    def test_different_seed_different_world(self):
        _,a=_tree(7); _,b=_tree(8)
        self.assertNotEqual([c["id"] for c in a.base_sim.decks[0]],
                            [c["id"] for c in b.base_sim.decks[0]])
    def test_per_sim_chance_varies(self):
        # 終局 chance 動作勝率應接近 0.5 而非恆 0/1：
        # 以 root 子節點 Q 驗證（舊版每 sim 同結果 Q=±1）
        _,tree=_tree(sims=64); _run(tree)
        qs=[c.q for c in tree.root.children.values() if c.visits>3]
        self.assertTrue(qs)
        self.assertTrue(all(abs(q)<0.9 for q in qs), qs)
    def test_opp_pool_sizes_kept(self):
        env,tree=_tree()
        self.assertEqual(len(tree.base_sim.hands[1]),2)
        self.assertEqual(len(tree.base_sim.decks[1]),18)
        got=sorted(c["id"] for c in tree.base_sim.hands[1]+tree.base_sim.decks[1])
        self.assertEqual(got,sorted(c["id"] for c in env.hands[1]+env.decks[1]))
    def test_derive_rng_isolated(self):
        rng=random.Random(3); a=_derive_chance_rng(rng)
        seq_a=[a.random() for _ in range(5)]
        rng2=random.Random(3); b=_derive_chance_rng(rng2)
        self.assertEqual(seq_a,[b.random() for _ in range(5)])
        # 衍生後呼叫端 rng 只被種子抽取推進一步
        self.assertEqual(rng.random(),rng2.random())
    def test_derive_rng_no_rng_and_bad_rng(self):
        self.assertIsInstance(_derive_chance_rng(None),FastRNG)
        self.assertIsInstance(_derive_chance_rng(object()),FastRNG)

if __name__=="__main__":
    unittest.main(verbosity=2)
