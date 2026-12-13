"""Step116 測試：沙盒限定官方輪替環境 + 沙盒參數重設按鈕。

覆蓋：
- evolution.is_rotation_card / deck_pool_ids（預設只放輪替卡，
  舊彈卡／種子卡／token 排除；rotation_only=False 可取全池）、
  repair_deck / mutate_deck / crossover_decks 產出全為輪替卡、
  newest_rotation_printing / normalize_deck_printings（暴風噴射
  10131320 -> 10831310；無輪替版保留原 id）、
  deck_rotation_violations、load_meta_pool 換版警告。
- build_meta.pick_card_id：同名多版本優先選最新輪替版
  （10131320 vs 10831310 -> 10831310），舊排名語義不變。
- ladder_sandbox.ensure_roster：含非輪替卡的候選記警告並跳過。
- control_panel：沙盒參數重設純函式（備份 payload／檔名／預設值）
  與「重設參數」按鈕 handler（先備份再重設，非法值亦備份原文）。
執行：python3 tests/test_step116.py（在 step116/ 目錄下）
"""
import json
import os
import random
import re
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_stubs():
    # cv2 / httpx / imagehash：module_1_database（build_meta 經
    # 它載入）需要；本機無此三套件時以 stub 滿足 import
    #（寫法同 test_step12，setdefault 不覆寫既有 stub）。
    if "cv2" not in sys.modules:
        try:
            __import__("cv2")
        except ImportError:
            cv2 = types.ModuleType("cv2")
            cv2.COLOR_BGR2RGB = 4
            cv2.COLOR_BGR2HSV = 40
            cv2.cvtColor = lambda img, code: img
            sys.modules["cv2"] = cv2
    if "httpx" not in sys.modules:
        try:
            __import__("httpx")
        except ImportError:
            httpx = types.ModuleType("httpx")
            httpx.Client = object
            httpx.get = lambda *a, **k: None
            sys.modules["httpx"] = httpx
    if "imagehash" not in sys.modules:
        try:
            __import__("imagehash")
        except ImportError:
            imagehash = types.ModuleType("imagehash")
            imagehash.hex_to_hash = lambda text: int(text, 16)
            imagehash.phash = lambda img, hash_size=8: 0
            sys.modules["imagehash"] = imagehash


_install_stubs()

import evolution as ev  # noqa: E402
from build_meta import pick_card_id  # noqa: E402
import ladder_sandbox as ls  # noqa: E402


# ------------------------------------------------------------------
# Qt stub（寫法同 test_step108_b2）：control_panel 需 PyQt6。
# ------------------------------------------------------------------

class FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.active_deck_name = ""


class _FakeSignal:
    def __init__(self):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args, **kwargs):
        for fn in self.handlers:
            fn(*args, **kwargs)


class _FakeWidget:
    def __init__(self, *args, **kwargs):
        self._text = args[0] if args and isinstance(args[0], str) else ""
        self._plain = ""
        self.clicked = _FakeSignal()
        self.timeout = _FakeSignal()
        self.tabs_added = []
        self.items = {}
        self.enabled = True
        self.combo_items = []  # [(label, data)]
        self.combo_index = 0
        self.currentIndexChanged = _FakeSignal()

    def setText(self, text):
        self._text = str(text)

    def text(self):
        return self._text

    def setPlainText(self, text):
        self._plain = str(text)

    def toPlainText(self):
        return self._plain

    def append(self, text):
        self._plain = (self._plain + "\n" + str(text)).strip("\n")

    def addTab(self, widget, label):
        self.tabs_added.append((widget, label))
        return len(self.tabs_added) - 1

    def setItem(self, row, col, item):
        self.items[(row, col)] = item

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)

    # QComboBox 行為（Step117，語義照 test_step1.py 的假 combo；
    # 讓本檔單獨跑時沙盒 worker／策略選擇器也能真的切換選項。
    # 全量 discover 下 test_step1 的完整 stub 優先，此處不影響
    # 其他測試。無選項時 currentText 回 _text，現有行為不變）
    def addItem(self, label, data=None):
        was_empty = not self.combo_items
        self.combo_items.append((str(label), data))
        if was_empty:
            self.combo_index = 0

    def addItems(self, labels):
        for label in labels:
            self.addItem(label)

    def clear(self):
        self.combo_items = []
        self.combo_index = 0

    def setCurrentIndex(self, index):
        self.combo_index = int(index)
        self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self.combo_index

    def setCurrentText(self, text):
        for i, (label, _data) in enumerate(self.combo_items):
            if label == str(text):
                self.combo_index = i
                return
        self._text = str(text)

    def currentText(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][0]
        return self._text

    def currentData(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][1]
        return None

    def __getattr__(self, name):
        return lambda *a, **k: None


class _FakePyQtSignal:
    """pyqtSignal 最小替身：接受簽名參數、可 connect/emit。"""

    def __init__(self, *args, **kwargs):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args, **kwargs):
        for fn in self.handlers:
            fn(*args, **kwargs)


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    # 只補缺口、不覆寫：共用 stub（test_step1 完整版）已存在時
    # setdefault 原樣保留，缺屬性才補；絕不以直接指派
    # sys.modules[name] = mod 取代模組。
    pyqt6 = sys.modules.setdefault("PyQt6", types.ModuleType("PyQt6"))
    core = sys.modules.setdefault("PyQt6.QtCore",
                                  types.ModuleType("PyQt6.QtCore"))
    gui = sys.modules.setdefault("PyQt6.QtGui",
                                 types.ModuleType("PyQt6.QtGui"))
    widgets = sys.modules.setdefault("PyQt6.QtWidgets",
                                     types.ModuleType("PyQt6.QtWidgets"))
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView", "QProgressBar",
                 "QComboBox", "QCheckBox", "QScrollArea", "QFileDialog"):
        if not hasattr(widgets, name):
            setattr(widgets, name, type(name, (_FakeWidget,), {}))
    if not hasattr(widgets, "QTableWidgetItem"):
        widgets.QTableWidgetItem = type(
            "QTableWidgetItem", (_FakeWidget,), {})
    if not hasattr(widgets, "QApplication"):
        widgets.QApplication = type("QApplication", (_FakeWidget,), {
            "instance": classmethod(lambda cls: None)})
    elif not hasattr(widgets.QApplication, "instance"):
        widgets.QApplication.instance = classmethod(lambda cls: None)
    if not hasattr(core, "QTimer"):
        core.QTimer = type("QTimer", (_FakeWidget,), {})
    if not hasattr(core, "Qt"):
        core.Qt = types.SimpleNamespace()
    for name in ("QRect", "QRectF", "QObject"):
        if not hasattr(core, name):
            setattr(core, name, type(name, (_FakeWidget,), {}))
    if not hasattr(core, "pyqtSignal"):
        core.pyqtSignal = _FakePyQtSignal
    for name in ("QFont", "QColor", "QPainter", "QPen"):
        if not hasattr(gui, name):
            setattr(gui, name, type(name, (_FakeWidget,), {}))
    if getattr(pyqt6, "QtCore", None) is None:
        pyqt6.QtCore = core
    if getattr(pyqt6, "QtGui", None) is None:
        pyqt6.QtGui = gui
    if getattr(pyqt6, "QtWidgets", None) is None:
        pyqt6.QtWidgets = widgets
    import control_panel
    return control_panel


cp = _install_qt_stubs()


# ------------------------------------------------------------------
# 假卡池
# ------------------------------------------------------------------

def _card(cid, class_id, cost=2, rotation=True, set_id=10008,
          name_ja=None, name=None, **extra):
    card = {"id": cid, "name": name or f"卡{cid}",
            "name_ja": name_ja or f"カード{cid}",
            "class_id": class_id, "cost": cost, "atk": 2, "hp": 2,
            "type": "follower", "target": "none", "keywords": [],
            "effects": {}, "card_set_id": set_id,
            "is_include_rotation": rotation}
    card.update(extra)
    return card


def make_evo_db():
    """演化用假卡池：職業1 輪替 18 種 + 中立輪替 10 種 +
    舊彈（非輪替）職業1 6 種 + 衍生物 + 備用種子卡
    （card_set_id 0、無輪替旗標）+ 暴風噴射兩版（職業4）。"""
    cards = {}
    for i in range(18):
        cid = f"1{i:02d}"
        cards[cid] = _card(cid, 1, cost=1 + i % 6,
                           atk=1 + i % 5, hp=1 + i % 4)
    for i in range(10):
        cid = f"0{i:02d}"
        cards[cid] = _card(cid, 0, cost=1 + i % 4)
    for i in range(6):
        cid = f"9{i:02d}"
        cards[cid] = _card(cid, 1, cost=2, rotation=False,
                           set_id=10000)
    cards["198"] = _card("198", 1, is_token=True)
    cards["197"] = _card("197", 1, deck_enabled_num=3, card_set_id=0)
    del cards["197"]["is_include_rotation"]  # 種子卡無輪替旗標
    cards["10131320"] = _card(
        "10131320", 4, cost=3, rotation=True, set_id=10001,
        name_ja="ストームブラスト", name="暴風噴射")
    cards["10831310"] = _card(
        "10831310", 4, cost=3, rotation=True, set_id=10008,
        name_ja="ストームブラスト", name="暴風噴射")
    cards["10052110"] = _card(
        "10052110", 1, cost=2, rotation=True, set_id=10000,
        name_ja="魅惑のサキュバス・リリム", name="魅惑的魅魔莉莉姆")
    return types.SimpleNamespace(cards=cards)


def base_deck(db, class_id=1):
    pool = sorted(ev.deck_pool_ids(db, class_id),
                  key=lambda cid: (db.cards[cid]["class_id"] == 0, cid))
    deck = []
    for cid in pool:
        deck.extend([cid] * min(3, ev.copy_cap(db.cards[cid])))
        if len(deck) >= 40:
            break
    return deck[:40]


class TestIsRotationCard(unittest.TestCase):
    def test_true_is_rotation(self):
        self.assertTrue(ev.is_rotation_card(
            {"is_include_rotation": True}))

    def test_false_and_missing_are_not_rotation(self):
        self.assertFalse(ev.is_rotation_card(
            {"is_include_rotation": False}))
        self.assertFalse(ev.is_rotation_card({}))
        self.assertFalse(ev.is_rotation_card(None))
        # 非 bool 真值亦視為非輪替（fail-closed）
        self.assertFalse(ev.is_rotation_card(
            {"is_include_rotation": 1}))


class TestDeckPoolIds(unittest.TestCase):
    def setUp(self):
        self.db = make_evo_db()

    def test_default_excludes_old_token_seed(self):
        pool = ev.deck_pool_ids(self.db, 1)
        for i in range(6):
            self.assertNotIn(f"9{i:02d}", pool)  # 舊彈卡
        self.assertNotIn("198", pool)  # 衍生物
        self.assertNotIn("197", pool)  # 種子卡（無輪替旗標）
        # 輪替卡全在
        for i in range(18):
            self.assertIn(f"1{i:02d}", pool)
        for i in range(10):
            self.assertIn(f"0{i:02d}", pool)

    def test_rotation_only_false_keeps_old_but_not_token(self):
        pool = ev.deck_pool_ids(self.db, 1, rotation_only=False)
        for i in range(6):
            self.assertIn(f"9{i:02d}", pool)
        self.assertIn("197", pool)
        self.assertNotIn("198", pool)  # 衍生物仍由 copy_cap 排除

    def test_pool_keeps_only_newest_printing(self):
        pool = ev.deck_pool_ids(self.db, 4)
        self.assertIn("10831310", pool)
        self.assertNotIn("10131320", pool)  # 舊印刷不進池
        full = ev.deck_pool_ids(self.db, 4, rotation_only=False)
        self.assertIn("10131320", full)
        self.assertIn("10831310", full)


class TestRepairMutateCrossover(unittest.TestCase):
    def setUp(self):
        self.db = make_evo_db()
        self.deck = base_deck(self.db)

    def _assert_all_rotation(self, deck):
        self.assertEqual(len(deck), 40)
        bad = ev.deck_rotation_violations(deck, self.db)
        self.assertEqual(bad, [])

    def test_repair_drops_non_rotation_and_fills_rotation(self):
        mixed = self.deck[:20] + ["900", "901", "902"] * 6 + ["197",
                                                             "198"]
        fixed = ev.repair_deck(mixed, self.db, class_id=1,
                               rng=random.Random(0))
        self._assert_all_rotation(fixed)
        for cid in ("900", "901", "902", "197", "198"):
            self.assertNotIn(cid, fixed)

    def test_mutate_all_rotation_many_seeds(self):
        for seed in range(10):
            child = ev.mutate_deck(self.deck, self.db, class_id=1,
                                   rng=random.Random(seed))
            self._assert_all_rotation(child)
            ok, reasons = ev.is_legal_deck(child, self.db, class_id=1)
            self.assertTrue(ok, reasons)

    def test_crossover_all_rotation_many_seeds(self):
        other = ev.mutate_deck(self.deck, self.db, class_id=1,
                               rng=random.Random(99), swaps=3)
        for seed in range(10):
            child = ev.crossover_decks(self.deck, other, self.db,
                                       class_id=1,
                                       rng=random.Random(seed))
            self._assert_all_rotation(child)

    def test_crossover_with_non_rotation_parent_drops_it(self):
        parent = self.deck[:30] + ["900"] * 3 + ["901"] * 3 + \
            ["902"] * 4
        child = ev.crossover_decks(self.deck, parent, self.db,
                                   class_id=1, rng=random.Random(3))
        self._assert_all_rotation(child)


class TestNewestPrinting(unittest.TestCase):
    def setUp(self):
        self.db = make_evo_db()

    def test_storm_blast_old_swaps_to_new(self):
        self.assertEqual(
            ev.newest_rotation_printing("10131320", self.db),
            "10831310")

    def test_newest_keeps_itself(self):
        self.assertEqual(
            ev.newest_rotation_printing("10831310", self.db),
            "10831310")

    def test_no_rotation_version_keeps_original(self):
        # 僅 10000 彈有此卡：無更新輪替版，保留原 id 不捏造
        self.assertEqual(
            ev.newest_rotation_printing("10052110", self.db),
            "10052110")

    def test_unknown_id_keeps_original(self):
        self.assertEqual(
            ev.newest_rotation_printing("不存在", self.db), "不存在")

    def test_normalize_deck_printings(self):
        deck = ["10131320"] * 3 + ["10052110"] * 2 + \
            base_deck(self.db)[:35]
        new_ids, changes = ev.normalize_deck_printings(deck, self.db)
        self.assertEqual(len(new_ids), 40)
        self.assertEqual(new_ids.count("10831310"), 3)
        self.assertNotIn("10131320", new_ids)
        # base_deck 前 35 張已含 "10052110" 3 張（pool 排序：
        # "100"、"10052110"、"101"…，每種 3 張），故總數為 2+3=5
        self.assertEqual(new_ids.count("10052110"), 5)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["old_id"], "10131320")
        self.assertEqual(changes[0]["new_id"], "10831310")


class TestLoadMetaPoolRotation(unittest.TestCase):
    def setUp(self):
        self.db = make_evo_db()
        # 職業4 輪替填充卡（供修復補齊用）
        for i in range(40):
            cid = f"4{i:02d}"
            self.db.cards[cid] = _card(cid, 4, cost=1 + i % 6)

    def _write_pool(self, tmp, archs):
        path = os.path.join(tmp, "meta_archetypes.json")
        data = {}
        for arch in archs:
            data.setdefault(str(arch["class_id"]), []).append(arch)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def test_representative_old_printing_swaps_with_warning(self):
        filler = [f"4{i:02d}" for i in range(30)]
        deck = filler[:37] + ["10131320"] * 3
        variants = [{"name": "v1", "weight": 1.0,
                     "deck_ids": filler[:20] + ["10131320"] * 2
                     + filler[20:38]}]
        path = self._write_pool(tempfile.mkdtemp(), [{
            "name": "測試巫師", "class_id": 4, "prior": 0.5,
            "variant_dir": "test",
            "deck_ids": deck, "variants": variants}])
        pool, warnings = ev.load_meta_pool(self.db, path)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool[0]["deck_ids"].count("10831310"), 3)
        self.assertNotIn("10131320", pool[0]["deck_ids"])
        self.assertEqual(len(pool[0]["variants"]), 1)
        self.assertEqual(
            pool[0]["variants"][0]["deck_ids"].count("10831310"), 2)
        self.assertTrue(any("換為最新輪替版" in w for w in warnings),
                        warnings)

    def test_insufficient_rotation_pool_skips_with_warning(self):
        tiny = types.SimpleNamespace(cards={
            "100": _card("100", 1), "101": _card("101", 1),
            "102": _card("102", 1),
            "900": _card("900", 1, rotation=False, set_id=10000)})
        deck = ["900"] * 40
        path = self._write_pool(tempfile.mkdtemp(), [{
            "name": "全舊彈", "class_id": 1, "prior": 0.5,
            "variant_dir": "old",
            "deck_ids": deck, "variants": []}])
        pool, warnings = ev.load_meta_pool(tiny, path)
        self.assertEqual(pool, [])
        self.assertTrue(warnings)


class TestPickCardIdRotation(unittest.TestCase):
    def _card(self, cid, class_id=4, cost=3, rotation=True,
              set_id=10008, **kw):
        card = {"id": cid, "name": f"卡{cid}", "class_id": class_id,
                "cost": cost, "atk": 1, "hp": 1, "type": "follower",
                "is_include_rotation": rotation,
                "card_set_id": set_id}
        card.update(kw)
        return card

    def test_storm_blast_picks_new_printing(self):
        cards = {
            "10131320": self._card("10131320", set_id=10001),
            "10831310": self._card("10831310", set_id=10008),
        }
        cid, amb = pick_card_id(list(cards), cards, class_id=4)
        self.assertEqual(cid, "10831310")
        self.assertFalse(amb)

    def test_rotation_beats_newer_non_rotation(self):
        cards = {
            "1": self._card("1", set_id=10010, rotation=False),
            "2": self._card("2", set_id=10005, rotation=True),
        }
        cid, _amb = pick_card_id(list(cards), cards, class_id=4)
        self.assertEqual(cid, "2")

    def test_class_rank_still_applies_when_rotation_set_tie(self):
        cards = {
            "1": self._card("1", class_id=0),
            "2": self._card("2", class_id=4),
        }
        cid, amb = pick_card_id(list(cards), cards, class_id=4)
        self.assertEqual(cid, "2")
        self.assertFalse(amb)

    def test_missing_rotation_and_set_tie_keeps_old_order(self):
        # 舊測試假卡無輪替／彈數欄位：前綴全平手，舊排名不變
        cards = {
            "1": {"id": "1", "name": "甲", "class_id": 0, "cost": 2},
            "2": {"id": "2", "name": "乙", "class_id": 4, "cost": 2},
        }
        cid, amb = pick_card_id(list(cards), cards, class_id=4)
        self.assertEqual(cid, "2")
        self.assertFalse(amb)


class TestEnsureRosterGuard(unittest.TestCase):
    def _rotation_deck(self, cls, offset, count=14):
        ids = []
        for i in range(count):
            ids += [f"{cls}{(offset + i) % 60:04d}"] * 3
        return ids[:40]

    def test_non_rotation_candidate_skipped_with_warning(self):
        cards = {}
        for cls in range(0, 8):
            for i in range(60):
                cid = f"{cls}{i:04d}"
                cards[cid] = {"name": f"卡{cls}-{i}",
                              "cost": 1 + i % 8, "class_id": cls,
                              "type": 1, "atk": 2, "hp": 2,
                              "is_include_rotation": True}
        for i in range(5):
            cid = f"19{i:03d}"
            cards[cid] = {"name": f"舊卡{i}", "cost": 2,
                          "class_id": 1, "type": 1, "atk": 2, "hp": 2,
                          "is_include_rotation": False}
        db = types.SimpleNamespace(cards=cards)
        bad_deck = self._rotation_deck(1, 0)[:35] + ["19000"] * 5
        good_deck = self._rotation_deck(1, 20)
        pool = [{
            "name": "舊彈構築", "slug": "old", "class_id": 1,
            "prior": 0.5, "deck_ids": bad_deck, "variants": [],
        }, {
            "name": "輪替構築", "slug": "rot", "class_id": 1,
            "prior": 0.5, "deck_ids": good_deck, "variants": [],
        }]
        state = ls.default_state()
        out = ls.ensure_roster(state, db, meta_pool=pool,
                               agents_per_class=1,
                               rng=random.Random(0))
        class1 = [a for a in state["agents"]
                  if a["class_id"] == 1]
        self.assertEqual(len(class1), 1)
        self.assertEqual(class1[0]["name"], "輪替構築")
        self.assertEqual(
            ev.deck_rotation_violations(class1[0]["deck_ids"], db),
            [])
        self.assertTrue(any("非輪替卡，跳過" in w
                            for w in out["warnings"]), out["warnings"])


class TestSandboxParamsBackup(unittest.TestCase):
    def test_payload_keeps_raw_strings(self):
        payload = cp.sandbox_params_backup_payload(
            "abc", "", "xyz", "4", "貪婪", workers_value=4,
            policy_value="heuristic", timestamp="20261213_221500")
        self.assertEqual(payload["hours"], "abc")
        self.assertEqual(payload["games_per_agent"], "")
        self.assertEqual(payload["agents_per_class"], "xyz")
        self.assertEqual(payload["workers"], "4")
        self.assertEqual(payload["workers_value"], 4)
        self.assertEqual(payload["policy"], "貪婪")
        self.assertEqual(payload["policy_value"], "heuristic")
        self.assertEqual(payload["timestamp"], "20261213_221500")

    def test_payload_timestamp_format(self):
        payload = cp.sandbox_params_backup_payload("8", "6", "10",
                                                   "自動", "模型（預設）")
        self.assertRegex(payload["timestamp"],
                         r"^\d{8}_\d{6}$")

    def test_backup_filename(self):
        self.assertEqual(
            cp.sandbox_params_backup_filename("20261213_221500"),
            "sandbox_params_backup_20261213_221500.json")

    def test_default_sandbox_params(self):
        defaults = cp.SANDBOX_PARAMS_DEFAULTS
        self.assertEqual(defaults["hours"], "8")
        self.assertEqual(defaults["games_per_agent"], "6")
        self.assertEqual(defaults["agents_per_class"], "10")
        self.assertEqual(defaults["workers"], "自動")
        self.assertEqual(defaults["policy"], "模型（預設）")


class TestResetSandboxParamsButton(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager(),
                                     auto_check_update=False)

    def tearDown(self):
        self.tmp.cleanup()

    def _backup_files(self):
        data_dir = os.path.join(self.tmp.name, "data")
        if not os.path.isdir(data_dir):
            return []
        return [f for f in os.listdir(data_dir)
                if f.startswith("sandbox_params_backup_")
                and f.endswith(".json")]

    def test_button_exists(self):
        self.assertTrue(
            hasattr(self.panel, "sandbox_reset_params_btn"))
        self.assertEqual(
            self.panel.sandbox_reset_params_btn.text(), "重設參數")

    def test_reset_backs_up_then_resets(self):
        panel = self.panel
        panel.sandbox_hours_edit.setText("3")
        panel.sandbox_games_edit.setText("2")
        panel.sandbox_agents_edit.setText("5")
        # 先用真的 setCurrentIndex 選好（workers "4" 是 index 3，
        # policy "貪婪" 是 index 1），再包記錄 wrapper 驗證重設
        panel.sandbox_workers_widget.setCurrentIndex(3)
        panel.sandbox_policy_widget.setCurrentIndex(1)
        seen_workers, seen_policy = [], []
        orig_workers_set = panel.sandbox_workers_widget.setCurrentIndex
        orig_policy_set = panel.sandbox_policy_widget.setCurrentIndex

        def _record_workers(index, _orig=orig_workers_set):
            seen_workers.append(index)
            return _orig(index)

        def _record_policy(index, _orig=orig_policy_set):
            seen_policy.append(index)
            return _orig(index)

        panel.sandbox_workers_widget.setCurrentIndex = _record_workers
        panel.sandbox_policy_widget.setCurrentIndex = _record_policy
        panel._on_reset_sandbox_params()
        files = self._backup_files()
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0],
                         r"^sandbox_params_backup_\d{8}_\d{6}\.json$")
        with open(os.path.join(self.tmp.name, "data", files[0]),
                  encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual(payload["hours"], "3")
        self.assertEqual(payload["games_per_agent"], "2")
        self.assertEqual(payload["agents_per_class"], "5")
        self.assertEqual(payload["workers"], "4")
        self.assertEqual(payload["workers_value"], 4)
        self.assertEqual(payload["policy"], "貪婪")
        self.assertEqual(payload["policy_value"], "heuristic")
        self.assertEqual(panel.sandbox_hours_edit.text(), "8")
        self.assertEqual(panel.sandbox_games_edit.text(), "6")
        self.assertEqual(panel.sandbox_agents_edit.text(), "10")
        self.assertEqual(seen_workers, [0])
        self.assertEqual(seen_policy, [0])
        self.assertIn(files[0],
                      panel.sandbox_summary_label.text())

    def test_reset_with_invalid_values_still_backs_up(self):
        panel = self.panel
        panel.sandbox_hours_edit.setText("abc")
        panel.sandbox_games_edit.setText("")
        panel.sandbox_agents_edit.setText("xyz")
        panel._on_reset_sandbox_params()  # 不報錯
        files = self._backup_files()
        self.assertEqual(len(files), 1)
        with open(os.path.join(self.tmp.name, "data", files[0]),
                  encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual(payload["hours"], "abc")
        self.assertEqual(payload["games_per_agent"], "")
        self.assertEqual(payload["agents_per_class"], "xyz")
        self.assertEqual(panel.sandbox_hours_edit.text(), "8")


if __name__ == "__main__":
    unittest.main(verbosity=2)
