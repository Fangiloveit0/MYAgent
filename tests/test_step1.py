"""Step 1 測試：Linux 無 torch/PyQt6/dxcam/rapidocr/cv2，以 stub 模組驗證。

執行：python3 tests/test_step1.py（在 step1/ 目錄下）
涵蓋 (a) config 契約 (b) encode shape (c) legal mask
(d) FSM 純邏輯 (e) capture_full_snapshot 欄位填入與 OCR fallback。
"""
import os
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2HSV = 40
    cv2.COLOR_BGR2RGB = 4
    cv2.RETR_EXTERNAL = 0
    cv2.CHAIN_APPROX_SIMPLE = 2
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.INTER_LINEAR = 1
    cv2.INTER_CUBIC = 2
    cv2.INTER_AREA = 3

    def _resize(img, size, interpolation=None):
        # 最近鄰縮放（保留平均顏色；全 discover 執行時此 stub
        # 最先安裝，test_step27/28b 的假 OCR 靠顏色辨識格位，
        # 舊版回全黑圖會使卡名橫幅 OCR 永遠讀不到）。
        h, w = img.shape[:2]
        ys = (np.arange(size[1]) * h // size[1]).clip(0, h - 1)
        xs = (np.arange(size[0]) * w // size[0]).clip(0, w - 1)
        return img[ys][:, xs]

    cv2.resize = _resize
    cv2.absdiff = lambda a, b: np.abs(a.astype(int) - b.astype(int)).astype(np.uint8)
    cv2.cvtColor = lambda img, code: img
    cv2.inRange = lambda img, lo, hi: np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.bitwise_or = lambda a, b: np.bitwise_or(a, b)
    cv2.findContours = lambda *a, **k: ([], None)
    cv2.boundingRect = lambda c: (0, 0, 20, 20)
    cv2.getRotationMatrix2D = lambda *a, **k: np.eye(2, 3, dtype=np.float32)
    cv2.warpAffine = lambda img, m, size: img
    cv2.rectangle = lambda *a, **k: None
    cv2.putText = lambda *a, **k: None
    cv2.imwrite = lambda *a, **k: True
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")

    class _Client:
        """httpx.Client 最小替身：接受 kwargs、可作 context manager。

        舊版 Client=object 時 crawl_via_playwright 的
        httpx.Client(timeout=15.0) 直接 TypeError；全 discover
        執行時此 stub 最先安裝，後面 test_step32_gemini 的
        _Client 裝不上。
        """

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **k):
            return None

    httpx.Client = _Client
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        """內容敏感的簡化 pHash（8x8 灰階門檻，與 test_step3
        的 stub 同演算法；支援 - 運算與 str() 轉 hex）。

        舊版 phash 回 "0"*16 字串、hex_to_hash 回原字串，
        全 discover 執行時最先安裝，rank_crop_candidates 的
        q_hash - db_hash 變成 str - str 而 TypeError。
        """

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

    # PyQt6 完整 stub（Step 109）：全 discover 最先載入，必須一次裝齊
    # production 全部 `from PyQt6` import 需求。
    # 為何必須完整：test_step1 最先載入，後面各檔的 setdefault 都
    # 裝不上——舊版此處只裝 QtWidgets、連 QtCore 都沒有，結果
    # test_step108_a/a2 只裝了 Qt（無 QTimer/QRect）的 QtCore 反而
    # 搶先裝上，control_panel import 即失敗、_QT_ERROR 寫死、
    # 模組已載入無法自癒。直接指派（test_step108_b2、
    # test_step43a/44/48/49c）會把模組換成更小的集合，B 組正在
    # 清除直接指派；清完之後此處就是唯一 stub 來源。
    # 另見 test_step43a 的 _FakeWidget 註解：下游測試靠 combo_items /
    # currentText / currentData / setCurrentIndex emit 等「狀態型」
    # 行為，__getattr__ 回傳的 lambda 不能冒充這些屬性值
    #（例如 combo_items 變成 function、winrate_bar 變成 None），
    # 故 widget 替身照 43a/49c 的豐富版一次備齊。

    class _FakeSignal:
        """pyqtSignal / clicked / timeout 等訊號替身：connect 收集、
        emit 依序呼叫（main.py 的 UIBridge 會 emit）。"""

        def __init__(self):
            self.handlers = []

        def connect(self, fn):
            self.handlers.append(fn)

        def emit(self, *a, **k):
            for fn in list(self.handlers):
                fn(*a, **k)

    class _FakeHeader:
        def __init__(self):
            self.default_section_size = None

        def setDefaultSectionSize(self, size):
            self.default_section_size = size

    class _FakeWidget:
        """Qt widget 通用替身（寫法同 test_step43a/49c 的豐富版）：
        顯式方法覆蓋下游測試與 production 真正讀取的狀態
        （文字、combo 選項、勾選、表格內容、表頭），其餘 Qt 方法
        由 __getattr__ 回 no-op，建構 UI 不 crash 即可。"""

        def __init__(self, *args, **kwargs):
            self._text = args[0] if args and isinstance(args[0], str) else ""
            self._plain = ""
            self.clicked = _FakeSignal()
            self.timeout = _FakeSignal()
            self.itemSelectionChanged = _FakeSignal()
            self.cellClicked = _FakeSignal()
            self.currentIndexChanged = _FakeSignal()
            self.stateChanged = _FakeSignal()
            self.tabs_added = []
            self.items = {}
            self.enabled = True
            self.visible = True
            self.object_name = ""
            self.style_sheet = ""
            self.value = None
            self.sorting = None
            self.column_widths = {}
            self.combo_items = []  # [(label, data)]
            self.combo_index = 0
            self.row_count = 0
            self.min_height = None
            self.min_width = None
            self.checked = False
            self._vheader = _FakeHeader()
            self._hheader = _FakeHeader()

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

        def item(self, row, col):
            return self.items.get((row, col))

        def setRowCount(self, count):
            self.row_count = int(count)

        def setEnabled(self, enabled):
            self.enabled = bool(enabled)

        def setObjectName(self, name):
            self.object_name = name

        def setStyleSheet(self, qss):
            self.style_sheet = qss

        def show(self):
            self.visible = True

        def hide(self):
            self.visible = False

        def setValue(self, value):
            self.value = value

        def setSortingEnabled(self, enabled):
            self.sorting = bool(enabled)

        def setColumnWidth(self, col, width):
            self.column_widths[col] = width

        def setMinimumHeight(self, height):
            self.min_height = int(height)

        def setMinimumWidth(self, width):
            self.min_width = int(width)

        def verticalHeader(self):
            return self._vheader

        def horizontalHeader(self):
            return self._hheader

        def setChecked(self, checked):
            self.checked = bool(checked)

        def isChecked(self):
            return self.checked

        # QComboBox 行為（test_step49c 靠 combo_items/setCurrentText；
        # test_step57 靠 setCurrentIndex emit currentIndexChanged）
        def addItem(self, label, data=None):
            was_empty = not self.combo_items
            self.combo_items.append((str(label), data))
            if was_empty:
                self.combo_index = 0

        def addItems(self, labels):
            for label in labels:
                self.addItem(label)

        def clear(self):
            # production 只對 combo selector 呼叫 clear()
            #（refresh_saved_decks 等），故只重置 combo。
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
            # Step 110：底線開頭（含 dunder）不是 Qt 公開方法，必須
            # raise AttributeError，否則 getattr(obj, "_xxx", 預設值)
            # 會拿到 lambda 而非預設值——QWidget.update 的
            # getattr(self, "_updated", 0) + 1 因此 TypeError
            #（test_step2/test_step21 全 discover 下報錯）；
            # control_panel 大量 getattr(self, "_...", 預設值)
            # 同樣會被 lambda 冒充（目前僅因 ControlPanel.__init__
            # 已設好這些屬性才未報錯）。公開 Qt 方法仍回 no-op。
            if name.startswith("_"):
                raise AttributeError(name)
            return lambda *a, **k: None

    class _FakeTableItem:
        def __init__(self, text=""):
            self._text = str(text)

        def text(self):
            return self._text

    class _FakeFileDialog(_FakeWidget):
        @staticmethod
        def getOpenFileName(*a, **k):
            return ("", "")

    class QApplication(_FakeWidget):
        """clipboard() 回 None（module_3 的 clipboard watcher
        靠它判定無剪貼簿）；instance() 回最後建立的實例。"""

        _instance = None

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            type(self)._instance = self

        @staticmethod
        def clipboard():
            return None

        @classmethod
        def instance(cls):
            return cls._instance

        def exec(self):
            return 0

    class QWidget(_FakeWidget):
        """QWidget 最小替身：TacticalOverlay.__init__ 會呼叫
        setWindowFlags/setAttribute/setGeometry；舊版 QWidget=object
        時全 discover 執行下 test_step2/test_step21 實例化
        overlay 即 AttributeError（此 stub 最先安裝，後面的
        setdefault 裝不上）。"""

        def setWindowFlags(self, flags):
            self._flags = flags

        def setAttribute(self, attr):
            pass

        def setGeometry(self, *a):
            pass

        def update(self):
            self._updated = getattr(self, "_updated", 0) + 1

    class QTimer(_FakeWidget):
        @staticmethod
        def singleShot(*a, **k):
            return None

    class QObject(_FakeWidget):
        pass

    def _pyqtSignal(*a, **k):
        return _FakeSignal()

    class QRect:
        """真矩形（非 test_step2 的 lambda 回 tuple）：overlay 的
        paint 方法讀 .x()/.y()/.width()/.height()，tuple 會
        AttributeError。"""

        def __init__(self, x=0, y=0, width=0, height=0):
            self._x, self._y = x, y
            self._w, self._h = width, height

        def x(self):
            return self._x

        def y(self):
            return self._y

        def width(self):
            return self._w

        def height(self):
            return self._h

    class QRectF(QRect):
        pass

    class QFont(_FakeWidget):
        # 權重值照 test_step2 的 stub（Bold=75、Normal=50）；
        # overlay paint 會 QFont(家族, 大小, QFont.Weight.Bold)。
        Weight = types.SimpleNamespace(Bold=75, Normal=50)

    class QColor(_FakeWidget):
        pass

    class QPen(_FakeWidget):
        pass

    class QPainter(_FakeWidget):
        RenderHint = types.SimpleNamespace(Antialiasing=1)

    class QHeaderView(_FakeWidget):
        ResizeMode = types.SimpleNamespace(Stretch=1, Fixed=0,
                                          ResizeToContents=2)

    class QTableWidget(_FakeWidget):
        SelectionBehavior = types.SimpleNamespace(SelectRows=0)

    # Qt 須為 SimpleNamespace（既有 tests 會往上掛屬性；值照
    # test_step2/11 的 stub，位元運算 | 需為 int）。
    qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0),
    )

    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.QTimer = QTimer
    qt_core.Qt = qt
    qt_core.QRect = QRect
    qt_core.QRectF = QRectF
    qt_core.QObject = QObject
    qt_core.pyqtSignal = _pyqtSignal

    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QFont = QFont
    qt_gui.QColor = QColor
    qt_gui.QPainter = QPainter
    qt_gui.QPen = QPen

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = QWidget
    qt_widgets.QFileDialog = _FakeFileDialog
    qt_widgets.QTableWidget = QTableWidget
    qt_widgets.QTableWidgetItem = _FakeTableItem
    qt_widgets.QHeaderView = QHeaderView
    for _name in ("QTabWidget", "QVBoxLayout", "QHBoxLayout", "QLabel",
                  "QLineEdit", "QTextEdit", "QPushButton", "QFrame",
                  "QProgressBar", "QComboBox", "QCheckBox", "QScrollArea"):
        setattr(qt_widgets, _name, type(_name, (_FakeWidget,), {}))

    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore = qt_core
    pyqt6.QtGui = qt_gui
    pyqt6.QtWidgets = qt_widgets
    for _name, _mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                        ("PyQt6.QtGui", qt_gui),
                        ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(_name, _mod)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)


_install_stubs()

import config  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from module_3_belief_tracker import OpponentBeliefTracker  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, MatchPhase, ScreenPerception,
    apply_snapshot_state, choose_board_count, clamp_int, classify_orb_cell,
    count_earth_sigils, count_lit_orbs,
    join_ocr_segments, parse_ocr_int, parse_pp_text, prepare_ocr_image,
)
from module_7_calibrator import label_position  # noqa: E402


def make_card(cid="1", **kw):
    card = {"id": cid, "name": f"card{cid}", "cost": 1, "atk": 2, "hp": 2,
            "type": "follower", "target": "none", "keywords": [],
            "effects": {}}
    card.update(kw)
    return card


class TestConfigContract(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(config.ACTION_SIZE, 246)
        self.assertEqual(config.GLOBAL_DIM, 32)
        self.assertEqual(config.ITEM_DIM, 24)
        self.assertEqual(config.MAX_HAND, 9)
        self.assertEqual(config.MAX_BOARD, 5)

    def test_new_rois_present_and_valid(self):
        for name in ("ep_orbs", "sep_orbs", "opp_ep_orbs", "opp_sep_orbs",
                     "my_graveyard", "opp_graveyard", "opp_class_icon",
                     "opp_pp"):
            self.assertIn(name, config.ROI_MAP)
        # 第二輪校準後：HP/PP/墓地/EP/SEP 菱形語意皆已實機驗證；
        # 僅 opp_class_icon 分類器未完成，保留未校準標記。
        for name in ("opp_hp", "my_hp", "my_pp", "opp_pp",
                     "my_graveyard", "opp_graveyard",
                     "ep_orbs", "sep_orbs", "opp_ep_orbs", "opp_sep_orbs"):
            self.assertNotIn(name, config.UNCALIBRATED_ROIS)
        self.assertIn("opp_class_icon", config.UNCALIBRATED_ROIS)
        config.validate_roi_map()  # 不應 raise

    def test_dynamic_slot_boxes_centered(self):
        # 場上依數量置中：1 隻在中央、3 隻間距 205px、對手 4 隻 210px
        one = config.board_slot_boxes(1, "my")
        self.assertEqual(len(one), 1)
        self.assertAlmostEqual((one[0][0] + one[0][2]) / 2, 0.5, places=3)
        three = config.board_slot_boxes(3, "my")
        centers = [(b[0] + b[2]) / 2 * 1920 for b in three]
        self.assertAlmostEqual(centers[1] - centers[0], 205, places=1)
        four = config.board_slot_boxes(4, "opp")
        centers = [(b[0] + b[2]) / 2 * 1920 for b in four]
        self.assertAlmostEqual(centers[0], 645, places=1)
        self.assertAlmostEqual(centers[1] - centers[0], 210, places=1)
        self.assertEqual(config.board_slot_boxes(0, "my"), [])
        self.assertEqual(len(config.board_slot_boxes(99, "my")), 5)
        # 手牌 6 張間距約 185px、整體中心約 x=1015
        six = config.hand_slot_boxes(6)
        centers = [(b[0] + b[2]) / 2 * 1920 for b in six]
        self.assertAlmostEqual(centers[1] - centers[0], 185, places=1)
        self.assertAlmostEqual(sum(centers) / len(centers), 1015, places=1)
        config.validate_roi_map({"slots": config.board_slot_boxes(5, "opp")})
        config.validate_roi_map({"slots": config.hand_slot_boxes(9)})

    def test_parse_pp_text(self):
        self.assertEqual(parse_pp_text("1/1"), (1, 1, True))
        self.assertEqual(parse_pp_text("0D/1"), (0, 1, True))
        self.assertEqual(parse_pp_text("10/10"), (10, 10, True))
        # 第二輪實機：opp_pp「0/6」斜線誤讀為 1，黏成「016」
        self.assertEqual(parse_pp_text("016"), (0, 6, True))
        self.assertEqual(parse_pp_text("1010"), (10, 10, True))
        self.assertEqual(parse_pp_text("1"), (0, 0, False))
        self.assertEqual(parse_pp_text(None), (0, 0, False))

    def test_join_ocr_segments_and_prepare(self):
        res = [([[50, 0], [80, 0], [80, 20], [50, 20]], "/1", 0.99),
               ([[0, 0], [30, 0], [30, 20], [0, 20]], "1", 0.99)]
        self.assertEqual(join_ocr_segments(res), "1/1")
        self.assertIsNone(join_ocr_segments(None))
        small = np.zeros((50, 70, 3), dtype=np.uint8)
        self.assertEqual(prepare_ocr_image(small).shape, (150, 210, 3))
        big = np.zeros((120, 70, 3), dtype=np.uint8)
        self.assertEqual(prepare_ocr_image(big).shape, (120, 70, 3))

    def test_validate_rejects_bad_roi(self):
        with self.assertRaises(ValueError):
            config.validate_roi_map({"bad": (0.9, 0.1, 0.2, 0.5)})
        with self.assertRaises(ValueError):
            config.validate_roi_map({"bad": (-0.1, 0.1, 0.5, 0.5)})
        with self.assertRaises(ValueError):
            config.validate_roi_map({"bad": (0.1, 0.1, 1.2, 0.5)})


class TestSimulatorShapes(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.__new__(CardDatabase)
        self.db.cards = {}
        self.db.hash_index = []

    def test_encode_shapes(self):
        deck = [make_card(str(i)) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck))
        g, hand, my_b, opp_b, _ids = env.encode_structured_state(self.db)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my_b.shape, (5, 24))
        self.assertEqual(opp_b.shape, (5, 24))

    def test_legal_mask(self):
        deck = [make_card(str(i), cost=1) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck))
        mask = env.get_legal_mask()
        self.assertEqual(mask.shape, (246,))
        self.assertEqual(mask[158], 1.0)   # end_turn 合法
        self.assertEqual(mask[159], 0.0)   # 保留位不合法


class TestPureHelpers(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp_int(999, 0, 2), 2)
        self.assertEqual(clamp_int(-5, 0, 2), 0)
        self.assertEqual(clamp_int(None, 0, 2, fallback=1), 1)
        self.assertEqual(clamp_int("x", 0, 40, fallback=3), 3)

    def test_parse_ocr_int_fallback(self):
        self.assertEqual(parse_ocr_int("12", 0, 0, 40), (12, True))
        self.assertEqual(parse_ocr_int("9999", 0, 0, 40), (40, True))
        self.assertEqual(parse_ocr_int(None, 7, 0, 40), (7, False))
        self.assertEqual(parse_ocr_int("無數字", 7, 0, 40), (7, False))

    def test_count_lit_orbs(self):
        self.assertEqual(count_lit_orbs([0.5, 0.01]), 1)
        self.assertEqual(count_lit_orbs([0.0, 0.0]), 0)
        self.assertEqual(count_lit_orbs([0.9, 0.9]), 2)
        # 中心取樣實機值：亮 SEP 0.27/0.43、灰 SEP <=0.14
        self.assertEqual(count_lit_orbs([0.265, 0.43]), 2)
        self.assertEqual(count_lit_orbs([0.14, 0.029]), 0)

    def test_classify_orb_cell(self):
        self.assertEqual(classify_orb_cell(0.75, 180), "lit")
        self.assertEqual(classify_orb_cell(0.06, 77), "spent")   # 已消耗深暗
        self.assertEqual(classify_orb_cell(0.03, 156), "locked")  # 灰未解鎖

    def test_choose_board_count(self):
        self.assertEqual(choose_board_count({1: 0.53, 3: 0.41, 5: 0.27}), 1)
        self.assertEqual(choose_board_count({1: -0.06, 4: -0.20}), 0)
        self.assertEqual(choose_board_count({}), 0)

    def test_count_earth_sigils(self):
        cards = [
            make_card("a", type="amulet",
                      effects_v2={"is_earth_sigil": True, "branches": []}),
            make_card("b"),
            make_card("c", type="amulet", is_earth_sigil=True),
            "not-a-dict",
        ]
        self.assertEqual(count_earth_sigils(cards), 2)
        self.assertEqual(count_earth_sigils([]), 0)

    def test_apply_snapshot_state_clamps(self):
        env = SVHeadlessEnv()
        apply_snapshot_state(env, {
            "ep": 99, "sep": -1, "opp_ep": 1, "combo_count": 3,
            "earth_sigils": 2, "graveyard": 500, "opp_graveyard": 4,
            "has_super_evolved": True, "opp_has_super_evolved": False,
        })
        self.assertEqual(env.ep, [2, 1])
        self.assertEqual(env.sep[0], 0)
        self.assertEqual(env.combo_count[0], 3)
        self.assertEqual(env.earth_sigils[0], 2)
        self.assertEqual(env.graveyard, [40, 4])
        self.assertEqual(env.has_super_evolved, [True, False])


class FakeBelief:
    def __init__(self):
        self.reset_with = None

    def reset_for_new_match(self, class_id="2"):
        self.reset_with = class_id

    def record_opponent_card(self, cid):
        pass

    def sample_hidden_pool(self):
        return [make_card(str(i)) for i in range(10)]


class TestFSM(unittest.TestCase):
    def setUp(self):
        self.fsm = MatchLifecycleTracker(FakeBelief())

    def test_combo_via_hand_count(self):
        self.fsm.observe_hand_count(5)
        self.assertEqual(self.fsm.combo_count, 0)
        self.assertEqual(self.fsm.observe_hand_count(3), 2)
        self.assertEqual(self.fsm.combo_count, 2)
        self.fsm.observe_hand_count(4)  # 抽牌不計 combo
        self.assertEqual(self.fsm.combo_count, 2)
        self.fsm.observe_hand_count(2, is_my_turn=False)
        self.assertEqual(self.fsm.combo_count, 2)

    def test_combo_clamp_and_record(self):
        for _ in range(20):
            self.fsm.record_card_played()
        self.assertEqual(self.fsm.combo_count, 9)

    def test_turn_switch_resets_combo(self):
        self.fsm.phase = MatchPhase.OPP_TURN
        self.fsm.combo_count = 3
        self.fsm.last_hand_count = 4
        self.fsm.update({"my_max_pp": 3, "is_my_turn": True,
                         "my_hp": 20, "opp_hp": 20})
        self.assertEqual(self.fsm.phase, MatchPhase.MY_TURN)
        self.assertEqual(self.fsm.combo_count, 0)
        self.assertIsNone(self.fsm.last_hand_count)

    def test_super_evolve_no_double_deduct(self):
        self.fsm.record_super_evolve(0)
        self.fsm.record_super_evolve(0)
        self.assertTrue(self.fsm.has_super_evolved)
        self.assertEqual(self.fsm.sep, 1)
        self.fsm.record_super_evolve(1)
        self.assertTrue(self.fsm.opp_has_super_evolved)
        self.assertEqual(self.fsm.opp_sep, 1)

    def test_reset_match_clears_resources(self):
        self.fsm.combo_count = 2
        self.fsm.has_super_evolved = True
        self.fsm.set_earth_sigils(3)
        self.fsm.reset_match("test")
        self.assertEqual(self.fsm.combo_count, 0)
        self.assertFalse(self.fsm.has_super_evolved)
        self.assertEqual(self.fsm.earth_sigils, 0)
        self.assertEqual(self.fsm.opp_class_id, "unknown")

    def test_update_resources_clamp_and_low_confidence(self):
        self.fsm.update_resources({"ep": 99, "graveyard": 5,
                                   "graveyard_ok": False})
        self.assertEqual(self.fsm.ep, 2)
        self.assertIn("graveyard", self.fsm.low_confidence_fields)
        self.fsm.update_resources({"graveyard": 6, "graveyard_ok": True})
        self.assertNotIn("graveyard", self.fsm.low_confidence_fields)


class TestBeliefUnknown(unittest.TestCase):
    def test_unknown_class_no_crash(self):
        db = CardDatabase.__new__(CardDatabase)
        db.cards = {"1": make_card("1")}
        belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
        belief.db = db
        belief.all_archetypes = {"2": [{"name": "x", "prior": 1.0,
                                         "deck_ids": ["1"] * 40}]}
        from collections import Counter
        belief.exposed_cards = Counter()
        belief.known_hand_tokens = []
        belief.reset_for_new_match("unknown")
        self.assertEqual(belief.active_class_id, "unknown")
        # Step 20: unknown 跨職業聚合 prior（不再回空清單；
        # 真實 13 套構築下 top 僅為 prior 占比，不顯示 100%）
        posts = belief.get_posteriors()
        self.assertEqual(len(posts), 1)
        self.assertAlmostEqual(posts[0][1], 1.0)  # 測試庫僅一套構築
        self.assertTrue(belief.sample_hidden_pool())  # fallback 不崩潰


class FakeCamera:
    def grab(self):
        return np.zeros((1080, 1920, 3), dtype=np.uint8)


class FakeDeckMgr:
    active_deck_name = "test"

    def get_remaining_self_deck(self, hand_ids, seen_ids):
        return [make_card(str(i)) for i in range(20)]


class TestCaptureSnapshot(unittest.TestCase):
    def _make_perception(self):
        perc = ScreenPerception.__new__(ScreenPerception)
        perc.db = CardDatabase.__new__(CardDatabase)
        perc.db.cards = {}
        perc.db.hash_index = []
        perc.db.identify_crop = lambda img: {
            "id": "sigil", "name": "土印", "type": "amulet",
            "keywords": [], "effects": {},
            "effects_v2": {"is_earth_sigil": True, "branches": []},
        }
        perc.deck_mgr = FakeDeckMgr()
        perc.belief = FakeBelief()
        from module_5_perception import ZeroDiskRingBuffer
        perc.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
        perc.fsm = MatchLifecycleTracker(perc.belief)
        perc.last_known = {"my_hp": 20, "opp_hp": 20, "ep": 2, "sep": 2,
                           "opp_ep": 2, "opp_sep": 2,
                           "my_graveyard": 0, "opp_graveyard": 0}
        perc.last_snapshot_meta = {}
        perc.camera = FakeCamera()
        perc.ocr = lambda img: (None, None)
        # 手牌 3 張；先觀測 5 張建立基準，snapshot 應推估 combo=2
        perc.fsm.observe_hand_count(5)
        perc.extract_all_hand_cards = lambda frame, pp: (
            [make_card(str(i)) for i in range(3)],
            [config.ROI_MAP["my_hand_slots"][i] for i in range(3)],
        )
        perc._color_ratio = lambda img, hsv: 0.0
        # 空白 stub 畫面偵測不到場上數量，mock 為滿場 5 格
        perc.detect_board_boxes = lambda frame, side: \
            config.board_slot_boxes(5, side)
        orb_values = {"ep": (1, True), "sep": (2, True),
                      "opp_ep": (0, False), "opp_sep": (1, True)}
        perc._read_orb_count = lambda frame, roi, hsv, key, max_orbs=2: \
            orb_values[key]
        return perc

    def test_snapshot_fills_state(self):
        perc = self._make_perception()
        # 墓地 OCR：以 key 區分的假讀值
        orig_safe = perc._read_int_safe

        def fake_safe(img, key, default, lo, hi):
            values = {"my_hp": (18, True), "opp_hp": (15, True),
                      "my_graveyard": (6, True), "opp_graveyard": (9, True)}
            return values.get(key, orig_safe(img, key, default, lo, hi))

        perc._read_int_safe = fake_safe
        # 場上從者 OCR 回 hp>0，讓土印掃描有卡可數（5 格皆土印 -> clamp 5）
        perc._read_int = lambda img, default=0: 2
        env, boxes = perc.capture_full_snapshot()
        self.assertIsNotNone(env)
        self.assertEqual(env.hp, [18, 15])
        self.assertEqual(env.ep[0], 1)
        self.assertEqual(env.sep[0], 2)
        self.assertEqual(env.ep[1], 2)  # 低信心回退 FSM 值
        self.assertEqual(env.sep[1], 1)
        self.assertEqual(env.combo_count[0], 2)
        self.assertEqual(env.earth_sigils[0], 5)
        self.assertEqual(env.graveyard, [6, 9])
        self.assertIn("opp_ep", perc.last_snapshot_meta["low_confidence"])
        self.assertEqual(
            perc.last_snapshot_meta["opp_class"]["opp_class_id"], "unknown")

    def test_ocr_failure_falls_back_last_known(self):
        perc = self._make_perception()
        perc.last_known["my_graveyard"] = 11

        def boom(img):
            raise RuntimeError("ocr exploded")

        perc.ocr = boom
        value, ok = perc._read_int_safe(
            np.zeros((10, 10, 3), dtype=np.uint8),
            "my_graveyard", 0, 0, 40)
        self.assertEqual((value, ok), (11, False))


class TestCalibratorLabel(unittest.TestCase):
    def test_label_not_clipped(self):
        x, y = label_position(1900, 5, 1920, 1080)
        self.assertLessEqual(x + 150, 1920)
        self.assertGreaterEqual(y, 16)
        x, y = label_position(0, 500, 1920, 1080)
        self.assertEqual(x, 0)
        self.assertLess(y, 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
