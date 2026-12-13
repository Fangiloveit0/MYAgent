"""Step 30 測試：實機截圖修正（記牌器扣減/計數器精簡）。

Step31（Gemini 審查 Step29-30 #1/#7）更新：
- #1 unknown_deduction 只計手牌未辨識佔位；已知 id 衍生卡
  在 hand/seen 一律不誤扣（期望 total 40/39）。
- #7 test_counter_short 改直接呼叫 format_counter_state
  驗證輸出（含 clamp 邊界），不再讀原始碼字串斷言。
執行：python3 tests/test_step30.py（在 step31/ 目錄下）
"""
import os
import sys
import types
import unittest
from collections import Counter

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    # module_5_perception import 依賴環境套件；比照其他
    # test_step 的 stub 模式（本環境未裝 cv2/torch 等）。
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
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
    rapid = types.ModuleType("rapidocr_onnxruntime")
    rapid.RapidOCR = object
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtWidgets = qt_widgets
    sys.modules.setdefault("PyQt6", pyqt6)
    sys.modules.setdefault("PyQt6.QtWidgets", qt_widgets)


_install_stubs()

from tracker_panel import build_from_managers  # noqa: E402
from module_5_perception import (  # noqa: E402
    MAX_EVIDENCE, format_counter_state)


class DB:
    cards = {str(i): {"id": str(i), "name": f"c{i}", "cost": 1,
                      "class_id": 2, "type": "follower"}
             for i in range(1, 50)}


class Mgr:
    db = DB()
    has_imported_deck = True
    active_deck_ids = [str(i % 10 + 1) for i in range(40)]
    active_deck_name = "x"

    def get_remaining_self_deck(self, hand, seen):
        used = Counter(hand + seen)
        out = []
        for cid in self.active_deck_ids:
            if used[cid] > 0:
                used[cid] -= 1
            else:
                out.append(DB.cards[cid])
        return out


class Belief:
    db = DB()
    exposed_cards = {}
    active_class_id = "unknown"
    opp_unidentified_count = 2

    def get_posteriors(self):
        return []


class TestUnknownDeduction(unittest.TestCase):
    def test_unknown_deduction(self):
        # 既有案例：5 張未辨識佔位 + 手牌 1 張命中 + seen 1 張
        # 命中 -> 40 - 2 命中 - 5 未辨識 = 33（期望不變）
        panel = build_from_managers(
            Mgr(), Belief(),
            hand_ids=["unknown_hand"] * 5 + ["1"], seen_ids=["2"])
        self.assertEqual(panel["self"]["total_remaining"], 33)
        self.assertTrue(panel["self"]["estimated"])
        self.assertEqual(panel["self"]["unknown_deduction"], 5)
        self.assertEqual(panel["self"]["opp_unidentified"], 2)

    def test_seen_tokens_not_deducted(self):
        # #1：seen 三張已知 id 衍生卡（牌組外 20/21/22）不扣，
        # 只扣手牌命中的 1 張 -> 39（修正前誤扣為 36）
        panel = build_from_managers(
            Mgr(), Belief(), hand_ids=["1"],
            seen_ids=["20", "21", "22"])
        self.assertEqual(panel["self"]["total_remaining"], 39)
        self.assertEqual(panel["self"]["unknown_deduction"], 0)
        self.assertFalse(panel["self"]["estimated"])

    def test_hand_token_not_deducted(self):
        # #1：手上已知 id 衍生卡同樣不扣 -> 40（修正前 39）
        panel = build_from_managers(
            Mgr(), Belief(), hand_ids=["20"], seen_ids=[])
        self.assertEqual(panel["self"]["total_remaining"], 40)
        self.assertEqual(panel["self"]["unknown_deduction"], 0)

    def test_unknown_placeholders_still_deducted(self):
        # 未辨識佔位在手牌仍推估扣減；seen 命中照常扣
        panel = build_from_managers(
            Mgr(), Belief(),
            hand_ids=["unknown_hand"] * 2 + ["1"], seen_ids=["2"])
        self.assertEqual(panel["self"]["total_remaining"], 36)
        self.assertEqual(panel["self"]["unknown_deduction"], 2)
        self.assertTrue(panel["self"]["estimated"])

    def test_unit_and_empty_placeholders_deducted(self):
        panel = build_from_managers(
            Mgr(), Belief(), hand_ids=["unit", ""], seen_ids=[])
        self.assertEqual(panel["self"]["total_remaining"], 38)
        self.assertEqual(panel["self"]["unknown_deduction"], 2)


class TestCounterShort(unittest.TestCase):
    def test_counter_short(self):
        # #7：直接呼叫驗證精簡格式輸出
        self.assertEqual(
            format_counter_state(
                {"evidence_count": 5, "rally_count": 10}),
            "證5/0 連10/0(0/0) 融0/0（推估）")

    def test_counter_clamp_boundary(self):
        # clamp 邊界：證據上限 MAX_EVIDENCE（30）
        self.assertEqual(MAX_EVIDENCE, 30)
        self.assertEqual(
            format_counter_state({"evidence_count": 999}),
            "證30/0 連0/0(0/0) 融0/0（推估）")
        self.assertEqual(
            format_counter_state({"evidence_count": -5}),
            "證0/0 連0/0(0/0) 融0/0（推估）")
        self.assertEqual(
            format_counter_state(None),
            "證0/0 連0/0(0/0) 融0/0（推估）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
