"""Step 21 測試（子任務 C）：overlay 視覺改善。

執行：python3 tests/test_step21.py（在 step21/ 目錄下）
涵蓋 overlay 設定（預設/clamp/讀取容錯）、狀態列精簡、
面板字體/行距/寬度縮放、建議標籤避開手牌區與場上中央。
Linux 無 PyQt6，以 stub 模組替代（同 test_step20.py 模式）。
"""
import json
import os
import sys
import tempfile
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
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
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QWidget:
        def setWindowFlags(self, flags):
            self._flags = flags

        def setAttribute(self, attr):
            pass

        def setGeometry(self, *a):
            pass

        def update(self):
            self._updated = getattr(self, "_updated", 0) + 1

    qt_widgets.QWidget = QWidget
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore = qt_core
    pyqt6.QtGui = qt_gui
    pyqt6.QtWidgets = qt_widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)


_install_stubs()

from config import (  # noqa: E402
    board_slot_boxes, default_overlay_config, hand_slot_boxes,
    load_overlay_config, normalize_overlay_config, save_overlay_config)
from module_6_overlay import (  # noqa: E402
    BOARD_CENTER_ZONE, HAND_ZONE_TOP_RATIO, TacticalOverlay,
    action_label_position, action_label_size, compact_status_text,
    overlay_font_sizes, overlay_line_height, overlay_panel_alpha,
    panel_max_name_chars, status_bar_rect, tracker_panel_lines,
    tracker_panel_rect)

W, H = 1920, 1080


def overlaps(rect, zone_ratio):
    """rect=(x,y,w,h) px 是否與正規化 zone (x1,y1,x2,y2) 重疊。"""
    x, y, w, h = rect
    zx1, zy1 = zone_ratio[0] * W, zone_ratio[1] * H
    zx2, zy2 = zone_ratio[2] * W, zone_ratio[3] * H
    return x < zx2 and x + w > zx1 and y < zy2 and y + h > zy1


class TestStep21OverlayConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = default_overlay_config()
        self.assertEqual(cfg, {
            "panel_opacity": 0.80, "font_size": 10,
            "panel_width_ratio": 0.20, "status_compact": True})
        self.assertEqual(normalize_overlay_config(None), cfg)
        self.assertEqual(normalize_overlay_config({}), cfg)

    def test_clamp_ranges(self):
        cfg = normalize_overlay_config({
            "panel_opacity": 5.0, "font_size": 99,
            "panel_width_ratio": 0.99, "status_compact": False})
        self.assertEqual(cfg["panel_opacity"], 1.00)
        self.assertEqual(cfg["font_size"], 16)
        self.assertEqual(cfg["panel_width_ratio"], 0.30)
        self.assertFalse(cfg["status_compact"])
        cfg = normalize_overlay_config({
            "panel_opacity": 0.0, "font_size": 1,
            "panel_width_ratio": 0.01})
        self.assertEqual(cfg["panel_opacity"], 0.30)
        self.assertEqual(cfg["font_size"], 8)
        self.assertEqual(cfg["panel_width_ratio"], 0.12)

    def test_fault_tolerance_per_field(self):
        # 單欄異常只回該欄預設，其餘照常；bool 不是合法數值
        cfg = normalize_overlay_config({
            "panel_opacity": "abc", "font_size": True,
            "panel_width_ratio": 0.25, "status_compact": "false"})
        self.assertEqual(cfg["panel_opacity"], 0.80)
        self.assertEqual(cfg["font_size"], 10)
        self.assertEqual(cfg["panel_width_ratio"], 0.25)
        self.assertFalse(cfg["status_compact"])
        for bad in (float("nan"), float("inf"), None, [], {}):
            cfg = normalize_overlay_config({"panel_opacity": bad})
            self.assertEqual(cfg["panel_opacity"], 0.80, bad)
        self.assertEqual(normalize_overlay_config([1, 2]),
                         default_overlay_config())
        # 數值字串與 0/1 可接受
        cfg = normalize_overlay_config(
            {"font_size": "12", "status_compact": 0})
        self.assertEqual(cfg["font_size"], 12)
        self.assertFalse(cfg["status_compact"])

    def test_load_missing_corrupt_and_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "nope.json")
            self.assertEqual(load_overlay_config(missing),
                             default_overlay_config())
            corrupt = os.path.join(tmp, "bad.json")
            with open(corrupt, "w", encoding="utf-8") as f:
                f.write("{not json")
            self.assertEqual(load_overlay_config(corrupt),
                             default_overlay_config())
            partial = os.path.join(tmp, "partial.json")
            with open(partial, "w", encoding="utf-8") as f:
                json.dump({"font_size": 14, "unknown_key": 1}, f)
            cfg = load_overlay_config(partial)
            self.assertEqual(cfg["font_size"], 14)
            self.assertEqual(cfg["panel_opacity"], 0.80)

    def test_save_roundtrip_clamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "overlay_config.json")
            save_overlay_config(
                {"panel_opacity": 2.0, "status_compact": False}, path)
            cfg = load_overlay_config(path)
            self.assertEqual(cfg["panel_opacity"], 1.00)
            self.assertFalse(cfg["status_compact"])


class TestStep21OverlayStatus(unittest.TestCase):
    def test_compact_keeps_match_turn_opponent_only(self):
        text = ("對局 #3 | Turn 5 | 牌組: 中速夜魔 | "
                "對手: 跳費龍 (62.3%)")
        self.assertEqual(compact_status_text(text),
                         "對局 #3 | Turn 5 | 對手: 跳費龍 (62.3%)")

    def test_compact_summary_keeps_opponent_confidence(self):
        text = ("預估勝率: 55.0% | 建議步驟: 3 | 耗時: 800ms | "
                "sims: 20 | 對手: 中速夜魔 (prior 40.0%，未曝光)")
        out = compact_status_text(text)
        self.assertEqual(out, "對手: 中速夜魔 (prior 40.0%，未曝光)")
        self.assertNotIn("勝率", out)

    def test_compact_off_returns_original(self):
        text = "對局 #3 | Turn 5 | 牌組: 中速夜魔 | 對手: 跳費龍 (62.3%)"
        self.assertEqual(compact_status_text(text, compact=False), text)

    def test_transient_messages_preserved(self):
        for text in ("等待對局（進入對局後自動開始記牌與推斷）",
                     "對局 #3 | 等待畫面更新",
                     "擷取失敗：請確認遊戲處於無邊框視窗模式",
                     "⚡ 正在進行 8 樹平行 ISMCTS 推演...",
                     "SV AI v2.0 待命中 | 按 Alt + S 分析當前回合"):
            self.assertEqual(compact_status_text(text), text)

    def test_long_archetype_truncated_confidence_kept(self):
        text = "對局 #1 | Turn 2 | 對手: 超級無敵長的構築名稱啊啊啊啊 (71.2%)"
        out = compact_status_text(text)
        self.assertIn("(71.2%)", out)
        self.assertIn("…", out)
        self.assertLess(len(out), len(text))

    def test_overlay_display_status_respects_setting(self):
        overlay = TacticalOverlay(W, H, overlay_config={})
        overlay.update_status_bar(
            "對局 #3 | Turn 5 | 牌組: 中速夜魔 | 對手: 跳費龍 (62.3%)")
        self.assertNotIn("牌組", overlay.display_status_text())
        overlay.set_overlay_config({"status_compact": False})
        self.assertIn("牌組", overlay.display_status_text())
        # 原始文字不被精簡改寫
        self.assertIn("牌組", overlay.status_text)


class TestStep21OverlayLayout(unittest.TestCase):
    def test_font_and_line_height_scale(self):
        small = overlay_font_sizes({"font_size": 8})
        base = overlay_font_sizes(None)
        large = overlay_font_sizes({"font_size": 16})
        self.assertEqual(base["row"], 10)
        self.assertEqual(base["title"], 11)
        self.assertLess(small["row"], base["row"])
        self.assertGreater(large["row"], base["row"])
        self.assertGreaterEqual(small["reason"], 7)
        self.assertLess(overlay_line_height({"font_size": 8}),
                        overlay_line_height(None))
        self.assertLess(overlay_line_height(None),
                        overlay_line_height({"font_size": 16}))

    def test_panel_alpha_from_opacity(self):
        self.assertEqual(overlay_panel_alpha(None), 204)
        self.assertEqual(overlay_panel_alpha({"panel_opacity": 1.0}), 255)
        self.assertLess(overlay_panel_alpha({"panel_opacity": 0.3}), 100)

    def test_panel_rect_width_and_bottom_above_hand(self):
        x, y, w, h = tracker_panel_rect(W, H, 40, None)
        self.assertEqual(w, int(W * 0.20))
        self.assertLess(w, int(W * 0.215))  # 窄於舊版，減少左側遮擋
        self.assertLessEqual(y + h, HAND_ZONE_TOP_RATIO * H)
        _, _, w2, _ = tracker_panel_rect(
            W, H, 40, {"panel_width_ratio": 0.28})
        self.assertGreater(w2, w)
        # 行數少時高度隨行數縮小
        self.assertLess(tracker_panel_rect(W, H, 3, None)[3], h)

    def test_name_chars_follow_width_and_font(self):
        narrow = panel_max_name_chars(230, 10)
        wide = panel_max_name_chars(576, 10)
        big_font = panel_max_name_chars(384, 16)
        self.assertLess(narrow, wide)
        self.assertLess(big_font, panel_max_name_chars(384, 10))
        self.assertGreaterEqual(narrow, 8)
        self.assertLessEqual(wide, 20)

    def test_tracker_lines_use_name_chars(self):
        panel = {"self": {"total_remaining": 3, "rows": [{
            "cost": 3, "name": "一二三四五六七八九十甲乙丙丁戊己",
            "count": 3, "next_draw_prob": 0.1}]},
            "opponent": {"archetype_name": "未知構築", "confidence": None,
                         "rows": []}}
        default_text = "\n".join(t for t, _ in tracker_panel_lines(panel))
        wide_text = "\n".join(
            t for t, _ in tracker_panel_lines(panel, max_name_chars=18))
        self.assertIn("…", default_text)
        self.assertIn("一二三四五六七八九十甲乙丙丁戊己", wide_text)

    def test_status_bar_shrinks_in_compact(self):
        text = "對局 #3 | Turn 5 | 對手: 中速夜魔 (62.3%)"
        _, _, w, h = status_bar_rect(text, W, H, None)
        self.assertLess(w, 620)  # 舊版固定寬
        _, _, w_full, _ = status_bar_rect(
            text + " | 牌組: 中速夜魔 | 預估勝率: 55% | 耗時: 800ms",
            W, H, {"status_compact": False})
        self.assertGreater(w_full, w)
        self.assertGreater(
            status_bar_rect(text, W, H, {"font_size": 16})[3], h)

    def test_action_label_avoids_hand_and_center(self):
        label_w, label_h = 260, 42
        boxes = [hand_slot_boxes(6)[2], hand_slot_boxes(9)[0],
                 hand_slot_boxes(9)[8], board_slot_boxes(3, "my")[1],
                 board_slot_boxes(3, "opp")[1]]
        for box in boxes:
            x, y = action_label_position(box, label_w, label_h, W, H)
            rect = (x, y, label_w, label_h)
            self.assertFalse(
                overlaps(rect, (0.0, HAND_ZONE_TOP_RATIO, 1.0, 1.0)),
                f"label {rect} overlaps hand zone for box {box}")
            self.assertFalse(
                overlaps(rect, BOARD_CENTER_ZONE),
                f"label {rect} overlaps board center for box {box}")
            self.assertGreaterEqual(x, 0)
            self.assertLessEqual(x + label_w, W)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(y + label_h, H)

    def test_action_label_not_covering_own_box(self):
        # 結束回合鈕在右側：標籤不可壓住按鈕本身
        box = (0.857, 0.344, 0.976, 0.549)
        x, y = action_label_position(box, 260, 42, W, H)
        self.assertFalse(overlaps((x, y, 260, 42), box))

    def test_action_label_size_scales_with_font(self):
        lines = ["[1] 打出：某張卡", "鋪場·勝率 +2.0%"]
        w1, h1 = action_label_size(lines, None)
        w2, h2 = action_label_size(lines, {"font_size": 16})
        self.assertGreaterEqual(w1, 205)
        self.assertGreater(h2, h1)
        self.assertGreaterEqual(w2, w1)
        self.assertLess(action_label_size(lines[:1], None)[1], h1)

    def test_overlay_config_clamped_on_init(self):
        overlay = TacticalOverlay(
            W, H, overlay_config={"font_size": 99, "panel_opacity": -1})
        self.assertEqual(overlay.overlay_config["font_size"], 16)
        self.assertEqual(overlay.overlay_config["panel_opacity"], 0.30)



# --- Step21 effects P0/P1（父代理追加）---
import sys as _sys, types as _types, os as _os
try:
    import pydantic  # noqa
except ImportError:
    _m = _types.ModuleType('pydantic')
    class _BM:
        def __init__(self, **k): pass
    _m.BaseModel = _BM; _m.Field = lambda default=None, **k: default
    _sys.modules['pydantic'] = _m
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), '..', 'sv_ai_v2'))
from compile_effects_llm import compile_with_local_heuristic as _c

def _acts(r): return [a['action_type'] for b in r['branches'] for a in b['actions']]

class TestStep21Effects(unittest.TestCase):
    def test_wb_mechanics_flagged(self):
        # Step22: WB 機制/雙方抽/隨機目標已支援（計數器近似），不再標記
        for t in ["策動：抽1張牌。", "證據_2：回復自己的主戰者3點生命。",
                  "融合：將手牌中1張從者與此卡融合，自身獲得+2/+2。",
                  "連携_3：抽1張牌。", "雙方玩家各抽1張牌。",
                  "入場曲 給予隨機1個敵方從者3點傷害。"]:
            self.assertFalse(_c(t)['needs_llm'], t)
    def test_unknown_condition_flagged(self):
        # Step22: 生命門檻已支援；真正未知條件仍標記
        self.assertFalse(_c("入場曲 若自己的生命值為10以下，抽2張牌。")['needs_llm'])
        self.assertTrue(_c("入場曲 若對手手牌有法術，抽1張牌。")['needs_llm'])
        self.assertFalse(_c("入場曲 抽1張牌。")['needs_llm'])
    def test_turn_start_flagged_not_end(self):
        # Step22: start_of_turn trigger 已支援
        r = _c("自己回合開始時，回復自己的主戰者2點生命。")
        self.assertFalse(r['needs_llm'])
        self.assertEqual([b['trigger'] for b in r['branches']], ['start_of_turn'])
    def test_keyword_context_not_static(self):
        r = _c("入場曲 若敵方場上有守護從者，破壞1個敵方從者。")
        self.assertNotIn('ward', r['keywords'])
        r2 = _c("召喚1個2/2並具有【守護】的騎士。")
        self.assertNotIn('ward', r2['keywords'])
        self.assertEqual(r2['branches'][0]['actions'][0]['keyword'], 'ward')
    def test_p1_phrases(self):
        self.assertIn('destroy_opp_follower', _acts(_c("消滅1個敵方從者。")))
        self.assertIn('buff_self', _acts(_c("自身的攻擊力+2。")))
        self.assertIn('buff_all_ally', _acts(_c("自己的全體從者攻擊力+1。")))
    def test_super_evolved_extra_split(self):
        r = _c("入場曲 抽1張牌。若自己已超進化，則額外給予敵方主戰者2點傷害。")
        self.assertFalse(r['needs_llm'])
        self.assertEqual([b['condition_type'] for b in r['branches']],
                         ['none', 'super_evolved_state'])
    def test_evolve_target_flagged(self):
        # Step22: 非 fanfare 指定目標以最佳目標近似，不再標記
        self.assertFalse(_c("進化時，破壞1個敵方從者。")['needs_llm'])

if __name__ == "__main__":
    unittest.main(verbosity=2)
