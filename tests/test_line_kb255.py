# -*- coding: utf-8 -*-
"""線KB255：回放 banner/行動列列高裁切（Nai 核准直接修）。

banner 32px vs 20px 字+padding16+border4 只剩 12px 必裁；
action 32px vs 15px 字+padding16 偏緊。鎖定每列列高 >=
行距(字級*1.4 上取整)+垂直 padding+border，總高預算不變，
固定 1260x882，手牌/護符/信仰列不回退。
"""
import math, os, re, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import control_panel as cp  # noqa: E402


def _qss_rule(name):
    m = re.search(r"QLabel#%s \{([^}]*)\}" % name, cp.LIGHT_THEME_QSS)
    assert m, name
    return m.group(1)


def _font_px(rule):
    return int(re.search(r"font-size:(\d+)px", rule).group(1))


def _vertical_padding(rule):
    m = re.search(r"padding:(\d+)px(?:\s+\d+px)?\s*;", rule)
    return 2 * int(m.group(1)) if m else 0


def _vertical_border(rule):
    m = re.search(r"border:(\d+)px", rule)
    return 2 * int(m.group(1)) if m else 0


class TestBannerActionRowHeights(unittest.TestCase):
    # 列 -> (QSS 物件名, 顯式行數)
    ROWS = {
        "title": ("boardTitle", 1), "action": ("boardAction", 1),
        "banner": ("boardBanner", 1), "delta": ("boardDelta", 2),
        "leader": ("leaderBar", 1), "center": ("boardCenter", 1),
        "emblem": ("emblemCard", 1),
    }

    def test_each_row_fits_font_padding_border(self):
        h = cp.REPLAY_BOARD_ROW_HEIGHTS
        for row, (obj, lines) in self.ROWS.items():
            rule = _qss_rule(obj)
            need = (lines * math.ceil(_font_px(rule) * 1.4)
                    + _vertical_padding(rule)
                    + _vertical_border(rule))
            self.assertGreaterEqual(h[row], need,
                                    f"{row}/{obj}: {h[row]} < {need}")

    def test_banner_action_specific(self):
        h = cp.REPLAY_BOARD_ROW_HEIGHTS
        # 20px 字行距 28 + padding8 + border4 = 40
        self.assertGreaterEqual(h["banner"], 40)
        # 15px 字行距 21 + padding8 = 29，留餘裕
        self.assertGreaterEqual(h["action"], 36)
        self.assertEqual(
            cp.REPLAY_LABEL_VERTICAL_PADDING["boardBanner"], 12)
        self.assertEqual(
            cp.REPLAY_LABEL_VERTICAL_PADDING["boardAction"], 8)
        # min_height 與列高一致不互相打架
        self.assertLessEqual(
            cp.replay_label_min_height("✦ 進化 ✦", 28, "boardBanner"),
            h["banner"])
        self.assertLessEqual(
            cp.replay_label_min_height("打出", 21, "boardAction"),
            h["action"])

    def test_hand_board_emblem_not_regressed_and_budget(self):
        h = cp.REPLAY_BOARD_ROW_HEIGHTS
        self.assertGreaterEqual(h["hand"], 72)
        self.assertGreaterEqual(h["board"], 72)
        self.assertGreaterEqual(h["emblem"], 40)
        self.assertGreaterEqual(h["delta"], 40)
        board = (h["title"] + h["action"] + h["banner"]
                 + 2 * h["delta"]
                 + 2 * (h["leader"] + h["hand"] + h["board"]
                        + h["emblem"]) + h["center"])
        # 線MJ255：真實總高（列+間隔+邊距）不超過修復前722
        total = (board + cp.REPLAY_BOARD_ROW_SPACING * 14
                 + cp.REPLAY_BOARD_VERTICAL_MARGINS)
        self.assertLessEqual(total, 722)
        self.assertEqual(cp.REPLAY_DIALOG_FIXED_SIZE, (1260, 882))


if __name__ == "__main__":
    unittest.main()
