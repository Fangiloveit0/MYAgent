# -*- coding: utf-8 -*-
"""線MJ255：回放中央紅色攻擊連線列文字裁切（Nai 2026-12-16 截圖）。

根因：boardAttackLink 16px 字+padding12+border6 需約41px，
卻共用 boardCenter 的 center 列高 22px，文字上下被切；
REPLAY_LABEL_VERTICAL_PADDING 又缺 boardAttackLink，
min_height 下限少算留白。鎖定 center 列高容得下連線標籤、
留白登記正確，且戰場總高（含列間距/邊距）不增。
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


class TestAttackLinkRowHeight(unittest.TestCase):
    def test_center_row_fits_attack_link(self):
        rule = _qss_rule("boardAttackLink")
        font = int(re.search(r"font-size:(\d+)px", rule).group(1))
        pad = 2 * int(re.search(
            r"padding:(\d+)px", rule).group(1))
        border = 2 * int(re.search(r"border:(\d+)px", rule).group(1))
        need = math.ceil(font * 1.4) + pad + border
        self.assertGreaterEqual(
            cp.REPLAY_BOARD_ROW_HEIGHTS["center"], need,
            f"center {cp.REPLAY_BOARD_ROW_HEIGHTS['center']} < {need}")
        # 留白登記與 QSS 一致，min_height 不與固定列高打架
        self.assertEqual(
            cp.REPLAY_LABEL_VERTICAL_PADDING["boardAttackLink"],
            pad + border)
        self.assertLessEqual(
            cp.replay_label_min_height(
                "攻擊者 ⚔ ━━━━━▶ 目標", math.ceil(font * 1.4),
                "boardAttackLink"),
            cp.REPLAY_BOARD_ROW_HEIGHTS["center"])

    def test_board_total_height_not_increased(self):
        # 15 列：title/action/banner/delta*2/雙方各4列/center
        # 列間距與上下邊距由常數鎖定，總高不得超過修復前
        # (列650 + 間距4*14 + 邊距16 = 722)
        h = cp.REPLAY_BOARD_ROW_HEIGHTS
        rows = (h["title"] + h["action"] + h["banner"]
                + 2 * h["delta"]
                + 2 * (h["leader"] + h["hand"] + h["board"]
                       + h["emblem"]) + h["center"])
        total = (rows + cp.REPLAY_BOARD_ROW_SPACING * 14
                 + cp.REPLAY_BOARD_VERTICAL_MARGINS)
        self.assertLessEqual(total, 722)
        self.assertEqual(cp.REPLAY_DIALOG_FIXED_SIZE, (1260, 882))


if __name__ == "__main__":
    unittest.main()
