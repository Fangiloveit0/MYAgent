import os
import ctypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 強制啟用 Per-Monitor DPI 實體像素對齊
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DECKS_DIR = os.path.join(DATA_DIR, "decks")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DECKS_DIR, exist_ok=True)

CARDS_DB_PATH = os.path.join(DATA_DIR, "cards.json")
META_ARCHETYPES_PATH = os.path.join(DATA_DIR, "meta_archetypes.json")
MODEL_WEIGHTS_PATH = os.path.join(DATA_DIR, "sv_eval_model_v2.pt")

# 神經網路與模擬器全局維度契約
ACTION_SIZE = 160
ITEM_DIM = 16
GLOBAL_DIM = 18
MAX_HAND = 9
MAX_BOARD = 5

# 1920x1080 無邊框視窗標準化座標 (x1, y1, x2, y2)
# 2026-12-12 實機校準：依使用者 roi_debug_preview.png（1920x1080）量測。
# HP 為主戰者右側紅色盾牌數字、PP 為右側 PP 牌數字（不含 "PP" 字樣）、
# 墓地為左下「墓場 xN」與右上骷髏後數字、EP/SEP 為主戰者下方金/紫
# 徽章底部的兩顆菱形點（左下與右上的五個暗圓圈並非 EP/SEP，未納入）。
# UNCALIBRATED_ROIS 位置已對準，但語意/色彩閾值仍待實機確認：
# SEP 菱形在未解鎖回合呈灰色（亮起數 0 不等於 SEP=0，讀取回退
# last-known），opp_class_icon 分類器尚未實作。board/hand slots 為
# 空場/扇形手牌下無法完全驗證的保留值（手牌以動態費用圓圈偵測為主）。
UNCALIBRATED_ROIS = (
    "ep_orbs", "sep_orbs", "opp_ep_orbs", "opp_sep_orbs",
    "opp_class_icon",
)
ROI_MAP = {
    "opp_hp": (0.563, 0.085, 0.604, 0.145),
    "my_hp": (0.582, 0.690, 0.623, 0.750),
    "my_pp": (0.895, 0.565, 0.962, 0.630),
    "opp_pp": (0.895, 0.263, 0.962, 0.328),
    "extra_pp_btn": (0.840, 0.665, 0.985, 0.750),
    "end_turn_btn": (0.857, 0.344, 0.976, 0.549),
    "mulligan_btn": (0.430, 0.760, 0.570, 0.830),
    "turn_banner": (0.380, 0.440, 0.620, 0.540),
    "my_hand_slots": [
        (0.180 + i * 0.072, 0.810, 0.250 + i * 0.072, 0.970) for i in range(9)
    ],
    "my_board_slots": [
        (0.240 + i * 0.104, 0.510, 0.335 + i * 0.104, 0.645) for i in range(5)
    ],
    "opp_board_slots": [
        (0.240 + i * 0.104, 0.310, 0.335 + i * 0.104, 0.445) for i in range(5)
    ],
    # --- 2026-12-12 實機校準（見上方說明）---
    # 我方 EP/SEP：主戰者下方金色徽章(3) / 紫色徽章(5) 底部菱形點
    "ep_orbs": (0.422, 0.710, 0.462, 0.750),
    "sep_orbs": (0.535, 0.710, 0.577, 0.750),
    # 對手 EP/SEP：對手主戰者下方金色徽章(4) / 紫色徽章(6) 底部菱形點
    "opp_ep_orbs": (0.420, 0.175, 0.455, 0.210),
    "opp_sep_orbs": (0.546, 0.175, 0.581, 0.210),
    # 雙方墓地數字：左下「墓場 xN」的 N / 右上骷髏圖示後的 N
    "my_graveyard": (0.108, 0.835, 0.145, 0.882),
    "opp_graveyard": (0.945, 0.072, 0.980, 0.115),
    # 對手主戰者頭像（僅擷取保留，職業分類尚未實作）
    "opp_class_icon": (0.430, 0.035, 0.565, 0.175),
}


def validate_roi_map(roi_map: dict = None) -> None:
    """驗證所有 ROI 為 (x1, y1, x2, y2) 正規化座標且落在畫面內。

    單一 ROI 為 4 元組，槽位清單（my_hand_slots 等）為 4 元組的 list。
    任一座標不合法時 raise ValueError，避免校準時填錯格式卻靜默讀錯區域。
    """
    roi_map = ROI_MAP if roi_map is None else roi_map
    for name, value in roi_map.items():
        boxes = value if isinstance(value, list) else [value]
        for box in boxes:
            if len(box) != 4:
                raise ValueError(f"ROI {name} 必須是 (x1, y1, x2, y2)，收到 {box!r}")
            x1, y1, x2, y2 = box
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError(
                    f"ROI {name} 座標超出邊界或順序錯誤: {box!r}，"
                    "需滿足 0<=x1<x2<=1 且 0<=y1<y2<=1"
                )


validate_roi_map()

# 視覺色彩 HSV 閾值
HSV_GREEN_GLOW = ((38, 110, 110), (85, 255, 255))    # 可打出 / 可攻擊 / 減費圓圈
HSV_RED_COST = ((0, 120, 120), (12, 255, 255))       # 增費圓圈
HSV_PURPLE_SEVO = ((135, 90, 90), (168, 255, 255))   # 超進化無敵外框
# EP 菱形亮起為金黃色（實機圖每格比例約 0.14-0.21，高於 0.08 門檻）；
# SEP 菱形未解鎖時呈灰色（比例約 0.01），解鎖後預期轉紫，閾值待實機確認；
# 讀不到時感知層回退 last-known 並標低信心。
HSV_EP_ORB = ((18, 90, 90), (38, 255, 255))          # 進化點菱形（金黃）
HSV_SEP_ORB = HSV_PURPLE_SEVO                        # 超進化點菱形（紫，待確認）
# 回合結束圓鈕在我方回合為藍色（實機圖藍色比例約 0.35，綠色比例為 0），
# 以此判斷 is_my_turn；對手回合的按鈕顏色待實機確認。
HSV_END_TURN_BLUE = ((85, 80, 80), (105, 255, 255))
