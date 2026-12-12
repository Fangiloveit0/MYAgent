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
# TODO (Step 1 待校準): 以下新增 ROI（ep_orbs / sep_orbs / opp_ep_orbs /
# opp_sep_orbs / my_graveyard / opp_graveyard / opp_class_icon）為無實機截圖
# 時的合理佔位值，必須以 module_7_calibrator.py --mode check 產生的
# data/roi_debug_preview.png 實機校準後才能信任讀數。EP/SEP 可能位於同一
# 區域並隨回合進程狀態轉換（進化點解鎖後才顯示），讀取邏輯須容忍讀不到。
UNCALIBRATED_ROIS = (
    "ep_orbs", "sep_orbs", "opp_ep_orbs", "opp_sep_orbs",
    "my_graveyard", "opp_graveyard", "opp_class_icon",
)
ROI_MAP = {
    "opp_hp": (0.480, 0.075, 0.525, 0.125),
    "my_hp": (0.480, 0.720, 0.525, 0.770),
    "my_pp": (0.835, 0.625, 0.935, 0.675),
    "extra_pp_btn": (0.835, 0.700, 0.955, 0.745),
    "end_turn_btn": (0.845, 0.455, 0.955, 0.545),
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
    # --- Step 1 新增（佔位座標，TODO 待 roi_debug_preview.png 校準）---
    # 我方進化點 / 超進化點圓球：暫置於 PP 顯示左側上下兩列
    "ep_orbs": (0.760, 0.620, 0.830, 0.665),
    "sep_orbs": (0.760, 0.675, 0.830, 0.720),
    # 對手進化點 / 超進化點圓球：暫置於畫面上方右側
    "opp_ep_orbs": (0.760, 0.035, 0.830, 0.080),
    "opp_sep_orbs": (0.760, 0.090, 0.830, 0.135),
    # 雙方墓地數字：暫置於右側牌庫區域上下
    "my_graveyard": (0.905, 0.760, 0.965, 0.830),
    "opp_graveyard": (0.905, 0.170, 0.965, 0.240),
    # 對手職業徽章：暫置於對手主戰者頭像左側（僅擷取保留，尚未分類）
    "opp_class_icon": (0.425, 0.055, 0.475, 0.145),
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
# TODO (Step 1 待校準): EP 圓球亮起時的金黃色與 SEP 圓球紫色閾值為佔位估計，
# 須以 roi_debug_preview.png 與實機截圖校準；讀不到時感知層回退 last-known。
HSV_EP_ORB = ((18, 90, 90), (38, 255, 255))          # 進化點圓球（金黃，佔位）
HSV_SEP_ORB = HSV_PURPLE_SEVO                        # 超進化點圓球（紫，佔位）
