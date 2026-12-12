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
# TODO (Step 1): 補齊 ep_orbs, sep_orbs, my_graveyard, opp_graveyard, opp_class_icon 座標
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
}

# 視覺色彩 HSV 閾值
HSV_GREEN_GLOW = ((38, 110, 110), (85, 255, 255))    # 可打出 / 可攻擊 / 減費圓圈
HSV_RED_COST = ((0, 120, 120), (12, 255, 255))       # 增費圓圈
HSV_PURPLE_SEVO = ((135, 90, 90), (168, 255, 255))   # 超進化無敵外框
