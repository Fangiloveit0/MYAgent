import json
import math
import os
import sys
import ctypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 強制啟用 Per-Monitor DPI 實體像素對齊
except Exception:
    pass


def base_dir() -> str:
    """程式基準目錄（Step 17 PyInstaller 打包準備）。

    一般執行：本檔案所在目錄（sv_ai_v2/）。PyInstaller frozen
    執行：exe 所在目錄，使 data/（卡片庫、權重、對局紀錄）
    寫在 exe 旁可寫位置，而非 _MEIPASS 暫存解壓目錄。
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = base_dir()
# 平行雙臂：SV_DATA_DIR 指定本臂 data 目錄（B 臂子程序），
# 未設＝原 data/ 向後相容。SV_ARM 為臂別標籤（QSettings 隔離）。
ARM_NAME = (os.environ.get("SV_ARM") or "").strip()
_env_data = (os.environ.get("SV_DATA_DIR") or "").strip()
DATA_DIR = (os.path.abspath(_env_data) if _env_data
            else os.path.join(BASE_DIR, "data"))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data")


def data_rel(*parts) -> str:
    """data 內檔案的相對路徑常數；SV_DATA_DIR 設定時回絕對
    路徑，os.path.join(base, 絕對路徑) 自動以絕對路徑為準，
    既有 join(base, *_REL) 呼叫端不需改即完成臂隔離。"""
    if _env_data:
        return os.path.join(DATA_DIR, *parts)
    return os.path.join("data", *parts)


def _shared_data_path(name) -> str:
    """唯讀共用檔（cards/meta）：B 臂目錄有副本用副本，
    沒有退回 A 臂 data/，避免 B 臂因缺卡庫起不來。"""
    candidate = os.path.join(DATA_DIR, name)
    if os.path.exists(candidate) or DATA_DIR == DEFAULT_DATA_DIR:
        return candidate
    fallback = os.path.join(DEFAULT_DATA_DIR, name)
    return fallback if os.path.exists(fallback) else candidate
DECKS_DIR = os.path.join(DATA_DIR, "decks")
# Step 31：import 時建立 data 目錄失敗（exe 放在唯讀位置等）
# 不可讓整個程式崩潰；startup_check.ensure_data_dirs 會在
# 啟動時重試並印中文修復提示。
try:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DECKS_DIR, exist_ok=True)
except OSError:
    pass


def resource_path(*parts, base=None, meipass=None,
                  exists=os.path.exists) -> str:
    """唯讀資源路徑（meta_decks/、examples/ 等，Step 31）。

    優先序：程式目錄旁（原始碼版即 sv_ai_v2/；打包版由
    build_exe.bat 把資源複製到 exe 旁）-> PyInstaller
    _MEIPASS/_internal 內的 datas 備份 -> 程式目錄旁預設路徑
    （不存在時回此，讓錯誤訊息指向使用者可自行補放的位置）。
    base/meipass/exists 可注入供測試。
    """
    base = BASE_DIR if base is None else base
    candidate = os.path.join(base, *parts)
    if exists(candidate):
        return candidate
    if meipass is None:
        meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = os.path.join(meipass, *parts)
        if exists(bundled):
            return bundled
    return candidate

CARDS_DB_PATH = _shared_data_path("cards.json")
META_ARCHETYPES_PATH = _shared_data_path("meta_archetypes.json")
MODEL_WEIGHTS_PATH = os.path.join(DATA_DIR, "sv_eval_model_v2.pt")

# 神經網路與模擬器全局維度契約
# 策動：160-164 主動策動槽位（合併實體索引 0-4）。
# 融合獨立補丁（待 Nai 同意採用，與策動兩套邏輯不混用）：
# 165-245 手牌融合，編碼=融合卡手牌索引*9+素材手牌索引。
ACTION_SIZE = 246
ENGAGE_ACTION_BASE = 160
FUSION_ACTION_BASE = 165
ITEM_DIM = 24  # Step215 Nai核准擴充
GLOBAL_DIM = 47  # Step340 Nai核准職業身分 32->47
# Step340 職業身分佈局：global 32-38 自己職業 one-hot
# （class_id 1-7），39-46 對手職業 one-hot（1-7＋unknown）。
# Step342 職業身分併主線（判讀 B-A 啟發式 +8.0pp、後攻
# 45%、快照 -1.0pp，Nai 2026-12-18 核准）：預設啟用，
# SV_CLASS_IDENTITY=0 才回退全零（回退對照臂/舊權重評估，
# 新欄為零的舊權重 identity 開著函數不變）。
# SV_CLASS_DROPOUT 預設 0.2（訓練每局以此機率把對手職業
# 遮成 unknown，防 live 辨識 unknown 時不一致）；評估路徑
# 明示設 0（model_progress/對照評估），live 快照
# class_masked=False 不受影響。
def class_identity_enabled() -> bool:
    return (os.environ.get("SV_CLASS_IDENTITY") or "").strip() != "0"

# Step357 card_id 身分（Nai 2026-12-19 核准契約
# 246/47/24+ID19）：SV_CARD_ID 預設 0（A 臂全遮
# unknown），B 臂下拉設 1 開。encode 永遠寫真值 ID，
# 遮蔽在模型輸入/訓練讀取做，兩臂 buffer 同形。
# SV_CARD_ID_MASKED=1 為 B-masked 評估切片（遮 ID
# 打一輪，確認 live 認不出時不崩），優先於 SV_CARD_ID。
def card_id_enabled() -> bool:
    if (os.environ.get("SV_CARD_ID_MASKED") or "").strip() == "1":
        return False
    return (os.environ.get("SV_CARD_ID") or "").strip() == "1"

def class_dropout_rate() -> float:
    raw = os.environ.get("SV_CLASS_DROPOUT")
    if raw is None or not str(raw).strip():
        return 0.2
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.2
    return min(1.0, max(0.0, v)) if v == v else 0.2
MAX_HAND = 9
MAX_BOARD = 5

# Step215 特徵佈局（Nai核准：hand (9,24)、board (5,24)、
# global 32；舊權重/buffer 全廢須重訓）。
# global 18-31：18/19 證據我/敵/10、20/21 信仰/10、
# 22/23 連携/20、24/25 融合次數/10、26/27 護符數/5、
# 28/29 紋章數/5、30 敵土印/5、31 敵連擊/10。
# item 16-23 board 護符列：16 護符實體、17 倒數(cd+1)/11、
# board 從者列 16 斬殺比/17 斬殺距離（線LE255，dim3 區分列型態）、
# 18 證據量/10、19 土印量/15、20 策動已用、21 光紋、
# 22 沉默、23 本回合進場。hand：16 奧義計數/15、
# 17 融合次數/5、18 融合卡、19 爆能可用、20 增幅/10、
# 21 策動卡、22 倒數護符、23 中立。
# Step26A 舊佈局 0-15 保留：
# 共用通道 0-8（hand/board 語意對齊，DeepSets 分開編碼但對齊
# 有助遷移）：0 費用/10、1 ATK/12（夾 15）、2 HP/12（夾 15，
# board 為當前 HP）、3 hand 類型碼（從者1/護符0.5/法術0.25，
# 非零使 SetEncoder mask 不誤判空位）/ board 存在=1、
# 4 hand 疾馳 / board 可打臉、5 hand 突進 / board 可攻擊、
# 6 守護、7 必殺、8 吸血。
# board 9-15：9 潛行(ambush)、10 威壓(intimidate)、
# 11 進化序數（0/進化0.5/超進化1）、12 限制碼
# (untargetable*4+cannot_attack*2+double_attack可用*1)/7、
# 13 受傷比例 1-HP/maxHP、14 免傷（immune_damage 或超進化
# 當回合 immune_turn）、15 sevo_face/5。
# hand 9-15（已滿，壓縮打包）：9 draw/3、10 dmg_face/8、
# 11 dmg_follower/8、12 heal/8、13 (ramp*4+ambush*2+
# intimidate*1)/7、14 buff合計/8 + Step22旗標碼/128
# (untargetable*8+immune_damage*4+cannot_attack*2+
# double_attack*1，偏移 < buff 量化步距 1/8 故可唯一解碼)、
# 15 sevo_face/5。打包取捨：旗標步距小於專屬通道，但
# 16 維已滿且不改形狀下唯一可逆編碼；舊權重需重訓。

# Step 24: 單人/特殊模式（實機 BOSS 戰雙方血量 25、牌庫 45 張）。
# 一般對戰血量 20 / 牌庫 40 僅為基準，不是合理值上限；偵測與
# OCR clamp 放寬至 30 / 60，超過基準時標示特殊模式（見
# tracker_panel.detect_special_mode），記牌仍以 40 張牌組計。
LEADER_HP_NORMAL = 20
LEADER_HP_MAX = 30
DECK_SIZE_NORMAL = 40
DECK_COUNT_MAX = 60

# 1920x1080 無邊框視窗標準化座標 (x1, y1, x2, y2)
# 2026-12-12 實機校準：依使用者 roi_debug_preview.png（1920x1080）量測。
# HP 為主戰者右側紅色盾牌數字、PP 為右側 PP 牌數字（不含 "PP" 字樣）、
# 墓地為左下「墓場 xN」與右上骷髏後數字、EP/SEP 為主戰者下方金/紫
# 徽章底部的兩顆菱形點（左下與右上的五個暗圓圈並非 EP/SEP，未納入）。
# 第二輪校準（2026-12-12 兩張重跑圖）：資源 ROI 與 EP/SEP 菱形語意
# 已驗證——菱形亮色=可用、淡金/灰=未解鎖但點數仍在、深藍黑=已消耗，
# 感知層以菱形中心取樣分類，計數為「剩餘點數」。
# 場上從者依數量置中排版（非固定 5 格）：1 隻在中央、3 隻間距約
# 205px、對手 4 隻間距約 210px，見 board_slot_boxes()；2/5 隻為
# 同公式外推，尚未實機驗證。手牌同樣依張數置中且間距隨張數壓縮，
# 見 hand_slot_boxes()（6 張間距約 185px 已驗證）。
# Step 24: opp/my_class_icon 中心依單人 BOSS 戰截圖量測
# （對手右上頭像旁圓形圖示 x≈1295,y≈95；我方左下 x≈330,
# y≈910，1920x1080），框寬取 64px；模板比對門檻與框寬仍待
# 實機裁切校準。my/opp_deck_count 為資訊列牌庫數字推估位置
# （手牌數字旁），同樣待 diag 裁切確認，故皆保留未校準標記；
# 牌庫 OCR 僅供特殊模式標示與對局訊號加權，不參與記牌扣除。
UNCALIBRATED_ROIS = (
    "opp_class_icon",
    "my_class_icon",
    "my_deck_count",
    "opp_deck_count",
)


def board_slot_boxes(count: int, side: str) -> list:
    """依場上數量回傳置中排版的從者格子 ROI 清單（正規化座標）。

    side 為 "my" 或 "opp"。量測依據（1920x1080）：格子中心 x=960，
    我方間距 205px、對手 210px，框寬 190px（含攻防徽章）；
    我方 y 475-705、對手 y 255-460（完整涵蓋肖像與攻防徽章，
    徽章位於框內下半部左右兩側）。count 夾在 0..MAX_BOARD。
    """
    count = max(0, min(MAX_BOARD, int(count)))
    if count == 0:
        return []
    spacing = 210 if side == "opp" else 205
    width = 190
    y1, y2 = (255, 460) if side == "opp" else (475, 705)
    boxes = []
    for i in range(count):
        cx = 960 + (i - (count - 1) / 2) * spacing
        boxes.append(((cx - width / 2) / 1920, y1 / 1080,
                      (cx + width / 2) / 1920, y2 / 1080))
    return boxes


def hand_spacing(count: int) -> float:
    """手牌相鄰卡中心間距（px，1920x1080）。

    實測兩點（費用圓圈綠色連通域中心，Step 8/10）：
    - 6 張：圓圈 x=471,655,839,1024,1210,1397，間距 185px
    - 9 張：圓圈 x=415,543,672,801,931,1062,1194,1326,1459，
      間距 (1459-415)/8 = 130.6px
    舊公式 925/(count-1) 假設總寬固定，9 張得 116（夾 120），
    比實際窄 10px/格，兩端累積偏移約 42px 造成框到鄰卡。
    實際總寬隨張數成長（圓圈跨距 926 -> 1045px），故 6-9 張
    以兩實測點線性內插間距（每多 1 張 -18.1px）：
    7 張 166.9、8 張 148.7。<=5 張維持上限 200px（外推）。
    """
    count = max(0, min(MAX_HAND, int(count)))
    if count <= 5:
        return 200.0
    return 185.0 - (count - 6) * (185.0 - 130.6) / 3.0


def hand_banner_x2(count: int) -> float:
    """卡名橫幅裁切右界（手牌框內相對 x，框寬 190px）。

    框左緣約在費用圓圈中心 -18px，鄰卡圓圈左緣位於框內
    spacing-4px 處；張數多時間距壓縮，橫幅可見寬度只剩
    spacing 左右（9 張時卡名後段被鄰卡遮住，如「神域的」）。
    右界取 (spacing-4)/190 避開鄰卡圓圈與卡名，上限 0.99：
    6 張 0.95、7 張 0.86、8 張 0.76、9 張 0.67。
    """
    return min(0.99, (hand_spacing(count) - 4.0) / 190.0)


def hand_slot_boxes(count: int) -> list:
    """依手牌張數回傳置中排版的手牌 ROI 清單（正規化座標）。

    量測依據（1920x1080，費用圓圈偵測校準）：卡片中心約為
    圓圈中心 +77px，整體中心 x=1015（6 張實測 1011、9 張
    圓圈均值 937+77=1014），框寬 190px，間距見 hand_spacing。
    卡頂（橫幅上緣）約 y=825（中央卡），扇形兩端約 y=855；
    框 y1 取 825 完整涵蓋卡名橫幅。count 夾在 0..MAX_HAND。
    """
    count = max(0, min(MAX_HAND, int(count)))
    if count == 0:
        return []
    spacing = hand_spacing(count)
    width = 190.0
    boxes = []
    for i in range(count):
        cx = 1015 + (i - (count - 1) / 2) * spacing
        boxes.append(((cx - width / 2) / 1920, 825 / 1080,
                      (cx + width / 2) / 1920, 1.0))
    return boxes
# Step 27: 換牌（mulligan）畫面校準（2026-12-12 Nai 換牌截圖
# 1920x1080 量測，座標為約值，待 diag 裁切微調）。
# 上方 CHANGE 區 4 格 y180-480、下方 KEEP 區 4 格 y580-970，
# 兩區 x 相同：340-550 / 610-820 / 880-1090 / 1150-1360
# （格寬 210、間距 270）。右側藍色「決定」圓鈕約
# x1650-1850、y430-650；右下「您的行動順序 後攻」面板約
# x1590-1890、y820-960；中央提示「請將您想交換的卡片移至
# 上方框內」位於兩區之間（y480-580）。CHANGE/KEEP 標題
# 位置未精確量測，取寬帶搜尋（CHANGE 上方 y100-185、
# KEEP 上方 y485-585，後者與中央提示同帶，以關鍵字區分）。
# Step 28B 更正：WB 先攻/後攻起手皆 4 張，後攻補償是
# Bonus PP（額外 PP）而非多一張牌；截圖 8 格可見 4 張即
# 完整起手，不存在第 5 格。先後手只能由行動順序面板判定，
# 不可由辨識張數推斷。辨識張數 != 4 時給部分建議並標示
# 不確定（mulligan.advise_mulligan_partial）。
MULLIGAN_SLOT_X_PX = ((340, 550), (610, 820),
                      (880, 1090), (1150, 1360))
MULLIGAN_CHANGE_Y_PX = (180, 480)
MULLIGAN_KEEP_Y_PX = (580, 970)
MULLIGAN_EXPECTED_COUNT = 4


def mulligan_slot_boxes() -> dict:
    """換牌 8 格 ROI（正規化座標）：{"change": [4 格],
    "keep": [4 格]}，每格 (x1, y1, x2, y2)。"""
    def _boxes(y_px):
        return [(x1 / 1920, y_px[0] / 1080,
                 x2 / 1920, y_px[1] / 1080)
                for x1, x2 in MULLIGAN_SLOT_X_PX]
    return {"change": _boxes(MULLIGAN_CHANGE_Y_PX),
            "keep": _boxes(MULLIGAN_KEEP_Y_PX)}

ROI_MAP = {
    "opp_hp": (0.563, 0.085, 0.604, 0.145),
    "my_hp": (0.582, 0.690, 0.623, 0.750),
    "my_pp": (0.895, 0.565, 0.962, 0.630),
    "opp_pp": (0.895, 0.263, 0.962, 0.328),
    "extra_pp_btn": (0.840, 0.665, 0.985, 0.750),
    "end_turn_btn": (0.857, 0.344, 0.976, 0.549),
    # Step 27: 「決定」鈕實機在右側（舊值為畫面中央下方
    # 推估，從未對準，換牌偵測因此從未觸發）。
    "mulligan_btn": (1650 / 1920, 430 / 1080,
                     1850 / 1920, 650 / 1080),
    # Step 27 換牌多訊號 ROI（量測說明見上方）
    "mulligan_change_title": (300 / 1920, 100 / 1080,
                              1400 / 1920, 185 / 1080),
    "mulligan_keep_title": (300 / 1920, 485 / 1080,
                            1400 / 1920, 585 / 1080),
    "mulligan_prompt": (500 / 1920, 480 / 1080,
                        1450 / 1920, 590 / 1080),
    "mulligan_order_panel": (1590 / 1920, 820 / 1080,
                             1890 / 1920, 960 / 1080),
    "mulligan_change_slots": mulligan_slot_boxes()["change"],
    "mulligan_keep_slots": mulligan_slot_boxes()["keep"],
    "turn_banner": (0.380, 0.440, 0.620, 0.540),
    # 槽位清單為滿額模板（9 張手牌 / 5 隻從者）；實際排版依數量置中，
    # 感知層應以 hand_slot_boxes(count) / board_slot_boxes(count, side)
    # 取得當下格子，不要直接假設固定位置。
    "my_hand_slots": hand_slot_boxes(MAX_HAND),
    "my_board_slots": board_slot_boxes(MAX_BOARD, "my"),
    "opp_board_slots": board_slot_boxes(MAX_BOARD, "opp"),
    # 雙方手牌張數數字（左下/右上資訊列第一個數字），供手牌偵測校驗
    # Step 8 修正：手牌數字實際約 x 90-107、y 980-1041；舊 ROI
    # y 上限 0.944（1020px）切掉數字下半部，OCR 失敗後退回
    # 9 張滿額模板導致格子全偏移。Step 9 再微放寬邊距（x
    # 77-121、y 972-1053）：數字本身框得住，但裁切太緊貼會
    # 讓 RapidOCR 文字偵測框被裁掉而漏讀/誤讀；仍避開左側
    # 手牌圖示（至約 x75）與右側牌庫圖示（自約 x135）。
    # 前處理另加邊框填充與反色二值化多策略投票。
    "my_hand_count": (0.040, 0.900, 0.063, 0.975),
    "opp_hand_count": (0.849, 0.065, 0.880, 0.116),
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
    # Step 24 職業圓形圖示（中心量測見 UNCALIBRATED_ROIS 說明）：
    # 對手中心 (1295,95) -> 框 x 1263-1327、y 63-127；
    # 我方中心 (330,910) -> 框 x 298-362、y 878-942。
    # 舊 opp 框 (0.430,0.035,0.565,0.175) 是對手頭像整體，
    # 模板比對框到頭像而非職業圖示，永遠比不中。
    "opp_class_icon": (1263 / 1920, 63 / 1080, 1327 / 1920, 127 / 1080),
    "my_class_icon": (298 / 1920, 878 / 1080, 362 / 1920, 942 / 1080),
    # Step 24 牌庫張數數字（推估，待 diag 裁切校準）：
    # 我方左下資訊列手牌數字（x77-121）右側牌庫圖示後的數字；
    # 對手右上資訊列手牌數字（x1630-1690）與墓地（x1814-）之間。
    "my_deck_count": (0.078, 0.900, 0.108, 0.975),
    "opp_deck_count": (0.888, 0.065, 0.928, 0.116),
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
# EP/SEP 菱形以「中心取樣」分類（第二輪實機量測）：亮起時中心區
# 色彩比例 EP 約 0.61-0.87、SEP 約 0.27-0.43；未解鎖淡金 EP 中心
# 比例仍約 0.61-0.73（點數仍在），未解鎖灰 SEP 比例 <=0.14，
# 已消耗菱形中心呈深藍黑（mean V 約 77）。整格比例會被徽章光暈
# 灌水（對手 EP 一亮一暗整格比例皆 >0.30），故不可用整格計數。
HSV_EP_ORB = ((10, 70, 90), (40, 255, 255))          # 進化點菱形（金黃）
HSV_SEP_ORB = ((125, 110, 90), (165, 255, 255))      # 超進化點菱形（亮紫）
# 場上從者攻擊徽章為藍色菱形，作為格子佔據偵測訊號（空位約 0，
# 有從者約 0.24-0.34；護符無攻擊徽章，靠肖像邊緣密度補足）。
HSV_ATK_BADGE_BLUE = ((95, 80, 80), (115, 255, 255))
# 回合結束圓鈕在我方回合為藍色（實機圖藍色比例約 0.35，綠色比例為 0），
# 以此判斷 is_my_turn；對手回合的按鈕顏色待實機確認。
HSV_END_TURN_BLUE = ((85, 80, 80), (105, 255, 255))
# Step 27: 換牌「決定」圓鈕與結束回合鈕同為藍色，先共用
# 同一 HSV 範圍；diag 印出藍色比例供實機微調。注意兩鈕
# ROI 部分重疊（決定鈕 x1650-1850/y430-650、結束回合鈕
# x1645-1874/y371-593），換牌時 is_my_turn 可能被決定鈕
# 觸發為 True，換牌偵測不可用 is_my_turn 作否決訊號。
HSV_MULLIGAN_BLUE = HSV_END_TURN_BLUE


# ---------------------------------------------------------------------------
# Step 21: overlay 視覺設定（data/overlay_config.json，可手動編輯）
#
# 實機問題：記牌器面板佔左側大面積、狀態列資訊過多。設定項：
#   panel_opacity     面板/狀態列底色不透明度 0.30~1.00（預設 0.80，
#                     約舊版 alpha 204；調低可透視後方畫面）
#   font_size         面板基準字體 pt 8~16（預設 10；標題/狀態列 +1、
#                     次要文字 -1，行距隨字體等比縮放）
#   panel_width_ratio 記牌器面板寬度佔畫面寬比例 0.12~0.30
#                     （預設 0.20，略窄於舊版 0.215 減少遮擋；
#                     卡名截斷字數依寬度/字體自動換算）
#   status_compact    狀態列精簡模式（預設 True：只顯示
#                     對局/Turn/對手 top1 信心；False 顯示完整資訊）
# 讀取容錯比照 ismcts_config：檔案缺失/損壞/非 dict 回全預設；
# 單欄異常只回該欄預設，其餘欄位照常生效；數值一律 clamp。
# ---------------------------------------------------------------------------
OVERLAY_CONFIG_PATH = os.path.join(DATA_DIR, "overlay_config.json")

OVERLAY_OPACITY_DEFAULT = 0.80
OVERLAY_OPACITY_MIN = 0.30
OVERLAY_OPACITY_MAX = 1.00
OVERLAY_FONT_SIZE_DEFAULT = 10
OVERLAY_FONT_SIZE_MIN = 8
OVERLAY_FONT_SIZE_MAX = 16
OVERLAY_PANEL_WIDTH_RATIO_DEFAULT = 0.20
OVERLAY_PANEL_WIDTH_RATIO_MIN = 0.12
OVERLAY_PANEL_WIDTH_RATIO_MAX = 0.30
OVERLAY_STATUS_COMPACT_DEFAULT = True


def default_overlay_config() -> dict:
    return {
        "panel_opacity": OVERLAY_OPACITY_DEFAULT,
        "font_size": OVERLAY_FONT_SIZE_DEFAULT,
        "panel_width_ratio": OVERLAY_PANEL_WIDTH_RATIO_DEFAULT,
        "status_compact": OVERLAY_STATUS_COMPACT_DEFAULT,
    }


def _overlay_float(value, default, lo, hi) -> float:
    # bool 是 int 子類，True/False 不是合法數值設定，視為異常回預設
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(lo, min(hi, number))


def _overlay_bool(value, default) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return default


def normalize_overlay_config(raw) -> dict:
    """把任意來源的 overlay 設定正規化（clamp + 逐欄容錯，純函式）。"""
    cfg = default_overlay_config()
    if not isinstance(raw, dict):
        return cfg
    if "panel_opacity" in raw:
        cfg["panel_opacity"] = _overlay_float(
            raw["panel_opacity"], OVERLAY_OPACITY_DEFAULT,
            OVERLAY_OPACITY_MIN, OVERLAY_OPACITY_MAX)
    if "font_size" in raw:
        cfg["font_size"] = int(round(_overlay_float(
            raw["font_size"], float(OVERLAY_FONT_SIZE_DEFAULT),
            float(OVERLAY_FONT_SIZE_MIN), float(OVERLAY_FONT_SIZE_MAX))))
    if "panel_width_ratio" in raw:
        cfg["panel_width_ratio"] = _overlay_float(
            raw["panel_width_ratio"], OVERLAY_PANEL_WIDTH_RATIO_DEFAULT,
            OVERLAY_PANEL_WIDTH_RATIO_MIN, OVERLAY_PANEL_WIDTH_RATIO_MAX)
    if "status_compact" in raw:
        cfg["status_compact"] = _overlay_bool(
            raw["status_compact"], OVERLAY_STATUS_COMPACT_DEFAULT)
    return cfg


def load_overlay_config(path: str = None) -> dict:
    """讀取 data/overlay_config.json；缺失/損壞回預設，不崩潰。"""
    path = path or OVERLAY_CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
    except Exception:
        return default_overlay_config()
    return normalize_overlay_config(raw)


def save_overlay_config(cfg: dict, path: str = None) -> str:
    """寫入 overlay 設定（先正規化 clamp）；回傳實際路徑。

    Step36：原子寫入，寫入中斷不留半截設定檔。"""
    from io_utils import atomic_write_json
    path = path or OVERLAY_CONFIG_PATH
    return atomic_write_json(path, normalize_overlay_config(cfg))
