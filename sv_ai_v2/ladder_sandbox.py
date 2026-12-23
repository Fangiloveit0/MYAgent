"""Step59：模擬天梯沙盒（ladder sandbox）。

Nai 的想法：打造一個如同真實天梯的沙盒環境——很多 AI
各拿一套牌（主流代表構築 + 各變體，含最主流構築），
依 Step58 天梯 CR 機制配對（CR 接近者對打、勝負 Elo
零和增減分），睡覺時整夜運行推演，看哪些變體勝率/
CR 最高。每個職業固定 10 個 AI；CR 跌破 1500 者
自動淘汰刪除，並自動填補新 AI（未上場的既有變體 /
演進產出 / 同職業強者交叉 / 突變新變體），維持每
職業 10 個，族群持續演化。

設計要點（避免噪音誤刪與族群崩壞）：
- 初始族群：每職業先放全部主流代表表（最主流構築）
  與既有變體（依 weight 排序、指紋去重）；不足 10 名
  以同職業強者交叉/突變 1-3 張生成新變體補滿，明示
  origin/parent，不冒充人工牌表。現環境 14 套主流+
  28 份變體共 41 套，補 29 名生成變體達 7 職業×10=70。
- 配對如真實天梯：每輪每名 AI 打 N 局，逐局依 CR
  接近程度貪婪配對（同原型/立即重賽加懲罰但不禁止
  鏡像對局），先後攻依雙方先攻局數平衡。
- 淘汰保護：CR<1500 且已打滿 min_games（預設 30 局，
  定位期）才淘汰，避免新 AI 幾局噪音就被刪；每輪每
  職業最多淘汰 3 名（CR 最低優先），其餘低於 1500 者
  下輪仍面臨淘汰——避免零和下約半數在 1500 以下時
  單輪一次刪掉半個族群、排行榜失去意義。淘汰者存入
  封存紀錄（名稱/職業/CR/勝負/勝率/淘汰輪次），不刪
  任何原始牌表檔，只移出沙盒名單。
- 填補：淘汰後立即補新 AI 維持每職業 10 名。優先序：
  未上場的既有變體/代表表（剛被淘汰的構築冷卻不立即
  回鍋）-> 同職業目前 CR 最高兩名交叉 -> 最高者突變
  1-3 張（演進產出）。新 AI CR=1500、局數歸零重新
  定位，指紋與現役名單不重複（重試上限，失敗明示
  不假裝補滿）。
- 整夜運行：run_sandbox 以時長上限（預設 8 小時）/
  最大輪數循環，每輪 checkpoint 原子寫入
  data/ladder_sandbox.json + log，中斷可續跑；停止
  要求在局與局之間生效，半輪不淘汰（避免樣本不足
  誤刪），已打局數與 CR 照常保存。
- 對局策略（Step78 共用同一 AI）：預設載入與針對性
  訓練相同的模型權重，以 policy logits 批次推論打局
  （多局 lockstep、CUDA 時整批上 GPU）；模型對局樣本
  抽樣存入回饋 buffer 供針對性訓練混入更新。無權重/
  無真實 torch 時明示降級一步前瞻貪婪，不用隨機模型
  污染 CR；policy_mode="heuristic" 可強制舊貪婪，
  亦可注入 policy/evaluator/play_fn（測試）。
- 平行對局（Step66）：workers 選擇同時打幾局
  （-1 自動偵測、1 單程序、2/4/8 指定，上限依 CPU
  保留 1 核夾值）；預設貪婪策略以 multiprocessing
  spawn 分批平行打局，結果依原賽程順序套用 CR，
  與單程序同種子同結果。注入 play_fn/policy/evaluator
  或 spawn 失敗時明示降級單程序，不假裝平行。
- 對局展示（Step60/61）：推演中預設不錄製回放、不
  一直產生資料（record_replays=False）；想看對局時
  訓練/推演完按 UI「現場推演一局」，即時以目前
  排行榜前兩名（優先不同職業）打一局展示訓練成果，
  逐步看手牌/場面/血量/PP，不影響 CR/名單、不存檔
  （save=True 才存）。需要整夜精選錄製者可開
  record_replays=True（每輪前 5 局、上限 30 局）。

誠實標示：CR/勝率為共用模型（降級時貪婪策略）自我對局的相對指標，
非實戰勝率、非遊戲內真實天梯分；局數少時噪音大，
排行榜一律附局數。程式無法阻止 Windows 睡眠，整夜
運行前請將電源改為「永不睡眠」。

核心契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、
hand (9,16)、board (5,16)；本模組只組牌與對弈。
"""
import copy
import hashlib
import json
import os
import random
import time
import traceback
from collections import Counter

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
    from config import data_rel as _data_rel
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    def _data_rel(*parts):
        return os.path.join("data", *parts)

STATE_REL = _data_rel("ladder_sandbox.json")
LOG_REL = _data_rel("ladder_sandbox_log.txt")
# 線KQ255：主流牌組專用訓練環境。與一般模式（主流+變體
# 演化淘汰）分開狀態檔，兩邊名單/CR/輪次互不污染，可
# 各自續跑後用第5頁固定 seed 評估比對兩種模型。
META_ONLY_STATE_REL = _data_rel("ladder_sandbox_meta_only.json")
SANDBOX_MODE_GENERAL = "general"
SANDBOX_MODE_META_ONLY = "meta_only"
SANDBOX_MODE_LABELS = {
    SANDBOX_MODE_GENERAL: "一般（主流+變體演化）",
    SANDBOX_MODE_META_ONLY: "主流專用（僅14套主流）",
}


def parse_sandbox_mode(value) -> str:
    """沙盒模式正規化：meta_only/主流專用 -> meta_only，
    其餘（含 None/未知）-> general，不亂猜新模式。"""
    text = str(value or "").strip().lower()
    if text in (SANDBOX_MODE_META_ONLY, "meta-only", "meta") \
            or "主流專用" in str(value or ""):
        return SANDBOX_MODE_META_ONLY
    return SANDBOX_MODE_GENERAL


def sandbox_mode_label(mode) -> str:
    return SANDBOX_MODE_LABELS[parse_sandbox_mode(mode)]

AGENTS_PER_CLASS = 10
# Step64/66/69：每職業 AI 數量可調整（UI/CLI，上限 100，
# 共 700 名；Nai CPU 47% 不吃壓力，要求調到 100/職業）
MIN_AGENTS_PER_CLASS = 1
MAX_AGENTS_PER_CLASS = 100
# 線MB255：主流專用改「每套相同副本數」（原每職業名額
# 平均分給該職業套牌，單套職業如夢魘拿滿20副本、3套
# 職業每套僅約7副本，訓練樣本量差近3倍致偏科）。
# 下拉選項；預設10副本x14套=140名，與舊20名/職業同量級。
DEFAULT_COPIES_PER_DECK = 10
MIN_COPIES_PER_DECK = 1
MAX_COPIES_PER_DECK = 50
# Step69 效能保護：大族群配對只掃 CR 最接近的視窗候選
# （成本懲罰上限 90 分，視窗外 CR 差通常已不划算），
# 小族群（<=視窗）維持全掃描、行為與舊版完全相同。
PAIRING_CANDIDATE_WINDOW = 48
# Step64：訓練/推演最終 CR>1800 職業分布圓餅圖門檻（嚴格大於）
CR_PIE_THRESHOLD = 1800.0
CLASS_IDS = (1, 2, 3, 4, 5, 6, 7)
CLASS_COLORS = {1: "#34c759", 2: "#007aff", 3: "#af52de",
                4: "#ff3b30", 5: "#5856d6", 6: "#ff9500",
                7: "#00c7be"}
CLASS_NAMES_ZH = {1: "精靈", 2: "皇家", 3: "巫師", 4: "龍族",
                  5: "夢魘", 6: "主教", 7: "超越者"}
INITIAL_CR = 1500.0
# Step63：起始 CR 1000 -> 1500，淘汰門檻同步上移至起始分
ELIMINATION_CR = 1500.0
CR_SCALE_VERSION = 4  # Step118：基礎±15+分差調整（不遷移分數）
_LEGACY_CR_OFFSET = 500.0
MIN_GAMES_BEFORE_ELIMINATION = 30
MAX_ELIMINATIONS_PER_CLASS_PER_ROUND = 3


def _safe_int(value, default=0):
    """線B24：壞值/NaN/Inf/bool 安全轉 int（原 int(inf)
    OverflowError、int("x") 使沙盒整段崩潰）。"""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if number != number or abs(number) == float("inf"):
        return default
    return int(number)


def _safe_float(value, default=0.0):
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if number == number \
        and abs(number) != float("inf") else default


def default_max_eliminations(agents_per_class) -> int:
    """每輪每職業淘汰上限預設（Step69 依名額比例）。

    固定 3 名在 10 名/職業是 30% 汰換率，100 名/職業只剩
    3%、演進太慢；改約 10%（10->3 下限、40->4、100->10），
    仍避免零和下單輪刪掉半個族群。"""
    n = _safe_int(agents_per_class, AGENTS_PER_CLASS)
    return max(MAX_ELIMINATIONS_PER_CLASS_PER_ROUND,
               -(-max(1, n) // 10))
DEFAULT_GAMES_PER_AGENT_PER_ROUND = 6
DEFAULT_HOURS = 8.0
# 提早停止診斷（2026-12-17）：單輪連續失敗上限。原無限
# 重試到 deadline，確定性錯誤會整夜燒掉且看似停住；
# 連續 20 次（退避合計約 15 分鐘）仍失敗即明示停止。
MAX_CONSECUTIVE_ROUND_ERRORS = 20
ELIMINATED_ARCHIVE_LIMIT = 300
HISTORY_LIMIT = 100
_REFILL_ATTEMPTS = 60

ORIGIN_LABELS = {
    "representative": "主流代表",
    "variant": "既有變體",
    "evolved_variant": "演進變體",
    "generated_crossover": "交叉新變體",
    "generated_mutant": "突變新變體",
    "refill_variant": "填補變體",
    "refill_crossover": "填補交叉",
    "refill_mutant": "填補突變",
    "user_imported": "使用者匯入",
}

# Step126 排行榜來源配色：匯入醒目金底粗體，方便看強度
ORIGIN_COLORS = {
    "user_imported": ("#ffd54d", "#4e2600", True),
    "representative": ("#bbdefb", "#0d2c54", False),
    "variant": ("#e1bee7", "#3b1454", False),
    "evolved_variant": ("#e1bee7", "#3b1454", False),
}
ORIGIN_COLOR_DEFAULT = ("#c8e6c9", "#173d1a", False)  # 生成/填補

def origin_color(origin):
    return ORIGIN_COLORS.get(str(origin or ""), ORIGIN_COLOR_DEFAULT)

SELECTED_META_REL = _data_rel("sandbox_selected_meta.json")
SELECTED_USER_DECKS_REL = _data_rel("sandbox_selected_user_decks.json")

# Step130：主流牌組中文顯示名（slug 對應不變）
META_NAME_ZH = {
    "combo_forestcraft": "組合精靈",
    "tempo_forestcraft": "節奏精靈",
    "clue_swordcraft": "線索皇家",
    "pirate_swordcraft": "海賊皇家",
    "sephie_runecraft": "賽菲巫師",
    "earth_rite_runecraft": "土印巫師",
    "spellboost_runecraft": "咒術巫師",
    "ramp_dragoncraft": "跳費龍",
    "face_dragoncraft": "臉龍",
    "midrange_abysscraft": "中速夜魔",
    "rabbit_havencraft": "兔子主教",
    "amulet_havencraft": "護符主教",
    "fusion_portalcraft": "融合超越者",
    "artifact_portalcraft": "AF超越者",
}

def meta_name_zh(slug, name=None):
    return META_NAME_ZH.get(str(slug or ""), name or str(slug or ""))

def selected_user_decks_path(base_dir=None):
    return os.path.join(base_dir or _CONFIG_BASE_DIR,
                        SELECTED_USER_DECKS_REL)

def load_selected_user_decks(base_dir=None):
    """回勾選匯入牌組名 set；無設定檔回 None（全選）。

    空清單是合法設定（全不選），與無設定檔區分。
    """
    try:
        with open(selected_user_decks_path(base_dir),
                  encoding="utf-8-sig") as f:
            data = json.load(f)
        return {str(x) for x in data.get("selected_names") or []}
    except Exception:
        return None

def save_selected_user_decks(base_dir, names):
    names = sorted({str(x) for x in names or [] if str(x)})
    path = selected_user_decks_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"selected_names": names}, f, ensure_ascii=False)
    os.replace(tmp, path)
    return names

def filter_user_decks(user_decks, selected):
    if selected is None:
        return list(user_decks or [])
    return [d for d in user_decks or [] if isinstance(d, dict)
            and str(d.get("name") or "") in selected]


def selected_meta_path(base_dir=None):
    return os.path.join(base_dir or _CONFIG_BASE_DIR, SELECTED_META_REL)

def load_selected_meta(base_dir=None):
    """回勾選 slug set；無設定檔回 None（全選）。"""
    try:
        with open(selected_meta_path(base_dir), encoding="utf-8-sig") as f:
            data = json.load(f)
        slugs = [str(x) for x in data.get("selected_slugs") or []]
        return set(slugs) if slugs else None
    except Exception:
        return None

def save_selected_meta(base_dir, slugs):
    slugs = sorted({str(x) for x in slugs or [] if str(x)})
    if not slugs:
        raise ValueError("至少勾選 1 套主流牌組")
    path = selected_meta_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"selected_slugs": slugs}, f, ensure_ascii=False)
    os.replace(tmp, path)
    return slugs

def filter_meta_pool(meta_pool, selected):
    if not selected:
        return list(meta_pool or [])
    return [a for a in meta_pool or [] if isinstance(a, dict)
            and str(a.get("slug") or "") in selected]

# 線KW255-A：弱套加權設定檔（可調，缺檔用預設弱套
# 2x；weight=1 停用）。格式 {weight, slugs,
# winrate_threshold, min_games}，正規化見 curriculum。
WEAK_DECK_CONFIG_REL = _data_rel("sandbox_weak_deck_weight.json")
# 老師退場臂弱套表凍結（Nai 2026-12-20 核准）：
# SV_WEAK_TABLE_FREEZE=1 時首輪以共同起點勝率算表
# 落檔，之後整段（含重啟）讀表不重算；兩臂各一份
# 同起點算出同表。開新段前須改名/刪除此檔（開臂
# 清單 buffer 隔離同批），否則沿用舊段表。
WEAK_TABLE_FROZEN_REL = _data_rel("weak_table_frozen.json")


def weak_table_frozen_path(base_dir=None):
    return os.path.join(base_dir or _CONFIG_BASE_DIR,
                        WEAK_TABLE_FROZEN_REL)


def load_or_build_weak_table(entries, config=None,
                             base_dir=None):
    """讀凍結表；缺檔以 entries 建表落檔。回 (table,
    source) source=frozen_file/built。壞檔重建並覆寫
    （明示於 log 由呼叫端印 source）。"""
    from curriculum import build_weak_table
    path = weak_table_frozen_path(base_dir)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        table = data.get("table") if isinstance(data, dict) else None
        if isinstance(table, dict) and table:
            return table, "frozen_file"
    except Exception:
        pass
    table = build_weak_table(entries, config)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"table": table}, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        pass
    return table, "built"


def weak_deck_config_path(base_dir=None):
    return os.path.join(base_dir or _CONFIG_BASE_DIR,
                        WEAK_DECK_CONFIG_REL)


def load_weak_deck_config(base_dir=None) -> dict:
    """讀弱套加權設定；缺檔/損壞回預設（弱套 2x）。"""
    from curriculum import normalize_weak_deck_config
    try:
        with open(weak_deck_config_path(base_dir),
                  encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception:
        data = None
    return normalize_weak_deck_config(data)


def save_weak_deck_config(base_dir, config) -> dict:
    """寫弱套加權設定（正規化後原子寫入），回正規化值。"""
    from curriculum import normalize_weak_deck_config
    cfg = normalize_weak_deck_config(config)
    path = weak_deck_config_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)
    os.replace(tmp, path)
    return cfg


SANDBOX_HINT = (
    "天梯沙盒：每職業 AI 數量可調整（預設 10、範圍 "
    f"{MIN_AGENTS_PER_CLASS}-{MAX_AGENTS_PER_CLASS}），各拿一套"
    "主流/變體構築（資料庫已匯入與使用中牌組亦納入，"
    "使用中優先保留），依 CR 接近程度配對如真實天梯，勝負 "
    "Elo 增減分（CR 最高 2400，1650 起分段壓縮：分越高"
    "贏加分越少、輸扣分越多）；CR 跌破 1500 且打滿 30 局"
    "者自動淘汰，"
    "並自動填補新變體維持設定名額。睡覺時整夜運行，"
    "醒來看排行榜哪些變體最強與最終 CR>1800 職業分布。"
    "段位：Epic 1650、Ultimate 1750、Legend 1850，"
    "CR>=1850 且全體前 5% 為 Beyond。"
    "同時打牌 worker 數可選自動/1/2/4/8/12/16（平行打局）；"
    "填 100 即共 700 名、每輪每名 6 局共 2100 局。"
    "啟動前請把 Windows 電源改為「永不睡眠」。"
    "CR/勝率為自我對局相對指標，非實戰。"
    "模式可選一般（主流+變體演化）或主流專用"
    "（14套主流每套相同副本數、無變體/無淘汰，獨立狀態檔，"
    "如每套10副本共140名，各套訓練量一致不偏科；"
    "樣本照入 buffer；兩種模型用第5頁固定 seed 比對）。")


def parse_agents_per_class(value, default=AGENTS_PER_CLASS) -> int:
    """每職業 AI 數量正規化：None/空字串用 default；須為
    MIN-MAX 整數，超出範圍拋 ValueError 明示不亂猜。"""
    if value is None or (isinstance(value, str)
                         and not value.strip()):
        value = default
    if isinstance(value, bool):
        raise ValueError(
            f"每職業 AI 數量須為 {MIN_AGENTS_PER_CLASS}-"
            f"{MAX_AGENTS_PER_CLASS} 的整數")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"每職業 AI 數量須為 {MIN_AGENTS_PER_CLASS}-"
            f"{MAX_AGENTS_PER_CLASS} 的整數") from None
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(
            f"每職業 AI 數量須為 {MIN_AGENTS_PER_CLASS}-"
            f"{MAX_AGENTS_PER_CLASS} 的整數")
    if not MIN_AGENTS_PER_CLASS <= number <= MAX_AGENTS_PER_CLASS:
        raise ValueError(
            f"每職業 AI 數量須介於 {MIN_AGENTS_PER_CLASS} 與 "
            f"{MAX_AGENTS_PER_CLASS} 之間（目前 {number}）")
    return number


def parse_copies_per_deck(value, default=DEFAULT_COPIES_PER_DECK) -> int:
    """線MB255 每套副本數正規化：None/空用 default；
    須為 MIN-MAX 整數，超出拋 ValueError 明示不亂猜。"""
    if value is None or (isinstance(value, str)
                         and not value.strip()):
        value = default
    if isinstance(value, bool):
        raise ValueError(
            f"每套副本數須為 {MIN_COPIES_PER_DECK}-"
            f"{MAX_COPIES_PER_DECK} 的整數")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"每套副本數須為 {MIN_COPIES_PER_DECK}-"
            f"{MAX_COPIES_PER_DECK} 的整數") from None
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(
            f"每套副本數須為 {MIN_COPIES_PER_DECK}-"
            f"{MAX_COPIES_PER_DECK} 的整數")
    if not MIN_COPIES_PER_DECK <= number <= MAX_COPIES_PER_DECK:
        raise ValueError(
            f"每套副本數須介於 {MIN_COPIES_PER_DECK} 與 "
            f"{MAX_COPIES_PER_DECK} 之間（目前 {number}）")
    return number


def derive_copies_per_deck(agents_per_class=None, state=None) -> int:
    """舊狀態遷移：無 copies_per_deck 時由每職業名額推估
    （14套/7職業平均2套，20名/職業 -> 每套10副本保總量）。"""
    if isinstance(state, dict) and state.get("copies_per_deck"):
        try:
            return parse_copies_per_deck(state["copies_per_deck"])
        except ValueError:
            pass
    try:
        per_class = parse_agents_per_class(agents_per_class)
    except ValueError:
        return DEFAULT_COPIES_PER_DECK
    return min(MAX_COPIES_PER_DECK,
               max(MIN_COPIES_PER_DECK, round(per_class / 2)))


DEFAULT_SANDBOX_WORKERS = -1  # -1 = 自動偵測同時打牌數
MAX_SANDBOX_WORKERS = 16  # 線F33：對齊 Step249 MAX_WORKERS


def parse_sandbox_workers(value, default=DEFAULT_SANDBOX_WORKERS) -> int:
    """同時打牌 worker 數正規化：自動/auto/None/-1 -> -1；
    正整數原樣；其餘拋 ValueError 明示不亂猜。"""
    if value is None or (isinstance(value, str)
                         and value.strip() in ("", "自動", "auto",
                                               "Auto", "AUTO")):
        return int(default)
    if isinstance(value, bool):
        raise ValueError("同時打牌 worker 數須為自動或正整數")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "同時打牌 worker 數須為自動或正整數") from None
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("同時打牌 worker 數須為自動或正整數")
    if number == -1 or number >= 1:
        return number
    raise ValueError("同時打牌 worker 數須為自動（-1）或正整數")


def resolve_sandbox_workers(workers, cpu_count=None) -> dict:
    """有效同時打牌數：沿用 parallel_training 解析
    （保留 1 核、上限 16）；模組缺席時本地同規則夾值。"""
    requested = parse_sandbox_workers(workers)
    try:
        from parallel_training import resolve_worker_count_detailed
        info = resolve_worker_count_detailed(
            requested, cpu_count=cpu_count)
        return {"requested": requested,
                "effective": int(info["effective"]),
                "cpu_count": info.get("cpu_count"),
                "reason": info.get("reason", "")}
    except Exception:
        cpu = cpu_count or os.cpu_count() or 1
        cap = max(1, min(MAX_SANDBOX_WORKERS, int(cpu) - 1))
        effective = cap if requested == -1 else min(requested, cap)
        return {"requested": requested, "effective": int(effective),
                "cpu_count": int(cpu),
                "reason": f"CPU {cpu} 核保留 1 核、上限 "
                          f"{MAX_SANDBOX_WORKERS}"}


def format_sandbox_workers(workers) -> str:
    try:
        value = parse_sandbox_workers(workers)
    except ValueError:
        return str(workers)
    return "自動" if value == -1 else str(value)


def deck_fingerprint(deck_ids) -> str:
    key = ",".join(sorted(map(str, deck_ids or [])))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------
# 變體差異記錄（Step64 追加）：以主流基準牌組為基準，
# 只記多帶（add）/少帶（remove），存檔不重複存完整 40 張
# ------------------------------------------------------------------

def deck_diff(baseline_ids, deck_ids) -> dict:
    """變體相對基準的差異：add=多帶、remove=少帶（張數）。"""
    base = Counter(map(str, baseline_ids or []))
    deck = Counter(map(str, deck_ids or []))
    return {
        "add": {cid: deck[cid] - base[cid]
                for cid in sorted(deck) if deck[cid] > base[cid]},
        "remove": {cid: base[cid] - deck[cid]
                   for cid in sorted(base) if base[cid] > deck[cid]},
    }


def apply_deck_diff(baseline_ids, diff) -> list:
    """由基準+差異還原完整牌組（排序後 card_id 清單）。"""
    counts = Counter(map(str, baseline_ids or []))
    diff = diff or {}
    for cid, qty in (diff.get("remove") or {}).items():
        qty = _safe_int(qty, -1)
        if qty < 0:  # 線B24：負 remove 原反向增牌還原出假牌組
            raise ValueError(f"差異還原失敗：{cid} 張數為負")
        counts[str(cid)] -= qty
    for cid, qty in (diff.get("add") or {}).items():
        qty = _safe_int(qty, -1)
        if qty < 0:
            raise ValueError(f"差異還原失敗：{cid} 張數為負")
        counts[str(cid)] += qty
    deck = []
    for cid in sorted(counts):
        if counts[cid] < 0:
            raise ValueError(f"差異還原失敗：{cid} 張數為負")
        deck.extend([cid] * counts[cid])
    return deck


def deck_diff_size(diff) -> int:
    """差異總張數（多帶+少帶），0 表示與基準相同。"""
    diff = diff or {}
    return (sum(max(0, _safe_int(v))
                for v in (diff.get("add") or {}).values())
            + sum(max(0, _safe_int(v))
                  for v in (diff.get("remove") or {}).values()))


def format_deck_diff_vs_baseline(agent, db=None) -> str:
    """多帶 A 少帶 B 的好讀文字（卡名中文優先，查無明示 id）。"""
    diff = (agent or {}).get("deck_diff") or {}
    baseline = (agent or {}).get("baseline_name") or "主流基準"
    if not deck_diff_size(diff):
        return f"與基準「{baseline}」相同"
    cards = getattr(db, "cards", db) or {}

    def label(cid, qty):
        card = cards.get(str(cid)) or {}
        name = (card.get("name") or card.get("card_name")
                or card.get("name_ja") or str(cid))
        return f"{name}×{qty}"

    parts = []
    add = diff.get("add") or {}
    remove = diff.get("remove") or {}
    if add:
        parts.append("多帶：" + "、".join(
            label(cid, qty) for cid, qty in sorted(add.items())))
    if remove:
        parts.append("少帶：" + "、".join(
            label(cid, qty) for cid, qty in sorted(remove.items())))
    return f"相對基準「{baseline}」" + "；".join(parts)


def register_baseline(state, *, name, slug, class_id, deck_ids) -> str:
    """註冊主流基準牌組（同指紋只存一份），回 baseline_id。"""
    deck = [str(c) for c in deck_ids or []]
    fp = deck_fingerprint(deck)
    baselines = state.setdefault("baselines", {})
    for baseline_id, baseline in baselines.items():
        if baseline.get("fingerprint") == fp:
            return baseline_id
    baseline_id = f"base_{fp}"
    baselines[baseline_id] = {
        "name": str(name), "slug": slug,
        "class_id": int(class_id), "fingerprint": fp,
        "deck_ids": deck,
    }
    return baseline_id


def _attach_baseline(state, agent, baseline_id=None) -> dict:
    """給 agent 掛基準與差異；無基準時以自身為基準（差異空）。"""
    baselines = state.setdefault("baselines", {})
    if baseline_id is None or baseline_id not in baselines:
        baseline_id = register_baseline(
            state, name=agent.get("archetype") or agent.get("name"),
            slug=agent.get("slug"),
            class_id=agent.get("class_id") or 0,
            deck_ids=agent.get("deck_ids") or [])
    baseline = baselines[baseline_id]
    agent["baseline_id"] = baseline_id
    agent["baseline_name"] = baseline.get("name")
    agent["deck_diff"] = deck_diff(
        baseline.get("deck_ids"), agent.get("deck_ids"))
    return agent


def deduplicate_agents(state) -> list:
    """指紋去重：現役相同牌組只保留 CR 最高一名。

    重複者移入封存紀錄（reason=duplicate_fingerprint，
    只存差異不存完整牌組），避免推演出現相同牌組浪費
    名額與空間。回傳被移除的紀錄清單。
    線KR255：主流專用同套牌多副本是刻意設計，不去重。
    """
    if parse_sandbox_mode((state or {}).get("sandbox_mode")) \
            == SANDBOX_MODE_META_ONLY:
        return []
    agents = [a for a in state.get("agents") or []
              if isinstance(a, dict)]
    by_fp = {}
    for agent in agents:
        deck = agent.get("deck_ids") or []
        if len(deck) != 40:
            continue  # 不完整/舊佔位紀錄不以空指紋誤刪
        fp = agent.get("fingerprint") or deck_fingerprint(deck)
        agent["fingerprint"] = fp
        by_fp.setdefault(fp, []).append(agent)
    removed = []
    # 線B24：以物件身分保留（id=None/重複 id 原 keep_ids
    # 碰撞，去重宣告移除卻兩名都留）
    keep_objs = {id(a) for a in agents
                 if len(a.get("deck_ids") or []) != 40}
    for fp, group in by_fp.items():
        ranked = sorted(
            group,
            key=lambda a: (a.get("origin") == "user_imported",
                           _safe_float(a.get("cr"), INITIAL_CR),
                           agent_winrate(a) or 0,
                           _safe_int(a.get("games"))),
            reverse=True)
        keep_objs.add(id(ranked[0]))
        for agent in ranked[1:]:
            _attach_baseline(state, agent,
                             agent.get("baseline_id"))
            record = _agent_summary(agent)
            record.update({
                "reason": "duplicate_fingerprint",
                "eliminated_round": _safe_int(state.get("round")),
                "baseline_id": agent.get("baseline_id"),
                "baseline_name": agent.get("baseline_name"),
                "deck_diff": agent.get("deck_diff"),
            })
            state.setdefault("eliminated", []).append(record)
            removed.append(record)
    if removed:
        state["agents"] = [a for a in agents
                           if id(a) in keep_objs]
        if len(state.get("eliminated") or []) > \
                ELIMINATED_ARCHIVE_LIMIT:
            state["eliminated"] = state["eliminated"][
                -ELIMINATED_ARCHIVE_LIMIT:]
    return removed


def agent_winrate(agent):
    games = _safe_int((agent or {}).get("games"))
    if games <= 0:
        return None
    # 線B24：勝場>局數的損壞統計原回 >1 勝率污染排序/顯示
    rate = (max(0, _safe_int(agent.get("wins")))
            + 0.5 * max(0, _safe_int(agent.get("draws")))) / games
    return round(min(1.0, max(0.0, rate)), 4)


def origin_label(agent) -> str:
    origin = str((agent or {}).get("origin") or "")
    return ORIGIN_LABELS.get(origin, origin or "未知來源")


# ------------------------------------------------------------------
# 狀態持久化
# ------------------------------------------------------------------

def state_path(base_dir=None, sandbox_mode=None) -> str:
    rel = (META_ONLY_STATE_REL
           if parse_sandbox_mode(sandbox_mode)
           == SANDBOX_MODE_META_ONLY else STATE_REL)
    return os.path.join(base_dir or _CONFIG_BASE_DIR, rel)


def log_path(base_dir=None) -> str:
    return os.path.join(base_dir or _CONFIG_BASE_DIR, LOG_REL)


def default_state(sandbox_mode=None) -> dict:
    return {"version": 1, "cr_scale_version": CR_SCALE_VERSION,
            "sandbox_mode": parse_sandbox_mode(sandbox_mode),
            "agents_per_class": AGENTS_PER_CLASS,
            "copies_per_deck": None,
            "round": 0, "total_games": 0,
            "next_agent_seq": 1, "agents": [], "eliminated": [],
            "baselines": {},
            "history": [], "created_at": None, "updated_at": None,
            # Step78：共用模型指紋/裝置（訓練後 CR 同步比對）
            "shared_model": None}


def load_state(base_dir=None, sandbox_mode=None):
    """讀沙盒狀態；不存在/損壞回 None（呼叫端決定新建）。

    線KQ255：sandbox_mode=meta_only 讀主流專用獨立狀態檔，
    與一般模式互不污染。"""
    mode = parse_sandbox_mode(sandbox_mode)
    try:
        with open(state_path(base_dir, mode),
                  encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(
            data.get("agents"), list):
        return None
    state = default_state(mode)
    for key in state:
        if key in data:
            state[key] = data[key]
    # 線B24：損壞狀態正規化（非 dict agent/字串計數原使
    # load_state 直接崩潰、整夜沙盒無法續跑）
    state["agents"] = [a for a in state["agents"]
                       if isinstance(a, dict)]
    for _key in ("round", "total_games"):
        state[_key] = max(0, _safe_int(state.get(_key)))
    state["next_agent_seq"] = max(
        1, _safe_int(state.get("next_agent_seq"), 1))
    for _agent in state["agents"]:
        for _key in ("games", "wins", "losses", "draws",
                     "first_games", "first_wins", "generation",
                     "created_round"):
            if _key in _agent:
                _agent[_key] = max(0, _safe_int(_agent.get(_key)))
        if "class_id" in _agent:
            _agent["class_id"] = _safe_int(_agent.get("class_id"))
    if not isinstance(state["eliminated"], list):
        state["eliminated"] = []
    if not isinstance(state["history"], list):
        state["history"] = []
    if not isinstance(data.get("baselines"), dict):
        state["baselines"] = {}
    else:
        state["baselines"] = data["baselines"]
    # Step64 追加：差異記錄還原完整牌組並驗指紋
    for record in list(state["agents"]) + list(state["eliminated"]):
        if not isinstance(record, dict):
            continue
        if record.get("deck_ids"):
            continue
        baseline = state["baselines"].get(
            record.get("baseline_id")) or {}
        if baseline.get("deck_ids") is None:
            continue
        try:
            deck = apply_deck_diff(
                baseline.get("deck_ids"), record.get("deck_diff"))
        except (TypeError, ValueError):
            return None
        if record.get("fingerprint") and \
                deck_fingerprint(deck) != record["fingerprint"]:
            return None
        record["deck_ids"] = deck
    # Step63 遷移：舊版（起始/淘汰 1000）狀態整體 +500，
    # 避免既有 AI 在新淘汰門檻 1500 下被整批誤刪；只遷移一次。
    if _safe_int(data.get("cr_scale_version"), 1) < 3:  # +500 僅舊版
        for agent in state["agents"]:
            if isinstance(agent, dict):
                try:
                    agent["cr"] = round(
                        float(agent.get("cr", 1000.0))
                        + _LEGACY_CR_OFFSET, 1)
                except (TypeError, ValueError):
                    agent["cr"] = INITIAL_CR
        for record in state["eliminated"]:
            if isinstance(record, dict) and "cr" in record:
                try:
                    record["cr"] = round(
                        float(record["cr"]) + _LEGACY_CR_OFFSET, 1)
                except (TypeError, ValueError):
                    pass
    # Step70 v3：既有 CR 不回溯重算，僅截斷超過 2400 者
    for record in list(state["agents"]) + list(state["eliminated"]):
        if isinstance(record, dict) and "cr" in record:
            # 線B24：CR NaN 原 min/max 夾成 100，下一輪
            # 必被淘汰；非有限/壞值回退起始分重新定位
            record["cr"] = round(min(2400.0, max(
                100.0, _safe_float(record["cr"], INITIAL_CR))), 1)
    state["cr_scale_version"] = CR_SCALE_VERSION
    # Step64：舊狀態無 agents_per_class 時由現役名額推斷
    try:
        if "agents_per_class" not in data:
            raise ValueError("legacy state")
        state["agents_per_class"] = parse_agents_per_class(
            state.get("agents_per_class"))
    except ValueError:
        counts = Counter(
            _safe_int(a.get("class_id"))
            for a in state["agents"] if isinstance(a, dict))
        inferred = max([counts.get(cid, 0) for cid in CLASS_IDS]
                       or [AGENTS_PER_CLASS])
        state["agents_per_class"] = min(
            MAX_AGENTS_PER_CLASS,
            max(MIN_AGENTS_PER_CLASS, inferred or AGENTS_PER_CLASS))
    # 線MB255：每套副本數（舊檔無此欄由每職業名額推估，
    # 下次 ensure 時各套副本拉齊、超額封存不足補齊）
    state["copies_per_deck"] = derive_copies_per_deck(
        state.get("agents_per_class"),
        data if "copies_per_deck" in data else None)
    # 線KQ255：模式以讀取的狀態檔為準，不被檔內舊值帶偏
    # （線KR255：須在去重前設定，主流專用多副本不去重）
    state["sandbox_mode"] = mode
    # 指紋去重：舊狀態若有相同牌組只保留 CR 最高一名
    deduplicate_agents(state)
    return state


def _compact_state_for_save(state) -> dict:
    """存檔壓縮：變體只存基準差異，不重複存完整 40 張。

    基準牌組在 baselines 只存一份（同指紋去重）；agent/
    淘汰紀錄有 baseline+deck_diff 時移除 deck_ids，載入時
    由基準+差異還原並驗指紋。無基準的舊 agent 以同
    slug/archetype 的代表（或第一名）為基準補掛。
    不修改記憶體中的 state（推演仍用完整 deck_ids）。
    """
    # Step69 效能：700 名時 deepcopy 全狀態（每輪 checkpoint）
    # 改結構化淺拷貝——只複製會被改的容器（state/agents/
    # eliminated/baselines 的 dict 本身），巢狀 vs_class/
    # deck_diff/parent_names 存檔期間不修改、共享即可。
    compact = dict(state)
    compact["agents"] = [dict(a) if isinstance(a, dict) else a
                         for a in state.get("agents") or []]
    compact["eliminated"] = [
        dict(r) if isinstance(r, dict) else r
        for r in state.get("eliminated") or []]
    compact["baselines"] = {
        bid: dict(base) if isinstance(base, dict) else base
        for bid, base in (state.get("baselines") or {}).items()}
    compact.setdefault("baselines", {})
    # 舊 agent 補基準：同 slug 優先代表表，否則第一名
    groups = {}
    for agent in compact.get("agents") or []:
        key = agent.get("slug") or agent.get("archetype") \
            or agent.get("name")
        groups.setdefault(key, []).append(agent)
    for group in groups.values():
        baseline_agent = next(
            (a for a in group if a.get("origin") == "representative"),
            group[0])
        baseline_id = register_baseline(
            compact,
            name=baseline_agent.get("archetype")
            or baseline_agent.get("name"),
            slug=baseline_agent.get("slug"),
            class_id=baseline_agent.get("class_id") or 0,
            deck_ids=baseline_agent.get("deck_ids") or [])
        for agent in group:
            if not agent.get("baseline_id"):
                _attach_baseline(compact, agent, baseline_id)
    for record in list(compact.get("agents") or []) + \
            list(compact.get("eliminated") or []):
        if not isinstance(record, dict):
            continue
        if record.get("deck_ids") and not record.get("baseline_id"):
            _attach_baseline(compact, record)
        baseline = compact["baselines"].get(
            record.get("baseline_id")) or {}
        if baseline.get("deck_ids") is not None and \
                record.get("deck_diff") is not None:
            # 驗證差異可還原且指紋一致才移除完整牌組
            try:
                deck = apply_deck_diff(
                    baseline.get("deck_ids"), record.get("deck_diff"))
            except (TypeError, ValueError):
                continue
            if deck_fingerprint(deck) == record.get("fingerprint"):
                record.pop("deck_ids", None)
    # 未被引用的基準不存，減少空間
    referenced = {r.get("baseline_id")
                  for r in list(compact.get("agents") or [])
                  + list(compact.get("eliminated") or [])
                  if isinstance(r, dict)}
    compact["baselines"] = {
        bid: base for bid, base in compact["baselines"].items()
        if bid in referenced}
    return compact


def save_state(state, base_dir=None, sandbox_mode=None) -> str:
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else (state or {}).get("sandbox_mode"))
    state["sandbox_mode"] = mode
    path = state_path(base_dir, mode)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    compact = _compact_state_for_save(state)
    compact["updated_at"] = state["updated_at"]
    # 同步基準/差異回記憶體，後續存檔一致（deck_ids 保留）
    state["baselines"] = compact.get("baselines") or {}
    by_id = {a.get("id"): a for a in compact.get("agents") or []}
    for agent in state.get("agents") or []:
        saved = by_id.get(agent.get("id")) or {}
        for key in ("baseline_id", "baseline_name", "deck_diff"):
            if saved.get(key) is not None:
                agent[key] = saved[key]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        # Step69：緊湊 JSON（差異記錄已省牌組，700 名再省
        # indent 的逐鍵換行，檔案更小、寫入更快；載入不變）
        json.dump(compact, f, ensure_ascii=False,
                  separators=(",", ":"))
    os.replace(tmp, path)
    return path


def archive_state(base_dir=None, sandbox_mode=None):
    """封存既有沙盒狀態（改名 .bak-時間戳，不刪除）；無狀態回 None。

    線KQ255：只封存指定模式的狀態檔，不動另一模式。"""
    path = state_path(base_dir, sandbox_mode)
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%d%H%M%S")
    backup = f"{path}.bak-{stamp}"
    suffix = 2
    while os.path.exists(backup):
        backup = f"{path}.bak-{stamp}-{suffix}"
        suffix += 1
    os.replace(path, backup)
    # Step62 封存保留上限：只留最新 3 份，不無限累積
    try:
        from io_utils import prune_archives
        prune_archives(path)
    except Exception:
        pass
    return backup


def _append_log(base_dir, message):
    try:
        path = log_path(base_dir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        from io_utils import append_text_capped
        # Step62 log 輪替：只留最近 2000 行/1MB
        append_text_capped(path, f"[{stamp}] {message}\n",
                           max_lines=2000, max_bytes=1_000_000)
    except OSError:
        pass


# ------------------------------------------------------------------
# 族群建立 / 填補
# ------------------------------------------------------------------

def _infer_class(deck_ids, db):
    cards = getattr(db, "cards", None) or {}
    counts = Counter()
    for cid in deck_ids or []:
        card = cards.get(str(cid))
        if not isinstance(card, dict):
            continue
        for f in ("class_id", "clan", "class", "raw_class"):
            try:
                v = int(card.get(f))
            except (TypeError, ValueError):
                continue
            if 1 <= v <= 7:
                counts[v] += 1
            break
    if not counts:
        return None
    top = max(counts.values())
    win = [c for c, n in counts.items() if n == top]
    return win[0] if len(win) == 1 else None


def load_user_decks(base_dir=None, db=None, active_name=None) -> list:
    """Step125：資料庫已匯入牌組 data/decks/*.json。

    回 [{name, deck_ids, class_id, is_active}]；使用中以
    active_name 指定，未指定取最新修改檔（匯入/設為使用中
    時存檔最新）。損壞檔跳過不捏造；40 張/輪替合法性由
    ensure_roster 閘門檢查（不合格明示警告跳過）。
    """
    directory = os.path.join(base_dir or _CONFIG_BASE_DIR,
                             _data_rel("decks"))
    entries = []
    try:
        fnames = sorted(os.listdir(directory))
    except OSError:
        return []
    for fn in fnames:
        if not fn.lower().endswith(".json"):
            continue
        path = os.path.join(directory, fn)
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
            ids = [str(i) for i in data.get("deck_ids") or []]
            name = str(data.get("name") or fn[:-5])
            mtime = os.path.getmtime(path)
        except (OSError, ValueError, AttributeError):
            continue
        entries.append({"name": name, "deck_ids": ids,
                        "class_id": _infer_class(ids, db),
                        "mtime": mtime, "is_active": False})
    if entries:
        active = next((e for e in entries
                       if active_name and e["name"] == active_name),
                      max(entries, key=lambda e: e["mtime"]))
        active["is_active"] = True
    entries.sort(key=lambda e: (not e["is_active"], e["name"]))
    return entries


def _candidates_by_class(meta_pool, user_decks=None) -> dict:
    """主流池+匯入牌組 -> {class_id: [candidate]}。

    優先序：使用中匯入 > 其他匯入 > 主流代表 > 變體，
    指紋去重（匯入與主流相同只留匯入身分）。
    """
    by_class = {cid: [] for cid in CLASS_IDS}
    seen = set()
    users, reps, variants = [], [], []
    for deck in user_decks or []:
        ids = [str(i) for i in deck.get("deck_ids") or []]
        try:
            cid = int(deck.get("class_id"))
        except (TypeError, ValueError):
            continue
        if cid not in CLASS_IDS or len(ids) != 40:
            continue
        users.append({
            "name": str(deck.get("name") or "匯入牌組"),
            "archetype": str(deck.get("name") or "匯入牌組"),
            "slug": None, "class_id": cid, "deck_ids": ids,
            "baseline_name": str(deck.get("name") or "匯入牌組"),
            "baseline_deck_ids": list(ids),
            "origin": "user_imported",
            "is_active": bool(deck.get("is_active")),
            "sort_key": 0 if deck.get("is_active") else 1})
    for arch in meta_pool or []:
        reps.append({
            "name": arch["name"], "archetype": arch["name"],
            "slug": arch.get("slug"), "class_id": int(arch["class_id"]),
            "deck_ids": list(arch["deck_ids"]),
            "baseline_name": arch["name"],
            "baseline_deck_ids": list(arch["deck_ids"]),
            "origin": "representative",
            "sort_key": -float(arch.get("prior") or 0)})
        for var in arch.get("variants") or []:
            name = str(var.get("name") or "variant")
            origin = ("evolved_variant"
                      if name.startswith("evolved") else "variant")
            variants.append({
                "name": f"{arch['name']}/{name}",
                "archetype": arch["name"],
                "slug": arch.get("slug"),
                "class_id": int(arch["class_id"]),
                "deck_ids": list(var["deck_ids"]),
                "baseline_name": arch["name"],
                "baseline_deck_ids": list(arch["deck_ids"]),
                "origin": origin,
                "sort_key": -float(var.get("weight") or 0)})
    for cand in sorted(users, key=lambda c: c["sort_key"]) + \
            sorted(reps, key=lambda c: c["sort_key"]) + \
            sorted(variants, key=lambda c: c["sort_key"]):
        fp = deck_fingerprint(cand["deck_ids"])
        if fp in seen or cand["class_id"] not in by_class:
            continue
        seen.add(fp)
        cand = dict(cand)
        cand["fingerprint"] = fp  # Step69 預算，補名額不重算
        cand.pop("sort_key", None)
        by_class[cand["class_id"]].append(cand)
    return by_class


def _new_agent(state, *, name, class_id, archetype, slug, deck_ids,
               origin, parent_names=None, generation=0,
               created_round=0, baseline_id=None,
               baseline_name=None, baseline_deck_ids=None) -> dict:
    seq = int(state.get("next_agent_seq") or 1)
    state["next_agent_seq"] = seq + 1
    agent = {
        "id": f"agent_{seq:04d}", "name": str(name),
        "class_id": int(class_id),
        "class_name": CLASS_NAMES_ZH.get(int(class_id), str(class_id)),
        "archetype": archetype, "slug": slug,
        "origin": origin, "parent_names": list(parent_names or []),
        "generation": int(generation),
        "deck_ids": [str(c) for c in deck_ids],
        "fingerprint": deck_fingerprint(deck_ids),
        "cr": INITIAL_CR, "games": 0, "wins": 0, "losses": 0,
        "draws": 0, "first_games": 0, "first_wins": 0,
        "vs_class": {}, "created_round": int(created_round),
        "status": "active",
    }
    if baseline_id is None and baseline_deck_ids:
        baseline_id = register_baseline(
            state, name=baseline_name or archetype or name,
            slug=slug, class_id=class_id,
            deck_ids=baseline_deck_ids)
    return _attach_baseline(state, agent, baseline_id)



def _generate_variant_deck(state, db, class_id, parents, rng,
                           existing_fps):
    """交叉/突變生成新變體牌組；回 (deck_ids, origin, parents)
    或 None（卡池不足/重試仍重複）。parents: 同職業 agent 或
    candidate 清單（CR 高者優先由呼叫端排序）。"""
    from evolution import crossover_decks, mutate_deck
    if not parents:
        return None
    # 母體池取前半（CR 高者優先，呼叫端已排序）隨機抽樣，
    # 避免每名新變體都由同兩位母體交叉、族群多樣性崩壞。
    parent_pool = parents[:max(2, (len(parents) + 1) // 2)]
    for attempt in range(_REFILL_ATTEMPTS):
        try:
            if len(parent_pool) >= 2 and rng.random() < 0.5:
                parent_a, parent_b = rng.sample(parent_pool, 2)
                deck = crossover_decks(
                    parent_a["deck_ids"], parent_b["deck_ids"],
                    db, class_id=class_id, rng=rng)
                origin = "generated_crossover"
                parent_names = [parent_a["name"], parent_b["name"]]
                archetype = parent_a.get("archetype")
                slug = parent_a.get("slug")
                generation = max(
                    int(parent_a.get("generation") or 0),
                    int(parent_b.get("generation") or 0)) + 1
                baseline_id = parent_a.get("baseline_id")
                baseline_name = parent_a.get("baseline_name")
                baseline_deck_ids = parent_a.get(
                    "baseline_deck_ids")
            else:
                parent = rng.choice(parent_pool)
                deck = mutate_deck(
                    parent["deck_ids"], db, class_id=class_id, rng=rng)
                origin = "generated_mutant"
                parent_names = [parent["name"]]
                archetype = parent.get("archetype")
                slug = parent.get("slug")
                generation = int(parent.get("generation") or 0) + 1
                baseline_id = parent.get("baseline_id")
                baseline_name = parent.get("baseline_name")
                baseline_deck_ids = parent.get("baseline_deck_ids")
        except Exception:
            return None
        if len(deck or []) == 40 and \
                deck_fingerprint(deck) not in existing_fps:
            return (deck, origin, parent_names, archetype, slug,
                    generation, baseline_id, baseline_name,
                    baseline_deck_ids)
    return None


def _ensure_meta_only_roster(state, db, meta_pool=None,
                             created_round=0,
                             agents_per_class=AGENTS_PER_CLASS,
                             copies_per_deck=None) -> dict:
    """線KQ255/KR255/MB255 主流專用名單：只有主流代表，
    每套相同副本數（牌組相同、CR/戰績各自獨立）。

    線MB255：副本數以 copies_per_deck 為準（下拉選單，
    預設10x14套=140名）；未給時由狀態/舊每職業名額推估
    （20名/職業->每套10）。原每職業名額平均分套使單套
    職業副本過多、3套職業過少，訓練量差近3倍致偏科，
    改每套拉齊：配對每名局數相同 -> 各套樣本量一致
    （弱套加權為刻意額外加權，不在此拉齊範圍）。
    不納入變體/生成/匯入、不受主流勾選子集影響；
    既有副本保留高CR者、超額封存（roster_resize）、
    不足補新、非代表修剪（meta_only_prune）。無淘汰。
    """
    from evolution import deck_rotation_violations
    try:
        copies = parse_copies_per_deck(copies_per_deck) \
            if copies_per_deck is not None else \
            derive_copies_per_deck(agents_per_class)
    except ValueError:
        copies = derive_copies_per_deck(agents_per_class)
    target = copies * 2  # 相容舊 agents_per_class 顯示/推估
    candidates = _candidates_by_class(meta_pool, [])
    reps = [c for cid in CLASS_IDS
            for c in candidates.get(cid) or []
            if c["origin"] == "representative"]
    warnings, added, pruned = [], [], []
    rep_by_fp, reps_by_class = {}, {}
    for cand in reps:
        if deck_rotation_violations(cand.get("deck_ids"), db):
            warnings.append(
                f"[{cand['name']}] 含非輪替卡，主流專用"
                "模式跳過（沙盒限定官方輪替環境）")
            continue
        rep_by_fp[cand["fingerprint"]] = cand
        reps_by_class.setdefault(cand["class_id"], []).append(cand)
    # 線MB255 每套副本配額：全套相同 copies，不分職業套數
    quota = {cand["fingerprint"]: copies
             for class_reps in reps_by_class.values()
             for cand in class_reps}
    kept, kept_per_fp = [], {}
    for agent in sorted(
            state.get("agents") or [],
            key=lambda a: _safe_float(a.get("cr"), INITIAL_CR),
            reverse=True):
        fp = agent.get("fingerprint")
        if agent.get("origin") != "representative" or \
                fp not in rep_by_fp:
            reason = "meta_only_prune"
        elif kept_per_fp.get(fp, 0) >= quota.get(fp, 0):
            reason = "roster_resize"
        else:
            reason = None
        if reason:
            record = _agent_summary(agent)
            record.update({"reason": reason,
                           "eliminated_round": created_round})
            state.setdefault("eliminated", []).append(record)
            pruned.append(record)
            continue
        kept_per_fp[fp] = kept_per_fp.get(fp, 0) + 1
        kept.append(agent)
    state["agents"] = kept
    existing_names = {a.get("name") for a in kept}
    for cand in reps:
        fp = cand["fingerprint"]
        if fp not in rep_by_fp:
            continue
        while kept_per_fp.get(fp, 0) < quota.get(fp, 0):
            name, seq = cand["name"], 2
            while name in existing_names:
                name = f"{cand['name']}#{seq}"; seq += 1
            agent = _new_agent(
                state, name=name, class_id=cand["class_id"],
                archetype=cand["archetype"], slug=cand["slug"],
                deck_ids=cand["deck_ids"], origin="representative",
                created_round=created_round,
                baseline_name=cand.get("baseline_name"),
                baseline_deck_ids=cand.get("baseline_deck_ids"))
            state["agents"].append(agent)
            existing_names.add(name)
            kept_per_fp[fp] = kept_per_fp.get(fp, 0) + 1
            added.append(_agent_summary(agent))
    counts = roster_counts(state)
    state["agents_per_class"] = target
    state["copies_per_deck"] = copies
    pruned_non_rep = [r for r in pruned
                      if r.get("reason") == "meta_only_prune"]
    if pruned_non_rep:
        warnings.append(
            f"主流專用模式修剪 {len(pruned_non_rep)} 名非主流代表"
            "AI（變體/生成/匯入不進此環境，紀錄已封存）")
    return {"added": added, "pruned": pruned,
            "warnings": warnings, "roster_counts": counts,
            "copies_per_deck": copies,
            "agents_per_class": target}

def ensure_roster(state, db, meta_pool=None,
                  agents_per_class=AGENTS_PER_CLASS, rng=None,
                  created_round=None, base_dir=None,
                  user_decks=None, sandbox_mode=None,
                  copies_per_deck=None) -> dict:
    """補滿每職業 agents_per_class 名（初始建立與淘汰填補共用）。

    填補優先序：未上場既有變體/代表表（已淘汰指紋冷卻
    不回鍋）-> 同職業強者交叉/突變新變體。回傳
    {added: [agent 摘要], warnings: [...], roster_counts}。
    某職業無主流構築可作母體時明示警告、不捏造牌組。
    """
    rng = rng or random.Random()
    if created_round is None:
        created_round = int(state.get("round") or 0)
    # 線KQ255：主流專用只留代表構築，不走變體/匯入填補
    # 線KR255：模式先定再去重（主流專用多副本不去重），
    # 名額沿用每職業 AI 數量分給各套主流作副本
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else state.get("sandbox_mode"))
    state["sandbox_mode"] = mode
    deduplicate_agents(state)
    if mode == SANDBOX_MODE_META_ONLY:
        return _ensure_meta_only_roster(
            state, db, meta_pool=meta_pool,
            created_round=created_round,
            agents_per_class=agents_per_class,
            copies_per_deck=copies_per_deck)
    if user_decks is None:
        user_decks = load_user_decks(base_dir, db)
    # Step130：只納入勾選的匯入牌組（無設定=全選）
    user_decks = filter_user_decks(
        user_decks, load_selected_user_decks(base_dir))
    meta_pool = filter_meta_pool(meta_pool, load_selected_meta(base_dir))
    candidates = _candidates_by_class(meta_pool, user_decks)
    # 名額縮減封存者不算淘汰冷卻，之後調大可重新入選
    eliminated_fps = {e.get("fingerprint")
                      for e in state.get("eliminated") or []
                      if e.get("reason") != "roster_resize"}
    added, warnings = [], []
    # Step69 效能：700 名補名額時增量維護指紋/名稱/各職業
    # 名單，不再每補一名就重掃全族群（舊版 O(新增x族群)）。
    existing_fps = {a.get("fingerprint")
                    for a in state["agents"]}
    existing_names = {a.get("name") for a in state["agents"]}
    roster_by_class = {cid: [a for a in state["agents"]
                             if int(a["class_id"]) == cid]
                       for cid in CLASS_IDS}

    def unique_name(base_name):
        if base_name not in existing_names:
            return base_name
        seq = 2
        while f"{base_name}#{seq}" in existing_names:
            seq += 1
        return f"{base_name}#{seq}"

    # Step116：沙盒限定官方輪替環境。候選進場前檢查牌組，
    # 含非輪替卡者記警告並跳過該候選（不讓它進沙盒）；
    # 交叉/突變新變體經 evolution 預設 rotation_only=True
    # 已自動過濾，此處只防既有代表表/變體（舊版印刷）進場。
    from evolution import deck_rotation_violations

    # Step131 約束：勾選匯入牌組一定要進沙盒。同指紋變體/
    # 主流佔位 -> 轉成匯入身分（保留 CR/戰績）；名單滿員
    # -> 擠掉最低 CR 生成/變體；淘汰保護見 eliminate。
    for cand in [c for cid in CLASS_IDS
                 for c in candidates.get(cid) or []
                 if c["origin"] == "user_imported"]:
        cid = cand["class_id"]; fp = cand["fingerprint"]
        roster = roster_by_class[cid]
        if any(a.get("origin") == "user_imported"
               and a.get("fingerprint") == fp for a in roster):
            continue
        same = next((a for a in roster
                     if a.get("fingerprint") == fp), None)
        if same is not None:
            same["origin"] = "user_imported"
            same["name"] = unique_name(cand["name"]) \
                if cand["name"] not in existing_names \
                or same.get("name") == cand["name"] else same["name"]
            existing_names.add(same["name"])
            same["archetype"] = cand["archetype"]
            continue
        if deck_rotation_violations(cand.get("deck_ids"), db):
            warnings.append(f"[{cand['name']}] 含非輪替卡，"
                            "無法進沙盒（輪替環境約束）")
            continue
        if len(roster) >= int(agents_per_class):
            evictable = [a for a in roster
                         if a.get("origin") != "user_imported"]
            if not evictable:
                continue
            evictable.sort(key=lambda a: (
                a.get("origin") == "representative",
                float(a.get("cr") or 0)))
            victim = evictable[0]
            roster.remove(victim); state["agents"].remove(victim)
            existing_fps.discard(victim.get("fingerprint"))
            rec = _agent_summary(victim)
            rec.update({"reason": "displaced_by_user_import",
                        "eliminated_round": created_round})
            state.setdefault("eliminated", []).append(rec)
        agent = _new_agent(
            state, name=unique_name(cand["name"]), class_id=cid,
            archetype=cand["archetype"], slug=None,
            deck_ids=cand["deck_ids"], origin="user_imported",
            created_round=created_round,
            baseline_name=cand.get("baseline_name"),
            baseline_deck_ids=cand.get("baseline_deck_ids"))
        state["agents"].append(agent); roster.append(agent)
        existing_fps.add(fp); existing_names.add(agent["name"])
        added.append(_agent_summary(agent))
    for class_id in CLASS_IDS:
        while True:
            roster = roster_by_class[class_id]
            if len(roster) >= int(agents_per_class):
                break
            agent = None
            # 1) 未上場既有構築（代表表/變體/演進變體）
            for cand in candidates.get(class_id) or []:
                fp = cand.get("fingerprint") or \
                    deck_fingerprint(cand["deck_ids"])
                if fp in existing_fps or (
                        fp in eliminated_fps
                        and cand["origin"] != "user_imported"):
                    continue  # 匯入牌組淘汰後仍可回名單
                _bad = deck_rotation_violations(
                    cand.get("deck_ids"), db)
                if _bad:
                    warnings.append(
                        f"[{cand.get('name')}] 含 "
                        f"{len(_bad)} 張非輪替卡，跳過"
                        "（沙盒限定官方輪替環境）")
                    continue
                origin = cand["origin"]
                if state.get("round") or state.get("eliminated"):
                    origin = "refill_variant" \
                        if origin == "variant" else origin
                agent = _new_agent(
                    state, name=unique_name(cand["name"]),
                    class_id=class_id, archetype=cand["archetype"],
                    slug=cand["slug"], deck_ids=cand["deck_ids"],
                    origin=origin, created_round=created_round,
                    baseline_name=cand.get("baseline_name"),
                    baseline_deck_ids=cand.get(
                        "baseline_deck_ids"))
                break
            # 2) 交叉/突變新變體（母體：現役強者優先，其次候選）
            if agent is None:
                parents = sorted(
                    roster, key=lambda a: float(a.get("cr") or 0),
                    reverse=True)
                if not parents:
                    parents = list(candidates.get(class_id) or [])
                generated = _generate_variant_deck(
                    state, db, class_id, parents, rng,
                    existing_fps | eliminated_fps)
                if generated is None:
                    warnings.append(
                        f"{CLASS_NAMES_ZH[class_id]}無法補滿 "
                        f"{agents_per_class} 名（目前 {len(roster)} 名，"
                        "無主流母體或卡池不足），請先 build-meta")
                    break
                (deck, origin, parent_names, archetype, slug, gen,
                 baseline_id, baseline_name,
                 baseline_deck_ids) = generated
                if state.get("eliminated"):
                    origin = ("refill_crossover"
                              if origin == "generated_crossover"
                              else "refill_mutant")
                seq = int(state.get("next_agent_seq") or 1)
                base_name = (f"{archetype or CLASS_NAMES_ZH[class_id]}"
                             f"·新變體{seq}")
                agent = _new_agent(
                    state, name=unique_name(base_name),
                    class_id=class_id, archetype=archetype, slug=slug,
                    deck_ids=deck, origin=origin,
                    parent_names=parent_names, generation=gen,
                    created_round=created_round,
                    baseline_id=baseline_id,
                    baseline_name=baseline_name,
                    baseline_deck_ids=baseline_deck_ids)
            state["agents"].append(agent)
            roster.append(agent)
            existing_fps.add(agent.get("fingerprint"))
            existing_names.add(agent.get("name"))
            added.append(_agent_summary(agent))
    return {"added": added, "warnings": warnings,
            "roster_counts": roster_counts(state)}


def roster_counts(state) -> dict:
    counts = Counter(int(a["class_id"])
                     for a in (state or {}).get("agents") or [])
    return {cid: int(counts.get(cid, 0)) for cid in CLASS_IDS}


def resize_roster(state, db, meta_pool=None,
                  agents_per_class=AGENTS_PER_CLASS,
                  rng=None, base_dir=None, user_decks=None,
                  sandbox_mode=None,
                  copies_per_deck=None) -> dict:
    """調整每職業 AI 數量（Step64）。

    調大：沿用 ensure_roster 補新 AI（既有變體優先、其次
    交叉/突變）。調小：每職業保留 CR 最高者，其餘移出
    現役並以 reason=roster_resize 封存紀錄（不刪牌表、
    不算淘汰，之後調大可重新入選）。回傳 added/retired/
    warnings/roster_counts/agents_per_class。
    線MB255：主流專用名額調整=每套副本數增減
    （copies_per_deck 下拉），超額封存、不足補新。
    """
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else state.get("sandbox_mode"))
    state["sandbox_mode"] = mode
    if mode == SANDBOX_MODE_META_ONLY:
        copies = parse_copies_per_deck(copies_per_deck) \
            if copies_per_deck is not None else \
            derive_copies_per_deck(agents_per_class)
        info = ensure_roster(state, db, meta_pool=meta_pool,
                             agents_per_class=agents_per_class,
                             rng=rng, base_dir=base_dir,
                             sandbox_mode=mode,
                             copies_per_deck=copies)
        retired = [r for r in info.get("pruned") or []
                   if r.get("reason") == "roster_resize"]
        return {"added": info["added"], "retired": retired,
                "warnings": info["warnings"],
                "roster_counts": info["roster_counts"],
                "agents_per_class": info["agents_per_class"],
                "copies_per_deck": copies}
    target = parse_agents_per_class(agents_per_class)
    state["agents_per_class"] = target
    retired = []
    for class_id in CLASS_IDS:
        roster = [a for a in state["agents"]
                  if _safe_int(a.get("class_id")) == class_id]
        if len(roster) <= target:
            continue
        ranked = sorted(
            roster,
            key=lambda a: (a.get("origin") == "user_imported",
                           float(a.get("cr") or 0),
                           agent_winrate(a) or 0,
                           int(a.get("games") or 0)),
            reverse=True)
        excess = ranked[target:]
        excess_ids = {a.get("id") for a in excess}
        state["agents"] = [a for a in state["agents"]
                           if a.get("id") not in excess_ids]
        for agent in excess:
            record = _agent_summary(agent)
            _attach_baseline(state, agent,
                             agent.get("baseline_id"))
            record.update({
                "reason": "roster_resize",
                "eliminated_round": int(state.get("round") or 0),
                "baseline_id": agent.get("baseline_id"),
                "baseline_name": agent.get("baseline_name"),
                "deck_diff": agent.get("deck_diff"),
            })
            state.setdefault("eliminated", []).append(record)
            retired.append(record)
    if len(state.get("eliminated") or []) > ELIMINATED_ARCHIVE_LIMIT:
        state["eliminated"] = state["eliminated"][
            -ELIMINATED_ARCHIVE_LIMIT:]
    info = ensure_roster(state, db, meta_pool=meta_pool,
                         agents_per_class=target, rng=rng,
                         base_dir=base_dir, user_decks=user_decks)
    return {"added": info["added"], "retired": retired,
            "warnings": info["warnings"],
            "roster_counts": roster_counts(state),
            "agents_per_class": target}


def create_sandbox_state(db, meta_pool=None,
                         agents_per_class=AGENTS_PER_CLASS,
                         rng=None, base_dir=None,
                         user_decks=None,
                         sandbox_mode=None,
                         copies_per_deck=None) -> tuple:
    """新建沙盒族群：每職業指定名額（主流+變體+生成補滿）。

    線KQ255：sandbox_mode=meta_only 只建主流代表名單。"""
    agents_per_class = parse_agents_per_class(agents_per_class)
    mode = parse_sandbox_mode(sandbox_mode)
    state = default_state(mode)
    state["agents_per_class"] = agents_per_class
    state["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    info = ensure_roster(state, db, meta_pool=meta_pool,
                         agents_per_class=agents_per_class, rng=rng,
                         created_round=0, base_dir=base_dir,
                         user_decks=user_decks, sandbox_mode=mode,
                         copies_per_deck=copies_per_deck)
    return state, info


# ------------------------------------------------------------------
# 配對與對局
# ------------------------------------------------------------------

def _finite_cr(agent) -> float:
    """線B17：CR NaN/Inf/壞值原污染排序與配對成本
    （NaN 比較全 False、配對退化），回退 1500。"""
    try:
        cr = float((agent or {}).get("cr"))
    except (TypeError, ValueError):
        return 1500.0
    return cr if cr == cr and abs(cr) != float("inf") else 1500.0


def _pairing_cr_cost(diff: float) -> float:
    """線LX255：CR 差軟上限（PFSP 學習訊號近似）。

    AlphaStar league/PFSP（Vinyals et al. Nature 2019）以
    勝率權重選對手、避免只打必勝/必敗局；ByteRL OSFP
    （Xi et al. CoG2023, arXiv:2303.05197）以歷史策略
    混合保多樣性。純線性 CR 差使低 CR 套牌（1200 以下）
    只打同層弱套、單套墊底時 30/30 全鏡像（實測），
    樣本無跨套牌訊號。軟上限 140*(1-exp(-diff/90))：
    差 20 約 28、100 約 94、400 約 138、700 約 140，
    近分仍優先、遠分不再無限貴。
    """
    import math
    return 140.0 * (1.0 - math.exp(-abs(diff) / 90.0))


def pair_agents(agents, rng=None, recent_pairs=None,
                matchup_counts=None, diverse=False):
    """一局配對：CR 接近優先＋多樣性（線LX255）。

    成本 = CR 差軟上限 + 同原型懲罰 160（原 30，鏡像
    只在無其他選擇時）+ 本輪同套牌對局重複懲罰
    12/次（封頂 3 次） + 立即重賽 60 + 小隨機擾動。
    diverse=True（每 3 子輪 1 次）：隨機順序選人、
    候選含跨 CR 隨機抽樣、CR 成本打 5 折，保弱套
    也打得到強套與其他套牌（league 多樣性）。
    回傳 (pairs, byes)。
    """
    rng = rng or random.Random()
    # Step69：recent 改雙向 tuple 集合，避免每候選建 frozenset
    recent = set()
    for pair in recent_pairs or []:
        # 線F33：壞 recent（單元素/字串/None）原 unpack
        # 崩潰整輪配對，跳過壞筆其餘照常。
        if isinstance(pair, (str, bytes)):
            continue
        try:
            x, y = tuple(pair)
        except (TypeError, ValueError):
            continue
        recent.add((x, y))
        recent.add((y, x))
    # 線AS254：壞紀錄/缺 id/同 id 重複原 KeyError 或自己
    # 打自己，與 schedule_round 同口徑去重保留首名。
    _seen_ids = set()
    _valid = []
    for _a in agents or []:
        if not isinstance(_a, dict) or _a.get("id") is None \
                or _a["id"] in _seen_ids:
            continue
        _seen_ids.add(_a["id"])
        _valid.append(_a)
    unpaired = sorted(_valid, key=_finite_cr, reverse=True)
    if diverse:
        # 隨機順序：低 CR 不再永遠最後只剩同套副本
        rng.shuffle(unpaired)
    _matchups = matchup_counts or {}
    pairs = []
    while len(unpaired) >= 2:
        a = unpaired.pop(0)
        a_id, a_cr = a["id"], _finite_cr(a)
        a_arch = a.get("archetype")
        if diverse and len(unpaired) > PAIRING_CANDIDATE_WINDOW:
            # 跨 CR 隨機候選視窗（保效能又不分層隔離）
            window = rng.sample(
                unpaired, PAIRING_CANDIDATE_WINDOW)
        elif diverse:
            window = list(unpaired)
        else:
            # Step69 視窗化：a 為 CR 最高者，合理對手在
            # CR 最接近前段；另加尾端抽樣讓低 CR 副本
            # 在強者選人時也可被選（跨層訊號）。
            window = unpaired[:PAIRING_CANDIDATE_WINDOW]
            if len(unpaired) > PAIRING_CANDIDATE_WINDOW:
                window = window + rng.sample(
                    unpaired[PAIRING_CANDIDATE_WINDOW:],
                    min(16, len(unpaired)
                        - PAIRING_CANDIDATE_WINDOW))
        best, best_cost = None, None
        for b in window:
            cost = _pairing_cr_cost(a_cr - _finite_cr(b))
            if diverse:
                cost *= 0.5
            b_arch = b.get("archetype")
            if a_arch and a_arch == b_arch:
                cost += 160.0
            elif a_arch and b_arch:
                _key = (a_arch, b_arch) if a_arch <= b_arch \
                    else (b_arch, a_arch)
                cost += 12.0 * min(3, _matchups.get(_key, 0))
            if (a_id, b["id"]) in recent:
                cost += 60.0
            cost += rng.random() * (30.0 if diverse else 10.0)
            if best_cost is None or cost < best_cost:
                best, best_cost = b, cost
        unpaired.remove(best)
        pairs.append((a, best))
    return pairs, unpaired


def schedule_round(agents, games_per_agent, rng=None) -> list:
    """一輪賽程：每名約 games_per_agent 局，逐局 CR 配對。

    回傳 [{a_id, b_id, a_is_first}]；先攻由雙方累計先攻
    局數較少者擔任（平衡先後攻偏差）。
    """
    rng = rng or random.Random()
    # 線B17：壞 games_per_agent（NaN/字串/None）原崩潰
    # 整輪賽程，改回退預設；<=0 維持至少 1 局。
    try:
        _g = float(games_per_agent)
    except (TypeError, ValueError):
        _g = float("nan")
    games_per_agent = (max(1, int(_g)) if _g == _g
                       and abs(_g) != float("inf")
                       else DEFAULT_GAMES_PER_AGENT_PER_ROUND)
    # 線F33：同 id 重複原排成自己打自己（a_id==b_id）污染
    # CR/統計，去重保留首名；first_games 壞值/負值原崩潰
    # 或永久先攻，安全正規化。
    _seen = set()
    _agents = []
    for a in agents or []:
        if not isinstance(a, dict) or a.get("id") is None \
                or a["id"] in _seen:
            continue
        _seen.add(a["id"])
        _agents.append(a)
    agents = _agents
    by_id = {a["id"]: a for a in agents}
    first_counts = {a["id"]: max(0, _safe_int(a.get("first_games")))
                    for a in agents}
    schedule, recent = [], []
    # 線AS254：奇數名單原每子輪 bye 固定落在低 CR 尾端，
    # 最低兩名局數僅半數（實測 7 名打 6 子輪：3/3/6/6/6/6/6），
    # CR/淘汰判定樣本不均。改 bye 輪替：每子輪由本輪已排
    # 局數最少者輪空（同數取 CR 低者先輪空），局數差 <=1。
    scheduled_counts = {a["id"]: 0 for a in agents}
    bye_counts = {a["id"]: 0 for a in agents}
    # 線LX255：本輪套牌對局計數（防同一 matchup 洗版）
    matchup_counts = {}
    for _sub in range(games_per_agent):
        pool_agents = agents
        if len(agents) % 2 == 1 and len(agents) >= 3:
            _min_byes = min(bye_counts.values())
            _bye = min(
                (a for a in agents
                 if bye_counts[a["id"]] == _min_byes),
                key=_finite_cr)
            bye_counts[_bye["id"]] += 1
            pool_agents = [a for a in agents
                           if a["id"] != _bye["id"]]
        # 每 3 子輪 1 次多樣配對（league/PFSP 精神）：
        # 其餘維持 CR 接近，學習訊號與多樣性兼顧。
        pairs, _byes = pair_agents(
            pool_agents, rng=rng, recent_pairs=recent,
            matchup_counts=matchup_counts,
            diverse=(_sub % 3 == 2))
        recent = [(a["id"], b["id"]) for a, b in pairs]
        for a, b in pairs:
            _aa, _ba = a.get("archetype"), b.get("archetype")
            if _aa and _ba and _aa != _ba:
                _key = (_aa, _ba) if _aa <= _ba else (_ba, _aa)
                matchup_counts[_key] = \
                    matchup_counts.get(_key, 0) + 1
        for a, b in pairs:
            scheduled_counts[a["id"]] += 1
            scheduled_counts[b["id"]] += 1
            a_first = first_counts[a["id"]] <= first_counts[b["id"]]
            first_id = a["id"] if a_first else b["id"]
            first_counts[first_id] += 1
            schedule.append({"a_id": a["id"], "b_id": b["id"],
                             "a_is_first": bool(a_first)})
    # 奇數名單 bye 者局數較少屬正常；by_id 保留供除錯
    _ = by_id
    return schedule


def _default_play(agent_a, agent_b, db, policy, seed, a_is_first):
    from evolution import _play_one_game
    cards = getattr(db, "cards", db)
    return _play_one_game(agent_a["deck_ids"], agent_b["deck_ids"],
                          cards, policy, a_is_first=a_is_first,
                          seed=seed)


# Step66 平行打局 worker（模組層級，spawn 可 pickle）：
# 卡池經 initializer 傳入一次；policy 在 worker 內重建
# 貪婪策略（callable 不跨程序傳）。任務只帶牌組/種子，
# 回傳 outcome（+精選回放），主程序依賽程順序套用 CR。
_WORKER_CARDS = None
_WORKER_POLICY = None


def _init_sandbox_worker(cards):
    global _WORKER_CARDS, _WORKER_POLICY
    _WORKER_CARDS = cards
    from evolution import make_heuristic_greedy_policy
    _WORKER_POLICY = make_heuristic_greedy_policy()
    try:  # 避免 worker x BLAS 執行緒過度訂閱
        from parallel_training import limit_worker_threads
        limit_worker_threads()
    except Exception:
        pass


def _sandbox_game_task(task):
    """平行打一局：task 為純資料 dict，回傳 (outcome, replay)。"""
    cards = _WORKER_CARDS
    policy = _WORKER_POLICY
    if cards is None or policy is None:
        raise RuntimeError("沙盒 worker 未初始化卡池")
    if task.get("record"):
        from sandbox_replay import record_game
        return record_game(
            task["deck_ids_a"], task["deck_ids_b"], cards, policy,
            a_is_first=task["a_is_first"], seed=task["seed"],
            meta={"player_names": task.get("player_names")})
    from evolution import _play_one_game
    outcome = _play_one_game(
        task["deck_ids_a"], task["deck_ids_b"], cards, policy,
        a_is_first=task["a_is_first"], seed=task["seed"])
    return outcome, None


def _record_result(agent_a, agent_b, outcome):
    """更新雙方 CR 與統計（Step70 分段壓縮，最高2400）。

    outcome: 1=A勝/0=和/-1=A敗。回傳 A 實際增減分。
    """
    # 線F33：outcome NaN 原雙方都記敗且 CR 照扣、字串/None
    # 崩潰、同一 agent 自我對局記 1勝1敗2局；先驗證正規化
    # 為 -1/0/1，壞值明示拋錯且不動任何統計。
    if agent_a is agent_b or (
            isinstance(agent_a, dict) and isinstance(agent_b, dict)
            and agent_a.get("id") is not None
            and agent_a.get("id") == agent_b.get("id")):
        raise ValueError("沙盒對局雙方不可為同一 AI")
    if isinstance(outcome, bool):
        raise ValueError(f"沙盒對局結果無效：{outcome!r}")
    try:
        _oc = float(outcome)
    except (TypeError, ValueError):
        raise ValueError(
            f"沙盒對局結果無效：{outcome!r}") from None
    if _oc != _oc or abs(_oc) == float("inf"):
        raise ValueError(f"沙盒對局結果無效：{outcome!r}")
    outcome = 1 if _oc > 0 else -1 if _oc < 0 else 0
    from ladder_cr import update_cr
    score_a = 1.0 if outcome > 0 else 0.5 if outcome == 0 else 0.0
    # 線B24：CR/局數壞值原崩潰或 NaN 污染雙方 CR
    new_a, new_b, delta = update_cr(
        _safe_float(agent_a.get("cr"), INITIAL_CR),
        _safe_float(agent_b.get("cr"), INITIAL_CR), score_a,
        games_a=max(0, _safe_int(agent_a.get("games"))),
        games_b=max(0, _safe_int(agent_b.get("games"))))
    agent_a["cr"], agent_b["cr"] = new_a, new_b
    for agent, opp, won in ((agent_a, agent_b, outcome > 0),
                            (agent_b, agent_a, outcome < 0)):
        for _key in ("games", "wins", "losses", "draws"):
            agent[_key] = max(0, _safe_int(agent.get(_key)))
        agent["games"] += 1
        if outcome == 0:
            agent["draws"] += 1
        elif won:
            agent["wins"] += 1
        else:
            agent["losses"] += 1
        if not isinstance(agent.get("vs_class"), dict):
            agent["vs_class"] = {}
        vs = agent["vs_class"].setdefault(
            str(_safe_int(opp.get("class_id"))),
            {"games": 0, "wins": 0, "losses": 0, "draws": 0})
        if not isinstance(vs, dict):
            vs = {"games": 0, "wins": 0, "losses": 0, "draws": 0}
            agent["vs_class"][str(_safe_int(
                opp.get("class_id")))] = vs
        for _key in ("games", "wins", "losses", "draws"):
            vs[_key] = max(0, _safe_int(vs.get(_key)))
        vs["games"] += 1
        vs["draws" if outcome == 0 else "wins" if won
           else "losses"] += 1
    return delta


def eliminate_and_refill(state, db, meta_pool=None,
                         agents_per_class=AGENTS_PER_CLASS,
                         elimination_cr=ELIMINATION_CR,
                         min_games=MIN_GAMES_BEFORE_ELIMINATION,
                         max_per_class=None,
                         rng=None, base_dir=None,
                         sandbox_mode=None,
                         copies_per_deck=None) -> dict:
    """淘汰 CR<門檻者並自動填補，維持每職業 agents_per_class。

    淘汰條件：cr < elimination_cr 且 games >= min_games；
    每職業依 CR 由低到高最多 max_per_class 名（None 依名額
    比例預設，見 default_max_eliminations）。
    淘汰者移入封存紀錄，隨後 ensure_roster 補新 AI。
    線KQ255：主流專用無淘汰/無變體生成，只確保代表齊全。
    """
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else state.get("sandbox_mode"))
    state["sandbox_mode"] = mode
    if mode == SANDBOX_MODE_META_ONLY:
        refill = ensure_roster(
            state, db, meta_pool=meta_pool, rng=rng,
            agents_per_class=agents_per_class,
            created_round=_safe_int(state.get("round")),
            base_dir=base_dir, sandbox_mode=mode,
            copies_per_deck=(copies_per_deck
                             if copies_per_deck is not None
                             else state.get("copies_per_deck")))
        return {"eliminated": [], "refilled": refill["added"],
                "warnings": refill["warnings"],
                "roster_counts": refill["roster_counts"]}
    rng = rng or random.Random()
    if max_per_class is None:
        # Step69：未指定時依名額比例（100 名/職業 -> 10 名）
        max_per_class = default_max_eliminations(agents_per_class)
    # 線B24：淘汰參數壞值（NaN 門檻永不淘汰、inf 上限
    # OverflowError、負 min_games 新 AI 立即淘汰）正規化
    elimination_cr = _safe_float(elimination_cr, ELIMINATION_CR)
    min_games = max(0, _safe_int(
        min_games, MIN_GAMES_BEFORE_ELIMINATION))
    max_per_class = max(0, _safe_int(max_per_class, 0))
    round_no = _safe_int(state.get("round"))
    eliminated = []
    for class_id in CLASS_IDS:
        candidates = [a for a in state["agents"]
                      if isinstance(a, dict)
                      and _safe_int(a.get("class_id")) == class_id
                      and a.get("origin") != "user_imported"
                      and _safe_float(a.get("cr"), INITIAL_CR)
                      < elimination_cr
                      and _safe_int(a.get("games")) >= min_games]
        candidates.sort(key=lambda a: _safe_float(
            a.get("cr"), INITIAL_CR))
        candidates = candidates[:max_per_class]
        for agent in candidates:
            state["agents"].remove(agent)
            _attach_baseline(state, agent,
                             agent.get("baseline_id"))
            record = _agent_summary(agent)
            record.update({
                "eliminated_round": round_no,
                "eliminated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "reason": (f"CR {_safe_float(agent.get('cr'), INITIAL_CR):.0f} < "
                           f"{elimination_cr:.0f}"),
                "baseline_id": agent.get("baseline_id"),
                "baseline_name": agent.get("baseline_name"),
                "deck_diff": agent.get("deck_diff")})
            state.setdefault("eliminated", []).append(record)
            eliminated.append(record)
    del state["eliminated"][:-ELIMINATED_ARCHIVE_LIMIT]
    refill = ensure_roster(
        state, db, meta_pool=meta_pool,
        agents_per_class=agents_per_class, rng=rng,
        created_round=round_no, base_dir=base_dir)
    return {"eliminated": eliminated, "refilled": refill["added"],
            "warnings": refill["warnings"],
            "roster_counts": refill["roster_counts"]}


def run_round(state, db, meta_pool=None,
              games_per_agent=DEFAULT_GAMES_PER_AGENT_PER_ROUND,
              agents_per_class=AGENTS_PER_CLASS,
              elimination_cr=ELIMINATION_CR,
              min_games=MIN_GAMES_BEFORE_ELIMINATION,
              max_eliminations_per_class=None,
              rng=None, play_fn=None, policy=None, evaluator=None,
              log_callback=None, should_stop=None,
              base_dir=None, record_replays=False,
              replay_limit_per_round=5,
              replay_store_limit=30,
              workers=DEFAULT_SANDBOX_WORKERS,
              policy_mode="model", model_batch_size=None,
              collect_training=True,
              training_samples_per_round=8192,
              shared_model_info=None,
              weights_path=None, sandbox_mode=None,
              weak_deck_config=None,
              progress_callback=None,
              copies_per_deck=None,
              alias_probe_persist=False) -> dict:
    """跑一輪天梯：補滿名單 -> CR 配對對局 -> 淘汰填補。

    線KQ255：sandbox_mode=meta_only 只有主流代表對打，
    無淘汰/無變體生成，樣本照入 buffer、CR 照常統計。
    線KW255-A：weak_deck_config 弱套樣本加權設定（None
    讀 data/sandbox_weak_deck_weight.json，缺檔預設指定
    弱套護符主教/咒術巫師或勝率<40%者 2x；weight=1
    停用）。加權乘在 PFSP 保留權重上、依決策方歸屬，
    log/summary 明示權重與弱套樣本分布。

    play_fn(agent_a, agent_b, a_is_first, seed) -> 1/0/-1
    或 (outcome, replay) 可注入測試；未注入用貪婪/brain
    策略模擬對局。Step61 起預設不錄製回放（訓練/推演
    中不一直產生資料）；record_replays=True 才錄冠軍/
    精選回放（任一方為該職業目前第 1 名者，每輪保留前
    replay_limit_per_round 局，base_dir 給定時存入回放檔
    上限 replay_store_limit）。想看對局請用
    run_showcase_game 現場推演一局。
    should_stop 在局間生效：半輪停止不淘汰（已錄回放照存）。
    workers（Step66）：同時打牌數，-1 自動/1 單程序/
    2/4/8 指定。僅預設貪婪策略走 spawn 平行分批打局，
    結果依賽程順序套用 CR（同種子與單程序等價）；
    注入 play_fn/policy/evaluator 或 spawn 失敗明示
    降級單程序，summary 含 workers_requested/effective/
    parallel_mode/parallel_fallback。
    Step78 policy_mode="model"（預設）：載入與針對性
    訓練相同權重，多局 lockstep 批次推論（batch 依
    workers 映射或 model_batch_size 指定，CUDA 整批上
    GPU）；collect_training 時樣本抽樣存入回饋 buffer。
    無權重/無真實 torch 明示降級貪婪，summary 含
    policy_mode_requested/effective、model_device、
    model_fingerprint、training_samples_*、batch 統計。
    """
    rng = rng or random.Random()
    round_no = int(state.get("round") or 0) + 1
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else state.get("sandbox_mode"))
    state["sandbox_mode"] = mode

    def log(message):
        if log_callback is not None:
            log_callback(str(message))

    log(f"[天梯沙盒] 模式：{sandbox_mode_label(mode)}"
        + ("（無變體生成/無淘汰，樣本照入 buffer）"
           if mode == SANDBOX_MODE_META_ONLY else ""))
    pre_refill = ensure_roster(
        state, db, meta_pool=meta_pool,
        agents_per_class=agents_per_class, rng=rng,
        created_round=int(state.get("round") or 0),
        base_dir=base_dir, sandbox_mode=mode,
        copies_per_deck=(copies_per_deck
                         if copies_per_deck is not None
                         else state.get("copies_per_deck")))
    for warning in pre_refill["warnings"]:
        log(f"[天梯沙盒] 警告：{warning}")
    if len(state["agents"]) < 2:
        return {"ok": False, "round": round_no, "games": 0,
                "sandbox_mode": mode,
                "sandbox_mode_label": sandbox_mode_label(mode),
                "error": "沙盒 AI 不足 2 名，無法配對",
                "guidance": "請先 crawl + build-meta 填滿主流構築",
                "warnings": pre_refill["warnings"]}
    using_default_play = play_fn is None
    # Step78：共用模型解析。注入 play_fn/policy 視為呼叫端
    # 明確指定策略（測試/自訂），不載入模型；其餘預設
    # model 模式載入同一權重，失敗明示降級貪婪。
    from shared_model import (load_shared_evaluator,
                              model_batch_size_for_workers,
                              parse_policy_mode)
    policy_mode_requested = parse_policy_mode(policy_mode)
    policy_mode_effective = policy_mode_requested
    shared_info = shared_model_info
    model_evaluator = None
    model_fallback = None
    if play_fn is not None or policy is not None:
        policy_mode_effective = "injected"
    elif policy_mode_requested == "model":
        if shared_info is None:
            shared_info = load_shared_evaluator(
                db, base_dir=base_dir, evaluator=evaluator,
                weights_path=weights_path)
        if shared_info.get("ok"):
            model_evaluator = shared_info["evaluator"]
        else:
            policy_mode_effective = "heuristic"
            model_fallback = shared_info.get("fallback_reason")
            log("[天梯沙盒] 警告：共用模型不可用"
                f"（{model_fallback}），本輪降級一步前瞻"
                "貪婪策略；CR 與回饋樣本不以隨機模型污染")
    # 線LQ255 OSFP 歷史對手池（ByteRL）：注入 evaluator
    # 時不載歷史模型（測試口徑不變）；真模型模式先存
    # 快照（步距門檻）再載池中歷史模型，載入失敗逐張
    # 明示跳過，池空明示本輪無歷史對手不假裝。
    osfp_evaluators = []
    if model_evaluator is not None and evaluator is None:
        try:
            from shared_model import (
                load_shared_evaluator as _lse,
                load_train_state as _lts,
                osfp_maybe_snapshot, osfp_pool_paths,
                weights_fingerprint as _wfp,
                weights_path_for as _wpf)
            _steps = int((_lts(base_dir) or {}).get(
                "total_steps") or 0)
            _snap = osfp_maybe_snapshot(
                base_dir=base_dir, weights_path=weights_path,
                total_steps=_steps)
            _cur_fp = _wfp(_wpf(base_dir, weights_path))
            for _path in osfp_pool_paths(base_dir):
                if _wfp(_path) == _cur_fp:
                    continue
                _info = _lse(db, base_dir=base_dir,
                             weights_path=_path)
                if _info.get("ok"):
                    osfp_evaluators.append(_info["evaluator"])
                else:
                    log("[天梯沙盒] 警告：OSFP 歷史模型載入"
                        f"失敗跳過 {_path}（"
                        f"{_info.get('fallback_reason')}）")
            log("[天梯沙盒] OSFP 歷史對手池："
                f"{len(osfp_evaluators)} 張"
                + ("（段內凍結，不存新快照）"
                   if _snap.get("frozen") else "")
                + ("（本輪新存快照）"
                   if _snap.get("snapshotted") else "")
                + ("，35% 對局一方用歷史模型"
                   if osfp_evaluators
                   else "，尚無歷史快照本輪全當前互打"))
        except Exception as _oe:
            osfp_evaluators = []
            log(f"[天梯沙盒] 警告：OSFP 歷史池建立失敗"
                f"（{_oe}），本輪全當前互打")
    pol = None
    if using_default_play and model_evaluator is None:
        from evolution import _resolve_policy
        pol = _resolve_policy(
            db, policy=policy,
            evaluator=(evaluator
                       if policy_mode_effective == "injected"
                       else None))

        def play_fn(agent_a, agent_b, a_is_first, seed):
            return _default_play(agent_a, agent_b, db, pol, seed,
                                 a_is_first)
    # Step60 回放精選：各職業目前第 1 名參與的對局錄製
    champion_ids = set()
    overall_top_id = None
    if record_replays:
        for class_id in CLASS_IDS:
            rows = leaderboard(state, class_id=class_id, limit=1)
            if rows:
                champion_ids.add(rows[0]["id"])
        top_rows = leaderboard(state, limit=1)
        overall_top_id = top_rows[0]["id"] if top_rows else None
    replay_candidates = []
    schedule = schedule_round(state["agents"], games_per_agent,
                              rng=rng)
    by_id = {a["id"]: a for a in state["agents"]}
    # Step135 PFSP 樣本權重（匯入/主流保底+高CR低勝率加權）
    try:
        from curriculum import pfsp_deck_weights as _pfsp
        _agents_list = list(state["agents"])
        _pfsp_w = _pfsp([{
            "origin": a.get("origin"), "cr": a.get("cr"),
            "winrate": (a.get("wins", 0) / a["games"]
                        if a.get("games") else None)}
            for a in _agents_list])
        _pfsp_by_id = {a["id"]: w * len(_agents_list)
                       for a, w in zip(_agents_list, _pfsp_w)}
    except Exception:
        _pfsp_by_id = {}
    # 線KW255-A：弱套 boost（指定 slug 或低勝率），乘在
    # PFSP 保留權重上；PFSP 失敗時 boost 照常（基底 1.0）
    from curriculum import normalize_weak_deck_config as _nwdc
    _weak_cfg = (_nwdc(weak_deck_config)
                 if weak_deck_config is not None
                 else load_weak_deck_config(base_dir))
    _weak_boost_by_id = {}
    _weak_by_id = {}
    _weak_frozen_src = None
    try:
        from curriculum import is_weak_deck as _iwd
        from curriculum import weak_deck_boost as _wdb
        _weak_boost_by_slug = {}
        _entries = [{
            "slug": a.get("slug"),
            "winrate": agent_winrate(a),
            "games": a.get("games")}
            for a in state["agents"]]
        _frozen_table = None
        if os.environ.get("SV_WEAK_TABLE_FREEZE") == "1":
            from curriculum import weak_table_lookup as _wtl
            _frozen_table, _weak_frozen_src = \
                load_or_build_weak_table(
                    _entries, _weak_cfg, base_dir=base_dir)
        for a, _entry in zip(state["agents"], _entries):
            if _frozen_table is not None:
                _boost, _is_weak = _wtl(
                    _frozen_table, a.get("slug"), _weak_cfg)
            else:
                _is_weak = _iwd(_entry, _weak_cfg)
                _boost = _wdb(_entry, _weak_cfg)
            _weak_by_id[a["id"]] = _is_weak
            _weak_boost_by_id[a["id"]] = _boost
            _slug = a.get("slug")
            if isinstance(_slug, str) and _boost > 1.0:
                _weak_boost_by_slug[_slug] = max(
                    _boost,
                    _weak_boost_by_slug.get(_slug, 1.0))
    except Exception as _we:
        _weak_boost_by_id = {}
        _weak_by_id = {}
        _weak_boost_by_slug = {}
        log(f"[天梯沙盒] 警告：弱套加權計算失敗（{_we}），"
            "本輪不加權")
    # weight=1 停用加權時弱套分布仍統計（供對照佔比）
    _weak_agents = sum(1 for v in _weak_by_id.values() if v)
    _boost_s = ",".join(
        f"{_k}:x{_v:.2f}" for _k, _v in sorted(
            _weak_boost_by_slug.items(),
            key=lambda kv: (-kv[1], kv[0]))) or "無"
    log("[天梯沙盒] 弱套樣本加權（相對分級）："
        f"全額x{_weak_cfg['weight']:.2f}（指定 "
        f"{'/'.join(_weak_cfg['slugs']) or '無'} 全額；"
        f"勝率50%→{_weak_cfg['winrate_threshold']:.0%}"
        f"線性分級且>={_weak_cfg['min_games']}局；"
        f"本輪弱套 AI {_weak_agents}/"
        f"{len(state['agents'])} 名；各套權重 {_boost_s}；"
        + (f"弱套表凍結={_weak_frozen_src}；"
           if _weak_frozen_src else "")
        + f"設定檔 {WEAK_DECK_CONFIG_REL}，weight=1 停用）")
    # Step66：先固定每局種子（順序同舊版逐局抽種子），
    # 平行分批打局後依賽程順序套用結果，CR 與單程序等價
    for match in schedule:
        match["seed"] = rng.randrange(2 ** 31)
        match["featured"] = bool(record_replays and (
            match["a_id"] in champion_ids
            or match["b_id"] in champion_ids))
    worker_info = resolve_sandbox_workers(workers)
    workers_requested = worker_info["requested"]
    workers_effective = int(worker_info["effective"])
    parallel_mode = "sequential"
    parallel_fallback = None
    # Step78：模型模式以併發局數批次推論（workers 映射
    # batch 大小），不走 spawn 貪婪 worker。
    model_batch = None
    training_samples_all = []
    training_sample_weights_all = []
    training_sample_weak_all = []  # 線KW255-A 弱套分布
    training_samples_weak_collected = 0
    training_samples_collected_total = 0
    batch_stats = {"evaluator_calls": 0, "states_evaluated": 0,
                   "max_batch_size": 0}
    if model_evaluator is not None:
        model_batch = model_batch_size_for_workers(
            workers_effective, batch_size=model_batch_size)
        parallel_mode = "model_batch"
        workers_effective = model_batch
        log("[天梯沙盒] 共用模型推演："
            f"裝置 {(shared_info or {}).get('device')}、"
            f"批次併發 {model_batch} 局、權重指紋 "
            f"{(shared_info or {}).get('fingerprint')}")
    can_parallel = bool(
        model_evaluator is None
        and workers_effective > 1 and using_default_play
        and policy is None and evaluator is None)
    if model_evaluator is None and workers_effective > 1 \
            and not can_parallel:
        parallel_fallback = (
            "注入 play_fn/policy/evaluator 時不跨程序平行，"
            "降級單程序")
        workers_effective = 1
    pool = None
    if can_parallel:
        try:
            import multiprocessing
            cards = getattr(db, "cards", db)
            ctx = multiprocessing.get_context("spawn")
            pool = ctx.Pool(
                processes=workers_effective,
                initializer=_init_sandbox_worker, initargs=(cards,))
            parallel_mode = "spawn"
        except Exception as e:  # spawn 失敗明示降級，不假裝平行
            parallel_fallback = f"平行 worker 建立失敗（{e}），降級單程序"
            workers_effective = 1
            pool = None
    if parallel_fallback:
        log(f"[天梯沙盒] 警告：{parallel_fallback}")
    games_played, stopped = 0, False
    try:
        index = 0
        while index < len(schedule):
            if should_stop is not None and should_stop():
                stopped = True
                break
            block_size = (max(1, model_batch * 2)
                          if model_evaluator is not None
                          else max(1, workers_effective))
            batch = schedule[index:index + block_size]
            results = None
            if model_evaluator is not None:
                from shared_model import play_model_games_batched
                matches = []
                record_flags = []
                for match in batch:
                    agent_a = by_id[match["a_id"]]
                    agent_b = by_id[match["b_id"]]
                    matches.append({
                        "deck_ids_a": list(agent_a["deck_ids"]),
                        "deck_ids_b": list(agent_b["deck_ids"]),
                        "a_is_first": match["a_is_first"],
                        "seed": match["seed"],
                        "sample_weight": (
                            _pfsp_by_id.get(match["a_id"], 1.0)
                            + _pfsp_by_id.get(match["b_id"], 1.0)) / 2.0,
                        # 線KW255-A：逐方權重=PFSP 均值 x
                        # 該方弱套 boost（決策方歸屬）
                        "sample_weight_a": (
                            (_pfsp_by_id.get(match["a_id"], 1.0)
                             + _pfsp_by_id.get(match["b_id"], 1.0))
                            / 2.0
                            * _weak_boost_by_id.get(
                                match["a_id"], 1.0)),
                        "sample_weight_b": (
                            (_pfsp_by_id.get(match["a_id"], 1.0)
                             + _pfsp_by_id.get(match["b_id"], 1.0))
                            / 2.0
                            * _weak_boost_by_id.get(
                                match["b_id"], 1.0)),
                        "weak_a": bool(_weak_by_id.get(
                            match["a_id"])),
                        "weak_b": bool(_weak_by_id.get(
                            match["b_id"])),
                        # 第二波A：逐套搜尋標籤監控用 slug
                        "slug_a": agent_a.get("slug"),
                        "slug_b": agent_b.get("slug"),
                        "player_names": (
                            [agent_a["name"], agent_b["name"]]
                            if match["a_is_first"]
                            else [agent_b["name"],
                                  agent_a["name"]])})
                    record_flags.append(bool(match["featured"]))
                _block_offset = index
                def _batch_progress(info, _off=_block_offset):
                    # 線LZ255：批次內即時進度彙總至本輪
                    if progress_callback is None:
                        return
                    try:
                        progress_callback({
                            "phase": "in_progress",
                            "round": round_no,
                            "round_games_done": _off + int(
                                info.get("completed_games")
                                or 0),
                            "round_games_total": len(schedule),
                            "active_games": int(
                                info.get("active_games") or 0),
                            "decisions": int(
                                info.get("decisions") or 0)})
                    except Exception:
                        pass
                played_batch = play_model_games_batched(
                    matches, getattr(db, "cards", db), db,
                    model_evaluator, batch_size=model_batch,
                    collect_training=bool(collect_training),
                    record_flags=record_flags, base_dir=base_dir,
                    opponent_evaluators=osfp_evaluators,
                    progress_callback=_batch_progress,
                    # 線LW255：批次內逐決策看停止旗標，
                    # 不再整批 128 局打完才停
                    should_stop=should_stop,
                    alias_probe_persist=alias_probe_persist)
                results = played_batch["results"]
                if played_batch.get("metrics"):
                    _m=played_batch["metrics"]
                    from curriculum import sandbox_curriculum_phase as _scp
                    _phase = _scp(_m.get('total_steps'))
                    # 線LS255 修 main 整合殘留衝突標記（沙盒
                    # import 即死）並還原監控 log 行（含多回合
                    # 被斬/搜尋蒸餾/OSFP/融合欄位）
                    from shared_model import (
                        format_search_distill_monitor as _fsdm)
                    log(f"[監控] 課程={_phase['phase']} 探索={_phase['explore']} entropy={_m.get('entropy')} 費用利用率={_m.get('pp_utilization')} 平均結束回合={_m.get('avg_end_turn')} 有牌空過率={_m.get('pass_with_play_rate')} 滿PP空過率={_m.get('full_pp_pass_rate')} 平均進攻獎勵={_m.get('avg_aggression')} 每局主戰者傷害={_m.get('face_damage_per_game')} guard={_m.get('guard')} 教師糾正={_m.get('teacher_corrections')}/{_m.get('teacher_queries')} 被斬機率={_m.get('opp_lethal_prob_avg')} 多回合被斬={_m.get('opp_lethal_curve_avg')} {_fsdm(_m)} 融合={_m.get('fusion_actions')} 浪費融合遮罩={_m.get('wasteful_fusions_masked')} 融合獎勵={_m.get('fusion_adjust_avg')} OSFP歷史局={_m.get('osfp_games')}(池{_m.get('osfp_pool_size')},凍結={_m.get('osfp_frozen')},當前W/L/D={_m.get('osfp_current_wins')}/{_m.get('osfp_current_losses')}/{_m.get('osfp_current_draws')}) 訓練步數={_m.get('total_steps')} 對規則AI勝率=無對照局")
                    from shared_model import training_health as _th
                    _health = _th(_m, sandbox_mode=mode)
                    if not _health["ok"]:
                        log("[監控警戒] " + "；".join(_health["alerts"])
                            + "（持續警戒請停訓檢查/還原備份模型）")
                _block_samples = played_batch.get("samples") or []
                training_samples_collected_total += len(
                    _block_samples)
                training_samples_all.extend(_block_samples)
                _bw = list(played_batch.get("sample_weights")
                           or [])
                # 模型D2：權重與樣本等長對齊（不足補1、多餘截斷，
                # 原錯位使 PFSP 權重套到別的樣本）
                _bw = (_bw + [1.0] * len(_block_samples)
                       )[:len(_block_samples)]
                training_sample_weights_all.extend(_bw)
                _bf = [bool(x) for x in (
                    played_batch.get("sample_weak_flags")
                    or [])]
                _bf = (_bf + [False] * len(_block_samples)
                       )[:len(_block_samples)]
                training_sample_weak_all.extend(_bf)
                training_samples_weak_collected += sum(_bf)
                # 記憶體封頂：2100 局/輪全樣本可達十餘萬筆，
                # 超過抽樣上限兩倍即中途抽樣保留上限筆數
                _sample_cap = max(
                    0, int(training_samples_per_round or 0))
                if _sample_cap and len(training_samples_all) \
                        > _sample_cap * 2:
                    from shared_model import weighted_sample_indices as _wsi
                    _keep = _wsi(training_sample_weights_all,
                                 _sample_cap, rng=rng)
                    training_samples_all = [
                        training_samples_all[i] for i in _keep]
                    training_sample_weights_all = [
                        training_sample_weights_all[i] for i in _keep]
                    training_sample_weak_all = [
                        training_sample_weak_all[i] for i in _keep]
                for key in batch_stats:
                    if key == "max_batch_size":
                        batch_stats[key] = max(
                            batch_stats[key],
                            int(played_batch.get(key) or 0))
                    else:
                        batch_stats[key] += int(
                            played_batch.get(key) or 0)
                if played_batch.get("stopped"):
                    # 線LW255：未完成局不計 CR/局數，
                    # 已完成局照套用保存進度
                    stopped = True
                    _pairs = [(m, r) for m, r in
                              zip(batch, results) if r is not None]
                    batch = [m for m, _r in _pairs]
                    results = [r for _m, r in _pairs]
                    log("[天梯沙盒] 已要求停止：本批未完成 "
                        f"{played_batch.get('abandoned_games', 0)} "
                        "局不計，已完成局進度保存")
            elif pool is not None:
                tasks = []
                for match in batch:
                    agent_a = by_id[match["a_id"]]
                    agent_b = by_id[match["b_id"]]
                    tasks.append({
                        "deck_ids_a": list(agent_a["deck_ids"]),
                        "deck_ids_b": list(agent_b["deck_ids"]),
                        "a_is_first": match["a_is_first"],
                        "seed": match["seed"],
                        "record": bool(match["featured"]),
                        "player_names": (
                            [agent_a["name"], agent_b["name"]]
                            if match["a_is_first"]
                            else [agent_b["name"], agent_a["name"]]),
                    })
                try:
                    # 線LW255：pool.map 原整批打完才看停止；
                    # 改逐局 async 輪詢，停止即 terminate，
                    # 已完成局照計、未完成不計
                    _async = [pool.apply_async(
                        _sandbox_game_task, (t,)) for t in tasks]
                    _done = {}
                    while len(_done) < len(_async):
                        if should_stop is not None and should_stop():
                            stopped = True
                            break
                        _progress = False
                        for _i, _ar in enumerate(_async):
                            if _i not in _done and _ar.ready():
                                _done[_i] = _ar.get()
                                _progress = True
                        if not _progress:
                            time.sleep(0.05)
                    if stopped:
                        try:
                            pool.terminate()
                            pool.join()
                        except Exception:
                            pass
                        pool = None
                        _idx = sorted(_done)
                        batch = [batch[i] for i in _idx]
                        results = [_done[i] for i in _idx]
                        log("[天梯沙盒] 已要求停止：平行批次"
                            f"未完成 {len(tasks) - len(_idx)} "
                            "局不計，已完成局進度保存")
                    else:
                        results = [_done[i]
                                   for i in range(len(tasks))]
                except Exception as e:
                    # 本批改單程序重打（同種子結果不變），
                    # 之後整輪降級，不假裝平行成功
                    parallel_fallback = (
                        f"平行打局失敗（{e}），降級單程序")
                    log(f"[天梯沙盒] 警告：{parallel_fallback}")
                    try:
                        pool.terminate()
                        pool.join()
                    except Exception:
                        pass
                    pool = None
                    parallel_mode = "sequential"
                    workers_effective = 1
                    results = None
            if results is None:
                results = []
                for match in batch:
                    if should_stop is not None and should_stop():
                        stopped = True
                        break
                    agent_a = by_id[match["a_id"]]
                    agent_b = by_id[match["b_id"]]
                    replay = None
                    if match["featured"] and using_default_play:
                        from sandbox_replay import record_game
                        cards = getattr(db, "cards", db)
                        player_names = (
                            [agent_a["name"], agent_b["name"]]
                            if match["a_is_first"]
                            else [agent_b["name"], agent_a["name"]])
                        outcome, replay = record_game(
                            agent_a["deck_ids"], agent_b["deck_ids"],
                            cards, pol,
                            a_is_first=match["a_is_first"],
                            seed=match["seed"],
                            meta={"player_names": player_names})
                    else:
                        played = play_fn(
                            agent_a, agent_b, match["a_is_first"],
                            match["seed"])
                        if isinstance(played, tuple) \
                                and len(played) == 2:
                            outcome, replay = played
                        else:
                            outcome = played
                    results.append((outcome, replay))
                batch = batch[:len(results)]
            # 線B17：結果筆數與賽程不符原 zip 靜默丟局
            # 且 index 照跳過未打局，CR/局數與賽程脫節。
            if len(results) != len(batch):
                raise ValueError(
                    f"沙盒對局結果 {len(results)} 筆 != "
                    f"賽程 {len(batch)} 局，拒絕套用")
            for match, (outcome, replay) in zip(batch, results):
                agent_a = by_id[match["a_id"]]
                agent_b = by_id[match["b_id"]]
                featured = bool(match["featured"])
                cr_before = (_safe_float(agent_a.get("cr"), INITIAL_CR),
                             _safe_float(agent_b.get("cr"), INITIAL_CR))
                # 線B17：outcome None/NaN/壞值原崩潰或誤判
                # 和局污染 CR，改明示跳過該局不記錄。
                # 線AS254：bool 原 float(True)=1 被當勝場，
                # 與 _record_result 拒 bool 口徑不一致，跳過。
                if isinstance(outcome, bool):
                    _oc = float("nan")
                else:
                    try:
                        _oc = float(outcome)
                    except (TypeError, ValueError):
                        _oc = float("nan")
                if _oc != _oc or abs(_oc) == float("inf"):
                    log("[天梯沙盒] 警告：對局結果無效"
                        f"（{outcome!r}），該局不記錄 CR")
                    continue
                outcome = 1 if _oc > 0 else -1 if _oc < 0 else 0
                first_agent = agent_a if match["a_is_first"] else agent_b
                first_agent["first_games"] = max(
                    0, _safe_int(first_agent.get("first_games"))) + 1
                if (match["a_is_first"] and outcome > 0) or \
                        (not match["a_is_first"] and outcome < 0):
                    first_agent["first_wins"] = max(
                        0, _safe_int(first_agent.get("first_wins"))) + 1
                delta = _record_result(agent_a, agent_b, outcome)
                if featured and isinstance(replay, dict) \
                        and replay.get("steps") is not None:
                    from sandbox_replay import replay_id, score_replay
                    champions_in = [a["name"] for a in (agent_a, agent_b)
                                    if a["id"] in champion_ids]
                    replay = dict(replay)
                    meta = dict(replay.get("meta") or {})
                    meta.update({
                        "round": round_no,
                        "agent_a_id": agent_a["id"],
                        "agent_b_id": agent_b["id"],
                        "agent_a_name": agent_a["name"],
                        "agent_b_name": agent_b["name"],
                        "class_a_name": agent_a.get("class_name"),
                        "class_b_name": agent_b.get("class_name"),
                        "cr_a": round(cr_before[0], 1),
                        "cr_b": round(cr_before[1], 1),
                        "cr_a_after": round(float(agent_a["cr"]), 1),
                        "cr_b_after": round(float(agent_b["cr"]), 1),
                        "cr_delta_a": round(float(delta), 1),
                        "featured": True,
                        "overall_champion": overall_top_id in (
                            agent_a["id"], agent_b["id"]),
                        "featured_reason": (
                            "冠軍對局（" + "、".join(champions_in)
                            + " 為職業第1名）"),
                    })
                    replay["meta"] = meta
                    replay.setdefault("player_names", (
                        [agent_a["name"], agent_b["name"]]
                        if match["a_is_first"]
                        else [agent_b["name"], agent_a["name"]]))
                    replay["id"] = replay_id(replay)
                    replay["score"] = score_replay(replay)
                    replay_candidates.append(replay)
                games_played += 1
                state["total_games"] = int(
                    state.get("total_games") or 0) + 1
            index += len(batch)
            if stopped:
                break
    finally:
        if pool is not None:
            try:
                pool.close()
                pool.join()
            except Exception:
                try:
                    pool.terminate()
                    pool.join()
                except Exception:
                    pass
    # Step60：精選回放每輪保留前幾局並存檔（半輪停止照存）
    replay_candidates.sort(
        key=lambda r: float(r.get("score") or 0), reverse=True)
    kept_replays = replay_candidates[
        :max(0, int(replay_limit_per_round))]
    replay_store_path = None
    if kept_replays and base_dir is not None:
        try:
            from sandbox_replay import append_replays, replay_path
            append_replays(kept_replays, base_dir=base_dir,
                           limit=replay_store_limit)
            replay_store_path = replay_path(base_dir)
        except OSError as e:
            log(f"[天梯沙盒] 警告：對局回放存檔失敗：{e}")
    if kept_replays:
        log(f"[天梯沙盒] 記錄冠軍/精選對局回放 "
            f"{len(kept_replays)} 局（本輪候選 "
            f"{len(replay_candidates)} 局，UI 沙盒分頁可逐步回放）")
    # Step78：模型對局樣本抽樣存入回饋 buffer（半輪停止
    # 已打局數照存）；貪婪/注入策略不產生訓練樣本。
    training_store = {"ok": True, "added": 0, "total": 0,
                      "path": None, "error": None}
    training_samples_weak_stored = 0  # 線KW255-A
    if model_evaluator is not None and collect_training \
            and training_samples_all:
        cap = max(0, int(training_samples_per_round or 0))
        sampled = training_samples_all
        _sampled_weak = training_sample_weak_all
        if cap and len(sampled) > cap:
            from shared_model import weighted_sample_indices as _wsi2
            _keep = _wsi2(training_sample_weights_all, cap, rng=rng)
            sampled = [sampled[i] for i in _keep]
            _sampled_weak = [_sampled_weak[i] for i in _keep]
        elif not cap:
            sampled = []
            _sampled_weak = []
        training_samples_weak_stored = int(sum(_sampled_weak))
        if sampled:
            from shared_model import append_training_samples
            training_store = append_training_samples(
                sampled, base_dir=base_dir,
                metadata={
                    "source": "ladder_sandbox",
                    "round": round_no,
                    "model_fingerprint": (shared_info or {}).get(
                        "fingerprint"),
                    "weights_path": weights_path,
                    # 線KW255-A：弱套加權與分布入 metadata
                    # （schema 不變，僅 meta 欄位）
                    "weak_deck_weight": _weak_cfg["weight"],
                    "weak_samples_stored": (
                        training_samples_weak_stored),
                    "weak_samples_collected": (
                        training_samples_weak_collected),
                    "device": (shared_info or {}).get("device")},
                rng=rng)
            if training_store.get("ok"):
                # append 截斷時 added 可能少於 sampled，
                # 弱套存入數不超過實際存入數
                training_samples_weak_stored = min(
                    training_samples_weak_stored,
                    int(training_store.get("added") or 0))
                log("[天梯沙盒] 共用模型回饋樣本：本輪收集 "
                    f"{training_samples_collected_total} 筆、抽樣存入 "
                    f"{training_store['added']} 筆"
                    f"（buffer 共 {training_store['total']} 筆，"
                    "針對性訓練將混入更新）")
                # 線KW255-A：弱套樣本分布明示（收集->存入）
                _wc = training_samples_weak_collected
                _ws = training_samples_weak_stored
                log("[天梯沙盒] 弱套樣本分布：收集 "
                    f"{_wc}/{training_samples_collected_total} 筆"
                    f"（{_wc / max(1, training_samples_collected_total):.1%}）"
                    f"→ 存入 {_ws}/{training_store['added']} 筆"
                    f"（{_ws / max(1, int(training_store['added'] or 0)):.1%}；"
                    f"加權 x{_weak_cfg['weight']:.2f}）")
                if stopped or (should_stop is not None
                               and should_stop()):
                    # 線LW255：停止時樣本已存 buffer，
                    # 跳過參數更新快速結束（下輪照訓）
                    log("[天梯沙盒] 已要求停止：樣本已存 "
                        "buffer，跳過本輪參數更新")
                    _tr = {"ok": False,
                           "error": "使用者停止，跳過參數更新"}
                else:
                    from shared_model import train_on_sandbox_buffer
                    _tr = train_on_sandbox_buffer(base_dir=base_dir, weights_path=weights_path)
                log("[天梯沙盒] 模型參數更新：" + (f"{_tr['steps']}步 loss={_tr['loss']} policy={_tr.get('policy_loss')} value={_tr.get('value_loss')} entropy={_tr.get('train_entropy')} AWR-ESS={_tr.get('awr_ess')} valueEV={_tr.get('value_ev')} card_id={_tr.get('card_id_enabled')}(unknown率{_tr.get('card_id_unknown_rate')},殘差norm中位{_tr.get('card_id_residual_median')}) evo_order={_tr.get('evo_order_relabel')} order_relabel={_tr.get('order_relabel')} kl錨={_tr.get('kl_anchor_loss')}(coef={_tr.get('kl_anchor_coef')}) pass_ul={_tr.get('pass_unlikelihood')}(率={_tr.get('pass_sample_rate')}) outcome_aux={_tr.get('outcome_aux_loss')} brier={_tr.get('win_pred_brier')} ent_coef={_tr.get('entropy_coef')} 變化={_tr['param_delta']} 指紋{_tr['fingerprint_before']}→{_tr['fingerprint_after']}" if _tr.get("ok") else f"未更新 {_tr.get('error')}"))
                if _tr.get("ok"):
                    # 模型D2：訓練已更新權重，state/summary 指紋
                    # 須同步新指紋（原留舊指紋，sync 誤判未變
                    # 不壓縮 CR、回報指紋與實際權重不符）
                    if shared_info is not None and _tr.get(
                            "fingerprint_after"):
                        shared_info = {**shared_info,
                                       "fingerprint": _tr[
                                           "fingerprint_after"]}
                    from shared_model import training_health as _th2
                    _h2 = _th2(_tr, value_ev=_tr.get("value_ev"), sandbox_mode=mode)
                    if not _h2["ok"]:
                        log("[監控警戒] " + "；".join(_h2["alerts"]))
            else:
                log("[天梯沙盒] 警告：回饋樣本存檔失敗："
                    f"{training_store.get('error')}")
    if model_evaluator is not None:
        state["shared_model"] = {
            **dict(state.get("shared_model") or {}),
            "fingerprint": (shared_info or {}).get("fingerprint"),
            "device": (shared_info or {}).get("device"),
            "policy_mode": "model",
            "weights_path": weights_path,
            "last_round": round_no}
    from sandbox_replay import replay_summary
    summary = {"ok": True, "round": round_no,
               "sandbox_mode": mode,
               "sandbox_mode_label": sandbox_mode_label(mode),
               "games": games_played,
               "scheduled_games": len(schedule),
               "stopped": stopped,
               "pre_refilled": pre_refill["added"],
               "eliminated": [], "refilled": [],
               "replays": kept_replays,
               "replay_summaries": [replay_summary(r)
                                    for r in kept_replays],
               "replays_recorded": len(kept_replays),
               "replay_store_path": replay_store_path,
               "warnings": list(pre_refill["warnings"]),
               "workers_requested": workers_requested,
               "workers_effective": workers_effective,
               "parallel_mode": parallel_mode,
               "parallel_fallback": parallel_fallback,
               "policy_mode_requested": policy_mode_requested,
               "policy_mode_effective": policy_mode_effective,
               "model_device": (shared_info or {}).get("device"),
               "model_weights_loaded": bool(
                   (shared_info or {}).get("weights_loaded")),
               "model_fingerprint": (shared_info or {}).get(
                   "fingerprint"),
               "model_fallback": model_fallback,
               "model_weights_path": weights_path,
               "model_batch_size": model_batch,
               "evaluator_calls": batch_stats["evaluator_calls"],
               "states_evaluated": batch_stats["states_evaluated"],
               "avg_batch_size": (
                   round(batch_stats["states_evaluated"]
                         / batch_stats["evaluator_calls"], 2)
                   if batch_stats["evaluator_calls"] else 0.0),
               "training_samples_collected":
                   training_samples_collected_total,
               "training_samples_stored":
                   int(training_store.get("added") or 0),
               "training_buffer_total":
                   int(training_store.get("total") or 0),
               "training_buffer_path": training_store.get("path"),
               # 線KW255-A
               "weak_deck_weight": _weak_cfg["weight"],
               "weak_deck_slugs": list(_weak_cfg["slugs"]),
               "weak_agents": _weak_agents,
               "training_samples_weak_collected": (
                   training_samples_weak_collected),
               "training_samples_weak_stored": (
                   training_samples_weak_stored),
               "roster_counts": roster_counts(state)}
    if stopped:
        log(f"[天梯沙盒] 第 {round_no} 輪中途停止"
            f"（已打 {games_played}/{len(schedule)} 局），"
            "本輪不淘汰，進度已保存可續跑")
        state.setdefault("history", []).append(
            {"round": round_no, "games": games_played,
             "stopped": True, "eliminated": [], "refilled": []})
    else:
        state["round"] = round_no
        outcome = eliminate_and_refill(
            state, db, meta_pool=meta_pool,
            agents_per_class=agents_per_class,
            elimination_cr=elimination_cr, min_games=min_games,
            max_per_class=max_eliminations_per_class, rng=rng,
            base_dir=base_dir, sandbox_mode=mode,
            copies_per_deck=copies_per_deck)
        summary["eliminated"] = outcome["eliminated"]
        summary["refilled"] = outcome["refilled"]
        summary["warnings"] += outcome["warnings"]
        summary["roster_counts"] = outcome["roster_counts"]
        top = leaderboard(state, limit=1)
        summary["top_agent"] = top[0] if top else None
        state.setdefault("history", []).append({
            "round": round_no, "games": games_played,
            "stopped": False,
            "eliminated": [e["name"] for e in outcome["eliminated"]],
            "refilled": [r["name"] for r in outcome["refilled"]],
            "top_agent": (top[0]["name"] if top else None),
            "top_cr": (top[0]["cr"] if top else None)})
        log(f"[天梯沙盒] 第 {round_no} 輪完成"
            f"（{sandbox_mode_label(mode)}）：{games_played} 局，"
            f"淘汰 {len(outcome['eliminated'])} 名、"
            f"填補 {len(outcome['refilled'])} 名新 AI，"
            f"名單 {sum(outcome['roster_counts'].values())} 名")
        for record in outcome["eliminated"]:
            log(f"[天梯沙盒] 淘汰：{record['class_name']} "
                f"{record['name']}（CR {record['cr']:.0f}、"
                f"{record['wins']}勝{record['losses']}敗）")
        for record in outcome["refilled"]:
            log(f"[天梯沙盒] 新 AI 填補：{record['class_name']} "
                f"{record['name']}（{record['origin_label']}，"
                "CR 1500 重新定位）")
    del state["history"][:-HISTORY_LIMIT]
    return summary


# ------------------------------------------------------------------
# 排行榜與顯示
# ------------------------------------------------------------------

def _agent_summary(agent, all_crs=None) -> dict:
    from ladder_cr import tier_of
    return {
        "id": agent.get("id"), "name": agent.get("name"),
        "class_id": _safe_int(agent.get("class_id")),
        "class_name": agent.get("class_name") or CLASS_NAMES_ZH.get(
            _safe_int(agent.get("class_id")), "?"),
        "archetype": agent.get("archetype"),
        "slug": agent.get("slug"),
        "origin": agent.get("origin"),
        "origin_label": origin_label(agent),
        "origin_color": origin_color(agent.get("origin")),
        "parent_names": list(agent.get("parent_names") or []),
        "generation": _safe_int(agent.get("generation")),
        "fingerprint": agent.get("fingerprint"),
        "baseline_id": agent.get("baseline_id"),
        "baseline_name": agent.get("baseline_name"),
        "deck_diff": agent.get("deck_diff"),
        "deck_diff_size": deck_diff_size(agent.get("deck_diff")),
        "cr": round(_safe_float(agent.get("cr"), INITIAL_CR), 1),
        # Step65：Beyond 需全體前 5%，以全體 AI CR 判定
        "tier": tier_of(_safe_float(agent.get("cr"), INITIAL_CR),
                        all_crs),
        "games": max(0, _safe_int(agent.get("games"))),
        "wins": max(0, _safe_int(agent.get("wins"))),
        "losses": max(0, _safe_int(agent.get("losses"))),
        "draws": max(0, _safe_int(agent.get("draws"))),
        "winrate": agent_winrate(agent),
        "created_round": _safe_int(agent.get("created_round")),
    }


def leaderboard(state, class_id=None, limit=None) -> list:
    """排行榜：CR 高到低（同分勝率、局數），附名次。

    Beyond 以全體牌組（所有職業）前 5% 判定，職業篩選
    時仍用全體 CR，不因只看單職業而灌水。
    """
    agents = [a for a in (state or {}).get("agents") or []
              if isinstance(a, dict)]
    all_crs = [_safe_float(a.get("cr"), INITIAL_CR) for a in agents]
    rows = [_agent_summary(a, all_crs)
            for a in agents
            if class_id is None
            or _safe_int(a.get("class_id")) == _safe_int(class_id, -1)]
    rows.sort(key=lambda r: (r["cr"], r["winrate"] or 0, r["games"]),
              reverse=True)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    if limit is None:
        return rows
    # 線B24：負 limit 原 rows[:-1] 幾乎全回、inf 崩潰
    return rows[:max(0, _safe_int(limit, len(rows)))]



def meta_deck_standings(state) -> list:
    """線KU255 主流專用按套牌彙總：14 套平均 CR/總勝率排序。

    每套多副本（線KR255）逐名排名前段常被同一套牌副本
    洗版（Nai 截圖前 6 名全 Midrange Abysscraft 副本，
    「有點偏科」），看不出套牌強弱。依 archetype（slug
    優先）彙總代表副本：平均/最高/最低 CR、副本數、
    總勝-敗-和/局數/總勝率（勝+0.5和）/局數，副本明細
    附 copies（CR 高到低）供 UI 展開。只彙總
    origin=representative，非代表（變體/匯入混入）不計；
    排序平均 CR 高到低，同分總勝率、總局數。
    """
    agents = [a for a in (state or {}).get("agents") or []
              if isinstance(a, dict)
              and a.get("origin") == "representative"]
    all_crs = [_safe_float(a.get("cr"), INITIAL_CR)
               for a in (state or {}).get("agents") or []
               if isinstance(a, dict)]
    groups = {}
    for agent in agents:
        key = (str(agent.get("slug") or "")
               or str(agent.get("archetype") or "")
               or str(agent.get("name") or "未知套牌"))
        groups.setdefault(key, []).append(agent)
    rows = []
    for key, members in groups.items():
        copies = [_agent_summary(a, all_crs) for a in members]
        copies.sort(key=lambda r: (r["cr"], r["winrate"] or 0,
                                   r["games"]), reverse=True)
        crs = [r["cr"] for r in copies]
        wins = sum(r["wins"] for r in copies)
        losses = sum(r["losses"] for r in copies)
        draws = sum(r["draws"] for r in copies)
        games = sum(r["games"] for r in copies)
        first = copies[0]
        rows.append({
            "archetype": first.get("archetype") or key,
            "slug": first.get("slug") or key,
            "class_id": first.get("class_id"),
            "class_name": first.get("class_name"),
            "copies_count": len(copies),
            "avg_cr": round(sum(crs) / len(crs), 1) if crs else 0.0,
            "best_cr": max(crs) if crs else 0.0,
            "worst_cr": min(crs) if crs else 0.0,
            "wins": wins, "losses": losses, "draws": draws,
            "games": games,
            "winrate": (round(min(1.0, max(
                0.0, (wins + 0.5 * draws) / games)), 4)
                if games > 0 else None),
            "copies": copies,
        })
    rows.sort(key=lambda r: (r["avg_cr"], r["winrate"] or 0,
                             r["games"]), reverse=True)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    return rows


def user_deck_rankings(state, user_decks=None) -> list:
    """Step131 匯入牌組排名：勾選匯入逐套名次/CR/段位/勝率。

    以指紋對應現役 user_imported agent；同指紋多套共用
    同一名次。未進名單/無資料明示 in_roster=False。
    """
    rows = leaderboard(state)
    by_fp = {r.get("fingerprint"): r for r in rows
             if r.get("origin") == "user_imported"}
    out = []
    decks = user_decks
    if decks is None:
        decks = [{"name": r["name"], "deck_ids": r.get("deck_ids")}
                 for r in rows if r.get("origin") == "user_imported"]
    for deck in decks or []:
        if not isinstance(deck, dict):
            continue
        ids = deck.get("deck_ids") or []
        if isinstance(ids, (str, bytes)):
            ids = []
        fp = deck_fingerprint(ids) if len(ids) == 40 else None
        row = by_fp.get(fp)
        if row is None:
            out.append({"name": str(deck.get("name") or "匯入牌組"),
                        "in_roster": False, "rank": None,
                        "cr": None, "tier": "-", "winrate": None,
                        "wins": 0, "losses": 0, "draws": 0,
                        "games": 0, "origin_color": "#ffd54d"})
        else:
            out.append({**row, "name": str(deck.get("name")
                        or row["name"]), "in_roster": True})
    out.sort(key=lambda r: (r["rank"] is None, r["rank"] or 9999))
    return out


def best_by_winrate(state, min_games=MIN_GAMES_BEFORE_ELIMINATION,
                    limit=10) -> list:
    """勝率最高變體（須打滿 min_games，避免小樣本灌水）。"""
    rows = [r for r in leaderboard(state)
            if r["games"] >= max(0, _safe_int(
                min_games, MIN_GAMES_BEFORE_ELIMINATION))
            and r["winrate"] is not None]
    rows.sort(key=lambda r: (r["winrate"], r["cr"]), reverse=True)
    return rows[:max(0, _safe_int(limit, len(rows)))]


def cr_class_distribution(state, threshold=CR_PIE_THRESHOLD) -> dict:
    """最終 CR>threshold 的職業分布（圓餅圖資料，純函式）。

    嚴格大於門檻；每職業都列（含 0 名），附佔比、顏色、
    該職業現役總數與最高 CR。無人達標時 total=0 明示，
    不捏造比例。
    """
    threshold = _safe_float(threshold, CR_PIE_THRESHOLD)
    agents = [a for a in (state or {}).get("agents") or []
              if isinstance(a, dict)]
    slices = []
    total = 0
    for class_id in CLASS_IDS:
        roster = [a for a in agents
                  if _safe_int(a.get("class_id")) == class_id]
        qualified = [a for a in roster
                     if _safe_float(a.get("cr"), INITIAL_CR)
                     > threshold]
        total += len(qualified)
        slices.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES_ZH[class_id],
            "count": len(qualified),
            "roster_count": len(roster),
            "color": CLASS_COLORS[class_id],
            "max_cr": round(max(
                [_safe_float(a.get("cr"), INITIAL_CR)
                 for a in roster],
                default=0.0), 1),
            "share": 0.0,
            "percent": 0.0,
        })
    for item in slices:
        if total:
            item["share"] = item["count"] / total
            item["percent"] = round(item["share"] * 100, 1)
    return {"threshold": threshold, "total": total,
            "agent_total": len(agents), "slices": slices,
            "round": _safe_int((state or {}).get("round"))}


def format_cr_class_distribution(state=None, distribution=None,
                                 threshold=CR_PIE_THRESHOLD) -> str:
    """CR>門檻職業圓餅圖的文字圖例（UI 圖旁/CLI 共用）。"""
    if distribution is None:
        distribution = cr_class_distribution(state, threshold)
    threshold = float(distribution.get("threshold", threshold))
    total = int(distribution.get("total") or 0)
    lines = [f"最終 CR>{threshold:.0f} 職業分布："
             f"共 {total} 名"
             f"（現役 {int(distribution.get('agent_total') or 0)} 名）"]
    if not total:
        lines.append(
            f"  目前尚無 AI 的 CR 超過 {threshold:.0f}，"
            "圓餅圖暫無資料；繼續推演後再看。")
        for item in distribution.get("slices") or []:
            lines.append(
                f"  {item['class_name']}：0 名"
                f"（最高 CR {item['max_cr']:.0f}）")
        return "\n".join(lines)
    for item in distribution.get("slices") or []:
        bar = "█" * int(round(item["share"] * 20))
        lines.append(
            f"  {item['class_name']}：{item['count']} 名"
            f"（{item['percent']:.1f}%）{bar}")
    return "\n".join(lines)


def _format_row(row) -> str:
    wr = ("n/a" if row["winrate"] is None
          else f"{row['winrate'] * 100:.1f}%")
    return (f"{row['rank']:>2}. [{row['class_name']}] {row['name']}"
            f"（{row['origin_label']}）CR {row['cr']:.0f}"
            f"（{row['tier']}）勝率 {wr}"
            f"（{row['wins']}勝{row['losses']}敗{row['draws']}和，"
            f"{row['games']} 局）")


def format_leaderboard(state, top_n=20, per_class_top=3) -> str:
    """排行榜文字（UI/CLI 共用純函式）。"""
    state = state or {}
    counts = roster_counts(state)
    total = sum(counts.values())
    lines = [
        f"天梯沙盒排行榜：第 {max(0, _safe_int(state.get('round')))} 輪，"
        f"累計 {max(0, _safe_int(state.get('total_games')))} 局，"
        f"現役 {total} 名 AI（每職業 "
        + "、".join(f"{CLASS_NAMES_ZH[cid]} {counts[cid]}"
                    for cid in CLASS_IDS) + "）"]
    rows = leaderboard(state, limit=top_n)
    if not rows:
        if total:
            lines.append("排行榜顯示上限為 0，未顯示任何 AI。")
        else:
            lines.append("尚無沙盒 AI：啟動天梯沙盒後自動建立"
                         "（需先 build-meta 填滿主流構築）。")
        return "\n".join(lines)
    lines.append(f"全體前 {len(rows)} 名：")
    lines.extend("  " + _format_row(r) for r in rows)
    lines.append("各職業前 "
                 f"{max(0, _safe_int(per_class_top, 3))} 名：")
    for class_id in CLASS_IDS:
        class_rows = leaderboard(state, class_id=class_id,
                                 limit=per_class_top)
        if not class_rows:
            lines.append(f"  [{CLASS_NAMES_ZH[class_id]}] 無 AI")
            continue
        for row in class_rows:
            lines.append("  " + _format_row(row))
    best = best_by_winrate(state, limit=5)
    if best:
        lines.append("勝率最高（打滿 "
                     f"{MIN_GAMES_BEFORE_ELIMINATION} 局）：")
        for row in best:
            wr = row["winrate"] * 100
            lines.append(
                f"  [{row['class_name']}] {row['name']} "
                f"勝率 {wr:.1f}%（{row['games']} 局，"
                f"CR {row['cr']:.0f}）")
    eliminated = state.get("eliminated") or []
    if eliminated:
        lines.append(f"累計淘汰 {len(eliminated)} 名，最近淘汰：")
        for record in eliminated[-5:]:
            lines.append(
                f"  [{record.get('class_name')}] {record.get('name')}"
                f"（第 {record.get('eliminated_round')} 輪，"
                f"CR {float(record.get('cr') or 0):.0f}，"
                f"{record.get('wins')}勝{record.get('losses')}敗）")
    strategy = ("共用模型" if (state.get("shared_model") or {})
                .get("policy_mode") == "model" else "貪婪策略")
    lines.append(f"註：CR/勝率為{strategy}自我對局相對指標，"
                 "非實戰勝率；局數少時噪音大。")
    return "\n".join(lines)



def class_champions(state, db=None, sandbox_mode=None) -> list:
    """各職業第 1 名構築（CR 最高）：含勝率/CR 與卡名清單。

    deck_content 依費用->卡名排序、同卡合併張數，卡名
    中文優先（name/card_name/name_ja），卡池查無明示
    card_id 不捏造卡名。無 AI 的職業不列（不假裝冠軍）。
    線KX255：meta_only 只在 14 套主流代表中挑冠軍，
    狀態混入變體/匯入亦排除（Nai 截圖主流專用下
    第1名構築仍顯示新變體）；模式未給時讀 state 欄位。
    """
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else (state or {}).get("sandbox_mode"))
    cards = getattr(db, "cards", db) or {}
    champions = []
    agents = {(a.get("id")): a
              for a in (state or {}).get("agents") or []}
    for class_id in CLASS_IDS:
        rows = leaderboard(state, class_id=class_id)
        if mode == SANDBOX_MODE_META_ONLY:
            rows = [r for r in rows
                    if r.get("origin") == "representative"]
        if not rows:
            continue
        row = rows[0]
        agent = agents.get(row["id"]) or {}
        counts = Counter(map(str, agent.get("deck_ids") or []))
        content = []
        for cid, qty in counts.items():
            card = cards.get(cid) or {}
            name = (card.get("name") or card.get("card_name")
                    or card.get("name_ja") or cid)
            try:
                cost = int(card.get("cost") or 0)
            except (TypeError, ValueError):
                cost = 0
            content.append({"card_id": cid, "name": str(name),
                            "cost": cost, "count": int(qty)})
        content.sort(key=lambda e: (e["cost"], e["name"]))
        champion = dict(row)
        champion["deck_ids"] = list(agent.get("deck_ids") or [])
        champion["deck_content"] = content
        champions.append(champion)
    return champions


def format_class_champions(state=None, db=None,
                           champions=None,
                           sandbox_mode=None) -> str:
    """各職業第 1 名構築展示（好讀版：分段標題、依費用合併）。

    每職業一段：標題列（構築名/來源）、成績列（CR/段位/
    勝率/勝敗）、母體（若有）、構築依費用分組列出卡名×張數。
    線KX255：meta_only 標題明示僅 14 套主流代表、無變體，
    傳入的 champions 混入非代表亦過濾，不顯示變體構築。
    """
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else (state or {}).get("sandbox_mode"))
    if champions is None:
        champions = class_champions(state, db=db,
                                    sandbox_mode=mode)
    elif mode == SANDBOX_MODE_META_ONLY:
        champions = [c for c in champions
                     if isinstance(c, dict)
                     and c.get("origin") == "representative"]
    if mode == SANDBOX_MODE_META_ONLY:
        lines = ["各職業第 1 名構築（主流專用：僅 14 套"
                 "主流代表，無變體；依目前 CR 排名）"]
    else:
        lines = ["各職業第 1 名構築（依目前 CR 排名）"]
    if not champions:
        lines.append("尚無沙盒 AI，無冠軍構築可展示。")
        return "\n".join(lines)
    for champion in champions:
        wr = ("n/a" if champion.get("winrate") is None
              else f"{champion['winrate'] * 100:.1f}%")
        lines.append("")
        lines.append(
            f"【{champion['class_name']}第 1 名】"
            f"{'★' if champion.get('origin') == 'user_imported' else ''}"
            f"{champion['name']}（{champion['origin_label']}）")
        lines.append(
            f"  CR {champion['cr']:.0f}（{champion['tier']}）｜"
            f"勝率 {wr}｜{champion['wins']} 勝 "
            f"{champion['losses']} 敗 {champion['draws']} 和"
            f"（共 {champion['games']} 局）")
        if mode != SANDBOX_MODE_META_ONLY:
            if champion.get("parent_names"):
                lines.append("  母體：" + "、".join(
                    champion["parent_names"]))
            lines.append(
                "  差異：" + format_deck_diff_vs_baseline(
                    champion, db=db))
        content = champion.get("deck_content") or []
        total_cards = sum(int(e.get("count") or 0) for e in content)
        lines.append(f"  構築（{total_cards} 張）：")
        by_cost = {}
        for entry in content:
            by_cost.setdefault(int(entry.get("cost") or 0),
                               []).append(entry)
        for cost in sorted(by_cost):
            cards = "、".join(
                f"{e['name']}×{e['count']}" for e in by_cost[cost])
            lines.append(f"    {cost} 費：{cards}")
    lines.append("")
    strategy = ("共用模型" if ((state or {}).get(
        "shared_model") or {}).get("policy_mode") == "model"
        else "貪婪策略")
    lines.append(f"註：冠軍為{strategy}自我對局相對指標，"
                 "未經實戰驗證。")
    return "\n".join(lines)

def format_sandbox_summary(result) -> str:
    result = result or {}
    if result.get("error"):
        lines = [f"天梯沙盒未完成：{result['error']}"]
        if result.get("guidance"):
            lines.append(f"引導：{result['guidance']}")
        return "\n".join(lines)
    # Step114E（P2-9）：elapsed_hours 為 None 或非數字時不
    # TypeError；缺值/異常顯示「—」，不捏造 0.00 耗時。
    # 線CM255：elapsed NaN/Inf 原 float() 成功印 nan/inf 小時；
    # bool/超大整數同屬壞值，異常顯示「—」不捏造。
    elapsed = result.get("elapsed_hours", 0)
    if isinstance(elapsed, bool):
        elapsed_text = "—"
    else:
        try:
            elapsed_value = float(elapsed)
        except (TypeError, ValueError, OverflowError):
            elapsed_text = "—"
        else:
            elapsed_text = (
                f"{elapsed_value:.2f} 小時"
                if elapsed_value == elapsed_value
                and abs(elapsed_value) != float("inf") else "—")
    lines = [
        f"天梯沙盒結束（模式："
        f"{result.get('sandbox_mode_label') or sandbox_mode_label(result.get('sandbox_mode'))}，"
        f"{result.get('stop_reason', '完成')}）："
        f"本段 {result.get('rounds_run', 0)} 輪、"
        f"{result.get('games_run', 0)} 局、"
        f"淘汰 {result.get('eliminated_total', 0)} 名、"
        f"填補 {result.get('refilled_total', 0)} 名新 AI、"
        f"耗時 {elapsed_text}"]
    if result.get("errors_recovered"):
        lines.append(
            f"推演中自動重試恢復 {result['errors_recovered']} 次"
            "（錯誤不停止整夜推演）")
    if result.get("workers_effective") is not None:
        lines.append(
            "同時打牌 worker："
            f"{format_sandbox_workers(result.get('workers_requested'))}"
            f"（實際 {result['workers_effective']} 局同時，"
            f"{result.get('parallel_mode') or 'sequential'}）"
            + (f"；{result['parallel_fallback']}"
               if result.get("parallel_fallback") else ""))
    if result.get("policy_mode_effective"):
        effective = result["policy_mode_effective"]
        if effective == "model":
            lines.append(
                "共用模型推演：與針對性訓練相同權重"
                f"（裝置 {result.get('model_device')}、指紋 "
                f"{result.get('model_fingerprint')}、平均批次 "
                f"{result.get('avg_batch_size')} 局）；回饋樣本"
                f"存入 {result.get('training_samples_stored', 0)} 筆"
                f"（buffer 共 {result.get('training_buffer_total', 0)}"
                " 筆，針對性訓練混入更新）")
        elif effective == "heuristic":
            lines.append(
                "推演策略：一步前瞻貪婪"
                + (f"（共用模型降級：{result['model_fallback']}）"
                   if result.get("model_fallback") else ""))
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    state = result.get("state") or {}
    lines.append(format_leaderboard(state))
    # Step64：推演最終 CR>1800 職業分布（圓餅圖文字圖例）
    lines.append(format_cr_class_distribution(
        state, distribution=result.get("cr_distribution")))
    # 推演結束展示各職業第 1 名構築（卡名清單/勝率/CR）
    lines.append(format_class_champions(
        state, champions=result.get("champions"),
        sandbox_mode=result.get("sandbox_mode")))
    if result.get("replays_recorded"):
        lines.append(
            f"本段記錄冠軍/精選對局回放 "
            f"{result['replays_recorded']} 局："
            "在 UI「6 天梯沙盒」分頁選對局逐步回放"
            "（手牌/場面/血量/PP 變化）。")
    state_rel = (META_ONLY_STATE_REL
                 if parse_sandbox_mode(
                     result.get("sandbox_mode"))
                 == SANDBOX_MODE_META_ONLY else STATE_REL)
    lines.append("詳細 log 見 data/ladder_sandbox_log.txt；"
                 f"狀態存 {state_rel}，中斷可續跑。")
    return "\n".join(lines)



# ------------------------------------------------------------------
# 現場推演展示（Step61）
# ------------------------------------------------------------------

def _is_meta_representative(agent) -> bool:
    """主流代表構築（14 套）：origin=representative。

    線KS255：主流專用現場推演/配對只選代表，不選匯入
    牌組（user_imported）與變體（generated_*/variant）。"""
    return isinstance(agent, dict) and \
        agent.get("origin") == "representative"


def _showcase_pair(state, sandbox_mode=None):
    """挑現場推演雙方：全體第 1 名 vs 次高且優先不同職業。

    線KS255：meta_only 只在主流代表中挑（狀態檔混入匯入/
    變體亦排除）；一般模式維持原行為。"""
    rows = leaderboard(state)
    if len(rows) < 2:
        return None
    by_id = {a["id"]: a for a in state.get("agents") or []
             if isinstance(a, dict) and a.get("id") is not None}
    # 線F33：無 id/壞名單排第一原整局展示失敗，跳過挑
    # 下一名有效 AI（同 id 只取首名避免自己打自己）。
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else (state or {}).get("sandbox_mode"))
    valid = []
    _seen = set()
    for row in rows:
        cand = by_id.get(row["id"])
        if mode == SANDBOX_MODE_META_ONLY and \
                not _is_meta_representative(cand):
            continue
        if cand is not None and row["id"] not in _seen:
            _seen.add(row["id"])
            valid.append(cand)
    if len(valid) < 2:
        return None
    top, rows = valid[0], [{"id": a["id"]} for a in valid]
    opponent = None
    for row in rows[1:]:
        cand = by_id.get(row["id"])
        if cand is not None and _safe_int(cand.get("class_id")) != \
                _safe_int(top.get("class_id")) and \
                cand.get("slug") != top.get("slug"):
            opponent = cand
            break
    if opponent is None:
        opponent = by_id.get(rows[1]["id"])
    if top is None or opponent is None:
        return None
    return top, opponent


def similar_cr_candidates(state, target_cr,
                          exclude_fingerprint=None,
                          window=100.0, min_candidates=3,
                          sandbox_mode=None):
    """Step160：相近段位候選（|CR 差| <= window）。

    候選不足 min_candidates 時逐步放寬窗寬（100→200→400→
    全部），回 (候選 agents, 實際窗寬)；排除同指紋牌組
    （不配到自己同一套）。純函式可單測。
    """
    # 線F33：CR 缺失/壞值原以 0 計或崩潰、target NaN 回空
    # 候選、負/NaN window 與壞 min_candidates 行為混亂；
    # 統一安全正規化（CR 回退起始分 1500 與排行榜一致）。
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else (state or {}).get("sandbox_mode"))
    agents = [a for a in (state or {}).get("agents") or []
              if isinstance(a, dict)
              and not (exclude_fingerprint
                       and a.get("fingerprint")
                       == exclude_fingerprint)
              # 線KS255：主流專用配對對手只選主流代表
              and (mode != SANDBOX_MODE_META_ONLY
                   or _is_meta_representative(a))]
    window = max(0.0, _safe_float(window, 100.0))
    target_cr = _safe_float(target_cr, INITIAL_CR)
    min_candidates = max(1, _safe_int(min_candidates, 3))
    if not agents:
        return [], window
    for width in (window, 200.0, 400.0, float("inf")):
        if width < window:
            continue
        cands = [a for a in agents
                 if abs(_safe_float(a.get("cr"), INITIAL_CR)
                        - target_cr) <= width]
        if len(cands) >= min_candidates or width == float("inf"):
            return cands, width
    return agents, float("inf")


def pick_random_similar_cr_opponent(state, target_cr, rng=None,
                                    exclude_fingerprint=None,
                                    sandbox_mode=None):
    """Step160：隨機挑一名相近段位對手。

    回 (agent, 窗寬, 候選數)；無候選回 (None, 窗寬, 0)。
    """
    rng = rng or random.Random()
    cands, width = similar_cr_candidates(
        state, target_cr, exclude_fingerprint=exclude_fingerprint,
        sandbox_mode=sandbox_mode)
    if not cands:
        return None, width, 0
    return rng.choice(cands), width, len(cands)


def format_showcase_summary(result) -> str:
    """現場推演一局的結果摘要（展示訓練成果用）。"""
    result = result if isinstance(result, dict) else {}
    if not result.get("ok"):
        lines = [f"現場推演未完成：{result.get('error', '未知錯誤')}"]
        if result.get("guidance"):
            lines.append(f"引導：{result['guidance']}")
        return "\n".join(lines)
    a = result.get("agent_a") if isinstance(
        result.get("agent_a"), dict) else {}
    b = result.get("agent_b") if isinstance(
        result.get("agent_b"), dict) else {}
    outcome = _safe_int(result.get("outcome"))
    verdict = (f"{a.get('name')} 勝" if outcome > 0 else
               f"{b.get('name')} 勝" if outcome < 0 else "和局")
    strategy = ("共用模型策略" if result.get(
        "policy_mode_effective") == "model"
        else "貪婪策略" + (
            f"（模型降級：{result['model_fallback']}）"
            if result.get("model_fallback") else ""))
    _mode_label = sandbox_mode_label(result.get("sandbox_mode"))
    lines = [
        f"現場推演一局（展示訓練成果，{_mode_label}，"
        f"雙方同{strategy}對局，不影響 CR/名單）：",
        f"  {a.get('class_name')} {a.get('name')}"
        f"（CR {_safe_float(a.get('cr'), INITIAL_CR):.0f}） vs "
        f"{b.get('class_name')} {b.get('name')}"
        f"（CR {_safe_float(b.get('cr'), INITIAL_CR):.0f}）",
        f"  結果：{verdict}，共 {result.get('turns')} 回合、"
        f"{result.get('steps')} 步；用下方上一步/下一步"
        "逐步看手牌、場面、血量與 PP 變化"
        "（雙方手牌全公開的上帝視角，模擬對局非實戰）。",
    ]
    match = result.get("match") if isinstance(
        result.get("match"), dict) else {}
    if match:
        if match.get("selected_cr_known"):
            _win = match.get("window", 0)
            _win_text = ("全部" if _win == float("inf")
                         else f"±{_safe_float(_win):.0f}")
            lines.append(
                f"  配對：選取牌組 CR "
                f"{_safe_float(match.get('target_cr'), INITIAL_CR):.0f}"
                f"，隨機相近段位對手（窗寬 {_win_text}，候選 "
                f"{match.get('candidates')} 名，CR 差 "
                f"{_safe_float(match.get('cr_diff')):.0f}）。")
        else:
            lines.append(
                "  配對：選取牌組尚無沙盒 CR 紀錄（段位未知），"
                f"以全體中位 CR "
                f"{_safe_float(match.get('target_cr'), INITIAL_CR):.0f} "
                f"隨機配相近段位對手（候選 "
                f"{match.get('candidates')} 名）。")
    if result.get("saved_path"):
        lines.append(f"  已存入回放檔：{result['saved_path']}")
    else:
        lines.append("  本局只在記憶體展示，未寫入回放檔。")
    return "\n".join(lines)


def run_showcase_game(db=None, meta_pool=None, state=None,
                      base_dir=None, seed=None, policy=None,
                      evaluator=None, save=False,
                      a_is_first=True, policy_mode="model",
                      selected_deck=None,
                      sandbox_mode=None) -> dict:
    """現場推演一局展示訓練成果（Step61）。

    以目前沙盒排行榜第 1 名對次高名（優先不同職業）
    即時打一局並回傳逐步回放供 UI 播放；不更新 CR/
    勝負統計/名單，預設不存檔（save=True 才存入
    data/sandbox_replays.json）。尚無沙盒狀態時以主流
    池前兩套構築建立臨時族群挑選（不寫沙盒狀態檔）。
    失敗明示 error/guidance，不捏造對局。
    線KS255：sandbox_mode=meta_only 讀主流專用狀態檔且
    雙方只選 14 套主流代表（不選匯入牌組/變體；選取匯入
    牌組配對時對手亦只選代表）；一般模式維持原行為。
    """
    mode = parse_sandbox_mode(
        sandbox_mode if sandbox_mode is not None
        else (state or {}).get("sandbox_mode"))
    result = {"ok": False, "outcome": 0, "replay": None,
              "agent_a": None, "agent_b": None, "turns": None,
              "steps": 0, "saved_path": None,
              "policy_mode_effective": None,
              "model_device": None, "model_fingerprint": None,
              "model_fallback": None, "match": None,
              "sandbox_mode": mode,
              "error": None, "guidance": None, "text": ""}
    if db is None:
        try:
            from module_1_database import CardDatabase
            db = CardDatabase()
        except Exception as e:
            result["error"] = f"卡池載入失敗：{e}"
            result["guidance"] = "請先跑 crawl / build-meta"
            result["text"] = format_showcase_summary(result)
            return result
    if state is None:
        state = load_state(base_dir, sandbox_mode=mode)
    if state is None or len(state.get("agents") or []) < 2:
        if meta_pool is None:
            from evolution import load_meta_pool
            meta_pool, _warnings = load_meta_pool(db)
        if not meta_pool or len(meta_pool) < 2:
            result["error"] = "尚無沙盒紀錄且主流池不足兩套構築"
            result["guidance"] = ("請先啟動天梯沙盒推演，"
                                  "或先 crawl + build-meta")
            result["text"] = format_showcase_summary(result)
            return result
        state, _info = create_sandbox_state(
            db, meta_pool=meta_pool, rng=random.Random(seed),
            sandbox_mode=mode)
    if selected_deck is not None:
        # Step160：選取已匯入牌組，隨機配相近段位對手。
        sel_ids = [str(i) for i in
                   (selected_deck.get("deck_ids") or [])]
        if len(sel_ids) != 40:
            result["error"] = (
                f"選取牌組須為 40 張（目前 {len(sel_ids)} 張）")
            result["guidance"] = "請先在匯入牌組分頁匯入完整牌組"
            result["text"] = format_showcase_summary(result)
            return result
        sel_fp = deck_fingerprint(sel_ids)
        agents = state.get("agents") or []
        if mode == SANDBOX_MODE_META_ONLY:
            agents = [a for a in agents
                      if _is_meta_representative(a)]
        matched = next((a for a in agents
                        if a.get("fingerprint") == sel_fp), None)
        if matched is not None:
            target_cr = float(matched.get("cr") or INITIAL_CR)
            cr_known = True
        elif agents:
            crs = sorted(float(a.get("cr") or 0) for a in agents)
            target_cr = crs[len(crs) // 2]
            cr_known = False
        else:
            target_cr, cr_known = INITIAL_CR, False
        opponent, width, cand_count = \
            pick_random_similar_cr_opponent(
                state, target_cr,
                rng=random.Random(seed),
                exclude_fingerprint=sel_fp,
                sandbox_mode=mode)
        if opponent is None:
            result["error"] = "尚無可配對的相近段位對手"
            result["guidance"] = "請先啟動天梯沙盒推演建立族群"
            result["text"] = format_showcase_summary(result)
            return result
        class_id = int(selected_deck.get("class_id")
                       or (matched or {}).get("class_id") or 0)
        agent_a = {
            "id": "selected_deck",
            "name": str(selected_deck.get("name")
                        or "選取的匯入牌組"),
            "class_id": class_id,
            "class_name": (selected_deck.get("class_name_zh")
                           or CLASS_NAMES_ZH.get(class_id, "?")),
            "archetype": str(selected_deck.get("name") or ""),
            "slug": None, "origin": "user_imported",
            "deck_ids": sel_ids, "fingerprint": sel_fp,
            "cr": target_cr if cr_known else 0,
            "games": 0, "wins": 0, "losses": 0, "draws": 0,
        }
        agent_b = opponent
        result["match"] = {
            "selected_name": agent_a["name"],
            "selected_cr_known": cr_known,
            "target_cr": round(target_cr, 1),
            "opponent_name": opponent.get("name"),
            "opponent_cr": round(
                float(opponent.get("cr") or 0), 1),
            "cr_diff": round(abs(
                float(opponent.get("cr") or 0) - target_cr), 1),
            "window": (width if width != float("inf") else 9999),
            "candidates": cand_count,
        }
    else:
        pair = _showcase_pair(state, sandbox_mode=mode)
        if pair is None:
            result["error"] = "沙盒 AI 不足 2 名，無法現場推演"
            result["guidance"] = "請先啟動天梯沙盒推演建立族群"
            result["text"] = format_showcase_summary(result)
            return result
        agent_a, agent_b = pair
    from sandbox_replay import (append_replays, record_game,
                                replay_id, replay_path)
    # Step78：展示局預設用共用模型（名實相符展示訓練成果），
    # 無權重明示降級貪婪；注入 policy 優先。
    from shared_model import (load_shared_evaluator,
                              make_model_greedy_policy,
                              parse_policy_mode)
    requested = parse_policy_mode(policy_mode)
    if policy is not None:
        pol = policy
        result["policy_mode_effective"] = "injected"
    elif requested == "model":
        shared = load_shared_evaluator(
            db, base_dir=base_dir, evaluator=evaluator)
        result["model_device"] = shared.get("device")
        result["model_fingerprint"] = shared.get("fingerprint")
        if shared.get("ok"):
            pol = make_model_greedy_policy(db, shared["evaluator"])
            result["policy_mode_effective"] = "model"
        else:
            from evolution import make_heuristic_greedy_policy
            pol = make_heuristic_greedy_policy()
            result["policy_mode_effective"] = "heuristic"
            result["model_fallback"] = shared.get(
                "fallback_reason")
    else:
        from evolution import _resolve_policy
        pol = _resolve_policy(db, evaluator=None)
        result["policy_mode_effective"] = "heuristic"
    cards = getattr(db, "cards", db)
    game_seed = (int(seed) if seed is not None
                 else random.randrange(2 ** 31))
    player_names = ([agent_a["name"], agent_b["name"]]
                    if a_is_first
                    else [agent_b["name"], agent_a["name"]])
    try:
        outcome, replay = record_game(
            agent_a["deck_ids"], agent_b["deck_ids"], cards, pol,
            a_is_first=a_is_first, seed=game_seed,
            meta={"player_names": player_names, "showcase": True,
                  "agent_a_id": agent_a["id"],
                  "agent_b_id": agent_b["id"],
                  "agent_a_name": agent_a["name"],
                  "agent_b_name": agent_b["name"],
                  "class_a_name": agent_a.get("class_name"),
                  "class_b_name": agent_b.get("class_name"),
                  "cr_a": round(float(agent_a.get("cr") or 0), 1),
                  "cr_b": round(float(agent_b.get("cr") or 0), 1),
                  "featured_reason": (
                      "選取匯入牌組配相近段位對手"
                      if selected_deck is not None
                      else "現場推演（展示訓練成果）"),
                  "match": result.get("match")})
    except Exception as e:
        result["error"] = f"現場推演失敗：{e}"
        result["guidance"] = "請確認卡池與主流構築完整後再試"
        result["text"] = format_showcase_summary(result)
        return result
    replay = dict(replay)
    replay.setdefault("player_names", player_names)
    replay["id"] = replay_id(replay)
    result.update({
        "ok": True, "outcome": int(outcome), "replay": replay,
        "agent_a": _agent_summary(agent_a),
        "agent_b": _agent_summary(agent_b),
        "turns": replay.get("turns"),
        "steps": len(replay.get("steps") or []),
    })
    if save:
        try:
            append_replays([replay], base_dir=base_dir)
            result["saved_path"] = replay_path(base_dir)
        except OSError as e:
            result["guidance"] = f"回放存檔失敗（展示不受影響）：{e}"
    result["text"] = format_showcase_summary(result)
    return result


# ------------------------------------------------------------------
# 整夜運行
# ------------------------------------------------------------------

def run_sandbox(db=None, meta_pool=None, hours=DEFAULT_HOURS,
                max_rounds=None,
                games_per_agent=DEFAULT_GAMES_PER_AGENT_PER_ROUND,
                agents_per_class=AGENTS_PER_CLASS,
                elimination_cr=ELIMINATION_CR,
                min_games=MIN_GAMES_BEFORE_ELIMINATION,
                max_eliminations_per_class=None,
                base_dir=None, seed=None, log_callback=None,
                progress_callback=None,
                should_stop=None, play_fn=None, policy=None,
                evaluator=None, clock=None, reset=False,
                record_replays=False,
                workers=DEFAULT_SANDBOX_WORKERS,
                sleeper=None, policy_mode="model",
                weights_path=None,
                model_batch_size=None, collect_training=True,
                training_samples_per_round=8192,
                sandbox_mode="general",
                weak_deck_config=None,
                copies_per_deck=None,
                alias_probe_persist=False) -> dict:
    """天梯沙盒整夜推演（同步，UI 放背景執行緒）。

    hours 為時長上限（預設 8 小時，睡覺運行）；max_rounds
    指定時跑滿輪數即停（hours<=0/None 時只看輪數）。
    既有狀態自動續跑（reset=True 先封存舊狀態再新建，
    不直接刪除）。每輪 checkpoint 原子寫入。
    Step114 C：progress_callback（可選，預設 None）為逐輪
    即時回報——每輪成功結束且 checkpoint 存檔後呼叫一次，
    payload 為 {round, round_games, rounds_run, games_run,
    total_games, eliminated_total, refilled_total,
    elapsed_hours, stopped}；回報只讀狀態、不改變對局邏輯、
    種子或計分，回報本身拋錯也不中斷沙盒。失敗重試的輪次
    不算完成、不回報（UI 輪詢仍為備援）。
    """
    # 提早停止診斷：預設 monotonic，牆鐘校時/睡眠喚醒
    # 的牆鐘跳變不吃掉時長上限（原 time.time，PC 睡眠
    # 期間牆鐘照走，醒來即達 deadline 提早結束）。
    clock = clock or time.monotonic
    # 線KQ255：模式決定狀態檔與名單規則，log/result 明示
    sandbox_mode = parse_sandbox_mode(sandbox_mode)
    result = {"ok": False, "stop_reason": None, "rounds_run": 0,
              "sandbox_mode": sandbox_mode,
              "sandbox_mode_label": sandbox_mode_label(sandbox_mode),
              "games_run": 0, "eliminated_total": 0,
              "refilled_total": 0, "replays_recorded": 0,
              "replay_summaries": [],
              "elapsed_hours": 0.0,
              "state": None, "leaderboard": [], "champions": [],
              "cr_distribution": None, "agents_per_class": None,
              "copies_per_deck": None,
              "workers_requested": None, "workers_effective": None,
              "parallel_mode": None, "parallel_fallback": None,
              "roster_adjustment": None,
              "policy_mode_requested": policy_mode,
              "policy_mode_effective": None,
              "model_device": None, "model_fingerprint": None,
              "model_fallback": None, "model_batch_size": None,
              "model_weights_path": None,
              "model_pre_backup": None,
              "evaluator_calls": 0, "states_evaluated": 0,
              "avg_batch_size": 0.0,
              "training_samples_collected": 0,
              "training_samples_stored": 0,
              "training_buffer_total": 0,
              "warnings": [], "errors_recovered": 0,
              "error": None, "guidance": None}
    try:
        # 線B24：inf/NaN 局數·輪數·時長原 OverflowError
        # 崩潰或 deadline 永不到達整夜不停
        if isinstance(games_per_agent, bool) or \
                _safe_int(games_per_agent, -1) < 0:
            raise ValueError("每輪局數須為正整數")
        games_per_agent = max(1, _safe_int(games_per_agent))
        agents_per_class = parse_agents_per_class(agents_per_class)
        if copies_per_deck is not None:
            copies_per_deck = parse_copies_per_deck(copies_per_deck)
        workers = parse_sandbox_workers(workers)
        from shared_model import parse_policy_mode
        policy_mode = parse_policy_mode(policy_mode)
        result["policy_mode_requested"] = policy_mode
        if isinstance(max_rounds, bool):
            # Step68: Qt clicked(False) 誤傳防護，bool 不是輪數，
            # 視為未指定（依時長無限運行到上限/使用者停止）
            max_rounds = None
        if max_rounds is not None:
            if _safe_int(max_rounds, -1) < 0:
                raise ValueError("最大輪數須為正整數")
            max_rounds = max(1, _safe_int(max_rounds))
        hours_value = None if hours is None else float(hours)
        if hours_value is not None and (
                hours_value != hours_value
                or abs(hours_value) == float("inf")):
            raise ValueError("時長上限須為有限數字")
        elimination_cr = _safe_float(elimination_cr, ELIMINATION_CR)
        min_games = max(0, _safe_int(
            min_games, MIN_GAMES_BEFORE_ELIMINATION))
    except (TypeError, ValueError, OverflowError) as e:
        result["error"] = str(e) or "時長/輪數/局數參數須為數字"
        return result
    if (hours_value is None or hours_value <= 0) \
            and max_rounds is None:
        result["error"] = "請指定時長上限（小時）或最大輪數"
        return result
    rng = random.Random(seed)

    def log(message):
        _append_log(base_dir, message)
        if log_callback is not None:
            log_callback(str(message))

    def report_in_progress(info):
        # 線LZ255：輪內即時進度推播 UI（原只逐輪回報，
        # 首批256局打完前 UI 恆顯示0局/速度0）
        if progress_callback is None:
            return
        try:
            progress_callback({
                "phase": "in_progress",
                "round": int(info.get("round") or 0),
                "round_games_done": int(
                    info.get("round_games_done") or 0),
                "round_games_total": int(
                    info.get("round_games_total") or 0),
                "active_games": int(
                    info.get("active_games") or 0),
                "decisions": int(info.get("decisions") or 0),
                "total_games": int(
                    state.get("total_games") or 0),
                "elapsed_hours": round(
                    max(0.0, clock() - start) / 3600.0, 4)})
        except Exception:
            pass

    def report_round_progress(summary):
        """Step114 C：逐輪回報（純回報，不動對局邏輯）。

        每輪成功結束且 checkpoint 存檔後呼叫一次；回報
        本身拋錯絕不中斷沙盒（與 log_callback 失敗同級
        待遇：靜默略過，沙盒繼續跑）。
        """
        if progress_callback is None:
            return
        try:
            progress_callback({
                "round": int(summary.get("round")
                             or state.get("round") or 0),
                "round_games": int(summary.get("games") or 0),
                "rounds_run": result["rounds_run"],
                "games_run": result["games_run"],
                "total_games": int(
                    state.get("total_games") or 0),
                "eliminated_total": result["eliminated_total"],
                "refilled_total": result["refilled_total"],
                "elapsed_hours": round(
                    max(0.0, clock() - start) / 3600.0, 4),
                "stopped": bool(summary.get("stopped")),
            })
        except Exception:
            pass  # 回報失敗不中斷沙盒

    if db is None:
        try:
            from module_1_database import CardDatabase
            db = CardDatabase()
        except Exception as e:
            result["error"] = f"卡池載入失敗：{e}"
            result["guidance"] = "請先跑 crawl / build-meta"
            return result
    if meta_pool is None:
        from evolution import load_meta_pool
        meta_pool, warnings = load_meta_pool(db)
        result["warnings"].extend(warnings)
    if not meta_pool:
        result["error"] = "主流池為空，無法建立天梯沙盒 AI"
        result["guidance"] = "請先 crawl + build-meta 填滿 deck_ids"
        return result

    if reset:
        backup = archive_state(base_dir, sandbox_mode)
        if backup:
            log(f"[天梯沙盒] 舊狀態已封存為 {backup}，重新建立族群")
        try:
            from sandbox_replay import archive_replays
            replay_backup = archive_replays(base_dir)
            if replay_backup:
                log(f"[天梯沙盒] 舊對局回放已封存為 {replay_backup}")
        except Exception:
            pass
    state = None if reset else load_state(
            base_dir, sandbox_mode)
    if state is None or not state.get("agents"):
        state, info = create_sandbox_state(
            db, meta_pool=meta_pool,
            agents_per_class=agents_per_class, rng=rng,
            base_dir=base_dir, sandbox_mode=sandbox_mode,
            copies_per_deck=copies_per_deck)
        result["warnings"].extend(info["warnings"])
        result["refilled_total"] += len(info["added"])
        counts = info["roster_counts"]
        log(f"[天梯沙盒] 族群建立（{sandbox_mode_label(sandbox_mode)}）："
            + "、".join(f"{CLASS_NAMES_ZH[cid]} {counts[cid]} 名"
                        for cid in CLASS_IDS)
            + f"，共 {sum(counts.values())} 名 AI"
            + (f"（主流每套 {state.get('copies_per_deck')} 副本"
               "拉齊，無變體/無淘汰）"
               if sandbox_mode == SANDBOX_MODE_META_ONLY else
               "（主流代表+變體，不足者交叉/突變新變體補滿）"))
    else:
        log(f"[天梯沙盒] 續跑既有沙盒"
            f"（{sandbox_mode_label(sandbox_mode)}）："
            f"第 {state['round']} 輪，"
            f"現役 {len(state['agents'])} 名，"
            f"累計 {state['total_games']} 局")
        # Step64：依 UI/CLI 設定調整每職業 AI 數量
        adjustment = resize_roster(
            state, db, meta_pool=meta_pool,
            agents_per_class=agents_per_class, rng=rng,
            base_dir=base_dir, sandbox_mode=sandbox_mode,
            copies_per_deck=copies_per_deck)
        result["roster_adjustment"] = adjustment
        result["warnings"].extend(adjustment["warnings"])
        result["refilled_total"] += len(adjustment["added"])
        if adjustment["added"] or adjustment["retired"]:
            counts = adjustment["roster_counts"]
            log("[天梯沙盒] 每職業 AI 數量調整為 "
                f"{agents_per_class} 名：新增 "
                f"{len(adjustment['added'])} 名、移出 "
                f"{len(adjustment['retired'])} 名（保留高 CR，"
                "移出者封存紀錄不刪牌表）；現役 "
                + "、".join(f"{CLASS_NAMES_ZH[cid]} {counts[cid]} 名"
                            for cid in CLASS_IDS))
    result["state"] = state
    result["copies_per_deck"] = state.get("copies_per_deck")
    result["agents_per_class"] = state.get("agents_per_class")
    try:
        save_state(state, base_dir, sandbox_mode)
    except OSError as e:
        log(f"[天梯沙盒] 警告：checkpoint 存檔失敗：{e}")

    start = clock()
    deadline = (start + hours_value * 3600.0
                if hours_value and hours_value > 0 else None)
    # 提早停止診斷：deadline 輪內生效（原只在輪間檢查，
    # 一輪可達約 1 小時，停止時機不可預測）；與使用者
    # 停止合併傳入 run_round，stop_kind 區分原因。
    _stop_kind = {"kind": None}
    def _combined_should_stop():
        if should_stop is not None and should_stop():
            _stop_kind["kind"] = "user"
            return True
        if deadline is not None and clock() >= deadline:
            _stop_kind["kind"] = "deadline"
            return True
        return False
    log(f"[天梯沙盒] 啟動推演（{time.strftime('%Y-%m-%d %H:%M:%S')}，模式："
        f"{sandbox_mode_label(sandbox_mode)}）："
        + (f"上限 {hours_value} 小時" if deadline else "依輪數")
        + (f"/{max_rounds} 輪" if max_rounds else "")
        + f"，每輪每名 {games_per_agent} 局，"
        f"同時打牌 worker {format_sandbox_workers(workers)}，"
        + (f"主流每套 {state.get('copies_per_deck')} 副本"
           "拉齊對打、無淘汰/無變體生成，"
           "樣本照入 buffer、CR 照常統計"
           if sandbox_mode == SANDBOX_MODE_META_ONLY else
           f"CR<{float(elimination_cr):.0f} 且打滿 {min_games} 局淘汰"
           "並自動填補新 AI"))
    # Step78：共用模型整夜只載入一次；每輪比對權重指紋，
    # 訓練更新權重後自動重載（CR 同步壓縮由訓練端負責）。
    # Step127：沙盒選定訓練模型（未指定讀持久化選擇）；
    # Step318：不再訓練前自動備份，關閉 UI 前才確認。
    from model_registry import (load_sandbox_selected_model,
                                prepare_sandbox_training_weights)
    weights_path = weights_path or \
        load_sandbox_selected_model(base_dir)
    result["model_weights_path"] = weights_path
    result["model_pre_backup"] = None
    if policy_mode == "model" and collect_training:
        try:
            prepared = prepare_sandbox_training_weights(
                weights_path, base_dir=base_dir)
            result["model_pre_backup"] = prepared["pre_backup"]
            if prepared["pre_backup"]:
                log("[天梯沙盒] 選定備份模型訓練前已自動備份："
                    f"{prepared['pre_backup']}")
        except Exception as e:
            result["error"] = f"選定模型訓練前備份失敗：{e}"
            result["guidance"] = "已中止，避免覆蓋原備份"
            return result
    log(f"[天梯沙盒] 訓練模型：{weights_path}")
    shared_info = None
    if play_fn is None and policy is None \
            and policy_mode == "model":
        from shared_model import load_shared_evaluator
        shared_info = load_shared_evaluator(
            db, base_dir=base_dir, evaluator=evaluator,
            weights_path=weights_path)
        if shared_info.get("ok"):
            log("[天梯沙盒] 共用模型已載入：裝置 "
                f"{shared_info.get('device')}、指紋 "
                f"{shared_info.get('fingerprint')}，"
                "與針對性訓練同一 AI 批次推演")
        else:
            log("[天梯沙盒] 警告：共用模型不可用"
                f"（{shared_info.get('fallback_reason')}），"
                "降級一步前瞻貪婪策略")
    consecutive_errors = 0
    while True:
        if max_rounds is not None \
                and result["rounds_run"] >= max_rounds:
            result["stop_reason"] = f"達到最大輪數 {max_rounds}"
            break
        if _combined_should_stop():
            result["stop_reason"] = (
                f"達到時長上限 {hours_value} 小時"
                if _stop_kind["kind"] == "deadline"
                else "使用者停止")
            break
        # Step67：單輪例外/配對失敗不停止整夜推演。先快照，
        # 失敗還原（避免半輪 CR/局數重複計算）後退避重試，
        # 直到時長上限/最大輪數/使用者停止。
        state_snapshot = copy.deepcopy(state)
        log(f"[天梯沙盒] 第 {int(state.get('round') or 0) + 1} 輪"
            f"推演中（已運行 "
            f"{max(0.0, clock() - start) / 3600.0:.2f} 小時"
            + (f"，上限 {hours_value} 小時" if deadline else "")
            + "）…")
        if shared_info is not None and evaluator is None:
            from shared_model import (load_shared_evaluator,
                                      weights_fingerprint)
            current_fp = weights_fingerprint(
                weights_path, base_dir=base_dir)
            if current_fp != shared_info.get("fingerprint"):
                shared_info = load_shared_evaluator(
                    db, base_dir=base_dir,
                    weights_path=weights_path)
                log("[天梯沙盒] 模型權重已更新，重載共用模型"
                    f"（指紋 {shared_info.get('fingerprint')}）")
        try:
            summary = run_round(
                state, db, meta_pool=meta_pool,
                games_per_agent=games_per_agent,
                agents_per_class=agents_per_class,
                elimination_cr=elimination_cr, min_games=min_games,
                max_eliminations_per_class=max_eliminations_per_class,
                rng=rng, play_fn=play_fn, policy=policy,
                evaluator=evaluator, log_callback=log,
                should_stop=_combined_should_stop,
                base_dir=base_dir,
                record_replays=record_replays, workers=workers,
                policy_mode=policy_mode,
                model_batch_size=model_batch_size,
                collect_training=collect_training,
                training_samples_per_round=(
                    training_samples_per_round),
                shared_model_info=shared_info,
                weights_path=weights_path,
                sandbox_mode=sandbox_mode,
                weak_deck_config=weak_deck_config,
                progress_callback=report_in_progress,
                copies_per_deck=copies_per_deck,
                alias_probe_persist=alias_probe_persist)
        except Exception as e:
            summary = {"ok": False,
                       "error": f"{type(e).__name__}: {e}",
                       "guidance": "已自動重試"}
            # 提早停止診斷：traceback 落 log 檔（原只留
            # type+訊息，整夜失敗無從查根因）；UI 不洗版。
            try:
                _append_log(base_dir,
                            "[天梯沙盒] 輪次失敗 traceback:\n"
                            + traceback.format_exc())
            except Exception:
                pass
        if not summary.get("ok"):
            state.clear(); state.update(state_snapshot)
            result["state"] = state
            consecutive_errors += 1
            result["errors_recovered"] += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ROUND_ERRORS:
                result["stop_reason"] = (
                    f"連續失敗 {consecutive_errors} 次停止"
                    f"（最後錯誤：{summary.get('error')}；"
                    "traceback 見 data/ladder_sandbox_log.txt）")
                log(f"[天梯沙盒] {result['stop_reason']}")
                break
            delay = min(60.0, 5.0 * (2 ** min(consecutive_errors - 1, 4)))
            log(f"[天梯沙盒] 第 {int(state.get('round') or 0) + 1} 輪"
                f"失敗（{summary.get('error')}），狀態已還原，"
                f"{delay:.0f} 秒後自動重試（連續第 "
                f"{consecutive_errors} 次），不停止推演")
            # 可中斷退避：使用者停止/到時長上限立即結束等待
            waited = 0.0
            while waited < delay:
                if _combined_should_stop():
                    break
                step = min(1.0, delay - waited)
                (sleeper or time.sleep)(step)
                waited += step
            continue
        consecutive_errors = 0
        result["warnings"].extend(summary.get("warnings") or [])
        result["workers_requested"] = summary.get("workers_requested")
        result["workers_effective"] = summary.get("workers_effective")
        result["parallel_mode"] = summary.get("parallel_mode")
        if summary.get("parallel_fallback"):
            result["parallel_fallback"] = summary["parallel_fallback"]
        for key in ("policy_mode_effective", "model_device",
                    "model_fingerprint", "model_fallback",
                    "model_batch_size", "training_buffer_total"):
            if summary.get(key) is not None:
                result[key] = summary[key]
        result["evaluator_calls"] += int(
            summary.get("evaluator_calls") or 0)
        result["states_evaluated"] += int(
            summary.get("states_evaluated") or 0)
        result["training_samples_collected"] += int(
            summary.get("training_samples_collected") or 0)
        result["training_samples_stored"] += int(
            summary.get("training_samples_stored") or 0)
        if result["evaluator_calls"]:
            result["avg_batch_size"] = round(
                result["states_evaluated"]
                / result["evaluator_calls"], 2)
        result["games_run"] += int(summary.get("games") or 0)
        result["replays_recorded"] += int(
            summary.get("replays_recorded") or 0)
        result["replay_summaries"].extend(
            summary.get("replay_summaries") or [])
        result["eliminated_total"] += len(summary.get("eliminated")
                                           or [])
        result["refilled_total"] += len(summary.get("refilled") or [])
        result["refilled_total"] += len(summary.get("pre_refilled")
                                         or [])
        if not summary.get("stopped"):
            result["rounds_run"] += 1
        try:
            save_state(state, base_dir, sandbox_mode)
        except OSError as e:
            log(f"[天梯沙盒] 警告：checkpoint 存檔失敗：{e}")
        # Step114 C：逐輪即時回報（checkpoint 已存檔才報，
        # 報的數字與存檔一致；半輪停止也報，stopped=True）。
        report_round_progress(summary)
        if summary.get("stopped"):
            result["stop_reason"] = (
                f"達到時長上限 {hours_value} 小時（半輪已保存）"
                if _stop_kind["kind"] == "deadline"
                else "使用者停止（半輪已保存）")
            break
    if result["stop_reason"] is None:
        result["stop_reason"] = "完成"
    result["elapsed_hours"] = round(
        max(0.0, clock() - start) / 3600.0, 4)
    result["leaderboard"] = leaderboard(state)
    result["champions"] = class_champions(
        state, db=db, sandbox_mode=sandbox_mode)
    result["cr_distribution"] = cr_class_distribution(state)
    result["agents_per_class"] = (
        state.get("agents_per_class")
        if sandbox_mode == SANDBOX_MODE_META_ONLY
        else agents_per_class)
    result["ok"] = result["error"] is None and bool(state["agents"])
    log(f"[天梯沙盒] 結束：{result['stop_reason']}，"
        f"已運行 {result['elapsed_hours']} 小時"
        f"（上限 {hours_value} 小時），"
        f"本段 {result['rounds_run']} 輪/{result['games_run']} 局，"
        f"累計 {state.get('total_games')} 局，"
        f"失敗重試 {result['errors_recovered']} 次，"
        f"淘汰 {result['eliminated_total']} 名、"
        f"填補 {result['refilled_total']} 名")
    return result


# ------------------------------------------------------------------
# 線LY255（Step309）：只清 CR（保留模型/buffer/名單/牌組）
# ------------------------------------------------------------------

# 個人戰績欄位（_new_agent/apply_result 實際欄位，逐一歸零）
CR_RESET_RECORD_KEYS = ("games", "wins", "losses", "draws",
                        "first_games", "first_wins")


def reset_cr_only(base_dir=None, sandbox_mode=None,
                  now=None) -> dict:
    """只清指定模式的 CR 與個人戰績，其餘一律不動。

    背景：Nai 選「清 CR 分數，模型保留」時，舊「重設AI
    牌組+清變體」（reset_all_agent_decks）會連沙盒訓練
    buffer、回放、全部變體與兩模式狀態一起刪，超出授權；
    本函式是真正的只清 CR。

    只改指定模式狀態檔（general=STATE_REL、
    meta_only=META_ONLY_STATE_REL）：全體 agent CR 回
    INITIAL_CR（1500），games/wins/losses/draws/
    first_games/first_wins 與 vs_class 對職業戰績歸零
    （淘汰保護 min_games 重新起算、新配對下重新定位），
    eliminated 淘汰紀錄清空（舊淘汰構築可再回名單）。
    保留 agents 名單/牌組/副本/baselines、agents_per_class、
    next_agent_seq、shared_model 指紋、created_round/
    generation，以及 round/total_games/history：累計輪數
    與局數是模型實際訓練量（清掉會誤導排行榜累計與速度
    推算），且程式無任何邏輯依賴 total_games 等於現役
    個人局數總和（淘汰/填補後本就不等），保留不影響
    配對/淘汰判定。絕不動模型檔、訓練 buffer、回放、
    變體與另一模式狀態檔。

    狀態檔不存在明示無需重置、不建立新檔；損壞（load
    失敗）明示未動、不覆寫。寫入前先複製備份舊狀態為
    <狀態檔>.bak-cr-<時間戳>（不用 archive_state 的搬移
    封存：複製保留原檔至原子寫入成功，備份或寫入失敗
    原檔原封不動、不半清；備份失敗中止不寫）。寫入沿用
    save_state 的 tmp+os.replace 原子寫入，存後重讀驗證
    （名單數/全體 CR/戰績/淘汰清空/累計保留），驗證
    失敗以備份還原原檔。呼叫端須先停沙盒（UI 已擋）。
    回 {ok, reset, agents, backup, sandbox_mode, message}。
    """
    import shutil as _shutil
    mode = parse_sandbox_mode(sandbox_mode)
    label = sandbox_mode_label(mode)
    path = state_path(base_dir, mode)
    if not os.path.exists(path):
        return {"ok": True, "reset": False, "agents": 0,
                "backup": None, "sandbox_mode": mode,
                "message": (f"尚無{label}沙盒狀態，無需清 CR"
                            "（未建立新狀態檔，模型/buffer "
                            "未動）")}
    state = load_state(base_dir, mode)
    if state is None:
        return {"ok": False, "reset": False, "agents": 0,
                "backup": None, "sandbox_mode": mode,
                "message": (f"{label}沙盒狀態檔損壞或無法讀取，"
                            "未清 CR、原檔未動；請先用「重置"
                            "沙盒」封存後重建，或檢查狀態檔："
                            f"{path}")}
    stamp = time.strftime("%Y%m%d%H%M%S", time.localtime(now))
    backup = f"{path}.bak-cr-{stamp}"
    suffix = 2
    while os.path.exists(backup):
        backup = f"{path}.bak-cr-{stamp}-{suffix}"
        suffix += 1
    try:
        _shutil.copy2(path, backup)
    except OSError as exc:
        return {"ok": False, "reset": False, "agents": 0,
                "backup": None, "sandbox_mode": mode,
                "message": (f"清 CR 前備份舊狀態失敗，已中止"
                            f"未寫入、原狀態未動：{exc}")}
    agents = [a for a in state.get("agents") or []
              if isinstance(a, dict)]
    keep_round = _safe_int(state.get("round"))
    keep_total = _safe_int(state.get("total_games"))
    for agent in agents:
        agent["cr"] = INITIAL_CR
        for key in CR_RESET_RECORD_KEYS:
            agent[key] = 0
        agent["vs_class"] = {}
        agent["status"] = "active"
    state["eliminated"] = []
    try:
        save_state(state, base_dir, mode)
        check = load_state(base_dir, mode)
        checked = [a for a in (check or {}).get("agents") or []
                   if isinstance(a, dict)]
        if check is None or len(checked) != len(agents) \
                or check.get("eliminated") \
                or _safe_int(check.get("round")) != keep_round \
                or _safe_int(check.get("total_games")) \
                != keep_total or any(
                    _safe_float(a.get("cr"), -1.0) != INITIAL_CR
                    or any(_safe_int(a.get(key)) != 0
                           for key in CR_RESET_RECORD_KEYS)
                    or a.get("vs_class")
                    for a in checked):
            raise RuntimeError("清 CR 後重讀驗證未通過")
    except Exception as exc:
        # 不半清：清掉殘留 tmp 並以備份還原原檔
        try:
            os.remove(path + ".tmp")
        except OSError:
            pass
        try:
            _shutil.copy2(backup, path)
            restored = "已以備份還原原狀態"
        except OSError as restore_exc:
            restored = (f"還原失敗（{restore_exc}），舊狀態"
                        f"備份保留於 {backup}")
        return {"ok": False, "reset": False,
                "agents": len(agents), "backup": backup,
                "sandbox_mode": mode,
                "message": (f"清 CR 寫入失敗，未半清，{restored}"
                            f"：{exc}")}
    return {"ok": True, "reset": True, "agents": len(agents),
            "backup": backup, "sandbox_mode": mode,
            "message": (f"已只清{label} CR：{len(agents)} 名 AI "
                        "CR 全回 1500、個人戰績與淘汰紀錄歸零，"
                        f"累計第 {keep_round} 輪/{keep_total} 局保留；"
                        "模型、訓練 buffer、牌組名單/副本、變體、"
                        "回放與另一模式狀態皆未動。"
                        f"舊狀態備份：{backup}")}


# ------------------------------------------------------------------
# Step118：重設所有 AI 的牌 + 清空變體（保留主流/匯入/模型備份）
# ------------------------------------------------------------------

RESET_KEPT = ("模型參數備份（data/model_backups/ 時間命名）",
              "檔案庫高分主流構築（meta_decks/*.txt 與 "
              "data/meta_archetypes.json 代表構築）",
              "Nai 匯入牌組（data/decks/）與訓練牌組 "
              "（data/training_decks/）", "現役模型權重")
RESET_DELETED = ("沙盒狀態（所有 AI 名單/CR/拿的牌）",
                 "全部變體牌表（meta_decks/variants/**/*.txt）",
                 "meta_archetypes.json 內的 variants 條目",
                 "沙盒回放與沙盒訓練 buffer")


def _reset_targets(base):
    """待刪路徑清單（存在才列）。"""
    targets = []
    for rel in (STATE_REL, META_ONLY_STATE_REL, LOG_REL,
                _data_rel("sandbox_replays.json"),
                _data_rel("sandbox_training_buffer.npz")):
        path = os.path.join(base, rel)
        if os.path.exists(path):
            targets.append(path)
    variants_dir = os.path.join(base, "meta_decks", "variants")
    for root, _dirs, files in os.walk(variants_dir):
        for name in sorted(files):
            if name.lower().endswith(".txt"):
                targets.append(os.path.join(root, name))
    return targets


def reset_all_agent_decks(base_dir=None, now=None) -> dict:
    """重設所有打牌 AI 的牌並清空變體（Step118，破壞性）。

    先以時間命名備份模型參數，備份失敗即中止、不刪任何
    東西。刪除採 staging 搬移：全部搬入暫存目錄並成功
    改寫 meta_archetypes.json（只移除 variants）後才刪
    暫存；任一步失敗把已搬檔案搬回（不半清）。
    回 {ok, model_backup, deleted, kept, message}。
    """
    import shutil as _shutil
    base = os.path.abspath(base_dir) if base_dir else _CONFIG_BASE_DIR
    from model_registry import backup_current_model
    try:
        model_backup = backup_current_model(base, now=now)
    except Exception as exc:
        return {"ok": False, "model_backup": None, "deleted": [],
                "kept": list(RESET_KEPT),
                "message": f"模型備份失敗，已中止未刪除：{exc}"}
    stamp = time.strftime("%Y%m%d_%H%M%S",
                          time.localtime(now))
    staging = os.path.join(base, _data_rel(),
                           f".step118_reset_staging_{stamp}")
    seq = 2
    while os.path.exists(staging):
        staging = os.path.join(
            base, _data_rel(f".step118_reset_staging_{stamp}_{seq}"))
        seq += 1
    # Step123：保留每職業名額設定，其餘歸零
    _old = load_state(base)
    _apc = (_old or {}).get("agents_per_class") or AGENTS_PER_CLASS
    targets = _reset_targets(base)
    meta_path = os.path.join(base, _data_rel("meta_archetypes.json"))
    meta_original = None
    moved = []  # (原路徑, staging 路徑)
    try:
        os.makedirs(staging)
        for path in targets:
            rel = os.path.relpath(path, base)
            dst = os.path.join(staging, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(path, dst)
            moved.append((path, dst))
        if os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8-sig") as f:
                meta_original = f.read()
            data = json.loads(meta_original)
            archs = data if isinstance(data, list) else \
                data.get("archetypes") or []
            for arch in archs:
                if isinstance(arch, dict):
                    arch.pop("variants", None)
            tmp = meta_path + ".step118.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, meta_path)
        # Step123：寫入歸零狀態並自驗，失敗走還原不假成功
        fresh = default_state()
        fresh["agents_per_class"] = parse_agents_per_class(_apc)
        save_state(fresh, base)
        check = load_state(base)
        if not check or check.get("round") or \
                check.get("total_games") or check.get("agents") or \
                check.get("eliminated"):
            raise RuntimeError("重設後狀態未歸零")
        leftovers = [t for t in _reset_targets(base)
                     if os.path.abspath(t) !=
                     os.path.abspath(state_path(base))]
        if leftovers:
            raise RuntimeError(f"重設後仍有殘留：{leftovers}")
    except Exception as exc:
        for path, dst in reversed(moved):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                os.replace(dst, path)
            except OSError:
                pass
        if meta_original is not None:
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    f.write(meta_original)
            except OSError:
                pass
        if not any(os.path.abspath(p) ==
                   os.path.abspath(state_path(base))
                   for p, _d in moved):
            try:
                os.remove(state_path(base))
            except OSError:
                pass
        _shutil.rmtree(staging, ignore_errors=True)
        return {"ok": False, "model_backup": model_backup,
                "deleted": [], "kept": list(RESET_KEPT),
                "message": f"重設失敗已還原、未半清：{exc}"}
    _shutil.rmtree(staging, ignore_errors=True)
    deleted = [os.path.relpath(p, base) for p in targets]
    if meta_original is not None:
        deleted.append("data/meta_archetypes.json 的 variants 條目")
    backup_text = model_backup or "尚無現役模型參數，未備份"
    return {"ok": True, "model_backup": model_backup,
            "deleted": deleted, "kept": list(RESET_KEPT),
            "message": ("已重設所有 AI 的牌並清空變體，沙盒歸零（第0輪/累計0局/淘汰0/CR全1500，下次啟動依主流重生）；"
                        f"模型備份：{backup_text}；"
                        f"刪除 {len(deleted)} 項；保留："
                        + "、".join(RESET_KEPT)
                        + "。重啟沙盒/訓練時依主流重新產生變體"
                          "（僅輪替合法卡）。")}


def regenerate_variants_from_meta(state, db, meta_pool=None,
                                  agents_per_class=AGENTS_PER_CLASS,
                                  rng=None, base_dir=None,
                                  user_decks=None) -> dict:
    """Step118 重啟時依已有主流重新產生變體。

    meta_pool 只取代表構築（忽略任何殘留 variants），
    ensure_roster 以交叉/突變生成新變體；evolution
    rotation_only=True 保證僅輪替合法、同名最新版
    （fail-closed）。回 ensure_roster 結果 + origins 統計。
    """
    selected = load_selected_meta(base_dir)
    selected_user = load_selected_user_decks(base_dir)
    if selected_user is not None:
        state["agents"] = [a for a in state.get("agents") or []
                           if a.get("origin") != "user_imported"
                           or str(a.get("name") or "")
                           in selected_user]
    if selected:
        state["agents"] = [a for a in state.get("agents") or []
                           if a.get("origin") == "user_imported"
                           or str(a.get("slug") or "") in selected]
    reps_only = []
    for arch in filter_meta_pool(meta_pool, selected):
        arch = dict(arch)
        arch.pop("variants", None)
        reps_only.append(arch)
    result = ensure_roster(state, db, meta_pool=reps_only,
                           agents_per_class=agents_per_class,
                           rng=rng, base_dir=base_dir,
                           user_decks=user_decks)
    origins = Counter(a.get("origin") for a in state.get("agents")
                      or [])
    result["origins"] = dict(origins)
    result["representatives"] = len(reps_only)
    return result
