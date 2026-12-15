"""Step 18：ISMCTS sims 自適應設定。

目標：Alt+S 單次分析 < 500ms（Step23，實機 bench 真實模型中位數 44ms@sims20）。
- bench 量測後依實測耗時推薦 sims，寫入 data/ismcts_config.json。
- live 啟動讀取設定；--sims 手動覆寫優先於設定檔。
- live 分析後依實測耗時微調下一次 sims（adapt_sims），
  不寫回設定檔，避免單局盤面複雜度污染長期設定。

設定檔損壞/缺失一律回預設值，不崩潰、不臆測。
"""
import json
import math
import os

from config import DATA_DIR
from io_utils import atomic_write_json

ISMCTS_CONFIG_PATH = os.path.join(DATA_DIR, "ismcts_config.json")

DEFAULT_SIMS = 48
MIN_SIMS = 4
MAX_SIMS = 64
DEFAULT_TARGET_MS = 500.0


def clamp_sims(sims) -> int:
    # 線F21：inf 原 OverflowError 崩潰、bool 原變 MIN_SIMS。
    if isinstance(sims, bool):
        return DEFAULT_SIMS
    try:
        f = float(sims)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_SIMS
    if not math.isfinite(f):
        return DEFAULT_SIMS
    return max(MIN_SIMS, min(MAX_SIMS, int(f)))


MAX_SOURCE_LEN = 64
MAX_MEASURED_MS = 3600000.0  # 1 小時；超過視為損壞值不顯示


def _clean_source(value, fallback="default") -> str:
    """線CA255：source 顯示於 UI/log，截長度並去除控制字元。"""
    if not isinstance(value, str):
        return fallback
    cleaned = "".join(c for c in value if c.isprintable()).strip()
    return cleaned[:MAX_SOURCE_LEN] or fallback


def _clean_measured(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) \
            and math.isfinite(float(value)) \
            and 0 <= float(value) <= MAX_MEASURED_MS:
        return float(value)
    return None


def default_config() -> dict:
    return {"sims": DEFAULT_SIMS, "target_ms": DEFAULT_TARGET_MS,
            "source": "default"}


def load_ismcts_config(path: str = None) -> dict:
    """讀取設定；缺失/損壞/欄位異常回預設（逐欄容錯）。"""
    cfg = default_config()
    path = path or ISMCTS_CONFIG_PATH
    try:
        # 線CA255：utf-8-sig 容忍記事本 BOM 手改，不靜默回預設
        with open(path, "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
    except Exception:
        return cfg
    if not isinstance(raw, dict):
        return cfg
    if "sims" in raw:
        cfg["sims"] = clamp_sims(raw["sims"])
    try:
        target = float(raw.get("target_ms", DEFAULT_TARGET_MS))
        if 100.0 <= target <= 10000.0:
            cfg["target_ms"] = target
    except (TypeError, ValueError):
        pass
    if isinstance(raw.get("source"), str):
        cfg["source"] = _clean_source(raw["source"])
    _mm = _clean_measured(raw.get("measured_ms"))
    if _mm is not None:
        cfg["measured_ms"] = _mm
    return cfg


def save_ismcts_config(cfg: dict, path: str = None) -> str:
    """寫入設定（sims 先 clamp）；回傳實際路徑。"""
    path = path or ISMCTS_CONFIG_PATH
    if not isinstance(cfg, dict):
        cfg = {}  # 線B29：cfg=None 原 AttributeError 崩潰
    # 線F21：NaN target/Inf measured 原寫入非法 JSON 值。
    try:
        _target = float(cfg.get("target_ms", DEFAULT_TARGET_MS))
    except (TypeError, ValueError, OverflowError):
        _target = DEFAULT_TARGET_MS
    if not math.isfinite(_target) or not 100.0 <= _target <= 10000.0:
        _target = DEFAULT_TARGET_MS
    out = {
        "sims": clamp_sims(cfg.get("sims", DEFAULT_SIMS)),
        "target_ms": _target,
        "source": _clean_source(cfg.get("source", "manual"), "manual"),
    }
    _mm = _clean_measured(cfg.get("measured_ms"))
    if _mm is not None:
        out["measured_ms"] = _mm
    return atomic_write_json(path, out)  # Step36 原子寫入


def recommend_sims(measured_ms: float, current_sims: int = DEFAULT_SIMS,
                   target_ms: float = DEFAULT_TARGET_MS) -> int:
    """依實測耗時線性推薦 sims（純函式）。

    分析耗時約與 sims 成正比（每步 8 樹 x sims 次葉評估），
    故 sims_new = sims_cur * target/measured，留 10% 安全邊際；
    實測已達標（<=target*0.9）時允許上調，但單次至多 +50%，
    避免 bench 合成狀態與實戰盤面落差造成暴衝。
    """
    current = clamp_sims(current_sims)
    if isinstance(measured_ms, bool) or isinstance(target_ms, bool):
        return current  # 線B32：True 原捏造 1ms 耗時/目標
    try:
        measured = float(measured_ms)
        target = float(target_ms)
    except (TypeError, ValueError, OverflowError):
        return current
    if not (math.isfinite(measured) and math.isfinite(target)) \
            or measured <= 0 or target <= 0:
        return current
    scaled = current * (target * 0.9) / measured
    if scaled > current:
        scaled = min(scaled, current * 1.5)
    return clamp_sims(round(scaled))


def adapt_sims(current_sims: int, measured_ms: float,
               target_ms: float = DEFAULT_TARGET_MS,
               planned_steps: int = None) -> int:
    """live 單次分析後的保守微調（純函式）。

    - 超時（>target）：依比例下調（留 10% 邊際），至少 -1；
      下調即時生效，不受規劃步數限制（Step 21 S1）。
    - 明顯有餘裕（<target*0.55）：上調至多 +25%（至少 +1），
      但僅在規劃步數 >=4 時允許（Step 21 S1）：measured_ms
      是整段規劃總耗時，1-3 步的短規劃（抽牌截斷/直接結束
      回合）耗時低不代表 7 步長規劃有餘裕，據此上調會使
      下一次長規劃暴衝超時。planned_steps 未提供（None）
      視為未知，同樣不上調。
    - 其餘維持，避免 sims 在門檻附近震盪。
    """
    current = clamp_sims(current_sims)
    if isinstance(measured_ms, bool) or isinstance(target_ms, bool):
        return current  # 線B32：True 原捏造 1ms 耗時/目標
    try:
        measured = float(measured_ms)
        target = float(target_ms)
    except (TypeError, ValueError, OverflowError):
        return current
    if not (math.isfinite(measured) and math.isfinite(target)) \
            or measured <= 0 or target <= 0:
        return current
    if measured > target:
        scaled = int(current * (target * 0.9) / measured)
        return clamp_sims(min(current - 1, scaled))
    if measured < target * 0.55:
        try:
            _sf = float(planned_steps)
            steps = int(_sf) if math.isfinite(_sf) \
                and not isinstance(planned_steps, bool) else 0
        except (TypeError, ValueError, OverflowError):
            steps = 0
        if steps < 4:
            return current
        return clamp_sims(max(current + 1, round(current * 1.25)))
    return current
