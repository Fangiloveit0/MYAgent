"""Step58：天梯 CR（Competitive Rating）機制。

借鏡遊戲內天梯：模型與每套對手構築各有 CR 分數，
依 CR 接近程度配對（打實力相近的對手學最多），
勝負依 Elo 期望值增減分（爆冷贏高分對手加分多，
輸給低分對手扣分多），分數對應段位。

設計：
- 初始 CR 1500（Step63 起，避免新模型被
  高段對手碾壓或只打弱者刷分）。
- 段位（Step65/66 Nai 定義）：CR<1650 段位欄顯示
  「-」（不顯示青銅/白銀/黃金）、Epic 1650、
  Ultimate 1750、Legend 1850；
  Beyond 為特殊段位，須 CR>=1850 且
  位於全體牌組 CR 前 5%（見 tier_of 的 all_crs）。
- K 係數：定位期（前 30 局）K=40 快速定位，之後
  K=24，Legend 以上 K=16（高段穩定、防單局波動跳段）。
- Step70 分段壓縮：CR 最高 2400；1650 起分段縮小
  贏分倍率、放大輸分倍率（見 CR_BANDS），分越高
  越難再漲、輸一局代價越大，防長期沙盒分數無限膨脹。
  高段因此非嚴格零和（贏家加得比輸家扣得少，整體
  緩慢通縮）；1650 以下倍率皆 1，維持原零和。
- 對手構築 CR 同步反向更新：構築被打爆會降分，
  模型贏它拿的分自然變少，防刷弱者。
- 配對權重：CR 差高斯權重 + 多樣性下限（每套至少
  保留基礎權重，避免永遠不打遠段對手造成盲區，
  與 Step55 防過擬合對手多樣性一致）。
- 狀態存 data/ladder_cr.json（模型 CR/局數/勝負、
  各對手 CR、歷史紀錄上限 200 筆），原子寫入。

誠實標示：CR 為自我對局相對評分（對手是主流構築
+ 同模型策略），不是遊戲內真實天梯分數；段位名稱
僅借用分級概念。
"""
import json
import math
import os
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
    from config import data_rel as _data_rel
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    def _data_rel(*parts):
        return os.path.join("data", *parts)

LADDER_STATE_REL = _data_rel("ladder_cr.json")
INITIAL_CR = 1500.0
CR_SCALE_VERSION = 4  # Step118：基礎±15+分差調整（v3=Step70 上限2400分段壓縮）
_LEGACY_CR_OFFSET = 500.0
MIN_CR = 100.0
MAX_CR = 2400.0  # Step70：CR 最高 2400
PLACEMENT_GAMES = 30
HISTORY_LIMIT = 200
# Step62 保留上限：對手 CR 條目上限（構築改名/退環境的
# 舊條目依局數最少淘汰，本輪交手者不刪），不無限累積
OPPONENT_LIMIT = 200

# Step70 分段壓縮倍率：(段位下限, 贏分倍率, 輸分倍率)。
# 套用在 Elo 基礎增減分上，依「自己目前 CR」分段：
# 分越高贏加越少、輸扣越多。同分對手下維持分數所需
# 勝率約：1650 段 55%、1750 段 60%、1850 段 66%、
# 2000 段 74%、2200 段 82%——高分必須持續贏多輸少
# 才守得住，2400 為硬上限。
CR_BANDS = (
    (0.0, 1.00, 1.00),
    (1650.0, 0.90, 1.10),
    (1750.0, 0.80, 1.20),
    (1850.0, 0.68, 1.32),
    (2000.0, 0.52, 1.48),
    (2200.0, 0.35, 1.65),
)

# (段位下限, 名稱) 由低到高；Beyond 不在此表（需全體
# 排名前 5% 的相對條件，單看 CR 無法判定）
TIERS = (
    (0, "-"),  # Step66：CR<1650 不顯示段位名
    (1650, "Epic"),
    (1750, "Ultimate"),
    (1850, "Legend"),
)
BEYOND_CR = 1850.0
BEYOND_TOP_RATIO = 0.05  # 全體牌組 CR 前 5%
BEYOND_TIER = "Beyond"

LADDER_HINT = (
    "天梯 CR：模型與每套對手構築各有 CR 分數（初始 "
    "1500），依 CR 接近程度配對、勝負依 Elo 期望增減"
    "分（基礎±15，分差每40分調整1分、封頂10：低分方贏最多+25、"
    "高分方贏最少+5，輸方反向同額）；CR 最高 "
    "2400，1650 起分段壓縮：分越高贏加分越少、輸扣分"
    "越多。段位"
    "CR<1650 段位顯示「-」、Epic（1650）"
    "→Ultimate（1750）→"
    "Legend（1850）；CR>=1850 且全體前 5% 為 Beyond。"
    "CR 為自我對局相對評分，非遊戲內真實"
    "天梯分。")


def beyond_cutoff(all_crs):
    """Beyond 門檻 CR：全體前 5% 的最低分（至少 1850）。

    all_crs 為全體牌組 CR 清單（含自己）；名額以
    ceil(總數*5%) 計（70 名取前 4 名），同分並列者
    一併列入（CR>=門檻即算，可能略多於 5%）。
    無全體資料回 None（無法判定 Beyond）。
    """
    crs = sorted((float(c) for c in (all_crs or [])),
                 reverse=True)
    if not crs:
        return None
    slots = max(1, math.ceil(len(crs) * BEYOND_TOP_RATIO))
    return max(BEYOND_CR, crs[min(slots, len(crs)) - 1])


def is_beyond(cr, all_crs=None) -> bool:
    """CR>=1850 且全體前 5% 才 Beyond；無全體資料為 False。"""
    cutoff = beyond_cutoff(all_crs)
    return cutoff is not None and float(cr) >= cutoff


def tier_of(cr, all_crs=None) -> str:
    """CR -> 段位名稱。

    all_crs（全體牌組 CR）有提供且 CR>=1850 位於前 5%
    時回 Beyond；未提供時最高只到 Legend（不假裝
    判定相對排名）。
    """
    cr = float(cr)
    if is_beyond(cr, all_crs):
        return BEYOND_TIER
    name = TIERS[0][1]
    for floor, tier_name in TIERS:
        if cr >= floor:
            name = tier_name
    return name


def next_tier(cr, all_crs=None):
    """(下一段位名稱, 還差幾分)；已 Beyond 回 (None, 0)。

    Legend 未達 Beyond：有全體資料回距門檻分數，無全體
    資料回 ("Beyond", None)（還需全體前 5%，非只差分數）。
    """
    cr = float(cr)
    for floor, tier_name in TIERS:
        if cr < floor:
            return tier_name, round(floor - cr, 1)
    if is_beyond(cr, all_crs):
        return None, 0.0
    cutoff = beyond_cutoff(all_crs)
    if cutoff is None:
        return BEYOND_TIER, None
    return BEYOND_TIER, round(cutoff - cr, 1)


def expected_score(cr_a, cr_b) -> float:
    """Elo 期望勝率：A 對 B。"""
    return 1.0 / (1.0 + 10.0 ** ((float(cr_b) - float(cr_a)) / 400.0))


def k_factor(cr, games) -> float:
    """K 係數：定位期大、高段小。"""
    if int(games or 0) < PLACEMENT_GAMES:
        return 40.0
    if float(cr) >= BEYOND_CR:  # Legend 以上
        return 16.0
    return 24.0


def _clamp_cr(cr) -> float:
    return round(min(MAX_CR, max(MIN_CR, float(cr))), 1)


def cr_band_factors(cr):
    """Step70 分段壓縮倍率：回 (贏分倍率, 輸分倍率)。

    依自己目前 CR 落入 CR_BANDS 哪一段；分越高贏分
    倍率越小、輸分倍率越大。
    """
    cr = float(cr)
    win_f, loss_f = CR_BANDS[0][1], CR_BANDS[0][2]
    for floor, wf, lf in CR_BANDS:
        if cr >= floor:
            win_f, loss_f = wf, lf
    return win_f, loss_f


def _scaled_delta(cr, base_delta) -> float:
    """Elo 基礎增減分套分段壓縮：正分用贏分倍率、
    負分用輸分倍率（和局的正/負分同理）。"""
    win_f, loss_f = cr_band_factors(cr)
    return base_delta * (win_f if base_delta >= 0 else loss_f)


BASE_CR_DELTA = 15.0
DRAW_CR_PENALTY = 5.0
MAX_DIFF_ADJUST = 10.0
DIFF_PER_POINT = 40.0  # 分差 400 封頂調整 10


def diff_adjustment(cr_winner, cr_loser) -> float:
    """Step118 分差調整量（0..10）：|分差|/40 封頂 10。"""
    return min(MAX_DIFF_ADJUST,
               abs(float(cr_winner) - float(cr_loser))
               / DIFF_PER_POINT)


def win_delta_magnitude(cr_winner, cr_loser) -> float:
    """贏家基礎增分量（未套分段壓縮）：15±分差調整。

    低分方贏：15+調整（最多 25）；高分方贏：15-調整
    （最少 5）；同分 15。輸家基礎扣分同額（零和），
    之後各自套 Step70 分段壓縮倍率，高段整體通縮。
    """
    adj = diff_adjustment(cr_winner, cr_loser)
    if float(cr_winner) < float(cr_loser):
        return BASE_CR_DELTA + adj
    return BASE_CR_DELTA - adj


def update_cr(cr_a, cr_b, score_a, games_a=0, games_b=0):
    """一局後雙方新 CR（score_a: 1 勝/0.5 和/0 敗）。

    Step118：基礎 ±15 納入分差（見 win_delta_magnitude），
    再依各自 CR 套分段壓縮、clamp 至 [100, 2400]。
    和局雙方各扣 5（非零和，防拖和）。回 (new_a, new_b, delta_a)。
    games 參數保留相容（K 係數不再決定基礎分）。
    """
    cr_a, cr_b = float(cr_a), float(cr_b)
    score_a = min(1.0, max(0.0, float(score_a)))
    if score_a > 0.5:
        base = win_delta_magnitude(cr_a, cr_b) * (2 * score_a - 1) \
            if score_a < 1.0 else win_delta_magnitude(cr_a, cr_b)
    elif score_a < 0.5:
        mag = win_delta_magnitude(cr_b, cr_a)
        base = -mag if score_a == 0.0 else -mag * (1 - 2 * score_a)
    else:  # Step132 和局雙方各扣小分
        new_a = _clamp_cr(cr_a + _scaled_delta(cr_a, -DRAW_CR_PENALTY))
        new_b = _clamp_cr(cr_b + _scaled_delta(cr_b, -DRAW_CR_PENALTY))
        return new_a, new_b, round(new_a - cr_a, 1)
    new_a = _clamp_cr(cr_a + _scaled_delta(cr_a, base))
    new_b = _clamp_cr(cr_b + _scaled_delta(cr_b, -base))
    return new_a, new_b, round(new_a - cr_a, 1)


def matchmaking_weights(model_cr, opponent_crs,
                        sigma: float = 200.0,
                        diversity_floor: float = 0.15) -> list:
    """配對權重：CR 越接近權重越高 + 多樣性下限。

    回傳與 opponent_crs 等長、正規化總和 1 的權重清單。
    diversity_floor 為均勻分布占比（0..1），保證遠段
    對手仍有機會交手（防盲區/過擬合）。
    """
    crs = [float(c) for c in (opponent_crs or [])]
    if not crs:
        return []
    sigma = max(1.0, float(sigma))
    floor = min(1.0, max(0.0, float(diversity_floor)))
    raw = [math.exp(-0.5 * ((float(model_cr) - c) / sigma) ** 2)
           for c in crs]
    total = sum(raw) or 1.0
    uniform = 1.0 / len(crs)
    weights = [(1.0 - floor) * (r / total) + floor * uniform
               for r in raw]
    total_w = sum(weights) or 1.0
    return [round(w / total_w, 6) for w in weights]


def default_state() -> dict:
    return {"cr_scale_version": CR_SCALE_VERSION,
            "model_cr": INITIAL_CR, "model_games": 0,
            "model_wins": 0, "model_losses": 0, "model_draws": 0,
            "opponents": {}, "history": []}


def state_path(base_dir=None) -> str:
    return os.path.join(base_dir or _CONFIG_BASE_DIR,
                        LADDER_STATE_REL)


def load_state(base_dir=None) -> dict:
    """讀 CR 狀態；不存在/損壞回預設（不捏造歷史）。"""
    path = state_path(base_dir)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return default_state()
    state = default_state()
    if not isinstance(data, dict):
        return state
    if isinstance(data, dict):
        for key in state:
            if key in data:
                state[key] = data[key]
    if not isinstance(state["opponents"], dict):
        state["opponents"] = {}
    if not isinstance(state["history"], list):
        state["history"] = []
    # Step63 遷移：舊版（起始 1000）狀態整體 +500，避免
    # 既有分數在新門檻下被誤判低段；只遷移一次。
    # Step118 v4 只改增減公式、不遷移分數；+500 僅 v<3
    if int(data.get("cr_scale_version") or 1) < 3:
        try:
            state["model_cr"] = _clamp_cr(
                float(state.get("model_cr", 1000.0))
                + _LEGACY_CR_OFFSET)
        except (TypeError, ValueError):
            state["model_cr"] = INITIAL_CR
        for entry in state["opponents"].values():
            if isinstance(entry, dict):
                try:
                    entry["cr"] = _clamp_cr(
                        float(entry.get("cr", 1000.0))
                        + _LEGACY_CR_OFFSET)
                except (TypeError, ValueError):
                    entry["cr"] = INITIAL_CR
        for row in state["history"]:
            if isinstance(row, dict):
                for key in ("cr_before", "cr_after"):
                    try:
                        row[key] = _clamp_cr(
                            float(row[key]) + _LEGACY_CR_OFFSET)
                    except (KeyError, TypeError, ValueError):
                        pass
                if "tier" in row and "cr_after" in row:
                    row["tier"] = tier_of(row["cr_after"])
    # Step70 v3：既有分數不回溯重算，只把超過新上限
    # 2400 者截斷至 2400（現役最高約 2150，通常無影響）。
    try:
        state["model_cr"] = _clamp_cr(state.get("model_cr", INITIAL_CR))
    except (TypeError, ValueError):
        state["model_cr"] = INITIAL_CR
    for entry in state["opponents"].values():
        if isinstance(entry, dict) and "cr" in entry:
            try:
                entry["cr"] = _clamp_cr(entry["cr"])
            except (TypeError, ValueError):
                entry["cr"] = INITIAL_CR
    state["cr_scale_version"] = CR_SCALE_VERSION
    return state


def save_state(state, base_dir=None) -> str:
    """原子寫入 CR 狀態，回傳路徑。"""
    path = state_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def opponent_cr(state, name) -> float:
    entry = (state.get("opponents") or {}).get(str(name)) or {}
    try:
        return float(entry.get("cr", INITIAL_CR))
    except (TypeError, ValueError):
        return INITIAL_CR


def population_crs(state, model_cr=None) -> list:
    """全體 CR（模型 + 全部對手構築），供 Beyond 前 5% 判定。"""
    crs = [float(state.get("model_cr", INITIAL_CR))
           if model_cr is None else float(model_cr)]
    for entry in (state.get("opponents") or {}).values():
        try:
            crs.append(float((entry or {}).get("cr", INITIAL_CR)))
        except (TypeError, ValueError):
            crs.append(INITIAL_CR)
    return crs


def record_matches(state, per_opponent) -> dict:
    """把一批對局結果記入 CR（就地更新 state）。

    per_opponent: {name: {wins, losses, draws}}（主方視角）。
    逐局更新（順序：勝->和->敗，局內 CR 連動）。
    回傳 {cr_before, cr_after, delta, tier_before,
    tier_after, games, per_opponent: {name: {...}}}。
    """
    cr_before = float(state.get("model_cr", INITIAL_CR))
    summary = {"cr_before": cr_before, "cr_after": cr_before,
               "delta": 0.0,
               "tier_before": tier_of(cr_before,
                                      population_crs(state)),
               "tier_after": tier_of(cr_before,
                                     population_crs(state)),
               "games": 0,
               "per_opponent": {}}
    opponents = state.setdefault("opponents", {})
    for name, stat in (per_opponent or {}).items():
        stat = stat or {}
        # 模型D2：負局數夾 0（原 wins=-2/losses=3 記 1 局
        # 卻 model_games+3、wins-2，CR 與統計不一致）
        def _cnt(v):
            try: return max(0, int(v or 0))
            except (TypeError, ValueError): return 0
        wins = _cnt(stat.get("wins"))
        draws = _cnt(stat.get("draws"))
        losses = _cnt(stat.get("losses"))
        if wins + draws + losses <= 0:
            continue
        entry = opponents.setdefault(
            str(name), {"cr": INITIAL_CR, "games": 0,
                        "wins": 0, "losses": 0, "draws": 0})
        opp_before = float(entry.get("cr", INITIAL_CR))
        scores = [1.0] * wins + [0.5] * draws + [0.0] * losses
        for score in scores:
            new_model, new_opp, _ = update_cr(
                state["model_cr"], entry["cr"], score,
                games_a=state.get("model_games", 0),
                games_b=entry.get("games", 0))
            state["model_cr"] = new_model
            entry["cr"] = new_opp
            state["model_games"] = int(
                state.get("model_games", 0)) + 1
            entry["games"] = int(entry.get("games", 0)) + 1
        state["model_wins"] = int(state.get("model_wins", 0)) + wins
        state["model_losses"] = int(
            state.get("model_losses", 0)) + losses
        state["model_draws"] = int(
            state.get("model_draws", 0)) + draws
        entry["wins"] = int(entry.get("wins", 0)) + wins
        entry["losses"] = int(entry.get("losses", 0)) + losses
        entry["draws"] = int(entry.get("draws", 0)) + draws
        summary["games"] += wins + draws + losses
        summary["per_opponent"][str(name)] = {
            "cr_before": opp_before, "cr_after": entry["cr"],
            "delta": round(entry["cr"] - opp_before, 1),
            "wins": wins, "losses": losses, "draws": draws}
    # Step62 輪替清理：對手條目超過上限刪局數最少者
    if len(opponents) > OPPONENT_LIMIT:
        recent = set(summary["per_opponent"].keys())
        ranked = sorted(
            opponents.items(),
            key=lambda kv: (kv[0] in recent,
                            int((kv[1] or {}).get("games", 0))))
        for name, _entry in ranked[:len(opponents)
                                    - OPPONENT_LIMIT]:
            if name not in recent:
                del opponents[name]
    summary["cr_after"] = float(state["model_cr"])
    summary["delta"] = round(summary["cr_after"] - cr_before, 1)
    summary["tier_after"] = tier_of(summary["cr_after"],
                                    population_crs(state))
    if summary["games"]:
        history = state.setdefault("history", [])
        history.append({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cr_before": cr_before,
            "cr_after": summary["cr_after"],
            "delta": summary["delta"],
            "games": summary["games"],
            "tier": summary["tier_after"]})
        del history[:-HISTORY_LIMIT]
    return summary


def ranked_opponents(state, names=None) -> list:
    """對手依 CR 由高到低（天梯榜）：[{name, cr, tier, games}]。"""
    opponents = state.get("opponents") or {}
    if names is None:
        names = list(opponents.keys())
    all_crs = population_crs(state)
    rows = []
    for name in names:
        entry = opponents.get(str(name)) or {}
        cr = opponent_cr(state, name)
        rows.append({"name": str(name), "cr": cr,
                     "tier": tier_of(cr, all_crs),
                     "games": int(entry.get("games", 0))})
    rows.sort(key=lambda r: r["cr"], reverse=True)
    return rows


def format_ladder_summary(state, change=None) -> str:
    """天梯 CR 顯示（純函式）。change 為 record_matches 回傳。"""
    cr = float(state.get("model_cr", INITIAL_CR))
    all_crs = population_crs(state)
    tier = tier_of(cr, all_crs)
    nxt, gap = next_tier(cr, all_crs)
    lines = [f"天梯 CR：{cr:.0f}（{tier}）"
             + (f"，距{nxt}還差 {gap:.0f} 分"
                if nxt and gap is not None
                else f"，{nxt} 需 CR>=1850 且全體前 5%"
                if nxt else "，已達最高段位 Beyond")
             + f"；累計 {int(state.get('model_games', 0))} 局"
             f"（{int(state.get('model_wins', 0))}勝"
             f"{int(state.get('model_losses', 0))}敗"
             f"{int(state.get('model_draws', 0))}和）"]
    if change and change.get("games"):
        delta = change.get("delta", 0.0)
        lines.append(
            f"本輪 CR 變化：{change['cr_before']:.0f} -> "
            f"{change['cr_after']:.0f}（{delta:+.1f}，"
            f"{change['games']} 局）"
            + (f"，段位 {change['tier_before']} -> "
               f"{change['tier_after']}"
               if change.get("tier_before") != change.get("tier_after")
               else ""))
    rows = ranked_opponents(state)
    if rows:
        top = "、".join(f"{r['name']} {r['cr']:.0f}"
                        for r in rows[:3])
        lines.append(f"對手 CR 前三：{top}")
    lines.append("註：CR 為自我對局相對評分，非遊戲內真實天梯分。")
    return "\n".join(lines)
