"""Step55 追加：防過擬合機制（Nai 要求保證不能過擬合）。

誠實前提：任何機制都不能「保證」不過擬合；本模組把
可驗證的防線做滿並量化指標，讓過擬合可被偵測、被
早停攔截、被 UI 明示，而不是假裝保證：

- Weight decay：AdamW weight_decay 預設 1e-4（Step18 起
  即有，本步參數化並顯示；過大會欠擬合，不盲目加大）。
- Dropout：ResBlock 內 dropout 預設 0（Step337，SV_DROPOUT 可覆寫），只在梯度
  更新（train mode）生效；自我對局蒐集/MCTS/live 推論
  一律 eval mode 關閉，pi/value 不受隨機遮罩污染。
  Dropout 無參數、不改 state_dict 鍵名，舊權重可載入。
- 早停：定期以保留驗證集（targeted 保留約 20% 對手
  本輪不訓練、保留集逐輪替換避免永遠漏練）跑目前模型
  vs 訓練前凍結模型勝率；低於最佳驗證勝率超過
  min_delta 連續 patience 次即停並還原最佳快照。
- 對手多樣性：targeted 對手池（主流+變體）+ league
  歷史快照；以 Shannon entropy 有效對手數量化實際
  交手分布是否集中在少數對手。
- 獎勵 shaping 上限：state shaping ±0.15、含回合效率
  總 shaping ±0.20（reward_system.SHAPING_CAP），遠
  小於勝負 ±1，模型不能靠刷 shaping 代替贏棋。
- 既有防線一併計入指標：Dirichlet 根噪聲、溫度退火、
  梯度裁剪、訓練後新 vs 舊退步檢定（Step18/21）。

過擬合指標（overfit_indicators）：訓練勝率-驗證勝率
泛化差距、驗證勝率自最佳回落、有效對手數/對手總數、
早停狀態；風險分級為經驗門檻明示，非保證。
"""
import math
from numbers import Real

DEFAULT_WEIGHT_DECAY = 1e-4
def _env_dropout():
    import os as _os
    raw = (_os.environ.get("SV_DROPOUT") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    if value != value or value in (float("inf"), float("-inf")):
        return 0.0
    return min(0.5, max(0.0, value))


# Step337：dropout 預設改 0 併主線（雙臂 +512 步判讀
# B-A=+0.5pp inconclusive、無傷害，replay ratio 約 1
# 無過擬合空間）；SV_DROPOUT 可覆寫回 0.10 對照。
DEFAULT_DROPOUT_RATE = _env_dropout()
DEFAULT_VAL_GAMES = 40  # Step83: 配對換座 20 對，20 局噪聲過大
DEFAULT_EARLY_STOP_PATIENCE = 3
DEFAULT_EARLY_STOP_MIN_DELTA = 0.02
DEFAULT_VALIDATION_FRACTION = 0.2

ANTI_OVERFIT_HINT = (
    "防過擬合：weight decay 1e-4、dropout 預設 0（僅梯度"
    "更新時開啟，推論關閉）、驗證集早停（保留約20%對手"
    "本輪不訓練，驗證勝率連續回落即停並還原最佳快照）、"
    "對手多樣性（主流+變體+league歷史快照）、獎勵"
    "shaping上限±0.20（勝負±1主導）。指標顯示於訓練"
    "結果；機制降低並偵測過擬合，不假裝絕對保證。")


def _strict_float(value):
    """線F32：只認 Real 數值（涵蓋 numpy、排除 bool/
    np.bool_/字串數字）。原 np.bool_(True) 繞過 bool 守衛：
    dropout 變上限 0.5、weight_decay 變 0.1（預設 1000
    倍）、patience 變 1、min_delta 變 1 永不早停、驗證
    勝率捏造 100% 最佳；字串數字原被解析捏造超參數。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        return float(value)
    except OverflowError:  # 巨大 int（如 10**400）
        return None


def clamp_dropout(rate) -> float:
    # 線F26：bool 原變上限（dropout=True=0.5、wd=True=0.1
    # 為預設 1000 倍），壞值回預設不捏造超參數。
    value = _strict_float(rate)
    if value is None:
        return DEFAULT_DROPOUT_RATE
    # 線F29：Inf 原夾成上限 0.5（強正則化）、-Inf 夾 0，
    # 與 NaN 同屬壞值應回預設，不捏造超參數。
    if not math.isfinite(value):
        return DEFAULT_DROPOUT_RATE
    return max(0.0, min(0.5, value))


def clamp_weight_decay(value) -> float:
    wd = _strict_float(value)
    if wd is None:
        return DEFAULT_WEIGHT_DECAY
    if not math.isfinite(wd):  # 線F29：Inf 原夾上限 0.1
        return DEFAULT_WEIGHT_DECAY
    return max(0.0, min(0.1, wd))


def validation_interval(episodes, val_every=None) -> int:
    """驗證間隔 episodes（純函式）：預設約驗證 8 次。"""
    # 線F26：val_every=True 原每集驗證、Inf 原 OverflowError
    # 崩潰；episodes 壞值/NaN 同樣崩潰整輪訓練。
    _vf = _strict_float(val_every)
    every = int(_vf) if _vf is not None \
        and math.isfinite(_vf) else 0
    if every > 0:
        # 線F32：val_every 天文數字（1e308）原使驗證永不
        # 觸發、早停形同停用；夾 episodes 計數上限 1e9
        # （線B31 既定上限）。
        return min(every, 10 ** 9)
    _ep = _strict_float(episodes)
    if _ep is None or not math.isfinite(_ep):
        _ep = 1.0
    total = max(1, int(_ep))
    return max(5, math.ceil(total / 8))


def holdout_opponent_indices(opponent_count, fraction=(
        DEFAULT_VALIDATION_FRACTION), offset=0) -> list:
    """保留驗證對手索引（純函式，確定性、逐輪替換）。

    對手數 <5 時不保留（池太小，保留會傷訓練覆蓋；
    早停改以全部對手驗證並明示非保留集）。保留數約
    fraction*count（至少 1、至多 count-1），以等距
    stride 挑選使職業/構築分布分散；offset（累計
    episodes）平移起點，連續訓練輪次保留集輪替，
    不會永遠漏練同一批對手。
    """
    # 線F26：壞 count 原崩潰、bool fraction 原當 1 夾 0.5
    _cf = _strict_float(opponent_count)
    count = int(_cf) if _cf is not None \
        and math.isfinite(_cf) else 0
    # 線F32：count 天文數字原 holdout 迴圈無界掛死；
    # 對手池現實上限遠低於 10000，超過視為損壞不保留。
    if count < 5 or count > 10000:
        return []
    frac = _strict_float(fraction)
    if frac is None:
        frac = DEFAULT_VALIDATION_FRACTION
    if not math.isfinite(frac):
        frac = DEFAULT_VALIDATION_FRACTION
    if frac <= 0:
        return []
    # 模型C2：保留集不得占多數（原 fraction>=1 留下
    # 僅 1 套訓練對手、inf 直接崩潰）。
    frac = min(frac, 0.5)
    holdout_n = max(1, min(count - 1, round(count * frac)))
    stride = count / holdout_n
    _of = _strict_float(offset)
    _off = int(_of) if _of is not None \
        and math.isfinite(_of) else 0
    start = _off % count
    indices = []
    for i in range(holdout_n):
        idx = (start + int(i * stride)) % count
        while idx in indices:
            idx = (idx + 1) % count
        indices.append(idx)
    return sorted(indices)


class EarlyStopper:
    """驗證勝率早停判定（純邏輯）。

    update(episode, winrate) 回傳 dict：is_best（創新高
    須還原快照更新）、should_stop、best_winrate、
    best_episode、bad_count。回落定義：winrate <
    best - min_delta 才計一次 bad（容忍驗證局數有限的
    抽樣噪聲）；連續 bad >= patience 停。winrate 為
    None（驗證失敗/未執行）不計數、不假裝。
    """

    def __init__(self, patience=DEFAULT_EARLY_STOP_PATIENCE,
                 min_delta=DEFAULT_EARLY_STOP_MIN_DELTA,
                 enabled=True):
        # 線F29：patience 字串/Inf 原崩潰、True 原變 1
        # （一次回落即早停）；min_delta True/Inf 原變
        # 1.0/Inf 使早停永遠不觸發。壞值回預設。
        _pat = _strict_float(patience)
        if _pat is None or not math.isfinite(_pat):
            _pat = DEFAULT_EARLY_STOP_PATIENCE
        # 線F32：patience 天文數字原使早停永不觸發；夾
        # 1000（train_offline 線B31 既定上限）。
        self.patience = max(1, min(1000, int(_pat)))
        delta = _strict_float(min_delta)
        if delta is None or not math.isfinite(delta):
            delta = DEFAULT_EARLY_STOP_MIN_DELTA
        self.min_delta = max(0.0, min(1.0, delta))
        # 線F32：enabled="false" 原 bool() 變 True 啟用早停
        # （與意圖相反）；只認 bool/非零數值，其餘停用。
        _en = _strict_float(enabled)
        self.enabled = enabled is True or (
            _en is not None and _en != 0)
        self.best_winrate = None
        self.best_episode = None
        self.last_winrate = None
        self.last_episode = None
        self.bad_count = 0
        self.plateau_count = 0
        self.validations = 0
        self.stopped = False
        self.history = []

    def update(self, episode, winrate) -> dict:
        if winrate is None:
            return {"is_best": False, "should_stop": False,
                    "best_winrate": self.best_winrate,
                    "best_episode": self.best_episode,
                    "bad_count": self.bad_count}
        # 線F29：winrate=True 原捏造 100% 最佳紀錄；
        # episode 字串/Inf 原崩潰。壞值不計數不假裝。
        value = _strict_float(winrate)
        if value is None:
            return self.update(episode, None)
        if not math.isfinite(value):
            return self.update(episode, None)
        value = max(0.0, min(1.0, value))
        _ep_f = _strict_float(episode)
        if _ep_f is None:
            return self.update(episode, None)
        if not math.isfinite(_ep_f) or _ep_f < 0:
            return self.update(episode, None)
        ep = int(_ep_f)
        self.validations += 1
        self.last_winrate = value
        self.last_episode = ep
        self.history.append({"episode": ep, "winrate": round(value, 4)})
        is_best = (self.best_winrate is None
                   or value > self.best_winrate)
        if is_best:
            self.best_winrate = value
            self.best_episode = ep
            self.bad_count = 0
            self.plateau_count = 0
        elif value < self.best_winrate - self.min_delta:
            self.bad_count += 1
            self.plateau_count += 1
        else:
            # Step83：噪聲帶內（含與最佳恰好相等）不計 bad，
            # 但也不再重置 bad_count——舊版平手重置使恆 50%
            # 永遠不早停、best_episode 永遠凍結在第一次驗證。
            # plateau_count 記錄連續未創新高次數供停滯警告。
            self.plateau_count += 1
        should_stop = bool(self.enabled
                           and self.bad_count >= self.patience)
        if should_stop:
            self.stopped = True
        return {"is_best": is_best, "should_stop": should_stop,
                "best_winrate": self.best_winrate,
                "best_episode": self.best_episode,
                "bad_count": self.bad_count,
                "plateau_count": self.plateau_count}

    def summary(self) -> dict:
        return {"enabled": self.enabled,
                "patience": self.patience,
                "min_delta": self.min_delta,
                "validations": self.validations,
                "best_winrate": self.best_winrate,
                "best_episode": self.best_episode,
                "last_winrate": self.last_winrate,
                "last_episode": self.last_episode,
                "bad_count": self.bad_count,
                "plateau_count": self.plateau_count,
                "stopped": self.stopped,
                "history": list(self.history)}


# Step83：驗證退化門檻。和局率或座位勝率近乎確定時，
# 鏡像+交替座位的勝率被精確鎖死在 50%，對模型實力
# 零敏感度（ep125-625 五連 50.0% 根因），不得餵
# EarlyStopper 當最佳紀錄。
DEGENERATE_DRAW_RATE = 0.8
DEGENERATE_SEAT_WIN_RATE = 0.9


def summarize_validation(records) -> dict:
    """驗證對局拆分彙總（純函式，Step83）。

    records 每筆：result（1 目前勝/0 目前敗/-1 和）、
    current_is_first、steps、turn、hp_diff（目前-對手
    終局血量差）。回傳勝/敗/和、勝率、先後手拆分、
    先手勝率（座位效應）、和局率、平均步數/回合/血量差
    與退化判定。無紀錄回 games=0、winrate=None 不捏造。
    """
    # 線F29：records 字串/非 dict 列原 .get 崩潰；
    # result=True 原計勝場。壞列不計、bool 不捏造勝負。
    if records is None or isinstance(
            records, (str, bytes, dict)):
        rows = []
    else:
        try:
            rows = [r for r in records if isinstance(r, dict)]
        except TypeError:
            rows = []
    def _res(r):
        v = r.get("result")
        return v if isinstance(v, int) \
            and not isinstance(v, bool) else None
    games = len(rows)
    wins = sum(1 for r in rows if _res(r) == 1)
    losses = sum(1 for r in rows if _res(r) == 0)
    draws = games - wins - losses
    first = [r for r in rows
             if r.get("current_is_first") is True]
    second = [r for r in rows
              if r.get("current_is_first") is not True]
    first_wins = sum(1 for r in first if _res(r) == 1)
    second_wins = sum(1 for r in second if _res(r) == 1)
    # 先手方勝場 = 目前先手勝 + 目前後手敗
    seat_first_wins = first_wins + sum(
        1 for r in second if _res(r) == 0)
    decisive = wins + losses
    draw_rate = draws / games if games else None
    seat_rate = (seat_first_wins / decisive) if decisive else None
    degenerate = bool(games and (
        (draw_rate is not None
         and draw_rate >= DEGENERATE_DRAW_RATE)
        or (seat_rate is not None and decisive >= 10
            and (seat_rate >= DEGENERATE_SEAT_WIN_RATE
                 or seat_rate <= 1 - DEGENERATE_SEAT_WIN_RATE))))
    def _avg(key):
        vals = []
        for r in rows:
            if isinstance(r.get(key), bool):
                continue
            try:
                v = float(r.get(key))
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(v):
                vals.append(v)
        return round(sum(vals) / len(vals), 2) if vals else None
    return {
        "games": games, "wins": wins, "losses": losses,
        "draws": draws,
        "winrate": round((wins + 0.5 * draws) / games, 4)
        if games else None,
        "draw_rate": round(draw_rate, 4)
        if draw_rate is not None else None,
        "first_games": len(first), "first_wins": first_wins,
        "second_games": len(second), "second_wins": second_wins,
        "seat_first_win_rate": round(seat_rate, 4)
        if seat_rate is not None else None,
        "avg_steps": _avg("steps"), "avg_turn": _avg("turn"),
        "avg_hp_diff": _avg("hp_diff"),
        "degenerate": degenerate,
    }


def format_validation_detail(summary) -> str:
    """驗證拆分一行文字（純函式）；無資料回空字串。"""
    if not summary or not summary.get("games"):
        return ""
    text = (f"{summary['wins']}勝{summary['losses']}敗"
            f"{summary['draws']}和，先手"
            f"{summary['first_wins']}/{summary['first_games']}勝、"
            f"後手{summary['second_wins']}/"
            f"{summary['second_games']}勝")
    # 線CM255：摘要經 JSON 往返可帶 NaN/Inf/字串，原印
    # nan/+inf 或崩潰；只顯示有限平均，壞值略過不捏造。
    for key, label, spec in (("avg_turn", "平均終局回合", ".1f"),
                             ("avg_hp_diff", "平均血量差", "+.1f")):
        value = summary.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            text += f"，{label}{number:{spec}}"
    if summary.get("degenerate"):
        text += ("，警告：驗證退化（和局率或座位勝率飽和，"
                 "勝率被鎖死不具判別力），本次不計早停、"
                 "不更新最佳快照")
    return text


def opponent_diversity(game_counts) -> dict:
    """對手交手多樣性（純函式）：entropy 有效對手數。

    game_counts 為各對手局數 iterable/dict values。
    effective = exp(Shannon entropy)：均勻交手 N 位時
    等於 N，集中一位時趨近 1。回傳 distinct/total/
    effective/max_share；無局數明示 None 不捏造。
    """
    # 線F29：字串原逐字元當局數捏造多樣性、bool 原計 1 局。
    if isinstance(game_counts, dict):
        counts = list(game_counts.values())
    elif game_counts is None or isinstance(
            game_counts, (str, bytes)):
        counts = []
    else:
        try:
            counts = list(game_counts)
        except TypeError:
            counts = []
    def _count(c):
        if isinstance(c, bool) or isinstance(c, (str, bytes)):
            return 0
        try:
            v = float(c or 0)
        except (TypeError, ValueError):
            return 0
        return max(0, int(v)) if math.isfinite(v) else 0
    counts = [_count(c) for c in counts]
    total = sum(counts)
    distinct = sum(1 for c in counts if c > 0)
    if not total:
        return {"total_games": 0, "distinct_opponents": 0,
                "opponent_count": len(counts),
                "effective_opponents": None, "max_share": None}
    entropy = 0.0
    for c in counts:
        if c:
            p = c / total
            entropy -= p * math.log(p)
    return {"total_games": total,
            "distinct_opponents": distinct,
            "opponent_count": len(counts),
            "effective_opponents": round(math.exp(entropy), 2),
            "max_share": round(max(counts) / total, 4)}


def overfit_indicators(train_winrate=None, validation=None,
                       diversity=None, shaping_cap=None) -> dict:
    """過擬合指標彙總與風險分級（純函式，經驗門檻）。

    泛化差距 = 訓練勝率 - 最後驗證勝率；驗證回落 =
    最佳 - 最後。風險：差距>0.25 或回落>0.15 或已早停
    為 high（已攔截）；差距>0.12 或回落>0.07 為 medium；
    其餘 low。無驗證資料時 risk=unknown 明示，不假裝
    安全。門檻為經驗值，驗證局數少時噪聲大須併看局數。
    """
    # 線F29：validation/diversity 非 dict、勝率字串/bool/
    # NaN 原崩潰或捏造 gap/risk；壞值明示 None/unknown。
    validation = validation if isinstance(validation, dict) else {}
    def _rate(v):
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None
    train_winrate = _rate(train_winrate)
    last = _rate(validation.get("last_winrate"))
    best = _rate(validation.get("best_winrate"))
    shaping_cap = _rate(shaping_cap)
    if not isinstance(diversity, dict):
        diversity = None
    gap = None
    if train_winrate is not None and last is not None:
        gap = round(train_winrate - last, 4)
    decline = None
    if best is not None and last is not None:
        decline = round(best - last, 4)
    if last is None:
        risk = "unknown"
    elif validation.get("stopped") or (gap is not None and gap > 0.25) \
            or (decline is not None and decline > 0.15):
        risk = "high"
    elif (gap is not None and gap > 0.12) \
            or (decline is not None and decline > 0.07):
        risk = "medium"
    else:
        risk = "low"
    return {"train_winrate": train_winrate,
            "validation_winrate": last,
            "best_validation_winrate": best,
            "best_episode": validation.get("best_episode"),
            "generalization_gap": gap,
            "validation_decline": decline,
            "early_stopped": bool(validation.get("stopped")),
            "bad_count": validation.get("bad_count"),
            "patience": validation.get("patience"),
            "diversity": diversity,
            "shaping_cap": shaping_cap,
            "risk": risk}


def format_anti_overfit_summary(info) -> str:
    """防過擬合顯示文字（純函式）；無資料回空字串。

    info 為 train_offline_v2 的 model._anti_overfit_info /
    targeted_stats["anti_overfit"] 結構。
    """
    if not isinstance(info, dict) or not info:
        return ""
    # 線F29：子結構非 dict 原 .get 崩潰顯示路徑。
    indicators = info.get("indicators")
    indicators = indicators if isinstance(indicators, dict) else {}
    validation = info.get("validation")
    validation = validation if isinstance(validation, dict) else {}
    diversity = indicators.get("diversity") or info.get("diversity")
    diversity = diversity if isinstance(diversity, dict) else {}
    parts = [
        f"防過擬合：weight decay {info.get('weight_decay')}, "
        f"dropout {info.get('dropout_rate')}"
        "（僅梯度更新開啟）"]
    holdout = info.get("holdout_opponents") or []
    if holdout:
        parts.append(
            f"驗證保留對手 {len(holdout)} 套（本輪不訓練）")
    elif info.get("validation_note"):
        parts.append(str(info["validation_note"]))
    if validation.get("validations"):
        def pct(v):
            # 線F29：字串/bool/NaN 勝率原崩潰或印 nan%。
            if v is None or isinstance(v, bool):
                return "n/a"
            try:
                f = float(v)
            except (TypeError, ValueError):
                return "n/a"
            return f"{f * 100:.1f}%" if math.isfinite(f) else "n/a"
        parts.append(
            f"驗證勝率（目前 vs 訓練前，"
            f"{info.get('val_games')}局/次，"
            f"共{validation['validations']}次）："
            f"最佳 {pct(validation.get('best_winrate'))}"
            f"（ep{validation.get('best_episode')}）、"
            f"最後 {pct(validation.get('last_winrate'))}")
        # 線CM255：gap NaN 原印 +nan%、字串崩潰；有限才顯示。
        _gap = indicators.get("generalization_gap")
        if _gap is not None and not isinstance(_gap, bool):
            try:
                _gap_f = float(_gap)
            except (TypeError, ValueError, OverflowError):
                _gap_f = None
            if _gap_f is not None and math.isfinite(_gap_f):
                parts.append(
                    f"泛化差距（訓練-驗證）"
                    f"{_gap_f * 100:+.1f}%")
        if validation.get("stopped"):
            parts.append(
                f"已早停（連續{validation.get('bad_count')}次"
                "驗證回落）並還原最佳快照")
        elif validation.get("bad_count"):
            parts.append(
                f"驗證回落計數 {validation['bad_count']}/"
                f"{validation.get('patience')}")
    elif info.get("validation_skipped_reason"):
        parts.append(
            f"驗證早停未執行：{info['validation_skipped_reason']}")
    if diversity.get("effective_opponents") is not None:
        parts.append(
            f"對手多樣性：實際交手 "
            f"{diversity.get('distinct_opponents')}/"
            f"{diversity.get('opponent_count')} 套，"
            f"有效對手數 {diversity['effective_opponents']}")
    _cap = info.get("shaping_cap")
    if isinstance(_cap, (int, float)) \
            and not isinstance(_cap, bool) \
            and math.isfinite(float(_cap)):
        parts.append(
            f"獎勵 shaping 上限 ±{float(_cap):.2f}")
    risk = indicators.get("risk")
    if risk:
        risk_text = {"low": "低", "medium": "中", "high": "高（已攔截/須注意）",
                     "unknown": "未知（無驗證資料）"}.get(risk, risk)
        parts.append(f"過擬合風險指標：{risk_text}")
    return "；".join(parts)
