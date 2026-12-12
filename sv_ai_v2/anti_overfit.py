"""Step55 追加：防過擬合機制（Nai 要求保證不能過擬合）。

誠實前提：任何機制都不能「保證」不過擬合；本模組把
可驗證的防線做滿並量化指標，讓過擬合可被偵測、被
早停攔截、被 UI 明示，而不是假裝保證：

- Weight decay：AdamW weight_decay 預設 1e-4（Step18 起
  即有，本步參數化並顯示；過大會欠擬合，不盲目加大）。
- Dropout：ResBlock 內 dropout 預設 0.10，只在梯度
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

DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT_RATE = 0.10
DEFAULT_VAL_GAMES = 20
DEFAULT_EARLY_STOP_PATIENCE = 3
DEFAULT_EARLY_STOP_MIN_DELTA = 0.02
DEFAULT_VALIDATION_FRACTION = 0.2

ANTI_OVERFIT_HINT = (
    "防過擬合：weight decay 1e-4、dropout 0.10（僅梯度"
    "更新時開啟，推論關閉）、驗證集早停（保留約20%對手"
    "本輪不訓練，驗證勝率連續回落即停並還原最佳快照）、"
    "對手多樣性（主流+變體+league歷史快照）、獎勵"
    "shaping上限±0.20（勝負±1主導）。指標顯示於訓練"
    "結果；機制降低並偵測過擬合，不假裝絕對保證。")


def clamp_dropout(rate) -> float:
    try:
        value = float(rate)
    except (TypeError, ValueError):
        return DEFAULT_DROPOUT_RATE
    if math.isnan(value):
        return DEFAULT_DROPOUT_RATE
    return max(0.0, min(0.5, value))


def clamp_weight_decay(value) -> float:
    try:
        wd = float(value)
    except (TypeError, ValueError):
        return DEFAULT_WEIGHT_DECAY
    if math.isnan(wd):
        return DEFAULT_WEIGHT_DECAY
    return max(0.0, min(0.1, wd))


def validation_interval(episodes, val_every=None) -> int:
    """驗證間隔 episodes（純函式）：預設約驗證 8 次。"""
    try:
        every = int(val_every) if val_every else 0
    except (TypeError, ValueError):
        every = 0
    if every > 0:
        return every
    total = max(1, int(episodes or 1))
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
    count = int(opponent_count or 0)
    if count < 5:
        return []
    try:
        frac = float(fraction)
    except (TypeError, ValueError):
        frac = DEFAULT_VALIDATION_FRACTION
    if math.isnan(frac) or frac <= 0:
        return []
    holdout_n = max(1, min(count - 1, round(count * frac)))
    stride = count / holdout_n
    start = int(offset or 0) % count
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
        self.patience = max(1, int(patience or 1))
        try:
            delta = float(min_delta)
        except (TypeError, ValueError):
            delta = DEFAULT_EARLY_STOP_MIN_DELTA
        self.min_delta = 0.0 if math.isnan(delta) else max(0.0, delta)
        self.enabled = bool(enabled)
        self.best_winrate = None
        self.best_episode = None
        self.last_winrate = None
        self.last_episode = None
        self.bad_count = 0
        self.validations = 0
        self.stopped = False
        self.history = []

    def update(self, episode, winrate) -> dict:
        if winrate is None:
            return {"is_best": False, "should_stop": False,
                    "best_winrate": self.best_winrate,
                    "best_episode": self.best_episode,
                    "bad_count": self.bad_count}
        try:
            value = float(winrate)
        except (TypeError, ValueError):
            return self.update(episode, None)
        if math.isnan(value):
            return self.update(episode, None)
        value = max(0.0, min(1.0, value))
        ep = int(episode or 0)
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
        elif value < self.best_winrate - self.min_delta:
            self.bad_count += 1
        else:
            # 最佳附近噪聲帶內：不計 bad 也不重置累計？
            # 重置使緩慢回落需累積超過 min_delta 才開始計，
            # 之後連續低於門檻才停，符合噪聲容忍設計。
            self.bad_count = 0
        should_stop = bool(self.enabled
                           and self.bad_count >= self.patience)
        if should_stop:
            self.stopped = True
        return {"is_best": is_best, "should_stop": should_stop,
                "best_winrate": self.best_winrate,
                "best_episode": self.best_episode,
                "bad_count": self.bad_count}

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
                "stopped": self.stopped,
                "history": list(self.history)}


def opponent_diversity(game_counts) -> dict:
    """對手交手多樣性（純函式）：entropy 有效對手數。

    game_counts 為各對手局數 iterable/dict values。
    effective = exp(Shannon entropy)：均勻交手 N 位時
    等於 N，集中一位時趨近 1。回傳 distinct/total/
    effective/max_share；無局數明示 None 不捏造。
    """
    if isinstance(game_counts, dict):
        counts = list(game_counts.values())
    else:
        counts = list(game_counts or [])
    counts = [max(0, int(c or 0)) for c in counts]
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
    validation = validation or {}
    last = validation.get("last_winrate")
    best = validation.get("best_winrate")
    gap = None
    if train_winrate is not None and last is not None:
        gap = round(float(train_winrate) - float(last), 4)
    decline = None
    if best is not None and last is not None:
        decline = round(float(best) - float(last), 4)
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
    indicators = info.get("indicators") or {}
    validation = info.get("validation") or {}
    diversity = indicators.get("diversity") or info.get("diversity") or {}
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
            return "n/a" if v is None else f"{v * 100:.1f}%"
        parts.append(
            f"驗證勝率（目前 vs 訓練前，"
            f"{info.get('val_games')}局/次，"
            f"共{validation['validations']}次）："
            f"最佳 {pct(validation.get('best_winrate'))}"
            f"（ep{validation.get('best_episode')}）、"
            f"最後 {pct(validation.get('last_winrate'))}")
        if indicators.get("generalization_gap") is not None:
            parts.append(
                f"泛化差距（訓練-驗證）"
                f"{indicators['generalization_gap'] * 100:+.1f}%")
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
    if info.get("shaping_cap") is not None:
        parts.append(
            f"獎勵 shaping 上限 ±{info['shaping_cap']:.2f}")
    risk = indicators.get("risk")
    if risk:
        risk_text = {"low": "低", "medium": "中", "high": "高（已攔截/須注意）",
                     "unknown": "未知（無驗證資料）"}.get(risk, risk)
        parts.append(f"過擬合風險指標：{risk_text}")
    return "；".join(parts)
