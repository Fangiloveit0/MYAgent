"""Step 18：Alt+S 建議解釋（關鍵動作標籤 + 勝率變化）。

純函式：比較動作前後模擬狀態差異產生標籤，不讀畫面、
不臆測未模擬的效果。標籤集合：斬殺 / 解場 / 鋪場 / 打臉 /
抽牌 / 進化 / 超進化 / 守護 / 回復 / 額外PP / 結束回合。
overlay 顯示簡潔版 reason（如「解場·打臉 勝率62.0%(+3.5)」）。
Step 24：勝率顯示下限/上限與未校準標記——value 飽和時
曾顯示「勝率0.0%」誤導使用者；改顯示 <1% / >99% 並標記
未校準，不把模型飽和值呈現為確定事實。
Step 25C（Gemini 審查採納 8 修正版）：門檻一致——顯示
<1%/>99% 必附未校準標記（format_win_prob 自行保證，不依賴
呼叫端傳旗標）；is_value_saturated 對齊至 |value|>=0.98
（prob <=1% 或 >=99%），value=+-0.99 不再漏標。
Step 32：勝率校準顯示——calibrated=True（calibration.py
擬合且樣本達門檻）時標示「校準 n=...」且不再附未校準
標記（含 <1%/>99% 極端值，校準後極端機率為實測映射
結果）；未傳 calibrated 時行為與 Step 25C 完全相同。
"""
import math


def _finite(v, default=None):
    try:
        f=float(v)
    except (TypeError,ValueError,OverflowError):
        return default
    return f if math.isfinite(f) else default


def value_to_win_prob(value: float) -> float:
    """value [-1,1] -> 勝率 % [0,100]（夾值防異常輸入）。"""
    # 線F21：NaN 原經 max/min 變 +1，勝率誤顯示 100%。
    v = _finite(value, 0.0)
    v = max(-1.0, min(1.0, v))
    return round((v + 1.0) * 50.0, 1)


# prob<1% <=> value<-0.98；prob>99% <=> value>0.98。
# 飽和門檻取 >=0.98（邊界 1.0%/99.0% 一併標未校準，保守）。
VALUE_SATURATED_THRESHOLD = 0.98


def is_value_saturated(value: float) -> bool:
    """|value|>=0.98 視為飽和未校準（Step 25C 對齊顯示門檻）。

    value 為 [-1,1] 尺度；超出此範圍的異常輸入同樣視為飽和，
    不把異常值呈現為確定勝率。
    """
    v = _finite(value)
    return v is not None and abs(v) >= VALUE_SATURATED_THRESHOLD


def _pos_int(v):
    """正整數才回傳，否則 None（損壞校準 metadata 守衛）。"""
    if isinstance(v, bool):
        return None
    f = _finite(v)
    if f is None or f != int(f):
        return None
    n = int(f)
    return n if n > 0 else None


def format_win_prob(win_prob: float, uncalibrated: bool = False,
                    calibrated: bool = False,
                    calibration_n: int = None,
                    calibration_games: int = None) -> str:
    """勝率顯示（Step 24/25C/32）。

    未校準（預設，向後相容）：<1% / >99% 必附未校準標記，
    不依賴呼叫端 uncalibrated 旗標；一般區間僅在
    uncalibrated=True 時附。
    已校準（Step 32，calibrated=True）：附校準來源標示；
    Step33 S1 優先顯示「校準（自我對局 X 局）」（n_samples
    為同局相關取樣點、易高估可信度），無局數退「校準
    n=...」，皆未知僅「校準」。極端值仍顯示
    <1%/>99% 但不附未校準標記。calibrated 與
    uncalibrated 同時為 True 時以 calibrated 為準（呼叫端
    brain 套用校準後即清除未校準旗標，見 module_4_brain）。
    """
    # 線F21：NaN 原顯示 >99%（未校準），非有限退回 50%。
    prob = _finite(win_prob, 50.0)
    prob = max(0.0, min(100.0, prob))
    extreme = prob < 1.0 or prob > 99.0
    if prob < 1.0:
        text = "<1%"
    elif prob > 99.0:
        text = ">99%"
    else:
        text = f"{prob:.1f}%"
    if calibrated:
        # Step35A：局數/樣本數須為正整數才顯示，損壞校準檔
        # 的負值/非數值不呈現為「自我對局-5局」或 crash
        games = _pos_int(calibration_games)
        n_samples = _pos_int(calibration_n)
        if games:
            text += f"（校準·自我對局{games}局）"
        elif n_samples:
            text += f"（校準 n={n_samples}）"
        else:
            text += "（校準）"
    elif uncalibrated or extreme:
        text += "（未校準）"
    return text


def _board_stats(env, side: int) -> tuple:
    board = env.boards[side]
    return len(board), sum(f.atk for f in board), sum(f.hp for f in board)


def tag_action(env_before, action: int, env_after) -> list:
    """依前後狀態差異標記單一步驟（player 固定為 env_before.active）。"""
    p = env_before.active
    opp = 1 - p
    tags = []

    if env_after.hp[opp] <= 0 < env_before.hp[opp]:
        tags.append("斬殺")
    opp_before = _board_stats(env_before, opp)
    opp_after = _board_stats(env_after, opp)
    my_before = _board_stats(env_before, p)
    my_after = _board_stats(env_after, p)

    if opp_after[0] < opp_before[0] or opp_after[2] < opp_before[2]:
        tags.append("解場")
    if my_after[0] > my_before[0]:
        tags.append("鋪場")
    if "斬殺" not in tags and env_after.hp[opp] < env_before.hp[opp]:
        tags.append("打臉")
    if len(env_after.hands[p]) > len(env_before.hands[p]):
        tags.append("抽牌")
    if env_after.hp[p] > env_before.hp[p]:
        tags.append("回復")

    if 122 <= action <= 126:
        tags.append("超進化")
    elif 117 <= action <= 121:
        tags.append("進化")
    elif action == 157:
        tags.append("額外PP")
    elif action == 158:
        tags.append("結束回合")
    elif action < 117:
        c_idx = action // 13
        if c_idx < len(env_before.hands[p]):
            card = env_before.hands[p][c_idx]
            if "ward" in (card.get("keywords") or []):
                tags.append("守護")
    # 去重保序，上限 3 個避免 overlay 過長
    seen = []
    for tag in tags:
        if tag not in seen:
            seen.append(tag)
    return seen[:3]


def format_reason(tags: list, win_prob: float,
                  win_prob_delta: float = None,
                  uncalibrated: bool = False,
                  calibrated: bool = False,
                  calibration_n: int = None,
                  calibration_games: int = None) -> str:
    """簡潔理由字串：標籤 + 勝率（+ 與上一步的變化）。"""
    parts = []
    if tags:
        parts.append("·".join(tags))
    prob = (f"勝率{format_win_prob(win_prob, uncalibrated, calibrated, calibration_n, calibration_games)}")
    delta = _finite(win_prob_delta)
    if delta is not None and abs(delta) >= 0.05:
        prob += f"({delta:+.1f})"
    parts.append(prob)
    return " ".join(parts)


def annotate_action(info: dict, env_before, action: int, env_after,
                    win_prob: float, prev_win_prob: float = None,
                    uncalibrated: bool = False,
                    calibrated: bool = False,
                    calibration_n: int = None,
                    calibration_games: int = None) -> dict:
    """把 tags/win_prob/reason 寫入 describe_action 的 info dict。"""
    tags = tag_action(env_before, action, env_after)
    _wp = _finite(win_prob, 50.0)
    _prev = _finite(prev_win_prob)
    delta = (round(_wp - _prev, 1) if _prev is not None else None)
    info["tags"] = tags
    info["win_prob"] = round(max(0.0, min(100.0, _wp)), 1)
    info["win_prob_display"] = format_win_prob(
        win_prob, uncalibrated, calibrated, calibration_n,
        calibration_games)
    # Step 32：已校準時極端值不再視為未校準
    info["win_prob_uncalibrated"] = bool(
        not calibrated and (uncalibrated
                            or info["win_prob"] < 1.0
                            or info["win_prob"] > 99.0))
    info["win_prob_calibrated"] = bool(calibrated)
    info["calibration_n"] = (_pos_int(calibration_n)
                             if calibrated else None)
    info["calibration_games"] = (
        _pos_int(calibration_games) if calibrated else None)
    info["win_prob_delta"] = delta
    info["reason"] = format_reason(
        tags, win_prob, delta, uncalibrated=uncalibrated,
        calibrated=calibrated, calibration_n=calibration_n,
        calibration_games=calibration_games)
    return info
