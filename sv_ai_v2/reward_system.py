"""Step55：正反方勝利獎勵機制（零和、雙方對稱）。

Nai 要求建立正反方勝利獎勵機制。本模組為純邏輯
（不 import torch/brain/simulator），定義訓練 value
target 的獎勵組成，正方（主方）與反方（對手）用同一
套公式、各自視角計算：

- 勝負獎勵：勝 +1、敗 -1、和 0（winner 不在 (0, 1)
  視為和局；模擬器同歸於盡/回合上限即和局）。
- 血量差 shaping：0.10 * clamp((我方血量-對方血量)/20,
  -1, 1)，領先血量小幅加分、落後扣分。
- 場面 shaping：0.05 * clamp((我方場面攻防總和-對方)/20,
  -1, 1)（沿用 Step3 場面價值 shaping）。
- 回合效率獎勵：勝負符號 * 0.05 * clamp(1 - 終局回合/25,
  0, 1)；越早分勝負幅度越大（快勝多得、快敗多扣、
  拖到上限趨近 0），和局為 0（不獎勵拖和/速和）。

零和對稱性：每一分量對雙方恰好互為相反數
（outcome/hp/board/efficiency 皆然），故 raw 總獎勵
r(正方) = -r(反方) 恆成立；value target 再以奇函數
clamp(raw, -1, 1) 夾入 value head 的 tanh 值域，
clamp 後仍保持對稱。shaping 總幅度上限 0.20，遠小於
勝負 ±1：勝局 target 必大於和局、和局必大於敗局，
shaping 只在同勝負內區分贏得乾淨/輸得接近，不翻轉
勝負語意（勝局最差 1-0.20=0.80 > 和局最好 0.15，
因和局 efficiency=0；敗局最好 -0.80 < 和局最差 -0.15）。

統計：empty_reward_stats/update_reward_stats 累計
正/反方各分量與總獎勵平均、零和檢查（雙方平均總和
應約 0），format_reward_summary 供 UI/訓練 log 顯示。
"""
import math
from numbers import Integral, Real

WIN_REWARD = 1.0
LOSS_REWARD = -1.0
DRAW_REWARD = -0.3  # Step132 和局雙方各扣（非零和，防拖和）
HP_SHAPING_WEIGHT = 0.15  # Step133 進攻加強
BOARD_SHAPING_WEIGHT = 0.10  # Step133 進攻加強
PASS_PENALTY = 0.02  # Step135 降至0.02且僅T>=4滿PP未用才扣（護控制牌）
TURN_EFFICIENCY_WEIGHT = 0.10  # Step132 加強
MAX_TURNS = 40
EFFICIENCY_HORIZON = 20  # 多數對局10回合內分勝負，效率以20回合遞減
# state shaping（血量+場面）上限，沿用 Step3 的 ±0.15
STATE_SHAPING_CAP = round(HP_SHAPING_WEIGHT + BOARD_SHAPING_WEIGHT, 10)
# 全部 shaping（再加回合效率）上限 ±0.20
SHAPING_CAP = round(STATE_SHAPING_CAP + TURN_EFFICIENCY_WEIGHT, 10)

REWARD_MECHANISM_HINT = (
    "獎勵機制（正反方零和對稱）：勝+1／敗-1／和-0.3（雙方各扣防拖），"
    "加血量差 shaping（±0.15）、場面 shaping（±0.10）"
    "與回合效率獎勵（越早分勝負幅度越大，上限±0.10）；"
    "勝負分量雙方互為相反數（和局雙方各扣），同一套公式學習。")


def _strict_float(value):
    # 線F25：字串/bool 原被 float() 解析捏造 shaping/target
    # （hp=["20",0] 滿額、shaping=True 滿額、pass="0.02" 扣分）。
    # 只認 Real（涵蓋 numpy 數值、排除 np.bool_）。
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    return float(value)


def _clamp(value, lo=-1.0, hi=1.0) -> float:
    v = _strict_float(value)
    if v is None or math.isnan(v):
        return 0.0
    return max(lo, min(hi, v))


def _finite(value, default=0.0) -> float:
    v = _strict_float(value)
    if v is None:
        return default
    return v if math.isfinite(v) else default


def _valid_side(value) -> bool:
    # 線F23：bool 是 int 子類，原 winner=True 誤判
    # player1 勝、player=True 誤用對手視角；player=2/-1
    # 原給敗局 -1 捏造訓練目標。只認整數 0/1。
    return isinstance(value, Integral) \
        and not isinstance(value, bool) and value in (0, 1)


def outcome_reward(winner, player) -> float:
    """勝負獎勵（純函式）：勝 +1、敗 -1、和 -0.3。

    winner 不在 (0, 1)（同歸於盡/回合上限/未分勝負）
    一律和局，不把未分勝負誤判為敗（舊版 z 計算
    winner != player 即 -1，和局會被當敗局訓練）。
    player 非 0/1 亦回和局，不捏造敗局目標。
    """
    if not _valid_side(winner) or not _valid_side(player):
        return DRAW_REWARD
    return WIN_REWARD if winner == player else LOSS_REWARD


def shaping_scale(total_steps=0) -> float:
    """Step134/135 shaping衰減：熱身期全額，5萬步降至10%低值
    （hydrogen：後期純勝負為主才學得會賣血斬殺）。"""
    # 線F25：字串步數原解析、inf 原直接全衰減至 0.1，
    # 損壞步數不假設已訓練，視為 0 步全額 shaping。
    t = max(0.0, _finite(total_steps, 0.0))
    return max(0.1, 1.0-0.9*min(1.0,t/50000.0))

def _side_diff(values, player):
    # 線F23：字串 "20" 原被當 [2, 0] 捏造 shaping；
    # inf 分量原給滿額 shaping。損壞輸入回 None。
    if not _valid_side(player) \
            or isinstance(values, (str, bytes)):
        return None
    try:
        mine = _strict_float(values[player])
        theirs = _strict_float(values[1 - player])
    except (TypeError, IndexError, KeyError):
        return None
    if mine is None or theirs is None:
        return None
    diff = mine - theirs
    if math.isfinite(diff):
        return diff
    # 線F28：雙方皆有限但差溢位（1e308-(-1e308)）原回
    # None 使 shaping 歸 0 反轉語意；飽和至滿額方向。
    # 任一分量非有限仍回 None 不捏造（線F23）。
    if math.isfinite(mine) and math.isfinite(theirs):
        return math.copysign(20.0, diff)
    return None


def hp_shaping(hp, player, scale=1.0) -> float:
    """血量差 shaping：0.15 * clamp(血量差/20)（對稱）。"""
    diff = _side_diff(hp, player)
    if diff is None:
        return 0.0
    return (HP_SHAPING_WEIGHT
            * _clamp(_finite(scale, 1.0), 0.0, 1.0)
            * _clamp(diff / 20.0))


def board_shaping(board_values, player, scale=1.0) -> float:
    """場面 shaping：0.10 * clamp(場面攻防差/20)（對稱）。"""
    diff = _side_diff(board_values, player)
    if diff is None:
        return 0.0
    return (BOARD_SHAPING_WEIGHT
            * _clamp(_finite(scale, 1.0), 0.0, 1.0)
            * _clamp(diff / 20.0))


def board_value_of(boards, amulet_entities, side) -> float:
    """單方場面價值：從者攻防總和（護符以血量計）。

    線F23：module_4 board_value 與 shared_model
    _board_value 原各寫一份且防護不一致（字串 atk/hp、
    非 dict 護符、短 boards 崩潰；inf atk/hp 使總值
    inf 污染 shaping），收斂至此純函式兩處委派。
    死亡從者不計、負攻夾 0、非有限/非數值攻防不計；
    護符血量未知/非有限以佔格 1 計（沿用線B21）。
    """
    if not _valid_side(side):
        return 0.0

    def _num(value):
        # 字串數字不解析（損壞資料不捏造攻防）
        if isinstance(value, bool) \
                or not isinstance(value, Real):
            return 0.0
        return _finite(value, 0.0)

    def _entries(container):
        # 線F25：board/護符為 int 原迭代崩潰整輪；dict/str
        # 原迭代鍵/字元捏造護符佔格。只認 list/tuple。
        try:
            entries = container[side]
        except (TypeError, IndexError, KeyError):
            return []
        return entries if isinstance(entries, (list, tuple)) else []

    # 線F25：天文數字攻防（1e308）原加總 inf，場面差 inf
    # 使 shaping 歸 0 反轉語意；單實體貢獻夾 1000 保有限。
    def _attr(obj, name):
        # 線F28：hp/atk 為拋錯 property 原崩潰整輪 shaping。
        try:
            return getattr(obj, name, 0)
        except Exception:
            return 0

    total = 0.0
    for f in _entries(boards):
        hp = min(_num(_attr(f, "hp")), 1000.0)
        if hp > 0:
            total += min(max(0.0, _num(
                _attr(f, "atk"))), 1000.0) + hp
    for e in _entries(amulet_entities):
        card = e.get("card") if isinstance(e, dict) else None
        hp = _num(card.get("hp")) \
            if isinstance(card, dict) else 0.0
        total += min(hp, 1000.0) if hp > 0 else 1.0
    return float(total)


def state_shaping(hp, board_values, player, total_steps=0) -> float:
    """狀態 shaping（血量+場面），權重隨訓練步數衰減。"""
    sc=shaping_scale(total_steps)
    return _clamp(hp_shaping(hp, player, sc)
                  + board_shaping(board_values, player, sc),
                  -STATE_SHAPING_CAP, STATE_SHAPING_CAP)

def potential_shaping(prev_potential, next_potential, gamma=0.99) -> float:
    """Potential-based shaping F=γΦ(s')-Φ(s)，不改最優策略。"""
    # 線B21：gamma 超出 [0,1] 原放大/反轉 shaping
    return _clamp(_clamp(_finite(gamma, 0.99), 0.0, 1.0)
                  * _finite(next_potential)
                  - _finite(prev_potential),
                  -STATE_SHAPING_CAP, STATE_SHAPING_CAP)


def turn_efficiency(winner, player, turn,
                    max_turns=MAX_TURNS) -> float:
    """回合效率獎勵（對稱）：勝負符號 * 0.05 * 剩餘回合比。

    快勝多得、快敗多扣、拖到回合上限趨近 0；和局 0。
    幅度上限 0.05，遠小於勝負 ±1，不會為了效率獎勵
    放棄勝負（落後拖延最多省 0.05，贏下仍差約 2）。
    """
    if not _valid_side(player):
        return 0.0
    outcome = outcome_reward(winner, player)
    t = _strict_float(turn)
    cap = float(EFFICIENCY_HORIZON)
    if t is None:
        return 0.0
    if cap <= 0 or not math.isfinite(t):
        return 0.0
    t = max(0.0, t)
    remaining = _clamp(1.0 - t / cap, 0.0, 1.0)
    if not _valid_side(winner):  # 和局拖越久額外扣越多（雙方）
        return -0.05 * _clamp(t / float(MAX_TURNS), 0.0, 1.0)
    sign = 1.0 if outcome > 0 else -1.0
    return sign * TURN_EFFICIENCY_WEIGHT * remaining


def reward_breakdown(winner, player, hp, board_values, turn,
                     shaping=None) -> dict:
    """單方終局獎勵分解（純函式）。

    shaping 明確給定時用之（訓練樣本以該狀態當下的
    血量/場面 shaping 計，hp/board 分量仍以終局值
    呈現供統計對照）；未給定以終局 hp/board 計。
    回傳 {outcome, hp_shaping, board_shaping, efficiency,
    shaping, raw, target}；raw 為零和總獎勵（雙方互為
    相反數），target = clamp(raw, -1, 1) 為 value
    訓練目標（tanh 值域，clamp 為奇函數仍對稱）。
    """
    outcome = outcome_reward(winner, player)
    hp_term = hp_shaping(hp, player)
    board_term = board_shaping(board_values, player)
    efficiency = turn_efficiency(winner, player, turn)
    if not _valid_side(player):
        # 線F28：無效視角原仍加 explicit shaping 抬高
        # target；hp/board/efficiency 已歸 0，shaping 同步。
        shaping_value = 0.0
    elif shaping is None:
        shaping_value = _clamp(hp_term + board_term,
                               -STATE_SHAPING_CAP,
                               STATE_SHAPING_CAP)
    else:
        shaping_value = _clamp(shaping, -STATE_SHAPING_CAP,
                               STATE_SHAPING_CAP)
    raw = outcome + shaping_value + efficiency
    return {"outcome": outcome, "hp_shaping": hp_term,
            "board_shaping": board_term,
            "efficiency": efficiency,
            "shaping": shaping_value,
            "raw": raw, "target": _clamp(raw)}


def value_target(winner, player, shaping, turn, pass_penalty=0.0) -> float:
    """訓練樣本 value target（純函式）。

    outcome(+1/-1/0) + 狀態 shaping(±0.15) + 回合效率
    (±0.05)，clamp 至 [-1, 1]。雙方同狀態樣本 target
    互為相反數（shaping 對稱前提下）。
    """
    if not _valid_side(player):
        # 線F28：無效視角不加 shaping/pass 懲罰捏造 target。
        return DRAW_REWARD
    raw = (outcome_reward(winner, player)
           + _clamp(shaping, -STATE_SHAPING_CAP,
                    STATE_SHAPING_CAP)
           + turn_efficiency(winner, player, turn)
           - _clamp(_finite(pass_penalty), 0.0, PASS_PENALTY))
    return _clamp(raw)


def episode_rewards(winner, hp, board_values, turn) -> dict:
    """一局雙方終局獎勵分解 {"0": ..., "1": ...}（零和）。

    以終局血量/場面計 shaping；雙方 raw/target 互為
    相反數，統計與 UI 顯示用。
    """
    return {str(p): reward_breakdown(winner, p, hp,
                                     board_values, turn)
            for p in (0, 1)}


def empty_reward_stats() -> dict:
    """獎勵統計初始結構（正方=主方、反方=對手）。"""
    side = lambda: {  # noqa: E731
        "games": 0, "wins": 0, "losses": 0, "draws": 0,
        "outcome_sum": 0.0, "hp_shaping_sum": 0.0,
        "board_shaping_sum": 0.0, "efficiency_sum": 0.0,
        "raw_sum": 0.0, "target_sum": 0.0}
    return {"games": 0, "main": side(), "opponent": side(),
            "avg_turn": None, "_turn_sum": 0.0,
            "_turn_games": 0}


def _safe_count(value) -> int:
    # 線F25：字串/bool 計數原解析捏造局數，1e30 原印天文數字。
    v = _strict_float(value)
    if v is None or not math.isfinite(v):
        return 0
    return max(0, min(int(v), 1_000_000_000))


def _update_side(stats_side, breakdown):
    if not isinstance(stats_side, dict):
        return
    stats_side["games"] = _safe_count(
        stats_side.get("games")) + 1
    # 線F23：outcome=inf 原計勝但總和以 0 累計，勝場
    # 與平均獎勵互相矛盾；非有限 outcome 以和局計。
    outcome = _finite(breakdown.get("outcome"))
    key = ("wins" if outcome > 0.5 else
           "losses" if outcome < -0.5 else "draws")
    stats_side[key] = _safe_count(stats_side.get(key)) + 1
    for field in ("outcome", "hp_shaping", "board_shaping",
                  "efficiency", "raw", "target"):
        # 線F28：損壞 breakdown 天文數字原使總和溢位 inf，
        # 平均再歸 0；合法分量恆在 ±2 內，貢獻夾限且
        # 總和非有限時保留舊值。
        _prev = _finite(stats_side.get(f"{field}_sum"))
        _new = _prev + _clamp(_finite(breakdown.get(field)),
                              -2.0, 2.0)
        stats_side[f"{field}_sum"] = _new \
            if math.isfinite(_new) else _prev


def update_reward_stats(stats, result) -> dict:
    """以一局結果更新獎勵統計（就地修改；stats 可為 None）。

    result 須含 reward（episode_rewards 格式，鍵 "0"/"1"）
    與 main_is_first（targeted 主方視角；缺省主方為
    player 0）；turn 若有則累計平均終局回合。舊結果
    無 reward 欄位時跳過不捏造（相容既有呼叫端）。
    """
    if not isinstance(stats, dict):
        return stats
    if not isinstance(result, dict):
        return stats
    reward = result.get("reward")
    if not isinstance(reward, dict):
        return stats
    # 線F25：main_is_first=None/"false" 原以 falsy 翻轉主方
    # 視角，勝負統計對調；非 bool 視為損壞結果跳過。
    _mif = result.get("main_is_first", True)
    if not isinstance(_mif, bool):
        return stats
    main_player = 0 if _mif else 1
    main = reward.get(str(main_player)) or reward.get(main_player)
    opp = reward.get(str(1 - main_player)) or reward.get(
        1 - main_player)
    if not isinstance(main, dict) or not isinstance(opp, dict):
        return stats
    # 線B21：損壞統計（games 字串、main 非 dict）原崩潰
    # 整輪訓練 log，改正規化後續累計。
    stats["games"] = _safe_count(stats.get("games")) + 1
    if not isinstance(stats.get("main"), dict):
        stats["main"] = empty_reward_stats()["main"]
    if not isinstance(stats.get("opponent"), dict):
        stats["opponent"] = empty_reward_stats()["opponent"]
    _update_side(stats["main"], main)
    _update_side(stats["opponent"], opp)
    turn = result.get("turn")
    if turn is not None:
        try:
            _t = _finite(turn, -1.0)
            # 線F28：天文數字 turn 原進平均終局回合；
            # 回合上限 40，超過 100 視為損壞不計。
            if _t < 0 or _t > 100:
                raise ValueError
            stats["_turn_sum"] = _finite(
                stats.get("_turn_sum")) + _t
            # 線B21：分母原用總局數，缺 turn 的局使
            # 平均終局回合被低估，改只計有 turn 的局。
            stats["_turn_games"] = _safe_count(
                stats.get("_turn_games")) + 1
            stats["avg_turn"] = round(
                stats["_turn_sum"] / stats["_turn_games"], 2)
        except (TypeError, ValueError):
            pass
    return stats


def _side_averages(side) -> dict:
    if not isinstance(side, dict):
        return {"games": 0}
    games = _safe_count(side.get("games"))
    if not games:
        return {"games": 0}
    # 線F25：勝/敗/和原可大於局數（wins=2/games=1）矛盾顯示。
    # 線F28：各夾局數仍可合計 3 倍局數（1勝1敗1和/1局），
    # 依序以剩餘局數夾限；平均原可天文數字，夾 ±2。
    _wins = min(_safe_count(side.get("wins")), games)
    _losses = min(_safe_count(side.get("losses")), games - _wins)
    _draws = min(_safe_count(side.get("draws")),
                 games - _wins - _losses)
    avg = {"games": games, "wins": _wins,
           "losses": _losses, "draws": _draws}
    for field in ("outcome", "hp_shaping", "board_shaping",
                  "efficiency", "raw", "target"):
        avg[f"avg_{field}"] = round(_clamp(
            _finite(side.get(f"{field}_sum")) / games,
            -2.0, 2.0), 4)
    return avg


def reward_stats_summary(stats) -> dict:
    """可序列化摘要：雙方各分量平均 + 零和檢查。"""
    if not isinstance(stats, dict) \
            or not _safe_count(stats.get("games")):
        return {"games": 0}
    main = _side_averages(stats.get("main"))
    opponent = _side_averages(stats.get("opponent"))
    zero_sum = None
    if main.get("avg_raw") is not None \
            and opponent.get("avg_raw") is not None:
        zero_sum = round(main["avg_raw"] + opponent["avg_raw"], 4)
    # 線F25：avg_turn 原原樣透傳 NaN/字串，摘要寫入 JSON
    # 成非法字面；損壞/負值回 None 不捏造。
    _avg_turn = _finite(stats.get("avg_turn"), -1.0)
    return {"games": _safe_count(stats.get("games")),
            "main": main,
            "opponent": opponent,
            # 線F28：天文數字 avg_turn 原透傳，超過 100 視損壞。
            "avg_turn": _avg_turn if 0 <= _avg_turn <= 100 else None,
            "zero_sum_check": zero_sum}


def format_reward_summary(stats) -> str:
    """獎勵統計顯示文字（純函式）；無資料回空字串不捏造。

    stats 可為累計結構（empty_reward_stats）或摘要
    （reward_stats_summary），兩者皆可。
    """
    if not isinstance(stats, dict) \
            or not _safe_count(stats.get("games")):
        return ""
    summary = stats if "zero_sum_check" in stats \
        else reward_stats_summary(stats)
    main = summary.get("main") or {}
    opponent = summary.get("opponent") or {}
    # 線F23：損壞摘要（avg_* 字串、avg_turn 字串/NaN）
    # 原格式化崩潰或印 nan；平均值壞即不顯示不捏造，
    # avg_turn/zero_sum 壞則省略該段。
    _avg_fields = ("avg_raw", "avg_outcome", "avg_hp_shaping",
                   "avg_board_shaping", "avg_efficiency")
    if not isinstance(main, dict) \
            or not isinstance(opponent, dict) or any(
                not isinstance(side.get(f), Real)
                or isinstance(side.get(f), bool)
                or not math.isfinite(side.get(f))
                # 線F28：直接摘要天文平均原原樣印，合法平均 ±2 內
                or abs(side.get(f)) > 2.0
                for side in (main, opponent)
                for f in _avg_fields):
        return ""

    def _wld(side):
        # 線F28：直接傳入摘要 wins 原可超過局數原樣印
        # （999勝/1局）；依序以剩餘局數夾限。
        _g = _safe_count(summary.get("games"))
        _w = min(_safe_count(side.get("wins")), _g)
        _l = min(_safe_count(side.get("losses")), _g - _w)
        _d = min(_safe_count(side.get("draws")), _g - _w - _l)
        return f"{_w}勝{_l}敗{_d}和"

    text = (
        f"獎勵統計（零和對稱，{_safe_count(summary.get('games'))} 局）："
        f"正方平均總獎勵 {main['avg_raw']:+.3f}"
        f"（勝負 {main['avg_outcome']:+.3f}、"
        f"血量 {main['avg_hp_shaping']:+.3f}、"
        f"場面 {main['avg_board_shaping']:+.3f}、"
        f"回合效率 {main['avg_efficiency']:+.3f}；"
        f"{_wld(main)}），"
        f"反方平均總獎勵 {opponent['avg_raw']:+.3f}"
        f"（勝負 {opponent['avg_outcome']:+.3f}、"
        f"血量 {opponent['avg_hp_shaping']:+.3f}、"
        f"場面 {opponent['avg_board_shaping']:+.3f}、"
        f"回合效率 {opponent['avg_efficiency']:+.3f}；"
        f"{_wld(opponent)}）")
    _avg_turn = summary.get("avg_turn")
    if isinstance(_avg_turn, Real) \
            and not isinstance(_avg_turn, bool) \
            and math.isfinite(_avg_turn) \
            and 0 <= _avg_turn <= 100:
        text += f"；平均終局回合 {_avg_turn:.1f}"
    _zero = summary.get("zero_sum_check")
    if isinstance(_zero, Real) \
            and not isinstance(_zero, bool) \
            and math.isfinite(_zero) and abs(_zero) <= 4.0:
        text += (f"；零和檢查（雙方平均總和）"
                 f"{_zero:+.3f}（應約 0）")
    return text
