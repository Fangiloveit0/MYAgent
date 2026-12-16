"""Step55：正反方勝利獎勵機制（勝負零和、雙方對稱）。

本模組為純邏輯（不 import torch/brain/simulator），
定義訓練 value target 的獎勵組成，正方（主方）與
反方（對手）用同一套公式、各自視角計算：

- 勝負獎勵：勝 +1、敗 -1、和 -1 雙方各扣防拖（等同敗局）
  （Step132 建、2026-12-15 Nai 定版加重；winner 不在 (0, 1) 視為和局）。
- 血量差 shaping：0.15 * clamp(血量差/20, -1, 1)。
- 場面 shaping：0.10 * clamp(場面攻防差/20, -1, 1)。
  狀態 shaping 合計夾 ±0.25，隨訓練步數衰減至 10%。
- 回合效率：勝負符號 * 0.10 * clamp(1 - 終局回合/20,
  0, 1)；和局額外 -0.05 * clamp(終局回合/40, 0, 1)
  雙方各扣（拖和越久扣越多）。

勝負局各分量雙方互為相反數，raw 零和；和局 outcome
與 efficiency 雙方同扣、非零和。target = clamp(raw,
-1, 1) 夾入 value head 的 tanh 值域。shaping 不翻轉
勝負語意：勝局最差 0.75 > 敗局最好 -0.75 ≥ 和局最好
（-1+shaping-拖延扣分）> 和局最差 -1.00（clamp；
和局等同敗局，拖和完全不划算，Nai 2026-12-15 定版）。

統計：empty_reward_stats/update_reward_stats 累計
正/反方各分量平均與零和檢查（勝負局雙方平均總和
應約 0、含和局為負），format_reward_summary 供
UI/訓練 log 顯示。
"""
import math
from numbers import Integral, Real

WIN_REWARD = 1.0
LOSS_REWARD = -1.0
DRAW_REWARD = -1.0  # 和局雙方各扣（非零和；Nai 2026-12-15 定版，等同敗局 -1）
HP_SHAPING_WEIGHT = 0.15  # Step133 進攻加強
BOARD_SHAPING_WEIGHT = 0.10  # Step133 進攻加強
PASS_PENALTY = 0.04  # 線ME255 全面加強（原0.02）；滿PP空過或漏打臉扣
# 線LD255 進攻性獎勵（Nai 2026-12-15 明示：要有進攻性
# 獎勵不然互拖）：逐動作 credit，夾 [-0.10, +0.15]，
# 勝局最差仍 >0.6、敗局最好仍 <=-0.6，不壓過勝負 ±1，
# 和局 -1 基礎不變。三路（沙盒/一般/針對性）共用
# aggression_reward + value_target(aggression=)。
AGGRESSION_CAP = 0.15
AGGRESSION_FLOOR = -0.10
FACE_DAMAGE_WEIGHT = 0.02  # 線ME255 每點主戰者傷害（原0.012）
FACE_DAMAGE_CAP = 0.10
ATTACK_ACTION_BONUS = 0.02  # 主動攻擊（127-156，原0.01）
AGGRESSION_LETHAL_BONUS = 0.06  # 斬殺/場攻已達斬殺線（原0.04）
LOW_HP_BONUS = 0.025  # 打進敵血 <=5（原0.015）
BOARD_PRESSURE_WEIGHT = 0.006  # 場攻差變化每點（原0.004）
BOARD_PRESSURE_CAP = 0.05
PP_SPEND_WEIGHT = 0.02  # 用掉 PP 比例
PASS_WITH_PLAY_PENALTY = 0.04  # 有牌空過基礎扣（線ME255，原0.025）
IDLE_PP_PENALTY = 0.05  # 空過時未用 PP 比例加扣（原0.035）
MISSED_FACE_BASE = 0.05  # 線ME255 有合法打臉卻結束回合基礎扣
MISSED_FACE_PER_ATK = 0.015  # 漏打臉每點可打臉攻擊加扣
MISSED_FACE_CAP = 0.10
TURN_DRAG_PER_TURN = 0.002  # 第11回合起結束回合拖延扣
TURN_DRAG_CAP = 0.02
# 線LE255 算斬殺獎勵（Nai 明示）：有已證明斬殺線時把握
# 首招 +0.10、錯過 -0.15（錯過斬殺常直接輸掉節奏，
# 扣重於加）；總調整夾 ±0.15，不翻轉勝負語意
# （勝局最差仍 > 敗局最好，見模組 docstring 邊際）。
LETHAL_BONUS = 0.10
LETHAL_MISS_PENALTY = -0.15
LETHAL_ADJUST_CAP = 0.15
TURN_EFFICIENCY_WEIGHT = 0.10  # Step132 加強
MAX_TURNS = 60  # 線KI255：與 sim TURN_LIMIT 同步
EFFICIENCY_HORIZON = 20  # 多數對局10回合內分勝負，效率以20回合遞減
# state shaping（血量+場面）上限 ±0.25
STATE_SHAPING_CAP = round(HP_SHAPING_WEIGHT + BOARD_SHAPING_WEIGHT, 10)
# 全部 shaping（再加回合效率）上限 ±0.35
SHAPING_CAP = round(STATE_SHAPING_CAP + TURN_EFFICIENCY_WEIGHT, 10)


def face_attack_actions(legal_mask) -> list:
    """合法打臉攻擊動作（127+i*6，i=攻擊者序，目標0=主戰者）。

    線ME255 全面進攻：打臉是免費傷害，各決策路徑（沙盒/
    一般/平行/評估/搜尋/教師）共用此判定，有合法打臉時
    遮罩結束回合。壞 mask 回空清單不捏造。"""
    try:
        m = list(legal_mask)
    except Exception:
        return []
    out = []
    for i in range(5):
        a = 127 + i * 6
        try:
            if a < len(m) and float(m[a]) > 0:
                out.append(a)
        except Exception:
            continue
    return out

REWARD_MECHANISM_HINT = (
    "獎勵機制（正反方零和對稱）：勝+1／敗-1／和-1（雙方各扣防拖，等同敗局），"
    "加血量差 shaping（±0.15）、場面 shaping（±0.10）"
    "與回合效率獎勵（越早分勝負幅度越大，上限±0.10）、"
    "進攻性逐動作獎勵（主戰者傷害/斬殺接近/場面壓制/"
    "費用利用/主動攻擊為正，有牌空過/滿PP閒置/拖回合"
    "為負，夾[-0.10,+0.15]不壓過勝負）；"
    "勝負分量雙方互為相反數（和局雙方各扣），同一套公式學習。")


def _strict_float(value):
    # 線F25：字串/bool 原被 float() 解析捏造 shaping/target
    # （hp=["20",0] 滿額、shaping=True 滿額、pass="0.02" 扣分）。
    # 只認 Real（涵蓋 numpy 數值、排除 np.bool_）。
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        return float(value)
    except (OverflowError, ValueError):
        # 線F31：超大整數（10**400）float() 原 OverflowError
        # 使 hp/shaping/target/統計全路徑崩潰；飽和至有限
        # 極值，後續 clamp/shaping 飽和語意不變。
        return 1e308 if value > 0 else -1e308


def _safe_get(obj, key, default=None):
    # 線F31：損壞 dict 子類 get 拋錯原崩潰整輪統計/顯示
    # （且 update 已部分累計留下不一致 stats）。
    try:
        return obj.get(key, default)
    except Exception:
        return default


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
    """勝負獎勵（純函式）：勝 +1、敗 -1、和 -1。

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
    except Exception:
        # 線F31：自訂序列 __getitem__ 拋 RuntimeError 原崩潰。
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
        except Exception:
            # 線F31：自訂容器 __getitem__ 拋錯原崩潰整輪。
            return []
        if not isinstance(entries, (list, tuple)):
            return []
        try:
            return list(entries)
        except Exception:
            # 線F31：list 子類 __iter__ 拋錯原崩潰整輪。
            return []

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
        card = _safe_get(e, "card") if isinstance(e, dict) else None
        hp = _num(_safe_get(card, "hp")) \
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
    """回合效率獎勵：勝負符號 * 0.10 * 剩餘回合比。

    快勝多得、快敗多扣、20 回合後趨近 0；和局雙方
    各扣 -0.05 * 終局回合/max_turns（拖和防制）。
    max_turns 合法正值時效率 horizon 不超過該上限。
    """
    if not _valid_side(player):
        return 0.0
    outcome = outcome_reward(winner, player)
    t = _strict_float(turn)
    if t is None or not math.isfinite(t):
        return 0.0
    # 線F31：max_turns 參數原完全被忽略（傳 10/100 結果
    # 相同）；合法正值時效率 horizon 不超過上限、和局
    # 拖延扣分以該上限為分母，損壞值回預設 MAX_TURNS。
    _mt = _strict_float(max_turns)
    cap_max = _mt if _mt is not None and math.isfinite(_mt) \
        and _mt > 0 else float(MAX_TURNS)
    cap = min(float(EFFICIENCY_HORIZON), cap_max)
    t = max(0.0, t)
    remaining = _clamp(1.0 - t / cap, 0.0, 1.0)
    if not _valid_side(winner):  # 和局拖越久額外扣越多（雙方）
        return -0.05 * _clamp(t / cap_max, 0.0, 1.0)
    sign = 1.0 if outcome > 0 else -1.0
    return sign * TURN_EFFICIENCY_WEIGHT * remaining


def aggression_snapshot(env, actor) -> dict:
    """進攻獎勵用狀態快照（行動前/後各取一次）。

    只讀 env 公開欄位（hp/boards/cur_pp/max_pp/turn），
    損壞值以 0 計不崩潰；場攻只計存活從者 atk。
    """
    if not _valid_side(actor):
        return {}
    def _pair(name):
        try:
            v = getattr(env, name, None)
            return (_finite(v[actor]), _finite(v[1 - actor]))
        except Exception:
            return (0.0, 0.0)
    my_hp, opp_hp = _pair("hp")
    my_pp, _ = _pair("cur_pp")
    my_max_pp, _ = _pair("max_pp")
    def _atk(side):
        total = 0.0
        try:
            entries = env.boards[side]
        except Exception:
            return 0.0
        if not isinstance(entries, (list, tuple)):
            return 0.0
        for f in entries:
            try:
                if _finite(getattr(f, "hp", 0)) > 0:
                    total += min(max(0.0, _finite(
                        getattr(f, "atk", 0))), 1000.0)
            except Exception:
                continue
        return total
    # 線ME255 可打臉總攻：can_attack+can_face 存活從者，
    # 敵守護（可被攻擊者）擋住非無視守護者；漏打臉懲罰依據。
    def _face_atk():
        try:
            mine = env.boards[actor]
            opp_board = env.boards[1 - actor]
        except Exception:
            return 0.0
        if not isinstance(mine, (list, tuple)):
            return 0.0
        ward = False
        if isinstance(opp_board, (list, tuple)):
            ward = any(
                _finite(getattr(t, "hp", 0)) > 0
                and getattr(t, "ward", False)
                and not (getattr(t, "cannot_be_attacked", False)
                         or getattr(t, "intimidate", False)
                         or getattr(t, "ambush", False))
                for t in opp_board)
        total = 0.0
        for f in mine:
            try:
                if (_finite(getattr(f, "hp", 0)) > 0
                        and getattr(f, "can_attack", False)
                        and getattr(f, "can_face", False)
                        and not getattr(f, "cannot_attack", False)
                        and (not ward or getattr(
                            f, "ignore_ward", False))):
                    total += min(max(0.0, _finite(
                        getattr(f, "atk", 0))), 1000.0)
            except Exception:
                continue
        return total
    return {"my_hp": my_hp, "opp_hp": opp_hp,
            "my_atk": _atk(actor), "opp_atk": _atk(1 - actor),
            "face_atk": _face_atk(),
            "cur_pp": my_pp, "max_pp": my_max_pp,
            "turn": _finite(getattr(env, "turn", 0))}


def aggression_breakdown(before, after, action,
                         meaningful=False) -> dict:
    """逐動作進攻性獎勵分解（純函式，線LD255）。

    before/after 為 aggression_snapshot dict；action 為
    ACTION246 索引（攻擊 127-156、結束回合 158）；
    meaningful 表示結束回合當下仍有有意義合法動作。
    分量（線ME255 全面加強）：主戰者傷害 +0.02/點（上限
    0.10）、斬殺或場攻達斬殺線 +0.06、打進敵血<=5
    +0.025、主動攻擊 +0.02、場攻差變化 ±0.006/點
    （上限 ±0.05）、用掉 PP 比例 +0.02；有牌空過
    -(0.04+0.05*未用PP比)（第4回合前減半，護開局留牌，
    但漏打臉不減半）、有合法打臉卻結束回合漏打臉扣
    -(0.05+0.015*可打臉總攻，上限0.10)、第11回合起結束
    回合拖延扣至 -0.02。總和夾 [-0.10, +0.15]。
    斬殺接近只在該動作造成傷害或場攻增加時給，防
    低血局面反覆刷分；損壞輸入回全 0 不捏造。
    """
    zero = {"face_damage": 0.0, "lethal": 0.0, "attack": 0.0,
            "board_pressure": 0.0, "pp_spend": 0.0,
            "pass_penalty": 0.0, "missed_face": 0.0,
            "turn_drag": 0.0, "total": 0.0}
    if not isinstance(before, dict) or not isinstance(after, dict) \
            or not before or not after:
        return zero
    if isinstance(action, bool) or not isinstance(action, Integral):
        return zero
    def _g(d, k):
        return _finite(_safe_get(d, k))
    dmg = max(0.0, _g(before, "opp_hp") - _g(after, "opp_hp"))
    face = min(FACE_DAMAGE_CAP, FACE_DAMAGE_WEIGHT * dmg)
    my_atk_after = _g(after, "my_atk")
    atk_gain = my_atk_after - _g(before, "my_atk")
    opp_hp_after = _g(after, "opp_hp")
    lethal = 0.0
    if opp_hp_after <= 0 and dmg > 0:
        lethal = AGGRESSION_LETHAL_BONUS
    elif dmg > 0 or atk_gain > 0:
        if 0 < opp_hp_after <= my_atk_after:
            lethal = AGGRESSION_LETHAL_BONUS
        elif dmg > 0 and opp_hp_after <= 5:
            lethal = LOW_HP_BONUS
    attack = ATTACK_ACTION_BONUS if 127 <= int(action) <= 156 else 0.0
    pressure_delta = ((my_atk_after - _g(after, "opp_atk"))
                      - (_g(before, "my_atk")
                         - _g(before, "opp_atk")))
    pressure = _clamp(BOARD_PRESSURE_WEIGHT * pressure_delta,
                      -BOARD_PRESSURE_CAP, BOARD_PRESSURE_CAP)
    max_pp = _g(before, "max_pp")
    pp_spend = 0.0
    pass_pen = 0.0
    missed_face = 0.0
    drag = 0.0
    turn = _g(before, "turn")
    if int(action) == 158:  # 結束回合
        if meaningful:
            idle_ratio = (_clamp(_g(before, "cur_pp") / max_pp,
                                 0.0, 1.0) if max_pp > 0 else 0.0)
            pass_pen = -(PASS_WITH_PLAY_PENALTY
                         + IDLE_PP_PENALTY * idle_ratio)
            if turn < 4:
                pass_pen *= 0.5
        # 線ME255 漏打臉：免費傷害不打就結束回合重扣，
        # 不受 PP 已花完/開局減半影響（截圖 PP0 漏打4傷）。
        _face_atk = max(0.0, _g(before, "face_atk"))
        if _face_atk > 0:
            missed_face = -min(
                MISSED_FACE_CAP,
                MISSED_FACE_BASE
                + MISSED_FACE_PER_ATK * _face_atk)
        if turn >= 11:
            drag = -min(TURN_DRAG_CAP,
                        TURN_DRAG_PER_TURN * (turn - 10))
    elif max_pp > 0:
        spent = max(0.0, _g(before, "cur_pp")
                    - _g(after, "cur_pp"))
        pp_spend = PP_SPEND_WEIGHT * _clamp(spent / max_pp, 0.0, 1.0)
    total = _clamp(face + lethal + attack + pressure
                   + pp_spend + pass_pen + missed_face + drag,
                   AGGRESSION_FLOOR, AGGRESSION_CAP)
    return {"face_damage": round(face, 6),
            "lethal": round(lethal, 6),
            "attack": round(attack, 6),
            "board_pressure": round(pressure, 6),
            "pp_spend": round(pp_spend, 6),
            "pass_penalty": round(pass_pen, 6),
            "missed_face": round(missed_face, 6),
            "turn_drag": round(drag, 6),
            "total": round(total, 6)}


def aggression_reward(before, after, action,
                      meaningful=False) -> float:
    """逐動作進攻性獎勵總量（夾 [-0.10, +0.15]）。"""
    return aggression_breakdown(
        before, after, action, meaningful)["total"]



def reward_breakdown(winner, player, hp, board_values, turn,
                     shaping=None, aggression=0.0) -> dict:
    """單方終局獎勵分解（純函式）。

    shaping 明確給定時用之（訓練樣本以該狀態當下的
    血量/場面 shaping 計，hp/board 分量仍以終局值
    呈現供統計對照）；未給定以終局 hp/board 計。
    回傳 {outcome, hp_shaping, board_shaping, efficiency,
    shaping, raw, target}；勝負局 raw 雙方互為相反數
    （和局雙方各扣非零和），target = clamp(raw, -1, 1) 為 value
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
    aggression_value = (_clamp(_finite(aggression),
                               AGGRESSION_FLOOR, AGGRESSION_CAP)
                        if _valid_side(player) else 0.0)
    raw = outcome + shaping_value + efficiency + aggression_value
    _result = ("draws" if not _valid_side(winner)
               or not _valid_side(player)
               else "wins" if winner == player else "losses")
    return {"outcome": outcome, "result": _result,
            "hp_shaping": hp_term,
            "board_shaping": board_term,
            "efficiency": efficiency,
            "aggression": aggression_value,
            "shaping": shaping_value,
            "raw": raw, "target": _clamp(raw)}


STRATEGIC_BONUS_CAP = 0.08  # 線LF255 對手建模獎勵上限
# 線LN255 融合資源獎懲（Nai 截圖回合1痴迷才女連融3張
# 只剩自己）：融合免費且原 meaningful 含融合，guard 逼
# 模型以融合代替結束回合；手牌資源無價格。逐融合動作
# 以素材價值/即時收益/門檻解鎖/手牌耗盡計 adjust，
# 夾 [-0.12,+0.06] 不翻勝負；無收益浪費融合另由
# shared_model masking（見 wasteful_fusion_actions）。
FUSION_ADJUST_FLOOR = -0.12
FUSION_ADJUST_CAP = 0.06
FUSION_WASTE_MASK_THRESHOLD = -0.055



def _fusion_card_value(card) -> float:
    """手牌素材價值粗估（費用+身材+效果存在），純函式。"""
    if not isinstance(card, dict):
        return 0.0
    cost = max(0.0, _finite(card.get("cost")))
    atk = max(0.0, _finite(card.get("atk")))
    hp = max(0.0, _finite(card.get("hp")))
    v2 = card.get("effects_v2") or {}
    branches = v2.get("branches") or [] if isinstance(v2, dict) else []
    kw = card.get("keywords") or []
    value = 0.55 + 0.28 * cost + 0.10 * (atk + hp)
    if branches:
        value += 0.35
    if isinstance(kw, (list, tuple)) and kw:
        value += 0.20
    if card.get("unusable") or (isinstance(v2, dict)
                                and v2.get("unusable")):
        value *= 0.25  # 核類不可用素材本就只能融合/留手
    return value


def fusion_assessment(target, material, hand_size, turn,
                      cur_pp=0, board_space=5,
                      material_returns=False) -> dict:
    """一次手牌融合的資源評估（線LN255，純函式）。

    benefit：hand_fusion 即時分支（召喚身材/抽牌/傷害/
    回復/變身/紋章/關鍵字，restore_pp 負值為付費成本，
    PP 不足付費段不發則收益打折）＋門檻解鎖（fused_
    count/kind/cost_sum 本次跨門檻，如才女 fused>=1
    超進化吸血只值小額未來收益，第二次起不再解鎖）。
    cost：素材價值（變身留手素材 material_returns 時
    大幅折減）＋手牌耗盡（融後剩<=1 重扣、剩2 輕扣）
    ＋前期低收益（T<=2 且 benefit<素材價值）。
    adjust 夾 [FUSION_ADJUST_FLOOR, FUSION_ADJUST_CAP]；
    wasteful=adjust<=門檻且無即時場面收益，供 masking。
    損壞輸入回中性 0 不捏造。"""
    neutral = {"benefit": 0.0, "material_value": 0.0,
               "hand_penalty": 0.0, "adjust": 0.0,
               "wasteful": False, "threshold_unlock": False}
    if not isinstance(target, dict) \
            or not isinstance(material, dict):
        return neutral
    v2 = target.get("effects_v2") or {}
    branches = v2.get("branches") or [] \
        if isinstance(v2, dict) else []
    if not isinstance(branches, (list, tuple)):
        branches = []
    pp = max(0.0, _finite(cur_pp))
    benefit = 0.0
    immediate = 0.0
    for br in branches:
        if not isinstance(br, dict) \
                or br.get("trigger") != "hand_fusion":
            continue
        # 條件分支（種類數門檻變身等）未達不計即時收益
        if br.get("condition_type") not in (None, "none"):
            continue
        acts = br.get("actions") or []
        pay = sum(-_finite(a.get("value")) for a in acts
                  if isinstance(a, dict)
                  and a.get("action_type") == "restore_pp"
                  and _finite(a.get("value")) < 0)
        if pay > pp:
            continue  # 付費段不發（如 PP<2 融瑟霏無召喚）
        benefit -= 0.10 * pay
        for a in acts:
            if not isinstance(a, dict):
                continue
            at = a.get("action_type")
            val = _finite(a.get("value"))
            if at == "summon_follower" and board_space > 0:
                gain = 0.35 + 0.16 * (max(0.0, val)
                                      + max(0.0, _finite(
                                          a.get("hp_value"))))
                benefit += gain; immediate += gain
            elif at in ("draw", "tutor"):
                benefit += 0.55 * max(0.0, val)
                immediate += 0.55 * max(0.0, val)
            elif at in ("dmg_face", "dmg_leader",
                        "damage_leader"):
                benefit += 0.30 * max(0.0, val)
                immediate += 0.30 * max(0.0, val)
            elif at in ("dmg_follower", "destroy_follower",
                        "destroy_amulet"):
                benefit += 0.45
                immediate += 0.45
            elif at == "heal":
                benefit += 0.12 * max(0.0, val)
            elif at == "transform_self_in_hand":
                benefit += 0.80; immediate += 0.80
            elif at in ("gain_emblem", "gain_keyword",
                        "buff_self", "gain_evidence",
                        "restore_pp"):
                if val > 0 or at != "restore_pp":
                    benefit += 0.30
    # 門檻解鎖：本次融合使 fused_count/kind/cost_sum 跨線
    fused_before = int(_finite(target.get("fused_count")))
    kind_before = len({str(k) for k in
                       (target.get("fused_kinds") or [])})
    mat_name = str(material.get("name") or "")
    kind_after = kind_before + (
        0 if mat_name in {str(k) for k in
                          (target.get("fused_kinds") or [])}
        else 1)
    cost_before = _finite(target.get("fused_cost_sum"))
    cost_after = cost_before + max(
        0.0, _finite(material.get("cost")))
    unlock = False
    for br in branches:
        if not isinstance(br, dict):
            continue
        metric = br.get("condition_metric")
        thr = _finite(br.get("condition_threshold"))
        if thr <= 0:
            continue
        before = after = None
        if metric == "fused_count":
            before, after = fused_before, fused_before + 1
        elif metric == "self_fusion_kind_count":
            before, after = kind_before, kind_after
        elif metric == "self_fusion_cost_sum":
            before, after = cost_before, cost_after
        if before is not None and before < thr <= after:
            unlock = True
    if unlock:
        benefit += 0.45  # 未來收益折現，非即時場面
    mat_value = _fusion_card_value(material)
    if material_returns:
        mat_value *= 0.20
    hand_after = int(_finite(hand_size)) - 1
    hand_pen = 0.0
    if hand_after <= 1:
        hand_pen = 0.55
    elif hand_after == 2:
        hand_pen = 0.22
    early_pen = 0.0
    if _finite(turn) <= 2 and benefit < mat_value:
        early_pen = 0.25
    net = benefit - mat_value - hand_pen - early_pen
    adjust = _clamp(0.045 * net, FUSION_ADJUST_FLOOR,
                    FUSION_ADJUST_CAP)
    return {"benefit": round(benefit, 4),
            "material_value": round(mat_value, 4),
            "hand_penalty": round(hand_pen + early_pen, 4),
            "adjust": round(adjust, 6),
            "wasteful": bool(
                adjust <= FUSION_WASTE_MASK_THRESHOLD
                and immediate <= 0.0),
            "threshold_unlock": bool(unlock)}



def fusion_adjust_for_action(env, actor, action) -> float:
    """由 env 手牌解碼融合動作 adjust（線LN255 三路共用）；
    非融合/損壞回 0。素材變身留手折減同 shared_model。"""
    try:
        action = int(action); actor = int(actor)
    except (TypeError, ValueError):
        return 0.0
    if action < 165 or action >= 246:
        return 0.0
    rel = action - 165
    i, j = rel // 9, rel % 9
    try:
        hand = env.hands[actor]
        target, material = hand[i], hand[j]
        board_space = 5 - len(env.boards[actor])
        cur_pp = float(env.cur_pp[actor])
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return 0.0
    mat_v2 = (material.get("effects_v2") or {}) \
        if isinstance(material, dict) else {}
    returns = any(
        isinstance(br, dict)
        and br.get("trigger") == "hand_fused_as_material"
        and any(isinstance(a, dict)
                and a.get("action_type")
                == "transform_self_in_hand"
                for a in (br.get("actions") or []))
        for br in (mat_v2.get("branches") or []))
    return fusion_assessment(
        target, material, len(hand), turn, cur_pp=cur_pp,
        board_space=board_space,
        material_returns=returns)["adjust"]


TRAINING_TARGET_MODE = "outcome_only"  # Step326 大方向：搜尋當老師


def training_value_target(winner, player) -> float:
    """訓練 target 只留勝負：勝+1、敗-1、和-1。

    Step326（Nai 同意改大方向）：手寫 shaping/效率/進攻/
    斬殺/戰略/融合獎勵不再入訓練 target，避免補丁式獎勵
    互相干擾；相關評估保留作 masking、診斷與監控。policy
    改由搜尋蒸餾（ExIt/Gumbel）提供改進方向，value 只學
    真實結局。舊 buffer 含手寫獎勵 target，啟用後應隔離。
    """
    if not _valid_side(player):
        return DRAW_REWARD
    return outcome_reward(winner, player)


def value_target(winner, player, shaping, turn, pass_penalty=0.0,
                 aggression=0.0, lethal_adjust=0.0,
                 strategic_bonus=0.0,
                 fusion_adjust=0.0) -> float:
    """訓練樣本 value target：勝負+shaping+效率-空過
    +進攻獎勵+斬殺調整+戰略獎勵，clamp [-1,1]。
    總量不翻勝負（勝局最差 > 敗局最好）。
    """
    if not _valid_side(player):
        # 線F28：無效視角不加 shaping/pass 懲罰捏造 target。
        return DRAW_REWARD
    raw = (outcome_reward(winner, player)
           + _clamp(shaping, -STATE_SHAPING_CAP,
                    STATE_SHAPING_CAP)
           + turn_efficiency(winner, player, turn)
           - _clamp(_finite(pass_penalty), 0.0, PASS_PENALTY)
           + _clamp(_finite(aggression),
                    AGGRESSION_FLOOR, AGGRESSION_CAP)
           + _clamp(_finite(lethal_adjust),
                    -LETHAL_ADJUST_CAP, LETHAL_ADJUST_CAP)
           + _clamp(_finite(strategic_bonus),
                    -STRATEGIC_BONUS_CAP, STRATEGIC_BONUS_CAP)
           + _clamp(_finite(fusion_adjust),
                    FUSION_ADJUST_FLOOR, FUSION_ADJUST_CAP))
    return _clamp(raw)


def episode_rewards(winner, hp, board_values, turn) -> dict:
    """一局雙方終局獎勵分解 {"0": ..., "1": ...}。

    以終局血量/場面計 shaping；勝負局雙方 raw/target
    互為相反數（和局雙方各扣），統計與 UI 顯示用。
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
        "aggression_sum": 0.0,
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
        _safe_get(stats_side, "games")) + 1
    # 線F23：outcome=inf 原計勝但總和以 0 累計，勝場
    # 與平均獎勵互相矛盾；非有限 outcome 以和局計。
    outcome = _finite(_safe_get(breakdown, "outcome"))
    # 線KJ255：和局 -1 與敗局 -1 同值，outcome 無法區分，
    # 以 breakdown 的 result 欄位分類；舊格式無 result 時
    # 以門檻回退（舊和局 -0.8 落 draws）。
    _result = _safe_get(breakdown, "result")
    if _result in ("wins", "losses", "draws"):
        key = _result
    else:
        key = ("wins" if outcome > 0.5 else
               "losses" if outcome < -0.9 else "draws")
    stats_side[key] = _safe_count(_safe_get(stats_side, key)) + 1
    for field in ("outcome", "hp_shaping", "board_shaping",
                  "efficiency", "aggression", "raw", "target"):
        # 線F28：損壞 breakdown 天文數字原使總和溢位 inf，
        # 平均再歸 0；合法分量恆在 ±2 內，貢獻夾限且
        # 總和非有限時保留舊值。
        _prev = _finite(_safe_get(stats_side, f"{field}_sum"))
        _new = _prev + _clamp(_finite(_safe_get(breakdown, field)),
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
    reward = _safe_get(result, "reward")
    if not isinstance(reward, dict):
        return stats
    # 線F25：main_is_first=None/"false" 原以 falsy 翻轉主方
    # 視角，勝負統計對調；非 bool 視為損壞結果跳過。
    _mif = _safe_get(result, "main_is_first", True)
    if not isinstance(_mif, bool):
        return stats
    main_player = 0 if _mif else 1
    main = _safe_get(reward, str(main_player)) or _safe_get(reward, main_player)
    opp = _safe_get(reward, str(1 - main_player)) or _safe_get(
        reward, 1 - main_player)
    if not isinstance(main, dict) or not isinstance(opp, dict):
        return stats
    # 線B21：損壞統計（games 字串、main 非 dict）原崩潰
    # 整輪訓練 log，改正規化後續累計。
    stats["games"] = _safe_count(_safe_get(stats, "games")) + 1
    if not isinstance(_safe_get(stats, "main"), dict):
        stats["main"] = empty_reward_stats()["main"]
    if not isinstance(_safe_get(stats, "opponent"), dict):
        stats["opponent"] = empty_reward_stats()["opponent"]
    _update_side(stats["main"], main)
    _update_side(stats["opponent"], opp)
    turn = _safe_get(result, "turn")
    if turn is not None:
        try:
            _t = _finite(turn, -1.0)
            # 線F28：天文數字 turn 原進平均終局回合；
            # 回合上限 40，超過 100 視為損壞不計。
            if _t < 0 or _t > 100:
                raise ValueError
            # 線F31：損壞累計器（_turn_sum 天文/負值、
            # _turn_games 與總局數矛盾）原使 avg_turn
            # 變天文/負值/被稀釋；不一致先重置再累計。
            _tg = _safe_count(_safe_get(stats, "_turn_games"))
            _ts = _finite(_safe_get(stats, "_turn_sum"), -1.0)
            if _tg == 0 or _tg > stats["games"] \
                    or not 0 <= _ts <= 100 * _tg:
                _tg, _ts = 0, 0.0
            stats["_turn_sum"] = _ts + _t
            # 線B21：分母原用總局數，缺 turn 的局使
            # 平均終局回合被低估，改只計有 turn 的局。
            stats["_turn_games"] = _tg + 1
            stats["avg_turn"] = round(
                stats["_turn_sum"] / stats["_turn_games"], 2)
        except (TypeError, ValueError):
            pass
    return stats


def _side_averages(side) -> dict:
    if not isinstance(side, dict):
        return {"games": 0}
    games = _safe_count(_safe_get(side, "games"))
    if not games:
        return {"games": 0}
    # 線F25：勝/敗/和原可大於局數（wins=2/games=1）矛盾顯示。
    # 線F28：各夾局數仍可合計 3 倍局數（1勝1敗1和/1局），
    # 依序以剩餘局數夾限；平均原可天文數字，夾 ±2。
    _wins = min(_safe_count(_safe_get(side, "wins")), games)
    _losses = min(_safe_count(_safe_get(side, "losses")), games - _wins)
    _draws = min(_safe_count(_safe_get(side, "draws")),
                 games - _wins - _losses)
    avg = {"games": games, "wins": _wins,
           "losses": _losses, "draws": _draws}
    for field in ("outcome", "hp_shaping", "board_shaping",
                  "efficiency", "aggression", "raw", "target"):
        avg[f"avg_{field}"] = round(_clamp(
            _finite(_safe_get(side, f"{field}_sum")) / games,
            -2.0, 2.0), 4)
    return avg


def reward_stats_summary(stats) -> dict:
    """可序列化摘要：雙方各分量平均 + 零和檢查。"""
    if not isinstance(stats, dict):
        return {"games": 0}
    main = _side_averages(_safe_get(stats, "main"))
    opponent = _side_averages(_safe_get(stats, "opponent"))
    # 線F31：頂層 games 與雙方 games 矛盾（10 局但雙方
    # 各 1 局）原摘要/顯示捏造局數、WLD 與局數不符；
    # 以雙方一致的局數為準，不一致視損壞不捏造。
    if not main.get("games") \
            or main.get("games") != opponent.get("games"):
        return {"games": 0}
    zero_sum = None
    if main.get("avg_raw") is not None \
            and opponent.get("avg_raw") is not None:
        zero_sum = round(main["avg_raw"] + opponent["avg_raw"], 4)
    # 線F25：avg_turn 原原樣透傳 NaN/字串，摘要寫入 JSON
    # 成非法字面；損壞/負值回 None 不捏造。
    _avg_turn = _finite(_safe_get(stats, "avg_turn"), -1.0)
    return {"games": main["games"],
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
            or not _safe_count(_safe_get(stats, "games")):
        return ""
    try:
        _is_summary = "zero_sum_check" in stats
    except Exception:
        return ""
    summary = stats if _is_summary \
        else reward_stats_summary(stats)
    if not _safe_count(_safe_get(summary, "games")):
        return ""
    main = _safe_get(summary, "main") or {}
    opponent = _safe_get(summary, "opponent") or {}
    # 線F23：損壞摘要（avg_* 字串、avg_turn 字串/NaN）
    # 原格式化崩潰或印 nan；平均值壞即不顯示不捏造，
    # avg_turn/zero_sum 壞則省略該段。
    _avg_fields = ("avg_raw", "avg_outcome", "avg_hp_shaping",
                   "avg_board_shaping", "avg_efficiency")
    if not isinstance(main, dict) \
            or not isinstance(opponent, dict) or any(
                _strict_float(_safe_get(side, f)) is None
                or not math.isfinite(_strict_float(_safe_get(side, f)))
                # 線F28：直接摘要天文平均原原樣印，合法平均 ±2 內
                # 線F31：超大整數平均原 isfinite OverflowError 崩潰。
                or abs(_strict_float(_safe_get(side, f))) > 2.0
                for side in (main, opponent)
                for f in _avg_fields):
        return ""

    def _wld(side):
        # 線F28：直接傳入摘要 wins 原可超過局數原樣印
        # （999勝/1局）；依序以剩餘局數夾限。
        _g = _safe_count(_safe_get(summary, "games"))
        _w = min(_safe_count(_safe_get(side, "wins")), _g)
        _l = min(_safe_count(_safe_get(side, "losses")), _g - _w)
        _d = min(_safe_count(_safe_get(side, "draws")), _g - _w - _l)
        return f"{_w}勝{_l}敗{_d}和"

    text = (
        f"獎勵統計（零和對稱，{_safe_count(_safe_get(summary, 'games'))} 局）："
        f"正方平均總獎勵 {_safe_get(main, 'avg_raw'):+.3f}"
        f"（勝負 {_safe_get(main, 'avg_outcome'):+.3f}、"
        f"血量 {_safe_get(main, 'avg_hp_shaping'):+.3f}、"
        f"場面 {_safe_get(main, 'avg_board_shaping'):+.3f}、"
        f"回合效率 {_safe_get(main, 'avg_efficiency'):+.3f}；"
        f"{_wld(main)}），"
        f"反方平均總獎勵 {_safe_get(opponent, 'avg_raw'):+.3f}"
        f"（勝負 {_safe_get(opponent, 'avg_outcome'):+.3f}、"
        f"血量 {_safe_get(opponent, 'avg_hp_shaping'):+.3f}、"
        f"場面 {_safe_get(opponent, 'avg_board_shaping'):+.3f}、"
        f"回合效率 {_safe_get(opponent, 'avg_efficiency'):+.3f}；"
        f"{_wld(opponent)}）")
    _agg_main = _strict_float(_safe_get(main, "avg_aggression"))
    _agg_opp = _strict_float(_safe_get(opponent, "avg_aggression"))
    if _agg_main is not None and _agg_opp is not None \
            and math.isfinite(_agg_main) and math.isfinite(_agg_opp) \
            and abs(_agg_main) <= 2.0 and abs(_agg_opp) <= 2.0:
        text += (f"；進攻獎勵平均 正方 {_agg_main:+.3f}"
                 f"／反方 {_agg_opp:+.3f}")
    _avg_turn = _strict_float(_safe_get(summary, "avg_turn"))
    if _avg_turn is not None and math.isfinite(_avg_turn) \
            and 0 <= _avg_turn <= 100:
        text += f"；平均終局回合 {_avg_turn:.1f}"
    _zero = _strict_float(_safe_get(summary, "zero_sum_check"))
    if _zero is not None and math.isfinite(_zero) \
            and abs(_zero) <= 4.0:
        # 線F31：和局雙方各扣，總和為負屬正常，原「應約 0」
        # 使全和局統計看似異常。
        text += (f"；零和檢查（雙方平均總和）"
                 f"{_zero:+.3f}（勝負局應約 0，和局為負）")
    return text
