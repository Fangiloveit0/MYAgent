# -*- coding: utf-8 -*-
"""線LG255：預測怎麼贏——勝率預測與規劃（Nai 2026-12-16 明示）。

不只算兩回合斬殺，重點讓模型預測怎麼才會贏。本模組在既有
ISMCTS（module_4_brain 決定化樹）與 value 校準（calibration.py
Platt/isotonic）之上補四件，契約 246/32/24 不擴、buffer
schema 不變、模型架構不變（舊權重可續訓）：

1. 勝負關鍵因素 win_key_factors：血差/場面攻血/手牌/牌庫/
   PP/EP/SEP/斬殺距離（可打臉總攻 vs 敵血+預估回復）/
   對手下回合斬殺威脅/守護牆。純公開資訊；對手回復僅接受
   外部估計參數（牌型先驗），不偷看對手手牌。
2. 啟發式勝率 heuristic_win_probability：關鍵因素 logistic
   映射，作 rollout 地平線估值與模型 value 的對照/融合，
   不是校準後機率（明示 heuristic）。
3. 蒙地卡羅 rollout monte_carlo_rollout / plan_win_path：
   可選深度（回合數）/模擬次數/時間預算（ms，明示回報實際
   完成數與是否逾時截斷）；policy 可注入（模型貪婪/啟發式/
   隨機），Alt+S 與沙盒共用。plan_win_path 對每個候選根動作
   以共同隨機種子 rollout 排名，給「怎麼贏」路徑摘要
   （斬殺競速/場面壓制/資源戰/防守求生）與關鍵因素。
4. 訓練輔助目標 outcome_aux_*：最終勝負二元標籤（勝1/敗0，
   和局0——和局懲罰 -1 等同敗局定版）與 BCE 輔助損失權重，
   供 shared_model 訓練在 value Huber 之外加小權重 BCE，
   逼 value 頭直接預測最終勝負（不新增 head、不改架構）。

value 校準整合 combine_win_probability：模型 value（可套
calibration 校準）+ rollout 勝率 + 啟發式勝率加權融合，
回報各來源與權重，不把任一來源假裝成確定勝率。
"""
import math
import random
import time

# 深度預設（回合數=雙方各走的回合上限、地平線步數上限）：
# Alt+S 即時用 shallow/standard，沙盒離線分析可用 deep。
DEPTH_PRESETS = {
    "shallow": {"depth_turns": 2, "simulations": 16,
                "time_budget_ms": 300},
    "standard": {"depth_turns": 4, "simulations": 32,
                 "time_budget_ms": 800},
    "deep": {"depth_turns": 8, "simulations": 64,
             "time_budget_ms": 3000},
}
MAX_SIMULATIONS = 512
MAX_DEPTH_TURNS = 30
MAX_STEPS_PER_ROLLOUT = 1000
END_TURN_ACTION = 158

# 輔助勝負 BCE 權重：小於 value Huber 權重（shared_model
# VALUE_LOSS_WEIGHT），只作方向校準不主導梯度。
OUTCOME_AUX_WEIGHT = 0.25


def _finite(value, default=0.0):
    if isinstance(value, bool):
        return default
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return v if math.isfinite(v) else default


def _clamp_int(value, default, lo, hi):
    if isinstance(value, bool):
        return default
    try:
        v = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, v))


def _board(env, side):
    try:
        return [f for f in env.boards[side] if getattr(f, "hp", 0) > 0]
    except Exception:
        return []


def _ready_face_damage(board):
    """本回合可打臉總攻（can_face 且未耗盡攻擊次數，含雙重攻擊）。"""
    total = 0
    for f in board:
        if not getattr(f, "can_face", False):
            continue
        if getattr(f, "cannot_attack", False):
            continue
        left = int(getattr(f, "attack_count", 1) or 1) \
            - int(getattr(f, "attacks_used", 0) or 0)
        if left > 0:
            total += max(0, int(getattr(f, "atk", 0) or 0)) * left
    return total


def _next_turn_face_damage(board):
    """下回合場面總攻（不論本回合攻擊權，存活即威脅）。"""
    total = 0
    for f in board:
        if getattr(f, "cannot_attack", False):
            continue
        total += max(0, int(getattr(f, "atk", 0) or 0)) \
            * max(1, int(getattr(f, "attack_count", 1) or 1))
    return total


def win_key_factors(env, side, opp_heal_estimate=0.0,
                    my_heal_estimate=0.0,
                    opp_prior_cards=None) -> dict:
    """勝負關鍵因素（side 視角，純公開資訊）。

    opp_heal_estimate：對手牌型預估回復量（外部先驗，如
    護符主教高、快攻低），計入斬殺距離；不讀對手手牌。
    lethal_distance<=0 表示場面可打臉傷害已達斬殺線
    （未計守護阻擋與手牌直傷，另以 ward_wall 明示）。
    """
    side = 1 if side == 1 else 0
    opp = 1 - side
    my_board, opp_board = _board(env, side), _board(env, opp)
    my_hp = _finite(env.hp[side], 20.0)
    opp_hp = _finite(env.hp[opp], 20.0)
    opp_heal = max(0.0, _finite(opp_heal_estimate))
    my_heal = max(0.0, _finite(my_heal_estimate))
    ready = _ready_face_damage(my_board)
    opp_threat = _next_turn_face_damage(opp_board)
    my_ward = sum(1 for f in my_board if getattr(f, "ward", False))
    opp_ward = sum(1 for f in opp_board if getattr(f, "ward", False))
    factors = {
        "side": side,
        "turn": int(getattr(env, "turn", 1) or 1),
        "hp_diff": my_hp - opp_hp,
        "my_hp": my_hp, "opp_hp": opp_hp,
        "board_atk_diff": sum(f.atk for f in my_board)
        - sum(f.atk for f in opp_board),
        "board_hp_diff": sum(f.hp for f in my_board)
        - sum(f.hp for f in opp_board),
        "board_count_diff": len(my_board) - len(opp_board),
        "hand_diff": len(env.hands[side]) - len(env.hands[opp]),
        "deck_diff": len(env.decks[side]) - len(env.decks[opp]),
        "pp_diff": _finite(env.max_pp[side]) - _finite(env.max_pp[opp]),
        "ep_diff": _finite(env.ep[side]) - _finite(env.ep[opp]),
        "sep_diff": _finite(env.sep[side]) - _finite(env.sep[opp]),
        "ready_face_damage": ready,
        "opp_heal_estimate": opp_heal,
        # 斬殺距離：還差多少打臉傷害（計對手預估回復）
        "lethal_distance": opp_hp + opp_heal - ready,
        "lethal_now": bool(ready >= opp_hp + opp_heal
                           and opp_ward == 0),
        "opp_ward_wall": opp_ward,
        "my_ward_wall": my_ward,
        # 對手下回合斬殺威脅：場面總攻 vs 我血+預估回復
        "opp_next_turn_damage": opp_threat,
        "death_distance": my_hp + my_heal - opp_threat,
        "death_threat": bool(opp_threat >= my_hp + my_heal
                             and my_ward == 0),
        "graveyard_diff": _finite(env.graveyard[side])
        - _finite(env.graveyard[opp]),
    }
    # 線LM255：被斬機率（公開場攻/策動/進化+先驗手牌
    # 超幾何，不讀對手手牌身分）
    try:
        from opponent_model import opponent_lethal_probability
        _lethal = opponent_lethal_probability(
            env, side, opp_prior_cards)
    except Exception:
        _lethal = {"probability": 0.0, "expected_damage": 0.0,
                   "prior_known": False}
    factors["opp_lethal_probability"] = round(
        _lethal["probability"], 4)
    factors["expected_opp_damage"] = round(
        _lethal["expected_damage"], 3)
    factors["opp_lethal_prior_known"] = bool(
        _lethal["prior_known"])
    # 線LO255 多回合被斬曲線（依對手牌型/費用節奏）
    factors["opp_lethal_probability_horizon"] = round(
        _finite(_lethal.get("probability_horizon")), 4)
    factors["expected_opp_damage_horizon"] = round(
        _finite(_lethal.get("expected_damage_horizon")), 3)
    factors["opp_lethal_curve"] = _lethal.get("curve") or []
    factors["opp_lethal_window_offset"] = _lethal.get(
        "lethal_window_offset")
    return factors


# 關鍵因素 -> 啟發式勝率 logistic 係數（經驗尺度，非擬合值；
# 真校準走 calibration.py 自我對局擬合，本映射僅作 rollout
# 地平線估值與方向對照，顯示時須標 heuristic/未校準）。
_FACTOR_WEIGHTS = {
    "hp_diff": 0.16,
    "board_atk_diff": 0.14,
    "board_hp_diff": 0.05,
    "board_count_diff": 0.22,
    "hand_diff": 0.28,
    "deck_diff": 0.03,
    "pp_diff": 0.10,
    "ep_diff": 0.18,
    "sep_diff": 0.30,
    "graveyard_diff": 0.01,
}


def heuristic_win_probability(env, side, opp_heal_estimate=0.0,
                              my_heal_estimate=0.0,
                              opp_prior_cards=None) -> float:
    """啟發式勝率 [0,1]（side 視角）。終局回確定值。"""
    side = 1 if side == 1 else 0
    if getattr(env, "done", False):
        if env.winner == side:
            return 1.0
        return 0.0  # 敗或和局（和局等同敗局定版）
    f = win_key_factors(env, side, opp_heal_estimate,
                        my_heal_estimate,
                        opp_prior_cards=opp_prior_cards)
    score = sum(w * _finite(f[k]) for k, w in _FACTOR_WEIGHTS.items())
    # 斬殺/死亡距離非線性：越接近斬殺線權重越大
    if f["lethal_now"]:
        score += 3.0
    elif f["lethal_distance"] <= 4:
        score += 0.35 * (5 - f["lethal_distance"])
    # 線LM255：被斬機率直接壓低勝率估計
    score -= 2.5 * _finite(f.get("opp_lethal_probability"))
    # 多回合曲線折扣計入：下回合不死但3-4回合內高機率
    # 被斬，勝率估計亦下修（提前防守價值）
    score -= 1.2 * max(0.0, _finite(
        f.get("opp_lethal_probability_horizon"))
        - _finite(f.get("opp_lethal_probability")))
    if f["death_threat"]:
        score -= 3.0
    elif f["death_distance"] <= 4:
        score -= 0.35 * (5 - f["death_distance"])
    # 後期牌庫見底懲罰（抽乾判負）
    if len(env.decks[side]) <= 3:
        score -= 0.4 * (4 - len(env.decks[side]))
    if len(env.decks[1 - side]) <= 3:
        score += 0.4 * (4 - len(env.decks[1 - side]))
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, score))))


def combine_win_probability(model_value=None, rollout_win_rate=None,
                            heuristic_prob=None, calibration=None,
                            weights=None) -> dict:
    """融合勝率來源（模型 value/rollout/啟發式），明示權重。

    model_value 為 [-1,1]；有 calibration 時先套校準映射，
    無校準以線性 (v+1)/2 並標 calibrated=False。缺來源自動
    重新正規化權重；全缺回 0.5 明示無來源。
    """
    sources = {}
    calibrated = False
    if model_value is not None:
        v = max(-1.0, min(1.0, _finite(model_value)))
        if calibration is not None:
            try:
                from calibration import apply_calibration
                sources["model"] = float(
                    apply_calibration(v, calibration))
                calibrated = True
            except Exception:
                sources["model"] = (v + 1.0) / 2.0
        else:
            sources["model"] = (v + 1.0) / 2.0
    if rollout_win_rate is not None:
        sources["rollout"] = max(
            0.0, min(1.0, _finite(rollout_win_rate, 0.5)))
    if heuristic_prob is not None:
        sources["heuristic"] = max(
            0.0, min(1.0, _finite(heuristic_prob, 0.5)))
    default_w = {"model": 0.5, "rollout": 0.35, "heuristic": 0.15}
    w = {}
    for k in sources:
        raw = (weights or {}).get(k, default_w[k])
        w[k] = max(0.0, _finite(raw, default_w[k]))
    total = sum(w.values())
    if not sources or total <= 0:
        return {"win_probability": 0.5, "sources": sources,
                "weights": {}, "calibrated": False,
                "note": "無勝率來源，退回 50%"}
    prob = sum(sources[k] * w[k] for k in sources) / total
    return {"win_probability": round(prob, 4), "sources": sources,
            "weights": {k: round(w[k] / total, 4) for k in w},
            "calibrated": calibrated,
            "note": "校準後模型+rollout+啟發式融合" if calibrated
            else "未校準融合（模型線性映射）"}


def calibration_report(samples) -> dict:
    """勝率預測校準報告：samples=[(prob, won_bool)]。

    回 Brier/log loss/分箱平均預測 vs 實際勝率，供檢查
    「預測怎麼贏」是否可信（空樣本明示尚無，不捏造）。
    """
    rows = []
    for item in samples or []:
        try:
            p, won = item
        except (TypeError, ValueError):
            continue
        p = _finite(p, None)
        if p is None:
            continue
        rows.append((max(1e-6, min(1 - 1e-6, p)), 1.0 if won else 0.0))
    if not rows:
        return {"n": 0, "brier": None, "log_loss": None,
                "bins": [], "note": "尚無校準樣本"}
    brier = sum((p - y) ** 2 for p, y in rows) / len(rows)
    log_loss = -sum(y * math.log(p) + (1 - y) * math.log(1 - p)
                    for p, y in rows) / len(rows)
    bins = []
    for lo in (0.0, 0.25, 0.5, 0.75):
        seg = [(p, y) for p, y in rows if lo <= p < lo + 0.25
               or (lo == 0.75 and p == 1.0)]
        bins.append({
            "range": f"{lo:.2f}-{lo + 0.25:.2f}", "n": len(seg),
            "mean_predicted": round(
                sum(p for p, _ in seg) / len(seg), 4) if seg else None,
            "actual_win_rate": round(
                sum(y for _, y in seg) / len(seg), 4) if seg else None})
    return {"n": len(rows), "brier": round(brier, 4),
            "log_loss": round(log_loss, 4), "bins": bins,
            "note": "Brier 越低越好（0.25=全猜50%）"}


def _legal_actions(env):
    mask = env.get_legal_mask()
    return [i for i in range(len(mask)) if mask[i] > 0]


def fast_rollout_policy(env, player):
    """快速 rollout 策略（不 clone 前瞻，Alt+S 預算內可用）。

    實測啟發式一步前瞻約 73ms/sim（每步 clone 全部合法
    動作），standard 32 sims 遠超預算；本策略只讀公開狀態
    排序：斬殺打臉 > 打出最高費牌 > 策動 > 進化/超進化 >
    有利交換 > 打臉 > 結束回合。模型 policy 可注入取代。
    """
    legal = _legal_actions(env)
    if not legal:
        return END_TURN_ACTION
    legal_set = set(legal)
    opp = 1 - player
    board = _board(env, player)
    opp_board = _board(env, opp)
    opp_ward = any(getattr(f, "ward", False) for f in opp_board)
    # 斬殺打臉優先（攻擊動作 127+attacker*6+target，target0=主戰者）
    face_attacks = [a for a in legal
                    if 127 <= a <= 156 and (a - 127) % 6 == 0]
    if face_attacks and not opp_ward:
        ready = _ready_face_damage(board)
        if ready >= _finite(env.hp[opp], 20.0):
            return max(face_attacks, key=lambda a: board[
                (a - 127) // 6].atk if (a - 127) // 6 < len(board)
                else 0)
    # 打出最高費手牌（無目標版優先，target=0）
    plays = [a for a in legal if a < 117]
    if plays:
        def _play_key(a):
            idx, target = a // 13, a % 13
            cost = 0
            if idx < len(env.hands[player]):
                cost = _finite(env.hands[player][idx].get("cost"))
            return (cost, target == 0)
        return max(plays, key=_play_key)
    for lo, hi in ((160, 164), (122, 126), (117, 121)):
        acts = [a for a in legal if lo <= a <= hi]
        if acts:
            return acts[0]
    if face_attacks and not opp_ward:
        return face_attacks[0]
    attacks = [a for a in legal if 127 <= a <= 156]
    if attacks:
        return attacks[0]
    if 157 in legal_set:
        return 157
    return END_TURN_ACTION


def _default_policy(rng):
    """無注入 policy 時用快速 rollout 策略（見上實測理由）。

    加 15% 隨機合法動作探索，否則確定性 policy 使每 sim
    結果相同、蒙地卡羅無分布意義（共同種子仍可重現）。
    """
    def _policy(env, player):
        if rng.random() < 0.15:
            legal = _legal_actions(env)
            # 線ME255：探索不漏打臉結束回合。
            if any(127 + i * 6 in legal for i in range(5)):
                legal = [a for a in legal
                         if a != END_TURN_ACTION]
            if legal:
                return rng.choice(legal)
        return fast_rollout_policy(env, player)
    return _policy, "fast+eps0.15"


def _rollout_once(env, side, policy, depth_turns, rng,
                  opp_heal_estimate=0.0):
    """單次 rollout：雙方 policy 走至終局或深度地平線。

    回 (value[-1,1] side視角, outcome, steps)；地平線未終局
    以啟發式勝率換算 value，outcome='horizon' 不冒充勝負。
    """
    sim = env.clone()
    # 每 sim 換隨機流（共同種子由呼叫端控制可重現）
    try:
        sim.rng.setstate(rng.getrandbits(64))
    except Exception:
        pass
    start_turn = int(getattr(sim, "turn", 1) or 1)
    steps = 0
    while not sim.done and steps < MAX_STEPS_PER_ROLLOUT:
        if int(getattr(sim, "turn", 1) or 1) - start_turn \
                >= depth_turns and sim.active == side:
            break
        legal = _legal_actions(sim)
        if not legal:
            break
        try:
            action = int(policy(sim, sim.active))
        except Exception:
            action = END_TURN_ACTION
        if action not in legal:
            action = END_TURN_ACTION if END_TURN_ACTION in legal \
                else legal[0]
        if not sim.step(action):
            # policy 給非法動作且結束回合亦失敗：強制結束防死迴圈
            if not sim.step(END_TURN_ACTION):
                break
        steps += 1
    if sim.done:
        if sim.winner == side:
            return 1.0, "win", steps
        if sim.winner == 1 - side:
            return -1.0, "loss", steps
        return -1.0, "draw", steps  # 和局等同敗局
    prob = heuristic_win_probability(sim, side, opp_heal_estimate)
    return prob * 2.0 - 1.0, "horizon", steps


def monte_carlo_rollout(env, side=None, policy=None,
                        depth_turns=4, simulations=32,
                        time_budget_ms=800, seed=255,
                        opp_heal_estimate=0.0) -> dict:
    """蒙地卡羅推演：可選深度/次數/時間預算，明示實際完成。

    side 預設 env.active。逾時在 sim 之間檢查（單 sim 不中斷），
    至少完成 1 次；truncated=True 明示未跑滿。
    """
    side = env.active if side is None else (1 if side == 1 else 0)
    depth_turns = _clamp_int(depth_turns, 4, 1, MAX_DEPTH_TURNS)
    simulations = _clamp_int(simulations, 32, 1, MAX_SIMULATIONS)
    budget = _finite(time_budget_ms, 800.0)
    budget = budget if budget > 0 else 800.0
    rng = random.Random(seed)
    policy_name = "injected"
    if policy is None:
        policy, policy_name = _default_policy(rng)
    start = time.perf_counter()
    values, outcomes, total_steps = [], {}, 0
    truncated = False
    for i in range(simulations):
        if i > 0 and (time.perf_counter() - start) * 1000.0 > budget:
            truncated = True
            break
        value, outcome, steps = _rollout_once(
            env, side, policy, depth_turns, rng, opp_heal_estimate)
        values.append(value)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        total_steps += steps
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    mean_value = sum(values) / len(values) if values else 0.0
    return {
        "side": side, "policy": policy_name,
        "depth_turns": depth_turns,
        "simulations_planned": simulations,
        "simulations_done": len(values),
        "time_budget_ms": budget,
        "elapsed_ms": round(elapsed_ms, 1),
        "ms_per_simulation": round(
            elapsed_ms / len(values), 2) if values else None,
        "truncated": truncated,
        "mean_value": round(mean_value, 4),
        "win_rate": round((mean_value + 1.0) / 2.0, 4),
        "outcomes": outcomes,
        "avg_steps": round(total_steps / len(values), 1)
        if values else 0.0,
        "key_factors": win_key_factors(env, side, opp_heal_estimate),
        "heuristic_prob": round(heuristic_win_probability(
            env, side, opp_heal_estimate), 4),
    }


def win_path_summary(factors, rollout=None) -> str:
    """依關鍵因素給「怎麼贏」路徑分類（競速/壓制/資源/防守）。"""
    if factors.get("lethal_now"):
        return "斬殺線已到：場面打臉即可斬殺（計入預估回復）"
    if factors.get("death_threat") or \
            factors.get("opp_lethal_probability", 0) >= 0.5 or \
            factors.get("opp_lethal_probability_horizon", 0) >= 0.85:
        _win = factors.get("opp_lethal_window_offset")
        return (f"防守求生：被斬機率"
                f"{factors.get('opp_lethal_probability', 0):.0%}"
                f"（多回合累計"
                f"{factors.get('opp_lethal_probability_horizon', 0):.0%}"
                + (f"，斬殺窗口T+{_win}" if _win else "")
                + "），優先解場/守護/回復")
    if factors.get("lethal_distance", 99) <= 6 \
            and factors.get("board_atk_diff", 0) >= 0:
        return (f"斬殺競速：距斬殺 {factors['lethal_distance']:.0f} 傷"
                "（含對手預估回復），保場面攻勢逼回復/解牌")
    if factors.get("board_atk_diff", 0) >= 4 \
            or factors.get("board_count_diff", 0) >= 2:
        return "場面壓制：場面領先，換怪保場逼對手交解牌"
    if factors.get("hand_diff", 0) >= 2 \
            or factors.get("deck_diff", 0) >= 5:
        return "資源戰：手牌/牌庫領先，拖長局以資源取勝"
    if factors.get("hp_diff", 0) <= -6 \
            or factors.get("board_atk_diff", 0) <= -4:
        return "逆風防守：血量/場面落後，先穩場面與血量再反打"
    return "均勢規劃：累積場面與手牌資源，等待斬殺窗口"


def plan_win_path(env, side=None, policy=None, candidate_actions=None,
                  depth_turns=4, simulations=16, time_budget_ms=800,
                  seed=255, opp_heal_estimate=0.0,
                  max_candidates=8,
                  opp_prior_cards=None) -> dict:
    """對候選根動作逐一 rollout 排名，預測哪條路最會贏。

    candidate_actions 缺省取全部合法動作（上限 max_candidates，
    結束回合恆保留作對照）；每動作同 seed 共同隨機數降低
    比較噪聲；總時間預算均分並明示截斷。回最佳動作、排名表
    （動作/勝率/結果分布/耗時）、關鍵因素與路徑摘要。
    """
    side = env.active if side is None else (1 if side == 1 else 0)
    legal = _legal_actions(env)
    if candidate_actions is None:
        candidates = legal[:]
    else:
        candidates = [int(a) for a in candidate_actions
                      if int(a) in legal]
    max_candidates = _clamp_int(max_candidates, 8, 1, 32)
    if len(candidates) > max_candidates:
        keep = candidates[:max_candidates - 1]
        if END_TURN_ACTION in candidates \
                and END_TURN_ACTION not in keep:
            keep.append(END_TURN_ACTION)
        candidates = keep
    budget = _finite(time_budget_ms, 800.0)
    budget = budget if budget > 0 else 800.0
    per_action_budget = budget / max(1, len(candidates))
    start = time.perf_counter()
    ranked = []
    for action in candidates:
        child = env.clone()
        if not child.step(action):
            ranked.append({"action": action, "legal": False,
                           "win_rate": None})
            continue
        if child.done:
            value = 1.0 if child.winner == side else -1.0
            ranked.append({
                "action": action, "legal": True,
                "win_rate": (value + 1.0) / 2.0,
                "mean_value": value, "terminal": True,
                "outcomes": {"win" if value > 0 else "loss": 1},
                "simulations_done": 1, "elapsed_ms": 0.0})
            continue
        result = monte_carlo_rollout(
            child, side=side, policy=policy,
            depth_turns=depth_turns, simulations=simulations,
            time_budget_ms=per_action_budget, seed=seed,
            opp_heal_estimate=opp_heal_estimate)
        ranked.append({
            "action": action, "legal": True, "terminal": False,
            "win_rate": result["win_rate"],
            "mean_value": result["mean_value"],
            "outcomes": result["outcomes"],
            "simulations_done": result["simulations_done"],
            "elapsed_ms": result["elapsed_ms"],
            "truncated": result["truncated"]})
    ranked.sort(key=lambda r: (
        r["win_rate"] is not None, r["win_rate"] or 0.0),
        reverse=True)
    factors = win_key_factors(
        env, side, opp_heal_estimate,
        opp_prior_cards=opp_prior_cards)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    best = ranked[0] if ranked else None
    return {
        "side": side, "best_action": best["action"] if best else None,
        "best_win_rate": best["win_rate"] if best else None,
        "ranked": ranked, "key_factors": factors,
        "heuristic_prob": round(heuristic_win_probability(
            env, side, opp_heal_estimate,
            opp_prior_cards=opp_prior_cards), 4),
        "opp_lethal_probability":
            factors["opp_lethal_probability"],
        "path_summary": win_path_summary(factors),
        "depth_turns": _clamp_int(depth_turns, 4, 1, MAX_DEPTH_TURNS),
        "simulations_per_action": _clamp_int(
            simulations, 16, 1, MAX_SIMULATIONS),
        "time_budget_ms": budget,
        "elapsed_ms": round(elapsed_ms, 1),
        "truncated": any(r.get("truncated") for r in ranked),
    }


def outcome_aux_target(winner, side) -> float:
    """輔助勝負標籤：勝 1、敗/和局 0（和局等同敗局定版）。"""
    return 1.0 if winner == side else 0.0


def outcome_aux_label_from_target(target) -> float:
    """由 buffer value target 推輔助標籤（schema 不變）。

    training target 勝局 +1、敗/和局 -1（outcome-only），
    以 0 為界：>0 勝、<=0 敗/和。舊 buffer 亦可直接用。
    """
    return 1.0 if _finite(target) > 0 else 0.0
