"""Step 18：訓練後自我對弈評估（新權重 vs 舊權重/隨機策略）。

- policy 介面：callable(env, player) -> action（合法動作）。
  貪婪 policy 由 evaluator（states -> logits, values）建立，
  與 ISMCTS 共用批次評估介面，不直接依賴 torch。
- evaluate_policies 交替先後手與構築配對，勝率以
  (勝 + 0.5*和) / 局數 計；步數上限內未分勝負記和局。
- 結果 append 至 data/train_eval.jsonl；退步判定為兩階段檢定
  （Step 21 B2，Step 26C 以二項分布精確計算重新校準）：
  第一階段 30 局勝率 >=45%（>=14 勝）直接通過；<45% 不立即
  判退步，須加跑至累計 120 局，總勝率 <43%（<=51 勝）才判
  退步。校準依據（假設每局獨立、無和局，真實勝率 p；
  regression_test_operating_characteristics 可重算）：

    p      舊制 20局45%->100局42%    新制 30局45%->120局43%
           判退步   期望局數          判退步   期望局數
    0.55    0.2%     30.5             0.3%     42.2
    0.50    2.8%     40.1   <-誤殺    4.2%     56.3
    0.45   15.8%     53.1            23.8%     75.2
    0.40   44.1%     67.6   <-漏放   59.4%     94.3
    0.35   72.3%     81.0            85.5%    108.6
    0.30   88.3%     90.9            95.9%    116.4

  舊制主漏放源是第一階段太短：p=0.35 時仍有 23.8% 機率
  在 20 局拿到 >=9 勝直接放行、永不加跑，p=0.40（退步
  10 個百分點）攔截率僅 44%。新制把第一階段拉長至 30 局、
  累計 120 局、最終門檻 42%->43%，攔截率提升至
  p=0.40 時 59%、p=0.35 時 86%；代價是實力相當（p=0.50）
  時誤殺 2.8%->4.2%、期望評估局數 40->56 局。誤殺後果僅
  保留舊權重（新權重存 candidate 可手動還原），漏放則讓
  退步權重成為正式權重並污染後續 --resume 基準，故接受
  略高誤殺換取攔截率；評估局為貪婪 policy（無 MCTS），
  成本遠低於訓練 episodes。和局以 0.5 勝計時實際變異
  小於二項模型，上表為保守估計。
- Step 26C：評估配對與訓練課程後段一致（使用者牌組加權，
  見 curriculum.eval_pair_indices）；加跑局以 pair_offset
  延續排程。課程停用/無使用者牌組時沿用舊版均勻輪替。
"""
import json
import math
import os
import random
import time

import numpy as np

from config import ACTION_SIZE, DATA_DIR
from module_2_simulator import SVHeadlessEnv

TRAIN_EVAL_PATH = os.path.join(DATA_DIR, "train_eval.jsonl")
# Step62 保留上限：只留最近評估紀錄
TRAIN_EVAL_MAX_LINES = 500
TRAIN_EVAL_MAX_BYTES = 1_000_000
# Step 21 B2 兩階段退步檢定門檻（Step 26C 二項校準，見檔頭）
REGRESSION_WINRATE = 0.45        # 第一階段通過門檻（30 局 >=14 勝）
REGRESSION_STAGE1_GAMES = 30     # 第一階段局數（預設 --eval-games）
REGRESSION_FINAL_WINRATE = 0.43  # 第二階段退步門檻（累計 120 局 <=51 勝）
REGRESSION_FINAL_GAMES = 120     # 第二階段累計局數
REGRESSION_MIN_GAMES = 10        # 舊常數保留（相容引用）
MAX_EVAL_STEPS = 600


def make_random_policy(rng: random.Random = None):
    """隨機合法動作 policy（基準線）。"""
    rng = rng or random.Random()

    def policy(env, player):
        mask = env.get_legal_mask()
        legal = [i for i in range(ACTION_SIZE) if mask[i] > 0]
        return rng.choice(legal) if legal else 158

    return policy


def make_greedy_policy(evaluator, db):
    """貪婪 policy：evaluator logits 遮罩合法動作後取 argmax。

    評估用貪婪而非 MCTS：每步一次 forward，30 局成本遠低於
    訓練本身；新舊權重同條件比較，勝率差異仍具判別力。
    """

    def policy(env, player):
        mask = env.get_legal_mask()
        logits, _ = evaluator([env.encode_structured_state(db)])
        scores = np.asarray(logits[0], dtype=np.float64).copy()
        if scores.shape != (ACTION_SIZE,):
            raise ValueError(
                f"evaluator logits 維度 {scores.shape} != "
                f"({ACTION_SIZE},)，舊 head 權重不可用於評估")
        scores[~np.isfinite(scores)] = -1e18
        # 線F18：無合法動作回結束回合（原 argmax 回 0 非法動作）。
        if not np.any(np.asarray(mask) > 0):
            return 158
        scores[np.asarray(mask) <= 0] = -1e18
        return int(np.argmax(scores))

    return policy


def make_sampled_policy(evaluator, db, temperature: float = 0.7,
                        rng: random.Random = None):
    """溫度採樣 policy（Step83 驗證用）。

    裸貪婪 argmax 在從零訓練初期 current/initial 功能
    等價（都傾向結束回合或只打臉），鏡像驗證飽和成
    全和局或座位全勝，勝率精確鎖死 50%。依合法動作
    softmax(logits/temperature) 採樣打破確定性飽和，
    仍反映 policy 分布品質；rng 逐局播種可重現。
    temperature<=0 退回貪婪 argmax。
    """
    rng = rng or random.Random()

    def policy(env, player):
        mask = env.get_legal_mask()
        logits, _ = evaluator([env.encode_structured_state(db)])
        scores = np.asarray(logits[0], dtype=np.float64).copy()
        if scores.shape != (ACTION_SIZE,):
            raise ValueError(
                f"evaluator logits 維度 {scores.shape} != "
                f"({ACTION_SIZE},)，舊 head 權重不可用於評估")
        scores[~np.isfinite(scores)] = -1e18
        legal = np.flatnonzero(np.asarray(mask) > 0)
        if len(legal) == 0:
            return 158
        # 線F18：NaN 溫度原使 weights 非有限崩潰；非有限/<=0 退貪婪。
        try:
            _temp = float(temperature)
        except (TypeError, ValueError):
            _temp = 0.0
        if temperature is None or not math.isfinite(_temp) or _temp <= 0:
            return int(legal[int(np.argmax(scores[legal]))])
        scaled = scores[legal] / _temp
        scaled = scaled - scaled.max()
        probs = np.exp(scaled)
        probs /= probs.sum()
        return int(rng.choices(
            [int(a) for a in legal], weights=probs.tolist())[0])

    return policy


def evaluate_policies(decks: list, policy_a, policy_b,
                      games: int = REGRESSION_STAGE1_GAMES,
                      seed: int = None,
                      max_steps: int = MAX_EVAL_STEPS,
                      user_deck_index: int = None,
                      curriculum_enabled: bool = True,
                      user_deck_weight: float = None,
                      pair_offset: int = 0) -> dict:
    """policy_a vs policy_b 對弈 games 局（交替先後手/構築）。

    decks 為卡片 dict 清單的清單（至少 1 套；>=2 時輪替配對）。
    回傳 {games, wins, losses, draws, winrate}（以 policy_a 視角），
    另附 Step37A 診斷 a_actions/a_end_turns/a_illegal（policy_a
    總行動/主動結束回合/非法被強制結束次數）：勝率異常（如
    0勝30敗）時可直接分辨「一直跳過回合」與真實力差距。
    Step 26C：user_deck_index 指定使用者牌組且課程啟用時，
    配對採課程後段加權排程（curriculum.eval_pair_indices，
    與訓練後段分布一致）；pair_offset 為排程起始序號，
    退步檢定加跑時傳第一階段局數以延續排程、不重演配對。
    未指定使用者牌組/課程停用時沿用舊版均勻輪替
    （i0=g%n, i1=(g+1)%n）。配對 (i0, i1) 為
    (policy_a 牌組, policy_b 牌組)，先後手逐局交替。
    """
    # 線F18：games/max_steps 非整數/非有限原崩潰或全和局污染。
    try:
        games = int(games)
    except (TypeError, ValueError, OverflowError):
        games = 0
    try:
        max_steps = int(max_steps)
    except (TypeError, ValueError, OverflowError):
        max_steps = MAX_EVAL_STEPS
    if max_steps <= 0:
        max_steps = MAX_EVAL_STEPS
    if not decks or games <= 0:
        return {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                "winrate": None, "a_actions": 0, "a_end_turns": 0,
                "a_illegal": 0}
    from curriculum import eval_pair_indices
    rng = random.Random(seed)
    wins = losses = draws = 0
    a_actions = a_end_turns = a_illegal = 0
    for g in range(games):
        pair = eval_pair_indices(
            int(pair_offset) + g, len(decks),
            user_index=user_deck_index,
            enabled=curriculum_enabled, weight=user_deck_weight)
        # 模型C2：pair_offset 同時延續先後手與舊版輪替，
        # 加跑不重演第一階段配對/座位（第一階段奇數局時
        # 原座位重啟使 policy_a 多拿先手）。
        seq = int(pair_offset) + g
        if pair is not None:
            i0, i1 = pair
        else:
            i0 = seq % len(decks)
            i1 = (seq + 1) % len(decks) if len(decks) > 1 else i0
        a_is_first = (seq % 2 == 0)
        deck_first, deck_second = (decks[i0], decks[i1]) if a_is_first \
            else (decks[i1], decks[i0])
        # SVHeadlessEnv 以全域 random 洗牌；以 seed 固定評估可重現
        state = random.getstate()
        random.seed(rng.randrange(2 ** 31))
        try:
            env = SVHeadlessEnv(list(deck_first), list(deck_second))
        finally:
            random.setstate(state)
        policies = [policy_a, policy_b] if a_is_first \
            else [policy_b, policy_a]
        steps = 0
        while not env.done and steps < max_steps:
            actor_is_a = (env.active == 0) == a_is_first
            action = int(policies[env.active](env, env.active))
            if actor_is_a:
                a_actions += 1
                if action == 158:
                    a_end_turns += 1
            if not env.step(action):
                # policy 回傳非法動作：強制結束回合避免死循環
                if actor_is_a:
                    a_illegal += 1
                env.step(158)
            steps += 1
        if not env.done or env.winner not in (0, 1):
            draws += 1
        elif (env.winner == 0) == a_is_first:
            wins += 1
        else:
            losses += 1
    total = wins + losses + draws
    return {"games": total, "wins": wins, "losses": losses,
            "draws": draws,
            "winrate": round((wins + 0.5 * draws) / total, 4)
            if total else None,
            "a_actions": a_actions, "a_end_turns": a_end_turns,
            "a_illegal": a_illegal}


def _eval_games_winrate(vs_old):
    """安全取出 (games, winrate)；資料不足回 (0, None)。"""
    if not vs_old or vs_old.get("winrate") is None:
        return 0, None
    try:
        games = int(vs_old.get("games", 0))
        winrate = float(vs_old["winrate"])
    except (TypeError, ValueError, OverflowError):
        return 0, None
    # 模型C2：NaN/inf/超範圍勝率不可判 pass（原 NaN
    # 比較全 False 落入 pass，退步檢定形同虛設）。
    if games < 0 or not math.isfinite(winrate) \
            or not 0.0 <= winrate <= 1.0:
        return 0, None
    return games, winrate


def needs_regression_extension(vs_old: dict | None) -> bool:
    """第一階段未通過、須加跑至累計 120 局才判定（純函式）。

    30 局（或任何 <120 局）勝率 <45% 時回 True；勝率 >=45%
    已通過、或已累計 >=120 局可直接判定，皆回 False。
    校準數字以預設第一階段 30 局為準（見檔頭）；使用者以
    --eval-games 改小第一階段會提高漏放率。
    """
    games, winrate = _eval_games_winrate(vs_old)
    if winrate is None or games <= 0:
        return False
    if games >= REGRESSION_FINAL_GAMES:
        return False
    return winrate < REGRESSION_WINRATE


def regression_decision(vs_old: dict | None) -> str:
    """兩階段檢定結論（純函式）：pass/extend/regression/unknown。

    - unknown：無評估資料，不判定。
    - pass：<120 局且勝率 >=45%，或 >=120 局且總勝率 >=43%。
    - extend：<120 局且勝率 <45%，須加跑至 120 局。
    - regression：>=120 局且總勝率 <43%。
    """
    games, winrate = _eval_games_winrate(vs_old)
    if winrate is None or games <= 0:
        return "unknown"
    if games >= REGRESSION_FINAL_GAMES:
        return ("regression" if winrate < REGRESSION_FINAL_WINRATE
                else "pass")
    return "extend" if winrate < REGRESSION_WINRATE else "pass"


def is_regression(vs_old: dict | None) -> bool:
    """新權重退步最終判定（Step 21 B2 兩階段，純函式）。

    僅累計 >=120 局且總勝率 <43% 才判退步；30 局勝率 >=45%
    通過、<45% 屬待加跑（needs_regression_extension），
    皆不判退步，避免小樣本噪音誤殺新權重。
    """
    return regression_decision(vs_old) == "regression"


def _binom_pmf(n: int, k: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    return math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)


def _binom_cdf(n: int, k: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(_binom_pmf(n, i, p) for i in range(k + 1))


def regression_test_operating_characteristics(
        true_winrate: float,
        stage1_games: int = REGRESSION_STAGE1_GAMES,
        stage1_winrate: float = REGRESSION_WINRATE,
        final_games: int = REGRESSION_FINAL_GAMES,
        final_winrate: float = REGRESSION_FINAL_WINRATE) -> dict:
    """兩階段檢定操作特性（純函式，Step 26C 校準依據）。

    假設每局獨立、無和局、真實勝率 p：精確二項計算
    regression_prob（判退步機率：p=0.5 時即誤殺率，
    p<0.5 時即攔截率，1-此值為漏放率）、extension_prob
    （第一階段未通過、觸發加跑機率）與 expected_games
    （期望總評估局數）。預設參數即現行門檻
    30 局 45% -> 累計 120 局 43%，數字見檔頭表。
    """
    # 線F18：NaN/inf 參數原靜默給出錯誤校準數字。
    def _prob(x, default):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return default
        return min(1.0, max(0.0, v)) if math.isfinite(v) else default
    p = _prob(true_winrate, 0.5)
    stage1_winrate = _prob(stage1_winrate, REGRESSION_WINRATE)
    final_winrate = _prob(final_winrate, REGRESSION_FINAL_WINRATE)
    try:
        stage1_games = max(1, int(stage1_games))
    except (TypeError, ValueError, OverflowError):
        stage1_games = REGRESSION_STAGE1_GAMES
    try:
        final_games = max(stage1_games, int(final_games))
    except (TypeError, ValueError, OverflowError):
        final_games = max(stage1_games, REGRESSION_FINAL_GAMES)
    # 第一階段加跑：勝場 k 滿足 k/stage1 < stage1_winrate
    k1_max = max([k for k in range(stage1_games + 1)
                  if k / stage1_games < stage1_winrate],
                 default=-1)
    # 最終判退步：總勝場 k 滿足 k/final < final_winrate
    k2_max = max([k for k in range(final_games + 1)
                  if k / final_games < final_winrate],
                 default=-1)
    extension_prob = _binom_cdf(stage1_games, k1_max, p)
    regression_prob = sum(
        _binom_pmf(stage1_games, k, p)
        * _binom_cdf(final_games - stage1_games, k2_max - k, p)
        for k in range(k1_max + 1))
    return {
        "true_winrate": p,
        "regression_prob": regression_prob,
        "extension_prob": extension_prob,
        "expected_games": stage1_games + extension_prob
        * (final_games - stage1_games),
    }


def merge_eval_results(*results) -> dict:
    """合併多段 evaluate_policies 結果（純函式，供加跑累計）。

    勝/敗/和/局數相加，勝率以 (勝+0.5*和)/總局數重算；
    None 或空結果略過，全部無效時回 games=0、winrate=None。
    """
    wins = losses = draws = 0
    a_actions = a_end_turns = a_illegal = 0
    def _count(res, key):
        try:
            return max(0, int(res.get(key, 0) or 0))
        except (TypeError, ValueError, OverflowError):
            return 0
    for res in results:
        if not res:
            continue
        wins += _count(res, "wins")
        losses += _count(res, "losses")
        draws += _count(res, "draws")
        a_actions += _count(res, "a_actions")
        a_end_turns += _count(res, "a_end_turns")
        a_illegal += _count(res, "a_illegal")
    total = wins + losses + draws
    return {"games": total, "wins": wins, "losses": losses,
            "draws": draws,
            "winrate": round((wins + 0.5 * draws) / total, 4)
            if total else None,
            "a_actions": a_actions, "a_end_turns": a_end_turns,
            "a_illegal": a_illegal}


def append_train_eval(record: dict, path: str = None) -> str:
    """append 一行 JSON 至 train_eval.jsonl；回傳路徑。"""
    path = path or TRAIN_EVAL_PATH
    from io_utils import append_text_capped
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}
    return append_text_capped(
        path, json.dumps(entry, ensure_ascii=False) + "\n",
        max_lines=TRAIN_EVAL_MAX_LINES,
        max_bytes=TRAIN_EVAL_MAX_BYTES)


def format_eval_summary(vs_old: dict | None, vs_random: dict | None,
                        regression: bool) -> str:
    def _fmt(label, res):
        # 線F18：winrate None/缺欄位原崩潰，明示未評估。
        if not res or not res.get("games") \
                or res.get("winrate") is None:
            return f"{label}: 未評估"
        try:
            wr = float(res["winrate"])
        except (TypeError, ValueError):
            return f"{label}: 未評估"
        if not math.isfinite(wr):
            return f"{label}: 未評估"
        return (f"{label}: {res.get('wins', 0)}勝"
                f"{res.get('losses', 0)}敗"
                f"{res.get('draws', 0)}和 勝率{wr * 100:.1f}%"
                f"（{res['games']}局）")
    lines = [_fmt("新 vs 舊", vs_old), _fmt("新 vs 隨機", vs_random)]
    if regression:
        lines.append("警告：新權重對舊權重勝率退步，"
                     "已保留舊權重為正式權重，新權重存為 candidate。")
    return " | ".join(lines)
