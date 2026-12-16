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
import numbers
import operator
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
    rng = rng if rng is not None else random.Random()
    # 線F27：壞 rng 原評估中途 AttributeError 崩潰整批；
    # 建構時明示。
    if not callable(getattr(rng, "choice", None)):
        raise TypeError("rng 須提供 choice")

    def policy(env, player):
        # 線F24：mask 長度不符/型別損壞原 IndexError/TypeError
        # 崩潰整批評估；無從判定合法動作時回結束回合。
        try:
            mask = np.asarray(env.get_legal_mask(), dtype=np.float64)
        except (TypeError, ValueError):
            return 158
        if mask.shape != (ACTION_SIZE,):
            return 158
        legal = [int(i) for i in np.flatnonzero(mask > 0)]
        if not legal:
            return 158
        # 線F30：壞 rng 回非法動作/拋錯原直接回傳或崩潰整批，
        # 違反 policy 回合法動作契約；退結束回合（合法時）
        # 或首個合法動作。
        try:
            choice = rng.choice(legal)
        except Exception:
            choice = None
        if isinstance(choice, bool):
            choice = None
        else:
            try:
                choice = operator.index(choice)
            except TypeError:
                choice = None
        if choice in legal:
            return choice
        return 158 if 158 in legal else legal[0]

    return policy


def _policy_scores(evaluator, env, db):
    """取 (mask, scores) 並驗證形狀（線B23）。

    evaluator 回空清單原 IndexError、mask 長度不符原 broadcast
    錯誤，皆改明示 ValueError（同 logits 維度不符的既有約定）。
    """
    # 線F27：複數 mask 原 TypeError 崩潰、複數/字串 logits
    # 原靜默丟虛部/轉 float 採信；只認實數型別，明示
    # ValueError（同維度不符約定）。
    def _real_array(value, what):
        arr = np.asarray(value)
        if arr.dtype.kind not in "biuf":
            raise ValueError(f"{what} 型別 {arr.dtype} 非實數")
        return arr.astype(np.float64)
    mask = _real_array(env.get_legal_mask(), "legal mask")
    if mask.shape != (ACTION_SIZE,):
        raise ValueError(
            f"legal mask 維度 {mask.shape} != ({ACTION_SIZE},)")
    try:
        logits, _ = evaluator([env.encode_structured_state(db)])
    except (TypeError, ValueError) as exc:
        # 線F24：evaluator 回 None/單值原 TypeError 崩潰，
        # 與 logits 維度不符同樣明示 ValueError。
        raise ValueError("evaluator 回傳格式不符 (logits, values)") from exc
    try:
        first = logits[0]
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError("evaluator 未回傳 logits 列") from exc
    scores = _real_array(first, "evaluator logits").copy()
    if scores.shape != (ACTION_SIZE,):
        raise ValueError(
            f"evaluator logits 維度 {scores.shape} != "
            f"({ACTION_SIZE},)，舊 head 權重不可用於評估")
    scores[~np.isfinite(scores)] = -1e18
    return mask, scores


def make_greedy_policy(evaluator, db):
    """貪婪 policy：evaluator logits 遮罩合法動作後取 argmax。

    評估用貪婪而非 MCTS：每步一次 forward，30 局成本遠低於
    訓練本身；新舊權重同條件比較，勝率差異仍具判別力。
    """

    def policy(env, player):
        mask, scores = _policy_scores(evaluator, env, db)
        # 線ME255：有合法打臉遮罩結束回合（免費傷害不漏）。
        if any(127 + i * 6 < len(mask) and mask[127 + i * 6] > 0
               for i in range(5)):
            mask = mask.copy(); mask[158] = 0
        # 線F18：無合法動作回結束回合（原 argmax 回 0 非法動作）。
        legal = np.flatnonzero(mask > 0)
        if len(legal) == 0:
            return 158
        # 線F24：合法 logits 全非有限（已換 -1e18）或
        # <= -1e18 時，舊版把非法動作也設 -1e18 後全域
        # argmax 回索引 0 非法動作；只在合法子集取 argmax。
        return int(legal[int(np.argmax(scores[legal]))])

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
    rng = rng if rng is not None else random.Random()
    if not callable(getattr(rng, "choices", None)):
        raise TypeError("rng 須提供 choices")

    def policy(env, player):
        mask, scores = _policy_scores(evaluator, env, db)
        # 線ME255：採樣同樣不漏打臉，結束回合不入採樣集。
        if any(127 + i * 6 < len(mask) and mask[127 + i * 6] > 0
               for i in range(5)):
            mask = mask.copy(); mask[158] = 0
        legal = np.flatnonzero(mask > 0)
        if len(legal) == 0:
            return 158
        # 線F18：NaN 溫度原使 weights 非有限崩潰；非有限/<=0 退貪婪。
        # 線F27：字串/bool 溫度原轉 float 採信；只認實數。
        _temp = float(temperature) if isinstance(
            temperature, numbers.Real) \
            and not isinstance(temperature, bool) else 0.0
        if temperature is None or not math.isfinite(_temp) or _temp <= 0:
            return int(legal[int(np.argmax(scores[legal]))])
        # 線B23：先減最大值再除溫度並夾下限；極小溫度原
        # scores/temp overflow 成 inf、inf-inf=NaN 使採樣崩潰。
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = (scores[legal] - scores[legal].max()) / _temp
        scaled = np.maximum(np.nan_to_num(
            scaled, nan=-745.0, posinf=0.0, neginf=-745.0), -745.0)
        probs = np.exp(scaled)
        probs /= probs.sum()
        # 線F30：壞 rng 回空清單原 IndexError 崩潰、回非法
        # 動作原直接回傳；退貪婪 argmax（合法子集）。
        try:
            picked = rng.choices(
                [int(a) for a in legal], weights=probs.tolist())[0]
        except Exception:
            picked = None
        if isinstance(picked, bool):
            picked = None
        else:
            try:
                picked = operator.index(picked)
            except TypeError:
                picked = None
        if picked is not None and picked in legal:
            return int(picked)
        return int(legal[int(np.argmax(scores[legal]))])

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
    未指定使用者牌組/課程停用時採鏡像輪替（線B23）：
    同一配對連打兩局交換先後手再換下一配對
    （i0=(g//2)%n, i1=(i0+1)%n）。舊版 i0=g%n 與逐局
    座位交替同奇偶，偶數套牌組時先手永遠是偶數索引
    牌組、同一對決永不交換座位，牌組強弱與先手優勢
    完全混淆。配對 (i0, i1) 為 (policy_a 牌組,
    policy_b 牌組)，先後手逐局交替。seed 固定整局
    全域 random（洗牌+效果隨機），同 seed 可重現且
    不污染呼叫端 random 狀態。
    """
    # 線F18：games/max_steps 非整數/非有限原崩潰或全和局污染。
    def _int_or(value, default):
        # 線F27：games=2.9/"2"/True 原截斷/轉換採信靜默改
        # 局數；嚴格整數（整數值 float 可）否則預設，
        # 同計數約定。負整數照回，呼叫端再夾限/判無效。
        if isinstance(value, bool):
            return default
        try:
            return operator.index(value)
        except TypeError:
            pass
        if isinstance(value, float) and math.isfinite(value) \
                and value.is_integer():
            return int(value)
        return default
    games = _int_or(games, 0)
    max_steps = _int_or(max_steps, MAX_EVAL_STEPS)
    if max_steps <= 0:
        max_steps = MAX_EVAL_STEPS
    # 線B23：pair_offset/user_deck_index 壞值原崩潰；
    # offset 夾 >=0，使用者索引非法/超範圍退回均勻輪替。
    pair_offset = max(0, _int_or(pair_offset, 0))
    # 線F24：decks 元素非序列（None/數字/字串）原在
    # list(deck) 或 env 內崩潰整批；視同無牌組不評估
    #（winrate=None，退步判定 unknown，不捏造結果）。
    # 線F27：decks/內層牌組為 generator 原 len() 崩潰或
    # 第二局起被吃空（空牌組靜默評估）；先物化成 list。
    try:
        decks = None if isinstance(decks, (str, bytes, dict)) \
            else [None if isinstance(d, (str, bytes, dict))
                  or not hasattr(d, "__iter__") else list(d)
                  for d in decks]
    except TypeError:
        decks = None
    if not decks or games <= 0 or any(d is None for d in decks):
        return {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                "winrate": None, "a_actions": 0, "a_end_turns": 0,
                "a_illegal": 0}
    user_index = _int_or(user_deck_index, None)
    if user_index is None or not 0 <= user_index < len(decks):
        user_index = None
    from curriculum import eval_pair_indices
    try:
        rng = random.Random(seed)
    except TypeError:
        rng = random.Random()
    wins = losses = draws = 0
    a_actions = a_end_turns = a_illegal = 0
    for g in range(games):
        # 模型C2：pair_offset 同時延續先後手與配對輪替，
        # 加跑不重演第一階段配對/座位（第一階段奇數局時
        # 原座位重啟使 policy_a 多拿先手）。
        seq = pair_offset + g
        pair = eval_pair_indices(
            seq, len(decks), user_index=user_index,
            enabled=curriculum_enabled, weight=user_deck_weight)
        if pair is not None:
            i0, i1 = pair
        else:
            i0 = (seq // 2) % len(decks)
            i1 = (i0 + 1) % len(decks) if len(decks) > 1 else i0
        a_is_first = (seq % 2 == 0)
        deck_first, deck_second = (decks[i0], decks[i1]) if a_is_first \
            else (decks[i1], decks[i0])
        policies = [policy_a, policy_b] if a_is_first \
            else [policy_b, policy_a]
        # 線B23：整局播種全域 random。舊版只播種 env 建立
        # （洗牌），step 內隨機效果吃呼叫端全域 random，
        # 同 seed 勝率仍不可重現且污染訓練 random 序列。
        state = random.getstate()
        random.seed(rng.randrange(2 ** 31))
        try:
            env = SVHeadlessEnv(list(deck_first), list(deck_second))
            steps = 0
            while not env.done and steps < max_steps:
                # 線F30：env.active 越界/非整數原 policies[...]
                # IndexError 崩潰整批評估；損壞狀態中止本局，
                # 以未分勝負記和局（同 winner 損壞約定）。
                _active = None
                if not isinstance(env.active, bool):
                    try:
                        _active = operator.index(env.active)
                    except TypeError:
                        _active = None
                if _active not in (0, 1):
                    break
                actor_is_a = (_active == 0) == a_is_first
                raw = policies[_active](env, _active)
                # 線B23：policy 回 None/NaN/字串/bool 原使
                # int() 崩潰整批評估；非法動作比照 env 拒絕
                # 路徑強制結束回合並計 a_illegal。
                action = None
                if not isinstance(raw, bool):
                    try:
                        action = operator.index(raw)
                    except TypeError:
                        if isinstance(raw, float) \
                                and math.isfinite(raw) \
                                and raw.is_integer():
                            action = int(raw)
                if actor_is_a:
                    a_actions += 1
                if action is None or not 0 <= action < ACTION_SIZE \
                        or not env.step(action):
                    # policy 回傳非法動作：強制結束回合避免死循環
                    if actor_is_a:
                        a_illegal += 1
                    env.step(158)
                elif actor_is_a and action == 158:
                    # 線F24：主動結束只計成功者；158 被 env
                    # 拒絕時舊版同時計 end_turns 與 illegal，
                    # 診斷數字自相矛盾。
                    a_end_turns += 1
                steps += 1
        finally:
            random.setstate(state)
        # 線F24：winner=True/False/0.0 原以 == 混入 (0,1)
        # 捏造勝負；只認嚴格整數 0/1，其餘記和局。
        # 線F30：np.int64 winner 原被誤記和局（勝率灌水
        # 0.5）；operator.index 嚴格整數（含 numpy）採信，
        # bool 仍拒絕。
        _winner = None
        if not isinstance(env.winner, bool):
            try:
                _winner = operator.index(env.winner)
            except TypeError:
                _winner = None
        if not env.done or _winner not in (0, 1):
            draws += 1
        elif (_winner == 0) == a_is_first:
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


def _strict_count(value):
    """非負整數計數；bool/非整數/非有限回 None。"""
    if isinstance(value, bool):
        return None
    try:
        count = operator.index(value)
    except TypeError:
        if isinstance(value, float) and math.isfinite(value) \
                and value.is_integer():
            count = int(value)
        else:
            return None
    return count if count >= 0 else None


def _eval_games_winrate(vs_old):
    """安全取出 (games, winrate)；資料不足回 (0, None)。"""
    # 線B23：非 dict 原 AttributeError 崩潰；games 小數/bool
    # 原截斷放行。勝/敗/和欄位存在時須與 games/winrate
    # 一致，損壞/竄改紀錄（120 局 0 勝卻 winrate 0.9）
    # 不可判 pass，一律 unknown 不判定。
    if not isinstance(vs_old, dict) \
            or vs_old.get("winrate") is None \
            or isinstance(vs_old.get("winrate"), bool):
        return 0, None
    games = _strict_count(vs_old.get("games", 0))
    # 線F27：字串勝率原 float() 採信可判退步；只認實數。
    if not isinstance(vs_old["winrate"], numbers.Real):
        return 0, None
    winrate = float(vs_old["winrate"])
    # 模型C2：NaN/inf/超範圍勝率不可判 pass（原 NaN
    # 比較全 False 落入 pass，退步檢定形同虛設）。
    if games is None or not math.isfinite(winrate) \
            or not 0.0 <= winrate <= 1.0:
        return 0, None
    if any(k in vs_old for k in ("wins", "losses", "draws")):
        counts = [_strict_count(vs_old.get(k))
                  for k in ("wins", "losses", "draws")]
        if any(c is None for c in counts) \
                or sum(counts) != games:
            return 0, None
        if games and abs((counts[0] + 0.5 * counts[2]) / games
                         - winrate) > 0.00011:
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
    # 線F24：math.comb(n,k) * p**k 在 n>=~1000 時 comb
    # 轉 float OverflowError；改 log 空間（lgamma）計算。
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_pmf = (math.lgamma(n + 1) - math.lgamma(k + 1)
               - math.lgamma(n - k + 1)
               + k * math.log(p) + (n - k) * math.log1p(-p))
    return math.exp(log_pmf) if log_pmf > -745.0 else 0.0


def _binom_cdf(n: int, k: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(_binom_pmf(n, i, p) for i in range(k + 1)))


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
        # 線F27：字串機率原轉 float 採信靜默改校準；只認實數。
        if not isinstance(x, numbers.Real) \
                or isinstance(x, bool):
            return default
        v = float(x)
        return min(1.0, max(0.0, v)) if math.isfinite(v) else default
    p = _prob(true_winrate, 0.5)
    stage1_winrate = _prob(stage1_winrate, REGRESSION_WINRATE)
    final_winrate = _prob(final_winrate, REGRESSION_FINAL_WINRATE)
    # 線F24：bool/小數局數原截斷成 1/30 靜默改校準
    # 參數；嚴格整數（整數值 float 可）才採信，否則預設。
    _s1 = _strict_count(stage1_games)
    stage1_games = max(1, _s1) if _s1 is not None \
        else REGRESSION_STAGE1_GAMES
    _fin = _strict_count(final_games)
    final_games = max(stage1_games, _fin) if _fin is not None \
        else max(stage1_games, REGRESSION_FINAL_GAMES)
    # 線F30：天文局數原 range/CDF 迴圈永不結束（校準
    # 工具掛死）；明示上限，不靜默夾值捏造校準數字。
    if stage1_games > 100_000 or final_games > 100_000:
        raise ValueError("校準局數上限 100000")
    # 第一階段加跑：勝場 k 滿足 k/stage1 < stage1_winrate
    k1_max = max([k for k in range(stage1_games + 1)
                  if k / stage1_games < stage1_winrate],
                 default=-1)
    # 最終判退步：總勝場 k 滿足 k/final < final_winrate
    k2_max = max([k for k in range(final_games + 1)
                  if k / final_games < final_winrate],
                 default=-1)
    extension_prob = _binom_cdf(stage1_games, k1_max, p)
    # 線F24：第二階段 CDF 預算一次（舊版逐 k 重算，
    # 大局數 O(stage1*final)）；累計陣列 O(final)。
    extra = final_games - stage1_games
    cdf_extra = [0.0] * (extra + 2)
    running = 0.0
    for i in range(extra + 1):
        running += _binom_pmf(extra, i, p)
        cdf_extra[i + 1] = min(1.0, running)
    regression_prob = sum(
        _binom_pmf(stage1_games, k, p)
        * cdf_extra[min(extra, k2_max - k) + 1]
        for k in range(k1_max + 1) if k2_max - k >= 0)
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
        # 線B23：小數/bool 計數原截斷灌入累計，改嚴格整數。
        return _strict_count(res.get(key, 0)) or 0
    for res in results:
        if not isinstance(res, dict) or not res:
            continue
        # 線F27：帶 games/winrate 的片段須自洽。舊版只 salvage
        # 計數：games=0 卻 wins=10 併入捏造總局數、只有
        # games+部分計數捏造 100% 勝率、winrate 與計數矛盾
        # 照樣併入。不一致片段整段略過（同損壞紀錄 unknown
        # 約定）；無 games/winrate 的舊片段維持逐計數 salvage。
        if "games" in res or "winrate" in res:
            seg_games = _strict_count(res.get("games"))
            seg_counts = [_strict_count(res.get(k))
                          for k in ("wins", "losses", "draws")]
            seg_wr = res.get("winrate")
            if seg_games is None or any(c is None
                                        for c in seg_counts) \
                    or sum(seg_counts) != seg_games:
                continue
            if seg_wr is not None:
                if not isinstance(seg_wr, numbers.Real) \
                        or isinstance(seg_wr, bool) \
                        or not math.isfinite(float(seg_wr)) \
                        or not 0.0 <= float(seg_wr) <= 1.0 \
                        or not seg_games \
                        or abs((seg_counts[0] + 0.5 * seg_counts[2])
                               / seg_games
                               - float(seg_wr)) > 0.00011:
                    continue
        wins += _count(res, "wins")
        losses += _count(res, "losses")
        draws += _count(res, "draws")
        # 線F30：診斷計數自相矛盾（結束/非法次數超過總
        # 行動數）原照樣併入，診斷欄位不可信；該段診斷
        # 歸零（勝敗和自洽者保留），不捏造修正值。
        _diag = [_strict_count(res.get(k, 0)) for k in
                 ("a_actions", "a_end_turns", "a_illegal")]
        if any(d is None for d in _diag) \
                or _diag[1] + _diag[2] > _diag[0]:
            _diag = [0, 0, 0]
        a_actions += _diag[0]
        a_end_turns += _diag[1]
        a_illegal += _diag[2]
    total = wins + losses + draws
    return {"games": total, "wins": wins, "losses": losses,
            "draws": draws,
            "winrate": round((wins + 0.5 * draws) / total, 4)
            if total else None,
            "a_actions": a_actions, "a_end_turns": a_end_turns,
            "a_illegal": a_illegal}


def append_train_eval(record: dict, path: str = None) -> str:
    """append 一行 JSON 至 train_eval.jsonl；回傳路徑。"""
    if not isinstance(record, dict):
        raise TypeError("train_eval record 須為 dict")
    path = path or TRAIN_EVAL_PATH
    from io_utils import append_text_capped

    def _sanitize(value, _seen=None):
        # 線F24：NaN/Infinity 原寫入 jsonl 成非法 JSON
        # 字面（嚴格解析器整行讀壞）；非有限數字記 None
        #（同 loss 不編造），巢狀 dict/list/tuple 一併處理。
        # 線F27：numpy 純量/陣列、Decimal、set、bytes、循環
        # 參照原使整筆 record 寫入崩潰遺失；已知數字/陣列
        # 轉原生型別，循環與未知型別記 None，不丟整筆。
        if value is None or isinstance(value, (str, bool)):
            return value
        if isinstance(value, numbers.Integral):
            # 線F30：巨整數原 json.dumps 超 Python 整數轉
            # 字串上限崩潰、整筆紀錄遺失；超限記 None。
            v = int(value)
            return v if v.bit_length() <= 3320 else None
        if isinstance(value, numbers.Real):
            v = float(value)
            return v if math.isfinite(v) else None
        _seen = set() if _seen is None else _seen
        if id(value) in _seen:
            return None
        if isinstance(value, dict):
            _seen.add(id(value))
            out = {k if isinstance(k, (str, bool)) or k is None
                   or (isinstance(k, int)
                       and k.bit_length() <= 3320)
                   or (isinstance(k, float)
                       and math.isfinite(k))
                   else None if isinstance(k, int)
                   else str(k): _sanitize(v, _seen)
                   for k, v in value.items()}
            _seen.discard(id(value))
            return out
        if isinstance(value, (list, tuple, set, frozenset)):
            _seen.add(id(value))
            out = [_sanitize(v, _seen) for v in value]
            _seen.discard(id(value))
            return out
        if isinstance(value, np.ndarray):
            return _sanitize(value.tolist(), _seen)
        if isinstance(value, np.bool_):
            return bool(value)
        # Decimal 等其餘 Number：轉 float（非有限記 None）
        if isinstance(value, numbers.Number):
            try:
                v = float(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return v if math.isfinite(v) else None
        return None

    # 線B23：time 以落檔時刻為準，record 內舊 time 不覆寫。
    entry = {**_sanitize(record),
             "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return append_text_capped(
        path, json.dumps(entry, ensure_ascii=False,
                         allow_nan=False) + "\n",
        max_lines=TRAIN_EVAL_MAX_LINES,
        max_bytes=TRAIN_EVAL_MAX_BYTES)


def format_eval_summary(vs_old: dict | None, vs_random: dict | None,
                        regression: bool) -> str:
    def _fmt(label, res):
        # 線F18：winrate None/缺欄位原崩潰，明示未評估。
        # 線B23：計數/winrate 不一致或超範圍（勝率150%）
        # 同樣明示未評估，不印出損壞數字誤導判讀。
        games, wr = _eval_games_winrate(res)
        if not games or wr is None:
            return f"{label}: 未評估"
        if not any(k in res for k in ("wins", "losses", "draws")):
            # 線F24：只有 games/winrate 的紀錄退步判定可判，
            # 舊版摘要卻印未評估自相矛盾；只印已知勝率，
            # 不捏造勝敗和計數。
            return f"{label}: 勝率{wr * 100:.1f}%（{games}局）"
        wins = _strict_count(res.get("wins", 0)) or 0
        losses = _strict_count(res.get("losses", 0)) or 0
        draws = _strict_count(res.get("draws", 0)) or 0
        if wins + losses + draws != games:
            return f"{label}: 未評估"
        return (f"{label}: {wins}勝{losses}敗{draws}和 "
                f"勝率{wr * 100:.1f}%（{games}局）")
    lines = [_fmt("新 vs 舊", vs_old), _fmt("新 vs 隨機", vs_random)]
    # 線F27：regression="false" 字串原 truthy 印退步警告。
    # 線F30：np.bool_(True) 原 is not True 漏印退步警告。
    if regression is True or (isinstance(regression, np.bool_)
                              and bool(regression)):
        lines.append("警告：新權重對舊權重勝率退步，"
                     "已保留舊權重為正式權重，新權重存為 candidate。")
    return " | ".join(lines)
