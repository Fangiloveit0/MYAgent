"""線LP255：AlphaZero 式決定化 PUCT 搜尋（沙盒蒸餾用）。

AlphaGo/AlphaZero 的核心不是 ResNet 本身，而是
policy/value 網路給先驗與葉值、PUCT 搜尋把先驗改進成
visit 分布、self-play 再把 visit 分布蒸餾回 policy。
本專案 Alt+S/一般訓練已有 ISMCTS（module_4_brain），
但沙盒長跑為了吞吐只用模型先驗 + AWR，搜尋改進從未
進沙盒樣本。本模組提供不依賴 torch 的輕量版：多棵
決定化樹（對手手牌/牌庫依牌型先驗未見池抽樣，永不讀
對手實際手牌身分）各自 PUCT，visit 分布聚合後回傳，
供沙盒抽樣狀態蒸餾進 pi 並執行搜尋動作。

與 AlphaZero 的差異（不完美資訊/隨機遊戲必須）：
- 完美資訊假設不成立：對手手牌未知，改決定化抽樣
  （ISMCTS 慣例），抽樣池 = 先驗構築扣公開已見卡。
- 抽牌/隨機效果 chance 重播種（比照 Step333 module_4
  _DeterminizedTree）：determinize 時洗自己剩餘牌庫
  （組成公開、順序未知，不偷看抽牌），每 sim 對
  sim.rng 重播種，隨機結果向期望回歸而非固定單一
  outcome；跨樹不同抽樣平均掉運氣。
- 和局雙方 -1（Nai 定版，非零和），終局值對所有節點
  同值回傳，不取負（同 module_4_brain 線B32）。
- 合法遮罩由呼叫端後處理（idle 空過/浪費融合等
  本專案 masking 在搜尋分布上再套一次）。

線LU255 DAG transposition 評估結論（量測見 STATUS
Step305）：不做全狀態 DAG。全狀態 key 須涵蓋 env
全部 __slots__（手牌/牌庫序/場上實體/紋章信仰/計數/
墓地池/rng 未來等），通用 freeze 每節點約 1.2-2.4ms
（synthetic 中盤實測），比 encode 約 0.19ms 貴一個
數量級；且生產設定（24 sims x 2 樹）全狀態轉置命中
0/48、512 sims 亦僅 2/1024——key 含 rng（不含則
決定化隨機未來不同、共用節點不健全）與場上順序時
不同路徑幾乎永不全等，成本遠高於收益。改做等價的
安全版：evaluator 結果快取，key = encode_structured_
state 輸出的精確 bytes。evaluator 是編碼狀態的純函式
（make_torch_evaluator 只吃編碼 tuple），同 key 必同
logits/value，快取逐值等價；不同路徑/不同決定化樹
到達「編碼相同」狀態（實測約 25% 葉展開，含跨樹根
節點恆重複）的重複 NN 前向直接省下。合法遮罩與
Dirichlet 根噪聲仍逐節點照常計算/抽取，搜尋語意與
rng 消耗逐值不變。快取僅存活於單次 search_policy
呼叫（權重可能在呼叫間更新，不跨呼叫共用）。

Step360 搜尋葉批次推論：同一 query 的多棵決定化樹
lockstep 推進（同 module_4_brain 平行樹 request/apply
形狀），每輪各樹 selection 到葉、合併成一次 evaluator
批次 forward、再逐樹 apply/backprop。樹內 PUCT 順序、
chance 重播種、Dirichlet 抽取順序（root 噪聲在 yield
葉狀態前預抽，保「樹1種子->樹1噪聲->樹2種子->樹2
噪聲」舊序）、標籤定義全不變，同種子 pi/visits 與逐葉
單狀態版逐值相同（測試鎖定）；不做 virtual-loss 樹內
平行（那會改 visit 分布=改標籤）。批次大小上限=樹數
（生產 2 樹即 batch<=2，cache 命中/同輪重複再扣），
evaluator 呼叫約減半；更大批次須跨 query 或 virtual
loss，屬語意/架構項不在本步。SV_SEARCH_LEAF_BATCH
預設開（等價已證、evaluator 本就是批次契約），設
0/off/false/no 回退逐樹逐葉單狀態。info 含 leaf_batch/
eval_calls/eval_states/eval_batch_max/eval_batch_mean
明示實際批次，不假裝省下。
"""
import math
import os
import random
import time
from collections import Counter

import numpy as np

PUCT_C = 1.4
FPU_REDUCTION = 0.2
# FPU 形狀旋鈕（Nai 2026-12-19 核准備 B 臂）：flat=現行
# 全層平坦扣 0.2；root0=root 不扣（KataGo root 有
# Dirichlet 噪聲時 c_FPU=0，避免雙重悲觀）、非 root 維持
# 0.2；sqrt=全層 0.2*sqrt(已探索 prior 質量)。預設 flat，
# A 臂行為逐字不變；壞值回退 flat。僅沙盒搜尋蒸餾，
# live module_4_brain 不經此旋鈕。標籤語意變更：開 B 臂
# 須兩臂 buffer 同步隔離。
FPU_MODES = ("flat", "root0", "sqrt")


def fpu_mode():
    """SV_FPU_MODE 現值（純函式，壞值回退 flat）。"""
    mode = str(os.environ.get("SV_FPU_MODE") or "flat") \
        .strip().lower()
    return mode if mode in FPU_MODES else "flat"


def fpu_reduction(mode, is_root, explored_prior_mass=0.0):
    """未訪問子節點 FPU 扣分（純函式）。"""
    if mode == "root0" and is_root:
        return 0.0
    if mode == "sqrt":
        try:
            mass = float(explored_prior_mass)
        except (TypeError, ValueError):
            mass = 0.0
        if not math.isfinite(mass):
            mass = 0.0
        return FPU_REDUCTION * math.sqrt(
            min(1.0, max(0.0, mass)))
    return FPU_REDUCTION
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
MAX_SIMS = 512
MAX_TREES = 16
# 線LU255 evaluator 快取容量上限（條目）：生產設定
# 24x2=48 葉遠低於此；上限防 MAX_SIMS x MAX_TREES
# 極端設定下 key+logits 約 4KB/條無界成長。達上限後
# 仍查表、只停新增（命中率下降不影響正確性）。
EVAL_CACHE_MAX = 4096
# Step321 Gumbel completed-Q（Danihelka et al. ICLR 2022）
GUMBEL_C_VISIT = 50.0
GUMBEL_C_SCALE = 0.1
# Step356 Gumbel Sequential Halving（Nai 2026-12-19 核准
# 最後一刀）：root 分配由 PUCT+Dirichlet 換成
# Gumbel-top-m 候選＋分階段淘汰。m=8（24 sims 下
# m=16 第一階段 0.375 sims/候選、保證失效）；兩樹
# 同候選集（噪聲在 search_policy 層抽一次共享，
# disjoint 排後不綁同臂）；SH 時 root 關 Dirichlet
# 避免雙重噪聲。預設關，A 臂逐字不變；壞值回退關。
# 標籤語意變更：開 B 臂須兩臂 buffer 同步隔離。
GUMBEL_SH_M = 8


def gumbel_sh_enabled():
    """SV_GUMBEL_SH 現值（純函式，壞值回退關）。"""
    return str(os.environ.get("SV_GUMBEL_SH") or "0") \
        .strip().lower() in ("1", "on", "true", "yes")


def leaf_batch_enabled():
    """SV_SEARCH_LEAF_BATCH 現值（純函式，預設開）。

    Step360：跨樹 lockstep 葉批次與逐葉版同種子逐值
    等價（見模組 docstring），故預設開；僅明示
    0/off/false/no 回退逐樹逐葉，未設/壞值維持開。
    """
    return str(os.environ.get("SV_SEARCH_LEAF_BATCH")
               or "1").strip().lower() not in (
                   "0", "off", "false", "no")


def sh_phase_quotas(sims, m):
    """SH 階段配額表（純函式）：回每階段每候選 sims。

    子節點預算 = sims-1（root 展開吃 1 sim）。生產值
    sims=24,m=8 回 [1,2,3]（8x1+4x2+2x3=22，餘 1 給
    決賽勝者，winner visits=7）。預算 < m 時回 []
    （呼叫端縮 m），不 floor 出零配額階段。
    """
    try:
        budget = int(sims) - 1
        m = int(m)
    except (TypeError, ValueError):
        return []
    if m <= 1 or budget < m:
        return []
    counts = []
    n = m
    while n > 1:
        counts.append(n)
        n = (n + 1) // 2
    quotas = []
    remaining = budget - 1  # 決賽勝者保留 1
    for i, n in enumerate(counts):
        denom = sum(counts[i:])
        q = max(1, remaining // denom) if denom else 1
        quotas.append(q)
        remaining -= q * n
    return quotas

# 線LT255 likelihood-weighted determinization（Bridge
# NooK 式似然加權決定化）：未見池切手牌/牌庫不再均勻，
# 依公開證據給每張未見卡「現在在手牌」的相對似然。
# 證據只用公開資訊：對手 max_pp（費用節奏）、墓地/場上
# 已打出卡（保留行為）。永不讀對手手牌/牌庫身分。
# - 費用 <= 對手 max_pp：早就能打卻留到現在（若早抽到）
#   似然隨可打回合數遞減；同名已公開打出過者再降
#   （對手有這張時傾向打出）。
# - 費用 > 對手 max_pp：至今打不出、必然保留，似然
#   隨超出費用遞增（高費卡在手牌累積）。
# 係數刻意保守並夾 [0.25, 4.0]，避免決定化過度自信
# （strategy fusion 反噬）；費用未知/無公開證據回 1.0
# 均勻，不捏造先驗。
DET_WEIGHT_MIN = 0.25
DET_WEIGHT_MAX = 4.0
_DET_PLAYABLE_DECAY = 0.12   # 每多一回合可打未打
_DET_SEEN_DECAY = 0.10       # 同名已公開打出（每張，上限2）
_DET_UNPLAYABLE_GAIN = 0.10  # 每超出1費（上限3費）


def _card_id(card):
    if isinstance(card, dict):
        return str(card.get("id"))
    return str(getattr(card, "id", None))


def unseen_hidden_pool(env, actor, prior_cards):
    """對手未見池：先驗構築扣公開已見（墓地/場上）。

    只用公開資訊；先驗缺失回空清單（呼叫端以原張數
    佔位補齊，不偷看對手手牌/牌庫身分）。同名多張以
    Counter 逐張扣，公開見過 1 張只扣 1 張。
    """
    if not prior_cards:
        return []
    opp = 1 - int(actor)
    seen = _public_seen_counts(env, opp)
    pool = []
    for card in prior_cards:
        cid = _card_id(card)
        if seen.get(cid, 0) > 0:
            seen[cid] -= 1
            continue
        pool.append(card)
    return pool


def _public_seen_counts(env, opp):
    seen = Counter()
    try:
        grave = list(getattr(env, "graveyard_cards",
                             [[], []])[opp])
    except (TypeError, IndexError, KeyError):
        grave = []
    for card in grave:
        seen[_card_id(card)] += 1
    try:
        board = list(getattr(env, "boards", [[], []])[opp])
    except (TypeError, IndexError, KeyError):
        board = []
    for follower in board:
        seen[_card_id(getattr(follower, "card", follower))] += 1
    return seen


def _card_cost(card):
    raw = card.get("cost") if isinstance(card, dict) \
        else getattr(card, "cost", None)
    if isinstance(raw, bool):
        return None
    try:
        cost = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def determinization_weights(env, actor, pool):
    """未見池每張卡在對手手牌的相對似然（公開證據 only）。

    只讀 env 的公開欄位（對手 max_pp、墓地、場上）與
    pool 卡面費用；不讀對手 hands/decks 身分——換掉對手
    實際手牌/牌庫（張數不變）權重逐值不變，測試鎖定。
    無證據（max_pp<=0/費用未知）回 1.0 均勻下界。
    """
    pool = list(pool or [])
    if not pool:
        return []
    opp = 1 - int(actor)
    try:
        max_pp = float(getattr(env, "max_pp", [0, 0])[opp])
    except (TypeError, ValueError, IndexError, KeyError):
        max_pp = 0.0
    if not math.isfinite(max_pp) or max_pp <= 0:
        return [1.0] * len(pool)
    seen = _public_seen_counts(env, opp)
    weights = []
    for card in pool:
        cost = _card_cost(card)
        if cost is None:
            weights.append(1.0)
            continue
        if cost <= max_pp:
            log_w = -_DET_PLAYABLE_DECAY * (max_pp - cost)
            log_w -= _DET_SEEN_DECAY * min(
                seen.get(_card_id(card), 0), 2)
        else:
            log_w = _DET_UNPLAYABLE_GAIN * min(cost - max_pp, 3.0)
        weights.append(max(DET_WEIGHT_MIN,
                           min(DET_WEIGHT_MAX, math.exp(log_w))))
    return weights


def weighted_pool_order(pool, weights, rng):
    """Efraimidis-Spirakis 加權無放回排序（key=u^(1/w)）。

    權重全等時分布等同均勻 shuffle；手牌取排序前段即
    似然加權抽樣。rng 須有 random()，缺失退回模組 random。
    """
    pool = list(pool or [])
    if len(pool) <= 1:
        return pool
    rand = getattr(rng, "random", None)
    if not callable(rand):
        rand = random.random
    keyed = []
    for i, card in enumerate(pool):
        try:
            w = float(weights[i])
        except (TypeError, ValueError, IndexError):
            w = 1.0
        if not math.isfinite(w) or w <= 0:
            w = 1.0
        u = rand()
        # u=0 時 key=0 沉底，不崩潰
        key = u ** (1.0 / w) if u > 0 else 0.0
        keyed.append((key, i, card))
    keyed.sort(key=lambda t: (t[0], -t[1]), reverse=True)
    return [card for _key, _i, card in keyed]


def fill_hidden_pool(pool, need, env, actor):
    """未見池不足 need 張時補齊（保張數、不讀身分）。

    線LT255 修既有洩漏：舊版以對手實際手牌/牌庫身分
    補齊，先驗不足時決定化直接偷看。改為池內循環複製
    （先驗 bootstrap）；池全空（先驗未知）以 unknown_hand
    佔位卡補齊（費用=對手 max_pp+2 公開下界保留牌，
    同 module_5 未辨識手牌格式），不捏造牌型身分。
    """
    pool = list(pool or [])[:need]
    if len(pool) >= need:
        return pool
    if pool:
        base = list(pool)
        i = 0
        while len(pool) < need:
            pool.append(base[i % len(base)])
            i += 1
        return pool
    opp = 1 - int(actor)
    try:
        max_pp = int(float(getattr(env, "max_pp", [0, 0])[opp]))
    except (TypeError, ValueError, OverflowError, IndexError,
            KeyError):
        max_pp = 0
    placeholder = {
        "id": "unknown_hand", "name": "未辨識手牌",
        "cost": max(1, max_pp + 2), "atk": 2, "hp": 2,
        "type": "follower", "target": "none",
        "keywords": [], "effects": {}, "effects_v2": {
            "branches": [], "keywords": [],
            "target_mode": "none"}}
    return [dict(placeholder) for _ in range(need)]


def _determinize(env, actor, prior_cards, rng):
    """clone env 並以未見池似然加權抽樣對手手牌/牌庫
    （保張數；先驗不足以 fill_hidden_pool 補齊，
    永不讀對手實際手牌/牌庫身分）。"""
    sim = env.clone()
    opp = 1 - int(actor)
    pool = list(unseen_hidden_pool(env, actor, prior_cards))
    pool = weighted_pool_order(
        pool, determinization_weights(env, actor, pool), rng)
    h_len = len(sim.hands[opp])
    need = h_len + len(sim.decks[opp])
    pool = fill_hidden_pool(pool, need, env, actor)
    sim.hands[opp] = pool[:h_len]
    sim.decks[opp] = pool[h_len:]
    # chance 修復（Step333 同形、原只修 module_4 樹，
    # 沙盒搜尋蒸餾老師走本模組未修）：自己剩餘牌庫
    # 組成公開但順序未知，洗牌後老師不偷看抽牌序；
    # 每棵樹一世界。看頂/排列已公開牌庫頂時洗牌抹掉
    # 該資訊，屬已知近似（同 Step333 註記）。
    own_deck = sim.decks[int(actor)]
    shuffle = getattr(rng, "shuffle", None)
    if callable(shuffle):
        shuffle(own_deck)
    else:
        random.shuffle(own_deck)
    return sim


class _Node:
    __slots__ = ("prior", "clean_prior", "visits",
                 "value_sum", "children", "sh_info")

    def __init__(self, prior=1.0, clean_prior=None):
        self.prior = float(prior)
        # Dirichlet 噪聲只管 PUCT 探索；completed-Q 目標
        # pi'=softmax(log prior+sigma(Q)) 依 Danihelka et al.
        # 用乾淨 prior，噪聲不進蒸餾標籤。
        self.clean_prior = float(
            prior if clean_prior is None else clean_prior)
        self.visits = 0
        self.value_sum = 0.0
        self.children = {}
        self.sh_info = None

    @property
    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0


def _softmax_priors(logits, legal, rng=None, root=False,
                    noise=None):
    vals = [float(logits[a]) for a in legal]
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        probs = [1.0 / len(legal)] * len(legal)
    else:
        peak = max(finite)
        exps = [math.exp(v - peak) if math.isfinite(v) else 0.0
                for v in vals]
        total = sum(exps)
        probs = [e / total for e in exps] if total > 0 else \
            [1.0 / len(legal)] * len(legal)
    if root and len(probs) > 1:
        # Step360：noise 可由呼叫端在葉批次 yield 前預抽
        # （保跨樹 rng 消耗順序）；未預抽且有 rng 時照舊抽。
        try:
            if noise is None and rng is not None:
                noise = rng.dirichlet(
                    [DIRICHLET_ALPHA] * len(probs))
            if noise is not None:
                probs = [(1.0 - DIRICHLET_EPSILON) * p
                         + DIRICHLET_EPSILON * float(n)
                         for p, n in zip(probs, noise)]
        except Exception:
            pass
    total = sum(probs)
    return [p / total for p in probs] if total > 0 else probs


def _clean_priors(logits, legal):
    """無 Dirichlet 噪聲的 root prior（completed-Q 目標用）。"""
    return _softmax_priors(logits, legal, rng=None, root=False)


def _terminal_value(env):
    """終局值（leaf active 視角）與是否對稱（和局）。"""
    winner = getattr(env, "winner", None)
    if winner in (0, 1) and not isinstance(winner, bool):
        return (1.0 if winner == env.active else -1.0), False
    return -1.0, True


def _backprop(path, leaf_val, leaf_player, symmetric=False):
    for node, mover in reversed(path):
        node.visits += 1
        node.value_sum += leaf_val if symmetric \
            or mover == leaf_player else -leaf_val


def encoded_state_key(state):
    """編碼狀態的精確快取 key（線LU255）。

    key = 每個陣列的 (shape, dtype, bytes) 逐位元組；
    同 key <=> evaluator 輸入逐位元相同。encode 忽略
    的欄位（對手手牌身分/牌庫序/rng/墓地身分等）不入
    key 是刻意的：evaluator 只看編碼，這些欄位不同但
    編碼相同時 logits/value 本就相同。-0.0/NaN payload
    等位元差異只造成 miss，不造成誤命中。state 非陣列
    序列時回 None（不快取、走原路徑）。
    """
    try:
        parts = []
        for part in state:
            arr = np.asarray(part)
            parts.append((arr.shape, arr.dtype.str,
                          np.ascontiguousarray(arr).tobytes()))
        return tuple(parts)
    except (TypeError, ValueError):
        return None


def _evaluate_leaves(states, evaluator, eval_cache=None,
                     cache_stats=None, eval_stats=None):
    """一批葉狀態 -> [(logits_row, value)]（Step360）。

    cache 命中/同批同 key 重複不進 evaluator（重複計
    hit，與循序版第二棵樹命中同口徑）；其餘合併一次
    evaluator(states) 批次 forward。value 清洗/夾值與
    快取 copy 同舊逐葉路徑。eval_stats 累計實際呼叫
    次數/送入狀態數/最大批次，明示不假裝。
    """
    results = [None] * len(states)
    miss_states = []
    miss_keys = []
    miss_slots = []  # 每個 miss 對應的 results 索引清單
    pending_by_key = {}
    for idx, state in enumerate(states):
        cache_key = encoded_state_key(state) \
            if eval_cache is not None else None
        hit = eval_cache.get(cache_key) \
            if cache_key is not None else None
        if hit is not None:
            results[idx] = hit
            if cache_stats is not None:
                cache_stats["hits"] += 1
        elif cache_key is not None \
                and cache_key in pending_by_key:
            miss_slots[pending_by_key[cache_key]].append(idx)
            if cache_stats is not None:
                cache_stats["hits"] += 1
        else:
            if cache_key is not None:
                pending_by_key[cache_key] = len(miss_states)
            miss_states.append(state)
            miss_keys.append(cache_key)
            miss_slots.append([idx])
    if miss_states:
        if eval_stats is not None:
            eval_stats["calls"] += 1
            eval_stats["states"] += len(miss_states)
            eval_stats["batch_max"] = max(
                eval_stats["batch_max"], len(miss_states))
        logits, values = evaluator(miss_states)
        logits = np.asarray(logits, dtype=np.float64)
        values = np.asarray(
            values, dtype=np.float64).reshape(-1)
        if logits.ndim != 2 \
                or logits.shape[0] < len(miss_states) \
                or values.shape[0] < len(miss_states):
            raise ValueError("evaluator 回傳形狀錯誤")
        if cache_stats is not None:
            # misses 成功後才計，同舊逐葉口徑
            cache_stats["misses"] += sum(
                1 for k in miss_keys if k is not None)
        for row, cache_key, slots in zip(
                range(len(miss_states)), miss_keys,
                miss_slots):
            value = float(values[row])
            if not math.isfinite(value):
                value = 0.0
            value = max(-1.0, min(1.0, value))
            logits_row = logits[row]
            if cache_key is not None \
                    and len(eval_cache) < EVAL_CACHE_MAX:
                # copy：evaluator 可能重用輸出緩衝
                # （make_torch_evaluator buffers），
                # 存參照會被下一次前向覆寫。
                eval_cache[cache_key] = (
                    np.array(logits_row, copy=True), value)
            for idx in slots:
                results[idx] = (logits_row, value)
    return results


def _tree_leaf_requests(root_env, db, sims, rng,
                        sh_noise=None):
    """單樹 PUCT generator（Step360 拆分，語意不變）。

    yield 待評估葉的編碼狀態，呼叫端以
    send((logits_row, value)) 回填後繼續下一 sim；
    return (root, sims_done, root_network_value)。
    root Dirichlet 噪聲在 yield 前預抽：跨樹 lockstep
    時 rng 消耗序與舊循序版逐值相同（樹種子->樹噪聲
    ->下一樹種子->下一樹噪聲）。
    """
    root = _Node(1.0)
    sims_done = 0
    _sh_on = gumbel_sh_enabled()
    _sh = {"candidates": [], "scores": {}, "survivors": [],
           "quotas": [], "phase": 0, "targets": {},
           "winner_extra_done": False, "top1": None}

    def _sh_rank(acts):
        max_n = max((root.children[a].visits for a in acts),
                    default=0)
        def _score(a):
            child = root.children[a]
            sigma = (GUMBEL_C_VISIT + max_n) * GUMBEL_C_SCALE \
                * (max(-1.0, min(1.0, child.q)) + 1.0) / 2.0
            return _sh["scores"].get(a, 0.0) + sigma
        return sorted(acts, key=lambda a: (-_score(a), a))

    def _sh_pick():
        """SH root 強制選招；回 None 表示交回 PUCT。"""
        if not _sh["candidates"]:
            return None
        while True:
            pending = [a for a in _sh["survivors"]
                       if root.children[a].visits
                       < _sh["targets"].get(a, 0)]
            if pending:
                return min(
                    pending,
                    key=lambda a: (
                        root.children[a].visits,
                        -_sh["scores"].get(a, 0.0), a))
            if _sh["phase"] < len(_sh["quotas"]) - 1:
                keep = (len(_sh["survivors"]) + 1) // 2
                _sh["survivors"] = _sh_rank(
                    _sh["survivors"])[:keep]
                _sh["phase"] += 1
                q = _sh["quotas"][_sh["phase"]]
                _sh["targets"] = {
                    a: root.children[a].visits + q
                    for a in _sh["survivors"]}
                continue
            if not _sh["winner_extra_done"]:
                _sh["winner_extra_done"] = True
                winner = _sh_rank(_sh["survivors"])[:1]
                _sh["survivors"] = winner
                return winner[0] if winner else None
            return None

    # Gumbel v_mix 用網路 root value（Danihelka App. D），
    # 不用 visit 加權 Q（PUCT 集中高 Q、系統性樂觀，
    # 會灌高未訪問動作 completed Q、稀釋好手標籤）。
    root_network_value = None
    # chance 專用種子流：與 Dirichlet rng 分離衍生，
    # 每 sim 重播種 sim.rng（Step333 同形）。舊版每 sim
    # clone 同一 rng 狀態，隨機效果/抽牌全樹同一序列，
    # selection 挑 max(trueQ+chance 噪聲) 且重訪不回歸。
    _chance = random.Random()
    _seed_src = getattr(rng, "integers", None)
    if callable(_seed_src):
        _chance.seed(int(_seed_src(0, 1 << 63)))
    elif callable(getattr(rng, "getrandbits", None)):
        _chance.seed(int(rng.getrandbits(63)))
    elif callable(getattr(rng, "randrange", None)):
        _chance.seed(int(rng.randrange(1 << 63)))
    for _ in range(sims):
        sim = root_env.clone()
        try:
            sim.rng.seed(_chance.getrandbits(63))
        except Exception:
            pass
        node = root
        path = [(node, sim.active)]
        while node.children and not sim.done:
            sqrt_n = math.sqrt(node.visits + 1)
            parent_q = node.q if path[-1][1] == sim.active \
                else -node.q
            _mode = fpu_mode()
            _explored = sum(
                c.prior for c in node.children.values()
                if c.visits) if _mode == "sqrt" else 0.0
            fpu_q = max(-1.0, min(1.0, parent_q - fpu_reduction(
                _mode, node is root, _explored)))
            best_act = best_child = None
            best_score = None
            if _sh_on and node is root:
                _forced = _sh_pick()
                if _forced is not None:
                    best_act = _forced
                    best_child = node.children[_forced]
            for act, child in (node.children.items()
                               if best_child is None else ()):
                score = ((child.q if child.visits else fpu_q)
                         + PUCT_C * child.prior * sqrt_n
                         / (1 + child.visits))
                if best_score is None or score > best_score:
                    best_act, best_child, best_score = \
                        act, child, score
            mover = sim.active
            try:
                _stepped = sim.step(
                    best_act, skip_validation=True)
            except Exception:
                # Step338：chance 重播種後同一子節點在不同
                # 隨機未來重訪，展開時合法的槽位動作（手牌/
                # 場上索引）在新狀態可能指向空槽，sim.step
                # 內部 IndexError（實機監控 A2/B12）。原整棵
                # 搜尋失敗、標籤全丟；改與非法動作同路徑：
                # 該子節點記低值、sim 丟棄，不崩整棵樹。
                _stepped = False
            if not _stepped:
                # 搜尋內非法（決定化後狀態差異）：以結束回合
                # 近似，不讓整棵樹崩潰；該子節點記低值。
                _backprop(path + [(best_child, mover)],
                          -0.5, mover)
                sims_done += 1
                break
            node = best_child
            path.append((node, mover))
        else:
            if sim.done:
                leaf_val, symmetric = _terminal_value(sim)
                _backprop(path, leaf_val, sim.active,
                          symmetric=symmetric)
                sims_done += 1
                continue
            mask = np.asarray(sim.get_legal_mask())
            legal = [int(a) for a in np.flatnonzero(mask)]
            # 線ME255：有合法打臉搜尋不展開結束回合。
            if any(127 + _i * 6 in legal for _i in range(5)):
                legal = [a for a in legal if a != 158]
            if not legal:
                _backprop(path, -1.0, sim.active, symmetric=True)
                sims_done += 1
                continue
            state = sim.encode_structured_state(db)
            # Step360：root Dirichlet 噪聲 yield 前預抽
            # （legal 已知、維度已定），保跨樹 rng 序；
            # SH 時不抽（priors=clean，不雙重噪聲）。
            _noise = None
            if node is root and not _sh_on \
                    and len(legal) > 1 and rng is not None:
                try:
                    _noise = rng.dirichlet(
                        [DIRICHLET_ALPHA] * len(legal))
                except Exception:
                    _noise = None
            # 線LU255 快取與批次 forward 在呼叫端
            # _evaluate_leaves：命中只省前向，合法遮罩/
            # 噪聲/backprop 照常，pi/value 逐值相同。
            logits_row, value = yield state
            if node is root and root_network_value is None:
                root_network_value = value
            clean = (_clean_priors(logits_row, legal)
                     if node is root else None)
            if node is root and _sh_on:
                priors = clean  # SH 取代 Dirichlet，不雙重噪聲
            else:
                priors = _softmax_priors(
                    logits_row, legal, root=node is root,
                    noise=_noise)
                if clean is None:
                    clean = priors
            for act, prior, cp in zip(legal, priors, clean):
                node.children[act] = _Node(prior, cp)
            if node is root and _sh_on and legal:
                _m = min(GUMBEL_SH_M, len(legal),
                         max(1, sims - 1))
                _noise = sh_noise
                def _g(act):
                    try:
                        return float(_noise[act])
                    except (TypeError, IndexError, KeyError,
                            ValueError):
                        return 0.0
                _scores = {
                    a: (math.log(cp) if cp > 0 else -1e18)
                    + _g(a)
                    for a, cp in zip(legal, clean)}
                _ranked = sorted(
                    legal, key=lambda a: (-_scores[a], a))
                _sh["candidates"] = _ranked[:_m]
                _sh["scores"] = _scores
                _sh["survivors"] = list(_sh["candidates"])
                _sh["quotas"] = sh_phase_quotas(sims, _m)
                _sh["phase"] = 0
                _q0 = _sh["quotas"][0] if _sh["quotas"] else 0
                _sh["targets"] = {
                    a: _q0 for a in _sh["candidates"]}
                _sh["top1"] = max(
                    zip(legal, clean),
                    key=lambda t: (t[1], -t[0]))[0]
            _backprop(path, value, sim.active)
            sims_done += 1
    _visited = [a for a, c in root.children.items()
                if c.visits]
    root.sh_info = {
        "legal": len(root.children),
        "distinct": len(_visited),
        "max_n": max((root.children[a].visits
                      for a in _visited), default=0),
        "candidates": tuple(_sh["candidates"]),
        "m": len(_sh["candidates"]),
        "top1_in": bool(_sh["candidates"])
        and _sh["top1"] in _sh["candidates"],
    }
    return root, sims_done, root_network_value


def _run_tree(root_env, db, evaluator, sims, rng,
              eval_cache=None, cache_stats=None,
              sh_noise=None, eval_stats=None):
    """單樹逐葉循序版（leaf_batch 關/舊呼叫端相容）。"""
    gen = _tree_leaf_requests(
        root_env, db, sims, rng, sh_noise=sh_noise)
    try:
        state = next(gen)
        while True:
            result = _evaluate_leaves(
                [state], evaluator, eval_cache=eval_cache,
                cache_stats=cache_stats,
                eval_stats=eval_stats)[0]
            state = gen.send(result)
    except StopIteration as done:
        return done.value


def _gumbel_float(value):
    try:
        if isinstance(value, bool):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def gumbel_improved_policy(priors, visits, q_values,
                           root_value: float = 0.0,
                           c_visit: float = GUMBEL_C_VISIT,
                           c_scale: float = GUMBEL_C_SCALE):
    """Gumbel completed-Q improved policy（純函式）。

    輸入為 root 合法動作子集的 prior/visits/Q（等長一維），
    回傳同長機率分布。未訪問動作 completed Q = v_mix
    （root value 與已訪問動作 prior 加權 Q 的插值，論文
    Appendix D 形式）；已訪問用其 Q（夾 [-1,1]）。
    pi' = softmax(log prior + (c_visit+max visits)*c_scale
    *(completed Q+1)/2)。壞輸入（長度不符/非有限/全零
    prior）回退 prior 正規化分布，prior 亦壞則均勻分布，
    不崩潰、不捏造質量到輸入外動作。
    """
    try:
        prior = np.asarray(priors, dtype=np.float64).reshape(-1)
        vis = np.asarray(visits, dtype=np.float64).reshape(-1)
        q = np.asarray(q_values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.zeros(0, dtype=np.float64)
    n = prior.size
    if n == 0 or vis.size != n or q.size != n:
        return np.zeros(0, dtype=np.float64)
    prior = np.where(np.isfinite(prior) & (prior > 0), prior, 0.0)
    if prior.sum() <= 0:
        return np.full(n, 1.0 / n)
    prior = prior / prior.sum()
    vis = np.where(np.isfinite(vis) & (vis > 0), vis, 0.0)
    q = np.where(np.isfinite(q), np.clip(q, -1.0, 1.0), 0.0)
    rv = _gumbel_float(root_value)
    rv = 0.0 if rv is None or not math.isfinite(rv) else \
        max(-1.0, min(1.0, rv))
    visited = vis > 0
    if visited.any():
        w = prior[visited]
        v_mix = (rv + float((w * q[visited]).sum())) / \
            (1.0 + float(w.sum()))
    else:
        v_mix = rv
    completed = np.where(visited, q, v_mix)
    cv = _gumbel_float(c_visit)
    cs = _gumbel_float(c_scale)
    cv = GUMBEL_C_VISIT if cv is None or not math.isfinite(cv) \
        or cv < 0 else cv
    cs = GUMBEL_C_SCALE if cs is None or not math.isfinite(cs) \
        or cs < 0 else cs
    sigma = (cv + float(vis.max())) * cs * (completed + 1.0) / 2.0
    logits = np.log(np.maximum(prior, 1e-12)) + sigma
    logits = logits - logits.max()
    out = np.exp(logits)
    total = out.sum()
    if not math.isfinite(total) or total <= 0:
        return prior
    return out / total

def search_policy(env, db, evaluator, prior_cards=None,
                  sims=24, trees=2, rng=None,
                  action_size=246, deadline=None,
                  eval_cache=True, leaf_batch=None):
    """決定化 PUCT 搜尋，回 (pi, value, info)。

    pi 為跨樹等權平均的 Gumbel completed-Q improved
    policy（Step321，Nai 核准第一波；float32，總和 1；
    無子節點時回根先驗聚合）。value 為 root 行動方視角 visit 加權
    Q。info 明示實際 sims/trees/耗時/逾時，不假裝搜滿。
    eval_cache=True（預設，線LU255）跨樹共用 evaluator
    結果快取（key=編碼狀態精確 bytes，見模組 docstring）；
    evaluator 須為編碼狀態純函式。info 含 eval_cache_
    hits/misses 明示實際命中，不假裝省下。
    leaf_batch=None（預設）依 SV_SEARCH_LEAF_BATCH
    （預設開，Step360 跨樹 lockstep 葉批次，同種子與
    逐葉版逐值等價）；False 逐樹逐葉單狀態。info 含
    leaf_batch/eval_calls/eval_states/eval_batch_max/
    eval_batch_mean 明示實際 evaluator 批次。deadline
    在批次版於建樹前檢查（至少跑 1 樹），已建樹全跑
    滿 sims 不中途砍（與舊版同為軟預算）。
    """
    started = time.perf_counter()
    try:
        sims = max(1, min(MAX_SIMS, int(sims)))
    except (TypeError, ValueError):
        sims = 24
    try:
        trees = max(1, min(MAX_TREES, int(trees)))
    except (TypeError, ValueError):
        trees = 2
    rng = rng or random.Random()
    # Dirichlet 需要 numpy Generator/RandomState 介面
    np_rng = np.random.default_rng(rng.randrange(1 << 30)) \
        if hasattr(rng, "randrange") else np.random.default_rng()
    actor = int(env.active)
    visits = np.zeros(int(action_size), dtype=np.float64)
    priors = np.zeros(int(action_size), dtype=np.float64)
    gumbel_pi = np.zeros(int(action_size), dtype=np.float64)
    value_sum = 0.0
    value_weight = 0
    sims_done = 0
    trees_done = 0
    deadline_hit = False
    # 線LU255：快取跨樹共用（跨樹根編碼恆相同、深層
    # 編碼重複亦跨樹），僅存活本次呼叫。
    shared_cache = {} if eval_cache else None
    cache_stats = {"hits": 0, "misses": 0}
    _sh_on = gumbel_sh_enabled()
    # 共享噪聲向量：search_policy 層抽一次，兩樹同
    # top-m 候選集（逐樹抽會變隨機 disjoint）。
    _sh_noise = None
    if _sh_on:
        _sh_noise = []
        for _ in range(int(action_size)):
            _u = min(1.0 - 1e-12, max(1e-12, rng.random()))
            _sh_noise.append(-math.log(-math.log(_u)))
    _tree_infos = []
    _leaf_batch = leaf_batch_enabled() \
        if leaf_batch is None else bool(leaf_batch)
    eval_stats = {"calls": 0, "states": 0, "batch_max": 0}

    def _aggregate(root, done, root_network_value):
        nonlocal sims_done, trees_done
        nonlocal value_sum, value_weight
        if getattr(root, "sh_info", None):
            _tree_infos.append(root.sh_info)
        sims_done += done
        trees_done += 1
        for act, child in root.children.items():
            if 0 <= act < len(visits):
                visits[act] += child.visits
                priors[act] += child.clean_prior
                if child.visits:
                    value_sum += child.value_sum
                    value_weight += child.visits
        # Step321：每棵決定化樹先算 completed-Q improved
        # policy 再跨樹等權平均（PIMC 等權聚合；visit 加權
        # 會讓先驗偏好的世界權重更大、prior 重複計入）。
        if root.children:
            try:
                _acts = [a for a in root.children
                         if 0 <= a < len(gumbel_pi)]
                _probs = gumbel_improved_policy(
                    [root.children[a].clean_prior for a in _acts],
                    [root.children[a].visits for a in _acts],
                    [root.children[a].q for a in _acts],
                    root_value=(root.q
                                if root_network_value is None
                                else root_network_value))
                if _probs.size == len(_acts):
                    for _a, _p in zip(_acts, _probs):
                        gumbel_pi[_a] += float(_p)
            except Exception:
                pass  # 匯入失敗退回 visit 分布，不假裝啟用

    if _leaf_batch:
        # Step360 跨樹 lockstep：逐樹 determinize+prime
        # （chance 種子與 root 噪聲消耗序同舊循序版），
        # 之後每輪各樹葉合併一次 evaluator 批次 forward，
        # 逐樹 send 回填推進。樹內 selection/backprop
        # 順序不變，同種子 pi/visits 逐值等價。
        _gens = []
        _pending = []
        _finished = {}
        for _i in range(trees):
            if deadline is not None and _i >= 1 \
                    and time.perf_counter() >= deadline:
                deadline_hit = True
                break
            det_env = _determinize(
                env, actor, prior_cards, rng)
            gen = _tree_leaf_requests(
                det_env, db, sims, np_rng,
                sh_noise=_sh_noise)
            _gens.append(gen)
            try:
                _pending.append(next(gen))
            except StopIteration as _done:
                _pending.append(None)
                _finished[len(_gens) - 1] = _done.value
        while any(state is not None for state in _pending):
            _idx = [i for i, state in enumerate(_pending)
                    if state is not None]
            _results = _evaluate_leaves(
                [_pending[i] for i in _idx], evaluator,
                eval_cache=shared_cache,
                cache_stats=cache_stats,
                eval_stats=eval_stats)
            for i, result in zip(_idx, _results):
                try:
                    _pending[i] = _gens[i].send(result)
                except StopIteration as _done:
                    _pending[i] = None
                    _finished[i] = _done.value
        # 聚合依樹序（非完成序），浮點加總序同舊版逐值。
        for _i in range(len(_gens)):
            _aggregate(*_finished[_i])
    else:
        for _ in range(trees):
            if deadline is not None and trees_done >= 1 \
                    and time.perf_counter() >= deadline:
                deadline_hit = True
                break
            det_env = _determinize(
                env, actor, prior_cards, rng)
            _aggregate(*_run_tree(
                det_env, db, evaluator, sims, np_rng,
                eval_cache=shared_cache,
                cache_stats=cache_stats,
                sh_noise=_sh_noise, eval_stats=eval_stats))
    pi = (gumbel_pi if gumbel_pi.sum() > 0
          else visits if visits.sum() > 0 else priors)
    if pi.sum() <= 0:
        raise ValueError("搜尋無合法動作分布")
    pi = (pi / pi.sum()).astype(np.float32)
    value = (max(-1.0, min(1.0, value_sum / value_weight))
             if value_weight else 0.0)
    _cand_sets = [set(t["candidates"]) for t in _tree_infos
                  if t.get("candidates")]
    _overlap = (len(set.intersection(*_cand_sets))
                if _cand_sets else 0)
    _pi_pos = pi[pi > 0]
    info = {"sims_done": sims_done, "trees_done": trees_done,
            "sh_enabled": 1 if _sh_on else 0,
            "sh_m": (round(sum(t["m"] for t in _tree_infos)
                           / len(_tree_infos), 2)
                     if _tree_infos else 0),
            "sh_overlap": _overlap,
            "sh_top1_rate": (
                round(sum(1 for t in _tree_infos
                          if t.get("top1_in"))
                      / len(_tree_infos), 3)
                if _tree_infos else None),
            "root_legal": (
                round(sum(t["legal"] for t in _tree_infos)
                      / len(_tree_infos), 2)
                if _tree_infos else None),
            "root_distinct": (
                round(sum(t["distinct"] for t in _tree_infos)
                      / len(_tree_infos), 2)
                if _tree_infos else None),
            "root_max_n": (
                round(sum(t["max_n"] for t in _tree_infos)
                      / len(_tree_infos), 2)
                if _tree_infos else None),
            "pi_argmax_visits": float(
                visits[int(np.argmax(pi))]),
            "pi_entropy": round(float(
                -(_pi_pos * np.log(_pi_pos)).sum()), 4),
            "sims_planned": sims * trees,
            "deadline_hit": deadline_hit,
            "eval_cache_hits": cache_stats["hits"],
            "eval_cache_misses": cache_stats["misses"],
            "leaf_batch": 1 if _leaf_batch else 0,
            "eval_calls": eval_stats["calls"],
            "eval_states": eval_stats["states"],
            "eval_batch_max": eval_stats["batch_max"],
            "eval_batch_mean": (
                round(eval_stats["states"]
                      / eval_stats["calls"], 3)
                if eval_stats["calls"] else 0),
            "elapsed_ms": round(
                (time.perf_counter() - started) * 1000.0, 2)}
    return pi, float(value), info


def blend_search_pi(model_pi, search_pi, legal_mask,
                    mix=0.5):
    """搜尋分布蒸餾混合（純函式）：先以呼叫端合法遮罩
    （idle 空過/浪費融合已遮）過濾搜尋分布再混合；
    過濾後無質量回原 pi，不捏造。"""
    try:
        p = np.asarray(model_pi, dtype=np.float64).reshape(-1).copy()
        s = np.asarray(search_pi, dtype=np.float64).reshape(-1).copy()
        m = np.asarray(legal_mask, dtype=np.float64).reshape(-1)
        w = float(mix)
    except (TypeError, ValueError):
        return model_pi
    if p.size == 0 or s.size != p.size or m.size < p.size \
            or not math.isfinite(w):
        return p.astype(np.float32)
    w = max(0.0, min(1.0, w))
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    s = np.where(np.isfinite(s) & (s > 0) & (m[:p.size] > 0),
                 s, 0.0)
    if s.sum() <= 0 or p.sum() <= 0:
        return (p / p.sum()).astype(np.float32) \
            if p.sum() > 0 else p.astype(np.float32)
    p /= p.sum()
    s /= s.sum()
    out = (1.0 - w) * p + w * s
    return (out / out.sum()).astype(np.float32)
