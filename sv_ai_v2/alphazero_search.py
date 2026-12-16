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
- 抽牌/隨機效果在 clone 的 rng 下決定化，同樹分支
  結果一致；跨樹不同抽樣平均掉運氣。
- 和局雙方 -1（Nai 定版，非零和），終局值對所有節點
  同值回傳，不取負（同 module_4_brain 線B32）。
- 合法遮罩由呼叫端後處理（idle 空過/浪費融合等
  本專案 masking 在搜尋分布上再套一次）。
"""
import math
import random
import time
from collections import Counter

import numpy as np

PUCT_C = 1.4
FPU_REDUCTION = 0.2
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
MAX_SIMS = 512
MAX_TREES = 16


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
    seen = Counter()
    for card in list(getattr(env, "graveyard_cards", [[], []])[opp]):
        seen[_card_id(card)] += 1
    for follower in list(getattr(env, "boards", [[], []])[opp]):
        seen[_card_id(getattr(follower, "card", follower))] += 1
    pool = []
    for card in prior_cards:
        cid = _card_id(card)
        if seen.get(cid, 0) > 0:
            seen[cid] -= 1
            continue
        pool.append(card)
    return pool


def _determinize(env, actor, prior_cards, rng):
    """clone env 並以未見池抽樣對手手牌/牌庫（保張數）。"""
    sim = env.clone()
    opp = 1 - int(actor)
    pool = list(unseen_hidden_pool(env, actor, prior_cards))
    rng.shuffle(pool)
    h_len = len(sim.hands[opp])
    need = h_len + len(sim.decks[opp])
    pool = pool[:need]
    if len(pool) < need:
        original = list(sim.hands[opp]) + list(sim.decks[opp])
        pool = pool + original[len(pool):need]
    sim.hands[opp] = pool[:h_len]
    sim.decks[opp] = pool[h_len:]
    return sim


class _Node:
    __slots__ = ("prior", "visits", "value_sum", "children")

    def __init__(self, prior=1.0):
        self.prior = float(prior)
        self.visits = 0
        self.value_sum = 0.0
        self.children = {}

    @property
    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0


def _softmax_priors(logits, legal, rng=None, root=False):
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
    if root and rng is not None and len(probs) > 1:
        try:
            noise = rng.dirichlet(
                [DIRICHLET_ALPHA] * len(probs))
            probs = [(1.0 - DIRICHLET_EPSILON) * p
                     + DIRICHLET_EPSILON * float(n)
                     for p, n in zip(probs, noise)]
        except Exception:
            pass
    total = sum(probs)
    return [p / total for p in probs] if total > 0 else probs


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


def _run_tree(root_env, db, evaluator, sims, rng):
    root = _Node(1.0)
    sims_done = 0
    for _ in range(sims):
        sim = root_env.clone()
        node = root
        path = [(node, sim.active)]
        while node.children and not sim.done:
            sqrt_n = math.sqrt(node.visits + 1)
            parent_q = node.q if path[-1][1] == sim.active \
                else -node.q
            fpu_q = max(-1.0, min(1.0, parent_q - FPU_REDUCTION))
            best_act = best_child = None
            best_score = None
            for act, child in node.children.items():
                score = ((child.q if child.visits else fpu_q)
                         + PUCT_C * child.prior * sqrt_n
                         / (1 + child.visits))
                if best_score is None or score > best_score:
                    best_act, best_child, best_score = \
                        act, child, score
            mover = sim.active
            if not sim.step(best_act, skip_validation=True):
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
            if not legal:
                _backprop(path, -1.0, sim.active, symmetric=True)
                sims_done += 1
                continue
            state = sim.encode_structured_state(db)
            logits, values = evaluator([state])
            logits = np.asarray(logits, dtype=np.float64)
            values = np.asarray(values, dtype=np.float64).reshape(-1)
            if logits.ndim != 2 or logits.shape[0] < 1 \
                    or values.shape[0] < 1:
                raise ValueError("evaluator 回傳形狀錯誤")
            value = float(values[0])
            if not math.isfinite(value):
                value = 0.0
            value = max(-1.0, min(1.0, value))
            priors = _softmax_priors(
                logits[0], legal, rng=rng, root=node is root)
            for act, prior in zip(legal, priors):
                node.children[act] = _Node(prior)
            _backprop(path, value, sim.active)
            sims_done += 1
    return root, sims_done


def search_policy(env, db, evaluator, prior_cards=None,
                  sims=24, trees=2, rng=None,
                  action_size=246, deadline=None):
    """決定化 PUCT 搜尋，回 (pi, value, info)。

    pi 為跨樹 visit 分布（float32，總和 1；無 visit 時
    回根先驗聚合）。value 為 root 行動方視角 visit 加權
    Q。info 明示實際 sims/trees/耗時/逾時，不假裝搜滿。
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
    value_sum = 0.0
    value_weight = 0
    sims_done = 0
    trees_done = 0
    deadline_hit = False
    for _ in range(trees):
        if deadline is not None and trees_done >= 1 \
                and time.perf_counter() >= deadline:
            deadline_hit = True
            break
        det_env = _determinize(env, actor, prior_cards, rng)
        root, done = _run_tree(det_env, db, evaluator, sims, np_rng)
        sims_done += done
        trees_done += 1
        for act, child in root.children.items():
            if 0 <= act < len(visits):
                visits[act] += child.visits
                priors[act] += child.prior
                if child.visits:
                    value_sum += child.value_sum
                    value_weight += child.visits
    pi = visits if visits.sum() > 0 else priors
    if pi.sum() <= 0:
        raise ValueError("搜尋無合法動作分布")
    pi = (pi / pi.sum()).astype(np.float32)
    value = (max(-1.0, min(1.0, value_sum / value_weight))
             if value_weight else 0.0)
    info = {"sims_done": sims_done, "trees_done": trees_done,
            "sims_planned": sims * trees,
            "deadline_hit": deadline_hit,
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
