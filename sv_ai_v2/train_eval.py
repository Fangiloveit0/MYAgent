"""Step 18：訓練後自我對弈評估（新權重 vs 舊權重/隨機策略）。

- policy 介面：callable(env, player) -> action（合法動作）。
  貪婪 policy 由 evaluator（states -> logits, values）建立，
  與 ISMCTS 共用批次評估介面，不直接依賴 torch。
- evaluate_policies 交替先後手與構築配對，勝率以
  (勝 + 0.5*和) / 局數 計；步數上限內未分勝負記和局。
- 結果 append 至 data/train_eval.jsonl；退步判定見
  is_regression（樣本不足不判定，避免小樣本誤殺）。
"""
import json
import os
import random
import time

import numpy as np

from config import ACTION_SIZE, DATA_DIR
from module_2_simulator import SVHeadlessEnv

TRAIN_EVAL_PATH = os.path.join(DATA_DIR, "train_eval.jsonl")
REGRESSION_WINRATE = 0.45
REGRESSION_MIN_GAMES = 10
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

    評估用貪婪而非 MCTS：每步一次 forward，20 局成本遠低於
    訓練本身；新舊權重同條件比較，勝率差異仍具判別力。
    """

    def policy(env, player):
        mask = env.get_legal_mask()
        logits, _ = evaluator([env.encode_structured_state(db)])
        scores = np.asarray(logits[0], dtype=np.float64).copy()
        scores[mask <= 0] = -1e18
        return int(np.argmax(scores))

    return policy


def evaluate_policies(decks: list, policy_a, policy_b,
                      games: int = 20, seed: int = None,
                      max_steps: int = MAX_EVAL_STEPS) -> dict:
    """policy_a vs policy_b 對弈 games 局（交替先後手/構築）。

    decks 為卡片 dict 清單的清單（至少 1 套；>=2 時輪替配對）。
    回傳 {games, wins, losses, draws, winrate}（以 policy_a 視角）。
    """
    if not decks or games <= 0:
        return {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                "winrate": None}
    rng = random.Random(seed)
    wins = losses = draws = 0
    for g in range(games):
        i0 = g % len(decks)
        i1 = (g + 1) % len(decks) if len(decks) > 1 else i0
        a_is_first = (g % 2 == 0)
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
            action = policies[env.active](env, env.active)
            if not env.step(int(action)):
                # policy 回傳非法動作：強制結束回合避免死循環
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
            if total else None}


def is_regression(vs_old: dict | None) -> bool:
    """新權重對舊權重勝率退步判定（樣本不足不判定）。"""
    if not vs_old or vs_old.get("winrate") is None:
        return False
    if vs_old.get("games", 0) < REGRESSION_MIN_GAMES:
        return False
    return vs_old["winrate"] < REGRESSION_WINRATE


def append_train_eval(record: dict, path: str = None) -> str:
    """append 一行 JSON 至 train_eval.jsonl；回傳路徑。"""
    path = path or TRAIN_EVAL_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


def format_eval_summary(vs_old: dict | None, vs_random: dict | None,
                        regression: bool) -> str:
    def _fmt(label, res):
        if not res or not res.get("games"):
            return f"{label}: 未評估"
        return (f"{label}: {res['wins']}勝{res['losses']}敗"
                f"{res['draws']}和 勝率{res['winrate'] * 100:.1f}%"
                f"（{res['games']}局）")
    lines = [_fmt("新 vs 舊", vs_old), _fmt("新 vs 隨機", vs_random)]
    if regression:
        lines.append("警告：新權重對舊權重勝率退步，"
                     "已保留舊權重為正式權重，新權重存為 candidate。")
    return " | ".join(lines)
