"""Step 18：訓練後自我對弈評估（新權重 vs 舊權重/隨機策略）。

- policy 介面：callable(env, player) -> action（合法動作）。
  貪婪 policy 由 evaluator（states -> logits, values）建立，
  與 ISMCTS 共用批次評估介面，不直接依賴 torch。
- evaluate_policies 交替先後手與構築配對，勝率以
  (勝 + 0.5*和) / 局數 計；步數上限內未分勝負記和局。
- 結果 append 至 data/train_eval.jsonl；退步判定為兩階段檢定
  （Step 21 B2）：第一階段 20 局勝率 >=45% 直接通過；<45%
  不立即判退步，須加跑至累計 100 局，總勝率 <42% 才判退步。
  20 局下 45% 的抽樣噪音極大（標準誤約 11%），單階段門檻
  會把實力相當的新權重約三成誤殺；第二階段以 100 局把
  標準誤壓至約 5%，且只在第一階段未通過時才付出額外成本。
"""
import json
import os
import random
import time

import numpy as np

from config import ACTION_SIZE, DATA_DIR
from module_2_simulator import SVHeadlessEnv

TRAIN_EVAL_PATH = os.path.join(DATA_DIR, "train_eval.jsonl")
# Step 21 B2 兩階段退步檢定門檻
REGRESSION_WINRATE = 0.45        # 第一階段通過門檻（20 局）
REGRESSION_STAGE1_GAMES = 20     # 第一階段局數
REGRESSION_FINAL_WINRATE = 0.42  # 第二階段退步門檻（累計 100 局）
REGRESSION_FINAL_GAMES = 100     # 第二階段累計局數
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


def _eval_games_winrate(vs_old):
    """安全取出 (games, winrate)；資料不足回 (0, None)。"""
    if not vs_old or vs_old.get("winrate") is None:
        return 0, None
    try:
        return int(vs_old.get("games", 0)), float(vs_old["winrate"])
    except (TypeError, ValueError):
        return 0, None


def needs_regression_extension(vs_old: dict | None) -> bool:
    """第一階段未通過、須加跑至累計 100 局才判定（純函式）。

    20 局（或任何 <100 局）勝率 <45% 時回 True；勝率 >=45%
    已通過、或已累計 >=100 局可直接判定，皆回 False。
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
    - pass：<100 局且勝率 >=45%，或 >=100 局且總勝率 >=42%。
    - extend：<100 局且勝率 <45%，須加跑至 100 局。
    - regression：>=100 局且總勝率 <42%。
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

    僅累計 >=100 局且總勝率 <42% 才判退步；20 局勝率 >=45%
    通過、<45% 屬待加跑（needs_regression_extension），
    皆不判退步，避免小樣本噪音誤殺新權重。
    """
    return regression_decision(vs_old) == "regression"


def merge_eval_results(*results) -> dict:
    """合併多段 evaluate_policies 結果（純函式，供加跑累計）。

    勝/敗/和/局數相加，勝率以 (勝+0.5*和)/總局數重算；
    None 或空結果略過，全部無效時回 games=0、winrate=None。
    """
    wins = losses = draws = 0
    for res in results:
        if not res:
            continue
        wins += int(res.get("wins", 0) or 0)
        losses += int(res.get("losses", 0) or 0)
        draws += int(res.get("draws", 0) or 0)
    total = wins + losses + draws
    return {"games": total, "wins": wins, "losses": losses,
            "draws": draws,
            "winrate": round((wins + 0.5 * draws) / total, 4)
            if total else None}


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
