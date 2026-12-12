"""Step 18：Alt+S 建議解釋（關鍵動作標籤 + 勝率變化）。

純函式：比較動作前後模擬狀態差異產生標籤，不讀畫面、
不臆測未模擬的效果。標籤集合：斬殺 / 解場 / 鋪場 / 打臉 /
抽牌 / 進化 / 超進化 / 守護 / 回復 / 額外PP / 結束回合。
overlay 顯示簡潔版 reason（如「解場·打臉 勝率62.0%(+3.5)」）。
"""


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
                  win_prob_delta: float = None) -> str:
    """簡潔理由字串：標籤 + 勝率（+ 與上一步的變化）。"""
    parts = []
    if tags:
        parts.append("·".join(tags))
    prob = f"勝率{win_prob:.1f}%"
    if win_prob_delta is not None and abs(win_prob_delta) >= 0.05:
        prob += f"({win_prob_delta:+.1f})"
    parts.append(prob)
    return " ".join(parts)


def annotate_action(info: dict, env_before, action: int, env_after,
                    win_prob: float, prev_win_prob: float = None) -> dict:
    """把 tags/win_prob/reason 寫入 describe_action 的 info dict。"""
    tags = tag_action(env_before, action, env_after)
    delta = (round(win_prob - prev_win_prob, 1)
             if prev_win_prob is not None else None)
    info["tags"] = tags
    info["win_prob"] = round(float(win_prob), 1)
    info["win_prob_delta"] = delta
    info["reason"] = format_reason(tags, win_prob, delta)
    return info
