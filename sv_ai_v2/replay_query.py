"""Step112 A 線：回放後端查詢／檢核（replay query backend）。

唯讀檢視層，供 Nai 在 setup_all 從零重訓後檢視訓練成果：
對局清單查詢與篩選、逐步狀態還原、關鍵事件時間線、
指定對局／回合跳轉、單局匯出，以及 train_eval／match_log
的趨勢檢核（勝率是否不再固定 50%、最近對局勝率）。

設計要點（純函式優先，方便測試）：
- 本模組只讀不寫：所有查詢函式接受已載入的資料（list/dict）
  或以唯讀方式讀檔；唯一寫檔的是 write_replay_export，且
  只寫呼叫者明確給定的目的路徑（原子寫入），絕不改寫
  sandbox_replays.json、match_log.jsonl、train_eval.jsonl、
  權重或 effect_overrides.json。
- 儲存格式缺口不補假資料：回放快照本來就沒有逐事件紀錄
  （紋章觸發、謝幕曲、入場曲連鎖、護符倒數觸發等皆無），
  事件時間線只列「可由動作編碼＋前後快照差分推導」的事件，
  並以 UNRECORDED_EVENT_KINDS 明示推導不出來的種類。
- Step114 D（P1-8）：回放格式 v2 在每步加 events 欄位
  （錄製端逐筆事件清單，見 sandbox_replay.record_game）
  與頂層 deck_ids／effects_v2；本模組讀取時合併已錄製
  的事件，無 events 欄位的舊格式（v1）仍以快照差分推導
  為備援，不崩潰、不補假資料。觸發歸因（哪個紋章／謝幕
  曲觸發）仍無法從快照推導，見 UNRECORDED_EVENT_KINDS。
- loss 缺口：Step114 C 起，train_eval.jsonl 的評估紀錄
  有 "loss" 欄位（run_train_evaluation 由訓練迴圈傳入
  loss_ema 落檔），eval_summary 讀得到時 loss_available
  為 True；Step114 之前的舊紀錄無此欄位，仍回
  loss_available=False，不回補假值、不以勝率冒充 loss 趨勢。
- 兩階段退步檢定門檻（30 局 45% -> 累計 120 局 43%）在此
  唯讀鏡像 train_eval.py 的常數，僅供趨勢報告顯示；
  判定權威仍在 train_eval.regression_decision，門檻變動時
  以 train_eval.py 為準、同步更新此處。

核心契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、
hand (9,16)、board (5,16)；本模組不碰 sim、不碰訓練邏輯。
"""
import copy
import json
import math
import os

try:
    from config import DATA_DIR as _CONFIG_DATA_DIR
except Exception:
    _CONFIG_DATA_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data")

try:
    from sandbox_replay import (
        END_TURN_ACTION, format_replay_label, format_replay_step,
        replay_summary,
    )
except Exception:  # pragma: no cover - 單獨匯入時的退路
    END_TURN_ACTION = 158
    format_replay_label = None
    format_replay_step = None
    replay_summary = None

MATCH_LOG_REL = os.path.join("data", "match_log.jsonl")
TRAIN_EVAL_REL = os.path.join("data", "train_eval.jsonl")

# 兩階段退步檢定門檻（唯讀鏡像，權威在 train_eval.py）。
REGRESSION_WINRATE = 0.45
REGRESSION_STAGE1_GAMES = 30
REGRESSION_FINAL_WINRATE = 0.43
REGRESSION_FINAL_GAMES = 120

# 回放儲存格式沒有逐事件紀錄，下列事件種類無法從
# 動作編碼＋快照差分推導，只能由快照變化間接看出結果，
# 不能列出觸發本身（觸發原因、觸發者、連鎖順序皆無依據）。
UNRECORDED_EVENT_KINDS = (
    "crest_trigger",       # 紋章觸發（emblem branches 執行）
    "last_words",          # 謝幕曲（從者／護符離場觸發）
    "fanfare_chain",       # 入場曲連鎖（召喚／出牌連帶觸發）
    "amulet_trigger",      # 護符倒數／謝幕曲／回合開始觸發
    "emblem_countdown",    # 紋章倒數遞減與到期觸發
    "damage_source",       # 傷害來源歸因（哪個效果造成該次扣血）
    "spellboost_fusion",   # 魔力增幅／融合連鎖細節
)


def unrecorded_event_kinds() -> list:
    """儲存格式缺口：事件時間線推導不出來的事件種類。"""
    return list(UNRECORDED_EVENT_KINDS)


# ------------------------------------------------------------------
# 唯讀 JSONL 載入（match_log / train_eval）
# ------------------------------------------------------------------

def _read_jsonl(path):
    """讀 JSONL：回傳 (records, bad_lines)；缺檔回 ([], 0)。

    損壞行跳過並計數，不崩潰、不捏造；只讀不寫。
    """
    if not path or not os.path.exists(path):
        return [], 0
    records, bad = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not isinstance(rec, dict):
                bad += 1
                continue
            records.append(rec)
    return records, bad


def match_log_path(base_dir=None) -> str:
    if base_dir:
        return os.path.join(base_dir, MATCH_LOG_REL)
    return os.path.join(_CONFIG_DATA_DIR, "match_log.jsonl")


def train_eval_path(base_dir=None) -> str:
    if base_dir:
        return os.path.join(base_dir, TRAIN_EVAL_REL)
    return os.path.join(_CONFIG_DATA_DIR, "train_eval.jsonl")


def load_match_records(path=None, base_dir=None):
    """讀 data/match_log.jsonl（唯讀）；回傳 (records, bad_lines)。"""
    return _read_jsonl(path or match_log_path(base_dir))


def load_eval_records(path=None, base_dir=None):
    """讀 data/train_eval.jsonl（唯讀）；回傳 (records, bad_lines)。"""
    return _read_jsonl(path or train_eval_path(base_dir))


# ------------------------------------------------------------------
# 對局清單查詢與篩選（sandbox_replays.json 已載入的 list）
# ------------------------------------------------------------------

def _as_text(value):
    return "" if value is None else str(value)


def _meta(replay):
    return (replay or {}).get("meta") or {}


def _names(replay):
    return list((replay or {}).get("player_names") or [])


def _agent_names(replay):
    meta = _meta(replay)
    names = _names(replay)
    for key in ("agent_a_name", "agent_b_name"):
        if meta.get(key):
            names.append(str(meta[key]))
    return names


def _class_names(replay):
    meta = _meta(replay)
    return [str(meta[k]) for k in ("class_a_name", "class_b_name")
            if meta.get(k)]


def filter_replays(replays, outcome=None, winner_name=None,
                   agent_name=None, class_name=None, round_no=None,
                   featured_only=False, min_turns=None,
                   max_turns=None, min_score=None,
                   date_from=None, date_to=None):
    """篩選回放清單（純函式，不改輸入，回傳新 list）。

    outcome：1=A 勝 / 0=和 / -1=A 敗（以 replay["outcome"] 計）；
    winner_name：勝者名（和局 replay 的 winner_name 為 None，
    以 "和局" 篩不到，須用 outcome=0）；agent_name／class_name：
    任一方符合即命中；round_no：meta["round"]；date_from／
    date_to：recorded_at ISO 字串區間（含端點，字串比較，
    格式為 %Y-%m-%dT%H:%M:%S）；min_score：精選分數下限。
    全部條件皆為 AND；未給的條件不篩。
    """
    result = []
    for replay in list(replays or []):
        if not isinstance(replay, dict):
            continue
        meta = _meta(replay)
        if outcome is not None and int(replay.get("outcome", 0) or 0) \
                != int(outcome):
            continue
        if winner_name is not None and \
                _as_text(replay.get("winner_name")) != str(winner_name):
            continue
        if agent_name is not None and \
                str(agent_name) not in _agent_names(replay):
            continue
        if class_name is not None and \
                str(class_name) not in _class_names(replay):
            continue
        if round_no is not None and meta.get("round") != round_no:
            continue
        if featured_only and not meta.get("featured"):
            continue
        turns = replay.get("turns")
        if min_turns is not None and (
                turns is None or int(turns) < int(min_turns)):
            continue
        if max_turns is not None and (
                turns is None or int(turns) > int(max_turns)):
            continue
        if min_score is not None:
            score = replay.get("score")
            if score is None or float(score) < float(min_score):
                continue
        recorded = _as_text(replay.get("recorded_at"))
        if date_from is not None and recorded < str(date_from):
            continue
        if date_to is not None and recorded > str(date_to):
            continue
        result.append(replay)
    return result


def sort_replays(replays, sort_by="recorded", reverse=True):
    """排序回放清單（純函式，不改輸入）。

    sort_by：recorded（recorded_at，缺值排最後；同值以 seq
    決勝）／score（精選分數）／turns（回合數）／steps（步數）。
    """
    items = list(replays or [])

    def recorded_key(r):
        return (_as_text(r.get("recorded_at")),
                int(r.get("seq") or 0))

    def numeric_key(field):
        def key(r):
            value = r.get(field)
            if field == "steps":
                value = len(r.get("steps") or [])
            return (value is None,
                    float(value) if value is not None else 0.0)
        return key

    if sort_by == "score":
        key = numeric_key("score")
    elif sort_by == "turns":
        key = numeric_key("turns")
    elif sort_by == "steps":
        key = numeric_key("steps")
    else:
        key = recorded_key
    return sorted(items, key=key, reverse=bool(reverse))


def find_replay(replays, replay_id):
    """依 id（或 replay_id 推導值）找單局；找不到回 None。"""
    for replay in list(replays or []):
        if not isinstance(replay, dict):
            continue
        if replay.get("id") == replay_id:
            return replay
    return None


def summarize_replays(replays):
    """回放清單聚合統計（純函式，供檢核沙盒對局分布）。

    wins_by_name 以 winner_name 計（和局不計入任何人）；
    avg_turns／avg_steps 只計有數值的局；缺值不捏造。
    """
    items = [r for r in list(replays or []) if isinstance(r, dict)]
    wins = {}
    draws = 0
    featured = 0
    turns = []
    steps = []
    rounds = set()
    scores = []
    for replay in items:
        outcome = int(replay.get("outcome", 0) or 0)
        if outcome == 0:
            draws += 1
        elif replay.get("winner_name"):
            name = str(replay["winner_name"])
            wins[name] = wins.get(name, 0) + 1
        if _meta(replay).get("featured"):
            featured += 1
        if replay.get("turns") is not None:
            turns.append(int(replay["turns"]))
        steps.append(len(replay.get("steps") or []))
        if _meta(replay).get("round") is not None:
            rounds.add(_meta(replay)["round"])
        if replay.get("score") is not None:
            scores.append(float(replay["score"]))
    return {
        "total": len(items),
        "wins_by_name": wins,
        "draws": draws,
        "featured_count": featured,
        "rounds": sorted(rounds),
        "avg_turns": (round(sum(turns) / len(turns), 1)
                      if turns else None),
        "avg_steps": (round(sum(steps) / len(steps), 1)
                      if steps else None),
        "score_max": max(scores) if scores else None,
        "score_min": min(scores) if scores else None,
    }


# ------------------------------------------------------------------
# 逐步狀態還原與跳轉
# ------------------------------------------------------------------

def _clamp_index(replay, index):
    steps = (replay or {}).get("steps") or []
    return max(-1, min(int(index), len(steps) - 1))


def replay_state_at(replay, index=-1):
    """回放第 index 步的狀態（-1=開局，0..n-1=動作後狀態）。

    回傳 {"index","total_steps","turn","step","snapshot",
    "finished","label"}；snapshot 為深拷貝，呼叫端改動不影響
    原 replay；index 超界夾住（與 format_replay_step 一致）。
    無回放（缺 initial 且無 steps）回 {"empty": True}。
    """
    replay = replay or {}
    steps = replay.get("steps") or []
    if not replay.get("initial") and not steps:
        return {"empty": True}
    index = _clamp_index(replay, index)
    if index < 0:
        snapshot = copy.deepcopy(replay.get("initial") or {})
        return {"empty": False, "index": -1,
                "total_steps": len(steps),
                "turn": int((snapshot or {}).get("turn", 1) or 1),
                "step": None, "snapshot": snapshot,
                "finished": False, "label": "開局"}
    step = steps[index]
    return {"empty": False, "index": index,
            "total_steps": len(steps),
            "turn": int(step.get("turn", 1) or 1),
            "step": copy.deepcopy(step),
            "snapshot": copy.deepcopy(step.get("snapshot") or {}),
            "finished": bool(steps) and index == len(steps) - 1,
            "label": str(step.get("label") or "")}


def replay_turn_map(replay):
    """回合 -> 步索引對照（純函式，供指定回合跳轉）。

    回傳 [{"turn","first_index","last_index","steps"}]（依回合
    遞增）；initial 快照（index -1）不列入，其回合見
    replay_state_at(replay, -1)["turn"]。
    """
    steps = (replay or {}).get("steps") or []
    mapping = []
    for i, step in enumerate(steps):
        turn = int(step.get("turn", 1) or 1)
        if mapping and mapping[-1]["turn"] == turn:
            mapping[-1]["last_index"] = i
            mapping[-1]["steps"] += 1
        else:
            mapping.append({"turn": turn, "first_index": i,
                            "last_index": i, "steps": 1})
    return mapping


def jump_to_turn(replay, turn):
    """跳到指定回合：回傳該回合第一步的 index。

    turn <= 開局回合回 -1（開局）；無該回合時回第一個
    更大回合的第一步；超過最後回合回最後一步 index。
    """
    replay = replay or {}
    steps = replay.get("steps") or []
    if not steps:
        return -1
    try:
        target = int(turn)
    except (TypeError, ValueError):
        return -1
    initial = replay.get("initial") or {}
    if target <= int(initial.get("turn", 1) or 1):
        return -1
    for i, step in enumerate(steps):
        if int(step.get("turn", 1) or 1) >= target:
            return i
    return len(steps) - 1


# ------------------------------------------------------------------
# 關鍵事件時間線（僅推導得出者；推導不出者見
# UNRECORDED_EVENT_KINDS，不補假事件）
# ------------------------------------------------------------------

def _action_kind(action):
    if 0 <= action < 117:
        return "play"
    if 117 <= action <= 121:
        return "evolve"
    if 122 <= action <= 126:
        return "super_evolve"
    if 127 <= action <= 156:
        return "attack"
    if action == 157:
        return "extra_pp"
    if action == END_TURN_ACTION:
        return "end_turn"
    return "other"


def _board_names(snapshot, player):
    players = (snapshot or {}).get("players") or []
    if player >= len(players):
        return set()
    return {str(f.get("card_id") or f.get("name") or "")
            for f in players[player].get("board") or []}


def _diff_events(replay, index, step, before, after):
    """前後快照差分推導的事件（血量／場面變化）。"""
    events = []
    names = _names(replay)
    turn = int(step.get("turn", 1) or 1)
    actor = int(step.get("actor", 0) or 0)
    actor_name = str(step.get("actor_name") or
                     (names[actor] if actor < len(names)
                      else f"玩家{actor + 1}"))
    before_players = (before or {}).get("players") or []
    after_players = (after or {}).get("players") or []
    for player in (0, 1):
        if player >= len(before_players) or \
                player >= len(after_players):
            continue
        old, new = before_players[player], after_players[player]
        old_hp = int(old.get("hp", 20) or 0)
        new_hp = int(new.get("hp", 20) or 0)
        if new_hp < old_hp:
            events.append({
                "step_index": index, "turn": turn, "actor": actor,
                "actor_name": actor_name, "kind": "leader_damage",
                "player": player, "delta": new_hp - old_hp,
                "label": str(step.get("label") or ""),
                "text": (f"{names[player] if player < len(names) else f'玩家{player + 1}'}"
                         f"主戰者血量 {old_hp}→{new_hp}"
                         f"（{new_hp - old_hp:+d}）"),
                "extra": {"hp_from": old_hp, "hp_to": new_hp}})
        elif new_hp > old_hp:
            events.append({
                "step_index": index, "turn": turn, "actor": actor,
                "actor_name": actor_name, "kind": "leader_heal",
                "player": player, "delta": new_hp - old_hp,
                "label": str(step.get("label") or ""),
                "text": (f"{names[player] if player < len(names) else f'玩家{player + 1}'}"
                         f"主戰者血量 {old_hp}→{new_hp}"
                         f"（{new_hp - old_hp:+d}）"),
                "extra": {"hp_from": old_hp, "hp_to": new_hp}})
        old_board = old.get("board") or []
        new_board = new.get("board") or []
        if len(new_board) > len(old_board):
            gained = _board_names(after, player) - \
                _board_names(before, player)
            events.append({
                "step_index": index, "turn": turn, "actor": actor,
                "actor_name": actor_name, "kind": "follower_summoned",
                "player": player, "delta": len(new_board) - len(old_board),
                "label": str(step.get("label") or ""),
                "text": (f"{names[player] if player < len(names) else f'玩家{player + 1}'}"
                         f"場面 +{len(new_board) - len(old_board)} 隻"
                         + (f"（{ '、'.join(sorted(gained)) }）"
                            if gained else "")),
                "extra": {"board_from": len(old_board),
                          "board_to": len(new_board)}})
        elif len(new_board) < len(old_board):
            events.append({
                "step_index": index, "turn": turn, "actor": actor,
                "actor_name": actor_name, "kind": "follower_removed",
                "player": player, "delta": len(new_board) - len(old_board),
                "label": str(step.get("label") or ""),
                "text": (f"{names[player] if player < len(names) else f'玩家{player + 1}'}"
                         f"場面 {len(old_board)}→{len(new_board)} 隻"),
                "extra": {"board_from": len(old_board),
                          "board_to": len(new_board)}})
    return events


def _recorded_step_events(replay, index, step):
    """該步已錄製的逐筆事件（格式 v2 的 step["events"]）。

    舊格式無此欄位時回 []，時間線維持快照差分推導為備援。
    錄製事件結構 {kind, text, card_name?, value?, player?}；
    kind 缺失者略過，text 缺失者以 kind 代替，不編造描述。
    """
    recorded = (step or {}).get("events") or []
    if not isinstance(recorded, list):
        return []
    turn = int((step or {}).get("turn", 1) or 1)
    actor = int((step or {}).get("actor", 0) or 0)
    names = _names(replay)
    actor_name = str((step or {}).get("actor_name") or
                     (names[actor] if actor < len(names)
                      else f"玩家{actor + 1}"))
    out = []
    for event in recorded:
        if not isinstance(event, dict) or not event.get("kind"):
            continue
        out.append({
            "step_index": index, "turn": turn, "actor": actor,
            "actor_name": actor_name, "kind": str(event["kind"]),
            "player": event.get("player", actor),
            "delta": event.get("value"),
            "label": str((step or {}).get("label") or ""),
            "text": str(event.get("text") or event["kind"]),
            "extra": {"recorded": True,
                      "card_name": event.get("card_name"),
                      "value": event.get("value")}})
    return out


def replay_event_timeline(replay):
    """關鍵事件時間線（純函式，只列推導得出的事件）。

    回傳 {"events": [...], "unrecorded_kinds": [...],
    "derived_only": True, "recorded_events": n,
    "total_steps": n}；每事件
    {step_index, turn, actor, actor_name, kind, player,
    delta, label, text, extra}。kind 含 play／evolve／
    super_evolve／attack（細分 attack_leader／
    attack_follower，依 label 是否含「敵方主戰者」判）／
    extra_pp／end_turn／illegal／leader_damage／leader_heal／
    follower_summoned／follower_removed／game_end。
    進化／超進化以動作編碼 117-126 判定；致死以最後一步
    勝者＋血量歸零判定（game_end 事件）；紋章觸發、謝幕曲、
    入場曲連鎖等快照看不出的觸發不在 events 內，見
    unrecorded_kinds，不補假事件。
    Step114 D：格式 v2 的 step["events"]（已錄製的逐筆事件）
    會合併進 events（extra["recorded"]=True），舊格式無此
    欄位時 recorded_events=0、derived_only=True，維持快照
    差分推導為備援。
    """
    replay = replay or {}
    steps = replay.get("steps") or []
    events = []
    recorded_count = 0
    for index, step in enumerate(steps):
        before = (replay.get("initial") if index == 0
                  else steps[index - 1].get("snapshot")) or {}
        after = step.get("snapshot") or {}
        turn = int(step.get("turn", 1) or 1)
        actor = int(step.get("actor", 0) or 0)
        names = _names(replay)
        actor_name = str(step.get("actor_name") or
                         (names[actor] if actor < len(names)
                          else f"玩家{actor + 1}"))
        action = int(step.get("action", END_TURN_ACTION))
        kind = _action_kind(action)
        if kind == "attack":
            label = str(step.get("label") or "")
            kind = ("attack_leader" if "敵方主戰者" in label
                    else "attack_follower")
        base = {"step_index": index, "turn": turn, "actor": actor,
                "actor_name": actor_name, "kind": kind,
                "player": actor, "delta": None,
                "label": str(step.get("label") or ""),
                "text": str(step.get("label") or ""),
                "extra": {"action": action}}
        if step.get("illegal"):
            base["extra"]["illegal"] = True
            base["kind"] = "illegal"
            base["text"] = str(step.get("label") or "") + "（非法）"
        events.append(base)
        events.extend(_diff_events(replay, index, step, before, after))
        recorded = _recorded_step_events(replay, index, step)
        recorded_count += len(recorded)
        events.extend(recorded)
    if steps:
        winner = replay.get("winner_name")
        final = steps[-1].get("snapshot") or {}
        players = final.get("players") or []
        lethal = any(int(p.get("hp", 20) or 0) <= 0
                     for p in players)
        if winner or lethal:
            last = steps[-1]
            events.append({
                "step_index": len(steps) - 1,
                "turn": int(last.get("turn", 1) or 1),
                "actor": int(last.get("actor", 0) or 0),
                "actor_name": str(last.get("actor_name") or ""),
                "kind": "game_end", "player": None, "delta": None,
                "label": "",
                "text": f"對局結束：勝者 {winner or '未知'}"
                        + ("（血量歸零）" if lethal else ""),
                "extra": {"winner_name": winner, "lethal": bool(lethal)}})
    return {"events": events,
            "unrecorded_kinds": unrecorded_event_kinds(),
            "derived_only": recorded_count == 0,
            "recorded_events": recorded_count,
            "total_steps": len(steps)}


def format_event_timeline(timeline) -> str:
    """事件時間線文字版（純函式，供匯出／明細顯示）。"""
    timeline = timeline or {}
    events = timeline.get("events") or []
    if not events:
        return "尚無事件：回放無步驟紀錄。"
    lines = [f"關鍵事件時間線（{len(events)} 則，"
             f"共 {timeline.get('total_steps', 0)} 步）："]
    for event in events:
        lines.append(f"  第 {event.get('step_index', 0) + 1} 步・"
                     f"回合 {event.get('turn')}・"
                     f"{event.get('actor_name')}：{event.get('text')}")
    lines.append("未記錄（儲存格式無此欄位，無法推導）："
                 + "、".join(timeline.get("unrecorded_kinds") or []))
    return "\n".join(lines)


# ------------------------------------------------------------------
# 訓練成果檢核（train_eval / match_log 趨勢，唯讀）
# ------------------------------------------------------------------

def _loss_of(record):
    """train_eval 紀錄的 loss（Step114 C）：只採信有限數字，
    無欄位／None／非數字／非有限值皆回 None，不編造。"""
    if not isinstance(record, dict):
        return None
    value = record.get("loss")
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _winrate_of(result):
    if not isinstance(result, dict):
        return None
    value = result.get("winrate")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def regression_decision_mirror(vs_old):
    """兩階段檢定結論的唯讀鏡像（門檻同 train_eval.py）。

    pass／extend／regression／unknown；僅供趨勢報告顯示，
    正式判定以 train_eval.regression_decision 為準。
    """
    if not vs_old or _winrate_of(vs_old) is None:
        return "unknown"
    games = int(vs_old.get("games", 0) or 0)
    winrate = _winrate_of(vs_old)
    if games <= 0:
        return "unknown"
    if games >= REGRESSION_FINAL_GAMES:
        return ("regression" if winrate < REGRESSION_FINAL_WINRATE
                else "pass")
    return "extend" if winrate < REGRESSION_WINRATE else "pass"


def eval_points(records):
    """train_eval 紀錄 -> 趨勢點列（純函式）。

    每點 {time, episodes, vs_old, vs_random, games, loss,
    regression, decision}；vs_old／vs_random 為勝率或 None；
    loss 為評估時記下的訓練 loss_ema 或 None（舊紀錄無此
    欄位是正常的，不回補）。
    """
    points = []
    for rec in list(records or []):
        if not isinstance(rec, dict):
            continue
        vs_old = rec.get("vs_old") or {}
        vs_random = rec.get("vs_random") or {}
        points.append({
            "time": rec.get("time"),
            "episodes": rec.get("episodes"),
            "vs_old": _winrate_of(vs_old),
            "vs_random": _winrate_of(vs_random),
            "games": vs_old.get("games"),
            "loss": _loss_of(rec),
            "regression": bool(rec.get("regression")),
            "decision": regression_decision_mirror(vs_old),
        })
    return points


def detect_flat_winrate(records, key="vs_old"):
    """偵測評估勝率是否釘在固定值（純函式）。

    回傳 {"flat": bool, "value": float|None, "points": n,
    "pinned_at_half": bool}；flat 為 True 表示全部有效點
    勝率完全相等（誤差 <1e-9），n<2 時 flat 為 False。
    pinned_at_half 專指釘在 0.5——訓練初期鏡像驗證飽和
    （全和局／座位全勝）時勝率精確鎖死 50% 的症狀。
    """
    values = []
    for point in eval_points(records):
        value = point.get(key)
        if value is not None:
            values.append(float(value))
    if len(values) < 2:
        return {"flat": False,
                "value": values[0] if values else None,
                "points": len(values), "pinned_at_half": False}
    flat = all(abs(v - values[0]) < 1e-9 for v in values)
    return {"flat": flat, "value": values[0] if flat else None,
            "points": len(values),
            "pinned_at_half": bool(
                flat and abs(values[0] - 0.5) < 1e-9)}


def eval_summary(records):
    """train_eval 趨勢摘要（純函式，供檢核是否真的變強）。

    含首／末／最佳勝率、首末差、退步次數、勝率釘住檢測；
    loss_available 為 True 表示至少一筆紀錄有 loss 欄位
    （Step114 C 起落檔），此時 loss_first／loss_latest／
    loss_delta 可驗證 loss 趨勢；舊紀錄全無 loss 欄位時
    loss_available 仍為 False（見 loss_note），不回補假值。
    """
    points = eval_points(records)
    old_rates = [p["vs_old"] for p in points
                 if p["vs_old"] is not None]
    flat = detect_flat_winrate(records, key="vs_old")
    losses = [p["loss"] for p in points if p["loss"] is not None]
    loss_available = bool(losses)
    loss_note = (
        f"train_eval.jsonl 含 loss 欄位（共 {len(losses)} 筆"
        "有 loss），可驗證 loss 趨勢。"
        if loss_available else
        "train_eval.jsonl 無 loss 欄位：訓練 loss 只印 "
        "console／傳 progress_callback，未寫入任何檔案，"
        "無法從紀錄驗證 loss 下降。")
    return {
        "points": len(points),
        "first_vs_old": old_rates[0] if old_rates else None,
        "latest_vs_old": old_rates[-1] if old_rates else None,
        "best_vs_old": max(old_rates) if old_rates else None,
        "worst_vs_old": min(old_rates) if old_rates else None,
        "delta_vs_old": (
            round(old_rates[-1] - old_rates[0], 4)
            if len(old_rates) >= 2 else None),
        "regressions": sum(1 for p in points if p["regression"]),
        "flat_winrate": flat,
        "loss_available": loss_available,
        "loss_points": len(losses),
        "loss_first": losses[0] if losses else None,
        "loss_latest": losses[-1] if losses else None,
        "loss_delta": (
            round(losses[-1] - losses[0], 4)
            if len(losses) >= 2 else None),
        "loss_note": loss_note,
    }


def match_winrate_summary(records):
    """match_log 勝率摘要（純函式；勝率只計已判定局）。

    與 match_report.summarize_matches 同口徑：winrate =
    win / (win + lose)，無已判定局回 None，不臆測。
    """
    total = 0
    wins = losses = unknown = 0
    turns = []
    for rec in list(records or []):
        if not isinstance(rec, dict):
            continue
        total += 1
        result = str(rec.get("result") or "unknown")
        if result == "win":
            wins += 1
        elif result == "lose":
            losses += 1
        else:
            unknown += 1
        if isinstance(rec.get("final_turn"), (int, float)):
            turns.append(rec["final_turn"])
    decided = wins + losses
    return {
        "total": total, "win": wins, "lose": losses,
        "unknown": unknown,
        "winrate": (round(wins / decided, 4)
                    if decided else None),
        "avg_final_turn": (round(sum(turns) / len(turns), 1)
                           if turns else None),
    }


def training_progress_summary(eval_records, match_records):
    """訓練成果綜合摘要（純函式，唯讀）。

    回傳 {"eval": eval_summary, "match": match_winrate_summary,
    "loss_available": bool, "loss_note": ...}；loss_available
    與 loss_note 取自 eval_summary（Step114 C 起有 loss 欄
    位的紀錄才為 True），B 線 UI 不可把勝率趨勢當成 loss 趨勢顯示。
    """
    summary = eval_summary(eval_records)
    return {
        "eval": summary,
        "match": match_winrate_summary(match_records),
        "loss_available": summary["loss_available"],
        "loss_note": summary["loss_note"],
    }


# ------------------------------------------------------------------
# 匯出單局紀錄（只寫呼叫者給定的目的路徑，不動來源檔）
# ------------------------------------------------------------------

def export_replay_json(replay) -> str:
    """單局回放 JSON 字串（純函式，不寫檔）。"""
    return json.dumps(replay or {}, ensure_ascii=False, indent=2)


def export_replays_index(replays):
    """回放清單輕量索引（純函式，不含逐步快照）。"""
    if replay_summary is None:
        return []
    return [replay_summary(r) for r in list(replays or [])
            if isinstance(r, dict)]


def export_replay_text(replay) -> str:
    """單局回放全文（純函式）：標籤＋逐步驟＋事件時間線。"""
    if format_replay_label is None or format_replay_step is None:
        raise RuntimeError("sandbox_replay 未載入，無法匯出文字版")
    replay = replay or {}
    steps = replay.get("steps") or []
    lines = [format_replay_label(replay), ""]
    for index in range(-1, len(steps)):
        lines.append(format_replay_step(replay, index))
        lines.append("")
    lines.append(format_event_timeline(replay_event_timeline(replay)))
    return "\n".join(lines).rstrip("\n") + "\n"


def write_replay_export(replay, path, fmt="json") -> str:
    """寫出單局匯出檔（原子寫入 tmp＋replace）。

    fmt：json（單局 JSON）或 text（全文）；只寫 path 指定的
    目的檔，絕不改寫來源訓練紀錄。回傳寫入路徑。
    """
    if fmt == "text":
        content = export_replay_text(replay)
    elif fmt == "json":
        content = export_replay_json(replay)
    else:
        raise ValueError(f"未知匯出格式：{fmt}")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)
    return path
