"""Step60/62：天梯沙盒對局回放（sandbox replay）。

Step62：回放展示改仿真實遊戲畫面（Nai 要求保留重要
訊息即可）：replay_board_view() 把逐步快照整理成遊戲
版面 view model（雙方主戰者血量/PP/EP/SEP、場上從者
卡片攻防/關鍵字、手牌列、回合與動作標示），UI 依此
繪製對手在上、我方在下的戰場版面；純函式可單測，
不依賴 Qt。舊 format_replay_step 文字版保留供明細框。

Nai 選加沙盒對局回放：沙盒推演時記錄冠軍/精選對局的
逐回合動作，UI 可選對局逐步回放，看冠軍構築怎麼打。

設計要點：
- 只錄精選對局（任一方為該職業目前第 1 名的對局），
  每輪依精選分數（冠軍參與/爆冷/接近/局長/雙方 CR）
  只保留前幾局，避免整夜 210 局/輪全錄造成檔案膨脹
  與推演變慢；快照只存顯示所需欄位（手牌/場面/血量/
  PP/EP/SEP/牌庫與墓地數/計數器），不存完整 env。
- Step112 A：快照加記護符與紋章（env.amulet_entities／
  env.emblems；舊回放無此鍵，讀取時以空列對待，不補假
  資料）；護符實體 {card, countdown}、紋章 dict（name／
  countdown）只取顯示欄位，不存 effects_v2 全文。
- Step114 D（P1-8）：回放格式 v2——頂層加 deck_ids（雙方
  40 張牌表，a/b 對應 outcome 的 A/B 方）與 effects_v2
  對照表（amulets 以 card_id、emblems 以名稱查；錄製時
  自 env 收集、缺 effects_v2 者不記）；每步加 events
  欄位（逐筆事件清單，結構 {kind, text, card_name?,
  value?, player?}）。sim 的 step() 只回 bool、不對外
  揭露觸發歸因，故現階段 events 為空列（格式預留，見
  REPORT_D）；舊格式（v1，無此三欄）讀取不受影響。
- 回放檔與沙盒狀態分開存 data/sandbox_replays.json
  （原子寫入、上限 30 局、id 去重），沙盒 checkpoint
  不被回放拖慢；重置沙盒時回放一併封存不刪除。
- 錄製走與 evolution._play_one_game 完全相同的對局
  迴圈（同種子建 env、同 policy、非法動作強制結束
  回合），錄製不改變勝負結果；逐步快照為動作執行
  「後」的狀態，另存開局快照，UI 以 -1=開局、
  0..n-1=第 n 步逐步播放並顯示與上一步的血量/PP
  等變化。
- 動作標籤明示卡名與目標（打出 X → 敵方從者 Y /
  攻擊者 → 主戰者 / 進化/超進化從者名），不只給
  動作編號；卡名查不到時明示位置不捏造。

誠實標示：回放為貪婪策略自我對局的模擬過程，雙方
手牌全公開（上帝視角供學習構築打法），非實戰錄影；
精選分數為挑選啟發式，不代表對局品質保證。

核心契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、
hand (9,16)、board (5,16)；本模組只讀 env 狀態。
"""
import hashlib
import json
import os
import random
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REPLAY_REL = os.path.join("data", "sandbox_replays.json")
REPLAY_STORE_LIMIT = 30
REPLAYS_PER_ROUND = 5
END_TURN_ACTION = 158
MAX_REPLAY_STEPS = 600

REPLAY_HINT = (
    "對局展示：推演中預設不錄製、不一直產生資料；"
    "訓練/推演完按「現場推演一局」即時打一局展示"
    "訓練成果，再用上一步/下一步在仿遊戲畫面版面"
    "（對手在上、我方在下）逐步看主戰者血量/PP、"
    "場上從者與手牌（雙方手牌全公開的上帝視角，"
    "模擬對局非實戰錄影）。")

_KEYWORD_LABELS = (
    ("ward", "守護"), ("bane", "必殺"), ("drain", "吸血"),
    ("ambush", "潛行"), ("intimidate", "威壓"),
    ("untargetable", "不可指定"), ("immune_damage", "免傷"),
    ("cannot_attack", "不能攻擊"), ("double_attack", "二回攻擊"),
    # Step103 A1：triple_attack 顯示用三回攻擊（與 manual_authoring 譯名一致）
    ("triple_attack", "三回攻擊"),
)


# ------------------------------------------------------------------
# 快照與動作標籤
# ------------------------------------------------------------------

def _card_name(card) -> str:
    card = card or {}
    return str(card.get("name") or card.get("card_name")
               or card.get("name_ja") or card.get("id")
               or "未知卡")


def emblem_bare_name(name) -> str:
    """紋章裸名（線F253）：重複去除「紋章：」前綴。

    sim gain_emblem 產出的 name 已含單層前綴（線H11 正規化），
    舊回放甚至存雙層；顯示層再加標籤前須先去前綴，否則
    UI 組出「紋章：紋章：X」。無名／只有前綴回空字串。
    """
    bare = str(name or "").strip()
    while bare.startswith("紋章："):
        bare = bare[len("紋章："):].strip()
    return "" if bare == "紋章" else bare


def emblem_display_name(name) -> str:
    """紋章顯示名：恰一層「紋章：」前綴（無名只回「紋章」）。"""
    bare = emblem_bare_name(name)
    return f"紋章：{bare}" if bare else "紋章"


def _int(value, default=0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


_TYPE_NAME_TO_ID = {"follower": 1, "amulet": 2,
                    "countdown_amulet": 3, "spell": 4}


def _card_type_id(card) -> int:
    """卡片類型正規化：官方 1從者/2護符/3倒數護符/4法術。

    sim 生成卡 type 為字串（follower/amulet/spell），卡池
    為數字；舊快照字串型 _int 歸 0 導致手牌不標體質。
    """
    raw = (card or {}).get("type")
    if isinstance(raw, str):
        return _TYPE_NAME_TO_ID.get(raw.strip().lower(), 0)
    return _int(raw)


_EVIDENCE_AMULET_NAMES = ("神域的物證", "理想鄉‧尼坎赫亞",
                          "理想鄉·尼坎赫亞")


def _is_evidence_amulet(card, entity=None) -> bool:
    """顯示層證據護符判定（鏡像 sim _is_evidence_card）。"""
    card = card or {}
    if entity is not None and entity.get("evidence") is not None:
        return True
    v2 = card.get("effects_v2") or {}
    if card.get("is_evidence") or v2.get("is_evidence"):
        return True
    if 21 in set(card.get("tribes") or []):
        return True
    return str(card.get("name") or "") in _EVIDENCE_AMULET_NAMES


def snapshot_hand_card(card) -> dict:
    card = card or {}
    type_id = _card_type_id(card)
    # 線L254：法術/護符無體值。生成卡佔位 atk/hp（如法術
    # 誤帶 1/1）不進快照，避免回放顯示假體值；費用照存
    # （0 費法術顯示 0 費，不被預設值吃掉）。
    countdown = card.get("countdown")
    if countdown is None:
        v2_cd = (card.get("effects_v2") or {}).get("countdown")
        countdown = v2_cd if isinstance(v2_cd, int) \
            and v2_cd >= 0 else None
    return {"card_id": str(card.get("id") or ""),
            "name": _card_name(card),
            "cost": _int(card.get("cost")),
            "atk": _int(card.get("atk")) if type_id == 1 else 0,
            "hp": _int(card.get("hp")) if type_id == 1 else 0,
            "type": type_id,
            "countdown": (_int(countdown)
                          if countdown is not None else None)}


def snapshot_follower(follower) -> dict:
    keywords = [label for attr, label in _KEYWORD_LABELS
                if getattr(follower, attr, False)]
    if getattr(follower, "super_evolved", False):
        keywords.append("超進化")
    elif getattr(follower, "evolved", False):
        keywords.append("進化")
    return {"card_id": str(getattr(follower, "card_id", "") or ""),
            "name": str(getattr(follower, "name", "") or "從者"),
            "atk": _int(getattr(follower, "atk", 0)),
            "hp": _int(getattr(follower, "hp", 0)),
            "max_hp": _int(getattr(follower, "max_hp", 0)),
            "can_attack": bool(getattr(follower, "can_attack", False)),
            "can_face": bool(getattr(follower, "can_face", False)),
            "keywords": keywords}


# 線B254：具名證據護符（與 sim _is_evidence_card 同判定：
# tribes 含證據 21／is_evidence 明示／具名兩張，手刻與生成卡
# 可能缺 tribes）。舊回放快照護符無 evidence 欄位時，view
# 層以玩家 evidence 計數回退顯示（合併後恆單一實體）。
_EVIDENCE_AMULET_NAMES = ("神域的物證", "理想鄉‧尼坎赫亞",
                          "理想鄉·尼坎赫亞")


def _is_evidence_amulet(card) -> bool:
    card = card or {}
    v2 = card.get("effects_v2") or {}
    if card.get("is_evidence") or v2.get("is_evidence"):
        return True
    if 21 in set(card.get("tribes") or []):
        return True
    return str(card.get("name") or "") in _EVIDENCE_AMULET_NAMES


def _amulet_evidence(amulet, player_evidence=None,
                     fallback_ok=True):
    """護符攜帶證據數（顯示用）；非證據護符回 None 不顯示。

    新快照直接帶 evidence；舊快照無此欄位時，具名證據護符
    以玩家 evidence 計數回退（fallback_ok 由呼叫端保證場上
    僅一張證據護符，避免總數重複標在多張上）。
    """
    amulet = amulet or {}
    if amulet.get("evidence") is not None:
        return max(0, _int(amulet.get("evidence")))
    if (fallback_ok and player_evidence
            and str(amulet.get("name") or "")
            in _EVIDENCE_AMULET_NAMES):
        return max(0, _int(player_evidence))
    return None


def snapshot_amulet(entity) -> dict:
    """護符實體快照（env.amulet_entities 元素 {card, countdown}）。

    只取顯示欄位；countdown 為 None 表示無倒數（JSON null，
    不捏造 -1）。Step112 A 新增。線B254：證據護符加記實體
    攜帶證據數 evidence（sim 進場登記恆寫入，缺鍵時比照
    sim 同步語意預設 1）；非證據護符為 None 不顯示。
    """
    entity = entity or {}
    card = entity.get("card") or {}
    countdown = entity.get("countdown")
    # 線L254：證據/土印護符攜帶數進快照，回放場上護符
    # 直接標剩餘數（Nai 指正：只在主戰者列看計數器不夠）。
    # sim 實體缺 evidence 鍵時預設自帶 1（_enter_amulet_entity
    # 語意）；非證據護符為 None，不捏造。
    evidence = entity.get("evidence")
    if evidence is None and _is_evidence_amulet(card):
        evidence = 1
    earth = entity.get("earth_sigils")
    return {"card_id": str(card.get("id") or ""),
            "name": _card_name(card),
            "countdown": (_int(countdown)
                          if countdown is not None else None),
            "evidence": (_int(evidence)
                         if evidence is not None else None),
            "earth_sigils": (_int(earth)
                             if earth is not None else None)}


def snapshot_emblem(emblem) -> dict:
    """紋章快照（env.emblems 元素：gain_emblem 產生的 dict，
    或紋章型法術／護符的卡片 dict）。

    只取顯示欄位；countdown 為 None 表示無倒數（JSON null）。
    Step112 A 新增。
    """
    emblem = emblem or {}
    countdown = emblem.get("countdown")
    return {"card_id": str(emblem.get("id") or ""),
            # 線F253：存恰一層前綴（舊 sim 雙前綴名在此收斂）
            "name": emblem_display_name(emblem.get("name")),
            "countdown": (_int(countdown)
                          if countdown is not None else None)}


def _pair(env, attr, default=0):
    values = getattr(env, attr, None) or [default, default]
    return [_int(values[0], default), _int(values[1], default)]


def snapshot_env(env) -> dict:
    """env 顯示快照（JSON 可序列化，雙方全公開）。"""
    players = []
    hp = _pair(env, "hp", 20)
    cur_pp, max_pp = _pair(env, "cur_pp"), _pair(env, "max_pp")
    ep, sep = _pair(env, "ep"), _pair(env, "sep")
    combo = _pair(env, "combo_count")
    earth = _pair(env, "earth_sigils")
    graveyard = _pair(env, "graveyard")
    evidence = _pair(env, "evidence_count")
    rally = _pair(env, "rally_count")
    fusion = _pair(env, "fusion_count")
    for player in (0, 1):
        hand = (getattr(env, "hands", None) or [[], []])[player]
        board = (getattr(env, "boards", None) or [[], []])[player]
        deck = (getattr(env, "decks", None) or [[], []])[player]
        # Step112 A：護符實體與紋章（舊 env／舊回放缺此屬性時
        # 為空列，不補假資料）。
        amulets = (getattr(env, "amulet_entities", None)
                   or [[], []])[player]
        emblems = (getattr(env, "emblems", None) or [[], []])[player]
        players.append({
            "hp": hp[player],
            "cur_pp": cur_pp[player], "max_pp": max_pp[player],
            "ep": ep[player], "sep": sep[player],
            "hand": [snapshot_hand_card(c) for c in hand],
            "hand_count": len(hand),
            "board": [snapshot_follower(f) for f in board],
            "amulets": [snapshot_amulet(e) for e in amulets],
            "emblems": [snapshot_emblem(e) for e in emblems],
            "deck_count": len(deck),
            "graveyard": graveyard[player],
            "combo": combo[player], "earth_sigils": earth[player],
            "evidence": evidence[player], "rally": rally[player],
            "fusion": fusion[player],
            # Step138：開局留換明細（舊 env 無此資料為空 dict，
            # 顯示層明示無資料，不補假明細）
            "mulligan": dict((getattr(
                env, "mulligan_detail", [{}, {}]) or [{}, {}])[
                    player] or {}),
        })
    return {"turn": _int(getattr(env, "turn", 1), 1),
            "active": _int(getattr(env, "active", 0)),
            "done": bool(getattr(env, "done", False)),
            "winner": _int(getattr(env, "winner", -1), -1),
            "players": players}


def _board_name(env, player, index) -> str:
    board = (getattr(env, "boards", None) or [[], []])[player]
    if 0 <= index < len(board):
        return str(getattr(board[index], "name", "") or "從者")
    return f"第{index + 1}格從者"


def describe_replay_action(env, action) -> str:
    """動作編碼 -> 明示卡名/目標的標籤（執行前呼叫）。"""
    action = _int(action, END_TURN_ACTION)
    actor = _int(getattr(env, "active", 0))
    opp = 1 - actor
    if 0 <= action < 117:
        hand_idx, target_idx = action // 13, action % 13
        hand = (getattr(env, "hands", None) or [[], []])[actor]
        if hand_idx < len(hand):
            card = hand[hand_idx]
            label = (f"打出：{_card_name(card)}"
                     f"（{_int(card.get('cost'))}費）")
        else:
            label = f"打出：手牌{hand_idx + 1}"
        if target_idx == 1:
            label += " → 敵方主戰者"
        elif 2 <= target_idx <= 6:
            label += f" → 敵方{_board_name(env, opp, target_idx - 2)}"
        elif target_idx == 7:
            label += " → 我方主戰者"
        elif 8 <= target_idx <= 12:
            label += f" → 我方{_board_name(env, actor, target_idx - 8)}"
        return label
    if 117 <= action <= 121:
        return f"進化：{_board_name(env, actor, action - 117)}"
    if 122 <= action <= 126:
        return f"超進化：{_board_name(env, actor, action - 122)}"
    if 127 <= action <= 156:
        rel = action - 127
        attacker = _board_name(env, actor, rel // 6)
        target_idx = rel % 6
        if target_idx == 0:
            return f"攻擊：{attacker} → 敵方主戰者"
        return (f"攻擊：{attacker} → "
                f"敵方{_board_name(env, opp, target_idx - 1)}")
    if action == 157:
        return "啟動額外 PP（+1）"
    if action == END_TURN_ACTION:
        return "結束回合"
    return f"保留動作（{action}）"


# ------------------------------------------------------------------
# 錄製一局
# ------------------------------------------------------------------

def record_game(deck_ids_a, deck_ids_b, cards, policy,
                a_is_first=True, seed=0,
                max_steps=MAX_REPLAY_STEPS, meta=None):
    """打一局並錄製逐步回放；回傳 (outcome, replay)。

    outcome 1=A 勝 / 0=和 / -1=A 敗，與
    evolution._play_one_game 同種子同 policy 結果一致。
    meta 供沙盒填入雙方 AI 名稱/職業/CR 等，併入 replay。
    Step114 D（格式 v2）：頂層加 deck_ids（雙方牌表）與
    effects_v2（護符／紋章效果對照表），每步加 events
    欄位（逐筆事件清單；現階段 sim 不揭露觸發歸因，
    為空列，僅作格式預留）。
    """
    from module_2_simulator import SVHeadlessEnv
    deck_a = [cards[cid] for cid in deck_ids_a]
    deck_b = [cards[cid] for cid in deck_ids_b]
    first, second = (deck_a, deck_b) if a_is_first else (deck_b, deck_a)
    state = random.getstate()
    random.seed(seed)
    try:
        env = SVHeadlessEnv(list(first), list(second), seed=seed)
    finally:
        random.setstate(state)
    a_player = 0 if a_is_first else 1
    meta = dict(meta or {})
    player_names = meta.get("player_names") or ["玩家1", "玩家2"]
    replay = {
        "version": 2,
        "seed": seed,
        "a_is_first": bool(a_is_first),
        "player_names": list(player_names),
        "deck_ids": {"a": [str(c) for c in deck_ids_a],
                     "b": [str(c) for c in deck_ids_b]},
        "effects_v2": {"amulets": {}, "emblems": {}},
        "initial": snapshot_env(env),
        "steps": [],
        "outcome": 0,
        "winner_name": None,
        "turns": _int(getattr(env, "turn", 1), 1),
        "meta": meta,
    }

    def _collect_effects():
        """收集護符／紋章 effects_v2（只記首次見到的）。

        護符卡 dict（compile 寫入 card["effects_v2"]）與紋章
        dict（gain_emblem 寫入 effects_v2）皆在 env 上可取；
        缺 effects_v2 者不記、不編造。深拷貝避免後續 sim
        變動污染已錄製的對照表。
        """
        import copy as _copy
        table = replay.setdefault(
            "effects_v2", {"amulets": {}, "emblems": {}})
        amulet_entities = getattr(env, "amulet_entities", None) \
            or [[], []]
        emblems = getattr(env, "emblems", None) or [[], []]
        for side in (0, 1):
            for entity in amulet_entities[side]:
                card = (entity or {}).get("card") or {}
                fx = card.get("effects_v2")
                cid = str(card.get("id") or "")
                if fx is not None and cid \
                        and cid not in table["amulets"]:
                    table["amulets"][cid] = _copy.deepcopy(fx)
            for emblem in emblems[side]:
                fx = (emblem or {}).get("effects_v2")
                # 線F253：對照表鍵與快照名同為單前綴正規形
                name = (emblem_display_name(
                    (emblem or {}).get("name"))
                    if (emblem or {}).get("name") else "")
                if fx is not None and name \
                        and name not in table["emblems"]:
                    table["emblems"][name] = _copy.deepcopy(fx)

    _collect_effects()

    def append_step(action, label, actor, illegal=False):
        # Step171：本步進場紀錄（入場來源，如亡者召還）
        entered = list(getattr(env, "_entered_log", []) or [])
        if hasattr(env, "_entered_log"):
            env._entered_log = []
        vanished = list(getattr(env, "_vanished_log", []) or [])
        if hasattr(env, "_vanished_log"):
            env._vanished_log = []
        replay["steps"].append({
            "index": len(replay["steps"]),
            "turn": _int(getattr(env, "turn", 1), 1),
            "actor": int(actor),
            "actor_name": (player_names[actor]
                           if actor < len(player_names)
                           else f"玩家{actor + 1}"),
            "action": int(action),
            "label": label,
            "illegal": bool(illegal),
            "entered": entered,
            "vanished": vanished,
            "events": [{
                "kind": "entered",
                "text": f"入場：{e.get('name')}"
                        f"（{e.get('via') or '進場'}）",
                "card_name": e.get("name"),
                "player": e.get("player")} for e in entered] + [{
                "kind": "overflow_vanished",
                "text": f"滿場消失：{e.get('name')}"
                        f"（{e.get('via') or '召喚'}，後入場）",
                "card_name": e.get("name"),
                "player": e.get("player")} for e in vanished],
            "snapshot": snapshot_env(env),
        })
        _collect_effects()

    if hasattr(env, "_entered_log"):
        env._entered_log = []
    if hasattr(env, "_vanished_log"):
        env._vanished_log = []
    steps = 0
    while not env.done and steps < int(max_steps):
        actor = _int(getattr(env, "active", 0))
        action = int(policy(env, env.active))
        label = describe_replay_action(env, action)
        if not env.step(action):
            append_step(action, label + "（非法，未執行）",
                        actor, illegal=True)
            env.step(END_TURN_ACTION)  # 同 _play_one_game 強制結束
            append_step(END_TURN_ACTION,
                        "強制結束回合（非法動作）", actor)
        else:
            append_step(action, label, actor)
        steps += 1
    if not env.done or env.winner not in (0, 1):
        outcome = 0
    else:
        outcome = 1 if env.winner == a_player else -1
        replay["winner_name"] = player_names[env.winner]
    replay["outcome"] = outcome
    replay["turns"] = _int(getattr(env, "turn", 1), 1)
    replay["final"] = (replay["steps"][-1]["snapshot"]
                       if replay["steps"] else replay["initial"])
    return outcome, replay


# ------------------------------------------------------------------
# 精選評分與保存
# ------------------------------------------------------------------

def replay_id(replay) -> str:
    meta = (replay or {}).get("meta") or {}
    key = "|".join(str(x) for x in (
        meta.get("round"), meta.get("agent_a_id"),
        meta.get("agent_b_id"), (replay or {}).get("seed"),
        (replay or {}).get("outcome"),
        len((replay or {}).get("steps") or [])))
    return "replay_" + hashlib.sha1(
        key.encode("utf-8")).hexdigest()[:12]


def score_replay(replay) -> float:
    """精選分數（挑選啟發式）：冠軍參與/爆冷/接近/局長。

    meta 需含 cr_a/cr_b/featured（冠軍參與）/
    overall_champion（全體第 1 名參與）才有對應加分，
    缺席不捏造。分數只供每輪保留前幾局排序。
    """
    replay = replay or {}
    meta = replay.get("meta") or {}
    score = 0.0
    if meta.get("featured"):
        score += 40.0
    if meta.get("overall_champion"):
        score += 25.0
    cr_a, cr_b = meta.get("cr_a"), meta.get("cr_b")
    if cr_a is not None and cr_b is not None:
        score += max(0.0, (float(cr_a) + float(cr_b) - 2000.0)
                     / 50.0)  # 雙方 CR 越高越精選
        outcome = _int(replay.get("outcome"))
        if outcome != 0:
            winner_cr = float(cr_a) if outcome > 0 else float(cr_b)
            loser_cr = float(cr_b) if outcome > 0 else float(cr_a)
            if winner_cr < loser_cr:
                score += min(20.0, (loser_cr - winner_cr) / 10.0)
    final = replay.get("final") or {}
    players = final.get("players") or []
    if len(players) == 2:
        hp_diff = abs(_int(players[0].get("hp"))
                      - _int(players[1].get("hp")))
        score += max(0.0, 15.0 - hp_diff)  # 越接近越精彩
    score += min(15.0, _int(replay.get("turns")) * 1.0)
    return round(score, 2)


def format_replay_label(replay) -> str:
    replay = replay or {}
    meta = replay.get("meta") or {}
    names = replay.get("player_names") or ["玩家1", "玩家2"]
    winner = replay.get("winner_name") or "和局"
    round_text = (f"第{meta['round']}輪 "
                  if meta.get("round") is not None else "")
    return (f"{round_text}{names[0]} vs {names[1]}"
            f"（勝者：{winner}，{_int(replay.get('turns'))} 回合，"
            f"{len(replay.get('steps') or [])} 步）")


def replay_summary(replay) -> dict:
    """輕量摘要（UI 清單用，不含逐步快照）。"""
    replay = replay or {}
    meta = replay.get("meta") or {}
    names = replay.get("player_names") or ["玩家1", "玩家2"]
    return {
        "id": replay.get("id") or replay_id(replay),
        "round": meta.get("round"),
        "player_names": list(names),
        "agent_a_name": meta.get("agent_a_name"),
        "agent_b_name": meta.get("agent_b_name"),
        "class_a_name": meta.get("class_a_name"),
        "class_b_name": meta.get("class_b_name"),
        "cr_a": meta.get("cr_a"), "cr_b": meta.get("cr_b"),
        "a_is_first": bool(replay.get("a_is_first")),
        "outcome": _int(replay.get("outcome")),
        "winner_name": replay.get("winner_name") or "和局",
        "turns": _int(replay.get("turns")),
        "steps": len(replay.get("steps") or []),
        "score": replay.get("score", score_replay(replay)),
        "featured_reason": meta.get("featured_reason"),
        "recorded_at": replay.get("recorded_at"),
        "label": format_replay_label(replay),
    }


def replay_path(base_dir=None) -> str:
    return os.path.join(base_dir or _CONFIG_BASE_DIR, REPLAY_REL)


def load_replays(base_dir=None) -> list:
    """讀回放清單（新到舊）；不存在/損壞回 [] 不假裝有回放。"""
    try:
        with open(replay_path(base_dir), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    replays = data.get("replays") if isinstance(data, dict) else data
    if not isinstance(replays, list):
        return []
    replays = [r for r in replays if isinstance(r, dict)
               and isinstance(r.get("steps"), list)]
    replays.sort(key=lambda r: _int(r.get("seq")), reverse=True)
    return replays


def save_replays(replays, base_dir=None,
                 limit=REPLAY_STORE_LIMIT) -> str:
    path = replay_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kept = list(replays or [])[:max(0, int(limit))]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "replays": kept}, f,
                  ensure_ascii=False)
    os.replace(tmp, path)
    return path


def append_replays(new_replays, base_dir=None,
                   limit=REPLAY_STORE_LIMIT) -> list:
    """加入新回放（id 去重、新局優先），上限 limit 局。

    回傳保存後的完整清單（新到舊）。每局補 id/score/
    recorded_at/seq（seq 遞增供新舊排序）。
    """
    existing = load_replays(base_dir)
    max_seq = max([_int(r.get("seq")) for r in existing] or [0])
    prepared = []
    for replay in new_replays or []:
        if not isinstance(replay, dict):
            continue
        item = dict(replay)
        item["id"] = item.get("id") or replay_id(item)
        item["score"] = item.get("score", score_replay(item))
        item.setdefault("recorded_at",
                        time.strftime("%Y-%m-%dT%H:%M:%S"))
        max_seq += 1
        item["seq"] = max_seq
        prepared.append(item)
    seen = set()
    merged = []
    for item in prepared[::-1] + existing:  # 新局在前
        rid = item.get("id") or replay_id(item)
        if rid in seen:
            continue
        seen.add(rid)
        merged.append(item)
    merged = merged[:max(0, int(limit))]
    save_replays(merged, base_dir=base_dir, limit=limit)
    return merged


def archive_replays(base_dir=None):
    """封存回放檔（改名 .bak-時間戳，不刪除）；無檔案回 None。"""
    path = replay_path(base_dir)
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%d%H%M%S")
    backup = f"{path}.bak-{stamp}"
    suffix = 2
    while os.path.exists(backup):
        backup = f"{path}.bak-{stamp}-{suffix}"
        suffix += 1
    os.replace(path, backup)
    # Step62 封存保留上限：只留最新 3 份，不無限累積
    try:
        from io_utils import prune_archives
        prune_archives(path)
    except Exception:
        pass
    return backup


# ------------------------------------------------------------------
# 逐步顯示（UI 純函式）
# ------------------------------------------------------------------

def _format_board(board) -> str:
    if not board:
        return "（空場）"
    parts = []
    for follower in board:
        text = (f"{follower.get('name')} "
                f"{follower.get('atk')}/{follower.get('hp')}")
        if follower.get("keywords"):
            text += "（" + "、".join(follower["keywords"]) + "）"
        parts.append(text)
    return "、".join(parts)


def _amulet_suffix(amulet, info=None) -> str:
    """護符後綴：倒數/證據/土印攜帶數（線L254）。

    舊快照護符無 evidence 鍵時，證據護符以該方 evidence
    計數回填（合併後恆單一實體，計數即攜帶數）；無計數
    不捏造。
    """
    amulet = amulet or {}
    parts = []
    if amulet.get("countdown") is not None:
        parts.append(f"倒數 {amulet['countdown']}")
    evidence = amulet.get("evidence")
    if evidence is None and info is not None and \
            str(amulet.get("name") or "") in _EVIDENCE_AMULET_NAMES:
        evidence = info.get("evidence") or None
    if evidence is not None:
        parts.append(f"證據 {evidence}")
    if amulet.get("earth_sigils") is not None:
        parts.append(f"土印 {amulet['earth_sigils']}")
    return f"（{'、'.join(parts)}）" if parts else ""


def _format_hand(hand) -> str:
    if not hand:
        return "（無手牌）"
    parts = []
    for c in hand:
        # 線L254：文字版手牌標類型；從者標體值，法術/護符
        # 只標類型（護符另標倒數），不顯示佔位體值。
        type_id = _card_type_id(c)
        text = f"{c.get('cost')}費{c.get('name')}"
        if type_id == 1:
            text += f" {_int(c.get('atk'))}/{_int(c.get('hp'))}"
        elif type_id == 4:
            text += "（法術）"
        elif type_id in (2, 3):
            text += "（護符"
            if c.get("countdown") is not None:
                text += f"，倒數 {c['countdown']}"
            text += "）"
        parts.append(text)
    return "、".join(parts)


def _snapshot_lines(replay, snapshot) -> list:
    names = (replay or {}).get("player_names") or ["玩家1", "玩家2"]
    lines = []
    for player, info in enumerate(snapshot.get("players") or []):
        name = names[player] if player < len(names) else f"玩家{player + 1}"
        active = "【行動中】" if snapshot.get("active") == player else ""
        lines.append(
            f"{name}{active}：血量 {info.get('hp')}，"
            f"PP {info.get('cur_pp')}/{info.get('max_pp')}，"
            f"EP {info.get('ep')} / SEP {info.get('sep')}，"
            f"牌庫 {info.get('deck_count')} 張，"
            f"墓地 {info.get('graveyard')}")
        lines.append(
            f"  手牌（{info.get('hand_count')} 張）："
            f"{_format_hand(info.get('hand') or [])}")
        lines.append(
            f"  場面：{_format_board(info.get('board') or [])}")
        # Step112 A：護符／紋章（舊快照無此鍵時不顯示，不補假資料）
        if info.get("amulets"):
            # 線B254：證據護符標剩餘證據數；舊快照無 evidence
            # 欄位時以玩家計數回退（僅一張具名證據護符時）
            _ev_names = [a for a in info["amulets"]
                         if str(a.get("name") or "")
                         in _EVIDENCE_AMULET_NAMES]
            lines.append(
                "  護符：" + "、".join(
                    f"{a.get('name')}{_amulet_suffix(a, info)}"
                    for a in info["amulets"]))
        if info.get("emblems"):
            # 線F253：標籤已含「紋章：」，名稱用裸名防雙前綴
            # （舊回放存雙前綴名亦在此收斂）
            lines.append(
                "  紋章：" + "、".join(
                    f"{emblem_bare_name(e.get('name')) or '紋章'}"
                    f"{'（倒數 ' + str(e.get('countdown')) + '）' if e.get('countdown') is not None else ''}"
                    for e in info["emblems"]))
        counters = []
        for key, label in (("evidence", "證據"), ("rally", "連携"),
                           ("fusion", "融合"), ("combo", "連擊"),
                           ("earth_sigils", "土印")):
            if info.get(key):
                counters.append(f"{label} {info[key]}")
        if counters:
            lines.append("  計數器：" + "、".join(counters))
    return lines


def _bare_emblem_name(name) -> str:
    """紋章裸名（線H254）：重複去除「紋章：」前綴。

    sim／舊回放名稱可能帶一至多層前綴，變化行組
    「紋章進場：X」時用裸名，避免「紋章：紋章：X」。
    """
    text = str(name or "").strip()
    while text.startswith("紋章："):
        text = text[len("紋章："):].strip()
    return text or "紋章"


def _entity_delta_texts(old_items, new_items, label,
                        bare_name=False) -> list:
    """護符／紋章增減與倒數變化文字（線H254）。

    同名以多重集合比對進場／消失；倒數以同名出現序
    配對（進場離場造成索引位移時不誤報他人倒數）。
    """
    def key(item):
        name = str((item or {}).get("name") or label)
        return _bare_emblem_name(name) if bare_name else name

    texts = []
    for _index, item in _multiset_added(
            old_items, new_items, key):
        texts.append(f"{label}進場：{key(item)}")
    for _index, item in _multiset_added(
            new_items, old_items, key):
        texts.append(f"{label}消失：{key(item)}")
    old_by_name = {}
    for item in old_items or []:
        old_by_name.setdefault(key(item), []).append(item)
    seen = {}
    for item in new_items or []:
        name = key(item)
        order = seen.get(name, 0)
        seen[name] = order + 1
        olds = old_by_name.get(name) or []
        if order < len(olds) and \
                olds[order].get("countdown") != \
                item.get("countdown"):
            texts.append(
                f"{name} 倒數 {olds[order].get('countdown')}"
                f"→{item.get('countdown')}")
    return texts


def _delta_lines(replay, before, after) -> list:
    if not before or not after:
        return []
    names = (replay or {}).get("player_names") or ["玩家1", "玩家2"]
    changes = []
    for player in (0, 1):
        try:
            old = before["players"][player]
            new = after["players"][player]
        except (KeyError, IndexError, TypeError):
            continue
        name = names[player] if player < len(names) else f"玩家{player + 1}"
        for key, label in (("hp", "血量"), ("cur_pp", "PP"),
                           ("hand_count", "手牌"),
                           ("deck_count", "牌庫")):
            if old.get(key) != new.get(key):
                changes.append(
                    f"{name}{label} {old.get(key)}→{new.get(key)}")
        old_board = len(old.get("board") or [])
        new_board = len(new.get("board") or [])
        if old_board != new_board:
            changes.append(f"{name}場面 {old_board}→{new_board} 隻")
        # 線H254：護符／紋章進場消失與倒數、證據數變化
        # （此前變化行全缺，只看得到血量/PP/手牌/牌庫/場面隻數）
        for text in _entity_delta_texts(
                old.get("amulets"), new.get("amulets"), "護符"):
            changes.append(f"{name}{text}")
        for text in _entity_delta_texts(
                old.get("emblems"), new.get("emblems"), "紋章",
                bare_name=True):
            changes.append(f"{name}{text}")
        if _int(old.get("evidence")) != _int(new.get("evidence")):
            changes.append(
                f"{name}證據 {_int(old.get('evidence'))}"
                f"→{_int(new.get('evidence'))}")
    return ["變化：" + "；".join(changes)] if changes else []


def _mulligan_lines(replay, snapshot) -> list:
    names = (replay or {}).get("player_names") or ["玩家1", "玩家2"]
    lines = ["開局換牌（雙方各抽 4 張留換）："]
    for player, info in enumerate(snapshot.get("players") or []):
        name = names[player] if player < len(names) else f"玩家{player + 1}"
        detail = info.get("mulligan") or {}
        if not detail:
            lines.append(f"  {name}：尚無換牌明細（舊回放）")
            continue
        order = "先攻" if player == 0 else "後攻"
        lines.append(
            f"  {name}（{order}）起手4張："
            f"{'、'.join(detail.get('initial') or []) or '無'}")
        lines.append(
            f"    ✓保留：{'、'.join(detail.get('kept') or []) or '無'}")
        lines.append(
            f"    ✗換掉：{'、'.join(detail.get('replaced') or []) or '無'}"
            f"　＋換入："
            f"{'、'.join(detail.get('replacements') or []) or '無'}")
    return lines


def format_replay_step(replay, index=-1) -> str:
    """回放第 index 步顯示（-1=開局，0..n-1=動作後狀態）。"""
    replay = replay or {}
    steps = replay.get("steps") or []
    index = max(-1, min(_int(index, -1), len(steps) - 1))
    lines = [format_replay_label(replay)]
    meta = replay.get("meta") or {}
    if meta.get("featured_reason"):
        lines.append(f"精選原因：{meta['featured_reason']}")
    if index < 0:
        snapshot = replay.get("initial") or {}
        lines.append(f"開局（共 {len(steps)} 步，按下一步開始回放）")
        lines.append(f"回合 {snapshot.get('turn', 1)}")
        lines.extend(_mulligan_lines(replay, snapshot))
        lines.extend(_snapshot_lines(replay, snapshot))
        return "\n".join(lines)
    step = steps[index]
    snapshot = step.get("snapshot") or {}
    before = (replay.get("initial") if index == 0
              else steps[index - 1].get("snapshot"))
    lines.append(f"第 {index + 1}/{len(steps)} 步・"
                 f"回合 {step.get('turn')}")
    lines.append(f"{step.get('actor_name')}：{step.get('label')}")
    for entry in step.get("entered") or []:
        lines.append(f"入場：{entry.get('name')}"
                     f"（{entry.get('via') or '進場'}）")
    for entry in step.get("vanished") or []:
        lines.append(f"滿場消失：{entry.get('name')}"
                     f"（{entry.get('via') or '召喚'}，後入場）")
    lines.extend(_delta_lines(replay, before, snapshot))
    lines.extend(_snapshot_lines(replay, snapshot))
    if index == len(steps) - 1:
        winner = replay.get("winner_name") or "和局"
        lines.append(f"對局結束：勝者 {winner}"
                     f"（{replay.get('turns')} 回合）")
    return "\n".join(lines)


def format_replay_list(replays) -> str:
    replays = list(replays or [])
    if not replays:
        return ("尚無對局回放：推演中預設不錄製；按"
                "「現場推演一局」即時展示一局，或開啟"
                "訓練中記錄精選回放。")
    lines = [f"對局回放（{len(replays)} 局，新到舊）："]
    for replay in replays:
        lines.append("  " + format_replay_label(replay))
    return "\n".join(lines)


# ------------------------------------------------------------------
# Step62：仿遊戲畫面 view model（重要訊息即可，UI 依此繪製）
# ------------------------------------------------------------------

BOARD_SLOTS = 5  # 場上從者上限（同 board (5,16) 契約）
# 官方 type：1從者/2護符/3倒數護符/4法術（舊版 2/3 標反）
_TYPE_LABELS = {1: "從者", 2: "護符", 3: "護符", 4: "法術"}


def _pips(current, maximum, full="●", empty="○") -> str:
    """PP/EP 菱形點字串（仿遊戲主戰者徽章下圓點）。"""
    maximum = max(0, _int(maximum))
    current = max(0, min(_int(current), maximum)) if maximum else 0
    return full * current + empty * (maximum - current)


def _truncate(name, limit) -> str:
    name = str(name or "")
    return name if len(name) <= limit else name[:limit - 1] + "…"


def _player_view(replay, snapshot, player) -> dict:
    names = (replay or {}).get("player_names") or ["玩家1", "玩家2"]
    players = (snapshot or {}).get("players") or []
    info = players[player] if player < len(players) else {}
    active = (snapshot or {}).get("active") == player
    cur_pp, max_pp = _int(info.get("cur_pp")), _int(info.get("max_pp"))
    hand = []
    for card in info.get("hand") or []:
        cost = _int(card.get("cost"))
        type_id = _card_type_id(card)
        hand.append({
            "name": str(card.get("name") or "未知卡"),
            "short_name": _truncate(card.get("name") or "未知卡", 9),
            "cost": cost,
            # 線L254：舊快照法術/護符佔位體值在此歸零，
            # view 層不外洩假 atk/hp 給 UI。
            "atk": _int(card.get("atk")) if type_id == 1 else 0,
            "hp": _int(card.get("hp")) if type_id == 1 else 0,
            "type_label": _TYPE_LABELS.get(type_id, ""),
            "countdown": (card.get("countdown")
                          if card.get("countdown") is not None
                          else None),
            # Step162：從者手牌明示體質（攻/血），法術/護符空
            "stats_text": (
                f"{_int(card.get('atk'))}/{_int(card.get('hp'))}"
                if type_id == 1 else ""),
            # 行動中且費用付得起才亮框（仿遊戲可打出手牌提示）
            "playable": bool(active and cost <= cur_pp),
        })
    board = []
    for follower in info.get("board") or []:
        hp, max_hp = _int(follower.get("hp")), _int(
            follower.get("max_hp"))
        board.append({
            "name": str(follower.get("name") or "從者"),
            "short_name": _truncate(follower.get("name") or "從者", 11),
            "atk": _int(follower.get("atk")), "hp": hp,
            "max_hp": max_hp,
            "damaged": bool(max_hp and hp < max_hp),
            "keywords": list(follower.get("keywords") or []),
            "stats_text": f"{_int(follower.get('atk'))}/{hp}",
            "can_attack": bool(follower.get("can_attack")),
            "can_face": bool(follower.get("can_face")),
        })
    counters = []
    for key, label in (("evidence", "證據"), ("rally", "連携"),
                       ("fusion", "融合"), ("combo", "連擊"),
                       ("earth_sigils", "土印")):
        if info.get(key):
            counters.append(f"{label} {info[key]}")
    a_is_first = bool((replay or {}).get("a_is_first", True))
    is_first = (player == 0) == a_is_first
    # Step112 A：護符／紋章（舊快照無此鍵時為空列）
    # 線B254：evidence 傳遞至 view；舊快照無欄位時具名證據
    # 護符以玩家 evidence 計數回退（僅一張時，避免重複標總數）
    _raw_amulets = info.get("amulets") or []
    _ev_named = [a for a in _raw_amulets
                 if str(a.get("name") or "")
                 in _EVIDENCE_AMULET_NAMES]
    amulets = [{
        "name": str(a.get("name") or "護符"),
        "short_name": _truncate(a.get("name") or "護符", 11),
        "type_label": "護符",
        "countdown": (a.get("countdown")
                      if a.get("countdown") is not None else None),
        "evidence": _amulet_evidence(
            a, info.get("evidence"),
            fallback_ok=len(_ev_named) == 1),
    } for a in _raw_amulets]
    # 線F253：name 單前綴正規形（tooltip 用）；short_name 為
    # 裸名，UI 組「紋章：」+ _emblem_text 時不雙前綴，
    # 且截斷額度不被前綴吃掉（舊回放雙前綴亦收斂）
    emblems = [{
        "name": emblem_display_name(e.get("name")),
        "short_name": _truncate(
            emblem_bare_name(e.get("name")) or "紋章", 11),
        "countdown": (e.get("countdown")
                      if e.get("countdown") is not None else None),
    } for e in info.get("emblems") or []]
    return {
        "index": player,
        "name": (names[player] if player < len(names)
                 else f"玩家{player + 1}"),
        "order_label": "先攻" if is_first else "後攻",
        "active": bool(active),
        "hp": _int(info.get("hp"), 20),
        "cur_pp": cur_pp, "max_pp": max_pp,
        "pp_pips": _pips(cur_pp, max_pp),
        "ep": _int(info.get("ep")), "sep": _int(info.get("sep")),
        "ep_pips": _pips(info.get("ep"), 2, "◆", "◇"),
        "sep_pips": _pips(info.get("sep"), 2, "◆", "◇"),
        "deck_count": _int(info.get("deck_count")),
        "graveyard": _int(info.get("graveyard")),
        "hand_count": _int(info.get("hand_count"), len(hand)),
        "hand": hand, "board": board,
        "amulets": amulets, "emblems": emblems,
        "empty_slots": max(0, BOARD_SLOTS - len(board) - len(amulets)),  # Step133 護符共用5格
        "counters_text": "、".join(counters),
    }


def replay_board_view(replay, index=-1) -> dict:
    """回放第 index 步的遊戲版面 view model（-1=開局）。

    只保留重要訊息：回合/動作/變化、雙方主戰者血量與
    PP/EP/SEP、場上從者卡片（攻防/關鍵字/可攻擊）、
    手牌列（費用/卡名/可打出亮框）。top=玩家2（對手
    視角在上）、bottom=玩家1（我方在下），仿真實遊戲
    畫面配置；結局步附勝者。無回放回 {"empty": True}。
    """
    replay = replay or {}
    steps = replay.get("steps") or []
    if not replay.get("initial") and not steps:
        return {"empty": True}
    index = max(-1, min(_int(index, -1), len(steps) - 1))
    if index < 0:
        snapshot = replay.get("initial") or {}
        action_text = "開局換牌（雙方各抽 4 張留換）"
        delta_text = "\n".join(
            line.strip() for line in
            _mulligan_lines(replay, snapshot)[1:])
    else:
        step = steps[index]
        snapshot = step.get("snapshot") or {}
        action_text = (f"{step.get('actor_name')}："
                       f"{step.get('label')}")
        before = (replay.get("initial") if index == 0
                  else steps[index - 1].get("snapshot"))
        delta = _delta_lines(replay, before, snapshot)
        delta_text = delta[0] if delta else ""
    finished = bool(steps) and index == len(steps) - 1
    players = [_player_view(replay, snapshot, p) for p in (0, 1)]
    return {
        "empty": False,
        "title": format_replay_label(replay),
        "turn": _int(snapshot.get("turn"), 1),
        "index": index, "total_steps": len(steps),
        "position_text": ("開局" if index < 0
                          else f"第 {index + 1}/{len(steps)} 步"),
        "action_text": action_text,
        "delta_text": delta_text,
        # Step143：開局留換結構化列（UI 分列展示，舊回放空）
        "mulligan_rows": (
            [line.strip() for line in
             _mulligan_lines(replay, snapshot)[1:]]
            if index < 0 else []),
        "finished": finished,
        "winner_name": (replay.get("winner_name") or "和局")
                       if finished else None,
        "players": players,
        "top": players[1], "bottom": players[0],
    }


# ------------------------------------------------------------------
# Step76：回放簡單動畫（行動高亮/血量變化/進化特效）
# 純函式產出影格序列，UI 以 QTimer 依序套用高亮樣式；
# 不依賴 Qt，可單測。影格只描述「亮哪裡/顯示什麼」，
# 版面仍由 replay_board_view 繪製，不重複存快照。
# ------------------------------------------------------------------

ANIMATION_FRAME_MS = 450       # 高亮影格停留
ANIMATION_AUTOPLAY_MS = 1100   # 自動播放每步間隔（1x）
REPLAY_SPEEDS = (0.5, 1.0, 1.5, 2.0, 4.0)  # Step119 倍速選項


def normalize_replay_speed(speed) -> float:
    """倍速正規化：只接受 REPLAY_SPEEDS，其餘退回 1.0。"""
    try:
        value = float(speed)
    except (TypeError, ValueError):
        return 1.0
    return value if value in REPLAY_SPEEDS else 1.0


def autoplay_interval_ms(speed=1.0) -> int:
    """自動播放每步間隔（ms）：1x=1100，倍速越高越短。"""
    return max(1, int(round(
        ANIMATION_AUTOPLAY_MS / normalize_replay_speed(speed))))


def scaled_animation_ms(duration_ms, speed=1.0) -> int:
    """動畫影格停留依倍速縮放（0 保持 0）。"""
    try:
        duration = int(duration_ms)
    except (TypeError, ValueError):
        return 0
    if duration <= 0:
        return 0
    return max(1, int(round(
        duration / normalize_replay_speed(speed))))


def _hp_deltas(before, after) -> list:
    """雙方主戰者血量變化 [{player, delta, text}]（無變化省略）。"""
    deltas = []
    for player in (0, 1):
        try:
            old = _int(before["players"][player].get("hp"))
            new = _int(after["players"][player].get("hp"))
        except (KeyError, IndexError, TypeError, AttributeError):
            continue
        if new != old:
            delta = new - old
            deltas.append({
                "player": player, "delta": delta,
                "kind": "damage" if delta < 0 else "heal",
                "text": f"{'▼' if delta < 0 else '▲'}{delta:+d}"})
    return deltas


def _action_highlight(step) -> dict:
    """由動作編碼推導高亮來源/目標（位置以動作前場面為準）。

    回傳 {kind, actor, source, target}；source/target 為
    {zone: hand|board|leader, player, index} 或 None。
    """
    action = _int((step or {}).get("action"), END_TURN_ACTION)
    actor = _int((step or {}).get("actor"))
    opp = 1 - actor

    def zone(name, player, index=None):
        return {"zone": name, "player": player, "index": index}

    if 0 <= action < 117:  # 打出手牌
        hand_idx, target_idx = action // 13, action % 13
        target = None
        if target_idx == 1:
            target = zone("leader", opp)
        elif 2 <= target_idx <= 6:
            target = zone("board", opp, target_idx - 2)
        elif target_idx == 7:
            target = zone("leader", actor)
        elif 8 <= target_idx <= 12:
            target = zone("board", actor, target_idx - 8)
        return {"kind": "play", "actor": actor,
                "source": zone("hand", actor, hand_idx),
                "target": target}
    if 117 <= action <= 121:
        return {"kind": "evolve", "actor": actor,
                "source": zone("board", actor, action - 117),
                "target": None}
    if 122 <= action <= 126:
        return {"kind": "super_evolve", "actor": actor,
                "source": zone("board", actor, action - 122),
                "target": None}
    if 127 <= action <= 156:
        rel = action - 127
        target_idx = rel % 6
        target = (zone("leader", opp) if target_idx == 0
                  else zone("board", opp, target_idx - 1))
        return {"kind": "attack", "actor": actor,
                "source": zone("board", actor, rel // 6),
                "target": target}
    kind = "extra_pp" if action == 157 else "end_turn"
    return {"kind": kind, "actor": actor,
            "source": zone("leader", actor), "target": None}


def _multiset_added(before_items, after_items, key):
    """after 中相對 before 新增的項目（保留 after 順序與索引）。"""
    pool = {}
    for item in before_items or []:
        pool[key(item)] = pool.get(key(item), 0) + 1
    added = []
    for index, item in enumerate(after_items or []):
        k = key(item)
        if pool.get(k, 0) > 0:
            pool[k] -= 1
        else:
            added.append((index, item))
    return added


def board_changes(before, after, played=None) -> list:
    """Step160：兩快照間場面/手牌變化（回放凸顯動畫用，純函式）。

    回 [{player, zone, index, kind, name, text}]：
    - board entered/left/changed（新進場、離場、攻防/關鍵字變化）
    - amulet entered/left/changed（護符進場/消失/倒數變化）
    - emblem entered/left/changed（紋章進場/消失/倒數，線H254）
    - counter evidence_changed（證據數變化，線H254）
    - hand drawn/added（牌庫減少張數內的新手牌=抽牌，其餘
      為效果加入手牌；不把生成卡誤標抽牌）
    index 為 after 版面位置（left 為 before 位置，僅供文字）。
    """
    changes = []

    def players(snap):
        return (snap or {}).get("players") or []

    for player in (0, 1):
        b = players(before)[player] if player < len(players(before)) else {}
        a = players(after)[player] if player < len(players(after)) else {}
        # 從者：同名多重集合比對新進場/離場
        b_board, a_board = b.get("board") or [], a.get("board") or []
        for index, f in _multiset_added(
                b_board, a_board, lambda x: x.get("name")):
            changes.append({
                "player": player, "zone": "board", "index": index,
                "kind": "entered", "name": f.get("name"),
                "text": f"進場：{f.get('name')} "
                        f"{_int(f.get('atk'))}/{_int(f.get('hp'))}"})
        for index, f in _multiset_added(
                a_board, b_board, lambda x: x.get("name")):
            changes.append({
                "player": player, "zone": "board", "index": index,
                "kind": "left", "name": f.get("name"),
                "text": f"離場：{f.get('name')}"})
        for index, (old, new) in enumerate(zip(b_board, a_board)):
            if old.get("name") != new.get("name"):
                continue
            if (_int(old.get("atk")), _int(old.get("hp")),
                    list(old.get("keywords") or [])) != (
                    _int(new.get("atk")), _int(new.get("hp")),
                    list(new.get("keywords") or [])):
                changes.append({
                    "player": player, "zone": "board",
                    "index": index, "kind": "changed",
                    "name": new.get("name"),
                    "text": f"{new.get('name')} "
                            f"{_int(old.get('atk'))}/{_int(old.get('hp'))}"
                            f"→{_int(new.get('atk'))}/"
                            f"{_int(new.get('hp'))}"})
        # 護符
        b_am, a_am = b.get("amulets") or [], a.get("amulets") or []
        for index, am in _multiset_added(
                b_am, a_am, lambda x: x.get("name")):
            changes.append({
                "player": player, "zone": "amulet", "index": index,
                "kind": "entered", "name": am.get("name"),
                "text": f"護符進場：{am.get('name')}"})
        for index, am in _multiset_added(
                a_am, b_am, lambda x: x.get("name")):
            changes.append({
                "player": player, "zone": "amulet", "index": index,
                "kind": "left", "name": am.get("name"),
                "text": f"護符消失：{am.get('name')}"})
        # 線H254：倒數以同名出現序配對（進場/消失造成
        # 索引位移時，zip 配對會誤報或漏報）
        _am_old_by_name = {}
        for _am in b_am:
            _am_old_by_name.setdefault(
                _am.get("name"), []).append(_am)
        _am_seen = {}
        for index, new in enumerate(a_am):
            _name = new.get("name")
            _order = _am_seen.get(_name, 0)
            _am_seen[_name] = _order + 1
            _olds = _am_old_by_name.get(_name) or []
            if _order < len(_olds) and \
                    _olds[_order].get("countdown") != \
                    new.get("countdown"):
                changes.append({
                    "player": player, "zone": "amulet",
                    "index": index, "kind": "changed",
                    "name": _name,
                    "text": f"{_name} 倒數 "
                            f"{_olds[_order].get('countdown')}→"
                            f"{new.get('countdown')}"})
        # 線H254：紋章進場/消失/倒數（此前動畫變化全缺，
        # 紋章增減在回放橫幅無任何提示）
        b_em, a_em = b.get("emblems") or [], a.get("emblems") or []
        for index, em in _multiset_added(
                b_em, a_em,
                lambda x: _bare_emblem_name(x.get("name"))):
            changes.append({
                "player": player, "zone": "emblem", "index": index,
                "kind": "entered",
                "name": _bare_emblem_name(em.get("name")),
                "text": "紋章進場："
                        f"{_bare_emblem_name(em.get('name'))}"})
        for index, em in _multiset_added(
                a_em, b_em,
                lambda x: _bare_emblem_name(x.get("name"))):
            changes.append({
                "player": player, "zone": "emblem", "index": index,
                "kind": "left",
                "name": _bare_emblem_name(em.get("name")),
                "text": "紋章消失："
                        f"{_bare_emblem_name(em.get('name'))}"})
        _em_old_by_name = {}
        for _em in b_em:
            _em_old_by_name.setdefault(
                _bare_emblem_name(_em.get("name")), []).append(_em)
        _em_seen = {}
        for index, new in enumerate(a_em):
            _name = _bare_emblem_name(new.get("name"))
            _order = _em_seen.get(_name, 0)
            _em_seen[_name] = _order + 1
            _olds = _em_old_by_name.get(_name) or []
            if _order < len(_olds) and \
                    _olds[_order].get("countdown") != \
                    new.get("countdown"):
                changes.append({
                    "player": player, "zone": "emblem",
                    "index": index, "kind": "changed",
                    "name": _name,
                    "text": f"紋章：{_name} 倒數 "
                            f"{_olds[_order].get('countdown')}→"
                            f"{new.get('countdown')}"})
        # 線H254：證據數變化（場上剩幾個證據的增減提示）
        if _int(b.get("evidence")) != _int(a.get("evidence")):
            changes.append({
                "player": player, "zone": "counter", "index": 0,
                "kind": "evidence_changed", "name": "證據",
                "text": f"證據 {_int(b.get('evidence'))}"
                        f"→{_int(a.get('evidence'))}"})
        # 手牌離開（Step170 區分消失/捨棄/破壞）：打出者
        # （played=(player, before索引)）不計；其餘離開手牌
        # 者依墓地/牌庫變化區分——墓地未增且牌庫未增＝消失
        # （如地害之兔進場使手牌消失，非破壞、非捨棄，不進
        # 墓地）；墓地增加＝捨棄/破壞進墓地；牌庫增加＝洗回。
        left = _multiset_added(
            a.get("hand") or [], b.get("hand") or [],
            lambda x: (x.get("name"), _int(x.get("cost"))))
        if played is not None and played[0] == player:
            left = [(i, c) for i, c in left if i != played[1]]
        grave_delta = _int(a.get("graveyard")) - _int(
            b.get("graveyard"))
        deck_delta = _int(a.get("deck_count")) - _int(
            b.get("deck_count"))
        for index, card in left:
            if grave_delta > 0:
                kind, text = "discarded", (
                    f"手牌進墓地：{card.get('name')}")
                grave_delta -= 1
            elif deck_delta > 0:
                kind, text = "shuffled_back", (
                    f"手牌洗回牌庫：{card.get('name')}")
                deck_delta -= 1
            else:
                kind, text = "banished_hand", (
                    f"手牌消失（非破壞）：{card.get('name')}")
            changes.append({
                "player": player, "zone": "hand", "index": index,
                "kind": kind, "name": card.get("name"),
                "text": text})
        # 手牌新增：牌庫減少量內為抽牌，其餘為效果加入
        added = _multiset_added(
            b.get("hand") or [], a.get("hand") or [],
            lambda x: (x.get("name"), _int(x.get("cost"))))
        deck_drawn = max(0, _int(b.get("deck_count"))
                         - _int(a.get("deck_count")))
        for order, (index, card) in enumerate(added):
            drawn = order < deck_drawn
            changes.append({
                "player": player, "zone": "hand", "index": index,
                "kind": "drawn" if drawn else "added",
                "name": card.get("name"),
                "text": (f"抽牌：{card.get('name')}" if drawn
                         else f"加入手牌：{card.get('name')}")})
    return changes


def animation_frames(replay, index=-1) -> list:
    """回放第 index 步的動畫影格（開局/無回放回 []）。

    影格序列：highlight（行動來源+目標金框，進化/超進化
    紫框+橫幅）→ impact（血量變化紅/綠閃爍+▼/▲ 徽章，
    無血量變化時省略）→ settle（回復一般版面）。
    每格含 duration_ms 供 UI QTimer 排程。
    """
    replay = replay or {}
    steps = replay.get("steps") or []
    index = _int(index, -1)
    if index < 0 or index >= len(steps):
        return []
    step = steps[index]
    before = (replay.get("initial") if index == 0
              else steps[index - 1].get("snapshot")) or {}
    after = step.get("snapshot") or {}
    highlight = _action_highlight(step)
    kind = highlight["kind"]
    banner = {"evolve": "✦ 進化 ✦",
              "super_evolve": "✦✦ 超進化 ✦✦"}.get(kind, "")
    frames = [{
        "phase": "highlight", "kind": kind,
        "highlight": highlight, "banner": banner,
        "hp_deltas": [], "changes": [], "drawn": [],
        "duration_ms": ANIMATION_FRAME_MS,
    }]
    # Step160：場面改變凸顯＋抽牌動畫影格（無變化不插入，
    # 維持既有影格序列相容）。change 亮進場/變化格並橫幅
    # 列出變化；draw 亮新手牌並橫幅「抽牌：卡名」。
    played = None
    if highlight["kind"] == "play" and highlight.get("source"):
        played = (highlight["actor"],
                  highlight["source"].get("index"))
    changes = board_changes(before, after, played=played)
    # Step171：進場卡標示入場來源（亡者召還同名卡完整入場，
    # 不是僅僅身材出現在戰場）
    _entered = list(step.get("entered") or [])
    for change in changes:
        if change["kind"] == "entered":
            for entry in _entered:
                if (entry.get("name") == change["name"]
                        and entry.get("player")
                        == change["player"]):
                    via = entry.get("via") or "進場"
                    change["via"] = via
                    change["text"] = (
                        f"入場：{change['name']}（{via}） "
                        + change["text"].split(" ", 1)[-1])
                    _entered.remove(entry)
                    break
    board_side = [c for c in changes
                  if c["kind"] not in ("drawn", "added")]
    for entry in step.get("vanished") or []:
        board_side.append({
            "player": entry.get("player"), "zone": "board",
            "index": -1, "kind": "overflow_vanished",
            "name": entry.get("name"),
            "text": f"滿場消失：{entry.get('name')}"
                    f"（{entry.get('via') or '召喚'}，後入場）"})
    drawn = [c for c in changes if c["kind"] == "drawn"]
    added = [c for c in changes if c["kind"] == "added"]
    if board_side:
        frames.append({
            "phase": "change", "kind": kind,
            "highlight": highlight,
            "banner": "場面變化：" + "、".join(
                c["text"] for c in board_side[:4]),
            "hp_deltas": [], "changes": board_side, "drawn": [],
            "duration_ms": ANIMATION_FRAME_MS,
        })
    if drawn or added:
        frames.append({
            "phase": "draw", "kind": kind,
            "highlight": highlight,
            "banner": "、".join(c["text"] for c in drawn + added),
            "hp_deltas": [], "changes": drawn + added,
            "drawn": drawn,
            "duration_ms": ANIMATION_FRAME_MS,
        })
    deltas = _hp_deltas(before, after)
    if deltas:
        frames.append({
            "phase": "impact", "kind": kind,
            "highlight": highlight, "banner": banner,
            "hp_deltas": deltas, "changes": changes,
            "drawn": drawn,
            "duration_ms": ANIMATION_FRAME_MS,
        })
    frames.append({
        "phase": "settle", "kind": kind,
        "highlight": None, "banner": "", "hp_deltas": [],
        "changes": [], "drawn": [], "duration_ms": 0,
    })
    return frames
