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
    # 線KT255：障壁/沉默等狀態原未顯示，回放看不出攻擊未受
    # 反擊（障壁消耗）或謝幕曲未觸發（沉默）的原因
    ("barrier", "障壁"), ("silenced", "沉默"),
    ("cannot_be_attacked", "不能被攻擊"),
    ("cannot_be_destroyed_by_effects", "抗能力破壞"),
    ("must_be_targeted", "必須指定"),
    ("ignore_ward", "無視守護"), ("light_rune", "光紋"),
    ("cannot_evolve", "不能進化"),
)


# ------------------------------------------------------------------
# 快照與動作標籤
# ------------------------------------------------------------------

def _card_name(card) -> str:
    card = _as_dict(card)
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


def is_faith_entity(item) -> bool:
    """線JZ255：信仰不是紋章（佔領袖區一格、計入上限5，
    身分區分）。is_faith 旗標為準；舊快照無旗標時以
    「信仰：」名稱前綴辨識（舊版誤標「紋章：信仰：」亦認）。"""
    item = _as_dict(item)
    if item.get("is_faith"):
        return True
    name = emblem_bare_name(item.get("name"))
    return name.startswith("信仰：")


def faith_bare_name(name) -> str:
    bare = emblem_bare_name(name)
    while bare.startswith("信仰："):
        bare = bare[len("信仰："):].strip()
    return bare


def faith_display_name(name, faith_value=None) -> str:
    """信仰顯示名：「信仰：名稱（信仰值 N）」，無紋章前綴。"""
    bare = faith_bare_name(name)
    text = f"信仰：{bare}" if bare else "信仰"
    if faith_value is not None:
        text += f"（信仰值 {_int(faith_value)}）"
    return text


def _int(value, default=0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# 線BX255：舊回放快照相容——舊檔可能缺欄位，或欄位型別
# 與現行格式不同（player_names 只剩 1 名、steps/players/
# hand/board 項目非 dict、meta 非 dict、CR 為字串等）。
# 讀取端一律正規化：非 dict 視為空 dict、非 list 視為
# 空列、列中非 dict 以空 dict 佔位（保留位置/張數供
# 高亮索引，不捏造卡名以外的內容，顯示層以既有 fallback
# 名稱呈現）；有效舊資料行為不變。
def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value) -> list:
    return value if isinstance(value, list) else []


def _dict_items(value) -> list:
    return [item if isinstance(item, dict) else {}
            for item in _as_list(value)]


def _str_list(value) -> list:
    """字串列正規化：舊快照 keywords/mulligan 明細若為
    單一字串，視為一項（不逐字拆開）；list 逐項轉字串。"""
    if isinstance(value, str):
        return [value] if value else []
    return [str(item) for item in _as_list(value)
            if item is not None and str(item)]


def _player_names(replay) -> list:
    """雙方名稱：缺席/只剩 1 名/非 list 時以玩家N 補齊。"""
    names = _as_list(_as_dict(replay).get("player_names"))
    result = [str(names[i]) if i < len(names) and names[i]
              else f"玩家{i + 1}" for i in (0, 1)]
    result.extend(str(name) for name in names[2:] if name)
    return result


def _steps(replay) -> list:
    return _dict_items(_as_dict(replay).get("steps"))


def _snapshot_players(snapshot) -> list:
    players = _dict_items(_as_dict(snapshot).get("players"))
    return (players + [{}, {}])[:2]


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_TYPE_NAME_TO_ID = {"follower": 1, "amulet": 2,
                    "countdown_amulet": 3, "spell": 4}


def _card_type_id(card) -> int:
    """卡片類型正規化：官方 1從者/2護符/3倒數護符/4法術。

    sim 生成卡 type 為字串（follower/amulet/spell），卡池
    為數字；舊快照字串型 _int 歸 0 導致手牌不標體質。
    """
    raw = _as_dict(card).get("type")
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


def enhance_tiers(card) -> list:
    """線JR255：卡的爆能門檻（總付PP）清單，通用讀取。

    來源：快照已存 enhance_tiers，或 effects_v2 fanfare
    enhance 分支 condition_threshold。無爆能回 []。
    """
    card = _as_dict(card)
    raw = card.get("enhance_tiers")
    tiers = []
    if isinstance(raw, (list, tuple)):
        tiers = [_int(t) for t in raw]
    else:
        v2 = _as_dict(card.get("effects_v2"))
        for br in _dict_items(v2.get("branches")):
            if br.get("trigger") == "fanfare" and \
                    br.get("condition_type") == "enhance":
                tiers.append(_int(br.get("condition_threshold")))
    return sorted({t for t in tiers if t > 0})


def printed_cost(card) -> int:
    """印刷（原）費用：快照 original_cost 優先，否則 cost。"""
    card = _as_dict(card)
    if card.get("original_cost") is not None:
        return _int(card.get("original_cost"))
    return _int(card.get("cost"))


def effective_cost(card, env=None, player=None) -> int:
    """有效費用（線LC255）：實際打出要付的基礎費用。

    優先序：env._effective_cost（靜態動態減費須以持有者
    狀態評估，暫切 active 後還原）> 快照 effective_cost
    > 卡上減費欄位推算（set_cost 先行、扣三軌減費，與
    sim 無靜態分支公式一致）。舊快照無欄位回印刷費，
    不捏造降費。
    """
    card = _as_dict(card)
    if env is not None and hasattr(env, "_effective_cost"):
        _prev = getattr(env, "active", None)
        try:
            if player is not None:
                env.active = int(player)
            return max(0, _int(env._effective_cost(card)))
        except Exception:
            pass
        finally:
            if player is not None and _prev is not None:
                env.active = _prev
    if card.get("effective_cost") is not None:
        return max(0, _int(card.get("effective_cost")))
    cost = printed_cost(card)
    if "_set_cost_temp" in card:
        cost = _int(card.get("_set_cost_temp"), cost)
    elif "_set_cost" in card:
        cost = _int(card.get("_set_cost"), cost)
    cost -= (_int(card.get("cost_reduction"))
             + _int(card.get("cost_reduction_temp"))
             + _int(card.get("cost_reduction_opp_temp")))
    return max(0, cost)


_ALT_KIND_LABELS = {"crystallize": "結晶",
                    "accelerate": "激奏"}


def alt_form_info(card):
    """快照替代形態 {cost, kind} 正規化；無回 None。"""
    raw = _as_dict(card).get("alt_form")
    if isinstance(raw, dict) and raw.get("kind") in _ALT_KIND_LABELS:
        return {"cost": max(0, _int(raw.get("cost"))),
                "kind": raw["kind"]}
    if isinstance(raw, (list, tuple)) and len(raw) >= 2 \
            and raw[1] in _ALT_KIND_LABELS:
        return {"cost": max(0, _int(raw[0])), "kind": raw[1]}
    return None


def cost_label(card, cur_pp=None, env=None, player=None,
               alt_form=None) -> str:
    """費用標示（線LC255）：有效費為主、原費對照。

    無修正「X費」；降費「2費（原8費・降費）」、增費
    「10費（原8費・增費）」。爆能照舊附加（手牌標門檻、
    動作標實際總付）；結晶/激奏手牌標替代費、動作實際
    以替代形態打出時 alt_form 給定標「1費・結晶（原8費）」
    不冒充本體費用。
    """
    printed = printed_cost(card)
    eff = effective_cost(card, env=env, player=player)
    if alt_form is not None:
        info = alt_form_info({"alt_form": alt_form}) \
            or alt_form_info(card)
        if info is not None:
            label = (f"{info['cost']}費・"
                     f"{_ALT_KIND_LABELS[info['kind']]}"
                     f"（原{printed}費")
            if eff != printed:
                label += f"・{'降費' if eff < printed else '增費'}後{eff}費"
            return label + "）"
    if eff < printed:
        base = f"{eff}費（原{printed}費・降費）"
    elif eff > printed:
        base = f"{eff}費（原{printed}費・增費）"
    else:
        base = f"{eff}費"
    tiers = enhance_tiers(card)
    alt = alt_form_info(card)
    if cur_pp is None:
        if tiers:
            base += "・爆能" + "/".join(str(t) for t in tiers)
        if alt is not None:
            base += (f"・{_ALT_KIND_LABELS[alt['kind']]}"
                     f"{alt['cost']}")
        return base
    if tiers:
        affordable = [t for t in tiers if t <= _int(cur_pp)]
        if affordable:
            tier = max(affordable)
            return f"{base}・爆能強化{tier}，總付{tier}PP"
        return f"{base}，未爆能（爆能{tiers[0]}）"
    return base


def enhance_cost_label(card, cur_pp=None) -> str:
    """相容別名（線JR255）：語意同 cost_label。"""
    return cost_label(card, cur_pp=cur_pp)

def snapshot_hand_card(card, env=None, player=None,
                       alt_form=None) -> dict:
    card = _as_dict(card)
    type_id = _card_type_id(card)
    # 線L254：法術/護符無體值。生成卡佔位 atk/hp（如法術
    # 誤帶 1/1）不進快照，避免回放顯示假體值；費用照存
    # （0 費法術顯示 0 費，不被預設值吃掉）。
    countdown = card.get("countdown")
    if countdown is None:
        v2_cd = _as_dict(card.get("effects_v2")).get("countdown")
        countdown = v2_cd if isinstance(v2_cd, int) \
            and not isinstance(v2_cd, bool) \
            and v2_cd >= 0 else None
    # 線LC255：cost 保留印刷費相容舊消費者，另存
    # original/effective 供降費標示與可打出判定。
    _alt = alt_form_info({"alt_form": alt_form}) \
        or alt_form_info(card)
    return {"card_id": str(card.get("id") or ""),
            "name": _card_name(card),
            "cost": printed_cost(card),
            "original_cost": printed_cost(card),
            "effective_cost": effective_cost(
                card, env=env, player=player),
            "alt_form": _alt,
            "atk": _int(card.get("atk")) if type_id == 1 else 0,
            "hp": _int(card.get("hp")) if type_id == 1 else 0,
            "type": type_id,
            "countdown": (_int(countdown)
                          if countdown is not None else None),
            # 線JR255：爆能門檻進快照，手牌標示不再只標基礎費
            "enhance_tiers": enhance_tiers(card)}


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
    entity = _as_dict(entity)
    card = _as_dict(entity.get("card"))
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


def snapshot_emblem(emblem, faith_value=None) -> dict:
    """領袖區快照（env.emblems 元素：紋章或信仰實體）。

    線JZ255：信仰保留 is_faith/faith_value、名稱不加紋章
    前綴、無倒數；舊版遺失旗標使信仰被標成紋章且倒數
    -1 被回合開始 expire 而消失。紋章行為不變。
    """
    emblem = _as_dict(emblem)
    if is_faith_entity(emblem):
        return {"card_id": str(emblem.get("faith_source_id")
                               or emblem.get("id") or ""),
                "name": faith_display_name(emblem.get("name")),
                "is_faith": True,
                "faith_value": (_int(faith_value)
                                if faith_value is not None
                                else _int(emblem.get("faith_value"))),
                "countdown": None}
    countdown = emblem.get("countdown")
    return {"card_id": str(emblem.get("id") or ""),
            # 線F253：存恰一層前綴（舊 sim 雙前綴名在此收斂）
            "name": emblem_display_name(emblem.get("name")),
            "is_faith": False,
            "countdown": (_int(countdown)
                          if countdown is not None else None)}


def _pair(env, attr, default=0):
    values = getattr(env, attr, None)
    if not isinstance(values, (list, tuple)):
        values = []
    return [_int(values[i], default) if i < len(values)
            else default for i in (0, 1)]


def _env_alt_form(env, card):
    """自 env 所屬 sim 模組查替代形態規格（不 import sim
    避免循環）；查無回 None，不捏造結晶/激奏。"""
    try:
        import sys as _sys
        mod = _sys.modules.get(type(env).__module__)
        forms = getattr(mod, "ALT_FORMS", None) or {}
        src = getattr(mod, "_card_source_id", None)
        cid = src(card) if callable(src) else None
        if cid is None:
            names = getattr(mod, "_ALT_FORM_NAMES", None) or {}
            cid = names.get(_card_name(card))
        spec = forms.get(cid)
        if spec:
            return {"cost": _int(spec[0]), "kind": spec[1]}
    except Exception:
        pass
    return None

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
    # 線AW254：主戰者屏障（舊 env 無此欄位視為無，不捏造）
    _lb = getattr(env, "leader_barrier", None) or [False, False]
    leader_barrier = [bool(_lb[0]), bool(_lb[1])]
    _epp = getattr(env, "extra_pp_used", None)
    extra_pp_used = ([bool(_epp[0]), bool(_epp[1])]
                     if isinstance(_epp, (list, tuple))
                     and len(_epp) >= 2 else None)
    rally = _pair(env, "rally_count")
    faith = _pair(env, "faith_count")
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
            # 線LL255：後攻 BPP 兩段（T<=5/T>=6）使用狀態；
            # 先攻 None 不誤標，舊 env 無欄位 None 不捏造
            "extra_pp_used": (extra_pp_used if player == 1
                              else None),
            "ep": ep[player], "sep": sep[player],
            "hand": [snapshot_hand_card(
                c, env=env, player=player,
                alt_form=_env_alt_form(env, c))
                for c in hand],
            "hand_count": len(hand),
            "board": [snapshot_follower(f) for f in board],
            "amulets": [snapshot_amulet(e) for e in amulets],
            "emblems": [snapshot_emblem(e, faith[player])
                        for e in emblems],
            "faith": faith[player],
            "deck_count": len(deck),
            "graveyard": graveyard[player],
            "combo": combo[player], "earth_sigils": earth[player],
            "evidence": evidence[player], "rally": rally[player],
            "leader_barrier": leader_barrier[player],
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
            _cur_pp = (getattr(env, "cur_pp", None)
                       or [0, 0])[actor]
            # 線LC255：實際以結晶/激奏打出時標替代費，
            # 降費標有效費（原費對照），與實際扣 PP 一致。
            _alt = None
            if hasattr(env, "_alt_form"):
                try:
                    _spec = env._alt_form(card, actor)
                except Exception:
                    _spec = None
                if _spec:
                    _alt = {"cost": _int(_spec[0]),
                            "kind": _spec[1]}
            label = (f"打出：{_card_name(card)}"
                     f"（{cost_label(card, _cur_pp, env=env, player=actor, alt_form=_alt)}）")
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
    # 線JX255：策動 160-164／融合 165-245 原全標「保留動作」，
    # 回放看不出做了什麼（實跑 2320 次）。實體序同 sim
    # _board_entities：從者在前、護符在後。
    if 160 <= action <= 164:
        idx = action - 160
        board = (getattr(env, "boards", None) or [[], []])[actor]
        amulets = (getattr(env, "amulet_entities", None)
                   or [[], []])[actor]
        if idx < len(board):
            return f"策動：{getattr(board[idx], 'name', '') or '從者'}"
        j = idx - len(board)
        if j < len(amulets):
            card = (amulets[j] or {}).get("card") or {}
            return f"策動：{_card_name(card)}"
        return f"策動：第{idx + 1}格"
    if 165 <= action <= 245:
        rel = action - 165
        hand = (getattr(env, "hands", None) or [[], []])[actor]
        fi, mi = rel // 9, rel % 9
        fname = (_card_name(hand[fi]) if fi < len(hand)
                 else f"手牌{fi + 1}")
        mname = (_card_name(hand[mi]) if mi < len(hand)
                 else f"手牌{mi + 1}")
        return f"融合：{fname} ← {mname}"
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
    replay = _as_dict(replay)
    meta = _as_dict(replay.get("meta"))
    key = "|".join(str(x) for x in (
        meta.get("round"), meta.get("agent_a_id"),
        meta.get("agent_b_id"), replay.get("seed"),
        replay.get("outcome"), len(_steps(replay))))
    return "replay_" + hashlib.sha1(
        key.encode("utf-8")).hexdigest()[:12]


def score_replay(replay) -> float:
    """精選分數（挑選啟發式）：冠軍參與/爆冷/接近/局長。

    meta 需含 cr_a/cr_b/featured（冠軍參與）/
    overall_champion（全體第 1 名參與）才有對應加分，
    缺席不捏造。分數只供每輪保留前幾局排序。
    """
    replay = _as_dict(replay)
    meta = _as_dict(replay.get("meta"))
    score = 0.0
    if meta.get("featured"):
        score += 40.0
    if meta.get("overall_champion"):
        score += 25.0
    cr_a = _float_or_none(meta.get("cr_a"))
    cr_b = _float_or_none(meta.get("cr_b"))
    if cr_a is not None and cr_b is not None:
        score += max(0.0, (cr_a + cr_b - 2000.0)
                     / 50.0)  # 雙方 CR 越高越精選
        outcome = _int(replay.get("outcome"))
        if outcome != 0:
            winner_cr = cr_a if outcome > 0 else cr_b
            loser_cr = cr_b if outcome > 0 else cr_a
            if winner_cr < loser_cr:
                score += min(20.0, (loser_cr - winner_cr) / 10.0)
    players = _dict_items(
        _as_dict(replay.get("final")).get("players"))
    if len(players) == 2 and all("hp" in p for p in players):
        hp_diff = abs(_int(players[0].get("hp"))
                      - _int(players[1].get("hp")))
        score += max(0.0, 15.0 - hp_diff)  # 越接近越精彩
    score += min(15.0, _int(replay.get("turns")) * 1.0)
    return round(score, 2)


def format_replay_label(replay) -> str:
    replay = _as_dict(replay)
    meta = _as_dict(replay.get("meta"))
    names = _player_names(replay)
    winner = replay.get("winner_name") or "和局"
    round_text = (f"第{meta['round']}輪 "
                  if meta.get("round") is not None else "")
    return (f"{round_text}{names[0]} vs {names[1]}"
            f"（勝者：{winner}，{_int(replay.get('turns'))} 回合，"
            f"{len(_steps(replay))} 步）")


def replay_summary(replay) -> dict:
    """輕量摘要（UI 清單用，不含逐步快照）。"""
    replay = _as_dict(replay)
    meta = _as_dict(replay.get("meta"))
    names = _player_names(replay)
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
        "steps": len(_steps(replay)),
        "score": replay.get("score", score_replay(replay)),
        "featured_reason": meta.get("featured_reason"),
        "recorded_at": replay.get("recorded_at"),
        "label": format_replay_label(replay),
    }


def replay_path(base_dir=None) -> str:
    return os.path.join(base_dir or _CONFIG_BASE_DIR, REPLAY_REL)


def _valid_replays(data) -> list:
    replays = data.get("replays") if isinstance(data, dict) else data
    if not isinstance(replays, list):
        return []
    replays = [r for r in replays if isinstance(r, dict)
               and isinstance(r.get("steps"), list)]
    replays.sort(key=lambda r: _int(r.get("seq")), reverse=True)
    return replays


def _parse_replay_file(path):
    """回傳 (replays, ok)；ok=False 表示缺檔/損壞/截斷。

    utf-8-sig 容忍 Windows 編輯器加的 BOM（純 utf-8 不受
    影響）；深巢狀 JSON 的 RecursionError 亦視為損壞。
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        return [], False
    return _valid_replays(data), True


def _salvage_replays(path) -> list:
    """截斷檔搶救：掃出仍完整的回放物件（不補假資料）。

    只收具 steps list 且帶 id/player_names/meta 的 dict，
    並丟棄被更大物件包住的內層 dict；檔案過大不掃。
    """
    try:
        if os.path.getsize(path) > 32 * 1024 * 1024:
            return []
        with open(path, encoding="utf-8-sig",
                  errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    decoder = json.JSONDecoder()
    found = []  # (start, end, replay)
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except (ValueError, RecursionError):
            pos = text.find("{", pos + 1)
            continue
        if (isinstance(obj, dict)
                and isinstance(obj.get("steps"), list)
                and any(k in obj for k in
                        ("id", "player_names", "meta"))):
            found.append((pos, end, obj))
            pos = text.find("{", end)
        else:
            pos = text.find("{", pos + 1)
    kept = [r for s, e, r in found
            if not any(s2 <= s and e <= e2 and (s2, e2) != (s, e)
                       for s2, e2, _ in found)]
    kept.sort(key=lambda r: _int(r.get("seq")), reverse=True)
    return kept


def load_replays(base_dir=None) -> list:
    """讀回放清單（新到舊）；不存在/損壞回 [] 不假裝有回放。

    主檔損壞/截斷時依序退回：完整寫完但未 replace 的
    .tmp、主檔內仍完整的回放物件搶救；合法空清單不
    復活舊 .tmp。
    """
    path = replay_path(base_dir)
    replays, ok = _parse_replay_file(path)
    if ok:
        return replays
    tmp_replays, tmp_ok = _parse_replay_file(path + ".tmp")
    if tmp_ok and tmp_replays:
        return tmp_replays
    return _salvage_replays(path)


def _preserve_corrupt_replay_file(path):
    """覆寫前保全損壞原檔（改名 .corrupt-時間戳，不刪除）。

    合法檔/空檔不保全；保全失敗不阻擋保存（回 None）。
    """
    try:
        if os.path.getsize(path) == 0:
            return None
        with open(path, encoding="utf-8-sig") as f:
            text = f.read()
        if not text.strip():
            return None
        json.loads(text)
        return None  # 合法 JSON，正常覆寫
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError):
        pass
    stamp = time.strftime("%Y%m%d%H%M%S")
    backup = f"{path}.corrupt-{stamp}"
    suffix = 2
    while os.path.exists(backup):
        backup = f"{path}.corrupt-{stamp}-{suffix}"
        suffix += 1
    try:
        os.replace(path, backup)
    except OSError:
        return None
    return backup


def save_replays(replays, base_dir=None,
                 limit=REPLAY_STORE_LIMIT) -> str:
    path = replay_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kept = list(replays or [])[:max(0, int(limit))]
    # 損壞原檔先改名保全，避免 append 把可搶救資料覆寫銷毀
    _preserve_corrupt_replay_file(path)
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
    board = _dict_items(board)
    if not board:
        return "（空場）"
    parts = []
    for follower in board:
        text = (f"{follower.get('name')} "
                f"{follower.get('atk')}/{follower.get('hp')}")
        keywords = _str_list(follower.get("keywords"))
        if keywords:
            text += "（" + "、".join(keywords) + "）"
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
    hand = _dict_items(hand)
    if not hand:
        return "（無手牌）"
    parts = []
    for c in hand:
        # 線L254：文字版手牌標類型；從者標體值，法術/護符
        # 只標類型（護符另標倒數），不顯示佔位體值。
        type_id = _card_type_id(c)
        text = f"{enhance_cost_label(c)}{c.get('name')}"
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


def extra_pp_label(info, player, turn) -> str:
    """後攻 +PP（BPP）標示：可用/已用+剩餘段數。

    BPP 共兩段（自己回合 T<=5 一段、T>=6 一段，sim
    extra_pp_used[0/1]）；先攻或舊快照無資料回空字串
    不誤標不捏造。"""
    if player != 1:
        return ""
    used = _as_dict(info).get("extra_pp_used")
    if not isinstance(used, (list, tuple)) or len(used) < 2:
        return ""
    used = [bool(used[0]), bool(used[1])]
    remaining = used.count(False)
    current = 0 if _int(turn, 1) <= 5 else 1
    if not used[current]:
        return f"+PP可用（剩{remaining}）"
    if remaining:
        return f"+PP已用（後段剩{remaining}）"
    return "+PP已用"


def _snapshot_lines(replay, snapshot) -> list:
    names = _player_names(replay)
    snapshot = _as_dict(snapshot)
    lines = []
    for player, info in enumerate(
            _dict_items(snapshot.get('players'))[:2]):
        name = names[player] if player < len(names) else f"玩家{player + 1}"
        active = "【行動中】" if snapshot.get("active") == player else ""
        _epp = extra_pp_label(info, player,
                              snapshot.get("turn", 1))
        lines.append(
            f"{name}{active}：血量 {info.get('hp')}，"
            f"PP {info.get('cur_pp')}/{info.get('max_pp')}"
            f"{' ' + _epp if _epp else ''}，"
            f"EP {info.get('ep')} / SEP {info.get('sep')}，"
            f"牌庫 {info.get('deck_count')} 張，"
            f"墓地 {info.get('graveyard')}")
        lines.append(
            f"  手牌（{info.get('hand_count')} 張）："
            f"{_format_hand(info.get('hand') or [])}")
        lines.append(
            f"  場面：{_format_board(info.get('board') or [])}")
        # Step112 A：護符／紋章（舊快照無此鍵時不顯示，不補假資料）
        amulets = _dict_items(info.get("amulets"))
        if amulets:
            # 線B254：證據護符標剩餘證據數；舊快照無 evidence
            # 欄位時以玩家計數回退（僅一張具名證據護符時，
            # 多張不把總數重複標在每張上）
            _ev_names = [a for a in amulets
                         if str(a.get("name") or "")
                         in _EVIDENCE_AMULET_NAMES]
            lines.append(
                "  護符：" + "、".join(
                    f"{a.get('name') or '護符'}"
                    f"{_amulet_suffix(a, info if len(_ev_names) == 1 else None)}"
                    for a in amulets))
        emblems = _dict_items(info.get("emblems"))
        # 線JZ255：信仰與紋章分列，信仰不掛紋章標籤
        _faiths = [e for e in emblems if is_faith_entity(e)]
        _embs = [e for e in emblems if not is_faith_entity(e)]
        if _faiths:
            lines.append(
                "  " + "、".join(
                    faith_display_name(
                        e.get("name"),
                        e.get("faith_value")
                        if e.get("faith_value") is not None
                        else info.get("faith"))
                    for e in _faiths))
        if _embs:
            lines.append(
                "  紋章：" + "、".join(
                    f"{emblem_bare_name(e.get('name')) or '紋章'}"
                    f"{'（倒數 ' + str(e.get('countdown')) + '）' if e.get('countdown') is not None else ''}"
                    for e in _embs))
        counters = []
        for key, label in (("evidence", "證據"), ("rally", "連携"),
                           ("fusion", "融合"), ("combo", "連擊"),
                           ("earth_sigils", "土印")):
            if info.get(key):
                counters.append(f"{label} {info[key]}")
        if info.get("leader_barrier"):
            counters.append("屏障")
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
    old_items = _dict_items(old_items)
    new_items = _dict_items(new_items)

    def key(item):
        name = str(_as_dict(item).get("name") or label)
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


# 線BR255：計數器變化欄位（PP/上限/EP/SEP/墓地與各計數器）。
# 快照本就全有這些欄位，但變化行與動畫影格原只顯示血量/PP，
# 進化扣 EP、超進化扣 SEP、BPP 漲 PP 上限、破壞進墓地、
# 證據/連携等增減在回放上完全看不出變化。
_COUNTER_FIELDS = (
    ("cur_pp", "PP"), ("max_pp", "PP上限"),
    ("ep", "EP"), ("sep", "SEP"), ("graveyard", "墓地"),
    ("evidence", "證據"), ("rally", "連携"), ("fusion", "融合"),
    ("combo", "連擊"), ("earth_sigils", "土印"))


def counter_deltas(before, after) -> list:
    """雙方計數器變化 [{player,key,label,old,new,delta,text}]。

    舊快照缺欄位時跳過該欄（不捏造 None→0 的假變化）。
    """
    deltas = []
    before_players = _snapshot_players(before)
    after_players = _snapshot_players(after)
    for player in (0, 1):
        old = before_players[player]
        new = after_players[player]
        for key, label in _COUNTER_FIELDS:
            if key not in old or key not in new:
                continue
            old_v, new_v = _int(old.get(key)), _int(new.get(key))
            if new_v != old_v:
                deltas.append({
                    "player": player, "key": key, "label": label,
                    "old": old_v, "new": new_v,
                    "delta": new_v - old_v,
                    "text": f"{label} {old_v}→{new_v}"})
    return deltas


def _delta_lines(replay, before, after) -> list:
    if not before or not after:
        return []
    names = _player_names(replay)
    changes = []
    before_players = _snapshot_players(before)
    after_players = _snapshot_players(after)
    for player in (0, 1):
        old, new = before_players[player], after_players[player]
        name = names[player] if player < len(names) else f"玩家{player + 1}"
        for key, label in (("hp", "血量"), ("cur_pp", "PP"),
                           ("max_pp", "PP上限"), ("ep", "EP"),
                           ("sep", "SEP"), ("hand_count", "手牌"),
                           ("deck_count", "牌庫"),
                           ("graveyard", "墓地"),
                           ("evidence", "證據"), ("rally", "連携"),
                           ("fusion", "融合"), ("combo", "連擊"),
                           ("earth_sigils", "土印")):
            if key in old and key in new \
                    and old.get(key) != new.get(key):
                changes.append(
                    f"{name}{label} {old.get(key)}→{new.get(key)}")
        if player == 1:
            _ou, _nu = old.get("extra_pp_used"), new.get(
                "extra_pp_used")
            if isinstance(_ou, (list, tuple)) and isinstance(
                    _nu, (list, tuple)) and list(_ou) != list(_nu):
                changes.append(f"{name}+PP已用")
        old_board = len(_as_list(old.get("board")))
        new_board = len(_as_list(new.get("board")))
        if old_board != new_board:
            changes.append(f"{name}場面 {old_board}→{new_board} 隻")
        # 線H254：護符／紋章進場消失與倒數（此前變化行全缺）；
        # 證據數變化已由上方線BR255欄位表列出，不重複追加
        for text in _entity_delta_texts(
                old.get("amulets"), new.get("amulets"), "護符"):
            changes.append(f"{name}{text}")
        for text in _entity_delta_texts(
                old.get("emblems"), new.get("emblems"), "紋章",
                bare_name=True):
            changes.append(f"{name}{text}")
        # 線AW254：主戰者屏障獲得/消耗變化行
        if bool(old.get("leader_barrier")) != bool(
                new.get("leader_barrier")):
            changes.append(
                f"{name}屏障{'獲得' if new.get('leader_barrier') else '消耗'}")
    return ["變化：" + "；".join(changes)] if changes else []


def _mulligan_lines(replay, snapshot) -> list:
    names = _player_names(replay)
    lines = ["開局換牌（雙方各抽 4 張留換）："]
    for player, info in enumerate(
            _dict_items(_as_dict(snapshot).get("players"))[:2]):
        name = names[player]
        detail = _as_dict(info.get("mulligan"))
        if not detail:
            lines.append(f"  {name}：尚無換牌明細（舊回放）")
            continue
        order = "先攻" if player == 0 else "後攻"
        lines.append(
            f"  {name}（{order}）起手4張："
            f"{'、'.join(_str_list(detail.get('initial'))) or '無'}")
        lines.append(
            f"    ✓保留：{'、'.join(_str_list(detail.get('kept'))) or '無'}")
        lines.append(
            f"    ✗換掉：{'、'.join(_str_list(detail.get('replaced'))) or '無'}"
            f"　＋換入："
            f"{'、'.join(_str_list(detail.get('replacements'))) or '無'}")
    return lines


def format_replay_step(replay, index=-1) -> str:
    """回放第 index 步顯示（-1=開局，0..n-1=動作後狀態）。"""
    replay = _as_dict(replay)
    steps = _steps(replay)
    index = max(-1, min(_int(index, -1), len(steps) - 1))
    lines = [format_replay_label(replay)]
    meta = _as_dict(replay.get("meta"))
    if meta.get("featured_reason"):
        lines.append(f"精選原因：{meta['featured_reason']}")
    if index < 0:
        snapshot = _as_dict(replay.get("initial"))
        lines.append(f"開局（共 {len(steps)} 步，按下一步開始回放）")
        lines.append(f"回合 {snapshot.get('turn', 1)}")
        lines.extend(_mulligan_lines(replay, snapshot))
        lines.extend(_snapshot_lines(replay, snapshot))
        return "\n".join(lines)
    step = steps[index]
    snapshot = _as_dict(step.get("snapshot"))
    before = (_as_dict(replay.get("initial")) if index == 0
              else _as_dict(steps[index - 1].get("snapshot")))
    lines.append(f"第 {index + 1}/{len(steps)} 步・"
                 f"回合 {step.get('turn')}")
    actor = _int(step.get("actor"))
    actor_name = (step.get("actor_name")
                  or (_player_names(replay)[actor]
                      if actor in (0, 1) else "玩家"))
    lines.append(f"{actor_name}："
                 f"{step.get('label') or '（舊回放無動作標籤）'}")
    for entry in _dict_items(step.get("entered")):
        lines.append(f"入場：{entry.get('name')}"
                     f"（{entry.get('via') or '進場'}）")
    for entry in _dict_items(step.get("vanished")):
        lines.append(f"滿場消失：{entry.get('name')}"
                     f"（{entry.get('via') or '召喚'}，後入場）")
    lines.extend(_delta_lines(replay, before, snapshot))
    lines.extend(_snapshot_lines(replay, snapshot))
    if index == len(steps) - 1:
        winner = replay.get("winner_name") or "和局"
        lines.append(f"對局結束：勝者 {winner}"
                     f"（{replay.get('turns')} 回合）")
    return "\n".join(lines)


def format_replay_step_compact(replay, index=-1) -> str:
    """彈窗底部訊息精簡版（線KT255）。

    戰場已顯示標題/回合/步數/動作/變化，完整版再疊標題+
    精選原因+步數+動作+入場+變化+快照共 8 行以上，固定高
    訊息框第 5 行起被裁一半（Nai 截圖）。精簡版只留精選
    原因/動作/入場/消失/變化/結束，約 4-5 行完整顯示。"""
    replay = _as_dict(replay)
    steps = _steps(replay)
    index = max(-1, min(_int(index, -1), len(steps) - 1))
    lines = []
    meta = _as_dict(replay.get("meta"))
    if meta.get("featured_reason"):
        lines.append(f"精選原因：{meta['featured_reason']}")
    if index < 0:
        lines.append(f"開局（共 {len(steps)} 步，按下一步開始回放）")
        return "\n".join(lines)
    step = steps[index]
    snapshot = _as_dict(step.get("snapshot"))
    before = (_as_dict(replay.get("initial")) if index == 0
              else _as_dict(steps[index - 1].get("snapshot")))
    actor = _int(step.get("actor"))
    actor_name = (step.get("actor_name")
                  or (_player_names(replay)[actor]
                      if actor in (0, 1) else "玩家"))
    lines.append(f"{actor_name}："
                 f"{step.get('label') or '（舊回放無動作標籤）'}")
    for entry in _dict_items(step.get("entered")):
        lines.append(f"入場：{entry.get('name')}"
                     f"（{entry.get('via') or '進場'}）")
    for entry in _dict_items(step.get("vanished")):
        lines.append(f"滿場消失：{entry.get('name')}"
                     f"（{entry.get('via') or '召喚'}，後入場）")
    lines.extend(_delta_lines(replay, before, snapshot))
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
    names = _player_names(replay)
    snapshot = _as_dict(snapshot)
    info = _snapshot_players(snapshot)[player]
    active = snapshot.get("active") == player
    cur_pp, max_pp = _int(info.get("cur_pp")), _int(info.get("max_pp"))
    hand = []
    for card in _dict_items(info.get("hand")):
        cost = printed_cost(card)
        eff_cost = effective_cost(card)
        type_id = _card_type_id(card)
        hand.append({
            "name": str(card.get("name") or "未知卡"),
            "short_name": _truncate(card.get("name") or "未知卡", 9),
            "cost": cost,
            "original_cost": cost,
            "effective_cost": eff_cost,
            "alt_form": alt_form_info(card),
            "cost_label": cost_label(card),
            "enhance_tiers": enhance_tiers(card),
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
            # 行動中且費用付得起才亮框（線LC255：以有效費
            # 判定，降費卡不再誤判打不出；結晶/激奏替代費
            # 付得起亦可打出）
            "playable": bool(active and (
                eff_cost <= cur_pp
                or (alt_form_info(card) is not None
                    and alt_form_info(card)["cost"] <= cur_pp))),
        })
    board = []
    for follower in _dict_items(info.get("board")):
        hp, max_hp = _int(follower.get("hp")), _int(
            follower.get("max_hp"))
        board.append({
            "name": str(follower.get("name") or "從者"),
            "short_name": _truncate(follower.get("name") or "從者", 11),
            "atk": _int(follower.get("atk")), "hp": hp,
            "max_hp": max_hp,
            "damaged": bool(max_hp and hp < max_hp),
            "keywords": _str_list(follower.get("keywords")),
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
    if info.get("leader_barrier"):
        counters.append("屏障")
    a_is_first = bool(_as_dict(replay).get("a_is_first", True))
    is_first = (player == 0) == a_is_first
    # Step112 A：護符／紋章（舊快照無此鍵時為空列）
    # 線B254：evidence 傳遞至 view；舊快照無欄位時具名證據
    # 護符以玩家 evidence 計數回退（僅一張時，避免重複標總數）
    _raw_amulets = _dict_items(info.get("amulets"))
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
    emblems = []
    for e in _dict_items(info.get("emblems")):
        if is_faith_entity(e):
            _fv = (e.get("faith_value")
                   if e.get("faith_value") is not None
                   else info.get("faith"))
            emblems.append({
                "name": faith_display_name(e.get("name"), _fv),
                # 線KA255：短名先截裸名再組標籤，禁止截斷完整
                # 顯示名（會切掉「信仰值」尾巴，UI 再補一次
                # 造成「（信仰…（信仰值」重複）。短名上限18字。
                "short_name": (
                    "信仰：" + _truncate(faith_bare_name(
                        e.get("name")) or "信仰", 10)
                    + (f"（值{_int(_fv)}）"
                       if _fv is not None else "")),
                "is_faith": True,
                "faith_value": (_int(_fv)
                                if _fv is not None else None),
                "countdown": None})
        else:
            emblems.append({
                "name": emblem_display_name(e.get("name")),
                "short_name": _truncate(
                    emblem_bare_name(e.get("name")) or "紋章", 11),
                "is_faith": False,
                "countdown": (e.get("countdown")
                              if e.get("countdown") is not None
                              else None)})
    return {
        "index": player,
        "name": (names[player] if player < len(names)
                 else f"玩家{player + 1}"),
        "order_label": "先攻" if is_first else "後攻",
        "active": bool(active),
        "hp": _int(info.get("hp"), 20),
        "cur_pp": cur_pp, "max_pp": max_pp,
        "pp_pips": _pips(cur_pp, max_pp),
        "extra_pp_used": info.get("extra_pp_used"),
        "extra_pp_label": extra_pp_label(
            info, player, snapshot.get("turn", 1)),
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
        "leader_barrier": bool(info.get("leader_barrier")),
    }


def replay_board_view(replay, index=-1) -> dict:
    """回放第 index 步的遊戲版面 view model（-1=開局）。

    只保留重要訊息：回合/動作/變化、雙方主戰者血量與
    PP/EP/SEP、場上從者卡片（攻防/關鍵字/可攻擊）、
    手牌列（費用/卡名/可打出亮框）。top=玩家2（對手
    視角在上）、bottom=玩家1（我方在下），仿真實遊戲
    畫面配置；結局步附勝者。無回放回 {"empty": True}。
    """
    replay = _as_dict(replay)
    steps = _steps(replay)
    if not _as_dict(replay.get("initial")) and not steps:
        return {"empty": True}
    index = max(-1, min(_int(index, -1), len(steps) - 1))
    if index < 0:
        snapshot = _as_dict(replay.get("initial"))
        action_text = "開局換牌（雙方各抽 4 張留換）"
        delta_text = "\n".join(
            line.strip() for line in
            _mulligan_lines(replay, snapshot)[1:])
    else:
        step = steps[index]
        snapshot = _as_dict(step.get("snapshot"))
        actor = _int(step.get("actor"))
        actor_name = (step.get("actor_name")
                      or (_player_names(replay)[actor]
                          if actor in (0, 1) else "玩家"))
        action_text = (f"{actor_name}："
                       f"{step.get('label') or '（舊回放無動作標籤）'}")
        before = (_as_dict(replay.get("initial")) if index == 0
                  else _as_dict(steps[index - 1].get("snapshot")))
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

ANIMATION_FRAME_MS = 900       # 線MD255 高亮影格停留（原450太快）
ANIMATION_AUTOPLAY_MS = 1600   # 自動播放每步間隔下限（1x）
# 線MD255：關鍵動作長動畫（查bug用，倍速可調）
ANIMATION_PHASE_MS = {
    "highlight": 1000, "change": 1000, "draw": 1100,
    "cost": 1100, "destroy": 1300, "impact": 1100,
    "settle": 0,
}
ANIMATION_KIND_MS = {
    "attack": 1200, "play": 1000, "evolve": 1200,
    "super_evolve": 1400, "engage": 1000, "fusion": 1200,
    "extra_pp": 800,
}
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


def animation_total_ms(frames, speed=1.0) -> int:
    """一整步動畫總時長（倍速縮放後），供自動播放間隔取
    max(下限, 總時長+停頓)，長動畫不被下一步截斷。"""
    return sum(scaled_animation_ms(
        (f or {}).get("duration_ms"), speed)
        for f in frames or [])


def _frame_duration(phase, kind=""):
    base = ANIMATION_PHASE_MS.get(phase, ANIMATION_FRAME_MS)
    if phase == "highlight":
        return max(base, ANIMATION_KIND_MS.get(kind, 0))
    return base


# 線BI255 回放控制列：快捷鍵/倍速步進/按鈕狀態純函式，
# UI 只做鍵名轉譯與套用，固定版面下行為可單測。
REPLAY_SHORTCUTS = {
    "left": "prev", "right": "next", "space": "toggle",
    "home": "start", "end": "end",
    "pageup": "rewind10", "pagedown": "ffwd10",
    "plus": "speed_up", "equal": "speed_up",
    "minus": "speed_down",
}
# 焦點在這些元件時鍵盤歸元件原生行為（文字編輯/下拉選倍速/
# 滑桿拖曳跳步/明細捲動），快捷鍵不得劫持。
REPLAY_SHORTCUT_BLOCKED_FOCUS = frozenset(
    ("text", "combo", "slider"))
# 控制列固定寬度保留：播放/暫停文字與步數標籤長度變化時
# 整列不跳動（配合固定比例戰場）。
REPLAY_PLAY_BTN_MIN_WIDTH = 104
REPLAY_POSITION_MIN_WIDTH = 118


def replay_shortcut_action(key, focus_kind=None):
    """鍵名→回放動作；焦點在輸入/下拉/滑桿時回 None。"""
    if focus_kind in REPLAY_SHORTCUT_BLOCKED_FOCUS:
        return None
    return REPLAY_SHORTCUTS.get(str(key or "").strip().lower())


def next_replay_speed(speed, delta) -> float:
    """倍速上下一檔，兩端夾住不循環（按住 + 不會跳回 0.5x）。"""
    speeds = list(REPLAY_SPEEDS)
    cur = normalize_replay_speed(speed)
    step = 1 if int(delta or 0) > 0 else -1 if int(delta or 0) < 0 else 0
    return speeds[max(0, min(speeds.index(cur) + step,
                             len(speeds) - 1))]


def replay_control_state(index, total) -> dict:
    """步進按鈕啟用狀態與位置文字（開局 index=-1）。"""
    total = max(0, int(total or 0))
    index = max(-1, min(int(index), total - 1)) if total else -1
    return {
        "prev_enabled": index > -1,
        "next_enabled": total > 0 and index < total - 1,
        "play_enabled": total > 0,
        "position_text": ("尚無回放" if not total else
                          "開局" if index < 0 else
                          f"第 {index + 1}/{total} 步"),
    }


def _hp_deltas(before, after) -> list:
    """雙方主戰者血量變化 [{player, delta, text}]（無變化省略）。"""
    deltas = []
    before_players = _snapshot_players(before)
    after_players = _snapshot_players(after)
    for player in (0, 1):
        if "hp" not in before_players[player] \
                or "hp" not in after_players[player]:
            continue  # 舊快照缺血量不捏造變化
        old = _int(before_players[player].get("hp"))
        new = _int(after_players[player].get("hp"))
        if new != old:
            delta = new - old
            deltas.append({
                "player": player, "delta": delta,
                "kind": "damage" if delta < 0 else "heal",
                "text": f"{'▼' if delta < 0 else '▲'}{delta:+d}"})
    return deltas


def _action_highlight(step, before=None) -> dict:
    """由動作編碼推導高亮來源/目標（位置以動作前場面為準）。

    回傳 {kind, actor, source, target}；source/target 為
    {zone: hand|board|amulet|leader, player, index} 或 None。
    線BP255：策動 160-164（合併實體序：從者在前、護符在
    後，before 快照可分區）／融合 165-245（手牌融合卡←
    素材）／保留 159 原全落入 end_turn 誤標，現正確分流；
    契約外動作標 unknown 不捏造結束回合。
    """
    step = _as_dict(step)
    action = _int(step.get("action"), END_TURN_ACTION)
    actor = _int(step.get("actor"))
    if actor not in (0, 1):
        actor = 0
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
    if 160 <= action <= 164:  # 策動（合併實體序）
        idx = action - 160
        board_len = None
        if _as_dict(before):
            board_len = len(_dict_items(
                _snapshot_players(before)[actor].get("board")))
        if board_len is not None and idx >= board_len:
            return {"kind": "engage", "actor": actor,
                    "source": zone("amulet", actor,
                                   idx - board_len),
                    "target": None}
        return {"kind": "engage", "actor": actor,
                "source": zone("board", actor, idx),
                "target": None}
    if 165 <= action <= 245:  # 融合 165+融合卡*9+素材
        rel = action - 165
        return {"kind": "fusion", "actor": actor,
                "source": zone("hand", actor, rel // 9),
                "target": zone("hand", actor, rel % 9)}
    if action in (157, 158, 159):
        kind = {157: "extra_pp", 158: "end_turn",
                159: "reserved"}[action]
        return {"kind": kind, "actor": actor,
                "source": zone("leader", actor), "target": None}
    return {"kind": "unknown", "actor": actor,
            "source": None, "target": None}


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


def _paired_same_name(before_items, after_items):
    """同名第 k 個配第 k 個（回 [(before索引, after索引,
    old, new)]，配對數=min(前後同名數)）。

    線BP255：changed 原以 zip 位置配對，左側從者/護符離場
    位移後同名實體錯位、變化整筆遺失；改同名序配對。
    """
    queues = {}
    for index, item in enumerate(before_items or []):
        queues.setdefault(item.get("name"), []).append(index)
    pairs = []
    for index, item in enumerate(after_items or []):
        queue = queues.get(item.get("name")) or []
        if queue:
            old_index = queue.pop(0)
            pairs.append((old_index, index,
                          before_items[old_index], item))
    return pairs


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

    before_players = _snapshot_players(before)
    after_players = _snapshot_players(after)
    for player in (0, 1):
        b, a = before_players[player], after_players[player]
        # 從者：同名多重集合比對新進場/離場
        b_board = _dict_items(b.get("board"))
        a_board = _dict_items(a.get("board"))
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
        for _oi, index, old, new in _paired_same_name(
                b_board, a_board):
            if (_int(old.get("atk")), _int(old.get("hp")),
                    _int(old.get("max_hp")),
                    _str_list(old.get("keywords"))) != (
                    _int(new.get("atk")), _int(new.get("hp")),
                    _int(new.get("max_hp")),
                    _str_list(new.get("keywords"))):
                text = (f"{new.get('name')} "
                        f"{_int(old.get('atk'))}/{_int(old.get('hp'))}"
                        f"→{_int(new.get('atk'))}/"
                        f"{_int(new.get('hp'))}")
                _kw_old = _str_list(old.get("keywords"))
                _kw_new = _str_list(new.get("keywords"))
                if _kw_old != _kw_new:
                    text += (f"（{'、'.join(_kw_old) or '無關鍵字'}"
                             f"→{'、'.join(_kw_new) or '無關鍵字'}）")
                changes.append({
                    "player": player, "zone": "board",
                    "index": index, "kind": "changed",
                    "name": new.get("name"), "text": text})
        # 護符
        b_am = _dict_items(b.get("amulets"))
        a_am = _dict_items(a.get("amulets"))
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
        # 線H254/BP255：倒數以同名出現序配對
        # （進場/消失位移時 zip 會誤報或漏報）
        for _oi, index, old, new in _paired_same_name(b_am, a_am):
            if old.get("countdown") != new.get("countdown"):
                changes.append({
                    "player": player, "zone": "amulet",
                    "index": index, "kind": "changed",
                    "name": new.get("name"),
                    "text": f"{new.get('name')} 倒數 "
                            f"{old.get('countdown')}→"
                            f"{new.get('countdown')}"})
        # 線H254：紋章進場/消失/倒數（此前動畫變化全缺，
        # 紋章增減在回放橫幅無任何提示）
        b_em = _dict_items(b.get("emblems"))
        a_em = _dict_items(a.get("emblems"))
        for index, em in _multiset_added(
                b_em, a_em,
                lambda x: _bare_emblem_name(x.get("name"))):
            changes.append({
                "player": player, "zone": "emblem", "index": index,
                "kind": "entered",
                "name": _bare_emblem_name(em.get("name")),
                "text": (faith_display_name(
                            em.get("name"), em.get("faith_value"))
                         if is_faith_entity(em) else
                         "紋章進場："
                         f"{_bare_emblem_name(em.get('name'))}")})
        for index, em in _multiset_added(
                a_em, b_em,
                lambda x: _bare_emblem_name(x.get("name"))):
            changes.append({
                "player": player, "zone": "emblem", "index": index,
                "kind": "left",
                "name": _bare_emblem_name(em.get("name")),
                "text": (faith_display_name(
                            em.get("name"), em.get("faith_value"))
                         if is_faith_entity(em) else
                         "紋章消失："
                         f"{_bare_emblem_name(em.get('name'))}")})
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
            if not is_faith_entity(new) and \
                    _order < len(_olds) and \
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
        # 線BP255：手牌費用變化（減費/增費）原以 (name,cost)
        # 多重集合比對，誤報「手牌消失＋加入手牌」兩筆。先以
        # (name,cost) 精確配對，剩餘同名配對視為費用變化，
        # 並自離開/新增清單剔除（打出者不參與配對）。
        b_hand = _dict_items(b.get("hand"))
        a_hand = _dict_items(a.get("hand"))
        _played_idx = (played[1] if played is not None
                       and played[0] == player else None)
        _exact = {}
        for _i, _c in enumerate(a_hand):
            _exact.setdefault(
                (_c.get("name"), effective_cost(_c)),
                []).append(_i)
        _b_rest, _a_used = [], set()
        for _i, _c in enumerate(b_hand):
            _q = _exact.get((_c.get("name"),
                             effective_cost(_c))) or []
            if _i != _played_idx and _q:
                _a_used.add(_q.pop(0))
            else:
                _b_rest.append(_i)
        _a_rest = [_i for _i in range(len(a_hand))
                   if _i not in _a_used]
        _a_by_name = {}
        for _i in _a_rest:
            _a_by_name.setdefault(
                a_hand[_i].get("name"), []).append(_i)
        _cost_changed_b, _cost_changed_a = set(), set()
        for _i in _b_rest:
            if _i == _played_idx:
                continue
            _q = _a_by_name.get(b_hand[_i].get("name")) or []
            if _q:
                _j = _q.pop(0)
                _cost_changed_b.add(_i)
                _cost_changed_a.add(_j)
                changes.append({
                    "player": player, "zone": "hand",
                    "index": _j, "kind": "cost_changed",
                    "name": a_hand[_j].get("name"),
                    "text": f"費用變化：{a_hand[_j].get('name')} "
                            f"{effective_cost(b_hand[_i])}費→"
                            f"{effective_cost(a_hand[_j])}費"})
        _b_hand_eff = [c for _i, c in enumerate(b_hand)
                       if _i not in _cost_changed_b]
        _a_hand_eff = [c for _i, c in enumerate(a_hand)
                       if _i not in _cost_changed_a]
        _b_orig = [_i for _i in range(len(b_hand))
                   if _i not in _cost_changed_b]
        _a_orig = [_i for _i in range(len(a_hand))
                   if _i not in _cost_changed_a]
        # 手牌離開（Step170 區分消失/捨棄/破壞）：打出者
        # （played=(player, before索引)）不計；其餘離開手牌
        # 者依墓地/牌庫變化區分——墓地未增且牌庫未增＝消失
        # （如地害之兔進場使手牌消失，非破壞、非捨棄，不進
        # 墓地）；墓地增加＝捨棄/破壞進墓地；牌庫增加＝洗回。
        left = _multiset_added(
            _a_hand_eff, _b_hand_eff,
            lambda x: (x.get("name"), effective_cost(x)))
        if played is not None and played[0] == player:
            _eff_played = played[1] - sum(
                1 for _i in _cost_changed_b if _i < played[1])
            left = [(i, c) for i, c in left if i != _eff_played]
        left = [(_b_orig[i], c) for i, c in left]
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
            _b_hand_eff, _a_hand_eff,
            lambda x: (x.get("name"), effective_cost(x)))
        added = [(_a_orig[i], c) for i, c in added]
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


def _spot_name(spot, before, names):
    """連接線端點名稱（動作前快照；缺資料明示位置不捏造）。"""
    if not spot:
        return ""
    player = spot.get("player")
    zone = spot.get("zone")
    if zone == "leader":
        return (names[player] if player in (0, 1)
                and player < len(names) else "主戰者")
    players = _snapshot_players(before)
    items = _dict_items(players[player].get(
        {"board": "board", "hand": "hand",
         "amulet": "amulets"}.get(zone, ""))) \
        if player in (0, 1) else []
    idx = spot.get("index")
    if isinstance(idx, int) and 0 <= idx < len(items):
        return str(items[idx].get("name") or zone)
    return {"board": "從者", "hand": "手牌",
            "amulet": "護符"}.get(zone, str(zone or ""))


def _animation_link(highlight, before, names):
    """線MD255 連接線：互攻/打主戰者/指定/融合素材→目標。
    回 {kind, from, to, text} 或 None（無目標不畫線）。"""
    src, tgt = highlight.get("source"), highlight.get("target")
    if not src or not tgt:
        return None
    kind = highlight.get("kind")
    if kind not in ("attack", "play", "fusion"):
        return None
    a = _spot_name(src, before, names)
    b = _spot_name(tgt, before, names)
    arrow = {"attack": "⚔ ━━━━━▶", "play": "指定 ━━━▶",
             "fusion": "融合素材 ━━━▶"}[kind]
    return {"kind": kind, "from": src, "to": tgt,
            "from_name": a, "to_name": b,
            "text": f"{a} {arrow} {b}"}


def animation_frames(replay, index=-1) -> list:
    """回放第 index 步的動畫影格（開局/無回放回 []）。

    影格序列：highlight（行動來源+目標金框，進化/超進化
    紫框+橫幅）→ impact（血量變化紅/綠閃爍+▼/▲ 徽章，
    無血量變化時省略）→ settle（回復一般版面）。
    每格含 duration_ms 供 UI QTimer 排程。
    """
    replay = _as_dict(replay)
    steps = _steps(replay)
    index = _int(index, -1)
    if index < 0 or index >= len(steps):
        return []
    step = steps[index]
    before = (_as_dict(replay.get("initial")) if index == 0
              else _as_dict(steps[index - 1].get("snapshot")))
    after = _as_dict(step.get("snapshot"))
    highlight = _action_highlight(step, before)
    kind = highlight["kind"]
    label = str(step.get("label") or "")
    banner = {"evolve": "✦ 進化 ✦",
              "super_evolve": "✦✦ 超進化 ✦✦",
              "play": "出牌", "engage": "策動",
              "fusion": "融合", "attack": "攻擊",
              "extra_pp": "+PP"}.get(kind, "")
    if "爆能" in label and kind == "play":
        banner = "爆能強化出牌"
    link = _animation_link(highlight, before,
                           _player_names(replay))
    # 線BR255：計數器變化（PP/EP/SEP/墓地等）掛 highlight
    # 影格並併入橫幅，不新增影格、不改既有序列；無變化時
    # 橫幅維持原樣（如進化橫幅不變）。
    cdeltas = counter_deltas(before, after)
    if cdeltas:
        names = _player_names(replay)
        ctext = "；".join(
            f"{names[d['player']] if d['player'] < len(names) else ''}"
            f"{d['text']}" for d in cdeltas)
        banner = f"{banner}（{ctext}）" if banner else ctext
    frames = [{
        "phase": "highlight", "kind": kind,
        "highlight": highlight, "banner": banner,
        "hp_deltas": [], "counter_deltas": cdeltas,
        "changes": [], "drawn": [], "link": link,
        "duration_ms": _frame_duration("highlight", kind),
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
    _entered = [e for e in _as_list(step.get("entered"))
                if isinstance(e, dict)]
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
    for entry in _dict_items(step.get("vanished")):
        board_side.append({
            "player": entry.get("player"), "zone": "board",
            "index": -1, "kind": "overflow_vanished",
            "name": entry.get("name"),
            "text": f"滿場消失：{entry.get('name')}"
                    f"（{entry.get('via') or '召喚'}，後入場）"})
    drawn = [c for c in changes if c["kind"] == "drawn"]
    added = [c for c in changes if c["kind"] == "added"]
    # 線MD255：降費/破壞消失/謝幕獨立長影格，不混在場面變化
    cost_side = [c for c in board_side
                 if c["kind"] == "cost_changed"]
    destroy_side = [c for c in board_side if c["kind"] in (
        "left", "discarded", "banished_hand",
        "shuffled_back", "overflow_vanished")]
    change_side = [c for c in board_side
                   if c not in cost_side
                   and c not in destroy_side]
    for phase, group, prefix in (
            ("change", change_side, "場面變化："),
            ("cost", cost_side, "降費／費用變化："),
            ("destroy", destroy_side,
             "謝幕曲／破壞消失：" if (
                 "謝幕" in label or change_side or drawn
                 or added) else "破壞／消失：")):
        if not group:
            continue
        frames.append({
            "phase": phase, "kind": kind,
            "highlight": highlight,
            "banner": prefix + "、".join(
                c["text"] for c in group[:4]) + (
                f"（另{len(group) - 4}項）"
                if len(group) > 4 else ""),
            "hp_deltas": [], "counter_deltas": [],
            "changes": group, "drawn": [], "link": link,
            "duration_ms": _frame_duration(phase, kind),
        })
    if drawn or added:
        frames.append({
            "phase": "draw", "kind": kind,
            "highlight": highlight,
            "banner": "、".join(c["text"] for c in drawn + added),
            "hp_deltas": [], "counter_deltas": [],
            "changes": drawn + added,
            "drawn": drawn, "link": link,
            "duration_ms": _frame_duration("draw", kind),
        })
    deltas = _hp_deltas(before, after)
    if deltas:
        frames.append({
            "phase": "impact", "kind": kind,
            "highlight": highlight,
            "banner": ("回復：" if any(
                d["kind"] == "heal" for d in deltas)
                else "傷害：") + "、".join(
                d["text"] for d in deltas),
            # 線BP255：impact 變化含滿場消失（原 changes 不含
            # overflow_vanished，與 change 影格不一致）
            "hp_deltas": deltas, "counter_deltas": [],
            "changes": board_side + drawn + added,
            "drawn": drawn, "link": link,
            "duration_ms": _frame_duration("impact", kind),
        })
    frames.append({
        "phase": "settle", "kind": kind,
        "highlight": None, "banner": "", "hp_deltas": [],
        "counter_deltas": [],
        "changes": [], "drawn": [], "link": None,
        "duration_ms": 0,
    })
    return frames
