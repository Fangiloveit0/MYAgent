"""具名衍生物（token）身材對照表（Step26A）。

資料來源原則：不臆測未知身材。
1. 靜態表 TOKEN_STAT_MAP 只收程式內既有語料（effects_inventory/
   corpus.json 與既有測試句式）以明文給出、且全 repo 一致的
   身材；費用語料未給者 cost=None（不臆測）。
2. 動態表 build_token_stat_map(cards) 由實際卡池（Nai 本機
   cards.json，含 is_token 衍生物）建表：同名從者身材唯一才收，
   同名多種身材列 ambiguous 排除，召喚時維持 needs_llm /
   1/1 佔位，不猜。
3. 查不到的具名 token：compile 標 needs_llm，sim 以 1/1 佔位
   （舊行為），並可由 unknown_token_names() 列清單供補表。

已知但刻意不收（語料衝突或非從者）見 AMBIGUOUS_TOKEN_NAMES。
"""
import copy
import re

# name -> {"atk", "hp", "cost"(None=未知), "keywords", "source"}
TOKEN_STAT_MAP = {
    "妖精": {"atk": 1, "hp": 1, "cost": None, "keywords": [],
             "source": "corpus: summon 2x 1/1 fairy"},
    "骷髏": {"atk": 1, "hp": 1, "cost": None, "keywords": [],
             "source": "corpus: summon 1x 1/1 skeleton"},
    "殭屍": {"atk": 2, "hp": 2, "cost": None, "keywords": [],
             "source": "corpus: summon 1x 2/2 zombie (consistent)"},
    # Step71：Nai 截圖卡面（2費2/2突進；本場其他同名進場
    # 5張以上時進場+3/+3）。被召喚亦觸發 self_entered。
    "入神的實驗體": {
        "atk": 2, "hp": 2, "cost": 2, "keywords": ["rush"],
        "source": "card face: Sephie Runecraft token",
        "effects_v2": {
            "target_mode": "none", "keywords": ["rush"],
            "is_earth_sigil": False,
            "branches": [{
                "trigger": "self_entered",
                "condition_type": "threshold",
                "condition_threshold": 5,
                "condition_metric":
                    "my_other_same_name_entered_count",
                "condition_op": ">=",
                "condition_card_name": "入神的實驗體",
                "choose_group": 0,
                "actions": [{
                    "action_type": "buff_self", "value": 3,
                    "secondary_value": 3, "keyword": "",
                    "target": "self"}]}],
            "needs_llm": False, "unparsed_segments": []}},
}

# 語料出現但身材衝突/未知，不收表（動態卡池若唯一可覆蓋）。
AMBIGUOUS_TOKEN_NAMES = {
    "騎士": "語料衝突：3/2、2/2守護、3/2守護並存，無法判定具名"
            "召喚指何者；待 cards.json 卡池唯一身材確認",
    "鋼鐵巨像": "語料僅具名召喚、無身材資訊（合成範例），維持 needs_llm",
    "土之印": "護符而非從者，土印計數另行處理，不入從者身材表",
}

_STRIP_CHARS = "「」《》\"' " + chr(0x3010) + chr(0x3011)


def normalize_token_name(name) -> str:
    """正規化 token 名：去引號括號、空白與尾隨標點。"""
    s = str(name or "").strip().strip(_STRIP_CHARS)
    s = re.sub(r"\s+", "", s)
    return s.strip("。；;，,、")


def lookup_token(name, extra_map=None):
    """查 token 身材；extra_map（卡池動態表）優先於靜態表。

    回傳 dict（atk/hp/cost/keywords/source）或 None（未知，
    呼叫端須標 needs_llm 或維持佔位，不可臆測）。
    """
    key = normalize_token_name(name)
    if not key:
        return None
    if extra_map:
        # Step29（Gemini 審查 Step28 #5）：正規化鍵先 O(1) 直查
        # （build_token_stat_map 產出即正規化鍵，為常態路徑），
        # 未命中才線性掃描未正規化鍵（Step28A 自查的容錯）。
        hit = extra_map.get(key)
        if hit is not None:
            return dict(hit)
        for k, v in extra_map.items():
            if normalize_token_name(k) == key:
                return dict(v)
    hit = TOKEN_STAT_MAP.get(key)
    return dict(hit) if hit else None


def build_token_stat_map(cards):
    """由卡池建具名 token 身材表。

    cards: dict[id, card] 或 iterable[card]。只收 type=follower
    且 atk/hp 可解析者；同名身材（含費用/關鍵字）完全一致才收，
    不一致列入 ambiguous 並排除。回傳 (stat_map, ambiguous)。
    靜態表不在此合併，lookup_token 以 extra 優先、靜態墊底。
    """
    values = cards.values() if isinstance(cards, dict) else (cards or [])
    by_name = {}
    ambiguous = set()
    for card in values:
        if not isinstance(card, dict) or card.get("type") != "follower":
            continue
        name = normalize_token_name(card.get("name"))
        if not name:
            continue
        # Step28A 自查：atk/hp 缺失或 hp<=0/atk<0 的髒資料不收
        # （原版缺欄位以 0 收表，召喚出 0 血 token）；cost 缺失
        # 維持 None 不臆測 0 費（與靜態表原則一致）；keywords
        # 為字串時不拆字元。
        if card.get("atk") is None or card.get("hp") is None:
            continue
        try:
            atk, hp = int(card["atk"]), int(card["hp"])
            cost = (None if card.get("cost") is None
                    else int(card["cost"]))
        except (TypeError, ValueError):
            continue
        if atk < 0 or hp <= 0 or (cost is not None and cost < 0):
            continue
        raw_kw = card.get("keywords") or []
        if isinstance(raw_kw, str):
            raw_kw = [raw_kw]
        effects_v2 = card.get("effects_v2") or {}
        # Step71：卡池 token 的常駐關鍵字可能只在 effects_v2；
        # 召喚模板須一併保留，否則突進/進場效果會遺失。
        kw = tuple(sorted({str(k) for k in raw_kw}
                          | {str(k) for k in
                             effects_v2.get("keywords") or []}))
        entry = {"atk": atk, "hp": hp, "cost": cost,
                 "keywords": list(kw), "source": "card_pool"}
        if effects_v2:
            entry["effects_v2"] = copy.deepcopy(effects_v2)
        prev = by_name.get(name)
        if prev is None:
            by_name[name] = entry
        elif (prev["atk"], prev["hp"], prev["cost"],
              tuple(prev["keywords"]),
              prev.get("effects_v2")) != (
                  atk, hp, cost, kw, entry.get("effects_v2")):
            ambiguous.add(name)
    for name in ambiguous:
        by_name.pop(name, None)
    return by_name, sorted(ambiguous)


def unknown_token_names(names, extra_map=None) -> list:
    """給定 token 名清單，回傳查不到身材者（補表/needs_llm 清單）。"""
    out = []
    for n in names or []:
        key = normalize_token_name(n)
        if key and lookup_token(key, extra_map) is None \
                and key not in out:
            out.append(key)
    return out
