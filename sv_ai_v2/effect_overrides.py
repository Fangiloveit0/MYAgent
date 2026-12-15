# -*- coding: utf-8 -*-
"""Step79：牌效人工覆寫層。

Nai 指示：規則式 compile 會漏，主流核心卡逐張人工編寫
effects，覆寫自動解析結果。覆寫檔 effect_overrides.json
與程式同目錄（進版控，不放 data/ 生成目錄），compile 時
優先套用：

- 比對鍵：card_ids / names（name、name_ja、card_name 皆可，
  NFKC 正規化後比對）。
- mode="replace"（預設）：人工 effects_v2 整份取代自動解析。
- mode="merge"：頂層欄位覆蓋自動解析（branches 有給才換）。
- 每筆必須有 source（卡面/查證來源），無來源不套用；
  schema 驗證在 compile_effects_llm.validate_override_effects，
  寫錯欄位/列舉值 compile 直接報錯，不靜默套用錯誤牌效。
- 套用後標 manual_override=True、needs_llm=False（除非
  人工明示 needs_llm），稽核報告計人工覆寫張數。

新增覆寫：在 effect_overrides.json 加一筆，照既有三筆
（探鼠/徒姬/實驗體，皆 Nai 截圖卡面查證）格式填寫，
重跑 compile 即生效（不需 --force，batch 會對已編譯卡
補套覆寫）。
"""
import copy
import json
import os
import re
import unicodedata

OVERRIDES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "effect_overrides.json")
META_DECKS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "meta_decks")

_cache = {"mtime": None, "entries": None}


def normalize_name(name) -> str:
    s = unicodedata.normalize("NFKC", str(name or ""))
    return re.sub(r"\s+", "", s).strip()


def load_overrides(path=None) -> list:
    """讀覆寫檔回傳 entries list；檔案不存在回 []。

    格式錯誤（非 list、entry 非 dict、缺 names/card_ids、
    缺 source、缺 effects）拋 ValueError 明示，不靜默略過
    人工牌效。預設路徑以 mtime 快取，改檔自動重讀。
    """
    path = path or OVERRIDES_PATH
    if not os.path.exists(path):
        return []
    mtime = os.path.getmtime(path)
    if path == OVERRIDES_PATH and _cache["mtime"] == mtime \
            and _cache["entries"] is not None:
        return copy.deepcopy(_cache["entries"])
    with open(path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    entries = raw.get("overrides") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError(
            f"effect_overrides 格式錯誤：overrides 須為 list（{path}）")
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"effect_overrides[{i}] 須為 dict")
        if not entry.get("names") and not entry.get("card_ids"):
            raise ValueError(
                f"effect_overrides[{i}] 缺 names/card_ids 比對鍵")
        if not str(entry.get("source") or "").strip():
            raise ValueError(
                f"effect_overrides[{i}] 缺 source（人工牌效須註明"
                "卡面/查證來源，不收無來源覆寫）")
        if not isinstance(entry.get("effects"), dict):
            raise ValueError(f"effect_overrides[{i}] 缺 effects dict")
        if entry.get("mode", "replace") not in ("replace", "merge"):
            raise ValueError(
                f"effect_overrides[{i}] mode 須為 replace/merge")
        # 線C253：可選 identity（具名生成卡身分：type/cost/
        # atk/hp/tribes/class_id）。覆寫 effects 本身不含
        # type/cost，sim 生成具名卡時靠此取得正確身分，
        # 不再落入 1費1/1 從者佔位。寫錯直接報錯不靜默。
        ident = entry.get("identity")
        if ident is not None:
            if not isinstance(ident, dict) or ident.get("type") not in (
                    "follower", "spell", "amulet",
                    "countdown_amulet"):
                raise ValueError(
                    f"effect_overrides[{i}] identity.type 須為 "
                    "follower/spell/amulet/countdown_amulet")
            for _k in ("cost", "atk", "hp", "class_id"):
                _v = ident.get(_k)
                if _v is not None and (
                        not isinstance(_v, int)
                        or isinstance(_v, bool) or _v < 0):
                    raise ValueError(
                        f"effect_overrides[{i}] identity.{_k} "
                        "須為非負整數")
            _tribes = ident.get("tribes")
            if _tribes is not None and (
                    not isinstance(_tribes, list) or any(
                        not isinstance(t, int)
                        or isinstance(t, bool) for t in _tribes)):
                raise ValueError(
                    f"effect_overrides[{i}] identity.tribes "
                    "須為整數 list")
    if path == OVERRIDES_PATH:
        _cache["mtime"] = mtime
        _cache["entries"] = copy.deepcopy(entries)
    return entries


def find_override(card: dict, entries: list):
    """依 card_id / 任一名稱欄位找覆寫 entry，無則 None。"""
    if not entries or not isinstance(card, dict):
        return None
    cid = str(card.get("card_id") or "")
    names = {normalize_name(card.get(k))
             for k in ("name", "name_ja", "card_name")}
    names.discard("")
    for entry in entries:
        if cid and cid in {str(x) for x in entry.get("card_ids") or []}:
            return entry
        entry_names = {normalize_name(n)
                       for n in entry.get("names") or []}
        if names & entry_names:
            return entry
    return None


# 線C253：名稱索引快取（sim 生成具名卡熱路徑用；
# load_overrides 每次 deepcopy 全表約 16ms，不可逐張呼叫）。
_name_index_cache = {"mtime": None, "index": None}


def find_override_by_name(name):
    """依卡名查覆寫 entry（mtime 快取索引），無則 None。

    回傳快取內的 entry 本體（唯讀，呼叫端須 deepcopy 後
    才可改寫）。檔案不存在回 None；格式錯誤照 load_overrides
    拋 ValueError，不靜默吞掉人工牌效錯誤。
    """
    key = normalize_name(name)
    if not key or not os.path.exists(OVERRIDES_PATH):
        return None
    mtime = os.path.getmtime(OVERRIDES_PATH)
    if _name_index_cache["mtime"] != mtime:
        index = {}
        for entry in load_overrides():
            for n in entry.get("names") or []:
                index.setdefault(normalize_name(n), entry)
        _name_index_cache.update(mtime=mtime, index=index)
    return _name_index_cache["index"].get(key)


_DEFAULTS = {
    "target_mode": "none", "keywords": [], "is_earth_sigil": False,
    "is_emblem": False, "branches": [], "untargetable": False,
    "immune_damage": False, "cannot_attack": False,
    "double_attack": False, "cannot_be_attacked": False,
    "cannot_be_destroyed_by_effects": False,
    "must_be_targeted": False, "cannot_evolve": False,
    "evo_keywords": [], "needs_llm": False, "unparsed_segments": [],
}


def apply_override(compiled: dict, entry: dict) -> dict:
    """把人工覆寫套到 compiled（回新 dict，不改輸入）。

    replace：人工 effects 為準，缺欄位補預設；
    merge：人工欄位覆蓋自動解析同名字段。
    兩者皆標 manual_override 與來源；needs_llm 人工未明示
    時為 False（人工編寫即已確認，不再列待補）。
    """
    manual = copy.deepcopy(entry["effects"])
    if entry.get("mode", "replace") == "merge":
        result = copy.deepcopy(compiled or {})
        result.update(manual)
    else:
        result = {**copy.deepcopy(_DEFAULTS), **manual}
    result.setdefault("needs_llm", False)
    if "needs_llm" not in manual:
        result["needs_llm"] = False
        result["unparsed_segments"] = []
    # 人工簡寫補預設：branch/action 缺欄位比照自動解析輸出
    for br in result.get("branches") or []:
        if isinstance(br, dict):
            br.setdefault("condition_type", "none")
            br.setdefault("condition_threshold", 0)
            br.setdefault("condition_metric", "")
            br.setdefault("condition_op", ">=")
            br.setdefault("choose_group", 0)
            for act in br.get("actions") or []:
                if isinstance(act, dict):
                    act.setdefault("value", 0)
                    act.setdefault("secondary_value", 0)
                    act.setdefault("keyword", "")
                    act.setdefault("target", "")
    result["manual_override"] = True
    result["override_source"] = entry["source"]
    return result


def core_card_names(meta_dir=None) -> dict:
    """主流 14 套代表構築的核心卡清單 {卡名: [牌組...]}。

    供覆寫覆蓋率盤點：哪些核心卡已有人工覆寫、哪些仍靠
    自動解析（待逐張補）。只讀代表構築 .txt，不含 variants。
    """
    meta_dir = meta_dir or META_DECKS_DIR
    core = {}
    if not os.path.isdir(meta_dir):
        return core
    for fname in sorted(os.listdir(meta_dir)):
        if not fname.endswith(".txt"):
            continue
        deck = fname[:-4]
        with open(os.path.join(meta_dir, fname),
                  encoding="utf-8-sig") as f:
            for line in f:
                m = re.match(r"(.+?)\s+x\d+\s*$", line.strip())
                if m:
                    core.setdefault(m.group(1).strip(), []).append(deck)
    return core


def override_coverage(entries=None, meta_dir=None, cards=None) -> dict:
    """核心卡人工覆寫覆蓋盤點（純函式）。

    核心卡清單為日文名、覆寫多以中文名登記；有 cards 卡池
    時先以日文名對到卡片再比對覆寫（中日名皆命中），無
    卡池僅同名比對（覆蓋率為下限，報告須註明）。
    """
    entries = load_overrides() if entries is None else entries
    core = core_card_names(meta_dir)
    by_ja = {}
    if cards:
        values = cards.values() if isinstance(cards, dict) else cards
        for card in values:
            if isinstance(card, dict) and card.get("name_ja"):
                by_ja[normalize_name(card["name_ja"])] = card
    covered, missing = [], []
    for name in sorted(core):
        card = by_ja.get(normalize_name(name)) or {
            "name": name, "name_ja": name}
        hit = find_override(card, entries)
        (covered if hit else missing).append(name)
    return {"core_total": len(core), "covered": covered,
            "missing": missing,
            "coverage": len(covered) / len(core) if core else 1.0}
