# -*- coding: utf-8 -*-
"""爬蟲卡池資料正確性驗證（Step74D，純函式、只用標準庫）。

輸入可為 cards.json 形狀（{card_id: card} dict）或爬蟲 raw 清單
（list[dict]，欄位別名 id/card_id、name/card_name、hp/life、
class_id/clan/class/raw_class、skill_text/raw_text/skill_disc、
card_image_hash/image_hash 皆容忍，與 module_1_database 的
_extract_wb_card_items / parse_raw_card 產出相容）。

設計原則（不臆測）：
- 無 expected_ids 時明示無法驗證缺漏總數，不假裝卡池完整。
- 未知欄位不報錯；未知 type 編號只警告（module_1 刻意標
  "unknown" 不臆測為從者），不當成錯誤。
- 同名同費用同職業但不同 id 只警告（可能是不同版本/彈），
  不誤報為錯誤；id 重複才是錯誤。
- 最新彈選取以 card_set_id 數值排序自行實作（數字遞增越新、
  非數字排在數字之後），刻意不 import compile_effects_llm
  （避免重模組相依）；與 compile 的 latest_card_set_ids /
  select_compile_scope 一致性由主代理接線時核對。本模組未複刻
  select_compile_scope 的 id 前綴推定與 token 連動編譯範圍，
  只驗證卡包分布、最新 N 彈選取與 rotation 矛盾。
- specific_effect_card_ids 指向本體卡號 +2 的官方特殊效果實體
  （紋章／信仰／結晶形態等，非上場卡）時不計懸空錯誤；非 +2
  或 related_card_ids 的懸空連結仍照常報錯。
  兩階段豁免（Step105-1）：第一階段先掃全池，收集所有
  source+2 的 specific_effect 目標建成已知實體集合；第二階段
  豁免任何指向該集合內 id 的 specific_effect 參照（不論來源
  卡），以涵蓋衍生物跨卡指向本體卡 +2 實體的情形（如 90034330
  天晶的深淵 → 10634122，信仰值實體由 10634120 的 source+2
  參照確立）；目標不在集合內的懸空連結仍報錯。
- related/specific 自指豁免（Step105-3）：官方 CardList API 的
  data.cards meta 會把一張卡列為自己的相關卡，當其效果參照
  自身卡名——獲得自身紋章（如 10412310 綺羅星、10712310 縮小
  憂慮、10713310 擴大惡意，紋章與卡同名）或變身為自身（如
  10461210 利利耶的撩動）。建記錄處（module_1_database
  _extract_wb_card_items / parse_raw_card）只原樣轉存該 meta，
  不會自行加入自身，故不是 bug；自指僅計數供報告匯總，不警告。
  original_card_id 指向自己不在此列（官方資料無此情形，自指
  原卡屬真實資料錯誤，仍警告）。
- 問題清單有儲存上限（見 MAX_* 常數），但計數永遠是精確總數，
  截斷會在結果與報告中明示。
"""
import re
from collections import Counter, defaultdict

# 儲存上限：計數精確，清單截斷並明示（報告顯示上限另計）。
MAX_STORED_ISSUES = 500        # errors / warnings 各自儲存上限
MAX_ISSUES_PER_CARD = 20       # 逐卡問題清單上限
MAX_CARDS_WITH_ISSUES = 500    # per_card_issues 最多幾張卡
MAX_ID_LIST = 200              # 缺卡/多卡/懸空連結等 id 清單上限
MAX_FIELD_ID_LIST = 200        # 每欄位缺漏 card_ids 上限
REPORT_ISSUE_LIMIT = 50        # 報告中每級問題顯示上限

CORE_FIELDS = ("id", "name", "cost", "atk", "hp", "type", "class_id")
# 缺漏逐卡警告的選填欄位（影響組牌池/編譯範圍/辨識）。
WARN_FIELDS = ("card_set_id", "is_token", "deck_enabled_num",
               "card_image_hash")
# 只做統計 + 聚合警告的欄位（逐卡列會淹沒報告；空 skill_text
# 可能是無效果卡，不逐卡報）。
STAT_FIELDS = ("skill_text", "name_ja")
ALL_FIELDS = CORE_FIELDS + WARN_FIELDS + STAT_FIELDS

_FIELD_ALIASES = {
    "id": ("id", "card_id"),
    "name": ("name", "card_name"),
    "cost": ("cost",),
    "atk": ("atk",),
    "hp": ("hp", "life"),
    "type": ("type", "raw_type"),
    "class_id": ("class_id", "clan", "class", "raw_class"),
    "skill_text": ("skill_text", "raw_text", "skill_disc"),
    "card_set_id": ("card_set_id",),
    "is_token": ("is_token",),
    "deck_enabled_num": ("deck_enabled_num",),
    "card_image_hash": ("card_image_hash", "image_hash"),
    "name_ja": ("name_ja",),
}

_VALID_TYPES = ("follower", "spell", "amulet", "unknown")
_WB_TYPE_MAP = {1: "follower", 2: "amulet", 3: "amulet", 4: "spell"}  # Step87 官網實證
_TYPE_ALIASES = {
    "follower": "follower", "spell": "spell", "amulet": "amulet",
    "unknown": "unknown",
    "從者": "follower", "法術": "spell", "護符": "amulet",
}
# 與 module_1_database._SKILL_TAG_RE 相同形狀（含 <br>）。
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_HTML_ENTITY_RE = re.compile(r"&(?:lt|gt|amp|quot|#\d+);")


def _is_missing_value(value):
    return value is None or (isinstance(value, str)
                             and not value.strip())


def _field_value(card, field):
    """回 (present, value)：任一別名存在且非 None 即 present。

    空字串視為 present-but-empty，由呼叫端區分缺漏與空白。
    """
    for key in _FIELD_ALIASES[field]:
        if key in card and card[key] is not None:
            return True, card[key]
    return False, None


def _as_int(value):
    """回 (ok, int_or_None, coerced)：bool 不算數字；整數值
    float 與數字字串可轉但標 coerced。"""
    if isinstance(value, bool):
        return False, None, False
    if isinstance(value, int):
        return True, value, False
    if isinstance(value, float):
        if value.is_integer():
            return True, int(value), True
        return False, None, False
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+",
                                               value.strip()):
        return True, int(value.strip()), True
    return False, None, False


def _normalize_type(value):
    """回 (normalized_or_None, unknown_code_bool)。"""
    if isinstance(value, bool):
        return None, False
    if isinstance(value, (int, float)) or (
            isinstance(value, str) and value.strip().isdigit()):
        ok, num, _ = _as_int(value)
        if not ok:
            return None, False
        if num in _WB_TYPE_MAP:
            return _WB_TYPE_MAP[num], False
        return "unknown", True
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TYPE_ALIASES:
            return _TYPE_ALIASES[lowered], False
        if value.strip() in _TYPE_ALIASES:
            return _TYPE_ALIASES[value.strip()], False
    return None, False


def _set_sort_key(key):
    """card_set_id 排序鍵：數字以數值序、非數字排數字之後。

    與 compile_effects_llm.latest_card_set_ids 的 sort_key 同形
    （reverse=True 時數字新到舊、非數字在後）；一致性由主代理
    核對，本模組不 import 該模組。
    """
    digits = key[1:] if key.startswith("-") else key
    return (1, int(key), "") if digits.isdigit() else (0, 0, key)


def _latest_set_ids(set_ids, limit):
    ordered = sorted(set_ids, key=_set_sort_key, reverse=True)
    if limit is None or limit <= 0:
        return ordered
    return ordered[:limit]


def _normalize_id_list(value):
    """related/specific ids 正規化（同 module_1 的語意）。

    回 (ids, malformed_bool)：非 list/tuple 視為格式異常。
    """
    if value is None:
        return [], False
    if not isinstance(value, (list, tuple)):
        return [], True
    ids = []
    for item in value:
        if isinstance(item, dict):
            cid = item.get("card_id") or item.get("id")
            if cid is not None and str(cid).strip():
                ids.append(str(cid).strip())
        elif item is not None and str(item).strip():
            ids.append(str(item).strip())
    return ids, False


def _is_specific_effect_entity_id(source_id, ref_id):
    """specific_effect 指向官方特殊效果實體（非上場卡）時豁免懸空錯誤。

    官方 CardList API 的 specific_effect_card_ids 指向的不是卡池
    內的卡，而是與本體卡綁定的特殊效果實體（紋章／信仰／結晶形態
    等），其 id 慣例為本體卡號 +2（例如 10622310 威武行軍 →
    10622312 紋章實體、10662110 崇敬的塗抹者 → 10662112 結晶護符
    形態、10962120 奇蹟的月兔妖 → 10962122 結晶護符形態）。這類
    實體不在卡池內是正常現象，不是漏抓。
    僅限 specific_effect_card_ids 欄位、且兩端皆為純數字 id、
    ref == source + 2 時豁免；其他懸空連結（非 +2、或
    related_card_ids 的 +2）仍照常報錯。
    """
    if not source_id or not ref_id:
        return False
    src, ref = str(source_id), str(ref_id)
    if not src.isdigit() or not ref.isdigit():
        return False
    try:
        return int(ref) == int(src) + 2
    except ValueError:
        return False


class _Collector:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.error_count = 0
        self.warning_count = 0
        self.per_card = {}
        self.per_card_counts = Counter()
        self.cards_with_errors = set()
        self.cards_with_warnings = set()

    def add(self, severity, code, message, card_id=None, field=None,
            index=None):
        issue = {"severity": severity, "code": code,
                 "card_id": card_id, "field": field,
                 "index": index, "message": message}
        if severity == "error":
            self.error_count += 1
            if len(self.errors) < MAX_STORED_ISSUES:
                self.errors.append(issue)
        else:
            self.warning_count += 1
            if len(self.warnings) < MAX_STORED_ISSUES:
                self.warnings.append(issue)
        if card_id is not None or index is not None:
            key = str(card_id) if card_id is not None \
                else f"#{index}"
            self.per_card_counts[key] += 1
            if severity == "error":
                self.cards_with_errors.add(key)
            else:
                self.cards_with_warnings.add(key)
            bucket = self.per_card.get(key)
            if bucket is None:
                if len(self.per_card) < MAX_CARDS_WITH_ISSUES:
                    bucket = self.per_card[key] = []
            if bucket is not None \
                    and len(bucket) < MAX_ISSUES_PER_CARD:
                bucket.append(issue)
        return issue


def _iter_entries(cards):
    """回 [(index, dict_key_or_None, card_or_None)]。"""
    if isinstance(cards, dict):
        return [(i, str(k), v) for i, (k, v) in enumerate(cards.items())]
    if isinstance(cards, (list, tuple)):
        return [(i, None, v) for i, v in enumerate(cards)]
    return None



def validate_card_pool(cards, expected_ids=None, latest_packs=6):
    """驗證爬蟲卡池，回結構化結果 dict（純函式，不修改輸入）。

    cards: {id: card} dict 或 list[card]。
    expected_ids: 預期 id 集合（iterable 或 dict）；None 表示
        無對照清單，結果會明示無法驗證缺漏總數。
    latest_packs: 最新幾彈（預設 6）；<=0 或 None 表示全部卡包
        （同 select_compile_scope 的 latest_n<=0 語意）。
    """
    if latest_packs is not None:
        try:
            latest_packs = int(latest_packs)
        except (TypeError, ValueError):
            raise ValueError(
                f"latest_packs 必須是整數，收到 {latest_packs!r}")
    col = _Collector()
    notes = []
    entries = _iter_entries(cards)
    if entries is None:
        col.add("error", "pool_not_collection",
                f"卡池型別異常：{type(cards).__name__}，"
                "預期 dict 或 list")
        entries = []
    total = len(entries)
    if total == 0:
        col.add("error", "pool_empty", "卡池為空（0 張），"
                "爬蟲可能未抓到任何卡")

    field_missing = {f: [] for f in ALL_FIELDS}   # card keys
    field_empty = Counter()
    parsed = []  # 每筆正規化後的驗證用資訊
    id_counter = Counter()
    id_indices = defaultdict(list)

    for index, dict_key, card in entries:
        if not isinstance(card, dict):
            col.add("error", "card_not_dict",
                    f"第 {index} 筆不是 dict（{type(card).__name__}）",
                    index=index)
            parsed.append(None)
            continue
        info = {"index": index, "card": card}
        # --- id（dict key 可作 fallback，但不一致要報）---
        present, raw_id = _field_value(card, "id")
        card_id = None
        if present and not _is_missing_value(raw_id):
            card_id = str(raw_id).strip()
        elif dict_key is not None and dict_key.strip():
            card_id = dict_key.strip()
            present = True
        info["id"] = card_id
        key_for_lists = card_id if card_id else f"#{index}"
        if not card_id:
            field_missing["id"].append(key_for_lists)
            col.add("error", "missing_field", "缺少 id/card_id",
                    index=index, field="id")
        else:
            id_counter[card_id] += 1
            id_indices[card_id].append(index)
            if dict_key is not None and dict_key.strip() != card_id:
                col.add("error", "id_key_mismatch",
                        f"dict key {dict_key!r} 與卡片 id "
                        f"{card_id!r} 不一致",
                        card_id=card_id, field="id", index=index)
        # 別名不一致（id/card_id、name/card_name、hp/life、
        # class 類）警告：爬蟲合併時可能抓錯欄位。
        for field in ("id", "name", "hp", "class_id"):
            values = {str(card[k]).strip()
                      for k in _FIELD_ALIASES[field]
                      if k in card and not _is_missing_value(card[k])}
            if len(values) > 1:
                col.add("warning", "alias_mismatch",
                        f"欄位 {field} 別名值不一致："
                        f"{sorted(values)}",
                        card_id=card_id, field=field, index=index)

        def missing(field, severity="error",
                    _key=key_for_lists, _cid=card_id, _idx=index):
            field_missing[field].append(_key)
            if severity:
                col.add(severity, "missing_field",
                        f"缺少欄位 {field}",
                        card_id=_cid, field=field, index=_idx)

        # --- name ---
        present, name = _field_value(card, "name")
        info["name"] = str(name).strip() if present \
            and not _is_missing_value(name) else ""
        if not info["name"]:
            if present:
                field_empty["name"] += 1
            missing("name")
        elif card_id and info["name"] == f"Card_{card_id}":
            col.add("warning", "fallback_name",
                    "name 為 parse_raw_card 的 fallback "
                    f"（Card_{card_id}），疑似爬蟲未抓到卡名",
                    card_id=card_id, field="name", index=index)

        # --- 數值欄位 cost/atk/hp/class_id ---
        # Step104-2：cost 上限 10 -> 18。官方實測最大值為 18
        # （10134310 飛越次元，魔力增幅時消費-1；官方 cht/ja
        #  982 張全池 cost 分布 0-10 另僅此 1 張為 18），
        # 舊 0-10 假設會把合法卡誤報為 out_of_range。
        for field, lo, hi in (("cost", 0, 18), ("atk", 0, None),
                              ("hp", 0, None), ("class_id", 0, 7)):
            present, value = _field_value(card, field)
            info[field] = None
            if not present or _is_missing_value(value):
                if present:
                    field_empty[field] += 1
                missing(field)
                continue
            ok, num, coerced = _as_int(value)
            if not ok:
                col.add("error", "bad_type",
                        f"{field} 型別/值異常：{value!r}（非整數）",
                        card_id=card_id, field=field, index=index)
                continue
            info[field] = num
            if coerced and isinstance(value, str):
                col.add("warning", "numeric_string",
                        f"{field} 為數字字串 {value!r}，"
                        "預期整數（爬蟲未轉型）",
                        card_id=card_id, field=field, index=index)
            if num < lo or (hi is not None and num > hi):
                rng = f"{lo}-{hi}" if hi is not None else f">={lo}"
                col.add("error", "out_of_range",
                        f"{field}={num} 超出值域 {rng}",
                        card_id=card_id, field=field, index=index)

        # --- type 與身材規則 ---
        present, raw_type = _field_value(card, "type")
        info["type"] = None
        if not present or _is_missing_value(raw_type):
            if present:
                field_empty["type"] += 1
            missing("type")
        else:
            normalized, unknown_code = _normalize_type(raw_type)
            if normalized is None:
                col.add("error", "bad_type_value",
                        f"type 值異常：{raw_type!r}，預期 "
                        "follower/spell/amulet/unknown 或 WB 編號 1/2/3",
                        card_id=card_id, field="type", index=index)
            else:
                info["type"] = normalized
                if normalized == "unknown":
                    col.add("warning", "unknown_type",
                            f"type 為 unknown（原始值 {raw_type!r}），"
                            "未臆測為從者，請確認 WB type 編號"
                            if unknown_code else
                            "type 標記為 unknown，請確認爬蟲映射",
                            card_id=card_id, field="type", index=index)
        if info["type"] == "follower" and info["hp"] is not None \
                and info["hp"] <= 0:
            col.add("error", "follower_hp",
                    f"從者 hp={info['hp']}，必須 >0",
                    card_id=card_id, field="hp", index=index)
        if info["type"] in ("spell", "amulet"):
            for field in ("atk", "hp"):
                if info[field]:
                    col.add("warning", "non_follower_body",
                            f"{info['type']} 的 {field}={info[field]}，"
                            "預期為 0（WB 法術/護符 atk/life=0）",
                            card_id=card_id, field=field, index=index)
        for field in ("evo_atk", "evo_life"):
            if field in card and card[field] is not None:
                ok, num, _ = _as_int(card[field])
                if not ok or num < 0:
                    col.add("error", "out_of_range",
                            f"{field} 異常：{card[field]!r}，預期非負整數",
                            card_id=card_id, field=field, index=index)

        # --- 選填欄位缺漏 ---
        present, set_id = _field_value(card, "card_set_id")
        info["card_set_id"] = str(set_id).strip() if present \
            and not _is_missing_value(set_id) else ""
        if not info["card_set_id"]:
            if present:
                field_empty["card_set_id"] += 1
            missing("card_set_id", severity="warning")
        present, is_token = _field_value(card, "is_token")
        info["is_token"] = bool(is_token) if present else None
        if not present:
            missing("is_token", severity="warning")
        elif not isinstance(is_token, bool):
            col.add("warning", "bad_type",
                    f"is_token 型別異常：{is_token!r}，預期 bool",
                    card_id=card_id, field="is_token", index=index)
        present, enabled = _field_value(card, "deck_enabled_num")
        info["deck_enabled_num"] = None
        if not present or _is_missing_value(enabled):
            if present:
                field_empty["deck_enabled_num"] += 1
            missing("deck_enabled_num", severity="warning")
        else:
            ok, num, _ = _as_int(enabled)
            if not ok or num < 0:
                col.add("error", "out_of_range",
                        f"deck_enabled_num 異常：{enabled!r}，"
                        "預期非負整數",
                        card_id=card_id, field="deck_enabled_num",
                        index=index)
            else:
                info["deck_enabled_num"] = num
                if num > 3:
                    col.add("warning", "deck_enabled_high",
                            f"deck_enabled_num={num} >3，"
                            "同名上限邏輯以 3 封頂，請確認原始值",
                            card_id=card_id,
                            field="deck_enabled_num", index=index)
        if info["is_token"] and info["deck_enabled_num"]:
            col.add("warning", "token_deck_enabled",
                    "is_token=true 但 deck_enabled_num="
                    f"{info['deck_enabled_num']} >0，衍生物不應可組牌",
                    card_id=card_id, field="deck_enabled_num",
                    index=index)
        if info["is_token"] is False \
                and info["deck_enabled_num"] == 0:
            col.add("warning", "non_token_deck_disabled",
                    "非衍生物但 deck_enabled_num=0（不可組牌），"
                    "請確認是否為相關卡/特殊卡",
                    card_id=card_id, field="deck_enabled_num",
                    index=index)
        present, image_hash = _field_value(card, "card_image_hash")
        if not present or _is_missing_value(image_hash):
            if present:
                field_empty["card_image_hash"] += 1
            missing("card_image_hash", severity="warning")
        elif not isinstance(image_hash, str):
            col.add("warning", "bad_type",
                    f"card_image_hash 型別異常："
                    f"{type(image_hash).__name__}，預期字串",
                    card_id=card_id, field="card_image_hash",
                    index=index)

        # --- skill_text / name_ja 統計與標籤殘留 ---
        present, skill = _field_value(card, "skill_text")
        if not present:
            field_missing["skill_text"].append(key_for_lists)
        elif _is_missing_value(skill):
            field_empty["skill_text"] += 1
        info["skill_text_present"] = present
        html_fields = []
        for field in ("skill_text", "evo_skill_text", "raw_text"):
            text = card.get(field)
            if isinstance(text, str) and text:
                tags = _HTML_TAG_RE.findall(text)
                if tags:
                    html_fields.append(field)
                    col.add("error", "html_tag_residue",
                            f"{field} 含未清除 HTML 標籤 "
                            f"{sorted(set(tags))[:3]}，"
                            "clean_skill_text 應已去除",
                            card_id=card_id, field=field, index=index)
                elif _HTML_ENTITY_RE.search(text):
                    col.add("warning", "html_entity_residue",
                            f"{field} 含未還原 HTML entity，"
                            "請確認清理流程",
                            card_id=card_id, field=field, index=index)
        info["html_tag_fields"] = html_fields
        present, name_ja = _field_value(card, "name_ja")
        if not present:
            field_missing["name_ja"].append(key_for_lists)
        elif _is_missing_value(name_ja):
            field_empty["name_ja"] += 1
            field_missing["name_ja"].append(key_for_lists)
        info["name_ja_present"] = present \
            and not _is_missing_value(name_ja)
        parsed.append(info)

    valid = [p for p in parsed if p is not None]
    actual_ids = set(id_counter)

    # --- 聚合警告：skill_text 缺欄位、name_ja 缺漏 ---
    if field_missing["skill_text"]:
        col.add("warning", "missing_field_aggregate",
                f"{len(field_missing['skill_text'])} 張卡缺 "
                "skill_text/raw_text 欄位（空字串不計，"
                "見欄位統計）", field="skill_text")
    if field_missing["name_ja"]:
        col.add("warning", "missing_name_ja_aggregate",
                f"{len(field_missing['name_ja'])} 張卡缺 name_ja，"
                "日文卡名牌表匯入可能無法對應", field="name_ja")

    # --- 重複檢查 ---
    duplicate_ids = []
    for cid in sorted(id_counter):
        if id_counter[cid] > 1:
            duplicate_ids.append({"id": cid,
                                  "count": id_counter[cid],
                                  "indices": id_indices[cid]})
            col.add("error", "duplicate_id",
                    f"id {cid} 重複 {id_counter[cid]} 次"
                    f"（位置 {id_indices[cid]}），"
                    "分頁重抓或合併未去重",
                    card_id=cid, field="id")
    suspected = []
    groups = defaultdict(list)
    for info in valid:
        if info["id"] and info["name"] \
                and info["cost"] is not None \
                and info["class_id"] is not None:
            name_key = " ".join(info["name"].casefold().split())
            groups[(name_key, info["cost"],
                    info["class_id"])].append(info)
    for (name_key, cost, class_id), members in sorted(groups.items()):
        member_ids = sorted({m["id"] for m in members})
        if len(member_ids) < 2:
            continue
        set_ids = sorted({m["card_set_id"] for m in members
                          if m["card_set_id"]},
                         key=_set_sort_key)
        same_set = len(set_ids) == 1 and all(
            m["card_set_id"] for m in members)
        suspected.append({
            "name": members[0]["name"], "cost": cost,
            "class_id": class_id, "ids": member_ids,
            "card_set_ids": set_ids, "same_card_set": same_set})
        col.add("warning", "suspected_duplicate",
                f"同名同費用同職業疑似重複：{members[0]['name']}"
                f"（cost={cost}, class_id={class_id}）"
                f"ids={member_ids} card_set_ids={set_ids or '不明'}"
                + ("，同彈更可疑" if same_set
                   else "，可能是不同版本/彈，不視為錯誤"),
                field="name")
    suspected_total = len(suspected)
    suspected = suspected[:MAX_ID_LIST]

    # --- expected_ids 缺漏對照 ---
    if expected_ids is None:
        missing_info = {
            "expected_provided": False, "expected_count": None,
            "missing_ids": [], "missing_count": None,
            "extra_ids": [], "extra_count": None,
            "note": "未提供 expected_ids，無法驗證缺漏總數"
                    "（只能驗證卡池內部一致性）",
        }
        notes.append(missing_info["note"])
    else:
        if isinstance(expected_ids, str):
            expected_raw = [expected_ids]
        elif isinstance(expected_ids, dict):
            expected_raw = list(expected_ids.keys())
        else:
            expected_raw = list(expected_ids)
        expected = [str(x).strip() for x in expected_raw
                    if x is not None and str(x).strip()]
        expected_set = set(expected)
        if len(expected) != len(expected_set):
            col.add("warning", "expected_ids_duplicate",
                    "expected_ids 本身含重複 id"
                    f"（{len(expected)} 筆、相異 "
                    f"{len(expected_set)}）", field="id")
        missing_ids = sorted(expected_set - actual_ids)
        extra_ids = sorted(actual_ids - expected_set)
        if missing_ids:
            col.add("error", "missing_expected_cards",
                    f"對照 expected_ids 缺 {len(missing_ids)} 張卡："
                    f"{missing_ids[:10]}"
                    + ("…" if len(missing_ids) > 10 else ""),
                    field="id")
        if extra_ids:
            col.add("warning", "extra_cards",
                    f"卡池多出 expected_ids 外 {len(extra_ids)} 張"
                    f"（可能含衍生物/相關卡）：{extra_ids[:10]}"
                    + ("…" if len(extra_ids) > 10 else ""),
                    field="id")
        missing_info = {
            "expected_provided": True,
            "expected_count": len(expected_set),
            "missing_ids": missing_ids[:MAX_ID_LIST],
            "missing_count": len(missing_ids),
            "extra_ids": extra_ids[:MAX_ID_LIST],
            "extra_count": len(extra_ids),
            "note": "",
        }

    # --- related/specific/original 連結與 token 連結 ---
    dangling = []
    dangling_count = 0
    exempt_specific_count = 0  # specific_effect +2 特殊效果實體豁免數
    self_reference_exempt_count = 0  # Step105-3：related/specific 自指豁免數
    linked_ids = set()       # 被任一卡 related/specific 指向的 id
    token_ids = {p["id"] for p in valid
                 if p["id"] and p["is_token"]}
    tokens_with_original = set()
    # Step105-1（兩階段豁免，第一階段）：先掃全池，收集所有
    # source+2 的 specific_effect 目標，建成「已知 +2 特殊效果
    # 實體 id 集合」。這些實體是官方與本體卡綁定的紋章／信仰／
    # 結晶形態等（不在卡池內是正常現象），例如 10634120 古老天晶
    # → 10634122 信仰值實體；其衍生物 90034330 天晶的深淵的
    # specific_effect 跨卡指向同一實體（效果讀取信仰值），
    # Step104 只認 source+2 的判定認不出跨卡參照而誤報。
    # 安全條件：集合只由 source+2 參照構成——跨卡參照本身不
    # 加入集合（否則懸空 id 可自我洗白），related_card_ids
    # 也不加入；型別異常清單在此階段靜默跳過（主迴圈仍會警告）。
    known_specific_effect_ids = set()
    for info in valid:
        card, cid = info["card"], info["id"]
        if "specific_effect_card_ids" not in card:
            continue
        refs, malformed = _normalize_id_list(
            card.get("specific_effect_card_ids"))
        if malformed:
            continue
        for ref in refs:
            if _is_specific_effect_entity_id(cid, ref):
                known_specific_effect_ids.add(ref)
    for info in valid:
        card, cid = info["card"], info["id"]
        for field in ("related_card_ids",
                      "specific_effect_card_ids"):
            if field not in card:
                continue
            refs, malformed = _normalize_id_list(card.get(field))
            if malformed:
                col.add("warning", "bad_type",
                        f"{field} 型別異常："
                        f"{type(card.get(field)).__name__}，預期清單",
                        card_id=cid, field=field,
                        index=info["index"])
                continue
            for ref in refs:
                linked_ids.add(ref)
                if cid and ref == cid:
                    # Step105-3：related/specific 自指豁免（官方 API
                    # 原生資料，非建記錄 bug）。官方 CardList API
                    # 的 data.cards meta 會把一張卡列為自己的相關
                    # 卡，當其效果參照自身卡名：獲得自身紋章（如
                    # 10412310 綺羅星、10712310 縮小憂慮、
                    # 10713310 擴大惡意）或變身為自身（如 10461210
                    # 利利耶的撩動）。建記錄處只原樣轉存該 meta
                    # （_extract_wb_card_items 取 meta.get
                    # ("related_card_ids")、parse_raw_card 原樣保
                    # 留），不會自行加入自身。剝除自指反而丟失
                    # 「效果參照自身」的訊號，故僅計數、不警告。
                    # linked_ids.add 已在上方執行：自指仍計入連結
                    # （衍生物孤兒判定行為不變）。
                    self_reference_exempt_count += 1
                    continue
                elif ref not in actual_ids:
                    if (field == "specific_effect_card_ids"
                            and (_is_specific_effect_entity_id(cid, ref)
                                 or ref in known_specific_effect_ids)):
                        # 官方特殊效果實體（紋章／信仰／結晶形態等）：
                        # id 為本體卡號 +2，不在卡池內是正常現象，不計錯誤。
                        # 第二階段（Step105-1）：跨卡指向已知 +2 實體者
                        # 亦豁免，如 90034330 天晶的深淵 → 10634122
                        # （該實體由 10634120 的 source+2 參照確立）；
                        # 目標不在已知集合內時仍走下方懸空錯誤。
                        exempt_specific_count += 1
                        continue
                    dangling_count += 1
                    if len(dangling) < MAX_ID_LIST:
                        dangling.append({"card_id": cid,
                                         "field": field,
                                         "ref_id": ref})
                    col.add("error", "dangling_reference",
                            f"{field} 指向不存在的卡 {ref}"
                            "（衍生物/相關卡可能漏抓）",
                            card_id=cid, field=field,
                            index=info["index"])
        original = card.get("original_card_id")
        if original is not None and str(original).strip():
            original = str(original).strip()
            if cid and original == cid:
                col.add("warning", "self_reference",
                        "original_card_id 指向自己",
                        card_id=cid, field="original_card_id",
                        index=info["index"])
            elif original not in actual_ids:
                col.add("warning", "dangling_original",
                        f"original_card_id 指向不存在的卡 {original}",
                        card_id=cid, field="original_card_id",
                        index=info["index"])
            elif cid in token_ids:
                tokens_with_original.add(cid)
    orphan_tokens = sorted(
        t for t in token_ids
        if t not in linked_ids and t not in tokens_with_original)
    if orphan_tokens:
        col.add("warning", "orphan_tokens_aggregate",
                f"{len(orphan_tokens)} 張衍生物未被任何卡的 "
                "related/specific 連結、也無有效 original_card_id"
                "（可能由效果文字召喚，或連結漏抓）",
                field="is_token")

    # --- 卡包分布 / 最新 N 彈 / rotation ---
    distribution = Counter(p["card_set_id"] for p in valid
                           if p["card_set_id"])
    all_set_ids = _latest_set_ids(distribution.keys(), None)
    latest_set_ids = _latest_set_ids(distribution.keys(),
                                     latest_packs)
    latest_set = set(latest_set_ids)
    missing_set_count = len(field_missing["card_set_id"])
    non_numeric_sets = [s for s in all_set_ids
                        if not (s[1:] if s.startswith("-")
                                else s).isdigit()]
    if non_numeric_sets:
        col.add("warning", "non_numeric_card_set_id",
                f"card_set_id 含非數字值 {non_numeric_sets[:10]}，"
                "最新彈排序以字串序排在數字之後，請確認原始值",
                field="card_set_id")
    if valid and not distribution:
        col.add("warning", "no_card_set_id",
                "全卡池無 card_set_id，無法驗證最新彈選取"
                "（編譯範圍將退回 rotation/未篩選）",
                field="card_set_id")
    elif distribution and latest_packs \
            and len(all_set_ids) < latest_packs:
        notes.append(f"卡包相異值僅 {len(all_set_ids)} 彈，"
                     f"少於 latest_packs={latest_packs}，"
                     "最新彈選取涵蓋全部卡包")
    rotation_cards = [p for p in valid
                      if p["card"].get("is_include_rotation")]
    rotation_field_present = any("is_include_rotation" in p["card"]
                                 for p in valid)
    rotation_sets = {p["card_set_id"] for p in rotation_cards
                     if p["card_set_id"]}
    rotation_outside = [p for p in rotation_cards
                        if p["card_set_id"]
                        and p["card_set_id"] not in latest_set]
    # 與 select_compile_scope 相同的矛盾定義：非衍生物 rotation
    # 卡的彈號與最新 N 彈完全不重疊、且 rotation 彈數 <= N。
    rotation_non_token_sets = {
        p["card_set_id"] for p in rotation_cards
        if p["card_set_id"] and not p["is_token"]}
    contradiction = bool(
        rotation_non_token_sets and latest_set
        and not (rotation_non_token_sets & latest_set)
        and (not latest_packs
             or len(rotation_non_token_sets) <= latest_packs))
    if contradiction:
        col.add("warning", "rotation_contradiction",
                "is_include_rotation 的彈號 "
                f"{sorted(rotation_non_token_sets, key=_set_sort_key)}"
                f" 與最新 {latest_packs} 彈 {latest_set_ids} "
                "完全不重疊，card_set_id 遞增假設與 rotation "
                "矛盾（compile 會改以 rotation 篩選）",
                field="is_include_rotation")
    elif rotation_outside:
        col.add("warning", "rotation_outside_latest",
                f"{len(rotation_outside)} 張 is_include_rotation "
                f"卡不在最新 {latest_packs} 彈內"
                "（rotation 範圍可能大於編譯範圍，或彈號異常）",
                field="is_include_rotation")
    if valid and not rotation_field_present:
        notes.append("全卡池無 is_include_rotation 欄位，"
                     "無法驗證 rotation 與最新彈一致性")
    packs = {
        "distribution": {s: distribution[s] for s in all_set_ids},
        "distinct_set_count": len(all_set_ids),
        "all_set_ids": all_set_ids,
        "latest_packs": latest_packs,
        "latest_set_ids": latest_set_ids,
        "latest_card_count": sum(
            1 for p in valid if p["card_set_id"] in latest_set),
        "older_card_count": sum(
            1 for p in valid
            if p["card_set_id"] and p["card_set_id"] not in latest_set),
        "missing_card_set_id_count": missing_set_count,
        "non_numeric_set_ids": non_numeric_sets,
        "rotation": {
            "field_present": rotation_field_present,
            "card_count": len(rotation_cards),
            "set_ids": sorted(rotation_sets, key=_set_sort_key),
            "outside_latest_count": len(rotation_outside),
            "contradiction": contradiction,
        },
        "note": "最新彈以 card_set_id 數值排序選取；未複刻 "
                "select_compile_scope 的 id 前綴推定/token 連動，"
                "一致性由主代理核對",
    }

    field_stats = {}
    for field in ALL_FIELDS:
        miss = field_missing[field]
        field_stats[field] = {
            "missing_count": len(miss),
            "missing_rate": (len(miss) / total) if total else 0.0,
            "empty_count": field_empty.get(field, 0),
            "card_ids": miss[:MAX_FIELD_ID_LIST],
            "card_ids_truncated": len(miss) > MAX_FIELD_ID_LIST,
        }

    status = ("error" if col.error_count
              else "warning" if col.warning_count else "pass")
    return {
        "ok": col.error_count == 0,
        "status": status,
        "total_cards": total,
        "unique_id_count": len(actual_ids),
        "token_count": len(token_ids),
        "deck_card_count": sum(
            1 for p in valid if not p["is_token"]
            and (p["deck_enabled_num"] is None
                 or p["deck_enabled_num"] > 0)),
        "counts": {
            "errors": col.error_count,
            "warnings": col.warning_count,
            "cards_with_errors": len(col.cards_with_errors),
            "cards_with_warnings": len(col.cards_with_warnings),
        },
        "errors": col.errors,
        "warnings": col.warnings,
        "issues_truncated": {
            "errors": col.error_count > len(col.errors),
            "warnings": col.warning_count > len(col.warnings),
        },
        "per_card_issues": col.per_card,
        "per_card_issue_counts": dict(col.per_card_counts),
        "per_card_truncated_cards": max(
            0, len(col.per_card_counts) - len(col.per_card)),
        "field_missing": field_stats,
        "name_ja_missing_count": len(field_missing["name_ja"]),
        "html_tag_card_count": sum(
            1 for p in valid if p["html_tag_fields"]),
        "duplicates": {
            "duplicate_ids": duplicate_ids[:MAX_ID_LIST],
            "duplicate_id_count": len(duplicate_ids),
            "suspected_duplicates": suspected,
            "suspected_duplicate_count": suspected_total,
        },
        "missing": missing_info,
        "references": {
            "dangling": dangling,
            "dangling_count": dangling_count,
            "exempt_specific_effect_count": exempt_specific_count,
            "self_reference_exempt_count": self_reference_exempt_count,
            "orphan_token_ids": orphan_tokens[:MAX_ID_LIST],
            "orphan_token_count": len(orphan_tokens),
            "linked_token_count": len(token_ids) - len(orphan_tokens),
        },
        "packs": packs,
        "notes": notes,
        "limits": {
            "max_stored_issues_per_severity": MAX_STORED_ISSUES,
            "max_issues_per_card": MAX_ISSUES_PER_CARD,
            "max_cards_with_issues": MAX_CARDS_WITH_ISSUES,
            "max_id_list": MAX_ID_LIST,
            "report_issue_limit": REPORT_ISSUE_LIMIT,
        },
    }



def _issue_line(issue):
    where = ""
    if issue.get("card_id"):
        where = f"[{issue['card_id']}] "
    elif issue.get("index") is not None:
        where = f"[第{issue['index']}筆] "
    field = f"({issue['field']}) " if issue.get("field") else ""
    return f"  - {where}{field}{issue.get('message', '')}"


def format_data_validation_report(result):
    """把 validate_card_pool 結果格式化為繁中人類可讀報告。

    含通過/警告/錯誤分級、逐項清單與截斷上限明示。
    """
    if not isinstance(result, dict):
        return "卡池資料驗證報告：結果格式異常，無法產生報告。\n"
    counts = result.get("counts") or {}
    errors = result.get("errors") or []
    warnings = result.get("warnings") or []
    error_total = counts.get("errors", len(errors))
    warning_total = counts.get("warnings", len(warnings))
    status = result.get("status") or (
        "error" if error_total else
        "warning" if warning_total else "pass")
    verdict = {"pass": "通過", "warning": "警告（無錯誤）",
               "error": "錯誤"}.get(status, status)
    lines = [
        "=== 卡池資料驗證報告 ===",
        f"結論：{verdict}（錯誤 {error_total} 項、"
        f"警告 {warning_total} 項）",
        f"總覽：共 {result.get('total_cards', 0)} 張、"
        f"相異 id {result.get('unique_id_count', 0)}、"
        f"可組牌 {result.get('deck_card_count', 0)} 張、"
        f"衍生物 {result.get('token_count', 0)} 張；"
        f"有錯誤的卡 {counts.get('cards_with_errors', 0)} 張、"
        f"有警告的卡 {counts.get('cards_with_warnings', 0)} 張",
        "",
        "【欄位完整性】（缺漏張數/總數，空字串另計）",
    ]
    total = result.get("total_cards", 0)
    for field, stat in (result.get("field_missing") or {}).items():
        miss = stat.get("missing_count", 0)
        rate = stat.get("missing_rate", 0.0)
        extra = ""
        if stat.get("empty_count"):
            extra += f"，空白 {stat['empty_count']} 張"
        if stat.get("card_ids_truncated"):
            extra += (f"，card_ids 清單截斷於 "
                      f"{MAX_FIELD_ID_LIST} 筆（上限明示）")
        mark = "OK " if miss == 0 else "缺 "
        lines.append(f"  {mark}{field}: 缺 {miss}/{total}"
                     f"（{rate:.1%}）{extra}")
    lines.append(f"  name_ja 缺漏："
                 f"{result.get('name_ja_missing_count', 0)} 張")
    lines.append(f"  skill_text 含未清 HTML 標籤："
                 f"{result.get('html_tag_card_count', 0)} 張")

    dup = result.get("duplicates") or {}
    lines += ["", "【重複檢查】",
              f"  id 重複：{dup.get('duplicate_id_count', 0)} 組"]
    for entry in (dup.get("duplicate_ids") or [])[:10]:
        lines.append(f"    - {entry['id']} × {entry['count']}"
                     f"（位置 {entry['indices']}）")
    lines.append("  同名同費用同職業疑似重複（僅警告，"
                 f"可能是不同版本）："
                 f"{dup.get('suspected_duplicate_count', 0)} 組")
    for entry in (dup.get("suspected_duplicates") or [])[:10]:
        lines.append(
            f"    - {entry['name']} cost={entry['cost']} "
            f"class_id={entry['class_id']} ids={entry['ids']} "
            f"card_set_ids={entry['card_set_ids'] or '不明'}")
    missing = result.get("missing") or {}
    refs = result.get("references") or {}
    lines += ["", "【缺漏與連結】"]
    if not missing.get("expected_provided"):
        lines.append("  未提供 expected_ids，無法驗證缺漏總數"
                     "（僅驗證卡池內部一致性）")
    else:
        lines.append(
            f"  expected_ids 共 {missing.get('expected_count')} 個："
            f"缺卡 {missing.get('missing_count')} 張、"
            f"多卡 {missing.get('extra_count')} 張")
        if missing.get("missing_ids"):
            lines.append(f"    缺卡 id（上限 {MAX_ID_LIST} 筆）："
                         f"{missing['missing_ids']}")
        if missing.get("extra_ids"):
            lines.append(f"    多卡 id（上限 {MAX_ID_LIST} 筆）："
                         f"{missing['extra_ids']}")
    lines.append(f"  related/specific 懸空連結："
                 f"{refs.get('dangling_count', 0)} 處")
    for entry in (refs.get("dangling") or [])[:10]:
        lines.append(f"    - [{entry['card_id']}] "
                     f"{entry['field']} -> {entry['ref_id']}（不存在）")
    if refs.get("exempt_specific_effect_count"):
        lines.append(f"  specific_effect +2 特殊效果實體豁免"
                     f"（紋章／信仰／結晶形態，非上場卡）："
                     f"{refs['exempt_specific_effect_count']} 處")
    if refs.get("self_reference_exempt_count"):
        lines.append(f"  related/specific 自指豁免"
                     f"（官方 API 原生：效果參照自身卡名，"
                     f"如自身紋章／變身為自身）："
                     f"{refs['self_reference_exempt_count']} 處")
    lines.append(f"  衍生物連結：已連結 "
                 f"{refs.get('linked_token_count', 0)} 張、"
                 f"未連結 {refs.get('orphan_token_count', 0)} 張")

    packs = result.get("packs") or {}
    rotation = packs.get("rotation") or {}
    lines += ["", "【卡包篩選】"]
    dist = packs.get("distribution") or {}
    if dist:
        lines.append("  card_set_id 分布（新到舊）："
                     + "、".join(f"{k}:{v}" for k, v in dist.items()))
    else:
        lines.append("  card_set_id 分布：無（全卡池缺 card_set_id）")
    latest_packs = packs.get("latest_packs")
    lines.append(
        f"  最新 {latest_packs if latest_packs else '全部'} 彈選取："
        f"{packs.get('latest_set_ids') or '（無）'}，"
        f"涵蓋 {packs.get('latest_card_count', 0)} 張；"
        f"舊彈 {packs.get('older_card_count', 0)} 張；"
        f"缺 card_set_id {packs.get('missing_card_set_id_count', 0)} 張")
    if not rotation.get("field_present"):
        lines.append("  rotation：無 is_include_rotation 欄位，"
                     "無法驗證與最新彈一致性")
    else:
        lines.append(
            f"  rotation：{rotation.get('card_count', 0)} 張、"
            f"彈號 {rotation.get('set_ids') or '（無）'}、"
            f"不在最新彈內 {rotation.get('outside_latest_count', 0)} 張、"
            f"與最新彈矛盾："
            f"{'是' if rotation.get('contradiction') else '否'}")
    if packs.get("note"):
        lines.append(f"  註：{packs['note']}")

    for title, issues, issue_total in (
            ("錯誤清單", errors, error_total),
            ("警告清單", warnings, warning_total)):
        lines += ["", f"【{title}】共 {issue_total} 項"]
        if not issues:
            lines.append("  （無）")
            continue
        shown = issues[:REPORT_ISSUE_LIMIT]
        lines.extend(_issue_line(i) for i in shown)
        if issue_total > len(shown):
            lines.append(
                f"  …（截斷：顯示 {len(shown)} / 共 {issue_total} 項，"
                f"報告上限 {REPORT_ISSUE_LIMIT} 項/級；結果 dict "
                f"儲存上限 {MAX_STORED_ISSUES} 項/級、逐卡上限 "
                f"{MAX_ISSUES_PER_CARD} 項）")
    notes = result.get("notes") or []
    if notes:
        lines += ["", "【備註】"]
        lines.extend(f"  - {n}" for n in notes)
    return "\n".join(lines) + "\n"
