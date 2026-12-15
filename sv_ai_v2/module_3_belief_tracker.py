import math
import os
import random
import re
import json
import time
import threading
from contextlib import nullcontext
from collections import Counter
import httpx
import numpy as np
from PyQt6.QtWidgets import QApplication
from config import DECKS_DIR, META_ARCHETYPES_PATH
from io_utils import atomic_write_json, read_json_with_backup
from module_1_database import (
    CardDatabase, deck_copy_cap, is_deck_card, normalize_card_name,
)
from variant_model import (
    build_variant_profile, clamp_prob, exposure_log_likelihood,
    profile_summary, sample_variant_counts,
)


def _obj_lock(obj):
    """Step 14: 取物件 RLock；__new__ 舊測試物件缺欄位時建立。"""
    lock = getattr(obj, "_lock", None)
    if lock is None:
        try:
            lock = threading.RLock()
            obj._lock = lock
        except Exception:
            return nullcontext()
    return lock


def _clean_deck_ids(deck_ids, db):
    """清理一副牌表 id，回傳 (合法 deck_ids, 移除張數)。"""
    counts, cleaned, dropped = Counter(), [], 0
    for cid in deck_ids or []:
        cid = str(cid)
        card = db.cards.get(cid)
        if card is None or not is_deck_card(card):
            dropped += 1
            continue
        if counts[cid] >= deck_copy_cap(card):
            dropped += 1
            continue
        counts[cid] += 1
        cleaned.append(cid)
    return cleaned, dropped


def _clean_variant_fields(arch, db, name, warnings):
    """清理 Step38 variants/inclusion/flex_cards（就地回傳 dict）。

    variant 牌表比照代表表清理（未知/衍生物/超量移除），清完
    為空的 variant 移除並警告；inclusion/flex 只保留合法組牌
    卡且機率 clamp [0,1]。不捏造變體：無資料時 profile 以
    啟發式彈性位模型推估並明示 estimated。
    """
    cleaned = {}
    variants = []
    for var in arch.get("variants") or []:
        if not isinstance(var, dict):
            continue
        deck_ids, dropped = _clean_deck_ids(
            var.get("deck_ids"), db)
        var_name = str(var.get("name") or "variant")
        if dropped:
            warnings.append(
                f"[{name}/{var_name}] variant 移除/截斷 "
                f"{dropped} 張未知、衍生物或超量卡")
        if not deck_ids:
            warnings.append(
                f"[{name}/{var_name}] variant 無合法卡，移除")
            continue
        entry = {**var, "name": var_name, "deck_ids": deck_ids}
        try:
            weight = float(var.get("weight",
                                   var.get("prior_share", 1.0)))
        except (TypeError, ValueError):
            weight = 1.0
        if math.isnan(weight) or math.isinf(weight) or weight <= 0:
            weight = 1.0
        entry["weight"] = max(0.01, min(100.0, weight))
        variants.append(entry)
    if variants:
        cleaned["variants"] = variants
    elif "variants" in arch:
        cleaned["variants"] = []

    inclusion = {}
    raw_inclusion = arch.get("inclusion")
    if isinstance(raw_inclusion, dict):
        for cid, spec in raw_inclusion.items():
            cid = str(cid)
            card = db.cards.get(cid)
            if card is None or not is_deck_card(card):
                warnings.append(
                    f"[{name}] inclusion 移除非法卡 {cid}")
                continue
            if isinstance(spec, dict):
                entry = {}
                p = clamp_prob(spec.get("p_include",
                                        spec.get("p")))
                if p is not None:
                    entry["p_include"] = p
                for key in ("expected_count", "base_count"):
                    if spec.get(key) is not None:
                        try:
                            entry[key] = float(spec[key])
                        except (TypeError, ValueError):
                            pass
                if entry:
                    inclusion[cid] = entry
            else:
                p = clamp_prob(spec)
                if p is not None:
                    inclusion[cid] = p
    if inclusion:
        cleaned["inclusion"] = inclusion
    elif "inclusion" in arch:
        cleaned["inclusion"] = {}

    flex_cards = []
    for entry in arch.get("flex_cards") or []:
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("card_id", entry.get("id")) or "")
        card = db.cards.get(cid)
        if not cid or card is None or not is_deck_card(card):
            warnings.append(
                f"[{name}] flex_cards 移除非法卡 {cid or '?'}")
            continue
        item = {**entry, "card_id": cid}
        p = clamp_prob(entry.get("p_include", entry.get("p")))
        if p is not None:
            item["p_include"] = p
        flex_cards.append(item)
    if flex_cards:
        cleaned["flex_cards"] = flex_cards
    elif "flex_cards" in arch:
        cleaned["flex_cards"] = []
    return cleaned


def sanitize_archetypes(raw, db: CardDatabase):
    """清理 meta archetypes（Step 6），回傳 (clean_dict, warnings)。

    種子構築含 28 張同名與 placeholder id（真實卡池不存在）：
    未知/衍生物/不可組牌 id 移除、同名截斷至上限（含
    deck_enabled_num）。不捏造補齊卡（避免假構築成分扭曲
    後驗）；改以 completeness=合法張數/40 降權 prior，缺失
    質量在 sample_hidden_pool 以同職業組牌池補抽。合法卡
    為 0 的構築直接移除。

    Step 38：variants/inclusion/flex_cards 一併清理，並計算
    variant_model 摘要（來源 empirical/explicit/heuristic、
    彈性張數推估）供 belief 似然與記牌器標示；無變體資料
    時以啟發式彈性位模型推估，estimated=True 明示非實測。
    """
    warnings, clean = [], {}
    if not isinstance(raw, dict):
        return {}, ["meta_archetypes 格式不符，belief 改用 fallback"]
    for cls_id, archs in raw.items():
        kept = []
        for arch in archs or []:
            if not isinstance(arch, dict):
                continue
            deck_ids, dropped = _clean_deck_ids(
                arch.get("deck_ids"), db)
            name = arch.get("name", "?")
            if dropped:
                warnings.append(
                    f"[{name}] 移除/截斷 {dropped} 張未知、衍生物或超量卡")
            if not deck_ids:
                warnings.append(f"[{name}] 無合法卡，構築移除")
                continue
            completeness = min(1.0, len(deck_ids) / 40.0)
            entry = {**arch, "deck_ids": deck_ids,
                     "prior": float(arch.get("prior", 1.0))
                     * max(completeness, 0.01),
                     "completeness": completeness}
            entry.update(_clean_variant_fields(
                arch, db, name, warnings))
            caps = {cid: deck_copy_cap(db.cards[cid])
                    for cid in set(deck_ids)
                    if cid in db.cards}
            profile = build_variant_profile(entry, card_caps=caps)
            entry["variant_model"] = profile_summary(profile)
            kept.append(entry)
        if kept:
            clean[str(cls_id)] = kept
    return clean, warnings


# --- 文字牌表匯入（Step 11）---
# 官網牌組代碼/連結的正式 API 尚未查證（Deck Portal 連結
# 結構與代碼格式未定版），不臆測端點：連結走既有剪貼簿
# 頁面掃描（未驗證、可能失效），代碼直接回報未支援並請
# 使用者改貼文字牌表。文字牌表為可靠路徑，格式見
# examples/deck_example.txt。

_DECK_LINE_PATTERNS = [
    # 卡名 x3 / 卡名 ×3 / 卡名 *3 / 卡名 3張 / 卡名 3
    re.compile(r"^(.+?)\s*[x×*]\s*(\d{1,2})\s*張?$", re.I),
    re.compile(r"^(.+?)\s+(\d{1,2})\s*張$"),
    # Excel/試算表複製貼上的 TSV：卡名<TAB>3（無 x/張標記）
    re.compile(r"^(.+?)\t+(\d{1,2})\s*張?$"),
    # 3x 卡名 / 3 卡名
    re.compile(r"^(\d{1,2})\s*[x×*]\s*(.+)$", re.I),
    re.compile(r"^(\d{1,2})\t+(.+)$"),
    re.compile(r"^(\d{1,2})\s+(.+)$"),
]

# CO255：剪貼簿/貼上文字常見不可見字元——UTF-8 BOM（Windows
# 記事本/檔案複製）、零寬空格/word joiner（網頁複製）。strip()
# 與 \s 都不涵蓋，殘留會使首行卡名/註解/牌組名稱/id 列表
# 全數無法辨識。全形空白（U+3000）/NBSP 本已屬 \s 不需處理；
# 全形 ｘ/Ｘ/＊（中文輸入法）轉半形才符合數量寫法。
_PASTED_TEXT_TRANSLATE = {
    0xFEFF: None, 0x200B: None, 0x2060: None,
    0xFF58: "x", 0xFF38: "X", 0xFF0A: "*",
}


def _clean_pasted_deck_text(text) -> str:
    """清理貼上牌表文字的 BOM/零寬字元與全形數量符號。"""
    return str(text or "").translate(_PASTED_TEXT_TRANSLATE)


def _deck_name_index(cards: dict, alias_index: dict | None = None) -> dict:
    """正規化卡名 -> 最佳 card_id（中文名、非 token、可組牌優先）。

    Step 12：同時索引 cards.json 的 name_ja 欄位與 build-meta
    產生的日文名對照快取（alias_index: {name_ja: card_id}），
    使日文牌表可直接 import-deck。alias 指向不存在/不可組牌
    的卡時忽略，不臆測。
    """
    index = {}
    for cid, info in (cards or {}).items():
        info = info or {}
        if not is_deck_card(info):
            continue
        kana = any("぀" <= c <= "ヿ" for c in str(info.get("name") or ""))
        rank = (0 if kana else 1, 0 if info.get("is_token") else 1)
        for name in (info.get("name"), info.get("name_ja")):
            key = normalize_card_name(name)
            if key and (key not in index or rank > index[key][0]):
                index[key] = (rank, str(cid))
    result = {k: v[1] for k, v in index.items()}
    for name_ja, cid in (alias_index or {}).items():
        cid = str(cid)
        card = (cards or {}).get(cid)
        key = normalize_card_name(name_ja)
        if key and card is not None and is_deck_card(card):
            result.setdefault(key, cid)
    return result


def parse_deck_text(text: str, cards: dict,
                    alias_index: dict | None = None) -> dict:
    """解析文字牌表（純函式），回傳匯入結果 dict。

    支援每行：`卡名 x3`、`卡名 ×3`、`3x 卡名`、`卡名 3張`、
    `card_id x3`、純 card_id 列表（空白/逗號分隔）、
    `# 註解`、`牌組名稱: xxx`。卡名以正規化精確比對
    （不模糊猜測，避免匯入錯卡）；同名多版本取中文名/
    非衍生物版本。
    回傳 {"ok", "name", "deck_ids", "count", "unknown": [行],
    "warnings": [...], "error": str|None}。總數須為 40 且
    無未知行、同名不超上限才 ok。
    """
    result = {"ok": False, "name": None, "deck_ids": [],
              "count": 0, "unknown": [], "warnings": [],
              "error": None}
    text = _clean_pasted_deck_text(text)
    if not text.strip():
        result["error"] = "牌表內容為空"
        return result
    # Step 13：連結偵測只看非註解行——meta_decks 牌表檔頭
    # 註解含來源 URL，曾被誤判為官網牌組連結而匯入失敗。
    body = "\n".join(
        ln for ln in str(text).splitlines()
        if not ln.strip().startswith("#"))
    if re.search(r"https?://", body):
        result["error"] = ("偵測到連結：官網牌組連結 API 未驗證，"
                           "請改貼文字牌表（卡名 x數量）")
        return result
    name_index = _deck_name_index(cards, alias_index=alias_index)
    deck_ids, counts = [], Counter()

    def _add(cid, qty, line):
        card = (cards or {}).get(cid)
        if card is None or not is_deck_card(card):
            result["unknown"].append(line)
            return
        cap = deck_copy_cap(card)
        if counts[cid] + qty > cap:
            result["warnings"].append(
                f"{card.get('name')} 超過同名上限 {cap}，已截斷")
            qty = max(0, cap - counts[cid])
        counts[cid] += qty
        deck_ids.extend([cid] * qty)

    for raw_line in str(text).splitlines():
        line = raw_line.strip().strip(",，")
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(?:牌組名稱|deck(?:\s*name)?)\s*[:：]\s*(.+)$",
                     line, re.I)
        if m:
            result["name"] = m.group(1).strip()
            continue
        # Step 77：evolved 變體逐行尾註 card_id，優先採用
        line_card_id = None
        m = re.search(r"#\s*card_id\s*[:：]\s*(\d+)\s*$", line, re.I)
        if m:
            line_card_id = m.group(1)
            line = line[:m.start()].rstrip()
            if not line:
                continue
        # 純 id 列表行（多個 id 以空白/逗號分隔）
        tokens = [t for t in re.split(r"[\s,，;；]+", line) if t]
        if tokens and all(t.isdigit() and len(t) >= 4 for t in tokens):
            for tok in tokens:
                _add(tok, 1, line)
            continue
        matched = False
        for i, pat in enumerate(_DECK_LINE_PATTERNS):
            m = pat.match(line)
            if not m:
                continue
            if i < 3:
                key, qty = m.group(1).strip(), int(m.group(2))
            else:
                qty, key = int(m.group(1)), m.group(2).strip()
            cid = line_card_id or (
                key if key.isdigit() else name_index.get(
                    normalize_card_name(key)))
            if cid:
                _add(str(cid), qty, line)
                matched = True
            break
        if matched:
            continue
        # 無數量寫法：整行卡名或 id，視為 1 張
        cid = line_card_id or (
            line if line.isdigit() else name_index.get(
                normalize_card_name(line)))
        if cid:
            _add(str(cid), 1, line)
        else:
            result["unknown"].append(line)

    result["deck_ids"] = deck_ids
    result["count"] = len(deck_ids)
    if result["unknown"]:
        result["error"] = f"有 {len(result['unknown'])} 行無法辨識"
        if any(any("぀" <= c <= "ヿ" for c in line)
               for line in result["unknown"]):
            result["error"] += ("（含日文卡名：請先執行 "
                                "python main.py --mode build-meta "
                                "建立日文名對照，或改用繁中卡名/"
                                "card_id）")
    elif result["count"] != 40:
        result["error"] = f"牌組共 {result['count']} 張，需為 40 張"
    else:
        result["ok"] = True
    return result


class PlayerDeckManager:
    """管理我方 40 張確定性牌庫：支援剪貼簿自動匯入、開局自動切換與已抽扣除"""
    def __init__(self, card_db: CardDatabase):
        self.db = card_db
        self.saved_decks: dict[str, list[str]] = {}
        self.active_deck_name: str = ""
        self.active_deck_ids: list[str] = []
        self._last_clip: str = ""
        self._lock = threading.RLock()
        self.load_all_saved_decks()

    def load_all_saved_decks(self):
        # Step36：一份損壞牌組檔不再讓啟動 crash；跳過並明示，
        # 其餘牌組照常載入（不捏造內容）。
        self.saved_decks.clear()
        try:
            fnames = os.listdir(DECKS_DIR)
        except OSError:
            fnames = []
        for fname in fnames:
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(DECKS_DIR, fname), "r",
                              encoding="utf-8-sig") as f:
                        data = json.load(f)
                    if not isinstance(data, dict):
                        raise ValueError("格式不符")
                except (OSError, ValueError) as e:
                    print(f"[Deck] 警告：略過損壞牌組檔 {fname}（{e}）")
                    continue
                self.saved_decks[data.get("name", fname[:-5])] = data.get("deck_ids", [])
        if self.saved_decks and not self.active_deck_name:
            self.set_active_deck(next(iter(self.saved_decks)))

    def save_deck(self, name: str, card_ids: list[str]):
        safe_name = re.sub(r'[\\/*?:"<>|]', "_", name).strip() or "custom_deck"
        atomic_write_json(
            os.path.join(DECKS_DIR, f"{safe_name}.json"),
            {"name": safe_name, "deck_ids": card_ids[:40]},
            backup=True)
        self.saved_decks[safe_name] = card_ids[:40]
        self.set_active_deck(safe_name)

    def _set_active_deck_locked(self, name: str):
        if name in self.saved_decks:
            self.active_deck_name = name
            self.active_deck_ids = list(self.saved_decks[name])

    @property
    def has_imported_deck(self) -> bool:
        """是否已匯入真實牌組（Step 7）。

        False 時 get_remaining_self_deck 回傳的是組牌池推估，
        記牌器面板必須標示「未匯入牌組（顯示為推估）」，
        不可讓 fallback 看起來像真實剩餘牌庫。
        """
        return bool(self.active_deck_ids)

    def set_active_deck(self, name: str):
        with _obj_lock(self):
            return self._set_active_deck_locked(name)

    def auto_match_by_hand(self, visible_card_ids: list[str]):
        with _obj_lock(self):
            return self._auto_match_by_hand_locked(visible_card_ids)

    def get_remaining_self_deck(self, hand_ids, seen_ids):
        with _obj_lock(self):
            return self._get_remaining_self_deck_locked(hand_ids, seen_ids)

    def _auto_deck_name(self, deck_ids) -> str:
        """Step57 自動命名：職業_日期（依牌組非中立卡多數職業推斷）。

        推斷不出（無卡池/全中立/並列）用「牌組_日期」不亂猜；
        與既有牌組同名時加 _2、_3，不覆寫。
        """
        counts = Counter()
        cards = getattr(getattr(self, "db", None), "cards", None) or {}
        for cid in deck_ids or []:
            card = cards.get(str(cid))
            if not isinstance(card, dict):
                continue
            for field in ("class_id", "clan", "class", "raw_class"):
                try:
                    value = int(card.get(field))
                except (TypeError, ValueError):
                    continue
                if 1 <= value <= 7:
                    counts[value] += 1
                break
        class_zh = None
        if counts:
            top = max(counts.values())
            winners = [c for c, n in counts.items() if n == top]
            if len(winners) == 1:
                class_zh = CLASS_NAMES.get(str(winners[0]))
        date = time.strftime("%Y%m%d", time.localtime())
        base = f"{class_zh or '牌組'}_{date}"
        existing = set(getattr(self, "saved_decks", None) or ())
        if base not in existing:
            return base
        suffix = 2
        while f"{base}_{suffix}" in existing:
            suffix += 1
        return f"{base}_{suffix}"

    def import_deck_text(self, text: str,
                         name: str | None = None) -> dict:
        """匯入文字牌表並設為使用中牌組（Step 11）。

        回傳 parse_deck_text 結果；ok 時寫入 data/decks/<名稱>.json
        並 set_active_deck，記牌器即顯示真實剩餘牌庫。
        """
        # Step 12：載入 build-meta 的日文名對照快取（若有），
        # 使日文牌表可直接匯入；無快取時 parse 會提示先跑
        # build-meta。
        try:
            from build_meta import load_name_ja_cache
            alias_index = load_name_ja_cache()
        except Exception:
            alias_index = {}
        result = parse_deck_text(text, self.db.cards,
                                 alias_index=alias_index)
        if result["ok"]:
            deck_name = name or result.get("name") or \
                self._auto_deck_name(result.get("deck_ids"))
            self.save_deck(deck_name, result["deck_ids"])
            result["name"] = self.active_deck_name
        return result

    def import_from_text(self, text: str) -> bool:
        """剪貼簿匯入：文字牌表優先，官網連結為未驗證備援。

        連結路徑掃描頁面 HTML 中的 card_id，官網正式牌組 API
        未查證、頁面結構改變即失效；失敗時請使用者改用文字
        牌表（--mode import-deck）。牌組代碼格式未驗證，不支援。
        """
        if text and "shadowverse-wb.com" not in text:
            if self.import_deck_text(text)["ok"]:
                return True
        url_match = re.search(r"https?://shadowverse-wb\.com/[^\s]+/deck/[^\s]+", text.strip())
        if url_match:
            try:
                resp = httpx.get(url_match.group(0), timeout=10.0, follow_redirects=True)
                found_ids = re.findall(r'"card_id"\s*:\s*"?(\d{6,10})"?', resp.text)
                found_ids = [cid for cid in found_ids
                             if cid in self.db.cards
                             and is_deck_card(self.db.cards[cid])]
                if len(found_ids) >= 30:
                    self.save_deck(f"web_deck_{int(time.time()) % 10000}", found_ids[:40])
                    return True
            except Exception:
                pass
        raw_ids = [cid for cid in re.findall(r"\b\d{4,10}\b", text)
                   if cid in self.db.cards and is_deck_card(self.db.cards[cid])]
        if len(raw_ids) == 40:
            self.save_deck(f"imported_{int(time.time()) % 10000}", raw_ids)
            return True
        return False

    def start_clipboard_watcher(self):
        def _watch():
            while True:
                cb = QApplication.clipboard()
                if cb:
                    cur = cb.text()
                    if cur and cur != self._last_clip:
                        self._last_clip = cur
                        if "shadowverse-wb.com" in cur and "deck" in cur:
                            self.import_from_text(cur)
                time.sleep(1.0)
        threading.Thread(target=_watch, daemon=True).start()

    def _auto_match_by_hand_locked(self, visible_card_ids: list[str]) -> list[dict]:
        obs = Counter(cid for cid in visible_card_ids if cid in self.db.cards)
        if obs and self.saved_decks:
            best_name, best_score = "", -1
            scores = []
            for name, deck_ids in self.saved_decks.items():
                deck_cnt = Counter(deck_ids)
                score = sum(min(qty, deck_cnt[cid])
                            for cid, qty in obs.items())
                scores.append(score)
                if score > best_score:
                    best_score, best_name = score, name
            # Step30: 對局中手牌誤辨識不得切換牌組；需至少
            # 命中 3 張且領先次名 2 張才 auto-match。
            # Step31 #4（僅文件化，門檻不變）：已知限制——兩套
            # 同職業高重疊構築時，手牌命中差常 <2，auto_match
            # 可能永遠不切換；此為刻意取捨（對局中誤切後果比
            # 不切嚴重，不切時沿用使用者手動設定的 active
            # deck）。高重疊牌組請手動切換；門檻放寬待實機
            # 誤辨識率/牌組重疊度資料再議。
            scores.sort(reverse=True)
            runner = scores[1] if len(scores) > 1 else 0
            if (best_score >= 3 and best_score - runner >= 2
                    and best_name != self.active_deck_name):
                self._set_active_deck_locked(best_name)
        return [self.db.cards[cid] for cid in self.active_deck_ids if cid in self.db.cards]

    def _get_remaining_self_deck_locked(self, hand_ids: list[str], seen_ids: list[str]) -> list[dict]:
        full_deck = self._auto_match_by_hand_locked(hand_ids)
        if not full_deck:
            pool = self.db.deck_cards()
            return (pool * 5)[:30]
        used = Counter(hand_ids + seen_ids)
        remaining = []
        for card in full_deck:
            cid = card["id"]
            if used[cid] > 0:
                used[cid] -= 1
            else:
                remaining.append(card)
        return remaining


CLASS_NAMES = {"1": "精靈", "2": "皇家", "3": "巫師", "4": "龍族",
               "5": "夜魔", "6": "主教", "7": "超越者"}


def infer_class_from_evidence(evidence, order=None):
    """由曝光卡職業證據推斷對手職業（Step 24 純函式）。

    evidence: {class_id: 張數}（中立 0 與無效 id 忽略）；
    order: 曝光順序的 class_id 清單（舊到新），同票時以
    最新曝光者勝。回傳 (class_id 或 "unknown", uncertain)：
    無證據回 unknown。Step 25C（Gemini 審查採納 3）改優勢
    制：winner 領先次名 >=2 張即解除 uncertain（如 3:1
    確定、2:1/同票仍不確定），單張雜訊不再永久標記；
    呼叫端須依 uncertain 標記，不可假裝確定。
    """
    counts = {}
    for cid, qty in (evidence or {}).items():
        cid = str(cid)
        try:
            qty = int(qty)
        except (TypeError, ValueError):
            continue
        if cid in CLASS_NAMES and qty > 0:
            counts[cid] = counts.get(cid, 0) + qty
    if not counts:
        return "unknown", False
    top = max(counts.values())
    tied = [cid for cid, qty in counts.items() if qty == top]
    if len(tied) == 1:
        winner = tied[0]
    else:
        winner = tied[0]
        for cid in reversed([str(c) for c in (order or [])]):
            if cid in tied:
                winner = cid
                break
    ranked = sorted(counts.values(), reverse=True)
    runner_up = ranked[1] if len(ranked) > 1 else 0
    uncertain = len(counts) > 1 and (top - runner_up) < 2
    return winner, uncertain


class OpponentBeliefTracker:
    """對手有界隱藏資源帳本與貝葉斯主流構築推斷器"""
    def __init__(self, card_db: CardDatabase):
        self.db = card_db
        self.all_archetypes: dict[str, list[dict]] = {}
        self.active_class_id: str = "unknown"  # Step 20: 未辨識不預設皇家
        # Step 24: 職業來源/不確定/曝光證據（徽章無模板時依
        # 曝光卡職業推斷並收斂 belief，不再停留在跨職業 prior）
        self.class_source: str | None = None
        self.class_uncertain: bool = False
        self.class_evidence: Counter = Counter()
        self._class_evidence_order: list[str] = []
        self.exposed_cards = Counter()
        # Step31（Gemini 審查 #2＋自發現 A）：對手未辨識格數與
        # token 職業證據計數須正式初始化並於新局歸零，否則
        # 跨局殘留（面板短暫顯示上一局未辨識數；同一 token
        # 第二局起不再貢獻職業證據）。
        self.opp_unidentified_count: int = 0
        self._token_exposed: Counter = Counter()
        self.known_hand_tokens: list[str] = []
        # Step 2: 上一 tick 對手場上卡計數，供曝光去重差分（見
        # observe_opponent_board 語意說明）。
        self._prev_board_counter: Counter = Counter()
        self.archetype_warnings: list[str] = []
        self._lock = threading.RLock()
        if os.path.exists(META_ARCHETYPES_PATH):
            # Step36：meta 損壞回退 .bak；皆壞則警告並用空構築
            # fallback，不再啟動 crash（與 brain 容錯一致）。
            try:
                raw_arch, _src = read_json_with_backup(
                    META_ARCHETYPES_PATH)
                if _src == "backup":
                    print("[Belief] 警告：meta_archetypes.json 損壞，"
                          "已改用備份 .bak，請重跑 build-meta")
            except (OSError, ValueError) as e:
                print(f"[Belief] 警告：meta_archetypes 無法讀取（{e}），"
                      "belief 改用 fallback，請重跑 build-meta")
                raw_arch = {}
            self.all_archetypes, self.archetype_warnings = \
                sanitize_archetypes(raw_arch, card_db)
            for w in self.archetype_warnings:
                print(f"[Belief] 構築清理：{w}")

    def _reset_for_new_match_locked(self, opp_class_id: str = "unknown"):
        # Step 1: 接受 "unknown"（職業未辨識）並保留，不臆測、不 KeyError；
        # get_posteriors 對未知職業回空清單、sample_hidden_pool 走 fallback。
        # Step 20: 無效/未辨識職業一律 unknown，不再預設 "2"（皇家）。
        # 舊預設使選單畫面也顯示 Clue Swordcraft 且單構築後驗=100%。
        if opp_class_id == "unknown" or opp_class_id in self.all_archetypes:
            self.active_class_id = opp_class_id
        else:
            self.active_class_id = "unknown"
        self.class_source = ("icon" if self.active_class_id != "unknown"
                             else None)
        self.class_uncertain = False
        evidence = getattr(self, "class_evidence", None)
        if evidence is None:
            self.class_evidence = Counter()
        else:
            evidence.clear()
        order = getattr(self, "_class_evidence_order", None)
        if order is None:
            self._class_evidence_order = []
        else:
            order.clear()
        self.exposed_cards.clear()
        # Step31 #2＋A：跨局歸零（getattr 防禦 __new__ 舊物件）
        self.opp_unidentified_count = 0
        token_exposed = getattr(self, "_token_exposed", None)
        if token_exposed is None:
            self._token_exposed = Counter()
        else:
            token_exposed.clear()
        self.known_hand_tokens.clear()
        # getattr 防禦:以 __new__ 建構的舊測試物件可能缺此欄位
        prev = getattr(self, "_prev_board_counter", None)
        if prev is None:
            self._prev_board_counter = Counter()
        else:
            prev.clear()

    def _ensure_class_state(self):
        """__new__ 舊測試物件缺 Step24 欄位時補齊。"""
        if getattr(self, "class_evidence", None) is None:
            self.class_evidence = Counter()
        if getattr(self, "_class_evidence_order", None) is None:
            self._class_evidence_order = []
        if not hasattr(self, "class_source"):
            self.class_source = None
        if not hasattr(self, "class_uncertain"):
            self.class_uncertain = False
        # Step31 #2＋A：__new__ 舊物件補齊跨局歸零欄位
        if not hasattr(self, "opp_unidentified_count"):
            self.opp_unidentified_count = 0
        if getattr(self, "_token_exposed", None) is None:
            self._token_exposed = Counter()

    def _apply_class_evidence_locked(self):
        """依曝光證據重算職業（多數/最新同票）並標記不確定。"""
        self._ensure_class_state()
        winner, uncertain = infer_class_from_evidence(
            self.class_evidence, self._class_evidence_order)
        if winner == "unknown":
            return
        # 與先前辨識職業衝突（徽章可能誤判或曝光誤辨識）：
        # 依證據多數/最新切換，但標記不確定；後續證據累計
        # 使 winner 領先次名 >=2（優勢制）時自動解除。
        if (self.active_class_id not in ("unknown", winner)
                and self.class_source != "exposed_cards"):
            uncertain = True
        if winner != self.active_class_id:
            print(f"[Belief] 曝光卡推斷對手職業: "
                  f"{CLASS_NAMES.get(winner, winner)}"
                  f"（證據 {dict(self.class_evidence)}"
                  f"{'，有衝突證據' if uncertain else ''}）")
        self.active_class_id = winner
        self.class_source = "exposed_cards"
        self.class_uncertain = uncertain

    def _set_opp_class_locked(self, opp_class_id, source="icon") -> bool:
        """設定對手職業（徽章辨識用，Step 24/25C）。

        winner 職業已有 >=2 張曝光證據且與徽章不符時，不讓
        可能誤判的徽章覆蓋證據：保留證據職業並標記不確定。
        Step 25C（Gemini 審查採納 4）：以 winner 本身證據數
        判定，非證據總數——1:1 同票（總數 2）徽章仍可仲裁。
        其餘情況接受徽章結果；若已有衝突證據標記不確定。
        """
        self._ensure_class_state()
        cid = str(opp_class_id)
        if cid not in CLASS_NAMES:
            return False
        winner, _ = infer_class_from_evidence(
            self.class_evidence, self._class_evidence_order)
        winner_evidence = self.class_evidence.get(winner, 0)
        if (winner != "unknown" and winner != cid
                and winner_evidence >= 2):
            self.active_class_id = winner
            self.class_source = "exposed_cards"
            self.class_uncertain = True
            print(f"[Belief] 徽章職業 {cid} 與曝光證據多數 "
                  f"{winner} 不符，保留證據推斷並標記不確定")
            return False
        self.active_class_id = cid
        self.class_source = source
        self.class_uncertain = bool(
            winner != "unknown" and winner != cid)
        return True

    def set_opp_class(self, opp_class_id, source="icon") -> bool:
        with _obj_lock(self):
            return self._set_opp_class_locked(opp_class_id, source)

    def _record_opponent_card_locked(self, cid: str):
        """直接記錄一張新曝光的對手卡（法術/護符等非場上持續存在者用）。

        場上從者請改用 observe_opponent_board 做差分去重，勿每 tick
        重複呼叫本方法，否則同一張從者會被灌水至上限 3。
        Step 24：曝光卡職業非中立時累計職業證據並推斷
        opp_class（多數/最新同票，衝突標記不確定），使無徽章
        模板時 belief 也能由跨職業 prior 收斂到正確職業構築
        （實機主教對手曾停留在 Combo Forestcraft prior）。
        證據僅在曝光實際記錄成功（未達同名上限 3）時累計。
        """
        self._ensure_class_state()
        # 衍生物曝光不提供構築資訊（不在任何牌組內），不記錄，
        # 否則所有構築同等受罰、後驗被無資訊事件稀釋。
        # Step30: 衍生物不進構築似然，但職業仍為證據。
        if (cid and cid in self.db.cards
                and not is_deck_card(self.db.cards[cid])):
            try:
                token_class = int(
                    self.db.cards[cid].get("class_id", 0) or 0)
            except (TypeError, ValueError):
                token_class = 0
            # Step31 A：_token_exposed 已由 __init__/reset/
            # _ensure_class_state 保證存在並跨局歸零；每 cid
            # 上限 3 次計入職業證據，但不進 exposed_cards。
            if (str(token_class) in CLASS_NAMES
                    and self._token_exposed[cid] < 3):
                self._token_exposed[cid] += 1
                self.class_evidence[str(token_class)] += 1
                self._class_evidence_order.append(str(token_class))
                self._apply_class_evidence_locked()
            return
        if (cid and cid in self.db.cards
                and is_deck_card(self.db.cards[cid])
                and self.exposed_cards[cid] < 3):
            self.exposed_cards[cid] += 1
            if cid in self.known_hand_tokens:
                self.known_hand_tokens.remove(cid)
            try:
                card_class = int(
                    self.db.cards[cid].get("class_id", 0) or 0)
            except (TypeError, ValueError):
                card_class = 0
            if str(card_class) in CLASS_NAMES:
                self.class_evidence[str(card_class)] += 1
                self._class_evidence_order.append(str(card_class))
                self._apply_class_evidence_locked()

    def _observe_opponent_board_locked(self, board_ids) -> list[str]:
        """以場上計數差分記錄新出現的對手從者，回傳本次新記錄的 id 清單。

        語意（Step 2 去重）：
        - 同一張從者持續在場：後續 tick 差分為 0，不重複記錄。
        - 同名第二張進場：計數 +1，記錄一次。
        - 離場後再進場（中間至少一 tick 觀測到不在場）：視為新的
          曝光再記錄一次。回手再打出、或辨識閃爍（單 tick 漏辨識）
          都會被視為再進場而可能多記；exposed 上限 3 為最終防線。
        - board_ids 為空清單代表觀測到空場，會重置差分基準；
          呼叫端若「未觀測」應不要呼叫本方法（與空場語意不同）。
        """
        current = Counter(
            str(cid) for cid in (board_ids or [])
            if cid and str(cid) in self.db.cards
        )
        prev = getattr(self, "_prev_board_counter", None) or Counter()
        newly = []
        for cid, qty in current.items():
            delta = qty - prev.get(cid, 0)
            for _ in range(max(0, delta)):
                before = self.exposed_cards[cid]
                self._record_opponent_card_locked(cid)
                if self.exposed_cards[cid] > before:
                    newly.append(cid)
        self._prev_board_counter = current
        return newly

    def _deck_counter(self, arch: dict) -> Counter:
        """構築 deck_ids 計數快取（Step 17 熱路徑）。

        後驗計算原本每次重建 Counter(40 張)；構築 dict 在
        all_archetypes 中穩定，以 id(arch) 為鍵並保存參照防
        id 重用。回傳的 Counter 僅供讀取，呼叫端不可修改。
        """
        cache = getattr(self, "_deck_counter_cache", None)
        if cache is None:
            cache = self._deck_counter_cache = {}
        hit = cache.get(id(arch))
        if hit is not None and hit[0] is arch:
            return hit[1]
        counter = Counter(arch["deck_ids"])
        if len(cache) >= 256:
            cache.clear()
        cache[id(arch)] = (arch, counter)
        return counter

    def _variant_profile(self, arch: dict) -> dict:
        """arch 變體 profile 快取（Step 38）。

        sanitize 已寫 variant_model 摘要，但似然/抽樣需完整
        張數分布；以 id(arch) 快取並保存參照防 id 重用。
        未經 sanitize 的 arch（測試/舊資料）亦可即時推估。
        """
        cache = getattr(self, "_variant_profile_cache", None)
        if cache is None:
            cache = self._variant_profile_cache = {}
        hit = cache.get(id(arch))
        if hit is not None and hit[0] is arch:
            return hit[1]
        caps = {}
        db_cards = getattr(getattr(self, "db", None), "cards", {}) \
            or {}
        cids = set(str(c) for c in arch.get("deck_ids") or [])
        for var in arch.get("variants") or []:
            if isinstance(var, dict):
                cids |= set(str(c)
                            for c in var.get("deck_ids") or [])
        for cid in cids:
            if cid in db_cards:
                caps[cid] = deck_copy_cap(db_cards[cid])
        profile = build_variant_profile(arch, card_caps=caps)
        if len(cache) >= 256:
            cache.clear()
        cache[id(arch)] = (arch, profile)
        return profile

    def _get_posteriors_locked(self) -> list[tuple[dict, float]]:
        # Step 20: 職業 unknown 時跨職業聚合全部構築，無曝光
        # 證據時 top 僅為 prior 占比，不再因單一候選顯示 100%；
        # 曝光卡似然會自然收斂到正確職業。
        # Step 21 C1: unknown 時逐職業 prior 正規化——各職業
        # prior 總和不一（構築數/標定不同）時，直接全域正規化
        # 會讓 prior 總和大的職業在無證據時佔便宜。改為每職業
        # 等權（1/職業數）、職業內依 prior 占比分配。arch dict
        # 本身無 class_id 欄位，須迭代 all_archetypes.items()
        # 取得職業歸屬，不可讀 arch.get("class_id")。
        entries = []  # (arch, prior_weight, class_id)
        if self.active_class_id == "unknown":
            classes = [(cls_id, archs) for cls_id, archs
                       in self.all_archetypes.items() if archs]
            if not classes:
                return []
            class_weight = 1.0 / len(classes)
            for cls_id, archs in classes:
                priors = []
                for arch in archs:
                    try:
                        priors.append(max(
                            0.0, float(arch.get("prior", 1.0))))
                    except (TypeError, ValueError):
                        priors.append(0.0)
                prior_total = sum(priors)
                for arch, prior in zip(archs, priors):
                    share = (prior / prior_total if prior_total > 0
                             else 1.0 / len(archs))
                    entries.append((arch, class_weight * share, cls_id))
        else:
            for arch in self.all_archetypes.get(
                    self.active_class_id, []):
                try:
                    prior = max(0.0, float(arch.get("prior", 1.0)))
                except (TypeError, ValueError):
                    prior = 0.0
                entries.append((arch, prior, self.active_class_id))
        if not entries:
            return []
        # Step 38：變體不確定性似然（log 空間，避免 underflow）。
        # 表內核心/彈性卡依 inclusion 與張數分布計似然；表外
        # 同職業/中立卡視為 variant tech 不強烈排除（舊版一律
        # 0.015 罰則使後驗過度收斂）；表外其他職業卡仍重罰。
        card_classes = {}
        db_cards = getattr(getattr(self, "db", None), "cards", {}) \
            or {}
        for cid in self.exposed_cards:
            card = db_cards.get(cid) or {}
            if card.get("class_id") is not None:
                card_classes[cid] = card.get("class_id")
        log_weights = []
        for arch, prior_weight, cls_id in entries:
            if prior_weight <= 0:
                log_weights.append(-math.inf)
                continue
            log_lik = exposure_log_likelihood(
                self._variant_profile(arch), self.exposed_cards,
                card_classes=card_classes, arch_class_id=cls_id)
            log_weights.append(math.log(prior_weight) + log_lik)
        finite = [w for w in log_weights if math.isfinite(w)]
        if not finite:
            # prior 全為 0 等退化情況：均分，不假裝推斷
            share = 1.0 / len(entries)
            return [(arch, share) for arch, _w, _c in entries]
        peak = max(finite)
        weights = [math.exp(w - peak) if math.isfinite(w) else 0.0
                   for w in log_weights]
        total = sum(weights) or 1.0
        return [(arch, w / total)
                for (arch, _w, _c), w in zip(entries, weights)]

    # Step 14: 公開方法加鎖，背景 tick 與 Alt+S 推演不競態
    def reset_for_new_match(self, opp_class_id: str = "unknown"):
        with _obj_lock(self):
            return self._reset_for_new_match_locked(opp_class_id)

    def record_opponent_card(self, cid: str):
        with _obj_lock(self):
            return self._record_opponent_card_locked(cid)

    def observe_opponent_board(self, board_ids):
        with _obj_lock(self):
            return self._observe_opponent_board_locked(board_ids)

    def get_posteriors(self):
        with _obj_lock(self):
            return self._get_posteriors_locked()

    def sample_hidden_pool(self):
        with _obj_lock(self):
            return self._sample_hidden_pool_locked()

    def sample_hidden_pools(self, n: int) -> list:
        """一次抽 n 個隱藏池（Step 17：Alt+S 8 樹共用一次後驗）。

        原本 plan_turn_safe 每步對每棵樹各呼叫 sample_hidden_pool，
        後驗（含每構築似然）重算 8 次。批次版後驗只算一次、
        逐池依相同分布抽構築，分布語意不變。
        """
        with _obj_lock(self):
            posts = self._get_posteriors_locked()
            return [self._sample_hidden_pool_locked(posts)
                    for _ in range(max(0, int(n))) ]

    def snapshot_state(self) -> dict:
        """執行緒安全快照（diag/記牌器用，不暴露可變參照）。"""
        with _obj_lock(self):
            self._ensure_class_state()
            posts = self._get_posteriors_locked()
            top = max(posts, key=lambda x: x[1])[0] if posts else None
            variant = (profile_summary(self._variant_profile(top))
                       if top is not None else None)
            return {"active_class_id": self.active_class_id,
                    "class_source": self.class_source,
                    "class_uncertain": self.class_uncertain,
                    "class_evidence": dict(self.class_evidence),
                    "exposed_cards": dict(self.exposed_cards),
                    "known_hand_tokens": list(self.known_hand_tokens),
                    # Step 38：top 構築變體不確定性摘要（推估明示）
                    "variant": variant,
                    "variant_label": (variant or {}).get("label"),
                    "posteriors": [(a.get("name", "?"), round(p, 4))
                                   for a, p in posts]}

    def get_top_prediction_label(self) -> str:
        # Step 21 S5: 持鎖讀取（背景 tick 曝光更新與 UI/overlay
        # 讀 label 不競態；_get_posteriors_locked 假設已持鎖）。
        with _obj_lock(self):
            posts = self._get_posteriors_locked()
            if not posts:
                # Step 24: 職業已知但無該職業構築資料時明示，
                # 不顯示其他職業 prior 冒充推斷。
                if self.active_class_id in CLASS_NAMES:
                    return (f"{CLASS_NAMES[self.active_class_id]}"
                            "（無構築資料）")
                return "未知構築"
            top_arch, prob = max(posts, key=lambda x: x[1])
            suffix = ("，職業不確定"
                      if getattr(self, "class_uncertain", False)
                      else "")
            # Step 38：標示變體不確定性，避免把單一代表構築
            # 後驗誤讀為確定牌表（推估來源明示）。
            variant_label = profile_summary(
                self._variant_profile(top_arch)).get("label")
            if variant_label:
                suffix += f"，{variant_label}"
            if not sum(self.exposed_cards.values()):
                return (f"{top_arch['name']} "
                        f"(prior {round(prob * 100, 1)}%，未曝光"
                        f"{suffix})")
            return (f"{top_arch['name']} "
                    f"({round(prob * 100, 1)}%{suffix})")

    def _sample_hidden_pool_locked(self, posts=None) -> list[dict]:
        if posts is None:
            posts = self._get_posteriors_locked()
        try:
            cls = int(self.active_class_id)
        except (TypeError, ValueError):
            cls = None
        # Step36：fallback 懶建——舊版每池先掃全卡池建 fallback，
        # 多數池根本不用（Alt+S 每步 8 池全掃）。僅無後驗或
        # 缺張補抽時才建，且依職業快取（卡池物件不變時重用）。
        def _fallback():
            cache = getattr(self, "_fallback_cache", None)
            if cache is None:
                cache = self._fallback_cache = {}
            key = (id(self.db), cls)
            hit = cache.get(key)
            if hit is None or hit[0] is not self.db:
                cards = self.db.deck_cards(class_id=cls) * 4
                cache.clear()
                cache[key] = (self.db, cards)
                return cards
            return hit[1]
        if not posts:
            return _fallback()
        archs, probs = zip(*posts)
        chosen = np.random.choice(archs, p=probs)
        # Step 38：抽一份 variant 構築而非固定代表牌表——有
        # empirical variants 抽真實變體，否則依 inclusion/
        # 張數分布抽核心與彈性位；曝光卡條件化保留。ISMCTS
        # 8 樹因此面對變體分布，不再假設對手牌表確定。
        caps = {cid: deck_copy_cap(self.db.cards[cid])
                for cid in set(chosen.get("deck_ids") or [])
                if cid in self.db.cards}
        sampled = sample_variant_counts(
            chosen, profile=self._variant_profile(chosen),
            rng=random, exposed=self.exposed_cards,
            card_caps=caps)
        rem_cnt = Counter(sampled)
        for cid, qty in self.exposed_cards.items():
            if rem_cnt[cid] > 0:
                rem_cnt[cid] = max(0, rem_cnt[cid] - qty)

        pool = [self.db.cards[tid] for tid in self.known_hand_tokens if tid in self.db.cards]
        for cid, qty in rem_cnt.items():
            if cid in self.db.cards:
                pool.extend([self.db.cards[cid]] * qty)
        # 彈性位缺額先以構築卡池內多帶補齊（variant 可能多帶
        # 核心/彈性卡或帶 flex 替代卡），不掃全卡池（保留
        # Step36 fallback 懶建）；仍不足才以同職業/中立組牌
        # 池隨機補抽，代表未知 tech/彈性替代。
        missing = 40 - len(pool)
        if missing > 0:
            profile_cards = self._variant_profile(chosen).get(
                "cards") or {}
            pool_counts = Counter(
                str(c.get("id")) for c in pool
                if isinstance(c, dict))
            candidates = [
                cid for cid in profile_cards
                if cid in self.db.cards]
            candidates.sort(
                key=lambda cid: (
                    profile_cards[cid].get("p_include", 0)
                    + random.random() * 0.2),
                reverse=True)
            for cid in candidates:
                if missing <= 0:
                    break
                card = self.db.cards[cid]
                room = deck_copy_cap(card) \
                    - pool_counts.get(cid, 0) \
                    - self.exposed_cards.get(cid, 0)
                take = max(0, min(room, missing))
                if take:
                    pool.extend([card] * take)
                    pool_counts[cid] += take
                    missing -= take
        if missing > 0:
            fallback = _fallback()
            if fallback:
                pool_counts = Counter(
                    str(c.get("id")) for c in pool
                    if isinstance(c, dict))
                candidates = list(dict.fromkeys(
                    str(c.get("id")) for c in fallback
                    if isinstance(c, dict) and c.get("id")))
                random.shuffle(candidates)
                for cid in candidates:
                    if missing <= 0:
                        break
                    card = self.db.cards.get(cid)
                    if card is None:
                        continue
                    room = deck_copy_cap(card) \
                        - pool_counts.get(cid, 0)
                    take = max(0, min(room, missing))
                    if take:
                        pool.extend([card] * take)
                        pool_counts[cid] += take
                        missing -= take
                # 小卡池補不滿時退回舊循環補齊（僅供推演規模）
                if missing > 0:
                    pool.extend(fallback[i % len(fallback)]
                                for i in range(missing))
        return pool if pool else _fallback()
