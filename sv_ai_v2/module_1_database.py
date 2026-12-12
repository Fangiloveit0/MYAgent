import os
import re
import json
import time
from html import unescape
from html.parser import HTMLParser
from io import BytesIO
from urllib.parse import urljoin
import cv2
import httpx
import numpy as np
from PIL import Image
import imagehash
from config import CARDS_DB_PATH, DATA_DIR, META_ARCHETYPES_PATH, ITEM_DIM

KEYWORD_MAP = {
    "疾馳": "storm",
    "突進": "rush",
    "守護": "ward",
    "必殺": "bane",
    "吸血": "drain",
    "潛行": "ambush",
    "威壓": "intimidate",
}


# 中央插畫裁切比例（x1, y1, x2, y2）：建庫（官網卡圖）、calibrator
# 實戰錄製與實戰辨識 identify_crop 必須共用同一裁切，否則 pHash
# 系統性不一致（Step 1 盤點 #3）。避開費用圓圈（左上）與攻防徽章
# （左下/右下），只取插畫主體。
ART_CROP_FRACTIONS = (0.18, 0.22, 0.82, 0.76)


def crop_art_region(rgb_image: Image.Image) -> Image.Image:
    """依 ART_CROP_FRACTIONS 裁切中央插畫區域（pHash 唯一入口）。"""
    w, h = rgb_image.size
    fx1, fy1, fx2, fy2 = ART_CROP_FRACTIONS
    return rgb_image.crop((int(w * fx1), int(h * fy1),
                           int(w * fx2), int(h * fy2)))


def compute_art_phash(rgb_image: Image.Image) -> str:
    """裁切中央純插畫區域計算 64-bit pHash，避開費用與攻防數值框。

    建庫、錄製、辨識三處皆經此函式，確保同一張卡在不同來源
    （官網卡圖 / 遊戲畫面裁切）得到可比對的雜湊。
    """
    return str(imagehash.phash(crop_art_region(rgb_image), hash_size=8))


# --- 官網卡片資料解析（純函式，離線可測）---
# 查證結論（2026-12-12，詳見 STEP3_REPORT.md）：
# - Deck Portal 卡片圖鑑頁存在：shadowverse-wb.com/<lang>/deck/cardslist/
#   （英文版經搜尋索引與實際抓取確認；頁面為 JS 渲染，靜態 HTML
#   不含卡片資料，XHR JSON 端點未見公開文件，未驗證）。
# - 本檔欄位名（card_id / card_name / char_type / clan / skill_disc /
#   evo_skill_disc / cost / atk / life）與舊版 Shadowverse Portal
#   （shadowverse-portal.com/api/v1/cards）公開文件逐一吻合，char_type
#   1=從者 2=護符 3=倒數護符 4=法術亦同；WB 是否沿用相同欄位
#   未驗證，故解析層同時容忍多種別名與型別，攔截到封包時盡量解析，
#   解析不到的欄位以預設值填入並保留 raw 供事後核對。
# - 圖片 URL：舊版格式為 shadowverse-portal.com/image/card/<lang>/
#   C_<card_id>.png；payload 自帶 URL 時使用，不臆測組裝。
# Step 4 實機查證（2026-12-12，使用者跑 crawl 未攔到 JSON 封包後
# 以瀏覽器查證官網 Deck Portal）：
# - cardslist 載入後 URL 改寫為 ?page=1&class=0,1,...,7&cost=0,...,10
#   （逗號多選，與原假設一致）；共 887 張、每頁 30 張、30 頁；
#   分頁/篩選為前端原地更新（非整頁跳轉）。
# - 卡片詳情連結：/<lang>/deck/cardslist/card/?card_id=10461210
# - 卡圖 URL：https://shadowverse-wb.com/uploads/card_image/eng/card/
#   <32 位 hex>.png（英文版實測；cht 版路徑未驗證，故卡圖一律取
#   DOM/payload 實際出現的 URL，不自行組裝）。
# - XHR endpoint 仍未確認：資料可能是 HTML fragment 或非 JSON
#   content-type，導致 Step 3 的攔截條件（JSON + URL 含 card）漏接。
#   Step 4 對策：放寬攔截 + 全量 network log 診斷 + DOM fallback。
CARD_LIST_URL_TEMPLATE = (
    "https://shadowverse-wb.com/cht/deck/cardslist/"
    "?page={page}&class=0,1,2,3,4,5,6,7&cost=0,1,2,3,4,5,6,7,8,9,10"
)
SITE_BASE_URL = "https://shadowverse-wb.com"
DEFAULT_CRAWL_LANG = "cht"  # 技能文字需中文，compile_card_effects 正則為中文
CRAWL_NETWORK_LOG_PATH = os.path.join(DATA_DIR, "crawl_network_log.txt")
# 禮貌爬取預設值：頁面間隔、詳情頁間隔、單頁失敗重試上限
CRAWL_PAGE_DELAY_SEC = 1.0
CRAWL_DETAIL_DELAY_SEC = 0.8
CRAWL_MAX_RETRIES = 2


def build_card_list_url(page: int, lang: str = DEFAULT_CRAWL_LANG,
                        classes=None, costs=None) -> str:
    """組裝 cardslist 分頁 URL（純函式）。

    參數格式經實機查證：page=N&class=逗號多選&cost=逗號多選。
    classes 預設 0-7（中立+七職業），costs 預設 0-10。
    """
    if classes is None:
        classes = range(0, 8)
    if costs is None:
        costs = range(0, 11)
    class_part = ",".join(str(c) for c in classes)
    cost_part = ",".join(str(c) for c in costs)
    return (f"{SITE_BASE_URL}/{lang}/deck/cardslist/"
            f"?page={int(page)}&class={class_part}&cost={cost_part}")


def build_card_detail_url(card_id, lang: str = DEFAULT_CRAWL_LANG) -> str:
    """組裝卡片詳情頁 URL（純函式，格式經實機查證）。"""
    return (f"{SITE_BASE_URL}/{lang}/deck/cardslist/card/"
            f"?card_id={card_id}")

CHAR_TYPE_MAP = {1: "follower", 2: "amulet", 3: "amulet", 4: "spell"}
_TYPE_ALIASES = {
    "follower": "follower", "amulet": "amulet", "spell": "spell",
    "從者": "follower", "護符": "amulet", "法術": "spell",
}


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


_STATIC_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg",
                ".css", ".js", ".woff", ".woff2", ".ttf", ".ico")


def is_card_payload_url(url: str, content_type: str = "") -> bool:
    """判斷攔截到的回應是否值得嘗試解析卡片資料（純函式）。

    Step 4 放寬（實機未攔到 JSON，資料可能是 HTML fragment 或
    非 JSON content-type）：
    - 靜態資源副檔名一律排除。
    - URL 含 cardslist（列表/詳情頁或其 XHR）且 content-type 為
      json/text/html/javascript（或未提供）→ 嘗試解析。
    - URL 含 card 且 content-type 為 json 或 text（html 除外，
      避免把一般 card 頁面誤判；cardslist html 已由上一條涵蓋）
      → 嘗試解析。
    解析成敗由 try_parse_card_payload 判定並記錄原因，不在此臆測。
    """
    lowered = (url or "").lower()
    path = lowered.split("?")[0]
    if any(path.endswith(ext) for ext in _STATIC_EXTS):
        return False
    ct = (content_type or "").lower()
    if "cardslist" in lowered:
        return (not ct or "json" in ct or "text" in ct
                or "javascript" in ct)
    if "card" not in lowered:
        return False
    if "json" in ct:
        return True
    return "text" in ct and "html" not in ct


def extract_card_items(payload) -> list:
    """從各種可能的封包形狀抽出卡片 dict 清單（純函式）。

    支援：list 本身、{"cards": [...]}、{"data": {"cards": [...]}}、
    {"data": [...]}、{"data": {"deck": {"cards": [...]}}}（舊版
    portal deck 端點形狀）。抽不到回空清單，不 raise。
    """
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []
    candidates = [
        payload.get("cards"),
        (payload.get("data") or {}).get("cards")
        if isinstance(payload.get("data"), dict) else None,
        payload.get("data") if isinstance(payload.get("data"), list) else None,
        ((payload.get("data") or {}).get("deck") or {}).get("cards")
        if isinstance(payload.get("data"), dict) else None,
    ]
    for cand in candidates:
        if isinstance(cand, list) and cand:
            return [x for x in cand if isinstance(x, dict)]
    return []


def parse_raw_card(raw: dict, phash_str: str = "") -> dict | None:
    """把一筆官網原始卡片資料轉為內部 cards.json 格式（純函式）。

    欄位別名容忍：id/card_id、name/card_name、hp/life、
    class_id/clan、type 字串或 char_type 數字。無 id 回 None。
    """
    if not isinstance(raw, dict):
        return None
    cid = str(raw.get("card_id") or raw.get("id") or "").strip()
    if not cid:
        return None
    skill_text = " ".join(
        str(raw.get(k) or "") for k in ("skill_disc", "evo_skill_disc")
    ).strip() or str(raw.get("raw_text") or raw.get("skill") or "")
    raw_type = raw.get("type")
    if isinstance(raw_type, str) and raw_type.lower() in _TYPE_ALIASES:
        c_type = _TYPE_ALIASES[raw_type.lower()]
    elif raw_type in _TYPE_ALIASES:
        c_type = _TYPE_ALIASES[raw_type]
    else:
        c_type = CHAR_TYPE_MAP.get(_safe_int(raw.get("char_type"), 1),
                                   "follower")
    target, effects = compile_card_effects(skill_text, c_type)
    return {
        "id": cid,
        "name": raw.get("card_name") or raw.get("name") or f"Card_{cid}",
        "class_id": _safe_int(raw.get("clan", raw.get("class_id")), 0),
        "cost": _safe_int(raw.get("cost"), 1),
        "atk": _safe_int(raw.get("atk"), 0),
        "hp": _safe_int(raw.get("life", raw.get("hp")), 0),
        "type": c_type,
        "target": target,
        "phash": phash_str,
        "keywords": [v for k, v in KEYWORD_MAP.items() if k in skill_text],
        "effects": effects,
        "raw_text": skill_text,
    }


def card_image_url(raw: dict) -> str:
    """取 payload 自帶的卡圖 URL；無則回空字串（不臆測組裝）。"""
    if not isinstance(raw, dict):
        return ""
    for key in ("card_image_url", "image_url", "image", "img_url"):
        value = raw.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value
    return ""


# --- DOM fallback 解析（純函式，離線 fixture 可測）---
# 詳情頁實際 HTML 結構未知，解析採寬容策略：多種 selector/文字
# 模式依序嘗試，抓不到的欄位留空並列入 missing_fields 統計，
# 不臆測數值。拿到 network log / 實際 HTML 後再定版 selector。

_CARD_ID_RE = re.compile(r"card_id=(\d+)")
_CARD_IMAGE_RE = re.compile(
    r"https?://[^\s\"'<>]+/uploads/card_image/[^\s\"'<>]+\.(?:png|jpg|webp)",
    re.IGNORECASE)


class _AnchorImageParser(HTMLParser):
    """收集 <a href=...card_id=...> 及其內含 <img>（src/alt）。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors = []       # [{href, title, imgs:[{src,alt}], text}]
        self.loose_images = []  # 不在卡片連結內的卡圖
        self._current = None

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "a":
            self._current = {"href": attr.get("href", ""),
                             "title": attr.get("title", ""),
                             "imgs": [], "text_parts": []}
        elif tag == "img":
            img = {"src": attr.get("src") or attr.get("data-src") or "",
                   "alt": attr.get("alt", "")}
            if self._current is not None:
                self._current["imgs"].append(img)
            elif img["src"]:
                self.loose_images.append(img)

    def handle_data(self, data):
        if self._current is not None and data.strip():
            self._current["text_parts"].append(data.strip())

    def handle_endtag(self, tag):
        if tag == "a" and self._current is not None:
            self.anchors.append(self._current)
            self._current = None


def parse_card_list_dom(html_text: str, base_url: str = SITE_BASE_URL) -> list:
    """從 cardslist 列表頁 HTML 擷取卡片清單（純函式）。

    回傳 [{card_id, detail_url, card_image_url, name}]，依 card_id
    去重保序。name 取連結 title / img alt / 連結文字（可能為空）。
    卡圖優先取連結內 img，其次以出現順序配對連結外的卡圖 URL。
    """
    if not html_text:
        return []
    parser = _AnchorImageParser()
    try:
        parser.feed(html_text)
    except Exception:
        pass
    cards, seen = [], set()
    for anchor in parser.anchors:
        m = _CARD_ID_RE.search(anchor["href"] or "")
        if not m:
            continue
        cid = m.group(1)
        if cid in seen:
            continue
        seen.add(cid)
        img_url, name = "", anchor["title"].strip()
        for img in anchor["imgs"]:
            if img["src"] and not img_url:
                img_url = urljoin(base_url, img["src"])
            if img["alt"].strip() and not name:
                name = img["alt"].strip()
        if not name and anchor["text_parts"]:
            name = anchor["text_parts"][0]
        cards.append({
            "card_id": cid,
            "detail_url": urljoin(base_url, anchor["href"]),
            "card_image_url": img_url,
            "name": name,
        })
    # 連結內沒抓到卡圖時，以文件順序的卡圖 URL 補配（寬容策略）
    loose = [urljoin(base_url, img["src"]) for img in parser.loose_images
             if "card_image" in img["src"]]
    if not loose:
        loose = _CARD_IMAGE_RE.findall(html_text)
    used = {c["card_image_url"] for c in cards if c["card_image_url"]}
    loose = [u for u in loose if u not in used]
    for card in cards:
        if not card["card_image_url"] and loose:
            card["card_image_url"] = loose.pop(0)
    return cards


_CLASS_NAME_MAP = {
    "中立": 0, "neutral": 0,
    "精靈": 1, "elf": 1, "forestcraft": 1,
    "皇家": 2, "royal": 2, "swordcraft": 2,
    "巫師": 3, "witch": 3, "runecraft": 3,
    "龍族": 4, "dragon": 4, "dragoncraft": 4,
    "闇影": 5, "夢魘": 5, "nightmare": 5, "abysscraft": 5,
    "主教": 6, "bishop": 6, "havencraft": 6,
    "超越者": 7, "nemesis": 7, "portalcraft": 7,
}


class _TextExtractor(HTMLParser):
    """抽出可見文字行與 h1/title（略過 script/style）。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines = []
        self.headings = []
        self._skip = 0
        self._heading = None

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in ("h1", "title"):
            self._heading = []

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1
        elif tag in ("h1", "title") and self._heading is not None:
            text = " ".join(self._heading).strip()
            if text:
                self.headings.append(text)
            self._heading = None

    def handle_data(self, data):
        if self._skip:
            return
        text = data.strip()
        if not text:
            return
        self.lines.append(text)
        if self._heading is not None:
            self._heading.append(text)


def _label_value(lines, labels):
    """找「標籤：值」或標籤下一行即值（寬容匹配）。"""
    for i, line in enumerate(lines):
        for label in labels:
            if line == label and i + 1 < len(lines):
                return lines[i + 1]
            m = re.match(rf"^{re.escape(label)}\s*[:：]?\s*(.+)$", line,
                         re.IGNORECASE)
            if m and m.group(1).strip() and m.group(1).strip() != line:
                return m.group(1).strip()
    return ""


def parse_card_detail_html(html_text: str, card_id) -> dict:
    """從卡片詳情頁 HTML 解析欄位（純函式，寬容解析）。

    回傳可直接餵 parse_raw_card 的 raw dict，外加 missing_fields
    （抓不到的欄位清單，供統計）。策略依序：
    1. 內嵌 JSON 欄位（card_name/cost/atk/life/skill_disc 等）；
    2. h1/title 卡名；3. 中英文標籤（費用/Cost、攻擊/Attack、
    生命/Life、類型/Type、職業/Class、技能/Skill）；
    4. 全文關鍵字（從者/護符/法術、職業名）與攻防「N/M」模式。
    """
    raw = {"card_id": str(card_id)}
    if not html_text:
        raw["missing_fields"] = ["name", "cost", "atk", "hp",
                                 "type", "class_id", "skill"]
        return raw

    # 1. 內嵌 JSON 欄位
    for key in ("card_name", "name", "skill_disc", "evo_skill_disc",
                "card_image_url"):
        m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', html_text)
        if m:
            try:
                raw[key] = json.loads(f'"{m.group(1)}"')
            except Exception:
                raw[key] = unescape(m.group(1))
    for key in ("cost", "atk", "life", "hp", "char_type", "clan"):
        m = re.search(rf'"{key}"\s*:\s*"?(\d+)"?', html_text)
        if m:
            raw[key] = int(m.group(1))
    img_m = _CARD_IMAGE_RE.search(html_text)
    if img_m and not raw.get("card_image_url"):
        raw["card_image_url"] = img_m.group(0)

    extractor = _TextExtractor()
    try:
        extractor.feed(html_text)
    except Exception:
        pass
    lines = extractor.lines
    full_text = "\n".join(lines)

    # 2. 卡名
    if not raw.get("card_name") and not raw.get("name"):
        for heading in extractor.headings:
            name = re.split(r"[|｜\-–—]", heading)[0].strip()
            if name and "shadowverse" not in name.lower():
                raw["card_name"] = name
                break

    # 3. 標籤值
    def _int_from(labels, *keys):
        if any(k in raw for k in keys):
            return
        value = _label_value(lines, labels)
        m = re.search(r"\d+", value or "")
        if m:
            raw[keys[0]] = int(m.group(0))

    _int_from(["費用", "消費PP", "Cost"], "cost")
    _int_from(["攻擊力", "攻擊", "Attack", "ATK"], "atk")
    _int_from(["生命值", "生命", "體力", "Life", "HP"], "life", "hp")
    if "atk" not in raw or ("life" not in raw and "hp" not in raw):
        m = re.search(r"(?:攻擊|攻防|ATK)[^\d]{0,6}(\d+)\s*/\s*(\d+)",
                      full_text, re.IGNORECASE)
        if m:
            raw.setdefault("atk", int(m.group(1)))
            raw.setdefault("life", int(m.group(2)))

    type_value = _label_value(lines, ["類型", "種類", "Type", "Card Type"])
    type_text = type_value or full_text
    for zh, en in (("從者", "follower"), ("護符", "amulet"),
                   ("法術", "spell")):
        if zh in type_text or en in type_text.lower():
            raw.setdefault("type", en)
            break

    class_value = _label_value(lines, ["職業", "Class"])
    class_text = (class_value or "").lower()
    for name, cid in _CLASS_NAME_MAP.items():
        if name in class_text:
            raw.setdefault("clan", cid)
            break
    if "clan" not in raw and class_value:
        m = re.search(r"\d+", class_value)
        if m:
            raw["clan"] = int(m.group(0))

    if not raw.get("skill_disc"):
        skill = _label_value(
            lines, ["技能", "能力", "卡片能力", "Skill", "Card Skill"])
        # 標籤值若只是短詞（多半誤抓），視為未抓到
        if skill and len(skill) >= 2:
            raw["skill_disc"] = skill

    missing = []
    if not raw.get("card_name") and not raw.get("name"):
        missing.append("name")
    if "cost" not in raw:
        missing.append("cost")
    if "atk" not in raw:
        missing.append("atk")
    if "life" not in raw and "hp" not in raw:
        missing.append("hp")
    if "type" not in raw and "char_type" not in raw:
        missing.append("type")
    if "clan" not in raw:
        missing.append("class_id")
    if not raw.get("skill_disc"):
        missing.append("skill")
    raw["missing_fields"] = missing
    return raw


def try_parse_card_payload(body_text: str, url: str = "") -> tuple:
    """嘗試從攔截到的 response body 解析卡片清單（純函式）。

    回傳 (items, error)：items 為 raw 卡片 dict 清單；失敗時
    items=[]、error 為原因字串（不吞掉，供 network log 記錄）。
    依序嘗試：JSON（extract_card_items）→ HTML fragment 的
    DOM 列表解析 → 內嵌 card_id 模式。
    """
    if body_text is None or not str(body_text).strip():
        return [], "empty body"
    text = str(body_text)
    try:
        items = extract_card_items(json.loads(text))
        if items:
            return items, ""
        json_note = "JSON 解析成功但抽不到卡片清單"
    except Exception as exc:
        json_note = f"JSON 解析失敗: {type(exc).__name__}: {exc}"
    dom_items = parse_card_list_dom(text, base_url=url or SITE_BASE_URL)
    if dom_items:
        return dom_items, ""
    if _CARD_ID_RE.search(text):
        ids = list(dict.fromkeys(_CARD_ID_RE.findall(text)))
        return [{"card_id": cid} for cid in ids], ""
    return [], json_note + "；DOM 解析亦無 card_id"


def format_network_log_entry(entry: dict) -> str:
    """格式化一筆 network log（純函式，tab 分隔單行）。

    欄位：status、content-type、解析結果註記、URL。URL 放最後，
    避免 query 中的特殊字元干擾前面欄位的解析。
    """
    status = entry.get("status", "")
    ct = (entry.get("content_type") or "").split(";")[0].strip() or "-"
    note = str(entry.get("note") or "-").replace("\t", " ").replace("\n", " ")
    return f"{status}\t{ct}\t{note}\t{entry.get('url', '')}"


def write_network_log(entries: list, path: str = CRAWL_NETWORK_LOG_PATH,
                      summary: str = "") -> str:
    """寫出 crawl network log（診斷用），回傳路徑。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [
        "# sv_ai_v2 crawl network log",
        "# 格式: status <TAB> content-type <TAB> 解析註記 <TAB> URL",
        f"# 共 {len(entries)} 筆 response",
    ]
    if summary:
        lines.append(f"# {summary}")
    lines += [format_network_log_entry(e) for e in entries]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def pending_card_ids(card_ids, existing_cards: dict,
                     detail: bool = False) -> list:
    """可中斷續跑：過濾掉已完成的 card_id（純函式）。

    - 非 detail 模式：已在資料庫者跳過。
    - detail 模式：已在資料庫且非列表 stub（source != dom_list
      且名稱非 Card_<id> 佔位）者跳過；stub 仍需補詳情。
    """
    pending = []
    for cid in card_ids:
        cid = str(cid)
        existing = (existing_cards or {}).get(cid)
        if existing is None:
            pending.append(cid)
        elif detail and (existing.get("source") == "dom_list"
                         or existing.get("name") == f"Card_{cid}"):
            pending.append(cid)
    return pending


def compile_card_effects(text: str, card_type: str) -> tuple[str, dict]:
    """基礎正則效果編譯（完整職業機制分支由 compile_effects_llm.py 覆寫寫入 effects_v2）"""
    effects = {
        "draw": 0, "dmg_face": 0, "dmg_follower": 0,
        "heal": 0, "ramp": 0, "buff_atk": 0, "buff_hp": 0, "sevo_face": 0
    }
    target = "none"

    if m := re.search(r"抽取(\d+)張卡片", text):
        effects["draw"] = int(m.group(1))
    if m := re.search(r"給予敵方主戰者(\d+)點傷害", text):
        effects["dmg_face"] = int(m.group(1))
    if m := re.search(r"給予1個敵方從者(\d+)點傷害", text):
        effects["dmg_follower"] = int(m.group(1))
        target = "opp_follower"
    elif m := re.search(r"給予敵方全體從者(\d+)點傷害", text):
        effects["dmg_follower"] = int(m.group(1))
    if m := re.search(r"回復自己的主戰者(\d+)點生命值", text):
        effects["heal"] = int(m.group(1))
    if "PP最大值+1" in text:
        effects["ramp"] = 1
    if m := re.search(r"給予1個自己的從者\+(\d+)/\+(\d+)", text):
        effects["buff_atk"] = int(m.group(1))
        effects["buff_hp"] = int(m.group(2))
        target = "my_follower"
    if m := re.search(r"超進化時[^。]*給予敵方主戰者(\d+)點傷害", text):
        effects["sevo_face"] = int(m.group(1))

    return target, effects


class CardDatabase:
    def __init__(self, db_path: str = CARDS_DB_PATH):
        self.db_path = db_path
        self.cards: dict[str, dict] = {}
        self.hash_index: list[tuple] = []
        if os.path.exists(db_path):
            self.load()

    def load(self):
        with open(self.db_path, "r", encoding="utf-8") as f:
            self.cards = json.load(f)
        self.hash_index = [
            (cid, imagehash.hex_to_hash(info["phash"]), info)
            for cid, info in self.cards.items()
            if info.get("phash")
        ]

    def save(self):
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.cards, f, ensure_ascii=False, indent=2)

    def card_to_feature_vector(self, card: dict) -> np.ndarray:
        """將單張卡片轉為 16 維正規化物理特徵向量，供 DeepSets 網路使用"""
        vec = np.zeros(ITEM_DIM, dtype=np.float32)
        kw = card.get("keywords", [])
        eff = card.get("effects", {})
        vec[0] = card.get("cost", 0) / 10.0
        vec[1] = card.get("atk", 0) / 12.0
        vec[2] = card.get("hp", 0) / 12.0
        vec[3] = 1.0 if card.get("type") == "follower" else 0.0
        vec[4] = 1.0 if "storm" in kw else 0.0
        vec[5] = 1.0 if "rush" in kw else 0.0
        vec[6] = 1.0 if "ward" in kw else 0.0
        vec[7] = 1.0 if "bane" in kw else 0.0
        vec[8] = 1.0 if "drain" in kw else 0.0
        vec[9] = eff.get("draw", 0) / 3.0
        vec[10] = eff.get("dmg_face", 0) / 8.0
        vec[11] = eff.get("dmg_follower", 0) / 8.0
        vec[12] = eff.get("heal", 0) / 8.0
        vec[13] = float(eff.get("ramp", 0))
        vec[14] = (eff.get("buff_atk", 0) + eff.get("buff_hp", 0)) / 8.0
        vec[15] = eff.get("sevo_face", 0) / 5.0
        return vec

    def create_starter_seed(self):
        """建立包含七職業代表機制與主流牌組原型的種子資料庫"""
        seeds = [
            {"id": "101101", "name": "迅捷劍士", "class_id": 2, "cost": 1, "atk": 1, "hp": 1, "type": "follower", "target": "none", "keywords": ["storm"], "effects": {}, "raw_text": "疾馳"},
            {"id": "101201", "name": "疾馳海盜", "class_id": 2, "cost": 2, "atk": 3, "hp": 1, "type": "follower", "target": "none", "keywords": ["storm"], "effects": {}, "raw_text": "疾馳"},
            {"id": "101202", "name": "戰術過牌", "class_id": 0, "cost": 2, "atk": 0, "hp": 0, "type": "spell", "target": "none", "keywords": [], "effects": {"draw": 2}, "raw_text": "抽取2張卡片。"},
            {"id": "101301", "name": "烈焰魔彈", "class_id": 3, "cost": 3, "atk": 0, "hp": 0, "type": "spell", "target": "opp_follower", "keywords": [], "effects": {"dmg_follower": 3}, "raw_text": "給予1個敵方從者3點傷害。"},
            {"id": "101302", "name": "龍之啟示", "class_id": 4, "cost": 3, "atk": 0, "hp": 0, "type": "spell", "target": "none", "keywords": [], "effects": {"ramp": 1}, "raw_text": "使自己的PP最大值+1。"},
            {"id": "101303", "name": "鋼鐵守護者", "class_id": 6, "cost": 3, "atk": 2, "hp": 4, "type": "follower", "target": "none", "keywords": ["ward"], "effects": {"heal": 2}, "raw_text": "守護 入場曲 回復自己的主戰者2點生命值。"},
            {"id": "101401", "name": "突進騎士", "class_id": 2, "cost": 4, "atk": 4, "hp": 3, "type": "follower", "target": "none", "keywords": ["rush"], "effects": {}, "raw_text": "突進"},
            {"id": "101501", "name": "致命暗殺者", "class_id": 5, "cost": 3, "atk": 2, "hp": 3, "type": "follower", "target": "none", "keywords": ["bane", "rush"], "effects": {}, "raw_text": "突進 必殺"},
            {"id": "101601", "name": "連擊妖精使", "class_id": 1, "cost": 2, "atk": 2, "hp": 2, "type": "follower", "target": "my_follower", "keywords": [], "effects": {"buff_atk": 2, "buff_hp": 1}, "raw_text": "入場曲 給予1個自己的從者+2/+1。"},
            {"id": "101701", "name": "終焉霸主龍", "class_id": 4, "cost": 7, "atk": 6, "hp": 6, "type": "follower", "target": "none", "keywords": ["storm", "ward"], "effects": {"dmg_face": 2, "sevo_face": 2}, "raw_text": "疾馳 守護 入場曲 給予敵方主戰者2點傷害。超進化時 給予敵方主戰者2點傷害。"},
            {"id": "101702", "name": "創造物核心", "class_id": 7, "cost": 5, "atk": 4, "hp": 5, "type": "follower", "target": "opp_follower", "keywords": ["ward"], "effects": {"dmg_follower": 4, "draw": 1}, "raw_text": "守護 入場曲 給予1個敵方從者4點傷害。抽取1張卡片。"},
        ]
        self.cards = {c["id"]: {**c, "phash": ""} for c in seeds}
        self.save()

        if not os.path.exists(META_ARCHETYPES_PATH):
            archetypes = {
                "2": [
                    {"name": "海盜快攻皇家", "prior": 0.65, "deck_ids": ["101101"]*3 + ["101201"]*3 + ["101401"]*3 + ["101202"]*3 + ["101303"]*28},
                    {"name": "中速協作皇家", "prior": 0.35, "deck_ids": ["101401"]*3 + ["101303"]*3 + ["101202"]*3 + ["101101"]*31},
                ],
                "4": [
                    {"name": "跳費疾馳龍族", "prior": 0.70, "deck_ids": ["101302"]*3 + ["101701"]*3 + ["101202"]*3 + ["101303"]*31},
                    {"name": "快攻臉龍", "prior": 0.30, "deck_ids": ["101101"]*3 + ["101201"]*3 + ["101701"]*3 + ["101401"]*31},
                ],
            }
            for cls_id in ["0", "1", "3", "5", "6", "7"]:
                archetypes.setdefault(cls_id, [
                    {"name": f"職業{cls_id}_主流構築A", "prior": 0.6, "deck_ids": ["101202"]*3 + ["101301"]*3 + ["101401"]*3 + ["101303"]*31},
                    {"name": f"職業{cls_id}_主流構築B", "prior": 0.4, "deck_ids": ["101101"]*3 + ["101501"]*3 + ["101702"]*3 + ["101303"]*31},
                ])
            with open(META_ARCHETYPES_PATH, "w", encoding="utf-8") as f:
                json.dump(archetypes, f, ensure_ascii=False, indent=2)
        print(f"[Database] 已初始化 {len(self.cards)} 張卡片與七職業原型庫")

    def _fetch_phash(self, http_client, img_url: str) -> str:
        """下載卡圖算中央插畫 pHash；失敗回空字串（不中斷建庫）。"""
        if not img_url:
            return ""
        try:
            r = http_client.get(img_url)
            if r.status_code == 200:
                return compute_art_phash(
                    Image.open(BytesIO(r.content)).convert("RGB"))
        except Exception:
            pass
        return ""

    def crawl_via_playwright(self, max_pages: int = 30,
                             detail: bool = False,
                             lang: str = DEFAULT_CRAWL_LANG,
                             page_delay: float = CRAWL_PAGE_DELAY_SEC,
                             detail_delay: float = CRAWL_DETAIL_DELAY_SEC,
                             log_path: str = CRAWL_NETWORK_LOG_PATH):
        """爬取官網全卡池（Step 4：攔截放寬 + 診斷 log + DOM fallback）。

        流程：
        1. 逐頁開啟 cardslist（page=1..max_pages，參數格式經實機
           查證），記錄所有 response 到 network log（診斷 endpoint），
           對候選封包嘗試解析（JSON / HTML fragment / DOM），
           解析失敗原因寫入 log，不吞掉。
        2. 攔不到封包時改用 DOM fallback：從列表頁 DOM 擷取
           card_id + 卡圖 URL 建庫（名稱可能為空、數值為預設）。
        3. detail=True 時再逐張開啟詳情頁補卡名/費用/攻防/類型/
           職業/技能（887 張耗時長，故為可選；預設只抓列表+卡圖）。
        禮貌爬取：頁面/詳情間延遲、失敗重試上限、可中斷續跑
        （已完成 card_id 跳過，detail 進度定期存檔，Ctrl+C 存檔後結束）。
        完全抓不到任何卡片時明確警告並退回種子卡池。
        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("[Database] 未安裝 playwright，改用種子卡池。")
            self.create_starter_seed()
            return

        network_entries = []   # 診斷 log：所有 response
        captured = {}          # card_id -> raw（封包解析結果，欄位最完整）
        dom_cards = {}         # card_id -> raw（DOM 列表擷取）

        def handle_response(response):
            headers = getattr(response, "headers", {}) or {}
            ct = headers.get("content-type", "")
            entry = {"status": getattr(response, "status", ""),
                     "content_type": ct, "url": response.url, "note": "-"}
            network_entries.append(entry)
            if not is_card_payload_url(response.url, ct):
                return
            try:
                body = response.text()
            except Exception as exc:
                entry["note"] = f"讀取 body 失敗: {type(exc).__name__}: {exc}"
                return
            items, error = try_parse_card_payload(body, url=response.url)
            if error:
                entry["note"] = f"候選封包解析失敗: {error}"
                return
            new_count = 0
            for item in items:
                cid = str(item.get("card_id") or item.get("id") or "")
                if cid and cid not in captured:
                    captured[cid] = item
                    new_count += 1
            entry["note"] = (f"解析出 {len(items)} 張卡片"
                             f"（新增 {new_count} 張）")

        def goto_with_retry(page, url):
            last_exc = None
            for attempt in range(CRAWL_MAX_RETRIES + 1):
                try:
                    page.goto(url, wait_until="networkidle", timeout=30000)
                    page.wait_for_timeout(400)
                    return True
                except Exception as exc:
                    last_exc = exc
                    if attempt < CRAWL_MAX_RETRIES:
                        time.sleep(1.0 + attempt)
            print(f"[Database] 頁面載入失敗（已重試 {CRAWL_MAX_RETRIES} 次）"
                  f": {url}（{type(last_exc).__name__}: {last_exc}）")
            return False

        interrupted = False
        with sync_playwright() as p, httpx.Client(timeout=15.0) as http_client:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.on("response", handle_response)
            try:
                # --- 1+2. 列表頁：封包攔截 + DOM 擷取 ---
                for page_idx in range(1, max_pages + 1):
                    prev_total = len(captured) + len(dom_cards)
                    url = build_card_list_url(page_idx, lang=lang)
                    if not goto_with_retry(page, url):
                        if page_idx == 1:
                            break
                        continue
                    try:
                        html_text = page.content()
                    except Exception:
                        html_text = ""
                    for item in parse_card_list_dom(html_text,
                                                    base_url=url):
                        dom_cards.setdefault(item["card_id"], item)
                    total = len(captured) + len(dom_cards)
                    print(f"[Database] 第 {page_idx} 頁完成，累計封包 "
                          f"{len(captured)} 張、DOM {len(dom_cards)} 張")
                    if total == prev_total and page_idx > 1:
                        print("[Database] 本頁無新卡片，停止翻頁。")
                        break
                    if page_idx < max_pages and page_delay > 0:
                        time.sleep(page_delay)

                # 合併來源：封包欄位優先，DOM 補卡圖/名稱
                merged = {}
                for cid, item in dom_cards.items():
                    merged[cid] = {**item, "source": "dom_list"}
                for cid, item in captured.items():
                    base = merged.get(cid, {})
                    merged[cid] = {**base, **item,
                                   "card_image_url":
                                       card_image_url(item)
                                       or base.get("card_image_url", ""),
                                   "source": "payload"}

                # --- 寫入列表/封包結果（續跑：已完成者跳過）---
                added = 0
                todo = pending_card_ids(merged.keys(), self.cards,
                                        detail=detail)
                for cid in todo:
                    raw = merged[cid]
                    existing = self.cards.get(cid)
                    phash_str = (existing or {}).get("phash", "")
                    if not phash_str:
                        phash_str = self._fetch_phash(
                            http_client, card_image_url(raw)
                            or raw.get("card_image_url", ""))
                    parsed = parse_raw_card(raw, phash_str)
                    if parsed is None:
                        continue
                    parsed["source"] = raw.get("source", "")
                    parsed["image_url"] = (card_image_url(raw)
                                           or raw.get("card_image_url", ""))
                    self.cards[cid] = parsed
                    added += 1
                if added:
                    self.save()
                print(f"[Database] 列表階段完成：共 {len(merged)} 張，"
                      f"本次寫入 {added} 張，資料庫共 {len(self.cards)} 張。")

                # --- 3. 詳情頁（可選）---
                if detail and merged:
                    targets = pending_card_ids(merged.keys(), self.cards,
                                               detail=True)
                    # 上面剛寫入的 stub 也在 targets 內，逐張補詳情
                    missing_stats = {}
                    done = 0
                    print(f"[Database] 詳情模式：待補 {len(targets)} 張"
                          f"（每張間隔 {detail_delay} 秒，可 Ctrl+C 中斷續跑）")
                    for cid in targets:
                        url = build_card_detail_url(cid, lang=lang)
                        if goto_with_retry(page, url):
                            try:
                                detail_raw = parse_card_detail_html(
                                    page.content(), cid)
                            except Exception as exc:
                                detail_raw = {"card_id": cid,
                                              "missing_fields": ["all"]}
                                print(f"[Database] 詳情解析失敗 {cid}: {exc}")
                            for field in detail_raw.get("missing_fields", []):
                                missing_stats[field] = \
                                    missing_stats.get(field, 0) + 1
                            existing = self.cards.get(cid, {})
                            phash_str = existing.get("phash", "")
                            if not phash_str:
                                phash_str = self._fetch_phash(
                                    http_client,
                                    detail_raw.get("card_image_url", "")
                                    or existing.get("image_url", ""))
                            parsed = parse_raw_card(detail_raw, phash_str)
                            if parsed is not None:
                                parsed["source"] = "detail"
                                parsed["image_url"] = (
                                    detail_raw.get("card_image_url", "")
                                    or existing.get("image_url", ""))
                                self.cards[cid] = parsed
                        done += 1
                        if done % 30 == 0:
                            self.save()
                            print(f"[Database] 詳情進度 {done}/{len(targets)}"
                                  f"（已存檔）")
                        if detail_delay > 0:
                            time.sleep(detail_delay)
                    self.save()
                    if missing_stats:
                        print(f"[Database] 詳情欄位缺漏統計: {missing_stats}"
                              "（結構未定版，請提供 network log 與"
                              "一張詳情頁 HTML 供校準 selector）")
                elif merged:
                    print("[Database] 目前僅抓列表+卡圖：卡名可能為空、"
                          "費用/攻防/技能為預設值。需要完整數值請加 "
                          "--detail 重跑（887 張詳情頁，耗時較長，"
                          "可中斷續跑）。")
            except KeyboardInterrupt:
                interrupted = True
                self.save()
                print("[Database] 已中斷，進度已存檔；重跑 crawl 會跳過"
                      "已完成卡片續跑。")
            finally:
                browser.close()

        summary = (f"封包解析 {len(captured)} 張、DOM 列表 "
                   f"{len(dom_cards)} 張、資料庫共 {len(self.cards)} 張"
                   + ("（中斷）" if interrupted else ""))
        try:
            write_network_log(network_entries, path=log_path,
                              summary=summary)
            print(f"[Database] network log 已寫入 {log_path}"
                  f"（{len(network_entries)} 筆 response）；"
                  "若結果不如預期，請把這個檔案提供給開發者定版 endpoint。")
        except Exception as exc:
            print(f"[Database] network log 寫入失敗: {exc}")

        if not captured and not dom_cards:
            print("[Database] 警告：封包與 DOM 皆未抓到任何卡片"
                  "（見 network log），改用種子卡池。")
            if not self.cards:
                self.create_starter_seed()
            return
        self.save()
        self.load()
        print(f"[Database] 全卡池建庫完成，共 {len(self.cards)} 張卡片。")

    def identify_crop(self, bgr_crop: np.ndarray, max_dist: int = 10) -> dict | None:
        if not self.hash_index or bgr_crop is None or bgr_crop.size == 0:
            return None
        pil_img = Image.fromarray(cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB))
        # 與建庫/錄製共用中央插畫裁切（Step 3 pHash 一致性修正）：
        # 舊版對整圖算 phash，與 compute_art_phash 系統性不一致。
        target_hash = imagehash.hex_to_hash(compute_art_phash(pil_img))
        best_card, best_dist = None, max_dist + 1
        for _, db_hash, info in self.hash_index:
            dist = target_hash - db_hash
            if dist < best_dist:
                best_dist = dist
                best_card = info
        return best_card
