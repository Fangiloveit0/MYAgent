import os
import re
import json
import time
import unicodedata
from html import unescape
from html.parser import HTMLParser
from io import BytesIO
from urllib.parse import parse_qs, urljoin, urlparse
import cv2
import httpx
import numpy as np
from PIL import Image
import imagehash
from config import CARDS_DB_PATH, DATA_DIR, META_ARCHETYPES_PATH, ITEM_DIM
from io_utils import atomic_write_json, read_json_with_backup
from effect_features import (branches_fingerprint,
                             hand_category_channels)

KEYWORD_MAP = {
    "疾馳": "storm",
    "突進": "rush",
    "守護": "ward",
    "必殺": "bane",
    "吸血": "drain",
    "潛行": "ambush",
    "潛伏": "ambush",
    "威壓": "intimidate",
}


# --- 卡池區分（Step 6）---
# API 982 張含衍生物/相關卡（列表僅 887）：is_token 或
# deck_enabled_num==0 的卡不可組入牌組，必須排除於組牌池、
# belief 構築與訓練抽樣；但 pHash 辨識與模擬器召喚仍保留在
# self.cards 全池。舊格式/種子卡無此 metadata，視為可組牌。

def is_deck_card(card: dict) -> bool:
    """此卡能否組入 40 張牌組（純函式）。"""
    if not isinstance(card, dict):
        return False
    if card.get("is_token"):
        return False
    enabled = card.get("deck_enabled_num")
    if enabled is not None:
        try:
            return int(enabled) > 0
        except (TypeError, ValueError):
            return False
    return True


def deck_copy_cap(card: dict, max_copies: int = 3) -> int:
    """同名上限：min(通用上限, deck_enabled_num)；非組牌卡回 0。"""
    if not is_deck_card(card):
        return 0
    enabled = card.get("deck_enabled_num")
    if enabled is None:
        return max_copies
    return max(0, min(max_copies, int(enabled)))


def deck_pool_cards(cards, class_id=None) -> list:
    """從 dict 或 iterable 篩出可組牌卡（可選職業含中立）。"""
    values = cards.values() if isinstance(cards, dict) else (cards or [])
    return [c for c in values if is_deck_card(c)
            and (class_id is None or c.get("class_id") in (class_id, 0))]


def token_cards(cards) -> list:
    """衍生物/不可組牌卡清單（辨識與召喚用）。"""
    values = cards.values() if isinstance(cards, dict) else (cards or [])
    return [c for c in values if isinstance(c, dict) and not is_deck_card(c)]


# 中央插畫裁切比例（x1, y1, x2, y2）：建庫（官網卡圖）、calibrator
# 實戰錄製與實戰辨識 identify_crop 必須共用同一裁切，否則 pHash
# 系統性不一致（Step 1 盤點 #3）。避開費用圓圈（左上）與攻防徽章
# （左下/右下），只取插畫主體。
ART_CROP_FRACTIONS = (0.18, 0.22, 0.82, 0.76)

# Step 7 手牌辨識多比例假設：實機截圖（2026-12-12）手牌「神域的
# 物證」未辨識。離線實驗（截圖手牌 vs 場上同卡、不同手牌格互比，
# 標準 DCT pHash）：單一 ART_CROP_FRACTIONS 下同卡不同格距離
# 16-32、手牌 vs 場上同卡 14-34，遠超門檻 10。原因：手牌卡片
# 底部被畫面裁切（可見高度僅全卡約 82-100%）、扇形傾斜與鄰卡
# 重疊使插畫在裁切框內的縮放/偏移與官網全卡圖不一致，pHash 對
# 垂直縮放與偏移敏感（fy2 偏移 0.1 距離變化可達 16）。
# 策略：辨識時對查詢裁切套用多組「可見比例」假設——假設裁切框
# 只看見全卡上方 r 比例，則插畫窗在裁切座標為
# (0.22/r, 0.76/r)；另加 x 方向 ±0.04 偏移假設（扇形傾斜/格位
# 誤差）。每張 DB 卡取所有假設的最小距離再做門檻/margin 判斷。
# DB 雜湊定義不變（仍為全卡圖 ART_CROP_FRACTIONS），既有
# cards.json 無需重建。實驗中多假設使真卡距離 22->12（vs 場上
# 參考圖，非官網圖），異卡最小距離仍 >=28，區分度保留。
ART_QUERY_VISIBLE_RATIOS = (1.0, 0.94, 0.88, 0.82)
ART_QUERY_X_SHIFTS = (-0.04, 0.0, 0.04)


def art_query_fractions() -> list:
    """回傳查詢裁切的插畫窗假設清單（去重、座標夾在 0..1）。"""
    fx1, fy1, fx2, fy2 = ART_CROP_FRACTIONS
    variants = []
    for ratio in ART_QUERY_VISIBLE_RATIOS:
        for shift in ART_QUERY_X_SHIFTS:
            variant = (round(min(0.95, max(0.0, fx1 + shift)), 4),
                       round(min(0.95, fy1 / ratio), 4),
                       round(min(1.0, max(0.05, fx2 + shift)), 4),
                       round(min(1.0, fy2 / ratio), 4))
            if variant not in variants:
                variants.append(variant)
    return variants


def crop_art_region(rgb_image: Image.Image,
                    fractions: tuple = ART_CROP_FRACTIONS) -> Image.Image:
    """依 fractions 裁切插畫區域（預設 ART_CROP_FRACTIONS）。

    建庫/錄製固定用預設值；辨識查詢可傳入 art_query_fractions()
    的假設窗。
    """
    w, h = rgb_image.size
    fx1, fy1, fx2, fy2 = fractions
    return rgb_image.crop((int(w * fx1), int(h * fy1),
                           int(w * fx2), int(h * fy2)))


def compute_art_phash(rgb_image: Image.Image) -> str:
    """裁切中央純插畫區域計算 64-bit pHash，避開費用與攻防數值框。

    建庫、錄製、辨識三處皆經此函式，確保同一張卡在不同來源
    （官網卡圖 / 遊戲畫面裁切）得到可比對的雜湊。
    """
    return str(imagehash.phash(crop_art_region(rgb_image), hash_size=8))


def query_art_hashes(rgb_image: Image.Image,
                     fractions_list: list = None) -> list:
    """查詢裁切的多假設 pHash 清單（Step 7，見 art_query_fractions）。

    回傳 [(fractions, hash_obj), ...]；辨識時對每張 DB 卡取
    最小距離，容忍手牌底部裁切與扇形傾斜造成的窗位偏移。
    fractions_list 可傳入場上專用假設（Step 18 board_query_fractions）。
    """
    return [(fractions,
             imagehash.phash(crop_art_region(rgb_image, fractions),
                             hash_size=8))
            for fractions in (fractions_list or art_query_fractions())]


# Step 18 場上從者多假設裁切：場上格子（190x205/230px）與官網
# 全卡圖比例不同，肖像在格內的位置/縮放與手牌假設不同：
# 格內含攻防徽章（下半部左右）與卡框，插畫主體約在格內
# 上半至中段。假設涵蓋：基準窗、y 上移（肖像偏上）、
# 中心放大（肖像填滿格子）、x ±0.04 偏移（格位偵測誤差）。
# 實際窗位未實機校準，以多假設取最小距離容忍；攻防 OCR
# 消歧（score_board_candidates）為第二證據。
BOARD_QUERY_FRACTIONS = (
    (0.18, 0.22, 0.82, 0.76),   # 基準（同 ART_CROP_FRACTIONS）
    (0.18, 0.10, 0.82, 0.62),   # 肖像偏上
    (0.10, 0.08, 0.90, 0.68),   # 肖像填滿格寬
    (0.24, 0.16, 0.76, 0.64),   # 中心放大
    (0.14, 0.16, 0.78, 0.70),   # x 左移
    (0.22, 0.16, 0.86, 0.70),   # x 右移
    (0.18, 0.30, 0.82, 0.84),   # 肖像偏下
)


def board_query_fractions() -> list:
    """場上查詢假設窗清單（去重）。"""
    return list(dict.fromkeys(BOARD_QUERY_FRACTIONS))


def _stat_variants(card: dict) -> list:
    """卡片可能的 (atk, hp) 基準值：本體 + 進化後（evo_atk/evo_life）。

    Step74D：進化身材只缺一邊時不以 0 補齊成假 variant
    （舊版 evo 只有 life=5 會產生 (0, 5) 參與辨識消歧）；
    本體 atk/hp 標 missing_fields（佔位值）時亦不作基準。
    """
    variants = []
    missing = set(card.get("missing_fields") or [])
    atk, hp = _strict_int(card.get("atk")), _strict_int(card.get("hp"))
    if atk is not None and hp is not None \
            and "atk" not in missing and "hp" not in missing:
        variants.append((atk, hp))
    evo_atk = _strict_int(card.get("evo_atk"))
    evo_life = _strict_int(card.get("evo_life"))
    if evo_atk is not None and evo_life is not None:
        variants.append((evo_atk, evo_life))
    return variants


def stat_match_bonus(card: dict, ocr_atk=None, ocr_hp=None,
                     ocr_cost=None) -> float:
    """攻防/費用 OCR 對候選卡的距離修正（負=加分，純函式）。

    - 攻防與本體或進化值完全相符：-6；僅攻相符 -3、僅血相符 -2。
    - 增益/受傷容忍：攻>=基準且血<=基準血（受傷）視為可能，
      給 -1.5 不重罰；攻血皆低於所有基準（無法解釋）+4。
    - Step 21 B3 雙增益：攻>=基準且血>=基準（+X/+Y 增益後
      數值，完全/單項相符已在上方分支處理）給 -1.0，不再
      落入 +4 重罰；攻低血高（攻<基準、血>基準）無常見
      增益解釋但亦非不可能（減攻+增血），給中性 0。
    - 費用相符 -2、不符 +3（場上通常不顯示費用，ocr_cost
      多為 None，僅在呼叫端有費用證據時使用）。
    - 無 OCR 證據（None）不修正。
    """
    bonus = 0.0
    if ocr_atk is not None or ocr_hp is not None:
        variants = _stat_variants(card)
        best = None
        for atk, hp in variants:
            score = 0.0
            atk_ok = ocr_atk is None or int(ocr_atk) == atk
            hp_ok = ocr_hp is None or int(ocr_hp) == hp
            if atk_ok and hp_ok:
                score = -6.0
            elif atk_ok and ocr_atk is not None:
                score = -3.0
            elif hp_ok and ocr_hp is not None:
                score = -2.0
            elif ocr_atk is not None and ocr_hp is not None \
                    and int(ocr_atk) >= atk and int(ocr_hp) >= hp:
                score = -1.0  # Step 21 B3: 雙增益可解釋
            elif (ocr_atk is not None and ocr_hp is not None
                  and int(ocr_atk) >= atk and 0 < int(ocr_hp) <= hp):
                score = -1.5  # 增益+受傷可解釋
            elif (ocr_atk is not None and ocr_hp is not None
                  and int(ocr_atk) < atk and int(ocr_hp) > hp):
                score = 0.0  # Step 21 B3: 攻低血高，中性不獎不罰
            else:
                score = 4.0
            best = score if best is None else min(best, score)
        bonus += best if best is not None else 0.0
    if ocr_cost is not None:
        try:
            bonus += -2.0 if int(card.get("cost", -1)) == int(ocr_cost) \
                else 3.0
        except (TypeError, ValueError):
            pass
    return bonus


def score_board_candidates(ranked: list, ocr_atk=None, ocr_hp=None,
                           ocr_cost=None) -> list:
    """場上候選重排：排除法術（場上只有從者/護符）+ 攻防消歧。

    ranked 為 rank_crop_candidates 輸出；回傳新清單，每筆加
    adj_dist（dist+bonus）與 stat_bonus，依 adj_dist 排序。
    type 未知（unknown/缺欄位）保留，不臆測排除。
    """
    scored = []
    for entry in ranked or []:
        card = entry.get("card") or {}
        if card.get("type") in ("spell", 4, "法術"):  # Step190 數字類型
            continue
        bonus = stat_match_bonus(card, ocr_atk, ocr_hp, ocr_cost)
        scored.append({**entry, "stat_bonus": bonus,
                       "adj_dist": entry["dist"] + bonus})
    scored.sort(key=lambda e: (e["adj_dist"], e["dist"], str(e["id"])))
    return scored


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
# Step 5 端點定版（2026-12-12，使用者 crawl_network_log.txt +
# 主代理實測回應結構）：
# - 真正端點：GET /web/CardList/cardList?offset=0,30,60...&
#   class=0,1,...,7&cost=0,...,10，回應 application/json。
# - 結構：{"data_headers": {...}, "data": {"cards": {id: {related/
#   specific ids}}, "card_details": {id: {"common": {...},
#   "evo": {...} 或 [], "style_card_list": [...]}}}}。
# - common 欄位：card_id/name/atk/life/skill_text（可能含
#   <color=Keyword> 標籤）/card_set_id/type/class/tribes/cost/
#   rarity/is_token/is_include_rotation/deck_enabled_num/
#   card_image_hash/original_card_id。
# - 直接請求預設回日文；使用者瀏覽器走 /cht/ 頁面，卡圖為
#   uploads/card_image/cht/card/<hash>.png。語言可能由 cookie/
#   Referer/Accept-Language 決定，故 API 請求走 Playwright 頁面
#   request context（共享 cookie）並帶 cht Referer/Accept-Language，
#   解析層不假設回應語言。
CARD_LIST_URL_TEMPLATE = (
    "https://shadowverse-wb.com/cht/deck/cardslist/"
    "?page={page}&class=0,1,2,3,4,5,6,7&cost=0,1,2,3,4,5,6,7,8,9,10"
)
SITE_BASE_URL = "https://shadowverse-wb.com"
CARD_LIST_API_PATH = "/web/CardList/cardList"
CARD_LIST_API_PAGE_SIZE = 30
DEFAULT_CRAWL_LANG = "cht"  # 技能文字需中文，compile_card_effects 正則為中文
# 頁面語言段 → 卡圖語言段（cht/eng 經實機 log 與瀏覽器查證；
# jpn 為推測，未驗證，僅在使用者指定 lang=jpn/ja 時使用）
_IMAGE_LANG_MAP = {"cht": "cht", "zh-tw": "cht", "en": "eng",
                   "eng": "eng", "ja": "jpn", "jpn": "jpn"}
_ACCEPT_LANGUAGE_MAP = {"cht": "zh-TW,zh;q=0.9", "zh-tw": "zh-TW,zh;q=0.9",
                        "en": "en-US,en;q=0.9", "eng": "en-US,en;q=0.9",
                        "ja": "ja-JP,ja;q=0.9", "jpn": "ja-JP,ja;q=0.9"}
CRAWL_NETWORK_LOG_PATH = os.path.join(DATA_DIR, "crawl_network_log.txt")
# 禮貌爬取預設值：頁面間隔、詳情頁間隔、單頁失敗重試上限
CRAWL_PAGE_DELAY_SEC = 1.0
CRAWL_DETAIL_DELAY_SEC = 0.8
CRAWL_MAX_RETRIES = 2
# Step70：卡池已超過 900 張，舊預設 30 頁（900 張）會漏抓
# 最新卡片；60 頁涵蓋 1800 張，API 回傳不足一頁即提早停止，
# 不會真的多打 60 次請求。
DEFAULT_CRAWL_MAX_PAGES = 60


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


def build_card_list_api_url(offset: int, classes=None, costs=None) -> str:
    """組裝 CardList API URL（純函式，Step 5 定版端點）。

    offset 以每頁 30 張遞增（0, 30, 60, ...），class/cost 為
    逗號多選，格式與使用者 network log 實測一致。
    """
    if classes is None:
        classes = range(0, 8)
    if costs is None:
        costs = range(0, 11)
    class_part = ",".join(str(c) for c in classes)
    cost_part = ",".join(str(c) for c in costs)
    return (f"{SITE_BASE_URL}{CARD_LIST_API_PATH}"
            f"?offset={int(offset)}&class={class_part}&cost={cost_part}")


def image_lang_for(lang: str = DEFAULT_CRAWL_LANG) -> str:
    """頁面語言段 → 卡圖 URL 語言段（純函式）。"""
    return _IMAGE_LANG_MAP.get(str(lang or "").lower(),
                               str(lang or DEFAULT_CRAWL_LANG).lower())


def build_card_image_url(image_hash, lang: str = DEFAULT_CRAWL_LANG) -> str:
    """由 card_image_hash 組裝卡圖 URL（純函式）。

    格式經實機 log 查證：uploads/card_image/<lang>/card/<hash>.png，
    預設 cht 與使用者遊戲語言一致。hash 非英數字（含路徑字元）
    時回空字串，不組裝可疑 URL。
    """
    hash_str = str(image_hash or "").strip()
    if not hash_str or not re.fullmatch(r"[A-Za-z0-9_-]+", hash_str):
        return ""
    return (f"{SITE_BASE_URL}/uploads/card_image/"
            f"{image_lang_for(lang)}/card/{hash_str}.png")


def api_page_offsets(max_pages: int,
                     page_size: int = CARD_LIST_API_PAGE_SIZE) -> list:
    """API 分頁 offset 清單（純函式）：0, 30, 60, ... 共 max_pages 個。"""
    return [i * int(page_size) for i in range(max(0, int(max_pages)))]


def should_continue_api_pagination(
        item_count: int,
        page_size: int = CARD_LIST_API_PAGE_SIZE) -> bool:
    """API 是否還有下一頁（純函式）：回傳滿一頁才繼續；
    不足一頁（含 0）即為最後一頁，停止。"""
    return int(item_count) >= int(page_size)


# --- Step84：語言 context 建立與驗證 ---
# Nai 實機 verify-cards：cht 抓回部分日文卡文、本地中文，
# 產生 131 項誤判。舊流程只 goto /cht/ 列表頁 + 400ms 就
# 直接打 API；語言 cookie/context 若尚未由頁面 JS 建立，
# 直接請求會回預設日文（Step5 實測），且無逐頁把關。
# 對策：context 全域帶 Accept-Language、等頁面「自身」
# CardList 回應並驗證其語言才算建立完成、每一頁 API 回應
# 都驗證語言，錯語言重建 context 重試、仍錯就中止，
# 絕不把日文寫進中文卡池或拿去比對誤判。
_LOCALE_MAP = {"cht": "zh-TW", "zh-tw": "zh-TW", "en": "en-US",
               "eng": "en-US", "ja": "ja-JP", "jpn": "ja-JP"}
_KANA_CHARS_RE = re.compile(r"[぀-ゟ゠-ヿ]")
_CJK_CHARS_RE = re.compile(r"[一-鿿]")
_LATIN_CHARS_RE = re.compile(r"[A-Za-z]")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def locale_for(lang: str):
    """語言段 → Playwright locale（純函式，未知回 None）。"""
    return _LOCALE_MAP.get(str(lang or "").lower())


def accept_language_for(lang: str) -> str:
    """語言段 → Accept-Language（純函式，預設繁中）。"""
    return _ACCEPT_LANGUAGE_MAP.get(str(lang or "").lower(),
                                    "zh-TW,zh;q=0.9")


def language_text_profile(texts) -> dict:
    """文字語言特徵（純函式）：假名/漢字/拉丁字母計數與佔比。"""
    joined = _TAG_STRIP_RE.sub("", "".join(
        str(t or "") for t in (texts or [])))
    kana = len(_KANA_CHARS_RE.findall(joined))
    cjk = len(_CJK_CHARS_RE.findall(joined))
    latin = len(_LATIN_CHARS_RE.findall(joined))
    denom = kana + cjk
    return {"kana": kana, "cjk": cjk, "latin": latin,
            "kana_ratio": (kana / denom) if denom else 0.0,
            "chars": kana + cjk + latin}


def assess_language_texts(texts, lang: str,
                          min_chars: int = 20) -> dict:
    """判定文字是否為目標語言（純函式）。

    回傳 {ok, verified, kana_ratio, ..., reason}：樣本太少
    verified=False 且 ok=True（不因白板卡誤殺，由呼叫端
    以整頁/全池樣本判定）；cht 假名佔比 >20% 判日文誤抓；
    ja 假名佔比 <5% 判非日文；en 拉丁字母須佔多數。
    """
    profile = language_text_profile(texts)
    lang_key = str(lang or "").lower()
    result = {**profile, "ok": True, "verified": False,
              "lang": lang_key, "reason": ""}
    if lang_key not in _LOCALE_MAP:
        result["reason"] = f"未知語言 {lang}，未驗證"
        return result
    if profile["chars"] < int(min_chars):
        result["reason"] = "文字樣本不足，語言未驗證"
        return result
    result["verified"] = True
    ratio = profile["kana_ratio"]
    if lang_key in ("cht", "zh-tw") and ratio > 0.20:
        result.update(ok=False, reason=(
            f"宣稱中文(cht)但假名佔比 {ratio:.1%}，"
            "疑似語言 context 未建立、API 回預設日文"))
    elif lang_key in ("ja", "jpn") and ratio < 0.05:
        result.update(ok=False, reason=(
            f"宣稱日文(ja)但假名佔比僅 {ratio:.1%}，"
            "疑似抓到中文版"))
    elif lang_key in ("en", "eng") and profile["latin"] <= (
            profile["kana"] + profile["cjk"]):
        result.update(ok=False, reason="宣稱英文但拉丁字母未佔多數")
    return result


def _card_like_texts(obj) -> list:
    """卡片 dict（raw/common+evo/詳情）→ 卡名+卡文清單。"""
    if not isinstance(obj, dict):
        return []
    texts = []
    for key in ("name", "card_name", "skill_text", "raw_text",
                "evo_skill_text"):
        if obj.get(key):
            texts.append(str(obj[key]))
    for key in ("common", "evo"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            texts.extend(_card_like_texts(sub))
    return texts


def assess_card_items_language(items, lang: str) -> dict:
    """一頁/一批卡片的語言判定（純函式）。"""
    if isinstance(items, dict):
        items = [v for k, v in items.items()
                 if not str(k).startswith("_")]
    texts = []
    for item in items or []:
        texts.extend(_card_like_texts(item))
    return assess_language_texts(texts, lang)


def new_language_context(browser, lang: str):
    """建立帶 locale + 全域 Accept-Language 的 context。

    extra_http_headers 讓頁面自身 XHR 與直接 API 請求都帶
    目標語言（舊版只在直接請求手帶 header，頁面載入期間
    的請求與 cookie 建立時機不受控）。舊 stub 不支援
    extra_http_headers 時退回 locale-only，不中斷。
    """
    locale = locale_for(lang)
    headers = {"Accept-Language": accept_language_for(lang)}
    try:
        if locale:
            return browser.new_context(
                locale=locale, extra_http_headers=headers)
        return browser.new_context(extra_http_headers=headers)
    except TypeError:
        return (browser.new_context(locale=locale) if locale
                else browser.new_context())


def establish_language_context(page, list_url: str, lang: str,
                               log=print, timeout_ms: int = 30000,
                               attempts: int = 2) -> dict:
    """開啟語言列表頁，等頁面自身 CardList 回應並驗證語言。

    回傳 {ok, payload, items, assessment, error}：payload 為
    頁面自身請求的第一頁封包（語言機制與使用者瀏覽一致，
    呼叫端可直接用作 offset=0，不必再直接請求重打）。
    第一回應語言錯誤時重載列表頁再試（cookie/context 可能
    需第二次載入才建立）；仍錯誤回 ok=False，呼叫端必須
    中止或降級明示，不得繼續拿錯語言資料。
    無 expect_response 的舊 stub 退回 goto+等待，ok 以
    未驗證（verified=False）回報，不假裝已確認。
    """
    last = {"ok": False, "payload": None, "items": [],
            "assessment": None, "error": ""}
    for attempt in range(max(1, int(attempts))):
        try:
            expect = getattr(page, "expect_response", None)
            if callable(expect):
                with expect(
                        lambda r: CARD_LIST_API_PATH.lower()
                        in str(getattr(r, "url", "")).lower(),
                        timeout=timeout_ms) as info:
                    page.goto(list_url,
                              wait_until="domcontentloaded",
                              timeout=timeout_ms)
                response = info.value
                payload = json.loads(response.text())
                items, error = try_parse_card_payload(
                    json.dumps(payload, ensure_ascii=False),
                    url=getattr(response, "url", list_url),
                    image_lang=lang)
                if error or not items:
                    last.update(error=f"頁面 CardList 回應解析失敗："
                                      f"{error or '無卡片'}")
                else:
                    assessment = assess_card_items_language(
                        items, lang)
                    last.update(payload=payload, items=items,
                                assessment=assessment,
                                ok=bool(assessment["ok"]),
                                error="" if assessment["ok"]
                                else assessment["reason"])
                    if assessment["ok"]:
                        try:
                            page.wait_for_load_state(
                                "networkidle", timeout=10000)
                        except Exception:
                            pass
                        return last
                    log(f"[Language] {lang} 列表頁回應語言錯誤"
                        f"（{assessment['reason']}），"
                        f"重載重建語言 context"
                        f"（第 {attempt + 1}/{attempts} 次）")
            else:
                page.goto(list_url, wait_until="networkidle",
                          timeout=timeout_ms)
                page.wait_for_timeout(1000)
                return {"ok": True, "payload": None, "items": [],
                        "assessment": assess_language_texts(
                            [], lang),
                        "error": ""}
        except Exception as exc:
            last.update(error=f"{type(exc).__name__}: {exc}")
            log(f"[Language] {lang} 語言 context 建立失敗"
                f"（{last['error']}）"
                + (f"，重試（第 {attempt + 1}/{attempts} 次）"
                   if attempt + 1 < attempts else ""))
        try:
            page.wait_for_timeout(1000)
        except Exception:
            pass
    return last


# --- Step85：逐頁以頁面自身回應抓取 ---
# Nai 實機（Step84 後）：offset=0 頁面自身回應中文正確
# （41 張、語言已驗證），但 offset=30 以 page.request 直接
# 請求（帶 Referer/Accept-Language、重建 context 重試 3 次）
# 仍回日文（假名佔比 66.3%）。證據顯示直接請求不帶頁面
# 自身 XHR 的語言狀態（機制未實機證明，可能是頁面 JS 附加
# header/cookie 時機），重建 context 再直接請求無效。
# 對策：每一頁都開啟對應 ?page=N 列表頁、攔截頁面自身
# CardList 回應（驗證回應 URL 的 offset 與目標相符、語言
# 正確）才採用；頁面自身回應拿不到/offset 不符時，退回
# 在該語言頁面內以 fetch() 同源請求（與頁面 XHR 同路徑）；
# 最後才退回直接請求。三路都逐頁驗證語言，錯語言不採用。

def card_list_page_url(list_url: str, offset: int,
                       page_size: int = CARD_LIST_API_PAGE_SIZE) -> str:
    """列表頁 URL 改為 offset 對應的 ?page=N（純函式）。

    offset=0→page=1、30→page=2、60→page=3；既有 query
    （class/cost 篩選）原樣保留，無 page 參數時補上。
    """
    page_no = int(offset) // int(page_size) + 1
    url = str(list_url or "")
    if re.search(r"[?&]page=\d+", url):
        return re.sub(r"([?&]page=)\d+", rf"\g<1>{page_no}", url,
                      count=1)
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}page={page_no}"


def card_list_response_offset(url: str):
    """CardList 回應 URL 的 offset 參數（純函式，無則 None）。"""
    try:
        values = parse_qs(urlparse(str(url or "")).query).get("offset")
        return int(values[0]) if values else None
    except (TypeError, ValueError):
        return None


def _assess_payload(payload, lang: str, url: str = "") -> dict:
    """payload → {items, assessment, error}（語言驗證共用）。"""
    items, error = try_parse_card_payload(
        json.dumps(payload, ensure_ascii=False)
        if not isinstance(payload, str) else payload,
        url=url, image_lang=lang)
    if error or not items:
        # 合法空頁（card_details 空 dict）：分頁已到底，
        # 不是抓取失敗，呼叫端以 0 張停止翻頁。
        data = payload.get("data") if isinstance(payload, dict) else None
        details = data.get("card_details") if isinstance(data, dict) \
            else None
        if isinstance(details, dict) and not details:
            return {"items": [], "error": "",
                    "assessment": assess_language_texts([], lang)}
        return {"items": [], "assessment": None,
                "error": error or "封包無卡片"}
    return {"items": items, "error": "",
            "assessment": assess_card_items_language(items, lang)}


def _fetch_via_page_own_response(page, offset, lang, list_url,
                                 log, timeout_ms):
    """開 ?page=N 列表頁，攔截頁面自身 CardList 回應。

    回傳結果 dict 或 None（拿不到相符 offset 回應，呼叫端
    退回下一策略）；語言錯誤時重載該頁一次再判。
    """
    page_url = card_list_page_url(list_url, offset)
    last_error = ""
    for attempt in range(2):
        candidates = []

        def _handler(response):
            url = str(getattr(response, "url", "") or "")
            if CARD_LIST_API_PATH.lower() not in url.lower():
                return
            try:
                candidates.append((url, json.loads(response.text())))
            except Exception:
                pass

        on = getattr(page, "on", None)
        remove = getattr(page, "remove_listener", None)
        try:
            if callable(on):
                on("response", _handler)
                try:
                    page.goto(page_url,
                              wait_until="domcontentloaded",
                              timeout=timeout_ms)
                    try:
                        page.wait_for_load_state(
                            "networkidle", timeout=10000)
                    except Exception:
                        pass
                    try:
                        page.wait_for_timeout(500)
                    except Exception:
                        pass
                finally:
                    if callable(remove):
                        try:
                            remove("response", _handler)
                        except Exception:
                            pass
            elif callable(getattr(page, "expect_response", None)):
                with page.expect_response(
                        lambda r: CARD_LIST_API_PATH.lower()
                        in str(getattr(r, "url", "")).lower(),
                        timeout=timeout_ms) as info:
                    page.goto(page_url,
                              wait_until="domcontentloaded",
                              timeout=timeout_ms)
                response = info.value
                candidates.append(
                    (str(getattr(response, "url", "") or ""),
                     json.loads(response.text())))
            else:
                return None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            log(f"[Language] offset={offset} 頁面自身回應抓取失敗"
                f"（{last_error}）")
            return {"ok": False, "payload": None, "items": [],
                    "assessment": None, "source": "page_own",
                    "url": page_url, "error": last_error}
        matched = [(u, pl) for u, pl in candidates
                   if card_list_response_offset(u) == int(offset)]
        if not matched:
            seen = [card_list_response_offset(u)
                    for u, _ in candidates]
            log(f"[Language] offset={offset} 頁面自身回應 offset "
                f"不符（攔截到 {seen}），退回頁內 fetch")
            return None
        url, payload = matched[-1]
        checked = _assess_payload(payload, lang, url=url)
        if checked["error"]:
            return {"ok": False, "payload": None, "items": [],
                    "assessment": None, "source": "page_own",
                    "url": url, "error": checked["error"]}
        assessment = checked["assessment"]
        if assessment["ok"]:
            return {"ok": True, "payload": payload,
                    "items": checked["items"],
                    "assessment": assessment,
                    "source": "page_own", "url": url, "error": ""}
        last_error = f"語言錯誤：{assessment['reason']}"
        log(f"[Language] offset={offset} 頁面自身回應{last_error}"
            + ("，重載該頁重試" if attempt == 0
               else "，退回頁內 fetch"))
    return {"ok": False, "payload": None, "items": [],
            "assessment": None, "source": "page_own",
            "url": page_url, "error": last_error}


def _fetch_via_in_page_fetch(page, offset, lang, log):
    """在目前語言頁面內 fetch() 同源請求 CardList API。"""
    evaluate = getattr(page, "evaluate", None)
    if not callable(evaluate):
        return None
    url = build_card_list_api_url(offset)
    script = (
        "async (url) => {"
        " const r = await fetch(url, {credentials: 'same-origin',"
        " headers: {'Accept': 'application/json'}});"
        " return {status: r.status, url: r.url,"
        " text: await r.text()}; }")
    try:
        result = evaluate(script, url)
        payload = json.loads(result["text"])
    except Exception as exc:
        log(f"[Language] offset={offset} 頁內 fetch 失敗"
            f"（{type(exc).__name__}: {exc}），退回直接請求")
        return None
    checked = _assess_payload(payload, lang, url=url)
    if checked["error"]:
        return {"ok": False, "payload": None, "items": [],
                "assessment": None, "source": "in_page_fetch",
                "url": url, "error": checked["error"]}
    assessment = checked["assessment"]
    if not assessment["ok"]:
        log(f"[Language] offset={offset} 頁內 fetch 語言錯誤"
            f"（{assessment['reason']}），退回直接請求")
        return {"ok": False, "payload": None, "items": [],
                "assessment": assessment,
                "source": "in_page_fetch", "url": url,
                "error": f"語言錯誤：{assessment['reason']}"}
    return {"ok": True, "payload": payload,
            "items": checked["items"], "assessment": assessment,
            "source": "in_page_fetch", "url": url, "error": ""}


def fetch_card_list_page(page, offset: int, lang: str,
                         list_url: str, log=print,
                         timeout_ms: int = 30000) -> dict:
    """抓一頁 CardList（Step85 逐頁重建語言）。

    策略序：(1) 開 ?page=N 攔截頁面自身回應；(2) 頁內
    fetch 同源請求；(3) page.request 直接請求（Step84 前
    路徑，cht 實機證實會回日文，僅作最後備援且仍驗語言）。
    回傳 {ok, payload, items, assessment, source, url,
    error}；ok=False 時 payload/items 為空，呼叫端中止或
    降級明示，不得採用錯語言資料。
    """
    result = _fetch_via_page_own_response(
        page, offset, lang, list_url, log, timeout_ms)
    if result is not None and result["ok"]:
        return result
    errors = []
    if result is not None and result["error"]:
        errors.append(f"頁面自身：{result['error']}")
    result = _fetch_via_in_page_fetch(page, offset, lang, log)
    if result is not None and result["ok"]:
        return result
    if result is not None and result["error"]:
        errors.append(f"頁內fetch：{result['error']}")
    # 最後備援：直接請求（語言仍逐頁驗證）
    url = build_card_list_api_url(offset)
    try:
        resp = page.request.get(
            url,
            headers={"Referer": card_list_page_url(list_url, offset),
                     "Accept": "application/json",
                     "Accept-Language": accept_language_for(lang)},
            timeout=timeout_ms)
        payload = json.loads(resp.text())
    except Exception as exc:
        errors.append(f"直接請求：{type(exc).__name__}: {exc}")
        return {"ok": False, "payload": None, "items": [],
                "assessment": None, "source": "direct",
                "url": url, "error": "；".join(errors)}
    checked = _assess_payload(payload, lang, url=url)
    if checked["error"]:
        errors.append(f"直接請求：{checked['error']}")
        return {"ok": False, "payload": None, "items": [],
                "assessment": None, "source": "direct",
                "url": url, "error": "；".join(errors)}
    assessment = checked["assessment"]
    if not assessment["ok"]:
        errors.append(f"直接請求語言錯誤：{assessment['reason']}")
        return {"ok": False, "payload": None, "items": [],
                "assessment": assessment, "source": "direct",
                "url": url, "error": "；".join(errors)}
    return {"ok": True, "payload": payload,
            "items": checked["items"], "assessment": assessment,
            "source": "direct", "url": url, "error": ""}

CHAR_TYPE_MAP = {1: "follower", 2: "amulet", 3: "amulet", 4: "spell"}
# Step87 修正：官網 official_cht 983 張實證 common.type
# 1=從者、2=護符（如神域的物證/理想鄉）、3=倒數護符
# （如大遊戲世界）、4=法術（如智慧耀光）。舊映射 2=法術
# 且缺 4，使全部法術變 unknown、護符誤作法術。
WB_TYPE_MAP = {1: "follower", 2: "amulet", 3: "amulet", 4: "spell"}
WB_TYPE_TO_CHAR_TYPE = {1: 1, 2: 2, 3: 2, 4: 4}
# WB common.class 與現有 class_id/clan 同序：0=中立、1=精靈
# （瀏覽器查證 class=1 為 Forestcraft）；2-7 依舊版 clan 順序與
# 種子卡推斷（2 皇家/3 巫師/4 龍族/5 夢魘/6 主教/7 超越者，
# 種子卡 class_id=6 為守護回復、7 為創造物，與主教/超越者吻合），
# 故 class 直接映射為 class_id/clan，原始值另存 raw_class。
WB_CLASS_MAP = {0: "neutral", 1: "forestcraft", 2: "swordcraft",
                3: "runecraft", 4: "dragoncraft", 5: "abysscraft",
                6: "havencraft", 7: "portalcraft"}
_TYPE_ALIASES = {
    "follower": "follower", "amulet": "amulet", "spell": "spell",
    "從者": "follower", "護符": "amulet", "法術": "spell",
}

# Step74D：只剝除已知排版標籤。舊版剝除所有 <字母...>，會把
# 「PP<cost>減少」這類非排版標記整段刪掉；未知標記保留原文，
# 讓 data_validation 的 html_tag_residue 明示而非靜默遺失。
_SKILL_TAG_RE = re.compile(
    r"</?(?:color|b|i|u|s|strong|em|span|font|a|small|sup|sub|"
    r"ruby|rt|rp)(?:[\s=][^>]*)?/?>", re.IGNORECASE)
_SKILL_BLOCK_RE = re.compile(
    r"<hr\s*/?>|<br\s*/?>|</(?:p|div|li|tr)>", re.IGNORECASE)

# Step88：語意標籤轉換（轉換、非刪除；內文一律保留）。
# 官網原文的 <hr> 是段落分隔、<ev>/<sev> 包住進化/超進化段、
# <ridx=N> 是編號選項、<nobr> 純排版。舊版 clean_skill_text
# 只認 color/b/i 等排版標籤，這四種標籤原樣殘留，被
# compile 的 _split_segments 黏到前後段尾，變成
# 「發動。」、「突進」這類殘段而標 needs_llm。
# 轉換規則：<hr> 與 <ev>/<sev> 開合標籤改換行（段落邊界，
# 內文自己的【進化時】/【超進化時】/「當這張卡片進化時」
# 繼續驅動切段，不另行注入觸發標記）；<ridx=N> 與 </ridx>
# 改換行但保留內文的（1）（2）編號與順序——刻意不轉成
# compile 的 • 選項符號，以免「指定1個模式」這類未建模
# 的 choose-one 被靜默誤解析成兩個選項全執行，仍標
# needs_llm 但未解析段落是乾淨中文；<nobr> 刪標籤留內文。
_SKILL_SEMANTIC_RES = [
    (re.compile(r"</?\s*(?:ev|sev)\s*>", re.IGNORECASE), "\n"),
    (re.compile(r"<\s*ridx(?:\s*=\s*\d+)?\s*>", re.IGNORECASE),
     "\n"),
    (re.compile(r"</\s*ridx\s*>", re.IGNORECASE), "\n"),
    (re.compile(r"</?\s*nobr\s*>", re.IGNORECASE), ""),
]


def clean_skill_text(text) -> str:
    """清理技能文字標籤（純函式）：去除 <color=Keyword>、</color>
    等已知排版標籤但保留標籤內的關鍵字文字與【】標記，供
    effects 編譯與關鍵字偵測；<br>/段落結尾轉換行（保留段落
    邊界，不把兩段黏成一句造成條件污染）。

    Step74D：先還原 HTML entity 再剝標籤，否則
    &lt;color&gt;疾馳&lt;/color&gt; 會在剝標籤後才還原成
    字面標籤殘留；同時正規化 CRLF、全形/NBSP 空白與零寬字元。
    「攻擊力<3」這類比較符號不是標籤，保留。

    Step88：<hr>/<ev>/<sev>/<ridx>/<nobr> 依上方
    _SKILL_SEMANTIC_RES 轉換（見該處註解），不粗暴刪除。
    """
    if not text:
        return ""
    cleaned = str(text)
    for _ in range(2):  # 雙重編碼 &amp;lt; 至多還原兩層
        unescaped = unescape(cleaned)
        if unescaped == cleaned:
            break
        cleaned = unescaped
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "")
    cleaned = _SKILL_BLOCK_RE.sub("\n", cleaned)
    for _pat, _rep in _SKILL_SEMANTIC_RES:
        cleaned = _pat.sub(_rep, cleaned)
    cleaned = _SKILL_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t\u00a0\u3000]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _strict_int(value):
    """嚴格整數解析（純函式）：回 int 或 None（缺漏/無效）。

    Step74D：bool（True→1）、非整數 float（1.5→1 截斷）、
    任意字串一律視為無效，不以 _safe_int 的寬容轉換掩蓋
    欄位錯位；整數值 float 與數字字串仍接受（舊 portal 形狀）。
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str) and re.fullmatch(
            r"[+-]?\d+", value.strip()):
        return int(value.strip())
    return None


def _strict_bool(value):
    """嚴格 bool 解析：回 True/False 或 None（無效）。

    bool("false") 為 True 是舊版 is_token 掩蓋 bug 的根源。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1"):
            return True
        if lowered in ("false", "0"):
            return False
    return None


def _first_strict_int(raw: dict, keys):
    """依別名優先序取第一個嚴格整數（純函式）。

    回 (value_or_None, conflict_bool)：別名存在但無效
    （None/空字串/垃圾）不掩蓋後面別名的有效值；多個別名
    有效但數值不同標 conflict，仍取優先序第一個。
    """
    values = []
    for key in keys:
        if key in raw:
            parsed = _strict_int(raw.get(key))
            if parsed is not None:
                values.append(parsed)
    if not values:
        return None, False
    return values[0], len(set(values)) > 1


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
    if CARD_LIST_API_PATH.lower() in lowered:
        # Step 5 定版端點 /web/CardList/cardList（JSON）
        return not ct or "json" in ct or "text" in ct
    if "cardslist" in lowered:
        return (not ct or "json" in ct or "text" in ct
                or "javascript" in ct)
    if "card" not in lowered:
        return False
    if "json" in ct:
        return True
    return "text" in ct and "html" not in ct


def _normalize_id_list(value) -> list:
    """related/specific ids 正規化為字串清單（純函式）；
    元素為 dict 時取其 card_id/id，取不到者原樣保留。"""
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for item in value:
        if isinstance(item, dict):
            cid = item.get("card_id") or item.get("id")
            result.append(str(cid) if cid is not None else item)
        elif item is not None:
            result.append(str(item))
    return result


def _extract_wb_card_items(data: dict,
                           image_lang: str = DEFAULT_CRAWL_LANG) -> list:
    """WB CardList API 結構 → raw 卡片清單（純函式，Step 5 定版）。

    data.card_details 為 {card_id: {common, evo, style_card_list}}，
    data.cards 為 {card_id: {related_card_ids,
    specific_effect_card_ids}}。本體欄位（name/cost/atk/life/
    type/class/skill_text）一律只取 common；evo 只存
    evo_atk/evo_life/evo_skill_text/evo_card_image_hash，
    絕不 fallback 補本體（探鼠型 common 1/1、evo 3/2 驗證）。
    type/class 映射到既有語意並保留 raw_type/raw_class 原始值，
    skill_text 清除標籤，卡圖 URL 由 card_image_hash 組裝。

    Step74D 缺漏明示：common 缺欄位/無效值時數值欄保留 0
    佔位（下游相容）但列入 missing_fields，不再假裝 0 費/
    中立/0 攻；evo 缺一邊身材不補 0；outer key 與
    common.card_id 不一致標 field_conflicts 並以 key 為準
    （避免錯位 id 覆寫其他卡）。
    """
    details = data.get("card_details")
    if not isinstance(details, dict) or not details:
        return []
    cards_meta = data.get("cards")
    if not isinstance(cards_meta, dict):
        cards_meta = {}
    items = []
    for key, detail in details.items():
        if not isinstance(detail, dict):
            continue
        common = detail.get("common")
        if not isinstance(common, dict):
            continue
        evo = detail.get("evo")
        if not isinstance(evo, dict):
            evo = {}
        key_id = str(key or "").strip()
        common_id = str(common.get("card_id") or "").strip()
        conflicts = []
        if key_id and common_id and key_id != common_id:
            conflicts.append("card_id")
            cid = key_id if key_id.isdigit() else common_id
        else:
            cid = common_id or key_id
        if not cid:
            continue
        meta = cards_meta.get(key) or cards_meta.get(cid) or {}
        if not isinstance(meta, dict):
            meta = {}
        missing = []
        name = common.get("name")
        name = name.strip() if isinstance(name, str) else ""
        if not name:
            missing.append("name")
        cost = _strict_int(common.get("cost"))
        atk = _strict_int(common.get("atk"))
        life = _strict_int(common.get("life"))
        for field, value in (("cost", cost), ("atk", atk),
                             ("hp", life)):
            if value is None:
                missing.append(field)
        raw_type = common.get("type")
        type_num = _strict_int(raw_type)
        if type_num is None:
            missing.append("type")
        class_num = _strict_int(common.get("class"))
        if class_num is None:
            missing.append("class_id")
            class_num = 0
        is_token = _strict_bool(common.get("is_token", False))
        if is_token is None:
            missing.append("is_token")
            is_token = False
        rotation = _strict_bool(
            common.get("is_include_rotation", False))
        if rotation is None:
            missing.append("is_include_rotation")
            rotation = False
        skill_text = clean_skill_text(common.get("skill_text"))
        evo_skill_text = clean_skill_text(evo.get("skill_text"))
        image_hash = common.get("card_image_hash") or ""
        item = {
            "card_id": cid,
            "name": name,
            "card_name": name,
            "cost": cost if cost is not None else 0,
            "atk": atk if atk is not None else 0,
            "life": life if life is not None else 0,
            "hp": life if life is not None else 0,
            "type": WB_TYPE_MAP.get(type_num, "unknown"),
            "raw_type": raw_type,
            "char_type": WB_TYPE_TO_CHAR_TYPE.get(type_num, 0),
            "class": common.get("class"),
            "raw_class": common.get("class"),
            "clan": class_num,
            "class_id": class_num,
            "skill_text": skill_text,
            "skill_disc": skill_text,
            "evo_skill_text": evo_skill_text,
            "evo_skill_disc": evo_skill_text,
            "card_image_hash": image_hash,
            "evo_card_image_hash": evo.get("card_image_hash") or "",
            "card_image_url": build_card_image_url(image_hash,
                                                   lang=image_lang),
            "card_set_id": common.get("card_set_id"),
            "rarity": common.get("rarity"),
            "tribes": common.get("tribes") or [],
            # Step 104-4：衍生物不可組牌。官網 deck_enabled_num=3
            # 是構築上限欄位原值，本機正規化為 0（驗證器
            # token_deck_enabled 警告）；非 token 卡保持原值。
            # is_deck_card / deck_copy_cap 本就先判 is_token，
            # 下游組牌行為不變。
            "deck_enabled_num": 0 if is_token else common.get(
                "deck_enabled_num"),
            "is_token": is_token,
            "is_include_rotation": rotation,
            "original_card_id": common.get("original_card_id"),
            "related_card_ids": _normalize_id_list(
                meta.get("related_card_ids")),
            "specific_effect_card_ids": _normalize_id_list(
                meta.get("specific_effect_card_ids")),
            "style_card_list": detail.get("style_card_list") or [],
            "source": "api",
        }
        # evo 身材只存 evo_*，缺/無效不補 0（假 variant 根源）。
        # 兩邊皆缺是 API 形狀（evo 只有 skill/hash）不標缺漏；
        # 只缺一邊才是欄位錯位訊號，標 missing。
        evo_atk = _strict_int(evo.get("atk"))
        evo_life = _strict_int(evo.get("life"))
        if evo_atk is not None:
            item["evo_atk"] = evo_atk
        elif evo_life is not None or "atk" in evo:
            missing.append("evo_atk")
        if evo_life is not None:
            item["evo_life"] = evo_life
        elif evo_atk is not None or "life" in evo:
            missing.append("evo_life")
        if missing:
            item["missing_fields"] = missing
        if conflicts:
            item["field_conflicts"] = conflicts
        items.append(item)
    return items


def extract_card_items(payload,
                       image_lang: str = DEFAULT_CRAWL_LANG) -> list:
    """從各種可能的封包形狀抽出卡片 dict 清單（純函式）。

    支援：WB CardList API（data.card_details dict，Step 5 定版）、
    list 本身、{"cards": [...]}、{"data": {"cards": [...]}}、
    {"data": [...]}、{"data": {"deck": {"cards": [...]}}}（舊版
    portal deck 端點形狀）。抽不到回空清單，不 raise。
    """
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if isinstance(data, dict):
        wb_items = _extract_wb_card_items(data, image_lang=image_lang)
        if wb_items:
            return wb_items
    wb_items = _extract_wb_card_items(payload, image_lang=image_lang)
    if wb_items:
        return wb_items
    candidates = [
        payload.get("cards"),
        data.get("cards") if isinstance(data, dict) else None,
        data if isinstance(data, list) else None,
        ((data or {}).get("deck") or {}).get("cards")
        if isinstance(data, dict) else None,
    ]
    for cand in candidates:
        if isinstance(cand, list) and cand:
            return [x for x in cand if isinstance(x, dict)]
    return []


def _merge_skill_parts(parts) -> str:
    """合併同一側（本體或進化）的技能別名文字（純函式）。

    skill_text/skill_disc 是同一段文字的別名而非兩段效果：
    同值去重、一方為另一方子字串（截斷版）只留完整版，
    真正互補的不同段落以換行分隔（不用空格黏連，避免
    前段條件與後段效果黏成一句）。本體與進化永不在此合併。
    """
    cleaned = list(dict.fromkeys(
        p for p in (clean_skill_text(p) for p in parts) if p))
    kept = [p for p in cleaned
            if not any(p != other and p in other for other in cleaned)]
    return "\n".join(kept)


def _resolve_card_type(raw: dict):
    """解析卡片類型（純函式）：回 (type, missing_bool)。

    優先序 type（別名/WB 數字）→ raw_type（WB 數字）→
    char_type（舊 portal 數字）。Step74D：缺漏/垃圾值/
    未知 char_type 一律 "unknown" 並標 missing，不再預設
    follower 掩蓋；未知 WB 編號（如 9）標 unknown 但不算
    missing（原始編號已保留可查）。
    """
    raw_type = raw.get("type")
    if isinstance(raw_type, str):
        lowered = raw_type.strip().lower()
        if lowered in _TYPE_ALIASES:
            return _TYPE_ALIASES[lowered], False
    type_num = _strict_int(raw_type)
    if type_num is not None:
        return WB_TYPE_MAP.get(type_num, "unknown"), False
    raw_num = _strict_int(raw.get("raw_type"))
    if raw_num is not None:
        return WB_TYPE_MAP.get(raw_num, "unknown"), False
    char_num = _strict_int(raw.get("char_type"))
    if char_num:  # 0 為 extract 的未知佔位，視同缺漏
        return CHAR_TYPE_MAP.get(char_num, "unknown"), \
            char_num not in CHAR_TYPE_MAP
    return "unknown", True


def parse_raw_card(raw: dict, phash_str: str = "") -> dict | None:
    """把一筆官網原始卡片資料轉為內部 cards.json 格式（純函式）。

    欄位別名容忍：id/card_id、name/card_name、hp/life、
    class_id/clan/class、type 字串、WB type 數字（1 從者/2 法術/
    3 護符）或舊 char_type 數字。技能文字統一清除標籤。
    WB API 的 metadata（raw_type/raw_class、hash、構築限制、
    related/specific ids 等）原樣保留。無 id 回 None。

    Step74D 本體/進化分離與缺漏明示：
    - raw_text/skill_text 只含本體文；evo_skill_text 獨立保留。
      keywords/target/legacy effects 只由本體文推導，進化才有
      的疾馳/傷害不再污染本體（舊版合併進 raw_text 後推導）。
    - name/cost/atk/hp/class_id/type 缺漏或無效時保留下游
      相容佔位（Card_<id>/1/0/0/0/unknown）但列入
      missing_fields；raw 自帶 missing_fields（detail/extract
      佔位值）一併傳遞，不再被預設值掩蓋。別名有效值衝突
      列入 field_conflicts。
    """
    if not isinstance(raw, dict):
        return None
    cid = str(raw.get("card_id") or raw.get("id") or "").strip()
    if not cid:
        return None
    raw_missing = {f for f in (raw.get("missing_fields") or [])
                   if isinstance(f, str)}
    conflicts = [f for f in (raw.get("field_conflicts") or [])
                 if isinstance(f, str)]

    def _conflict(field):
        if field not in conflicts:
            conflicts.append(field)

    body_text = _merge_skill_parts(
        [raw.get("skill_disc"), raw.get("skill_text")])
    evo_text = _merge_skill_parts(
        [raw.get("evo_skill_disc"), raw.get("evo_skill_text")])
    if not body_text:
        fallback = clean_skill_text(
            raw.get("raw_text") or raw.get("skill"))
        if fallback and evo_text and evo_text in fallback:
            # 舊格式 raw_text 為本體+進化合併文：剔除進化段，
            # 剩餘才是本體；剔完為空表示本體本來就無文。
            fallback = fallback.replace(evo_text, "").strip(" \n")
        body_text = fallback
    c_type, type_missing = _resolve_card_type(raw)
    if "type" in raw_missing:
        type_missing = True

    names = [v.strip() for v in (raw.get("card_name"), raw.get("name"))
             if isinstance(v, str) and v.strip()]
    if len(set(names)) > 1:
        _conflict("name")
    name = names[0] if names else f"Card_{cid}"

    cost, cost_conflict = _first_strict_int(raw, ("cost",))
    atk, atk_conflict = _first_strict_int(raw, ("atk",))
    hp, hp_conflict = _first_strict_int(raw, ("life", "hp"))
    class_id, class_conflict = _first_strict_int(
        raw, ("clan", "class_id", "class", "raw_class"))
    for field, conflict in (("cost", cost_conflict),
                            ("atk", atk_conflict), ("hp", hp_conflict),
                            ("class_id", class_conflict)):
        if conflict:
            _conflict(field)
    # raw 已標 missing 者其值為佔位，不當真值
    if "cost" in raw_missing:
        cost = None
    if "atk" in raw_missing:
        atk = None
    if "hp" in raw_missing:
        hp = None
    if "class_id" in raw_missing:
        class_id = None

    missing = []
    if not names:
        missing.append("name")
    if cost is None:
        missing.append("cost")
    # 法術/護符攻防不適用，0 為語意值不標缺漏；從者/未知才標
    if atk is None and c_type not in ("spell", "amulet"):
        missing.append("atk")
    if hp is None and c_type not in ("spell", "amulet"):
        missing.append("hp")
    if type_missing:
        missing.append("type")
    if class_id is None:
        missing.append("class_id")
    for field in sorted(raw_missing):
        if field not in missing and field not in (
                "name", "cost", "atk", "hp", "type", "class_id"):
            if field == "skill" and body_text:
                continue
            missing.append(field)

    target, effects = compile_card_effects(body_text, c_type)
    card = {
        "id": cid,
        "name": name,
        "class_id": class_id if class_id is not None else 0,
        "cost": cost if cost is not None else 1,
        "atk": atk if atk is not None else 0,
        "hp": hp if hp is not None else 0,
        "type": c_type,
        "target": target,
        "phash": phash_str,
        "keywords": [v for k, v in KEYWORD_MAP.items()
                     if k in body_text],
        "effects": effects,
        "raw_text": body_text,
    }
    # 保留 WB API metadata（存在才寫入，不污染種子/舊格式卡片）
    for key in ("name_ja", "raw_type", "raw_class", "card_set_id",
                "rarity",
                "tribes", "deck_enabled_num", "is_token",
                "is_include_rotation", "original_card_id",
                "related_card_ids", "specific_effect_card_ids",
                "style_card_list", "card_image_hash",
                "evo_card_image_hash"):
        if raw.get(key) is not None:
            card[key] = raw[key]
    # Step 104-4：衍生物不可組牌（與 _extract_wb_card_items
    # 同規則）：無論 raw 來源（API 列表 / 詳情頁），is_token
    # 卡一律 deck_enabled_num=0；非 token 卡保持原值。
    # 置於 is_deck_card 計算之前（該函式雖先判 is_token，
    # 仍以正規化後的值為準）。
    if card.get("is_token"):
        card["deck_enabled_num"] = 0
    # evo 身材嚴格解析：無效值不保留成假身材，只缺一邊標缺漏
    evo_atk = _strict_int(raw.get("evo_atk"))
    evo_life = _strict_int(raw.get("evo_life"))
    if evo_atk is not None:
        card["evo_atk"] = evo_atk
    elif evo_life is not None or raw.get("evo_atk") is not None:
        if "evo_atk" not in missing:
            missing.append("evo_atk")
    if evo_life is not None:
        card["evo_life"] = evo_life
    elif evo_atk is not None or raw.get("evo_life") is not None:
        if "evo_life" not in missing:
            missing.append("evo_life")
    card["is_deck_card"] = is_deck_card(card)
    if body_text:
        card["skill_text"] = body_text
    if evo_text:
        card["evo_skill_text"] = evo_text
    if missing:
        card["missing_fields"] = missing
    if conflicts:
        card["field_conflicts"] = conflicts
    ambiguous = [f for f in (raw.get("ambiguous_fields") or [])
                 if isinstance(f, str)]
    if ambiguous:
        card["ambiguous_fields"] = ambiguous
    image_url = card_image_url(raw)
    if image_url:
        card["image_url"] = image_url
    return card


def card_image_url(raw: dict, lang: str = DEFAULT_CRAWL_LANG) -> str:
    """取卡圖 URL（純函式）：payload 自帶 URL 優先；無則由
    card_image_hash 組裝 uploads/card_image/<lang>/card/<hash>.png
    （Step 5 定版格式，lang 預設 cht）。皆無回空字串。"""
    if not isinstance(raw, dict):
        return ""
    for key in ("card_image_url", "image_url", "image", "img_url"):
        value = raw.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value
    return build_card_image_url(raw.get("card_image_hash"), lang=lang)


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


def _label_occurrences(lines, labels, allow_digit_suffix=False):
    """找標籤出現位置（純函式，Step74D 嚴格邊界）。

    回 [{index, value, evo}]：value 為同行值（空字串表示值在
    下一行）。標籤後必須是行尾、冒號或空白——舊版前綴匹配
    會把「技能說明」的「說明」當技能值、「攻擊力（進化後）：3」
    當本體攻擊；後者改標 evo=True 歸進化欄位。
    """
    occurrences = []
    ordered = sorted(labels, key=len, reverse=True)
    for i, line in enumerate(lines):
        text = line.strip()
        for label in ordered:
            esc = re.escape(label)
            m = re.match(
                rf"^(?:進化後\s*)?{esc}\s*[（(]進化後[）)]\s*[:：]?\s*(.*)$",
                text, re.IGNORECASE)
            if m:
                occurrences.append({"index": i, "value": m.group(1).strip(),
                                    "evo": True})
                break
            m = re.match(rf"^進化後\s*{esc}\s*[:：]?\s*(.*)$",
                         text, re.IGNORECASE)
            if m:
                occurrences.append({"index": i, "value": m.group(1).strip(),
                                    "evo": True})
                break
            if text.lower() == label.lower():
                occurrences.append({"index": i, "value": "", "evo": False})
                break
            m = re.match(rf"^{esc}\s*[:：]\s*(.*)$", text, re.IGNORECASE)
            if m:
                occurrences.append({"index": i, "value": m.group(1).strip(),
                                    "evo": False})
                break
            m = re.match(rf"^{esc}\s+(.+)$", text, re.IGNORECASE)
            if m:
                occurrences.append({"index": i, "value": m.group(1).strip(),
                                    "evo": False})
                break
            if allow_digit_suffix:
                m = re.match(rf"^{esc}(\d.*)$", text, re.IGNORECASE)
                if m:
                    occurrences.append(
                        {"index": i, "value": m.group(1).strip(),
                         "evo": False})
                    break
    return occurrences



_EVO_HEADING_RE = re.compile(
    r"^(?:進化後(?:卡片|形態|狀態)?|進化形態|進化卡|進化|"
    r"Evolved(?:\s+Form)?|Evolution)\s*[:：]?$", re.IGNORECASE)
_RELATED_HEADING_RE = re.compile(
    r"^(?:相關卡片?|關聯卡片?|風格卡片?|相關|關聯|"
    r"Related(?:\s+Cards?)?|Style(?:\s+Cards?)?)\s*[:：]?$",
    re.IGNORECASE)
_BODY_HEADING_RE = re.compile(
    r"^(?:本體|卡片詳情|基本資訊|卡片資訊|Card\s+Details?)\s*[:：]?$",
    re.IGNORECASE)


def _split_detail_sections(lines):
    """依區段標題切分詳情頁文字行（純函式）。

    回 {"body": [...], "evo": [...], "related": [...]}。
    進化/相關區段的標籤值不歸本體（舊版首命中會把進化版
    或關聯卡的攻防當本體）。技能文中的「進化時 …」不是
    區段標題，不切分。
    """
    sections = {"body": [], "evo": [], "related": []}
    current = "body"
    for line in lines:
        text = line.strip()
        if _EVO_HEADING_RE.match(text):
            current = "evo"
            continue
        if _RELATED_HEADING_RE.match(text):
            current = "related"
            continue
        if _BODY_HEADING_RE.match(text):
            current = "body"
            continue
        sections[current].append(line)
    return sections


def _balanced_object_end(text, start):
    """回傳 text[start]=='{' 的平衡 '}' 後一位置，失敗回 -1。"""
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _embedded_card_scope(html_text, card_id):
    """從內嵌 JSON 找本卡作用域（純函式，Step74D）。

    回 (body_dict, evo_dict) 或 (None, None)。只接受：
    common/evo 結構（common.card_id 若存在須與目標一致）、
    或 card_id 與目標一致的扁平物件。舊版全域 regex 首命中
    會抓到排在前面的進化區塊/關聯卡欄位。
    """
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_text,
                         re.IGNORECASE | re.DOTALL)
    sources = scripts if scripts else [html_text]
    candidates = []  # (priority, body, evo) priority 小者優先
    attempts = 0
    for source in sources:
        for m in re.finditer(r"\{", source):
            if attempts >= 300:
                break
            start = m.start()
            end = _balanced_object_end(source, start)
            if end < 0 or end - start > 500000:
                continue
            span = source[start:end]
            if '"card_id"' not in span and '"common"' not in span:
                continue
            attempts += 1
            try:
                parsed = json.loads(span)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            stack = [parsed]
            while stack:
                node = stack.pop()
                if not isinstance(node, dict):
                    continue
                common = node.get("common")
                if isinstance(common, dict):
                    common_id = str(common.get("card_id") or "").strip()
                    if not common_id or common_id == str(card_id):
                        evo = node.get("evo")
                        candidates.append((
                            0 if common_id else 1, common,
                            evo if isinstance(evo, dict) else {}))
                node_id = str(node.get("card_id") or "").strip()
                if node_id == str(card_id) and not isinstance(
                        common, dict):
                    evo = node.get("evo")
                    candidates.append((
                        2, node, evo if isinstance(evo, dict) else {}))
                stack.extend(v for v in node.values()
                             if isinstance(v, dict))
                for value in node.values():
                    if isinstance(value, list):
                        stack.extend(v for v in value
                                     if isinstance(v, dict))
    if not candidates:
        return None, None
    candidates.sort(key=lambda c: c[0])
    return candidates[0][1], candidates[0][2]


_DETAIL_STOP_LABELS = [
    "費用", "消費PP", "Cost", "攻擊力", "攻擊", "Attack", "ATK",
    "生命值", "生命", "體力", "Life", "HP", "類型", "種類", "Type",
    "Card Type", "職業", "Class", "技能", "能力", "卡片能力",
    "Skill", "Card Skill", "卡包", "稀有度", "種族", "插畫", "聲優",
    "Rarity", "Tribe", "Card Set",
]


def _is_detail_stop_line(line) -> bool:
    text = line.strip()
    if _EVO_HEADING_RE.match(text) or _RELATED_HEADING_RE.match(text) \
            or _BODY_HEADING_RE.match(text):
        return True
    if "©" in text or "隱私" in text or "使用條款" in text:
        return True
    return bool(_label_occurrences([text], _DETAIL_STOP_LABELS,
                                   allow_digit_suffix=True))


def _detail_skill_from_labels(lines, labels):
    """從標籤抓技能文含多行續行（純函式）。

    回 (body_skill, evo_skill)。舊版只取標籤值一行，多行
    技能（入場曲+謝幕曲分行）後段被截斷；續行收集到下一個
    已知標籤/區段/頁尾為止，以換行保留段落邊界。
    """
    body_parts, evo_parts = [], []
    for occ in _label_occurrences(lines, labels):
        parts = [occ["value"]] if occ["value"] else []
        for nxt in range(occ["index"] + 1, len(lines)):
            line = lines[nxt].strip()
            if _is_detail_stop_line(line):
                break
            parts.append(line)
        text = clean_skill_text("\n".join(p for p in parts if p))
        if not text:
            continue
        target = evo_parts if occ["evo"] else body_parts
        if text not in target and not any(text in p for p in target):
            target.append(text)
    return "\n".join(body_parts), "\n".join(evo_parts)


def parse_card_detail_html(html_text: str, card_id) -> dict:
    """從卡片詳情頁 HTML 解析欄位（純函式，寬容但不錯位）。

    回傳可直接餵 parse_raw_card 的 raw dict，外加 missing_fields
    與 ambiguous_fields（多個不同候選值、拒絕猜測的欄位）。
    策略依序：
    1. 內嵌 JSON 本卡作用域（common/evo 結構或 card_id 一致
       的扁平物件）；無作用域時僅接受全域唯一值的欄位，
       有進化/關聯卡結構時不做全域首命中。
    2. h1/title 卡名。
    3. 本體區段標籤（費用/攻擊/生命/類型/職業/技能，含多行
       技能續行）；進化區段/進化標籤值只歸 evo_* 欄位，
       相關卡區段忽略。類型只認類型標籤，不從技能文猜
       （舊版法術文提到「敵方從者」會被誤判從者）。
    4. 攻防「N/M」嚴格模式（標籤緊鄰數字或整行 N/M），
       與已知單邊攻/防不一致的配對不混搭補另一邊。
    """
    raw = {"card_id": str(card_id)}
    if not html_text:
        raw["missing_fields"] = ["name", "cost", "atk", "hp",
                                 "type", "class_id", "skill"]
        return raw
    ambiguous = []

    def _mark_ambiguous(field):
        if field not in ambiguous:
            ambiguous.append(field)

    def _apply_scope(body, evo):
        name = body.get("card_name") or body.get("name")
        if isinstance(name, str) and name.strip():
            raw["card_name"] = name.strip()
        for key in ("skill_disc", "skill_text"):
            if isinstance(body.get(key), str) and body[key].strip():
                raw[key] = body[key]
        for key in ("evo_skill_disc", "evo_skill_text"):
            if isinstance(body.get(key), str) and body[key].strip():
                raw[key] = body[key]
        for key in ("cost", "atk", "life", "hp", "char_type"):
            value = _strict_int(body.get(key))
            if value is not None:
                raw[key] = value
        type_value = body.get("type")
        if _strict_int(type_value) is not None or (
                isinstance(type_value, str)
                and type_value.strip().lower() in _TYPE_ALIASES):
            raw["type"] = type_value
        class_value = _strict_int(body.get("clan"))
        if class_value is None:
            class_value = _strict_int(body.get("class"))
        if class_value is not None:
            raw["clan"] = class_value
        elif isinstance(body.get("class"), str):
            mapped = _CLASS_NAME_MAP.get(body["class"].strip().lower())
            if mapped is not None:
                raw["clan"] = mapped
        if isinstance(body.get("card_image_url"), str) \
                and body["card_image_url"].startswith("http"):
            raw["card_image_url"] = body["card_image_url"]
        elif body.get("card_image_hash"):
            raw["card_image_hash"] = body["card_image_hash"]
        # evo 作用域只歸 evo_*，name/cost/type/class 不外溢
        evo_atk = _strict_int(evo.get("atk"))
        evo_life = _strict_int(evo.get("life"))
        if evo_atk is not None:
            raw["evo_atk"] = evo_atk
        if evo_life is not None:
            raw["evo_life"] = evo_life
        for src, dst in (("skill_disc", "evo_skill_disc"),
                         ("skill_text", "evo_skill_text")):
            if isinstance(evo.get(src), str) and evo[src].strip() \
                    and dst not in raw:
                raw[dst] = evo[src]
        if evo.get("card_image_hash"):
            raw["evo_card_image_hash"] = evo["card_image_hash"]

    # 1. 內嵌 JSON：本卡作用域優先；無作用域只接受唯一值
    body_scope, evo_scope = _embedded_card_scope(html_text, card_id)
    if body_scope is not None:
        _apply_scope(body_scope, evo_scope or {})
    else:
        foreign_ids = {m for m in re.findall(
            r'"card_id"\s*:\s*"?(\d+)"?', html_text)
            if m != str(card_id)}
        has_structure = bool(re.search(
            r'"(?:common|evo)"\s*:', html_text))
        if foreign_ids or has_structure:
            # 有進化/關聯卡結構卻解析不出作用域：全域首命中
            # 必錯位，寧可 missing 也不猜。
            for field in ("name", "cost", "atk", "hp", "skill"):
                _mark_ambiguous(field)
        else:
            for key in ("card_name", "name", "skill_disc",
                        "skill_text", "evo_skill_disc",
                        "evo_skill_text", "card_image_url"):
                values = set()
                for m in re.finditer(
                        rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', html_text):
                    try:
                        values.add(json.loads(f'"{m.group(1)}"'))
                    except Exception:
                        values.add(unescape(m.group(1)))
                values.discard("")
                if len(values) == 1:
                    raw[key] = values.pop()
                elif len(values) > 1:
                    _mark_ambiguous(key)
            for key in ("cost", "atk", "life", "hp", "char_type",
                        "clan", "class", "type"):
                values = {int(m.group(1)) for m in re.finditer(
                    rf'"{key}"\s*:\s*"?(\d+)"?', html_text)}
                if len(values) == 1:
                    raw["clan" if key == "class" else key] = values.pop()
                elif len(values) > 1:
                    _mark_ambiguous(key)
    if not raw.get("card_image_url") and not raw.get("card_image_hash"):
        images = list(dict.fromkeys(_CARD_IMAGE_RE.findall(html_text)))
        if len(images) == 1:
            raw["card_image_url"] = images[0]
        elif len(images) > 1:
            _mark_ambiguous("card_image_url")

    extractor = _TextExtractor()
    try:
        extractor.feed(html_text)
    except Exception:
        pass
    sections = _split_detail_sections(extractor.lines)
    body_lines, evo_lines = sections["body"], sections["evo"]

    # 2. 卡名
    if not raw.get("card_name") and not raw.get("name"):
        for heading in extractor.headings:
            name = re.split(r"[|｜\-–—]", heading)[0].strip()
            if name and "shadowverse" not in name.lower() \
                    and not _EVO_HEADING_RE.match(name) \
                    and not _RELATED_HEADING_RE.match(name):
                raw["card_name"] = name
                break

    # 3. 標籤值（本體區段；進化標籤/區段歸 evo_*）
    def _int_values(lines, labels):
        values, evo_values = set(), set()
        for occ in _label_occurrences(lines, labels,
                                      allow_digit_suffix=True):
            text = occ["value"]
            if not text and occ["index"] + 1 < len(lines):
                text = lines[occ["index"] + 1].strip()
            m = re.fullmatch(r"(\d+)\s*(?:點|費|PP)?", text or "",
                             re.IGNORECASE)
            if m:
                (evo_values if occ["evo"] else values).add(
                    int(m.group(1)))
        return values, evo_values

    def _int_from(labels, field, raw_key, evo_key=None):
        values, evo_values = _int_values(body_lines, labels)
        evo_section_values, _ = _int_values(evo_lines, labels)
        evo_values |= evo_section_values
        if raw_key not in raw and not (
                field == "hp" and "life" in raw):
            if len(values) == 1:
                raw[raw_key] = values.pop()
            elif len(values) > 1:
                _mark_ambiguous(field)
        if evo_key and evo_key not in raw:
            if len(evo_values) == 1:
                raw[evo_key] = evo_values.pop()
            elif len(evo_values) > 1:
                _mark_ambiguous(evo_key)

    _int_from(["費用", "消費PP", "Cost"], "cost", "cost")
    _int_from(["攻擊力", "攻擊", "Attack", "ATK"], "atk", "atk",
              evo_key="evo_atk")
    _int_from(["生命值", "生命", "體力", "Life", "HP"], "hp", "life",
              evo_key="evo_life")

    # 4. 攻防 N/M：標籤緊鄰或整行；進化配對歸 evo，不混搭
    def _stat_pairs(lines):
        pairs, evo_pairs = set(), set()
        for line in lines:
            text = line.strip()
            m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", text)
            if m:
                pairs.add((int(m.group(1)), int(m.group(2))))
                continue
            for m in re.finditer(
                    r"(?:攻擊力|攻擊|攻防|ATK)\s*[:：]?\s*"
                    r"(\d+)\s*/\s*(\d+)", text, re.IGNORECASE):
                pair = (int(m.group(1)), int(m.group(2)))
                if "進化" in text[:m.start()]:
                    evo_pairs.add(pair)
                else:
                    pairs.add(pair)
        return pairs, evo_pairs

    pairs, evo_pairs = _stat_pairs(body_lines)
    evo_section_pairs, _ = _stat_pairs(evo_lines)
    evo_pairs |= evo_section_pairs
    if len(pairs) > 1:
        _mark_ambiguous("atk")
        _mark_ambiguous("hp")
    elif pairs:
        pair_atk, pair_life = pairs.pop()
        known_atk = raw.get("atk")
        known_life = raw.get("life", raw.get("hp"))
        if known_atk is None and known_life is None:
            raw["atk"], raw["life"] = pair_atk, pair_life
        elif known_atk == pair_atk and known_life is None:
            raw["life"] = pair_life
        elif known_life == pair_life and known_atk is None:
            raw["atk"] = pair_atk
        # 與已知單邊不一致：配對多半是進化/條件身材，不混搭
    if len(evo_pairs) == 1:
        pair_atk, pair_life = evo_pairs.pop()
        raw.setdefault("evo_atk", pair_atk)
        raw.setdefault("evo_life", pair_life)
    elif len(evo_pairs) > 1:
        _mark_ambiguous("evo_atk")
        _mark_ambiguous("evo_life")

    if "type" not in raw and "char_type" not in raw:
        type_values = set()
        for occ in _label_occurrences(
                body_lines, ["類型", "種類", "Type", "Card Type"]):
            if occ["evo"]:
                continue
            text = occ["value"]
            if not text and occ["index"] + 1 < len(body_lines):
                text = body_lines[occ["index"] + 1].strip()
            for zh, en in (("從者", "follower"), ("護符", "amulet"),
                           ("法術", "spell")):
                if zh in text or en in text.lower():
                    type_values.add(en)
        if len(type_values) == 1:
            raw["type"] = type_values.pop()
        elif len(type_values) > 1:
            _mark_ambiguous("type")

    if "clan" not in raw:
        class_values = set()
        for occ in _label_occurrences(body_lines, ["職業", "Class"]):
            if occ["evo"]:
                continue
            text = occ["value"]
            if not text and occ["index"] + 1 < len(body_lines):
                text = body_lines[occ["index"] + 1].strip()
            lowered = text.lower()
            found = {cid for name, cid in _CLASS_NAME_MAP.items()
                     if name in lowered}
            if found:
                class_values |= found
            elif re.fullmatch(r"\d+", text or ""):
                class_values.add(int(text))
        if len(class_values) == 1:
            raw["clan"] = class_values.pop()
        elif len(class_values) > 1:
            _mark_ambiguous("class_id")

    if not raw.get("skill_disc") and not raw.get("skill_text"):
        skill, evo_skill = _detail_skill_from_labels(
            body_lines,
            ["技能", "能力", "卡片能力", "Skill", "Card Skill"])
        if skill:
            raw["skill_disc"] = skill
        if evo_skill and not raw.get("evo_skill_disc") \
                and not raw.get("evo_skill_text"):
            raw["evo_skill_disc"] = evo_skill
    if not raw.get("evo_skill_disc") and not raw.get("evo_skill_text"):
        evo_skill, _ = _detail_skill_from_labels(
            evo_lines,
            ["技能", "能力", "卡片能力", "Skill", "Card Skill"])
        if evo_skill:
            raw["evo_skill_disc"] = evo_skill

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
    if not raw.get("skill_disc") and not raw.get("skill_text"):
        missing.append("skill")
    raw["missing_fields"] = missing
    if ambiguous:
        raw["ambiguous_fields"] = ambiguous
    return raw


def try_parse_card_payload(body_text: str, url: str = "",
                           image_lang: str = DEFAULT_CRAWL_LANG) -> tuple:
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
        items = extract_card_items(json.loads(text),
                                   image_lang=image_lang)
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


def cards_to_write(merged: dict, existing_cards: dict,
                   detail: bool = False) -> list:
    """決定本次 crawl 要寫入的 card_id（純函式）。

    - API/封包來源（source=api/payload）：一律寫入刷新，覆寫
      Step 4 的 dom_list stub（數值/技能由預設值補齊為真值）；
      寫入時由呼叫端保留既有 phash 與 effects_v2。
    - DOM 來源：只寫新卡（detail 模式另含 stub，與
      pending_card_ids 一致），避免以列表 stub 降級既有完整資料。
    """
    existing_cards = existing_cards or {}
    todo = []
    for cid, raw in (merged or {}).items():
        cid = str(cid)
        if (raw or {}).get("source") in ("api", "payload"):
            todo.append(cid)
        elif cid not in existing_cards:
            todo.append(cid)
        elif detail and (existing_cards[cid].get("source") == "dom_list"
                         or existing_cards[cid].get("name")
                         == f"Card_{cid}"):
            todo.append(cid)
    return todo


# Step105-2：11 張 fallback/demo 種子卡的四欄預設值（與
# create_starter_seed 的 seeds 字面量一致）。僅供
# backfill_starter_seed_fields 修復已存在於 cards.json 的舊
# 種子記錄使用；兩處取值若漂移，test_step105_2 會失敗。
_STARTER_SEED_IDS = (
    "101101", "101201", "101202", "101301", "101302", "101303",
    "101401", "101501", "101601", "101701", "101702",
)
_STARTER_SEED_FALLBACK_FIELDS = {
    "card_set_id": 0,
    "is_token": False,
    "deck_enabled_num": 3,
    "card_image_hash": "",
}


def backfill_starter_seed_fields(cards: dict) -> int:
    """補齊已在卡池內的 fallback 種子卡四欄（純函式，就地修改）。

    背景（Step105-2）：Step 104 只在 create_starter_seed 的
    seeds 字面量補了四欄，但該函式僅在卡池為空時執行；crawl
    的 cards_to_write 只寫入爬到的官方卡 id——已存在於
    cards.json 的 11 張舊種子記錄（Step 104 合併前寫入、無
    四欄）永遠不會被重寫；parse_raw_card 只處理爬蟲 raw，
    也不經過種子卡。因此本機重跑 crawl+compile 後驗證報告
    仍顯示 44 個缺漏警告（各欄 11/993）。
    本函式只補「缺鍵或值為 None」的欄位，絕不覆寫已有實值；
    card_image_hash 補 ""（無真實 hash，不編造），validator
    仍會將空字串計為缺漏，此 11 個警告為有意保留。
    回傳實際補過欄位的卡片張數。
    """
    if not isinstance(cards, dict):
        return 0
    repaired = 0
    for cid in _STARTER_SEED_IDS:
        card = cards.get(cid)
        if not isinstance(card, dict):
            continue
        changed = False
        for field, value in _STARTER_SEED_FALLBACK_FIELDS.items():
            if field not in card or card[field] is None:
                card[field] = value
                changed = True
        if changed:
            repaired += 1
    return repaired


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
        # Step36：主檔損壞時回退 .bak 並明示，不再啟動即 traceback；
        # 兩者皆壞才拋出（不捏造空卡池假成功）。
        data, source = read_json_with_backup(self.db_path)
        if not isinstance(data, dict):
            raise ValueError(f"cards.json 格式不符（應為 dict）: {self.db_path}")
        if source == "backup":
            print(f"[Database] 警告：{self.db_path} 損壞，"
                  "已改用備份 .bak 載入，請重跑 crawl/compile 修復")
        self.cards = data
        self.hash_index = [
            (cid, imagehash.hex_to_hash(info["phash"]), info)
            for cid, info in self.cards.items()
            if info.get("phash")
        ]

    def deck_cards(self, class_id=None) -> list:
        """可組牌卡池（排除衍生物/deck_enabled_num=0）。"""
        return deck_pool_cards(self.cards, class_id=class_id)

    def token_cards(self) -> list:
        """衍生物池：pHash 辨識與模擬器召喚保留，組牌排除。"""
        return token_cards(self.cards)

    def save(self):
        # Step36：原子寫入 + 備份，crawl 中斷不毀既有卡池
        atomic_write_json(self.db_path, self.cards, backup=True)

    def card_to_feature_vector(self, card: dict) -> np.ndarray:
        """將單張卡片轉為 16 維正規化物理特徵向量，供 DeepSets 網路使用。

        Step 17 熱路徑快取：ISMCTS 每葉節點編碼手牌，同一張卡
        反覆建向量。以 (id, cost, atk, hp, type) 為鍵快取唯讀
        基準向量並回傳複本（呼叫端會覆寫 vec[0] 為即時費用，
        不可回傳快取本體）。keywords/effects 視為卡片靜態資料；
        crawl/compile 更新卡片時 cost/atk/hp/type 變化會使鍵
        不同而自動失效。無 id 的合成卡不快取。

        Step26A 佈局見 config：hand 16 維已滿，潛行/威壓與
        ramp 打包通道 13、Step22 旗標以 <1/8 偏移打包通道
        14（可唯一解碼）；vec[3] 改類型碼（從者1/護符0.5/
        法術0.25）使 0 費無效果法術不被 SetEncoder mask
        誤判空位。快取鍵加入關鍵字/旗標碼，compile 更新
        關鍵字或旗標時自動失效。
        """
        v2 = card.get("effects_v2") or {}
        kw = list(card.get("keywords", []) or [])
        for k in v2.get("keywords", []) or []:
            if k not in kw:
                kw.append(k)
        flags = tuple(bool(v2.get(f, card.get(f, False))) for f in
                      ("untargetable", "immune_damage",
                       "cannot_attack", "double_attack"))
        cid = card.get("id")
        cache_key = None
        if cid:
            cache_key = (str(cid), card.get("cost", 0),
                         card.get("atk", 0), card.get("hp", 0),
                         card.get("type"), tuple(sorted(kw)), flags,
                         tuple(sorted((card.get("effects") or {}).items())),
                         # Step331：類別特徵讀 branches，入快取鍵
                         branches_fingerprint(v2.get("branches")),
                         bool(v2.get("is_emblem")),
                         bool(v2.get("fusion_target")))
            cache = getattr(self, "_feature_cache", None)
            if cache is None:
                cache = self._feature_cache = {}
            hit = cache.get(cache_key)
            if hit is not None:
                return hit.copy()
        vec = np.zeros(ITEM_DIM, dtype=np.float32)
        eff = card.get("effects", {}) or {}
        vec[0] = min(10, max(0, int(card.get("cost", 0) or 0))) / 10.0
        vec[1] = min(15, max(0, int(card.get("atk", 0) or 0))) / 12.0
        vec[2] = min(15, max(0, int(card.get("hp", 0) or 0))) / 12.0
        vec[3] = {"follower": 1.0, "amulet": 0.5}.get(
            card.get("type"), 0.25)
        vec[4] = 1.0 if "storm" in kw else 0.0
        vec[5] = 1.0 if "rush" in kw else 0.0
        vec[6] = 1.0 if "ward" in kw else 0.0
        vec[7] = 1.0 if "bane" in kw else 0.0
        vec[8] = 1.0 if "drain" in kw else 0.0
        flag_code = (8 * flags[0] + 4 * flags[1]
                     + 2 * flags[2] + flags[3])
        # Step331 效果類別語意特徵：通道 9-15 由全分支
        # 類別量級+14 語意位偏移組成（effect_features），
        # 取代只計無條件入場曲的 legacy 摘要（76% 牌效
        # 不可見）。無 branches 卡退回 legacy 量級。
        vec[9:16] = hand_category_channels(
            card, eff, "ambush" in kw, "intimidate" in kw,
            flag_code)
        if cache_key is not None:
            if len(cache) >= 8192:
                cache.clear()
            cache[cache_key] = vec.copy()
        return vec

    def create_starter_seed(self):
        """建立包含七職業代表機制與主流牌組原型的種子資料庫"""
        # Step104-3：fallback/demo 種子卡（非官方卡，不在 official_cht.json
        # 內，僅供 fallback meta 牌組與無爬蟲時的種子卡池使用）。
        # 四欄補齊說明：
        # - card_set_id=0：無所屬真實卡包。取 0 而不用 10000，是
        #   為了不謊稱屬於基礎彈（會把 10000 彈張數 56 虛增為 67）
        #   ；不用 "fallback" 字串，是 data_validation 會對非數字
        #   彈號另報 non_numeric_card_set_id 警告。0 為數字且數值
        #   最小，排序永遠最舊，不會進入最新 6 彈編譯範圍（與現況
        #   id 前綴推定為 10001 舊彈、跳過編譯的行為一致）。
        # - is_token=False：可組牌的 demo 卡，非召喚衍生物。
        # - deck_enabled_num=3：官網預設值（982 張官方卡皆為 3），
        #   與 fallback 牌組實際以 x3 使用一致；is_deck_card /
        #   deck_copy_cap 據此判定可組牌、同名上限 3。
        # - card_image_hash=""：無官網卡圖、無可填的真實 hash；
        #   build_card_image_url("") 回 ""，不組裝假圖 URL。
        #   注意：data_validation 把空字串視為缺漏，11 張的
        #   card_image_hash 警告會保留（誠實值，見 test_step104_3）。
        seeds = [
            {"id": "101101", "name": "迅捷劍士", "class_id": 2, "cost": 1, "atk": 1, "hp": 1, "type": "follower", "target": "none", "keywords": ["storm"], "effects": {}, "raw_text": "疾馳", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101201", "name": "疾馳海盜", "class_id": 2, "cost": 2, "atk": 3, "hp": 1, "type": "follower", "target": "none", "keywords": ["storm"], "effects": {}, "raw_text": "疾馳", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101202", "name": "戰術過牌", "class_id": 0, "cost": 2, "atk": 0, "hp": 0, "type": "spell", "target": "none", "keywords": [], "effects": {"draw": 2}, "raw_text": "抽取2張卡片。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101301", "name": "烈焰魔彈", "class_id": 3, "cost": 3, "atk": 0, "hp": 0, "type": "spell", "target": "opp_follower", "keywords": [], "effects": {"dmg_follower": 3}, "raw_text": "給予1個敵方從者3點傷害。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101302", "name": "龍之啟示", "class_id": 4, "cost": 3, "atk": 0, "hp": 0, "type": "spell", "target": "none", "keywords": [], "effects": {"ramp": 1}, "raw_text": "使自己的PP最大值+1。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101303", "name": "鋼鐵守護者", "class_id": 6, "cost": 3, "atk": 2, "hp": 4, "type": "follower", "target": "none", "keywords": ["ward"], "effects": {"heal": 2}, "raw_text": "守護 入場曲 回復自己的主戰者2點生命值。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101401", "name": "突進騎士", "class_id": 2, "cost": 4, "atk": 4, "hp": 3, "type": "follower", "target": "none", "keywords": ["rush"], "effects": {}, "raw_text": "突進", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101501", "name": "致命暗殺者", "class_id": 5, "cost": 3, "atk": 2, "hp": 3, "type": "follower", "target": "none", "keywords": ["bane", "rush"], "effects": {}, "raw_text": "突進 必殺", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101601", "name": "連擊妖精使", "class_id": 1, "cost": 2, "atk": 2, "hp": 2, "type": "follower", "target": "my_follower", "keywords": [], "effects": {"buff_atk": 2, "buff_hp": 1}, "raw_text": "入場曲 給予1個自己的從者+2/+1。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101701", "name": "終焉霸主龍", "class_id": 4, "cost": 7, "atk": 6, "hp": 6, "type": "follower", "target": "none", "keywords": ["storm", "ward"], "effects": {"dmg_face": 2, "sevo_face": 2}, "raw_text": "疾馳 守護 入場曲 給予敵方主戰者2點傷害。超進化時 給予敵方主戰者2點傷害。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
            {"id": "101702", "name": "創造物核心", "class_id": 7, "cost": 5, "atk": 4, "hp": 5, "type": "follower", "target": "opp_follower", "keywords": ["ward"], "effects": {"dmg_follower": 4, "draw": 1}, "raw_text": "守護 入場曲 給予1個敵方從者4點傷害。抽取1張卡片。", "card_set_id": 0, "is_token": False, "deck_enabled_num": 3, "card_image_hash": ""},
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
            atomic_write_json(META_ARCHETYPES_PATH, archetypes,
                              backup=True)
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

    def crawl_via_playwright(
            self, max_pages: int = DEFAULT_CRAWL_MAX_PAGES,
                             detail: bool = False,
                             lang: str = DEFAULT_CRAWL_LANG,
                             page_delay: float = CRAWL_PAGE_DELAY_SEC,
                             detail_delay: float = CRAWL_DETAIL_DELAY_SEC,
                             log_path: str = CRAWL_NETWORK_LOG_PATH):
        """爬取官網全卡池（Step 5：API 優先 + DOM fallback）。

        流程：
        1. 先開啟 /<lang>/deck/cardslist/ 第一頁建立 cookie/語言
           context（攔截其 CardList API 回應），再以 Playwright
           request context（共享 cookie，帶 Referer/Accept-Language）
           逐頁開啟 ?page=N 攔截頁面自身 CardList 回應
           （Step85；直接請求 offset>0 實機回日文），
           直到回傳不足 30 張或為空。API 回應含完整數值/技能，
           成功時不需逐張詳情頁，--detail 會提示並略過。
        2. API 失敗或不完整時改用 DOM fallback：逐頁開啟列表頁，
           從 DOM 擷取 card_id + 卡圖 URL 建庫（數值為預設）。
        3. detail=True 且 API 未完整成功時，逐張開啟詳情頁補
           卡名/費用/攻防/類型/職業/技能（耗時長，可中斷續跑）。
        所有 response 記錄到 network log，解析失敗原因不吞掉。
        禮貌爬取：請求間延遲、失敗重試上限；API 資料覆寫既有
        dom_list stub（保留 phash/effects_v2），DOM 不降級既有資料。
        完全抓不到任何卡片時明確警告並退回種子卡池。
        回傳 bool（Step33 S4）：True=實際抓到卡片並建庫；
        False=playwright/Chromium 缺失或完全抓不到（保留既有
        卡池/種子），呼叫端應以非零結束碼告知腳本鏈。
        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            # Step35A：與 Chromium 啟動失敗/完全抓不到兩路徑
            # 一致，既有卡池不被種子覆寫落檔（原無條件
            # create_starter_seed 會把 993 張 cards.json 洗掉）
            print("[Database] 未安裝 playwright。")
            if self.cards:
                print("[Database] 保留既有卡片庫，不覆寫。")
            else:
                print("[Database] 改用種子卡池。")
                self.create_starter_seed()
            return False

        network_entries = []   # 診斷 log：所有 response
        captured = {}          # card_id -> raw（封包解析結果，欄位最完整）
        api_cards = {}         # card_id -> raw（CardList API 來源）
        dom_cards = {}         # card_id -> raw（DOM 列表擷取）
        api_complete = False   # API 是否抓到最後一頁（不足 30 張）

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
            items, error = try_parse_card_payload(
                body, url=response.url, image_lang=lang)
            if error:
                entry["note"] = f"候選封包解析失敗: {error}"
                return
            # Step84：錯語言封包不入池（語言 context 未建立時
            # 第一回應可能為預設日文，setdefault 會毒化整池）
            assessment = assess_card_items_language(items, lang)
            if not assessment["ok"]:
                entry["note"] = (f"語言錯誤封包已丟棄："
                                 f"{assessment['reason']}")
                return
            is_api = CARD_LIST_API_PATH.lower() in response.url.lower()
            new_count = 0
            for item in items:
                cid = str(item.get("card_id") or item.get("id") or "")
                if cid and cid not in captured:
                    captured[cid] = item
                    new_count += 1
                if cid and is_api and cid not in api_cards:
                    api_cards[cid] = item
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

        def fetch_api_page(page, offset, referer):
            """抓一頁 CardList（Step85 逐頁頁面自身回應）。

            Step84 實機：offset=0 頁面自身回應中文正確，
            offset=30 直接請求（重建 context 重試）仍回日文，
            故每頁改開 ?page=N 攔截頁面自身回應，頁內 fetch
            與直接請求僅作備援（fetch_card_list_page 三路
            皆逐頁驗語言）。回傳 (items, ok)。
            """
            last_note = ""
            for attempt in range(CRAWL_MAX_RETRIES + 1):
                result = fetch_card_list_page(
                    page, offset, lang, referer, log=print)
                entry = {"status": "", "content_type": "",
                         "url": result["url"] or
                         build_card_list_api_url(offset),
                         "note": "-"}
                if result["ok"]:
                    entry["note"] = (
                        f"API 解析出 {len(result['items'])} 張卡片"
                        f"（來源 {result['source']}）")
                    network_entries.append(entry)
                    return result["items"], True
                entry["note"] = f"API 抓取失敗: {result['error']}"
                network_entries.append(entry)
                last_note = entry["note"]
                print(f"[Database] API offset={offset} "
                      f"{entry['note']}"
                      + (f"，重試（第 {attempt + 1}/"
                         f"{CRAWL_MAX_RETRIES + 1} 次）"
                         if attempt < CRAWL_MAX_RETRIES else ""))
                if attempt < CRAWL_MAX_RETRIES:
                    time.sleep(1.0 + attempt)
            print(f"[Database] API offset={offset} 失敗"
                  f"（已重試 {CRAWL_MAX_RETRIES} 次）: {last_note}")
            return [], False

        interrupted = False
        with sync_playwright() as p, httpx.Client(timeout=15.0) as http_client:
            # Step 32 G6：Chromium 本體不隨 exe 打包（見
            # PACKAGING.md），未安裝時 launch 會拋例外；友善
            # 失敗印中文修復提示並退種子/保留既有卡池，
            # 不 traceback、不覆寫既有 cards.json。
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as exc:
                print(f"[Database] 無法啟動 Chromium"
                      f"（{type(exc).__name__}: {exc}）。")
                print("[Database] Chromium 可能尚未安裝：原始碼版"
                      "請執行 python -m playwright install "
                      "chromium 後重跑 crawl；打包 exe 版需先在"
                      "該機安裝 Chromium（exe 本身不含瀏覽器），"
                      "或改用已備好的 data/cards.json。")
                if self.cards:
                    print("[Database] 保留既有卡片庫，不覆寫。")
                else:
                    print("[Database] 改用種子卡池。")
                    self.create_starter_seed()
                return False
            context = new_language_context(browser, lang)
            page = context.new_page()
            page.on("response", handle_response)
            try:
                # --- 1. API 優先：先開列表第一頁建立 cookie/語言 ---
                # Step84：等頁面自身 CardList 回應並驗證語言，
                # 不再 goto+400ms 就直接打 API（context 未建立
                # 時回預設日文）。語言確證錯誤時中止並保留
                # 既有卡池，不拿日文覆寫中文 cards.json。
                list_url = build_card_list_url(1, lang=lang)
                established = establish_language_context(
                    page, list_url, lang, log=print)
                if established["assessment"] and \
                        not established["assessment"]["ok"]:
                    print(f"[Database] 語言 context 建立失敗"
                          f"（{established['error']}），中止 crawl，"
                          "保留既有卡片庫不覆寫；請確認網路後重跑，"
                          "並提供 network log。")
                    try:
                        write_network_log(
                            network_entries, path=log_path,
                            summary="語言 context 建立失敗，中止 crawl")
                    except Exception:
                        pass
                    return False
                if not established["ok"]:
                    print(f"[Database] 語言 context 未確認"
                          f"（{established['error']}），改以逐頁"
                          "語言驗證把關直接請求/DOM fallback。")
                if established["assessment"] and \
                        established["assessment"]["verified"]:
                    print(f"[Database] 語言 context 已建立"
                          f"（{lang}，假名佔比 "
                          f"{established['assessment']['kana_ratio']:.1%}）")
                try:
                    for item in parse_card_list_dom(page.content(),
                                                    base_url=list_url):
                        dom_cards.setdefault(item["card_id"], item)
                except Exception:
                    pass
                if api_cards and not should_continue_api_pagination(
                        len(api_cards)):
                    api_complete = True
                    print(f"[Database] API 第 1 頁（攔截）共 "
                          f"{len(api_cards)} 張，不足一頁，抓取完成。")
                else:
                    # 第一頁攔截到滿 30 張時從 offset=30 續抓；
                    # 攔截不到時從 offset=0 直接請求。
                    start_offset = (CARD_LIST_API_PAGE_SIZE if api_cards
                                    else 0)
                    offsets = [o for o in api_page_offsets(max_pages)
                               if o >= start_offset]
                    for offset in offsets:
                        items, ok = fetch_api_page(page, offset, list_url)
                        if not ok:
                            break
                        for item in items:
                            cid = str(item.get("card_id")
                                      or item.get("id") or "")
                            if cid:
                                api_cards.setdefault(cid, item)
                                captured.setdefault(cid, item)
                        print(f"[Database] API offset={offset} 完成，"
                              f"本頁 {len(items)} 張，累計 "
                              f"{len(api_cards)} 張")
                        if not should_continue_api_pagination(len(items)):
                            api_complete = True
                            break
                        if page_delay > 0:
                            time.sleep(page_delay)
                    else:
                        if offsets:
                            print(f"[Database] 警告：已達 --max-pages="
                                  f"{max_pages} 上限，API 可能未抓完；"
                                  "請加大 --max-pages 重跑。")
                if api_complete:
                    print(f"[Database] API 抓取完成：共 {len(api_cards)} "
                          "張（含完整費用/攻防/技能）。")
                    if api_cards:
                        sample = next(iter(api_cards.values()))
                        print(f"[Database] API 範例卡：{sample.get('name')}"
                              f"（費用 {sample.get('cost')}、"
                              f"類型 {sample.get('type')}）"
                              "；若卡名非中文，請提供 network log "
                              "確認語言 context。")

                # --- 2. DOM fallback（API 未完整成功時）---
                if not api_complete:
                    print("[Database] API 未完整成功，改用 DOM "
                          "fallback 逐頁擷取列表。")
                    for page_idx in range(1, max_pages + 1):
                        prev_total = len(captured) + len(dom_cards)
                        url = build_card_list_url(page_idx, lang=lang)
                        if not goto_with_retry(page, url):
                            if page_idx == 1 and not dom_cards:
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
                                       card_image_url(item, lang=lang)
                                       or base.get("card_image_url", ""),
                                   "source": item.get("source")
                                   or "payload"}

                # --- 寫入結果：API 刷新覆寫 stub，DOM 只寫新卡 ---
                added = 0
                todo = cards_to_write(merged, self.cards, detail=detail)
                for cid in todo:
                    raw = merged[cid]
                    existing = self.cards.get(cid)
                    phash_str = (existing or {}).get("phash", "")
                    if not phash_str:
                        phash_str = self._fetch_phash(
                            http_client, card_image_url(raw, lang=lang)
                            or raw.get("card_image_url", ""))
                    parsed = parse_raw_card(raw, phash_str)
                    if parsed is None:
                        continue
                    parsed["source"] = raw.get("source", "")
                    parsed["image_url"] = (
                        card_image_url(raw, lang=lang)
                        or raw.get("card_image_url", ""))
                    # API 刷新不遺失 LLM 編譯的效果（effects_v2）
                    if existing and existing.get("effects_v2"):
                        parsed["effects_v2"] = existing["effects_v2"]
                    self.cards[cid] = parsed
                    added += 1
                if added:
                    self.save()
                print(f"[Database] 列表階段完成：共 {len(merged)} 張，"
                      f"本次寫入 {added} 張，資料庫共 {len(self.cards)} 張。")

                # --- 3. 詳情頁（API 成功時不需逐張開啟）---
                if detail and api_complete:
                    print("[Database] API 已取得完整卡片數值與技能，"
                          "不需逐張開啟詳情頁（--detail 已略過）。")
                elif detail and merged:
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
                elif api_complete:
                    print("[Database] API 資料已含完整數值與技能，"
                          "不需加 --detail 逐張開啟詳情頁。")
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

        summary = (f"API 解析 {len(api_cards)} 張"
                   f"（{'完整' if api_complete else '未完整'}）、"
                   f"封包解析 {len(captured)} 張、DOM 列表 "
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
            return False
        # Step105-2：修復已在卡池內的舊 fallback 種子卡四欄
        # （見 backfill_starter_seed_fields；create_starter_seed
        #  只在空庫時執行、crawl 只寫爬到的官方卡 id，舊記錄
        #  否則永遠不會被補欄）。置於最終 save 之前，修復隨
        #  本次 crawl 落檔，下游 compile 驗證即見效。
        repaired = backfill_starter_seed_fields(self.cards)
        if repaired:
            print(f"[Database] 已補齊 {repaired} 張 fallback 種子卡"
                  "的四欄（card_set_id/is_token/deck_enabled_num/"
                  "card_image_hash）。")
        self.save()
        self.load()
        if api_complete and not interrupted:
            print(f"[Database] 全卡池建庫完成，共 {len(self.cards)} 張卡片。")
            return True
        # Step70：API 未抓到最後一頁時，即使 DOM/封包有部分
        # 卡片也不能回成功；否則 setup_all 會拿不完整/舊技能
        # 文字繼續 compile 與訓練。部分進度已保存，重跑續抓。
        print("[Database] 警告：卡池抓取未完整（API 未到最後一頁"
              "或已中斷），部分進度已保存；請重跑 crawl，"
              "不要直接 compile/train。")
        return False

    def rank_crop_candidates(self, bgr_crop: np.ndarray,
                             top_n: int = 5,
                             fractions_list: list = None) -> list:
        """回傳 pHash 候選排名（無門檻，供診斷模式顯示）。

        每筆 {"id", "name", "dist", "fractions", "card"}，dist 為
        多假設裁切（Step 7）下的最小距離，fractions 為命中的
        假設窗。fractions_list 可傳場上專用假設（Step 18）。
        無 hash_index/空裁切回空清單。
        """
        if not self.hash_index or bgr_crop is None or bgr_crop.size == 0:
            return []
        pil_img = Image.fromarray(cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB))
        query_hashes = query_art_hashes(pil_img, fractions_list)
        ranked = []
        for cid, db_hash, info in self.hash_index:
            dist, fractions = min(
                ((q_hash - db_hash, frac) for frac, q_hash in query_hashes),
                key=lambda x: x[0])
            ranked.append({"id": cid, "name": info.get("name", "?"),
                           "dist": int(dist), "fractions": fractions,
                           "card": info})
        ranked.sort(key=lambda x: (x["dist"], str(x["id"])))
        return ranked[:top_n] if top_n else ranked

    def identify_crop_detailed(self, bgr_crop: np.ndarray,
                               max_dist: int = 10,
                               min_margin: int = 3) -> dict | None:
        """pHash 辨識含信心檢查（Step 6 門檻 + Step 7 多假設裁切）。

        回傳 {"card", "dist", "second_dist", "margin", "fractions"}
        或 None：
        - 最佳距離 > max_dist：未知，不亂猜。
        - 次佳（不同 card id）與最佳差距 < min_margin：歧義
          （異畫/衍生物插畫相近），回 None 視為 unknown；
          唯一例外是最佳距離 0 且次佳 >0 的完全命中。
        距離為多假設裁切的最小值（手牌底部裁切/傾斜容忍）。
        辨識池含衍生物（場上 token 也需辨識），與組牌池不同。
        """
        ranked = self.rank_crop_candidates(bgr_crop, top_n=0)
        if not ranked:
            return None
        best = ranked[0]
        best_dist, best_cid = best["dist"], best["id"]
        if best_dist > max_dist:
            return None
        second_dist = next(
            (r["dist"] for r in ranked[1:] if r["id"] != best_cid), 64)
        margin = second_dist - best_dist
        if margin < min_margin and not (best_dist == 0 and margin >= 1):
            return None
        return {"card": best["card"], "dist": int(best_dist),
                "second_dist": int(second_dist), "margin": int(margin),
                "fractions": best["fractions"]}

    def identify_crop(self, bgr_crop: np.ndarray, max_dist: int = 10,
                      min_margin: int = 3) -> dict | None:
        found = self.identify_crop_detailed(
            bgr_crop, max_dist=max_dist, min_margin=min_margin)
        return found["card"] if found else None

    def identify_board_crop_detailed(
            self, bgr_crop: np.ndarray, ocr_atk=None, ocr_hp=None,
            ocr_cost=None, max_dist: int = 14,
            min_margin: float = 3.0) -> dict | None:
        """場上從者辨識（Step 18）：場上專用多假設裁切 + 攻防消歧。

        場上無卡名可 OCR，pHash 為主證據；攻防徽章 OCR 為
        第二證據（score_board_candidates 調整距離並排除法術）。
        門檻以 adj_dist 判斷：原始距離上限放寬至 max_dist
        （場上格子與全卡圖差異大於手牌），但須有攻防證據
        支持（stat_bonus<0）才接受 dist>10 的候選，避免
        純 pHash 弱證據亂猜。回傳含 card/dist/adj_dist/
        margin/stat_bonus/fractions 或 None。
        """
        ranked = self.rank_crop_candidates(
            bgr_crop, top_n=0, fractions_list=board_query_fractions())
        scored = score_board_candidates(ranked, ocr_atk, ocr_hp, ocr_cost)
        if not scored:
            return None
        best = scored[0]
        second_adj = next(
            (r["adj_dist"] for r in scored[1:]
             if r["id"] != best["id"]),
            64.0)
        margin = second_adj - best["adj_dist"]
        # Step30: 護符無攻防證據，type=amulet（舊資料 "3"）
        # 且 margin>=4 時，dist 上限由 max_dist 放寬至 18，
        # 並免除 dist>10 須攻防證據的限制。門檻待實機 diag
        # 定版（Step31 測試先鎖現行行為）。
        is_amulet = str(
            (best.get("card") or {}).get("type", "")).lower() \
            in ("amulet", "3")
        amulet_relaxed = is_amulet and margin >= 4
        dist_limit = 18 if amulet_relaxed else max_dist
        if best["dist"] > dist_limit:
            return None
        if (best["dist"] > 10 and best["stat_bonus"] >= 0
                and not amulet_relaxed):
            return None
        if margin < min_margin and not (best["dist"] == 0 and margin >= 1):
            return None
        return {"card": best["card"], "dist": int(best["dist"]),
                "adj_dist": float(best["adj_dist"]),
                "second_adj_dist": float(second_adj),
                "margin": float(margin),
                "stat_bonus": float(best["stat_bonus"]),
                "fractions": best["fractions"]}

    def identify_board_crop(self, bgr_crop: np.ndarray, ocr_atk=None,
                            ocr_hp=None, ocr_cost=None) -> dict | None:
        found = self.identify_board_crop_detailed(
            bgr_crop, ocr_atk=ocr_atk, ocr_hp=ocr_hp, ocr_cost=ocr_cost)
        return found["card"] if found else None

    def match_card_name(self, ocr_text,
                        min_score: float = 0.55,
                        ocr_cost: int | None = None) -> dict | None:
        """OCR 卡名模糊比對（Step 8 主要路徑；Step 11 費用消歧）。"""
        return match_card_name(ocr_text, self.cards,
                               min_score=min_score, ocr_cost=ocr_cost)


# --- 卡名 OCR 模糊比對（Step 8）---
# 實機 diag 顯示手牌 pHash 最佳距離 14-18、margin 0-2 且候選錯誤，
# 光調門檻無法救回；手牌頂部卡名橫幅清晰可見，改以 OCR 卡名
# 為主要辨識、pHash 輔助驗證。比對容忍 OCR 錯字（編輯距離）、
# 橫幅截斷（子字串）、標點/空白差異；資料庫混有日文名卡片，
# OCR 為中文時日文名相似度自然偏低，不需特別排除，但同分時
# 優先中文名（遊戲語言為繁中）。

def normalize_card_name(text) -> str:
    """正規化卡名供比對：去空白與常見標點、全形轉半形。

    Step 13：NFKC 統一全/半形（＆→&、全形英數→半形、半形
    片假名→全形），並去除 & 等連接符——實機 build-meta
    證據顯示雙人卡「恩愛の大地テトラ&ラティカ」等因牌表
    半形 & 與 API 名稱分隔符不同而對應不到。
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate({0x3000: " ", 0xFF0E: ".", 0x30FB: "·",
                     0xFF3F: "_"})
    # CO255：貼上卡名可能夾 BOM/零寬空格（strip/\s 不涵蓋）
    s = re.sub(r"[\s\ufeff\u200b\u2060\-—–_·・.。,'\"「」『』【】\[\]()（）:：;；!！?？/\\|&＆+＋~～]+",
               "", s)
    return s.strip().lower()


def clean_ocr_card_name(text) -> str:
    """清理手牌橫幅 OCR 文字（Step 9，純函式）。

    格位偏移時橫幅裁切會混入費用圓圈數字與鄰卡片段，實機
    diag 讀到「神域1」「1神域的！9」「9奧夜花台·釋」。
    卡名本身不含阿拉伯數字，故先去除所有數字與標點/空白，
    只留文字字元（中日文/假名/拉丁字母）再比對：
    「神域1」→「神域」、「1神域的！9」→「神域的」。
    """
    s = normalize_card_name(text)
    s = re.sub(r"[0-9０-９]+", "", s)
    return s


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _lcs_len(a: str, b: str) -> int:
    """最長共同子序列長度（容忍 OCR 插入錯字，如「台」代「·」）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb
                       else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def card_name_similarity(ocr_text, card_name) -> float:
    """OCR 文字與卡名的相似度 0..1（Step 9 放寬）。

    OCR 先經 clean_ocr_card_name 清理（去費用數字/標點）。
    計分取三者最高：
    - 編輯距離相似度（錯字容忍）
    - 子字串：清理後文字（長度>=2）為卡名子字串時給高分
      0.78+0.22*覆蓋率（「神域」→「神域的物證」約 0.87；
      單字子字串不給此加成，避免「的/之」亂命中）
    - LCS 比例*0.92（「奧夜花台釋」vs「奧夜花釋鋼」約 0.74）
    同分歧義（如「神域」同時命中多張神域卡）由 match_card_name
    的 margin/candidates 呈現，交雙證據裁決，不在此硬分高下。
    """
    a, b = clean_ocr_card_name(ocr_text), normalize_card_name(card_name)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    dist = _edit_distance(a, b)
    score = 1.0 - dist / max(len(a), len(b))
    if len(a) >= 2 and a in b:
        score = max(score, 0.78 + 0.22 * len(a) / len(b))
    elif len(b) >= 2 and b in a:
        score = max(score, 0.78 + 0.22 * len(b) / len(a))
    score = max(score, 0.92 * _lcs_len(a, b) / max(len(a), len(b)))
    return round(max(0.0, min(1.0, score)), 4)


def _has_kana(text: str) -> bool:
    return any("぀" <= c <= "ヿ" for c in str(text or ""))


def match_card_name(ocr_text, cards: dict,
                    min_score: float = 0.55,
                    ocr_cost: int | None = None) -> dict | None:
    """以 OCR 卡名在卡池中模糊比對，回傳最佳候選或 None。

    回傳 {"card", "id", "name", "score", "adj_score",
    "second_score", "margin", "candidates", "cleaned",
    "ocr_cost"}。candidates 為達門檻的不同卡名候選（每卡名
    取最佳一張），供雙證據裁決。

    Step 11 消歧：實機「奧夜花·釋鋼」（9 費）OCR 只讀到
    「奧夜花」，被同前綴「奧夜花の開戰」以 score 0.89 對
    0.874、margin 0.0157 誤判。故在低 margin 歧義窗
    （raw score 距最佳 <=0.10）內調整排序分 adj_score：
    - 費用相符 +0.06、費用不符 -0.12（ocr_cost 為費用圓圈
      OCR 值；卡片費用未知時不調整）
    - 含日文假名的卡名 -0.03（遊戲語言繁中，中文名優先）
    歧義窗外不調整，避免費用 OCR 誤讀翻轉明確的卡名比對。
    margin 以 adj_score 計算，呈現消歧後的信心差距。
    """
    cleaned = clean_ocr_card_name(ocr_text)
    if not cleaned or not cards:
        return None
    scored = []
    for cid, info in cards.items():
        info = info or {}
        name = info.get("name") or ""
        score = card_name_similarity(ocr_text, name)
        if score < min_score:
            continue
        bonus = (0 if _has_kana(name) else 1,
                 0 if info.get("is_token") else 1)
        scored.append({"score": score, "bonus": bonus,
                       "id": str(cid), "card": info, "name": name,
                       "cost": info.get("cost")})
    if not scored:
        return None
    top_raw = max(t["score"] for t in scored)
    for t in scored:
        adj = t["score"]
        if top_raw - t["score"] <= 0.10:
            if _has_kana(t["name"]):
                adj -= 0.03
            if ocr_cost is not None and t["cost"] is not None:
                adj += 0.06 if int(t["cost"]) == int(ocr_cost) else -0.12
        t["adj_score"] = round(adj, 4)
    scored.sort(key=lambda t: (t["adj_score"], t["bonus"]), reverse=True)
    # 每個不同卡名只留最佳一張（同名 token/異畫不佔候選位）
    candidates, seen_names = [], set()
    for t in scored:
        key = normalize_card_name(t["name"])
        if key in seen_names:
            continue
        seen_names.add(key)
        candidates.append({"card": t["card"], "id": t["id"],
                           "name": t["name"], "score": t["score"],
                           "adj_score": t["adj_score"],
                           "cost": t["cost"]})
    best = candidates[0]
    second = candidates[1]["adj_score"] if len(candidates) > 1 else 0.0
    return {"card": best["card"], "id": best["id"],
            "name": best["name"],
            "score": best["score"], "adj_score": best["adj_score"],
            "second_score": second,
            "margin": round(best["adj_score"] - second, 4),
            "candidates": candidates[:5], "cleaned": cleaned,
            "ocr_cost": ocr_cost}
