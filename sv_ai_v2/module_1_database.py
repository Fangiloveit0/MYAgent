import os
import re
import json
from io import BytesIO
import cv2
import httpx
import numpy as np
from PIL import Image
import imagehash
from config import CARDS_DB_PATH, META_ARCHETYPES_PATH, ITEM_DIM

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
#   C_<card_id>.png；WB 的 card_image_url 欄位與 assets 路徑未驗證，
#   僅在 payload 自帶 URL 時使用，不再臆測組裝 WB 圖片網址。
CARD_LIST_URL_TEMPLATE = (
    "https://shadowverse-wb.com/cht/deck/cardslist/"
    "?page={page}&class=0,1,2,3,4,5,6,7&cost=0,1,2,3,4,5,6,7,8,9,10"
)  # 路徑已查證存在；查詢參數（page/class/cost）未驗證，見報告。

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


def is_card_payload_url(url: str, content_type: str = "") -> bool:
    """判斷攔截到的回應是否可能是卡片清單 JSON（純函式）。

    條件：JSON content-type，且 URL 路徑含 card 相關字樣；排除
    圖片/靜態資源副檔名，避免把非資料封包送進解析層。
    """
    if "json" not in (content_type or "").lower():
        return False
    lowered = (url or "").lower()
    if any(lowered.split("?")[0].endswith(ext)
           for ext in (".png", ".jpg", ".jpeg", ".webp", ".css", ".js")):
        return False
    return "card" in lowered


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

    def crawl_via_playwright(self, max_pages: int = 35):
        """攔截官網前端請求的卡片清單 JSON 封包，寫入全卡池數值與中央插畫 pHash。

        注意（Step 3 查證）：cardslist 頁面存在但為 JS 渲染，XHR 端點
        與查詢參數未見公開文件、未實機驗證；欄位映射以舊版 portal
        API 文件為據並容忍別名（見 parse_raw_card）。攔不到資料時
        明確警告並退回種子卡池，不靜默假裝建庫成功。
        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("[Database] 未安裝 playwright，改用種子卡池。")
            self.create_starter_seed()
            return

        captured_cards = []
        seen_ids = set()

        def handle_response(response):
            headers = getattr(response, "headers", {}) or {}
            if not is_card_payload_url(response.url,
                                       headers.get("content-type", "")):
                return
            try:
                items = extract_card_items(response.json())
            except Exception:
                return
            for item in items:
                cid = str(item.get("card_id") or item.get("id") or "")
                if cid and cid not in seen_ids:
                    seen_ids.add(cid)
                    captured_cards.append(item)

        with sync_playwright() as p, httpx.Client(timeout=10.0) as http_client:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.on("response", handle_response)

            for page_idx in range(1, max_pages + 1):
                prev_count = len(captured_cards)
                url = CARD_LIST_URL_TEMPLATE.format(page=page_idx)
                page.goto(url, wait_until="networkidle", timeout=20000)
                page.wait_for_timeout(400)
                if len(captured_cards) == prev_count:
                    break
                print(f"[Database] 第 {page_idx} 頁封包攔截完成，累計捕獲 {len(captured_cards)} 筆原始資料")

            browser.close()

            added = 0
            for raw in captured_cards:
                cid = str(raw.get("card_id") or raw.get("id") or "")
                if not cid or cid in self.cards:
                    continue
                phash_str = ""
                img_url = card_image_url(raw)
                if img_url:
                    try:
                        r = http_client.get(img_url)
                        if r.status_code == 200:
                            phash_str = compute_art_phash(
                                Image.open(BytesIO(r.content)).convert("RGB"))
                    except Exception:
                        pass
                parsed = parse_raw_card(raw, phash_str)
                if parsed is not None:
                    self.cards[cid] = parsed
                    added += 1

        if not captured_cards:
            print("[Database] 警告：未攔截到任何卡片 JSON 封包"
                  "（端點/參數可能與假設不符，見 STEP3_REPORT），改用種子卡池。")
            if not self.cards:
                self.create_starter_seed()
            return
        if added or self.cards:
            self.save()
            self.load()
            print(f"[Database] 全卡池建庫完成，共 {len(self.cards)} 張卡片"
                  f"（本次新增 {added} 張）")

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
