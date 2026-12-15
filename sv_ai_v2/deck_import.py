"""Step 46/56：分享連結 / QR 匯入（誠實版）。

Step56 起 UI 移除 4 碼牌組代碼入口；本模組保留 4 碼分類
僅供 QR/誤貼內容誠實引導至分享連結/QR，不提供代碼匯入。

研究結論（已查證，見 STEP46_REPORT.md）：
- deck hash 格式：{format}.{class}.{40 個 4 字元 token}
  （token 以 '.' 分隔；本模組另容忍 40 token 連寫成 160 字元）。
- token -> card_id 的公開解碼方式未驗證，本模組不臆造解碼表，
  只驗證格式 / class / token 數並回報解析結果。
- 4 碼 deck code 是伺服器臨時對照，WB API 端點未查證，
  無法在本機直接轉成牌表；只能引導使用者至 Deck Portal
  貼上代碼，取得分享連結後再以官方連結/QR 匯入。
- /web/Deck/share?hash= 分享連結端點已驗證存在。
- QR code 內容未驗證（可能是分享連結 / hash / 4 碼代碼 /
  其他），故先解碼再以 classify_qr_content 分類處理。

分享連結 / hash 的匯入嘗試：先沿用既有 import-deck 連結掃描
備援的技術（掃描頁面 HTML 中的 "card_id"），推廣至已驗證
的 share 端點。Step52 起靜態掃描不等於 40 張時，改用
Playwright 渲染 detail/share 頁抓取：攔截網路回應
（CardList/deck API 候選封包）+ 渲染後 DOM（card_id /
卡圖 hash / 卡名×張數對照卡池）。頁面結構未驗證、隨時
可能失效；任一來源恰好 40 個可組牌 card_id 才匯入
（避免匯入錯牌），否則明示失敗與 Deck Portal 引導
（只用官方分享連結/QR）。SV_AI_NO_BROWSER_RENDER=1
可停用渲染抓取（測試/離線）。

本模組不依賴 PyQt / torch；opencv 為既有依賴
（requirements.txt 的 opencv-python），pyzbar 為選用備援，
兩者皆缺席時 decode_qr_image 回友善提示而非 crash。
"""
import importlib
import json
import os
import re
import time
import unicodedata
from urllib.parse import parse_qs, quote, urlparse

DECK_TOKEN_COUNT = 40
DECK_TOKEN_LEN = 4
SHARE_HOST = "shadowverse-wb.com"
SHARE_PATH = "/web/Deck/share"
# Step51: Nai 實機連結為 /cht/deck/detail/?hash=...（Deck Portal
# 詳情頁，lang 段可為 cht/en/ja 等）。與 share 同 hash 格式。
DETAIL_PATH_RE = re.compile(r"^/[A-Za-z-]{2,10}/deck/detail/?$", re.I)
SHARE_URL_BASE = f"https://{SHARE_HOST}{SHARE_PATH}"

# class 編號與 module_1_database.WB_CLASS_MAP 同序（1-7 可組牌
# 職業；0 為中立，不能是牌組職業）。此處獨立定義避免重依賴。
CLASS_NAMES = {
    1: ("forestcraft", "精靈"),
    2: ("swordcraft", "皇家"),
    3: ("runecraft", "巫師"),
    4: ("dragoncraft", "龍族"),
    5: ("abysscraft", "夢魘"),
    6: ("havencraft", "主教"),
    7: ("portalcraft", "超越者"),
}
_CLASS_NAME_TO_ID = {}
for _cid, (_en, _zh) in CLASS_NAMES.items():
    _CLASS_NAME_TO_ID[_en] = _cid
    _CLASS_NAME_TO_ID[_zh] = _cid

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{4}$")
_FORMAT_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
_DECK_CODE_RE = re.compile(r"^[A-Za-z0-9]{4}$")
_HASH_LIKE_RE = re.compile(r"^[\w-]+\.[\w-]+(?:\.[\w-]+)+$")
_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.I)
_CARD_ID_RE = re.compile(
    r'"(?:card_id|cardId)"\s*:\s*"?(\d{6,10})"?'
    r'|card_id=(\d{6,10})'
    r'|data-card-id=["\'](\d{6,10})["\']')

DECK_CODE_GUIDANCE = (
    "4 碼牌組代碼是伺服器臨時對照，WB API 端點未查證，"
    "本程式無法直接把代碼轉成牌表。請至 Deck Portal 貼上代碼，"
    "取得分享連結（/web/Deck/share?hash=...）後，"
    "再貼回本頁以分享連結匯入，或掃描官方 QR code。"
)
HASH_GUIDANCE = (
    "hash 中 token -> card_id 的公開解碼未驗證，本程式不臆造解碼。"
    "請至 Deck Portal 開啟分享連結後貼回本頁匯入，"
    "或使用官方 QR code 匯入。"
)


def _clean_pasted_text(text) -> str:
    """清理貼上內容（CO255）：去 BOM/零寬字元，NFKC 全形轉半形。

    Windows 記事本複製帶 UTF-8 BOM、網頁複製帶零寬空格，
    strip() 皆不去除，曾使 hash/4 碼代碼整段無法辨識；
    中文輸入法全形英數（Ａｂ１２）NFKC 後才符合格式。
    全形空白/NBSP 經 NFKC 轉一般空白，交由 strip 處理。
    """
    cleaned = str(text or "").translate(
        {0xFEFF: None, 0x200B: None, 0x2060: None})
    return unicodedata.normalize("NFKC", cleaned)


def auto_deck_name(class_name_zh=None, existing_names=(), when=None):
    """Step57 自動命名（純函式）：職業_日期，如 皇家_20261212。

    職業未知時用「牌組_日期」不亂猜職業；與既有名稱衝突時
    依序加 _2、_3。when 可注入（epoch 秒或 YYYYMMDD 字串，測試用）。
    """
    if isinstance(when, str) and re.fullmatch(r"\d{8}", when.strip()):
        date = when.strip()
    else:
        stamp = time.time() if when is None else when
        date = time.strftime("%Y%m%d", time.localtime(stamp))
    base = f"{str(class_name_zh or '').strip() or '牌組'}_{date}"
    existing = {str(n) for n in (existing_names or ())}
    if base not in existing:
        return base
    suffix = 2
    while f"{base}_{suffix}" in existing:
        suffix += 1
    return f"{base}_{suffix}"


# ---------------------------------------------------------------------------
# deck hash 解析
# ---------------------------------------------------------------------------

def _empty_hash_result():
    return {"ok": False, "format": None, "class_id": None,
            "class_name": None, "class_name_zh": None,
            "tokens": [], "token_count": 0, "card_count": 0,
            "hash": None, "error": None}


def parse_deck_hash(text) -> dict:
    """驗證 deck hash：{format}.{class}.{40 個 4 字元 token}。

    token 以 '.' 分隔（共 42 段），或連寫成一段 160 字元
    （共 3 段，依 4 字元切分）。class 須為 1-7（或已知職業
    名稱）；format 僅驗證為短英數字串並原樣回報，其語意
    （如賽制編號）未驗證、不臆測標示。
    回傳 {ok, format, class_id, class_name, class_name_zh,
    tokens, token_count, card_count, hash, error}。
    注意：ok 只代表格式正確，不代表已解出 card_id
    （token 解碼未驗證）。
    """
    result = _empty_hash_result()
    raw = _clean_pasted_text(text).strip()
    if not raw:
        result["error"] = "deck hash 為空"
        return result
    if any(ch.isspace() for ch in raw):
        result["error"] = "deck hash 不應包含空白"
        return result
    parts = raw.split(".")
    if len(parts) < 3:
        result["error"] = (
            f"deck hash 段數不足（{len(parts)} 段），"
            "應為 {format}.{class}.{40 個 token}")
        return result
    fmt, class_raw, rest = parts[0], parts[1], parts[2:]
    if not _FORMAT_RE.match(fmt):
        result["error"] = f"deck hash format 段無效：{fmt!r}"
        return result
    if class_raw.isdigit():
        class_id = int(class_raw)
        if class_id not in CLASS_NAMES:
            result["error"] = (
                f"deck hash class 無效：{class_raw}（須為 1-7，"
                "0 為中立不能是牌組職業）")
            return result
    else:
        class_id = _CLASS_NAME_TO_ID.get(class_raw.lower()) \
            or _CLASS_NAME_TO_ID.get(class_raw)
        if class_id is None:
            result["error"] = (
                f"deck hash class 無效：{class_raw!r}（須為 1-7）")
            return result
    if len(rest) == 1 and len(rest[0]) == DECK_TOKEN_COUNT * DECK_TOKEN_LEN:
        tokens = [rest[0][i:i + DECK_TOKEN_LEN]
                  for i in range(0, len(rest[0]), DECK_TOKEN_LEN)]
    else:
        tokens = rest
    result["token_count"] = len(tokens)
    if len(tokens) != DECK_TOKEN_COUNT:
        result["error"] = (
            f"deck hash token 數為 {len(tokens)}，"
            f"應為 {DECK_TOKEN_COUNT}（40 張）")
        return result
    for i, token in enumerate(tokens, 1):
        if not _TOKEN_RE.match(token):
            result["error"] = (
                f"deck hash 第 {i} 個 token 無效：{token!r}"
                "（須為 4 字元英數字）")
            return result
    class_en, class_zh = CLASS_NAMES[class_id]
    result.update({
        "ok": True, "format": fmt, "class_id": class_id,
        "class_name": class_en, "class_name_zh": class_zh,
        "tokens": tokens, "token_count": len(tokens),
        "card_count": len(tokens),
        "hash": ".".join([fmt, str(class_id)] + tokens),
        "error": None,
    })
    return result


def build_share_url(hash_text) -> str:
    """由 deck hash 組已驗證的分享連結（不驗證 hash 內容）。"""
    return f"{SHARE_URL_BASE}?hash={quote(str(hash_text or '').strip(), safe='.')}"


def parse_share_url(text) -> dict:
    """解析分享連結 /web/Deck/share?hash=...（純函式）。

    接受完整 URL、無 scheme 的 shadowverse-wb.com/...、
    或含 URL 的一段文字（取第一個 URL）。host 須為
    shadowverse-wb.com（或其子網域），path 須為
    /web/Deck/share（大小寫不敏感、容忍尾斜線）。
    回傳 {ok, url, hash, parsed, format, class_id,
    class_name_zh, token_count, error}；parsed 為
    parse_deck_hash 結果（hash 無效時 ok=False 並明示）。
    """
    result = {"ok": False, "url": None, "hash": None, "parsed": None,
              "format": None, "class_id": None, "class_name_zh": None,
              "token_count": 0, "error": None, "is_detail": False}
    raw = _clean_pasted_text(text).strip()
    if not raw:
        result["error"] = "分享連結為空"
        return result
    m = _URL_RE.search(raw)
    url = m.group(0) if m else raw
    if url.lower().startswith(SHARE_HOST):
        url = "https://" + url
    result["url"] = url
    parsed_url = urlparse(url)
    host = (parsed_url.hostname or "").lower()
    if parsed_url.scheme not in ("http", "https") or not (
            host == SHARE_HOST or host.endswith("." + SHARE_HOST)):
        result["error"] = (
            f"不是 {SHARE_HOST} 的分享連結：{url!r}")
        return result
    path = parsed_url.path.rstrip("/")
    is_detail = bool(DETAIL_PATH_RE.match(path + "/")) or \
        path.lower() == "/deck/detail"
    if path.lower() != SHARE_PATH.lower() and not is_detail:
        result["error"] = (
            f"不是分享連結路徑 {SHARE_PATH} 或牌組詳情頁 "
            f"/<lang>/deck/detail/：{parsed_url.path!r}")
        return result
    result["is_detail"] = is_detail
    values = parse_qs(parsed_url.query).get("hash") or []
    if not values or not values[0].strip():
        result["error"] = "分享連結缺少 hash 參數"
        return result
    result["hash"] = values[0].strip()
    parsed = parse_deck_hash(result["hash"])
    result["parsed"] = parsed
    result["format"] = parsed["format"]
    result["class_id"] = parsed["class_id"]
    result["class_name_zh"] = parsed["class_name_zh"]
    result["token_count"] = parsed["token_count"]
    if not parsed["ok"]:
        result["error"] = f"分享連結 hash 無效：{parsed['error']}"
        return result
    result["ok"] = True
    return result


def parse_deck_code(text) -> dict:
    """驗證 4 碼 deck code 格式（僅格式；無法本機轉牌表）。

    回傳 {ok, code, error, guidance}。code 原樣保留
    （大小寫是否敏感未驗證，不擅自轉換）。
    """
    code = _clean_pasted_text(text).strip()
    if _DECK_CODE_RE.match(code):
        return {"ok": True, "code": code, "error": None,
                "guidance": DECK_CODE_GUIDANCE}
    return {"ok": False, "code": code or None,
            "error": "牌組代碼須為 4 碼英數字",
            "guidance": DECK_CODE_GUIDANCE}


def classify_qr_content(content) -> dict:
    """分類 QR / 貼上內容（純函式）。

    回傳 {kind, content, parsed, error, guidance}，kind 為
    share_url / url / deck_hash / deck_code / unknown / empty。
    hash-like 但格式錯誤者仍歸 deck_hash 並附解析錯誤，
    讓 UI 能明示原因而非只說未知。
    """
    raw = _clean_pasted_text(content).strip()
    result = {"kind": "unknown", "content": raw, "parsed": None,
              "error": None, "guidance": None}
    if not raw:
        result.update({"kind": "empty", "error": "內容為空"})
        return result
    if _URL_RE.search(raw) or raw.lower().startswith(SHARE_HOST):
        share = parse_share_url(raw)
        if share["url"] and (
                urlparse(share["url"]).path.rstrip("/").lower()
                == SHARE_PATH.lower() or share.get("is_detail")) and (
                (urlparse(share["url"]).hostname or "").lower()
                .endswith(SHARE_HOST)):
            result.update({"kind": "share_url", "parsed": share,
                           "error": share["error"]})
        else:
            result.update({
                "kind": "url", "parsed": share,
                "error": share["error"],
                "guidance": "這不是官方分享/詳情連結；"
                            "若為官網牌組頁，將嘗試既有連結掃描備援。"})
        return result
    if "." in raw and _HASH_LIKE_RE.match(raw):
        parsed = parse_deck_hash(raw)
        result.update({"kind": "deck_hash", "parsed": parsed,
                       "error": parsed["error"],
                       "guidance": HASH_GUIDANCE})
        return result
    if _DECK_CODE_RE.match(raw):
        result.update({"kind": "deck_code",
                       "parsed": parse_deck_code(raw),
                       "guidance": DECK_CODE_GUIDANCE})
        return result
    result["error"] = "無法辨識內容（不是分享連結 / deck hash / 4 碼代碼）"
    result["guidance"] = (
        "請確認 QR 內容，或改用官方分享連結 / QR code。")
    return result


# ---------------------------------------------------------------------------
# QR 圖片解碼（opencv 既有依賴優先，pyzbar 選用備援）
# ---------------------------------------------------------------------------

def _read_image_opencv(cv2, source):
    """讀圖，回傳 (img, error_kind, detail)。

    路徑一律以 np.fromfile + cv2.imdecode 讀取：cv2.imread 在
    Windows 不支援含中文等非 ASCII 字元的路徑（Nai 實機 OneDrive
    中文路徑即因此讀圖失敗），fromfile 走 Python 檔案 API 無此問題。
    error_kind: None（成功）/ "path"（路徑讀不到）/
    "format"（讀到 bytes 但解不出影像）。
    """
    import numpy as np
    if isinstance(source, (bytes, bytearray)):
        data = np.frombuffer(bytes(source), dtype=np.uint8)
    else:
        try:
            data = np.fromfile(str(source), dtype=np.uint8)
        except OSError as e:
            return None, "path", f"無法讀取檔案（路徑問題）：{e}"
        if data.size == 0:
            return None, "path", "檔案為空或無法讀取（路徑問題）"
    try:
        if hasattr(cv2, "imdecode"):
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        elif not isinstance(source, (bytes, bytearray)):
            img = cv2.imread(str(source))  # 舊版 opencv 備援
        else:
            return None, "format", "opencv 版本無 imdecode"
    except Exception as e:
        return None, "format", f"圖片格式解碼失敗：{e}"
    if img is None:
        return None, "format", "圖片格式不支援或檔案損壞（非有效影像）"
    return img, None, None


def _qr_variants(cv2, img):
    """多尺度/預處理 variant：原圖、灰階、放大、縮小、二值化。"""
    variants = [img]
    gray = None
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        variants.append(gray)
    except Exception:
        pass
    base = gray if gray is not None else img
    for scale in (2.0, 0.5, 3.0):
        try:
            variants.append(cv2.resize(
                base, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC if scale > 1
                else cv2.INTER_AREA))
        except Exception:
            pass
    if gray is not None:
        try:
            variants.append(cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 51, 10))
        except Exception:
            pass
        try:
            variants.append(cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        except Exception:
            pass
    return variants


def _decode_with_opencv(cv2, source):
    """回傳 (contents, error)；error 為 None 代表已成功讀圖。"""
    img, error_kind, detail = _read_image_opencv(cv2, source)
    if img is None:
        return [], detail
    detector = cv2.QRCodeDetector()
    variants = _qr_variants(cv2, img)
    contents = []
    for variant in variants:
        try:
            if hasattr(detector, "detectAndDecodeMulti"):
                out = detector.detectAndDecodeMulti(variant)
                # 新版 (retval, texts, points, straight)；
                # 舊版 (texts, points, straight)
                texts = out[1] if out and isinstance(out[0], bool) \
                    else (out[0] if out else [])
                for text in texts or []:
                    if text and str(text) not in contents:
                        contents.append(str(text))
            if not contents and hasattr(detector, "detectAndDecode"):
                text = detector.detectAndDecode(variant)[0]
                if text and str(text) not in contents:
                    contents.append(str(text))
        except Exception:
            continue
        if contents:
            break
    return contents, None


def _decode_with_pyzbar(source):
    """pyzbar 備援；未安裝/失敗回 ([], 原因)。"""
    try:
        from pyzbar.pyzbar import decode as zbar_decode
    except Exception as e:
        return [], f"pyzbar 未安裝（{e}）"
    try:
        from PIL import Image
        import io
        if isinstance(source, (bytes, bytearray)):
            image = Image.open(io.BytesIO(bytes(source)))
        else:
            # 先讀 bytes 再開圖，避免中文路徑在部分環境的編碼問題
            with open(str(source), "rb") as fh:
                image = Image.open(io.BytesIO(fh.read()))
        contents = []
        try:
            decoded_items = zbar_decode(image)
        finally:
            image.close()
        for item in decoded_items:
            text = item.data.decode("utf-8", errors="replace").strip()
            if text and text not in contents:
                contents.append(text)
        return contents, None
    except Exception as e:
        return [], f"pyzbar 解碼失敗：{e}"


def decode_qr_image(source) -> dict:
    """解碼 QR 圖片（路徑或 bytes）。

    優先 opencv QRCodeDetector（既有依賴 opencv-python），
    解不到或缺席時嘗試 pyzbar（選用）。回傳
    {ok, contents, content, decoder, error}；兩者皆缺席時
    error 為友善安裝提示，不 crash。
    """
    result = {"ok": False, "contents": [], "content": None,
              "decoder": None, "error": None}
    if isinstance(source, (bytes, bytearray)):
        if not source:
            result["error"] = "QR 圖片內容為空"
            return result
    elif not source or not os.path.isfile(str(source)):
        result["error"] = f"QR 圖片檔不存在：{source}"
        return result

    cv2_error = None
    try:
        cv2 = importlib.import_module("cv2")
    except Exception as e:
        cv2 = None
        cv2_error = e
    if cv2 is not None and hasattr(cv2, "QRCodeDetector"):
        contents, error = _decode_with_opencv(cv2, source)
        if contents:
            result.update({"ok": True, "contents": contents,
                           "content": contents[0],
                           "decoder": "opencv"})
            return result
        if error:  # 讀圖失敗，pyzbar 也救不了同一檔案問題時仍試一次
            cv2_error = error
        else:
            result["decoder"] = "opencv"
    elif cv2 is not None:
        cv2_error = "opencv 版本無 QRCodeDetector"

    contents, pyzbar_error = _decode_with_pyzbar(source)
    if contents:
        result.update({"ok": True, "contents": contents,
                       "content": contents[0], "decoder": "pyzbar",
                       "error": None})
        return result
    if result["decoder"] == "opencv":
        result["error"] = ("未在圖片中辨識到 QR code"
                           "（請確認圖片清晰、QR 完整入鏡）")
    elif cv2_error and pyzbar_error:
        result["error"] = (
            "QR 解碼元件未安裝：opencv-python 為既有依賴，"
            "請執行 pip install -r requirements.txt"
            f"（opencv: {cv2_error}；pyzbar 選用備援: {pyzbar_error}）")
    else:
        result["error"] = f"QR 解碼失敗：{cv2_error or pyzbar_error}"
    return result


# ---------------------------------------------------------------------------
# 分享連結掃描備援 + 統一匯入入口
# ---------------------------------------------------------------------------

def scan_page_card_ids(html, cards=None) -> list:
    """掃描頁面 HTML 的 "card_id"（既有連結備援技術）。

    cards 提供時只保留卡池中、非衍生物的 id（出現順序保留，
    重複張數保留）；未提供時回全部掃描結果。
    """
    found = [next(g for g in m if g)
             for m in _CARD_ID_RE.findall(str(html or ""))]
    if not cards:
        return found
    kept = []
    for cid in found:
        card = cards.get(cid)
        if card is not None and not card.get("is_token"):
            kept.append(cid)
    return kept


# ---------------------------------------------------------------------------
# Step52：渲染後 DOM / 網路封包擷取（純函式，可單測）
# ---------------------------------------------------------------------------

_CARD_IMAGE_HASH_RE = re.compile(
    r"card_image/(?:[A-Za-z-]+/)?card/([0-9a-fA-F]{32})\.png")
_COUNT_BADGE_RE = re.compile(r"[×xX]\s*([1-9])")
# 封包中代表「張數」的欄位；deck_enabled_num 是構築上限非張數，不列入。
_COUNT_FIELDS = ("count", "num", "quantity", "card_num",
                 "deck_card_num", "copies")
_ID_FIELDS = ("card_id", "cardId")


def _pool_filter(ids, cards):
    """只保留卡池內、非衍生物 id（cards 為空時原樣回傳）。"""
    if not cards:
        return list(ids)
    return [cid for cid in ids
            if cid in cards and not cards[cid].get("is_token")]


def _pick_candidate(candidates, cards=None):
    """由多個候選清單挑最佳：恰好 40 張優先，否則最長者。

    候選先經卡池過濾（有 cards 時）；回傳 (ids, 是否恰好40)。
    """
    best = []
    for cand in candidates:
        filtered = _pool_filter(cand, cards)
        if len(filtered) == DECK_TOKEN_COUNT:
            return filtered, True
        if len(filtered) > len(best):
            best = filtered
    return best, False


def _expand_id_count_pairs(pairs):
    ids = []
    for cid, count in pairs:
        try:
            n = int(count)
        except (TypeError, ValueError):
            n = 1
        if 1 <= n <= 3:
            ids.extend([str(cid)] * n)
    return ids


def _walk_payload_candidates(node, out, depth=0):
    """遞迴找封包中的牌組清單候選（list of dict / list of id）。"""
    if depth > 8:
        return
    if isinstance(node, list):
        pairs, plain = [], []
        for item in node:
            if isinstance(item, dict):
                cid = next((item.get(f) for f in _ID_FIELDS
                            if item.get(f) is not None), None)
                if cid is not None and re.fullmatch(r"\d{6,10}", str(cid)):
                    count = next((item.get(f) for f in _COUNT_FIELDS
                                  if item.get(f) is not None), 1)
                    pairs.append((str(cid), count))
            elif isinstance(item, (int, str)) and \
                    re.fullmatch(r"\d{6,10}", str(item)):
                plain.append(str(item))
        if pairs:
            out.append(_expand_id_count_pairs(pairs))
        if plain:
            out.append(plain)
        for item in node:
            _walk_payload_candidates(item, out, depth + 1)
    elif isinstance(node, dict):
        # {card_id: count} 形狀（key 為 id、value 為小整數）
        pairs = [(k, v) for k, v in node.items()
                 if re.fullmatch(r"\d{6,10}", str(k))
                 and isinstance(v, int) and 1 <= v <= 3]
        if len(pairs) >= 10:
            out.append(_expand_id_count_pairs(pairs))
        for value in node.values():
            _walk_payload_candidates(value, out, depth + 1)


def extract_deck_ids_from_payload(body, cards=None) -> list:
    """從網路回應 body（JSON 或文字）擷取牌組 card_id 清單。

    策略：JSON 遞迴找牌組清單（dict 含 card_id+張數欄位展開、
    純 id 清單、{id: count} dict）+ 原文 card_id 掃描。
    恰好 40 張（卡池過濾後）優先回傳，否則回最長候選，
    由呼叫端判定是否匯入（不等於 40 不匯入）。
    """
    text = body if isinstance(body, str) else ""
    candidates = []
    if text.strip().startswith(("{", "[")):
        try:
            _walk_payload_candidates(json.loads(text), candidates)
        except (ValueError, TypeError):
            pass
    candidates.append(scan_page_card_ids(text))
    ids, _exact = _pick_candidate(candidates, cards)
    return ids


def _image_hash_candidates(html, cards):
    """卡圖 hash -> card_id 對照候選（出現次數 / ×N 徽章展開）。"""
    if not cards:
        return []
    hash_to_id = {}
    for cid, card in cards.items():
        if card.get("is_token"):
            continue
        for field in ("card_image_hash", "evo_card_image_hash"):
            h = str(card.get(field) or "").strip().lower()
            if h:
                hash_to_id.setdefault(h, str(cid))
    if not hash_to_id:
        return []
    occurrences, badge_pairs, seen_badge = [], [], set()
    for m in _CARD_IMAGE_HASH_RE.finditer(html):
        cid = hash_to_id.get(m.group(1).lower())
        if not cid:
            continue
        occurrences.append(cid)
        if cid not in seen_badge:
            seen_badge.add(cid)
            window = html[m.end():m.end() + 400]
            badge = _COUNT_BADGE_RE.search(window)
            badge_pairs.append((cid, int(badge.group(1)) if badge else 1))
    return [occurrences, _expand_id_count_pairs(badge_pairs)]


def _name_candidates(html, cards, class_id=None):
    """卡名（中/日）+ ×N 徽章對照候選。

    只在恰好湊滿 40 張時才有意義（呼叫端挑選）；同名多版本
    以 class_id（牌組職業或中立）消歧，仍多義者不採用該名，
    避免猜錯版本。
    """
    if not cards:
        return []
    text = re.sub(r"<[^>]+>", " ", html)
    name_to_ids = {}
    for cid, card in cards.items():
        if card.get("is_token"):
            continue
        for field in ("name", "card_name", "name_ja"):
            name = str(card.get(field) or "").strip()
            if len(name) >= 2:
                name_to_ids.setdefault(name, set()).add(str(cid))
    pairs = []
    # 長名優先，避免短名是長名子字串時重複計數
    for name in sorted(name_to_ids, key=len, reverse=True):
        ids = name_to_ids[name]
        if len(ids) > 1 and class_id is not None:
            narrowed = {cid for cid in ids
                        if cards[cid].get("class_id") in (class_id, 0)}
            if len(narrowed) == 1:
                ids = narrowed
        if len(ids) != 1:
            continue
        m = re.search(re.escape(name) + r"\s*[×xX]\s*([1-9])", text)
        if m:
            pairs.append((next(iter(ids)), int(m.group(1))))
    return [_expand_id_count_pairs(pairs)] if pairs else []


def extract_deck_ids_from_dom(html, cards=None, class_id=None) -> list:
    """從渲染後 DOM HTML 擷取牌組 card_id（多策略挑恰好 40）。

    策略依序：card_id 掃描、卡圖 hash 對照（次數/徽章）、
    卡名×張數對照。恰好 40 張優先，否則回最長候選。
    """
    html = str(html or "")
    candidates = [scan_page_card_ids(html)]
    candidates += _image_hash_candidates(html, cards)
    candidates += _name_candidates(html, cards, class_id=class_id)
    ids, _exact = _pick_candidate(candidates, cards)
    return ids


def _is_deck_payload_url(url, content_type=""):
    """網路攔截候選：官網 /web/ JSON 回應（deck/CardList 等）。"""
    u = str(url or "").lower()
    if SHARE_HOST not in u or "/web/" not in u:
        return False
    ct = str(content_type or "").lower()
    return "json" in ct or any(k in u for k in
                               ("deck", "cardlist", "card_list"))


def fetch_deck_ids_via_playwright(url, cards=None, class_id=None,
                                  timeout_ms=30000) -> dict:
    """Playwright 渲染 detail/share 頁抓取牌組 card_id。

    攔截 /web/ JSON 回應（deck/CardList API 候選封包）逐一
    擷取，渲染完成後再以 DOM 多策略擷取；任一來源恰好
    40 張（卡池過濾後）即採用。playwright/Chromium 缺席
    或抓不到時明示原因，不假裝成功。
    回傳 {ok, deck_ids, source, scanned_count, error}。
    """
    result = {"ok": False, "deck_ids": [], "source": None,
              "scanned_count": 0, "error": None}
    if os.environ.get("SV_AI_NO_BROWSER_RENDER") == "1":
        result["error"] = "瀏覽器渲染抓取已停用（SV_AI_NO_BROWSER_RENDER=1）"
        return result
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        result["error"] = (
            f"未安裝 playwright（{e}），無法渲染抓取；"
            "請執行 pip install -r requirements.txt 後"
            "python -m playwright install chromium")
        return result

    payload_candidates = []

    def handle_response(response):
        try:
            headers = getattr(response, "headers", {}) or {}
            if not _is_deck_payload_url(
                    response.url, headers.get("content-type", "")):
                return
            body = response.text()
        except Exception:
            return
        ids = extract_deck_ids_from_payload(body, cards=cards)
        if ids:
            payload_candidates.append(ids)

    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as e:
                result["error"] = (
                    f"無法啟動 Chromium（{type(e).__name__}: {e}）；"
                    "請執行 python -m playwright install chromium")
                return result
            try:
                context = browser.new_context(locale="zh-TW")
                page = context.new_page()
                page.on("response", handle_response)
                page.goto(url, wait_until="networkidle",
                          timeout=timeout_ms)
                page.wait_for_timeout(800)
                # 牌組清單可能需捲動才渲染完整
                try:
                    page.evaluate(
                        "window.scrollTo(0, document.body.scrollHeight)")
                    page.wait_for_timeout(500)
                except Exception:
                    pass
                html = page.content()
            finally:
                browser.close()
    except Exception as e:
        result["error"] = f"瀏覽器渲染抓取失敗：{type(e).__name__}: {e}"
        return result

    ids, exact = _pick_candidate(payload_candidates, cards)
    if exact:
        result.update({"ok": True, "deck_ids": ids,
                       "source": "network", "scanned_count": 40})
        return result
    dom_ids = extract_deck_ids_from_dom(html, cards=cards,
                                        class_id=class_id)
    if len(dom_ids) == DECK_TOKEN_COUNT:
        result.update({"ok": True, "deck_ids": dom_ids,
                       "source": "dom", "scanned_count": 40})
        return result
    best = max(len(ids), len(dom_ids))
    result["scanned_count"] = best
    result["error"] = (
        f"瀏覽器渲染抓取找到 {best} 個可組牌 card_id，不等於 40")
    return result


def _fetch_url(url, timeout=10.0) -> str:
    """抓取分享頁 HTML（httpx 優先，urllib 備援）。"""
    try:
        import httpx
        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        return resp.text
    except ImportError:
        pass
    import urllib.request
    request = urllib.request.Request(
        url, headers={"User-Agent": "sv_ai_v2 deck import"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _base_result(kind, content):
    return {"ok": False, "kind": kind, "content": content,
            "format": None, "class_id": None, "class_name_zh": None,
            "token_count": 0, "count": 0, "name": None,
            "scanned_count": None, "deck_ids": [], "source": None,
            "message": None, "error": None,
            "guidance": None, "parsed": None}


def _fill_hash_summary(result, parsed):
    if parsed:
        result["format"] = parsed.get("format")
        result["class_id"] = parsed.get("class_id")
        result["class_name_zh"] = parsed.get("class_name_zh")
        result["token_count"] = parsed.get("token_count") or 0


def _finish_import(result, ids, manager, name, import_active):
    """恰好 40 張時的匯入收尾（設使用中 / ids-only）。"""
    result["scanned_count"] = DECK_TOKEN_COUNT
    result["deck_ids"] = list(ids)
    if not str(name or "").strip():
        # Step57：未命名自動以職業_日期命名（hash class 已解析）
        existing = []
        saved = getattr(manager, "saved_decks", None)
        if isinstance(saved, dict):
            existing = list(saved)
        name = auto_deck_name(result.get("class_name_zh"), existing)
        result["auto_name"] = name
    if not import_active:
        result.update({"ok": True, "count": DECK_TOKEN_COUNT,
                       "name": name})
        return result
    if manager is None:
        result["error"] = ("掃描到 40 個 card_id，但卡片資料庫/"
                           "牌組管理器未載入，無法匯入")
        result["guidance"] = HASH_GUIDANCE
        return result
    try:
        if hasattr(manager, "import_deck_text"):
            raw = manager.import_deck_text(
                "\n".join(ids), name=name or None)
            if isinstance(raw, dict) and raw.get("ok"):
                result.update({"ok": True,
                               "count": raw.get("count") or 40,
                               "name": raw.get("name")})
                return result
            detail = raw.get("error") if isinstance(raw, dict) else raw
            result["error"] = f"掃描到 40 張但匯入驗證未通過：{detail}"
        elif hasattr(manager, "save_deck"):
            deck_name = name or auto_deck_name(
                result.get("class_name_zh"))
            manager.save_deck(deck_name, ids)
            result.update({"ok": True, "count": 40, "name": deck_name})
            return result
        else:
            result["error"] = "牌組管理器無匯入方法，無法匯入"
    except Exception as e:
        result["error"] = f"匯入失敗：{e}"
    result["guidance"] = HASH_GUIDANCE
    return result


def _attempt_share_scan(result, url, manager, fetcher, name,
                        import_active=True, renderer=None):
    """掃描分享頁 card_id 備援；恰好 40 張才匯入。

    Step52：靜態掃描不等於 40 張時，改用 Playwright 渲染
    detail/share 頁（網路攔截 + DOM 擷取）再試一次；
    renderer 可注入（測試用），簽名
    renderer(url, cards=, class_id=) -> fetch_deck_ids 形狀 dict。
    """
    fetch = fetcher or _fetch_url
    cards = getattr(getattr(manager, "db", None), "cards", None)
    # 候選來源依序嘗試：原連結、share 端點、Deck API 候選
    # （API 候選未驗證，僅在掃到恰好 40 個卡池 id 時採用）。
    candidates = [url]
    hash_text = (result.get("parsed") or {}).get("hash") or \
        parse_qs(urlparse(url).query).get("hash", [None])[0]
    if hash_text:
        for cand in (build_share_url(hash_text),
                     f"https://{SHARE_HOST}/web/Deck/detail"
                     f"?hash={quote(hash_text, safe='.')}",
                     f"https://{SHARE_HOST}/web/Deck/deckDetail"
                     f"?hash={quote(hash_text, safe='.')}"):
            if cand not in candidates:
                candidates.append(cand)
    ids, last_error = [], None
    for cand in candidates:
        try:
            html = fetch(cand)
        except Exception as e:
            last_error = e
            continue
        found = extract_deck_ids_from_payload(html, cards=cards)
        if len(found) == DECK_TOKEN_COUNT:
            ids = found
            break
        if len(found) > len(ids):
            ids = found
    if len(ids) == DECK_TOKEN_COUNT:
        result["source"] = "static"
        return _finish_import(result, ids, manager, name, import_active)

    # --- Step52：瀏覽器渲染抓取備援 ---
    render = renderer or fetch_deck_ids_via_playwright
    rendered = {}
    try:
        rendered = render(url, cards=cards,
                          class_id=result.get("class_id")) or {}
    except Exception as e:
        rendered = {"ok": False, "deck_ids": [], "scanned_count": 0,
                    "error": f"瀏覽器渲染抓取失敗：{e}"}
    if rendered.get("ok") and \
            len(rendered.get("deck_ids") or []) == DECK_TOKEN_COUNT:
        result["source"] = rendered.get("source") or "render"
        return _finish_import(result, rendered["deck_ids"],
                              manager, name, import_active)

    scanned = max(len(ids), rendered.get("scanned_count") or 0)
    result["scanned_count"] = scanned
    result["deck_ids"] = []
    render_note = rendered.get("error") or "渲染抓取未取得 40 張"
    if not ids and last_error is not None:
        result["error"] = (
            f"分享連結掃描備援失敗（抓取頁面失敗：{last_error}）；"
            f"{render_note}，不等於 40，不匯入以避免錯牌")
    else:
        result["error"] = (
            f"分享連結掃描備援找到 {len(ids)} 個可組牌 card_id，"
            f"不等於 40，不匯入以避免錯牌；{render_note}"
            "（頁面結構未驗證，token 解碼亦未驗證）")
    result["guidance"] = HASH_GUIDANCE
    return result


def resolve_import_input(content, manager=None, fetcher=None,
                         name=None, import_active=True,
                         renderer=None) -> dict:
    """統一處理代碼 / hash / 分享連結 / QR 內容並嘗試匯入。

    誠實行為：
    - 4 碼代碼：不打未查證 API，直接明示並引導 Deck Portal。
    - hash / 分享連結：回報解析結果（format/class/40 張），
      嘗試分享頁 card_id 掃描備援；失敗明示原因 + 引導。
    - 其他官網牌組 URL：嘗試既有 manager.import_from_text
      連結掃描備援；非官網 URL 不抓取。
    - 未知/空：明示無法辨識。
    fetcher 可注入（測試用），簽名 fetcher(url) -> html；
    renderer 可注入（Step52 渲染抓取，測試用），預設
    fetch_deck_ids_via_playwright。
    """
    classified = classify_qr_content(content)
    kind = classified["kind"]
    result = _base_result(kind, classified["content"])
    result["parsed"] = classified["parsed"]
    result["guidance"] = classified["guidance"]

    if kind == "empty":
        result["error"] = "內容為空，請輸入牌組代碼或貼上分享連結"
        return result
    if kind == "deck_code":
        result["error"] = (
            f"牌組代碼 {classified['content']} 無法直接匯入："
            "WB API 端點未查證")
        return result
    if kind == "deck_hash":
        parsed = classified["parsed"]
        _fill_hash_summary(result, parsed)
        if not parsed["ok"]:
            result["error"] = f"deck hash 格式錯誤：{parsed['error']}"
            return result
        return _attempt_share_scan(
            result, build_share_url(parsed["hash"]),
            manager, fetcher, name, import_active=import_active,
            renderer=renderer)
    if kind == "share_url":
        share = classified["parsed"]
        _fill_hash_summary(result, share["parsed"])
        if not share["ok"]:
            result["error"] = share["error"]
            return result
        return _attempt_share_scan(
            result, share["url"], manager, fetcher, name,
            import_active=import_active, renderer=renderer)
    if kind == "url":
        url = classified["parsed"]["url"]
        host = (urlparse(url).hostname or "").lower()
        if not (host == SHARE_HOST or host.endswith("." + SHARE_HOST)):
            result["error"] = f"不是 {SHARE_HOST} 連結，不抓取：{url}"
            result["guidance"] = HASH_GUIDANCE
            return result
        if not import_active:
            result["error"] = ("此連結不是官方分享連結，"
                               "無法只取得牌組加入訓練池")
            result["guidance"] = HASH_GUIDANCE
            return result
        if manager is not None and hasattr(manager, "import_from_text"):
            try:
                if manager.import_from_text(url):
                    result.update({
                        "ok": True, "count": 40,
                        "name": getattr(manager, "active_deck_name", None)})
                    return result
            except Exception as e:
                result["error"] = f"既有連結掃描備援失敗：{e}"
                result["guidance"] = HASH_GUIDANCE
                return result
        result["error"] = ("既有連結掃描備援未能匯入"
                           "（官網牌組 API 未驗證、頁面結構可能已變）")
        result["guidance"] = HASH_GUIDANCE
        return result
    result["error"] = classified["error"]
    return result
