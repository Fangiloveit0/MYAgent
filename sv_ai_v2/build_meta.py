"""主流構築 card_id 對應工具（Step 12）。

背景：meta_decks/ 內 8 套現環境主流構築為日文卡名，
meta_archetypes_draft.json 的 deck_ids 為空，直接放入
data/meta_archetypes.json 會被 sanitize_archetypes 全數移除。
本工具在使用者本機執行：

1. 先讀本機 cards.json，若卡片含 name_ja 欄位直接建立
   日文卡名 -> card_id 對照（parse_raw_card 保留 name_ja）。
2. 對照不足時，透過 Playwright 以日文 locale 請求既有
   CardList API（/web/CardList/cardList，Step 5 定版端點）。
   語言 context 注意：crawl 用 /cht/ 頁面 + zh-TW 取得中文名；
   直接請求 API 預設回日文（Step 5 實測），故此處開無語言
   前綴的 cardslist 頁、locale=ja-JP、Accept-Language=ja。
   若回傳卡名不含假名（疑似仍為中文），改以該名稱對照並
   明確提示使用者，不假裝取得日文名。
3. 把 draft 的 deck_ids 填滿、驗證（每套 40 張、同名不超
   上限、sanitize_archetypes 不移除），寫入
   data/meta_archetypes.json（舊檔備份 .bak），並把日文名
   對照快取到 data/card_name_ja.json 供 import-deck 使用。
   對應不到的卡名逐一列出警告，不臆測、不模糊猜測。

用法：python main.py --mode build-meta [--offline]
      或 python build_meta.py [--offline]
--offline 只用本機 cards.json / 既有快取，不連網。
"""
import argparse
import copy
import json
import os
import time
from collections import Counter

from config import BASE_DIR, DATA_DIR, META_ARCHETYPES_PATH, resource_path
from module_1_database import (
    CARD_LIST_API_PAGE_SIZE, CRAWL_MAX_RETRIES, CRAWL_PAGE_DELAY_SEC,
    CardDatabase, _edit_distance, api_page_offsets,
    build_card_list_api_url, deck_copy_cap, is_deck_card,
    normalize_card_name, should_continue_api_pagination,
    try_parse_card_payload,
)

# Step 31：BASE_DIR 來自 config（frozen 時為 exe 目錄，與
# data/ 同基準）；meta_decks 優先 exe 旁、退回 _MEIPASS datas。
# 舊版以 __file__ 推導，frozen 後指向 _internal，與 examples/
# 的解析基準不一致。
META_DECKS_DIR = resource_path("meta_decks")
DRAFT_PATH = os.path.join(META_DECKS_DIR, "meta_archetypes_draft.json")


def default_draft_path(base=None, meipass=None) -> str:
    """draft 檔案級路徑（Step 32 S1，呼叫時求值）。

    目錄級 META_DECKS_DIR 的盲點：exe 旁 meta_decks 目錄存在
    但缺 draft 檔（部分複製/使用者刪檔）時不會退回 _MEIPASS。
    檔案級 resource_path 則逐檔判定：exe 旁缺檔、_MEIPASS
    有檔時取後者；皆缺回 exe 旁預設路徑供錯誤訊息指向。
    base/meipass 可注入供測試。
    """
    return resource_path("meta_decks", "meta_archetypes_draft.json",
                         base=base, meipass=meipass)
NAME_JA_CACHE_PATH = os.path.join(DATA_DIR, "card_name_ja.json")
# 日文版 cardslist：官網預設語言為日文、無語言前綴（未實機
# 驗證此 URL；若 404/轉址，API 直接請求預設仍回日文，見
# Step 5 實測，故失敗不阻斷，改以 API 回應語言為準）。
JA_CARD_LIST_URL = ("https://shadowverse-wb.com/deck/cardslist/"
                    "?page=1&class=0,1,2,3,4,5,6,7"
                    "&cost=0,1,2,3,4,5,6,7,8,9,10")


def has_kana(text) -> bool:
    return any("぀" <= c <= "ヿ" for c in str(text or ""))


def build_name_index(cards: dict, name_keys=("name_ja", "name")):
    """正規化卡名 -> [card_id]（純函式）。

    cards 為 {card_id: card dict}。依序取 name_keys 中第一個
    有值的名稱欄位。回傳 dict[str, list[str]]，同名多版本
    全部保留，消歧交給 pick_card_id。
    """
    index = {}
    for cid, info in (cards or {}).items():
        info = info or {}
        name = next((info.get(k) for k in name_keys if info.get(k)),
                    None)
        key = normalize_card_name(name)
        if key:
            index.setdefault(key, []).append(str(cid))
    return index


def pick_card_id(candidate_ids, cards: dict, class_id=None,
                 cost=None):
    """同名多版本消歧（純函式），回傳 (card_id|None, ambiguous)。

    優先序：可組牌（非衍生物）> 職業完全相符 > 中立 >
    其他職業 > 費用相符（有提供 cost 時）>
    deck_enabled_num 大者。Step 13：職業完全相符與中立分開
    計分（實機「ストームブラスト」候選跨職業時舊版同分
    暫選）。最高分不只一張時 ambiguous=True，仍回傳排序
    第一張並由呼叫端警告（不靜默猜測）。
    """
    cands = [str(c) for c in (candidate_ids or [])]
    if not cands:
        return None, False
    if len(cands) == 1:
        return cands[0], False

    def rank(cid):
        card = (cards or {}).get(cid) or {}
        cls = card.get("class_id", card.get("raw_class"))
        try:
            cls = int(cls)
        except (TypeError, ValueError):
            cls = None
        class_rank = (2 if class_id is not None and cls == class_id
                      else 1 if cls == 0 else 0)
        cost_ok = (cost is not None
                   and card.get("cost") is not None
                   and int(card["cost"]) == int(cost))
        return (1 if is_deck_card(card) else 0,
                class_rank,
                1 if cost_ok else 0,
                deck_copy_cap(card))

    ranked = sorted(cands, key=rank, reverse=True)
    ambiguous = rank(ranked[0]) == rank(ranked[1])
    return ranked[0], ambiguous


def fuzzy_name_candidates(name, name_index: dict, max_dist=2):
    """正規化後編輯距離最接近的卡名候選（純函式，Step 13）。

    回傳 [(distance, normalized_key, [card_id])] 依距離排序，
    只含距離 <= max_dist 且距離 < 卡名長度 1/3 者（避免短名
    誤配）。呼叫端僅在最佳距離唯一時自動採用並標記，
    否則列候選請人工確認，不臆測。
    """
    key = normalize_card_name(name)
    if not key:
        return []
    scored = []
    for cand_key, ids in (name_index or {}).items():
        if abs(len(cand_key) - len(key)) > max_dist:
            continue
        dist = _edit_distance(key, cand_key)
        if dist <= max_dist and dist * 3 < max(len(key), 3):
            scored.append((dist, cand_key, list(ids)))
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored


def map_draft(draft: dict, name_index: dict, cards: dict):
    """把 draft 的日文卡名對應 card_id（純函式）。

    回傳 (mapped, report)：mapped 為填好 deck_ids 與
    deck_cards[].card_id/status 的 draft 深拷貝；report 為
    每套構築的對應結果 list（含 unresolved / ambiguous 清單）。
    對應不到的卡不放入 deck_ids（不臆測），逐一記錄。
    """
    mapped = copy.deepcopy(draft or {})
    report = []
    for cls_id, archs in mapped.items():
        try:
            class_id = int(cls_id)
        except (TypeError, ValueError):
            class_id = None
        for arch in archs or []:
            deck_ids, unresolved, ambiguous, fuzzy = [], [], [], []
            suggestions = {}
            for entry in arch.get("deck_cards", []) or []:
                name_ja = entry.get("name_ja") or entry.get("name")
                count = int(entry.get("count") or 0)
                cands = name_index.get(normalize_card_name(name_ja),
                                       [])
                fuzzy_key = None
                if not cands:
                    # Step 13：正規化後仍對應不到時以編輯距離
                    # 找最接近候選；最佳距離唯一才自動採用並
                    # 標記，否則列候選請人工確認，不臆測。
                    near = fuzzy_name_candidates(name_ja, name_index)
                    if near:
                        suggestions[name_ja] = [
                            (d, k, ids) for d, k, ids in near[:3]]
                        if len(near) == 1 or near[0][0] < near[1][0]:
                            fuzzy_key = near[0][1]
                            cands = near[0][2]
                cid, amb = pick_card_id(
                    cands, cards, class_id=class_id,
                    cost=entry.get("cost"))
                if cid is None:
                    entry["card_id"] = None
                    entry["status"] = "對應不到 card_id"
                    unresolved.append(name_ja)
                    continue
                entry["card_id"] = cid
                if fuzzy_key is not None:
                    entry["status"] = "已對應（模糊比對，待確認）"
                    fuzzy.append((name_ja, fuzzy_key, cid))
                else:
                    entry["status"] = ("已對應（同名多版本，待確認）"
                                       if amb else "已對應")
                if amb:
                    ambiguous.append((name_ja, cands, cid))
                deck_ids.extend([cid] * count)
            arch["deck_ids"] = deck_ids
            report.append({
                "class_id": cls_id, "name": arch.get("name", "?"),
                "total": len(deck_ids),
                "expected": sum(int(e.get("count") or 0)
                                for e in arch.get("deck_cards", [])),
                "unresolved": unresolved, "ambiguous": ambiguous,
                "fuzzy": fuzzy, "suggestions": suggestions,
            })
    return mapped, report


def validate_mapped(mapped: dict, cards: dict):
    """驗證對應結果（純函式），回傳問題清單 list[str]。

    每套 deck_ids 須合計 40、同名不超上限（限制卡 ≤1 由
    deck_copy_cap 涵蓋）、且 sanitize_archetypes 不移除
    （合法張數仍為 40）。cards 為本機資料庫，未知 id 視為
    問題（表示本機卡池未含該卡，需先 crawl 更新）。
    """
    from module_3_belief_tracker import sanitize_archetypes

    problems = []
    for cls_id, archs in (mapped or {}).items():
        for arch in archs or []:
            name = arch.get("name", "?")
            deck_ids = [str(c) for c in arch.get("deck_ids", [])]
            if len(deck_ids) != 40:
                problems.append(
                    f"[{name}] deck_ids 共 {len(deck_ids)} 張，"
                    "需為 40 張")
            for cid, qty in Counter(deck_ids).items():
                card = (cards or {}).get(cid)
                if card is None:
                    problems.append(
                        f"[{name}] card_id {cid} 不在本機卡池"
                        "（請先跑 crawl 更新）")
                elif qty > deck_copy_cap(card):
                    problems.append(
                        f"[{name}] {card.get('name', cid)} x{qty} "
                        f"超過同名上限 {deck_copy_cap(card)}")
    clean, warnings = sanitize_archetypes(mapped, _CardsView(cards))
    for cls_id, archs in (mapped or {}).items():
        kept = {a.get("name"): a for a in clean.get(str(cls_id), [])}
        for arch in archs or []:
            name = arch.get("name", "?")
            if name not in kept:
                problems.append(
                    f"[{name}] sanitize_archetypes 會移除此構築")
            elif len(kept[name].get("deck_ids", [])) != 40:
                problems.append(
                    f"[{name}] sanitize 後剩 "
                    f"{len(kept[name].get('deck_ids', []))} 張")
    return problems, warnings


class _CardsView:
    """sanitize_archetypes 只讀 db.cards，提供最小介面。"""

    def __init__(self, cards):
        self.cards = cards or {}


def load_name_ja_cache(path=NAME_JA_CACHE_PATH) -> dict:
    """讀日文名對照快取 {name_ja: card_id}，無檔回 {}。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): str(v) for k, v in data.items()} \
            if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def fetch_api_names(lang="ja", max_pages=40,
                    page_delay=CRAWL_PAGE_DELAY_SEC):
    """以指定語言 locale 請求 CardList API，回傳 {card_id: raw}。

    lang="ja" 時開無語言前綴 cardslist 頁建立 context，
    Accept-Language=ja（直接請求預設回日文，Step 5 實測）。
    失敗回 {} 並印出原因，不 raise。
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("[BuildMeta] 未安裝 playwright，無法連網對應；"
              "請先 pip install -r requirements.txt 並執行 "
              "python -m playwright install chromium")
        return {}
    locale = {"ja": "ja-JP", "cht": "zh-TW"}.get(lang)
    accept = {"ja": "ja-JP,ja;q=0.9",
              "cht": "zh-TW,zh;q=0.9"}.get(lang, "ja-JP,ja;q=0.9")
    list_url = JA_CARD_LIST_URL if lang == "ja" else \
        "https://shadowverse-wb.com/cht/deck/cardslist/?page=1"
    items_by_id = {}
    with sync_playwright() as p:
        # Step 32 G6：Chromium 未安裝時 launch 拋例外；友善
        # 失敗回 {}（呼叫端以本機對照續行並列缺漏），不 traceback。
        try:
            browser = p.chromium.launch(headless=True)
        except Exception as exc:
            print(f"[BuildMeta] 無法啟動 Chromium"
                  f"（{type(exc).__name__}: {exc}）。")
            print("[BuildMeta] Chromium 可能尚未安裝：原始碼版"
                  "請執行 python -m playwright install chromium；"
                  "打包 exe 版需先在該機安裝 Chromium（exe 本身"
                  "不含瀏覽器），或改用已備好的 data 資料。"
                  "本次改以本機對照續行。")
            return {}
        context = browser.new_context(locale=locale) if locale \
            else browser.new_context()
        page = context.new_page()
        try:
            page.goto(list_url, wait_until="networkidle",
                      timeout=30000)
            page.wait_for_timeout(400)
        except Exception as exc:
            print(f"[BuildMeta] 列表頁開啟失敗（{type(exc).__name__}），"
                  "仍嘗試直接請求 API（預設回日文）。")
        for offset in api_page_offsets(max_pages):
            url = build_card_list_api_url(offset)
            items, ok = [], False
            for attempt in range(CRAWL_MAX_RETRIES + 1):
                try:
                    resp = page.request.get(
                        url, headers={"Referer": list_url,
                                      "Accept": "application/json",
                                      "Accept-Language": accept},
                        timeout=30000)
                    items, error = try_parse_card_payload(
                        resp.text(), url=url, image_lang="cht")
                    if not error:
                        ok = True
                        break
                    print(f"[BuildMeta] API offset={offset} 解析失敗"
                          f"：{error}")
                except Exception as exc:
                    print(f"[BuildMeta] API offset={offset} 請求失敗"
                          f"：{type(exc).__name__}: {exc}")
                if attempt < CRAWL_MAX_RETRIES:
                    time.sleep(1.0 + attempt)
            if not ok:
                break
            for item in items:
                cid = str(item.get("card_id") or item.get("id")
                          or "")
                if cid:
                    items_by_id.setdefault(cid, item)
            print(f"[BuildMeta] API offset={offset} 完成，"
                  f"本頁 {len(items)} 張，累計 {len(items_by_id)} 張")
            if not should_continue_api_pagination(len(items)):
                break
            if page_delay > 0:
                time.sleep(page_delay)
        browser.close()
    return items_by_id


def build_meta(offline: bool = False, draft_path: str = None,
               out_path: str = META_ARCHETYPES_PATH,
               cache_path: str = NAME_JA_CACHE_PATH) -> dict:
    """執行對應並寫入 data/meta_archetypes.json，回傳摘要 dict。

    draft_path=None 時於呼叫時以檔案級 resource_path 解析
    （Step 32 S1：exe 旁缺檔退回 _MEIPASS）；draft 缺失/損壞
    印中文提示回 {"ok": False, ...}，不 traceback。
    """
    if draft_path is None:
        draft_path = default_draft_path()
    try:
        with open(draft_path, "r", encoding="utf-8") as f:
            draft = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[BuildMeta] 找不到或無法讀取主流構築草稿 "
              f"{draft_path}（{type(exc).__name__}: {exc}）。")
        print("[BuildMeta] 請確認 meta_decks\\"
              "meta_archetypes_draft.json 存在於程式目錄旁"
              "（打包版請整包複製 dist\\sv_ai_v2\\，不要只複製 "
              "exe）；補齊後重跑 build-meta。")
        return {"ok": False, "report": [],
                "problems": [f"draft 缺失或損壞：{draft_path}"],
                "out_path": out_path, "cache_path": cache_path}
    db = CardDatabase()
    cards = dict(db.cards or {})

    # 1) 本機對照：cards.json 的 name_ja + 既有快取
    name_index = build_name_index(cards, name_keys=("name_ja",))
    for name_ja, cid in load_name_ja_cache(cache_path).items():
        key = normalize_card_name(name_ja)
        if key and cid not in name_index.get(key, []):
            name_index.setdefault(key, []).append(cid)
    _, probe = map_draft(draft, name_index, cards)
    unresolved = [n for r in probe for n in r["unresolved"]]

    # 2) 對照不足且允許連網：日文 locale 請求 API
    fetched = {}
    if unresolved and not offline:
        print(f"[BuildMeta] 本機對照缺 {len(set(unresolved))} 種卡名，"
              "改以日文 locale 請求 CardList API…")
        fetched = fetch_api_names(lang="ja")
        if fetched:
            kana = sum(1 for it in fetched.values()
                       if has_kana(it.get("name")))
            print(f"[BuildMeta] API 取得 {len(fetched)} 張，"
                  f"其中卡名含假名 {kana} 張。")
            if kana == 0:
                print("[BuildMeta] 警告：回傳卡名不含假名，疑似"
                      "仍為中文名；改以回傳名稱對照（日文牌表"
                      "多半對應不到），請確認語言 context。")
            for cid, item in fetched.items():
                key = normalize_card_name(item.get("name"))
                if key and cid not in name_index.get(key, []):
                    name_index.setdefault(key, []).append(cid)
                # API 卡片併入驗證用卡池（不寫回 cards.json）
                cards.setdefault(cid, {
                    "id": cid, "name": item.get("name"),
                    "cost": item.get("cost"),
                    "class_id": item.get("class",
                                         item.get("class_id", 0)),
                    "deck_enabled_num": item.get(
                        "deck_enabled_num"),
                    "is_token": item.get("is_token", False),
                    "is_deck_card": is_deck_card(item),
                })
    elif unresolved and offline:
        print("[BuildMeta] --offline：只用本機對照，缺漏卡名"
              "將逐一列出。")

    mapped, report = map_draft(draft, name_index, cards)
    problems, sanitize_warnings = validate_mapped(mapped, cards)
    for r in report:
        status = "OK" if r["total"] == 40 and not r["unresolved"] \
            else "未完成"
        print(f"[BuildMeta] [{status}] {r['name']}（職業 "
              f"{r['class_id']}）：對應 {r['total']}/{r['expected']} 張")
        for name_ja in r["unresolved"]:
            print(f"[BuildMeta]   對應不到：{name_ja}")
            for dist, key, ids in r.get("suggestions", {}).get(
                    name_ja, []):
                print(f"[BuildMeta]     接近候選（距離 {dist}）："
                      f"{key} {ids}，請人工確認後改牌表卡名")
        for name_ja, key, chosen in r.get("fuzzy", []):
            print(f"[BuildMeta]   模糊比對採用：{name_ja} -> "
                  f"{key}（{chosen}），請人工確認")
        for name_ja, cands, chosen in r["ambiguous"]:
            print(f"[BuildMeta]   同名多版本：{name_ja} 候選 "
                  f"{cands}，暫選 {chosen}，請人工確認")
    for w in sanitize_warnings:
        print(f"[BuildMeta] sanitize 警告：{w}")
    for p in problems:
        print(f"[BuildMeta] 驗證問題：{p}")

    # 3) 寫入（舊檔備份）；未完全對應也寫入，belief 以
    # completeness 降權，未對應構築不會被誤當完整構築。
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            old = f.read()
        with open(out_path + ".bak", "w", encoding="utf-8") as f:
            f.write(old)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapped, f, ensure_ascii=False, indent=2)
    # 日文名快取供 import-deck 使用（只存已確認對應）
    cache = load_name_ja_cache(cache_path)
    for archs in mapped.values():
        for arch in archs or []:
            for entry in arch.get("deck_cards", []) or []:
                if entry.get("card_id"):
                    cache[entry["name_ja"]] = str(entry["card_id"])
    for cid, item in fetched.items():
        if has_kana(item.get("name")):
            cache.setdefault(item["name"], cid)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    ok = not problems
    partial = [r for r in report if r["total"] < r["expected"]]
    print(f"[BuildMeta] 已寫入 {out_path}"
          f"（{'全部驗證通過' if ok else '有驗證問題，見上'}）；"
          f"日文名快取 {cache_path} 共 {len(cache)} 筆。")
    if partial:
        # Step 13：未滿 40 不是全失敗——已對應部分仍寫入，
        # belief 以 completeness 降權使用，缺失質量以同職業
        # 組牌池補抽（sanitize_archetypes 行為）。
        detail = "、".join(
            f"{r['name']} {r['total']}/{r['expected']} 張"
            for r in partial)
        print(f"[BuildMeta] 注意：{detail} 未完全對應，但已"
              "對應部分仍會寫入並供 belief 使用（依完整度"
              "降權、缺失以同職業卡池補抽），不是全失敗；"
              "補齊上方對應不到的卡名後重跑即可升級為完整"
              "構築。")
    print("[BuildMeta] 重啟 live 後 belief 將使用主流構築"
          "推斷對手。")
    return {"ok": ok, "report": report, "problems": problems,
            "out_path": out_path, "cache_path": cache_path}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="主流構築日文卡名 -> card_id 對應工具")
    parser.add_argument("--offline", action="store_true",
                        help="只用本機 cards.json/快取，不連網")
    args = parser.parse_args(argv)
    result = build_meta(offline=args.offline)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
