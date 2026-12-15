"""Step 15/31：live 啟動自我檢查與首次執行引導（純函式，可測試）。

檢查 cards.json / meta_archetypes.json / 使用中牌組 / 模型權重是否
就緒；缺失時給出明確修復指令，不崩潰、不阻止啟動（降級運作：
種子卡池、belief fallback、推估牌庫、未訓練權重）。

Step 31（打包完善）：
- ensure_data_dirs()：首次執行自動建立 data/、data/decks/、
  data/class_icons/；建立失敗（唯讀目錄等）印中文提示回報，
  不丟例外。
- command_prefix()：原始碼版回 "python main.py"，PyInstaller
  frozen 版回 exe 檔名，使修復/引導指令兩種執行方式都可直接複製。
- first_run_guide()：缺 cards/meta/使用中牌組時，依
  crawl -> compile -> build-meta -> import-deck 順序印出尚需
  執行的步驟（已就緒的步驟略過；全缺時即完整四步）。

Step 32（Gemini 審查 Step31 G3）：cards.json 存在但效果未
編譯（crawl 後未跑 compile，compiled_v2 缺）時，check_startup
額外回 key="compile" 未就緒項、first_run_guide 只列 compile
（不重列 crawl），避免 cards 顯示 OK 卻模擬/推論降級無提示。
全數已編譯（或無可辨識卡片可抽檢）時不新增項目，維持既有
四項結果格式。
"""
import json
import os
import sys

from config import (CARDS_DB_PATH, DATA_DIR, DECKS_DIR,
                    META_ARCHETYPES_PATH, MODEL_WEIGHTS_PATH)

# 首次執行需建立的 data 子目錄（牌組、職業徽章模板）
DATA_SUBDIRS = ("decks", "class_icons")

# 首次資料準備步驟順序（key 對應 check_startup 結果的 key）
FIRST_RUN_ORDER = ("cards", "compile", "meta", "deck")


def ensure_data_dirs(data_dir: str = None, print_fn=print) -> dict:
    """自動建立 data 目錄樹；回 {data_dir, created, ok, error}。

    已存在的目錄不重複建立、不印訊息；新建時印中文提示。
    建立失敗（權限/唯讀/路徑被檔案佔用）不丟例外：印修復提示
    （把程式移到可寫目錄）並回 ok=False，呼叫端可降級繼續。
    print_fn=None 可靜默（測試/批次）。
    """
    data_dir = data_dir or DATA_DIR
    targets = [data_dir] + [os.path.join(data_dir, name)
                             for name in DATA_SUBDIRS]
    created = []
    try:
        for path in targets:
            if not os.path.isdir(path):
                os.makedirs(path, exist_ok=True)
                created.append(path)
    except OSError as e:
        if print_fn is not None:
            print_fn(f"[啟動] 無法建立 data 目錄 {data_dir}：{e}")
            print_fn("[啟動] 請把程式移到可寫入的目錄（例如 "
                     "C:\\sv_ai_v2\\）再執行，不要放在 "
                     "Program Files 等唯讀位置。")
        return {"data_dir": data_dir, "created": created,
                "ok": False, "error": str(e)}
    if created and print_fn is not None:
        print_fn(f"[啟動] 首次執行：已自動建立 data 目錄 "
                 f"{data_dir}（含 decks/、class_icons/）。")
    return {"data_dir": data_dir, "created": created,
            "ok": True, "error": None}


def command_prefix(frozen=None, executable=None) -> str:
    """修復/引導指令前綴：frozen 用 exe 檔名，否則 python main.py。

    frozen/executable 可注入供測試；預設讀 sys.frozen /
    sys.executable（PyInstaller 打包版 sys.executable 即 exe）。
    """
    if frozen is None:
        frozen = getattr(sys, "frozen", False)
    if not frozen:
        return "python main.py"
    exe = executable if executable is not None else sys.executable
    # Windows 路徑在非 Windows 測試環境 os.path.basename 切不開，
    # 一併以反斜線切割，確保只回 exe 檔名。
    name = str(exe).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return name or "sv_ai_v2.exe"


def _guide_commands(prefix: str) -> dict:
    """首次準備各步驟指令（依 prefix 產生 exe/python 兩版）。"""
    return {
        "cards": (f"{prefix} --mode crawl",
                  "抓取官網卡片資料庫到 data/cards.json"),
        "compile": (f"{prefix} --mode compile --provider local",
                    "編譯卡片效果（本機規則式，不需 API 金鑰）"),
        "meta": (f"{prefix} --mode build-meta",
                 "建立 14 套主流構築對應 data/meta_archetypes.json"),
        "deck": (f"{prefix} --mode import-deck "
                 "--file meta_decks\\06_midrange_abysscraft.txt",
                 "匯入使用中牌組（請換成你自己的牌表路徑）"),
    }


def _missing_keys(results: list) -> set:
    """由 check_startup 結果取缺失 key；舊格式結果以 item 推斷。"""
    keys = set()
    for r in results or []:
        if r.get("ok"):
            continue
        key = r.get("key")
        if not key:
            item = r.get("item", "")
            if "compiled_v2" in item or "效果編譯" in item:
                key = "compile"
            elif "cards.json" in item:
                key = "cards"
            elif "meta" in item:
                key = "meta"
            elif "牌組" in item:
                key = "deck"
            elif "權重" in item:
                key = "weights"
        if key:
            keys.add(key)
    return keys


def first_run_guide(results: list = None, frozen=None,
                    executable=None) -> list:
    """首次執行引導行清單（無缺失回空清單）。

    依 crawl -> compile -> build-meta -> import-deck 順序，只列
    尚需執行的步驟：cards 缺失時連帶列 compile（新抓的卡池必須
    編譯效果）；cards 已存在但未編譯（key="compile"，Step 32
    G3）只列 compile、不重列 crawl；meta/deck 缺失各自列出。
    results=None 視為全缺（完整四步，供打包腳本/文件對照）。
    """
    if results is None:
        missing = {"cards", "meta", "deck"}
    else:
        missing = _missing_keys(results)
    needed = set()
    if "cards" in missing:
        needed.update(("cards", "compile"))
    if "compile" in missing:
        needed.add("compile")
    if "meta" in missing:
        needed.add("meta")
    if "deck" in missing:
        needed.add("deck")
    if not needed:
        return []
    prefix = command_prefix(frozen=frozen, executable=executable)
    commands = _guide_commands(prefix)
    lines = ["[Startup] === 首次資料準備引導（依序執行）==="]
    step = 0
    for key in FIRST_RUN_ORDER:
        if key not in needed:
            continue
        step += 1
        cmd, desc = commands[key]
        lines.append(f"[Startup]   {step}. {cmd}   # {desc}")
    lines.append("[Startup] 完成後重新啟動 live 即可；"
                 "未完成前將降級運作，不會崩潰。")
    return lines


def _load_json(path):
    """讀 JSON；不存在/損壞回 None。"""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _json_len(path):
    """回傳 JSON 頂層容器長度；不存在/損壞回 None。"""
    data = _load_json(path)
    return len(data) if isinstance(data, (dict, list)) else None


def _compiled_coverage(cards_data):
    """抽檢 compiled_v2 覆蓋率，回 (已編譯數, 可抽檢總數)。

    可抽檢 = 具卡名/id/原文/編譯標記的卡片 dict；空殼條目
    （無任何辨識欄位）不計入分母，避免把佔位資料誤判為未
    編譯。cards_data 為 dict（{card_id: card}）或 list 皆可。
    """
    if isinstance(cards_data, dict):
        infos = list(cards_data.values())
    elif isinstance(cards_data, list):
        infos = cards_data
    else:
        return 0, 0
    total = 0
    compiled = 0
    for info in infos:
        if not isinstance(info, dict):
            continue
        if not (info.get("name") or info.get("id")
                or info.get("raw_text") or info.get("compiled_v2")
                or info.get("effects_v2")):
            continue
        total += 1
        if info.get("compiled_v2"):
            compiled += 1
    return compiled, total


def check_startup(cards_path: str = None, meta_path: str = None,
                  decks_dir: str = None, weights_path: str = None,
                  frozen=None, executable=None) -> list:
    """回傳檢查結果 list[dict]：key / item / ok / detail / fix。

    fix 指令依 frozen 自動切換 exe 版 / python 版（Step 31）。
    cards 存在但 compiled_v2 未全數編譯時，於 cards 後額外
    插入 key="compile" 未就緒項（Step 32 G3）；其餘情況維持
    cards/meta/deck/weights 四項。
    """
    cards_path = cards_path or CARDS_DB_PATH
    meta_path = meta_path or META_ARCHETYPES_PATH
    decks_dir = decks_dir or DECKS_DIR
    weights_path = weights_path or MODEL_WEIGHTS_PATH
    prefix = command_prefix(frozen=frozen, executable=executable)
    results = []

    cards_data = _load_json(cards_path)
    n_cards = (len(cards_data)
               if isinstance(cards_data, (dict, list)) else None)
    results.append({
        "key": "cards",
        "item": "卡片資料庫 cards.json",
        "ok": bool(n_cards),
        "detail": f"共 {n_cards} 張" if n_cards else "不存在或為空，將使用種子卡池（辨識/模擬受限）",
        "fix": f"{prefix} --mode crawl",
    })

    # Step 32 G3：crawl 後未 compile 時 cards 本身 OK、但效果
    # 未編譯會使模擬/推論降級；抽檢 compiled_v2 覆蓋率，
    # 未全數編譯才新增 compile 未就緒項（guide 只列 compile）。
    if n_cards:
        compiled, sampled = _compiled_coverage(cards_data)
        if sampled and compiled < sampled:
            results.append({
                "key": "compile",
                "item": "卡片效果編譯 compiled_v2",
                "ok": False,
                "detail": (f"已編譯 {compiled}/{sampled} 張，尚有 "
                           f"{sampled - compiled} 張未編譯，"
                           "模擬/推論將降級"),
                "fix": f"{prefix} --mode compile --provider local",
            })

    n_meta = _json_len(meta_path)
    results.append({
        "key": "meta",
        "item": "主流構築 meta_archetypes.json",
        "ok": bool(n_meta),
        "detail": f"共 {n_meta} 個職業構築" if n_meta else "不存在或為空，對手推斷將退回 fallback",
        "fix": f"{prefix} --mode build-meta",
    })

    deck_files = []
    if os.path.isdir(decks_dir):
        deck_files = [f for f in os.listdir(decks_dir)
                      if f.endswith(".json")]
    results.append({
        "key": "deck",
        "item": "使用中牌組 data/decks/",
        "ok": bool(deck_files),
        "detail": (f"已匯入 {len(deck_files)} 套牌組" if deck_files
                   else "尚未匯入牌組，記牌器我方剩餘將為推估"),
        "fix": f"{prefix} --mode import-deck "
               "--file meta_decks\\06_midrange_abysscraft.txt",
    })

    has_weights = os.path.isfile(weights_path) and \
        os.path.getsize(weights_path) > 0
    results.append({
        "key": "weights",
        "item": "模型權重 sv_eval_model_v2.pt",
        "ok": has_weights,
        "detail": "已存在" if has_weights else "不存在，建議將以未訓練權重推演（品質較差）",
        "fix": f"{prefix} --mode train --episodes 500",
    })
    return results


def format_startup_report(results: list, frozen=None,
                          executable=None) -> list:
    """格式化自我檢查輸出；缺失項目附修復指令與首次引導。"""
    lines = ["[Startup] === 啟動自我檢查 ==="]
    missing = 0
    for r in results:
        mark = "OK " if r["ok"] else "缺失"
        lines.append(f"[Startup] [{mark}] {r['item']}：{r['detail']}")
        if not r["ok"]:
            missing += 1
            lines.append(f"[Startup]        修復指令（在 sv_ai_v2 目錄執行）：{r['fix']}")
    if missing:
        lines.append(f"[Startup] 共 {missing} 項未就緒，將降級啟動（不崩潰）；"
                     "依上方指令修復後重啟即可。")
        # Step 31：缺 cards/meta/牌組時附依序引導（crawl ->
        # compile -> build-meta -> import-deck），exe/python 皆可。
        lines.extend(first_run_guide(results, frozen=frozen,
                                     executable=executable))
        # Step 16（Gemini 審查）：權重/meta 缺失時建議品質不可信，
        # 明確警示避免誤採納降級建議（記牌器仍可用）。
        # Step 32 G3：效果未編譯（compile）同屬建議品質降級。
        critical = [r["item"] for r in results if not r["ok"] and
                    (r.get("key") in ("weights", "meta", "compile")
                     or "權重" in r["item"] or "meta" in r["item"])]
        if critical:
            lines.append("[Startup] ⚠️ 降級模式：缺 " + "、".join(critical) +
                         "，Alt+S 戰術建議品質不可信，僅建議使用記牌器；"
                         "修復後重啟再採納建議。")
    else:
        lines.append("[Startup] 全部就緒。")
    return lines


def run_startup_check(ensure_dirs: bool = True, print_fn=print,
                      **kwargs) -> list:
    """建立 data 目錄（首次執行）+ 執行檢查並印報告，回結果清單。

    ensure_dirs 預設 True：目錄建立失敗只印提示，不阻止檢查與
    後續降級啟動。frozen/executable 等 kwargs 傳給 check_startup
    與 format_startup_report，使引導指令版本一致。
    """
    if ensure_dirs:
        # 自訂 decks_dir（測試）時以其父目錄為 data 目錄，
        # 避免在真實 data/ 產生副作用。
        decks_dir = kwargs.get("decks_dir")
        data_dir = (os.path.dirname(os.path.abspath(decks_dir))
                    if decks_dir else None)
        ensure_data_dirs(data_dir=data_dir, print_fn=print_fn)
    results = check_startup(**kwargs)
    for line in format_startup_report(
            results, frozen=kwargs.get("frozen"),
            executable=kwargs.get("executable")):
        print_fn(line)
    return results
