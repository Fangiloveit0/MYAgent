"""Step 15：live 啟動自我檢查（純函式，可測試）。

檢查 cards.json / meta_archetypes.json / 使用中牌組 / 模型權重是否
就緒；缺失時給出明確修復指令，不崩潰、不阻止啟動（降級運作：
種子卡池、belief fallback、推估牌庫、未訓練權重）。
"""
import json
import os

from config import (CARDS_DB_PATH, DATA_DIR, DECKS_DIR,
                    META_ARCHETYPES_PATH, MODEL_WEIGHTS_PATH)


def _json_len(path):
    """回傳 JSON 頂層容器長度；不存在/損壞回 None。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return len(data) if isinstance(data, (dict, list)) else None


def check_startup(cards_path: str = None, meta_path: str = None,
                  decks_dir: str = None, weights_path: str = None) -> list:
    """回傳檢查結果 list[dict]：item / ok / detail / fix（修復指令）。"""
    cards_path = cards_path or CARDS_DB_PATH
    meta_path = meta_path or META_ARCHETYPES_PATH
    decks_dir = decks_dir or DECKS_DIR
    weights_path = weights_path or MODEL_WEIGHTS_PATH
    results = []

    n_cards = _json_len(cards_path)
    results.append({
        "item": "卡片資料庫 cards.json",
        "ok": bool(n_cards),
        "detail": f"共 {n_cards} 張" if n_cards else "不存在或為空，將使用種子卡池（辨識/模擬受限）",
        "fix": "python main.py --mode crawl",
    })

    n_meta = _json_len(meta_path)
    results.append({
        "item": "主流構築 meta_archetypes.json",
        "ok": bool(n_meta),
        "detail": f"共 {n_meta} 個職業構築" if n_meta else "不存在或為空，對手推斷將退回 fallback",
        "fix": "python main.py --mode build-meta",
    })

    deck_files = []
    if os.path.isdir(decks_dir):
        deck_files = [f for f in os.listdir(decks_dir)
                      if f.endswith(".json")]
    results.append({
        "item": "使用中牌組 data/decks/",
        "ok": bool(deck_files),
        "detail": (f"已匯入 {len(deck_files)} 套牌組" if deck_files
                   else "尚未匯入牌組，記牌器我方剩餘將為推估"),
        "fix": "python main.py --mode import-deck "
               "--file meta_decks\\06_midrange_abysscraft.txt",
    })

    has_weights = os.path.isfile(weights_path) and \
        os.path.getsize(weights_path) > 0
    results.append({
        "item": "模型權重 sv_eval_model_v2.pt",
        "ok": has_weights,
        "detail": "已存在" if has_weights else "不存在，建議將以未訓練權重推演（品質較差）",
        "fix": "python main.py --mode train --episodes 500",
    })
    return results


def format_startup_report(results: list) -> list:
    """格式化自我檢查輸出；缺失項目附修復指令。"""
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
        # Step 16（Gemini 審查）：權重/meta 缺失時建議品質不可信，
        # 明確警示避免誤採納降級建議（記牌器仍可用）。
        critical = [r["item"] for r in results if not r["ok"] and
                    ("權重" in r["item"] or "meta" in r["item"])]
        if critical:
            lines.append("[Startup] ⚠️ 降級模式：缺 " + "、".join(critical) +
                         "，Alt+S 戰術建議品質不可信，僅建議使用記牌器；"
                         "修復後重啟再採納建議。")
    else:
        lines.append("[Startup] 全部就緒。")
    return lines


def run_startup_check(**kwargs) -> list:
    """執行檢查並印出報告，回傳結果清單。"""
    results = check_startup(**kwargs)
    for line in format_startup_report(results):
        print(line)
    return results
