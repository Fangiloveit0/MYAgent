"""Step 43A/44/45/46/48：sv_ai_v2 操作 UI（PyQt6，繁體中文，淺色 iOS 風主題）。

分頁：
  (a) 匯入現使用牌組：只用官方牌組介面（牌組代碼 / 分享連結 /
      QR 圖片，deck_import），匯入並設為使用中。Step48 移除文字
      牌表貼上/選檔入口（後端文字解析保留供內部使用，UI 不暴露）；
      4 碼代碼與 hash token 解碼未驗證，無法轉牌表時明示並引導
      至 Deck Portal 取得分享連結/QR，不假裝匯入成功。
  (b) 新增訓練牌組：同樣只用官方代碼/分享連結/QR 加入訓練池
      data/training_decks/（不設為使用中），
      「與主流對弈評估」呼叫 evolution.evaluate_deck_vs_meta
      （子任務 B 提供；不存在時顯示未就緒，不 crash）。
  (c) 訓練資料庫牌組清單：meta_decks/ 主流 + variants/ 變體 +
      data/decks/ 使用者牌組 + data/training_decks/ 訓練牌組表格。
  (d) 訓練進度與準確度：權重檔時間/大小、calibration 狀態、
      match_log 統計、train_eval 最新結果。
  (e) 自我演進：背景執行緒啟動 evolution.run_evolution，
      log 區顯示進度，不阻塞 UI（不存在時顯示未就緒）。

後端純函式與 UI 分離（list_training_database / training_status /
add_training_deck / import_active_deck / evaluate_deck_vs_meta /
start_evolution 等），不需 Qt 顯示即可單測；PyQt6 import 失敗時
後端仍可用，只有建 UI 會明確報錯。main.py 接線：
    from control_panel import run_control_panel
    run_control_panel()   # --mode ui
"""
import hashlib
import inspect
import json
import os
import queue
import re
import sys
import threading
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:  # config 不可用時退回本檔所在目錄
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = _CONFIG_BASE_DIR
TRAINING_DECKS_SUBDIR = os.path.join("data", "training_decks")
WEIGHTS_REL = os.path.join("data", "sv_eval_model_v2.pt")
CALIBRATION_REL = os.path.join("data", "calibration.json")
MATCH_LOG_REL = os.path.join("data", "match_log.jsonl")
TRAIN_EVAL_REL = os.path.join("data", "train_eval.jsonl")

try:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import (
        QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QTabWidget, QTableWidget, QTableWidgetItem,
        QTextEdit, QVBoxLayout, QWidget,
    )
    _QT_AVAILABLE = True
    _QT_ERROR = None
    try:  # Step44 進階元件；舊 stub/環境缺席時降級不影響功能
        from PyQt6.QtWidgets import QFrame, QHeaderView, QProgressBar
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QFont
    except Exception:
        QFrame = QHeaderView = QProgressBar = Qt = QFont = None
except Exception as _e:  # 無 PyQt6 時後端仍可 import / 單測
    _QT_AVAILABLE = False
    _QT_ERROR = _e
    QWidget = object  # type: ignore
    QTimer = QApplication = QFileDialog = None  # type: ignore
    QFrame = QHeaderView = QProgressBar = Qt = QFont = None



# Step45：淺色 iOS 風主題（QSS 純字串，可單測；不依賴外部檔案）
# 白/淺灰底、iOS 藍主色 #007aff、圓角 10-16px、膠囊分頁、
# 基準字體 15px（Step44 深色版 14px，Nai 反饋文字太小而放大）。
LIGHT_THEME_QSS = """
QWidget { background:#f2f2f7; color:#1c1c1e; font-size:15px;
  font-family:"Microsoft JhengHei UI","Noto Sans TC",sans-serif; }
QLabel#titleLabel { font-size:24px; font-weight:700; color:#1c1c1e; }
QLabel#summaryLabel { color:#636366; font-size:14px; }
QLabel#hintLabel { color:#636366; font-size:14px; }
QTabWidget::pane { background:#ffffff; border:1px solid #e5e5ea;
  border-radius:16px; top:-1px; padding:6px; }
QTabBar::tab { background:#e9e9ee; color:#3a3a3c; padding:10px 22px;
  border:none; border-radius:12px; margin:4px 3px; font-size:15px; }
QTabBar::tab:selected { background:#007aff; color:#ffffff; font-weight:600; }
QTabBar::tab:hover:!selected { background:#dcdce2; }
QLineEdit, QTextEdit { background:#ffffff; color:#1c1c1e;
  border:1px solid #d1d1d6; border-radius:12px; padding:10px 12px;
  font-size:15px; selection-background-color:#007aff; }
QLineEdit:focus, QTextEdit:focus { border:2px solid #007aff; }
QTextEdit#logBox { font-family:Consolas,"Cascadia Mono",monospace;
  font-size:14px; background:#fbfbfd; }
QPushButton { background:#e9e9ee; color:#1c1c1e; border:none;
  border-radius:12px; padding:11px 22px; font-size:15px; }
QPushButton:hover { background:#dcdce2; }
QPushButton:pressed { background:#c7c7cc; }
QPushButton:disabled { background:#e5e5ea; color:#aeaeb2; }
QPushButton#primaryButton { background:#007aff; color:#ffffff;
  font-weight:600; }
QPushButton#primaryButton:hover { background:#0a84ff; }
QPushButton#primaryButton:pressed { background:#0066d6; }
QPushButton#primaryButton:disabled { background:#bcd9ff; color:#ffffff; }
QTableWidget { background:#ffffff; alternate-background-color:#f2f2f7;
  gridline-color:#e5e5ea; border:1px solid #e5e5ea; border-radius:12px;
  font-size:15px; selection-background-color:#007aff;
  selection-color:#ffffff; }
QTableWidget::item { padding:8px 6px; }
QHeaderView::section { background:#f2f2f7; color:#3a3a3c; padding:10px;
  border:none; border-right:1px solid #e5e5ea; font-weight:600;
  font-size:15px; }
QProgressBar { background:#e5e5ea; border:none; border-radius:8px;
  height:16px; text-align:center; color:#3a3a3c; font-size:13px; }
QProgressBar::chunk { background:#007aff; border-radius:8px; }
QScrollBar:vertical { background:#f2f2f7; width:12px; border:none; }
QScrollBar::handle:vertical { background:#c7c7cc; border-radius:6px;
  min-height:32px; }
QScrollBar::handle:vertical:hover { background:#aeaeb2; }
QFrame#headerFrame { background:#ffffff; border:1px solid #e5e5ea;
  border-radius:16px; }
"""
# 相容別名（舊測試/外部引用）；主題已改淺色，名稱保留不代表深色
THEME_QSS = LIGHT_THEME_QSS
DARK_THEME_QSS = LIGHT_THEME_QSS

WINDOW_SIZE = (1180, 820)
WINDOW_MIN_SIZE = (960, 640)
TABLE_COLUMN_WIDTHS = (100, 280, 260, 90, 440)
TABLE_ROW_HEIGHT = 38
BASE_FONT_SIZE = 15


def format_status_summary(status, summary=None, active_deck_name=None):
    """頂部狀態摘要（純函式）：使用中牌組/權重/校準/資料庫規模。"""
    deck = active_deck_name or "未載入（匯入後顯示）"
    w = (status or {}).get("weights") or {}
    weights = (f"權重 {w['size_bytes']/(1024*1024):.1f} MB"
               if w.get("exists") and w.get("size_bytes") is not None
               else "權重 尚不存在")
    c = (status or {}).get("calibration") or {}
    if not c.get("exists"):
        calib = "校準 未建立"
    elif c.get("error"):
        calib = "校準 檔案損壞"
    elif c.get("weights_match") is False:
        calib = "校準 已失效（權重更新）"
    else:
        calib = f"校準 {c.get('method') or '已建立'}"
    parts = [f"使用中牌組：{deck}", weights, calib]
    if summary:
        parts.append(f"主流 {summary.get('meta_count', 0)} 套 · "
                     f"變體 {summary.get('variant_count', 0)} 份 · "
                     f"訓練池 {summary.get('training_count', 0)} 套")
    return "　|　".join(parts)

# ---------------------------------------------------------------------------
# 後端純函式
# ---------------------------------------------------------------------------

def _base(base_dir=None) -> str:
    return os.path.abspath(base_dir) if base_dir else BASE_DIR


def _safe_name(name, fallback="custom_deck") -> str:
    safe = re.sub(r'[\\/*?:"<>|]', "_", str(name or "")).strip()
    return safe or fallback


def count_deck_text_cards(text) -> int:
    """粗估文字牌表總張數（純函式，不驗證卡名）。

    支援 `卡名 x3` / `卡名 ×3` / `3x 卡名` / `卡名 3張`；
    無數量標記者以 1 張計；註解與空行不計。
    """
    total = 0
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^(牌組名稱|deck\s*name)\s*[:：]", line, re.I):
            continue
        m = (re.search(r"[x×]\s*(\d+)\s*$", line, re.I)
             or re.match(r"^(\d+)\s*[x×]\s+", line, re.I)
             or re.search(r"(\d+)\s*張\s*$", line))
        total += int(m.group(1)) if m else 1
    return total


def _read_text(path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _deck_entry(path, source, archetype=None) -> dict:
    name = os.path.splitext(os.path.basename(path))[0]
    count, error = None, None
    try:
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                name = str(data.get("name") or name)
                ids = data.get("deck_ids")
                count = len(ids) if isinstance(ids, list) else None
            else:
                error = "格式不符（應為 dict）"
        else:
            count = count_deck_text_cards(_read_text(path))
    except Exception as e:  # 損壞檔明示，不讓清單 crash
        error = str(e)
    return {"name": name, "path": path, "count": count,
            "source": source, "archetype": archetype, "error": error}


def _list_dir_decks(directory, source, archetype=None,
                    extensions=(".txt", ".json")) -> list:
    try:
        fnames = sorted(os.listdir(directory))
    except OSError:
        return []
    return [_deck_entry(os.path.join(directory, fn), source, archetype)
            for fn in fnames
            if fn.lower().endswith(extensions)
            and os.path.isfile(os.path.join(directory, fn))]


def list_training_database(base_dir=None) -> dict:
    """訓練資料庫牌組清單（純函式，只讀檔案系統）。

    回傳 {meta, variants, user_decks, training_decks, summary}；
    每筆 {name, path, count, source, archetype, error}，meta 另含
    variant_count。count 為文字牌表粗估張數 / json deck_ids 長度，
    讀不到時為 None 並在 error 明示（不捏造）。
    """
    base = _base(base_dir)
    meta_dir = os.path.join(base, "meta_decks")
    variants_dir = os.path.join(meta_dir, "variants")
    variants = []
    try:
        arch_dirs = sorted(os.listdir(variants_dir))
    except OSError:
        arch_dirs = []
    for arch in arch_dirs:
        sub = os.path.join(variants_dir, arch)
        if os.path.isdir(sub):
            variants.extend(_list_dir_decks(sub, "variant", arch))
    # 主流只計 .txt 牌表（meta_archetypes_draft.json 不是牌組）
    meta = _list_dir_decks(meta_dir, "meta", extensions=(".txt",))
    # meta 檔名如 01_combo_forestcraft -> archetype combo_forestcraft
    for entry in meta:
        arch = re.sub(r"^\d+_", "", entry["name"])
        entry["archetype"] = arch
        entry["variant_count"] = sum(
            1 for v in variants if v["archetype"] == arch)
    user_decks = _list_dir_decks(
        os.path.join(base, "data", "decks"), "user")
    training_decks = _list_dir_decks(
        os.path.join(base, TRAINING_DECKS_SUBDIR), "training")
    summary = {
        "meta_count": len(meta),
        "variant_count": len(variants),
        "user_count": len(user_decks),
        "training_count": len(training_decks),
        "total": len(meta) + len(variants) + len(user_decks)
                 + len(training_decks),
    }
    return {"meta": meta, "variants": variants,
            "user_decks": user_decks,
            "training_decks": training_decks, "summary": summary}


def _file_info(path) -> dict:
    try:
        st = os.stat(path)
    except OSError:
        return {"exists": False, "path": path, "size_bytes": None,
                "mtime": None, "mtime_str": None}
    return {"exists": True, "path": path, "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "mtime_str": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}


def _read_jsonl(path):
    records, bad = [], 0
    try:
        lines = _read_text(path).splitlines()
    except OSError:
        return records, bad
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("not dict")
            records.append(rec)
        except Exception:
            bad += 1
    return records, bad


def _sha256(path):
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def training_status(base_dir=None) -> dict:
    """訓練進度與準確度狀態（純函式，只讀檔案系統）。

    回傳 {weights, calibration, match_log, train_eval}：
    - weights: exists/path/size_bytes/mtime/mtime_str
    - calibration: exists/path/method/n_samples/brier_before/
      brier_after/fitted_at/weights_match（綁定 hash 與現權重比對；
      無綁定為 None）/error
    - match_log: exists/total/win/lose/unknown/winrate/bad_lines
    - train_eval: exists/records/latest（最後一筆 dict 或 None）/bad_lines
    缺檔一律 exists=False，不捏造數值。
    """
    base = _base(base_dir)
    weights = _file_info(os.path.join(base, WEIGHTS_REL))

    calib_path = os.path.join(base, CALIBRATION_REL)
    calibration = {"exists": os.path.exists(calib_path),
                   "path": calib_path, "method": None,
                   "n_samples": None, "brier_before": None,
                   "brier_after": None, "fitted_at": None,
                   "weights_match": None, "error": None}
    if calibration["exists"]:
        try:
            with open(calib_path, "r", encoding="utf-8") as f:
                calib = json.load(f)
            if not isinstance(calib, dict):
                raise ValueError("格式不符（應為 dict）")
            for key in ("method", "n_samples", "brier_before",
                        "brier_after", "fitted_at"):
                calibration[key] = calib.get(key)
            bound = calib.get("weights_sha256")
            if bound:
                calibration["weights_match"] = (
                    _sha256(weights["path"]) == bound)
        except Exception as e:
            calibration["error"] = str(e)

    match_path = os.path.join(base, MATCH_LOG_REL)
    records, bad = _read_jsonl(match_path)
    win = sum(1 for r in records if r.get("result") == "win")
    lose = sum(1 for r in records if r.get("result") == "lose")
    decided = win + lose
    match_log = {
        "exists": os.path.exists(match_path), "path": match_path,
        "total": len(records), "win": win, "lose": lose,
        "unknown": len(records) - decided,
        "winrate": round(win / decided, 4) if decided else None,
        "bad_lines": bad,
    }

    eval_path = os.path.join(base, TRAIN_EVAL_REL)
    eval_records, eval_bad = _read_jsonl(eval_path)
    train_eval = {
        "exists": os.path.exists(eval_path), "path": eval_path,
        "records": len(eval_records),
        "latest": eval_records[-1] if eval_records else None,
        "bad_lines": eval_bad,
    }
    return {"weights": weights, "calibration": calibration,
            "match_log": match_log, "train_eval": train_eval}


def _make_deck_manager():
    """建立 CardDatabase + PlayerDeckManager（lazy import 重依賴）。"""
    from module_1_database import CardDatabase
    from module_3_belief_tracker import PlayerDeckManager
    return PlayerDeckManager(CardDatabase())


def import_active_deck(text, name=None, manager=None) -> dict:
    """匯入現使用牌組並設為使用中。

    manager 可注入（測試用）；未注入時自行建立。回傳正規化 dict
    {ok, name, count, warnings, unknown, error}，任何失敗都不拋
    例外（UI 直接顯示 error）。
    """
    result = {"ok": False, "name": None, "count": 0,
              "warnings": [], "unknown": [], "error": None}
    if not str(text or "").strip():
        result["error"] = "牌表內容為空"
        return result
    try:
        mgr = manager if manager is not None else _make_deck_manager()
        raw = mgr.import_deck_text(text, name=name or None)
    except Exception as e:
        result["error"] = f"匯入失敗：{e}"
        return result
    if not isinstance(raw, dict):
        result["error"] = f"匯入回傳格式異常：{raw!r}"
        return result
    result.update({
        "ok": bool(raw.get("ok")),
        "name": raw.get("name"),
        "count": raw.get("count") or 0,
        "warnings": list(raw.get("warnings") or []),
        "unknown": list(raw.get("unknown") or []),
        "error": raw.get("error"),
    })
    if not result["ok"] and not result["error"]:
        result["error"] = "匯入未成功（原因未明，請檢查牌表）"
    return result


# ---------------------------------------------------------------------------
# Step46：牌組代碼 / 分享連結 / QR 匯入（deck_import 誠實版）
# ---------------------------------------------------------------------------

def _deck_import_module():
    import deck_import
    return deck_import


def import_deck_code(code, manager=None, fetcher=None, name=None,
                     import_active=True) -> dict:
    """以 4 碼牌組代碼匯入（也容忍誤貼 hash/分享連結）。

    4 碼代碼 API 未查證：回傳明示錯誤與 Deck Portal 引導，
    不假裝成功。manager/fetcher 可注入（測試用）。
    """
    try:
        return _deck_import_module().resolve_import_input(
            code, manager=manager, fetcher=fetcher, name=name,
            import_active=import_active)
    except Exception as e:
        return {"ok": False, "kind": "deck_code", "content": code,
                "error": f"代碼匯入失敗：{e}", "guidance": None}


def import_share_link(link, manager=None, fetcher=None, name=None,
                      import_active=True) -> dict:
    """以分享連結（或裸 hash）匯入：解析 + 分享頁掃描備援。"""
    try:
        return _deck_import_module().resolve_import_input(
            link, manager=manager, fetcher=fetcher, name=name,
            import_active=import_active)
    except Exception as e:
        return {"ok": False, "kind": "share_url", "content": link,
                "error": f"分享連結匯入失敗：{e}", "guidance": None}


def import_qr_image_file(path, manager=None, fetcher=None,
                         name=None, import_active=True) -> dict:
    """選 QR 圖片匯入：解碼後依內容分類處理。

    多個 QR 內容時逐一嘗試，任一匯入成功即回傳；全失敗回
    第一個結果並在 qr_contents 列出全部內容。解碼失敗
    （含 opencv/pyzbar 缺席）明示原因。
    """
    try:
        deck_import = _deck_import_module()
    except Exception as e:
        return {"ok": False, "kind": "qr", "content": None,
                "error": f"QR 匯入模組載入失敗：{e}", "guidance": None,
                "qr_contents": [], "decoder": None}
    decoded = deck_import.decode_qr_image(path)
    if not decoded["ok"]:
        return {"ok": False, "kind": "qr", "content": None,
                "error": decoded["error"], "guidance": None,
                "qr_contents": [], "decoder": decoded["decoder"]}
    first = None
    for content in decoded["contents"]:
        result = deck_import.resolve_import_input(
            content, manager=manager, fetcher=fetcher, name=name,
            import_active=import_active)
        result["qr_contents"] = decoded["contents"]
        result["decoder"] = decoded["decoder"]
        if result["ok"]:
            return result
        if first is None:
            first = result
    return first


def format_deck_import_result(result: dict) -> str:
    """代碼/分享連結/QR 匯入結果顯示（純函式）。"""
    result = result or {}
    lines = []
    if result.get("qr_contents"):
        lines.append(
            f"QR 解碼（{result.get('decoder') or '未知'}）："
            + "；".join(str(c) for c in result["qr_contents"]))
    if result.get("token_count"):
        lines.append(
            f"解析結果：format={result.get('format')}、"
            f"class={result.get('class_id')}"
            f"（{result.get('class_name_zh') or '未知職業'}）、"
            f"{result['token_count']} 張")
    if result.get("ok"):
        lines.append(f"匯入成功：{result.get('name')}，"
                     f"{result.get('count')} 張，已設為使用中牌組")
    else:
        lines.append(f"匯入未成功：{result.get('error') or '原因未明'}")
    if result.get("guidance"):
        lines.append(f"引導：{result['guidance']}")
    return "\n".join(lines)


def add_training_deck(text, name=None, base_dir=None, cards=None,
                      alias_index=None) -> dict:
    """把牌表加入訓練池 data/training_decks/<名稱>.txt。

    cards 提供時先以 parse_deck_text 驗證（不通過不存檔）；
    未提供時只粗估張數存檔並在 warnings 明示未驗證卡名。
    回傳 {ok, name, path, count, warnings, unknown, error}。
    """
    result = {"ok": False, "name": None, "path": None, "count": 0,
              "warnings": [], "unknown": [], "error": None}
    if not str(text or "").strip():
        result["error"] = "牌表內容為空"
        return result
    deck_name = _safe_name(name, fallback="")
    if cards:
        try:
            from module_3_belief_tracker import parse_deck_text
            parsed = parse_deck_text(text, cards,
                                     alias_index=alias_index)
        except Exception as e:
            result["error"] = f"牌表驗證失敗：{e}"
            return result
        result["count"] = parsed.get("count") or 0
        result["warnings"] = list(parsed.get("warnings") or [])
        result["unknown"] = list(parsed.get("unknown") or [])
        if not parsed.get("ok"):
            result["error"] = parsed.get("error") or "牌表驗證未通過"
            return result
        deck_name = deck_name or _safe_name(parsed.get("name"),
                                            fallback="")
    else:
        result["count"] = count_deck_text_cards(text)
        result["warnings"].append(
            "未驗證卡名（卡片資料庫未載入），僅粗估張數存檔")
        if result["count"] != 40:
            result["warnings"].append(
                f"粗估張數 {result['count']}，不是 40 張")
    deck_name = deck_name or f"training_{int(time.time()) % 100000}"
    directory = os.path.join(_base(base_dir), TRAINING_DECKS_SUBDIR)
    path = os.path.join(directory, f"{deck_name}.txt")
    try:
        os.makedirs(directory, exist_ok=True)
        if os.path.exists(path):
            result["warnings"].append(f"覆寫既有訓練牌組：{deck_name}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(text).rstrip() + "\n")
    except OSError as e:
        result["error"] = f"存檔失敗：{e}"
        return result
    result.update({"ok": True, "name": deck_name, "path": path})
    return result


def _save_training_official(result, name, base_dir):
    """存官方匯入的 40 張 deck_ids 到訓練池。

    deck_ids 已由分享頁掃描確認恰好 40 張（有卡池時已過濾
    衍生物），存檔時不再重跑文字驗證。
    """
    saved = add_training_deck(
        "\n".join(result["deck_ids"]), name=name, base_dir=base_dir)
    saved["warnings"] = [w for w in saved.get("warnings") or []
                         if "未驗證卡名" not in w]
    saved["kind"] = result.get("kind")
    saved["deck_ids"] = result["deck_ids"]
    return saved


def add_training_deck_from_official(content, name=None, base_dir=None,
                                    manager=None, fetcher=None) -> dict:
    """以官方牌組代碼/分享連結加入訓練池（不設為使用中）。

    解析出恰好 40 個 deck_ids 才存檔（內部以 card_id 文字格式
    保存，供既有訓練輪替解析）；失敗明示原因與引導。
    """
    result = _deck_import_module().resolve_import_input(
        content, manager=manager, fetcher=fetcher, name=name,
        import_active=False)
    if not result.get("ok") or len(result.get("deck_ids") or []) != 40:
        return {"ok": False, "name": None, "path": None, "count": 0,
                "warnings": [], "unknown": [],
                "error": result.get("error") or "官方匯入未成功",
                "guidance": result.get("guidance"),
                "kind": result.get("kind")}
    return _save_training_official(result, name, base_dir)


def add_training_deck_from_qr(path, name=None, base_dir=None,
                              manager=None, fetcher=None) -> dict:
    """以官方 QR 圖片加入訓練池（不設為使用中）。"""
    result = import_qr_image_file(
        path, manager=manager, fetcher=fetcher, name=name,
        import_active=False)
    if not result.get("ok") or len(result.get("deck_ids") or []) != 40:
        return {"ok": False, "name": None, "path": None, "count": 0,
                "warnings": [], "unknown": [],
                "error": result.get("error") or "QR 匯入未成功",
                "guidance": result.get("guidance"),
                "kind": result.get("kind"),
                "qr_contents": result.get("qr_contents") or [],
                "decoder": result.get("decoder")}
    saved = _save_training_official(result, name, base_dir)
    saved["qr_contents"] = result.get("qr_contents") or []
    saved["decoder"] = result.get("decoder")
    return saved


def _call_with_supported_kwargs(func, candidates: dict):
    """依函式簽名只傳它接受的參數（evolution 介面由子任務 B 定義，
    此處容忍參數命名差異，不盲猜位置參數）。"""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD
           for p in params.values()):
        return func(**candidates)
    kwargs = {k: v for k, v in candidates.items() if k in params}
    return func(**kwargs)


def _evolution_func(attr):
    """try import evolution.<attr>；不存在回 (None, 原因)。"""
    try:
        import evolution
    except Exception as e:
        return None, f"evolution 模組未就緒（{e}）"
    func = getattr(evolution, attr, None)
    if not callable(func):
        return None, f"evolution.{attr} 未就緒（函式不存在）"
    return func, None


def evaluate_deck_vs_meta(deck_path=None, deck_text=None, name=None,
                          base_dir=None, log_callback=None,
                          db=None, deck_ids=None, games=None) -> dict:
    """與主流對弈評估（呼叫 evolution.evaluate_deck_vs_meta）。

    evolution 未就緒時回 {ok: False, ready: False, message}，
    不 crash。成功回 {ok: True, ready: True, result}。
    實際介面（子任務 B）：evaluate_deck_vs_meta(deck_ids, db, ...)
    -> {winrate, games, wins, losses, draws, per_archetype, ...}；
    本 wrapper 負責把牌表文字/檔案解析成 deck_ids 並載入 db。
    """
    func, reason = _evolution_func("evaluate_deck_vs_meta")
    if func is None:
        return {"ok": False, "ready": False, "result": None,
                "message": f"評估功能未就緒：{reason}，"
                           "請等自我演進模組完成後再試"}
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        params = {}
    if "deck_ids" in params:
        return _evaluate_with_deck_ids(
            func, params, deck_path=deck_path, deck_text=deck_text,
            db=db, deck_ids=deck_ids, games=games)
    candidates = {
        "deck_path": deck_path, "path": deck_path,
        "deck_text": deck_text, "text": deck_text,
        "name": name, "deck_name": name,
        "base_dir": _base(base_dir),
        "log_callback": log_callback, "callback": log_callback,
        "on_log": log_callback,
    }
    try:
        result = _call_with_supported_kwargs(func, candidates)
    except Exception as e:
        return {"ok": False, "ready": True, "result": None,
                "message": f"評估執行失敗：{e}"}
    return {"ok": True, "ready": True, "result": result,
            "message": "評估完成"}


def _evaluate_with_deck_ids(func, params, deck_path=None,
                            deck_text=None, db=None, deck_ids=None,
                            games=None) -> dict:
    """evolution 實際介面路徑：解析牌表 -> deck_ids，載入 db 後評估。"""
    try:
        if db is None:
            from module_1_database import CardDatabase
            db = CardDatabase()
        cards = getattr(db, "cards", db)
        if not cards:
            return {"ok": False, "ready": True, "result": None,
                    "message": "評估失敗：卡片資料庫為空，"
                               "請先跑 crawl / build-meta"}
        if deck_ids is None:
            text = deck_text
            if not str(text or "").strip() and deck_path:
                text = _read_text(deck_path)
            if not str(text or "").strip():
                return {"ok": False, "ready": True, "result": None,
                        "message": "評估失敗：沒有牌表內容，"
                                   "請先以官方代碼/連結/QR 加入訓練池"}
            try:
                from build_meta import load_name_ja_cache
                alias_index = load_name_ja_cache()
            except Exception:
                alias_index = {}
            from module_3_belief_tracker import parse_deck_text
            parsed = parse_deck_text(text, cards,
                                     alias_index=alias_index)
            if not parsed.get("ok"):
                detail = parsed.get("error") or "牌表解析未通過"
                unknown = parsed.get("unknown") or []
                if unknown:
                    detail += "；未知卡名：" + "、".join(
                        str(u) for u in unknown[:10])
                return {"ok": False, "ready": True, "result": None,
                        "message": f"評估失敗：{detail}"}
            deck_ids = parsed["deck_ids"]
        kwargs = {}
        if games is not None and "games" in params:
            kwargs["games"] = games
        result = func(deck_ids, db, **kwargs)
    except Exception as e:
        return {"ok": False, "ready": True, "result": None,
                "message": f"評估執行失敗：{e}"}
    return {"ok": True, "ready": True, "result": result,
            "message": "評估完成"}


def start_evolution(log_callback=None, base_dir=None, **kwargs) -> dict:
    """同步呼叫 evolution.run_evolution（UI 會放背景執行緒跑）。

    未就緒回 {ok: False, ready: False, message}，不 crash。
    log_callback 若 run_evolution 接受 log_callback/callback/on_log
    參數會傳入，供 UI log 區即時顯示。
    """
    func, reason = _evolution_func("run_evolution")
    if func is None:
        return {"ok": False, "ready": False, "result": None,
                "message": f"自我演進未就緒：{reason}，"
                           "請等自我演進模組完成後再試"}
    candidates = {
        "base_dir": _base(base_dir),
        "log_callback": log_callback, "callback": log_callback,
        "on_log": log_callback, "progress_callback": log_callback,
        **kwargs,
    }
    try:
        result = _call_with_supported_kwargs(func, candidates)
    except Exception as e:
        return {"ok": False, "ready": True, "result": None,
                "message": f"自我演進執行失敗：{e}"}
    return {"ok": True, "ready": True, "result": result,
            "message": "自我演進完成"}


def start_targeted_training(manager=None, episodes=200,
                            games_per_opponent=2, base_dir=None,
                            log_callback=None,
                            progress_callback=None) -> dict:
    """針對性訓練：使用中牌組為主方 vs 全部主流+變體輪替。

    manager 未注入時自行建立（載入已存牌組並設使用中）；
    無使用中牌組明示先以官方代碼/連結/QR 匯入。
    """
    try:
        mgr = manager if manager is not None else _make_deck_manager()
    except Exception as e:
        return {"ok": False, "error": f"卡片資料庫載入失敗：{e}",
                "guidance": "請先跑 crawl / build-meta"}
    main_ids = list(getattr(mgr, "active_deck_ids", None) or [])
    main_name = getattr(mgr, "active_deck_name", None) or "使用中牌組"
    if len(main_ids) != 40:
        return {"ok": False,
                "error": "尚無使用中牌組（或張數不完整）",
                "guidance": "請先在匯入分頁以官方牌組代碼/"
                            "分享連結/QR 匯入使用中牌組"}
    try:
        from targeted_training import run_targeted_training
    except Exception as e:
        return {"ok": False, "error": f"針對性訓練模組未就緒：{e}"}
    return run_targeted_training(
        main_ids, main_name=main_name,
        db=getattr(mgr, "db", None), episodes=episodes,
        games_per_opponent=games_per_opponent, base_dir=base_dir,
        log_callback=log_callback,
        progress_callback=progress_callback)


def format_targeted_result(result: dict) -> str:
    try:
        from targeted_training import format_targeted_result as _fmt
        return _fmt(result)
    except Exception:
        return str(result)


# ---------------------------------------------------------------------------
# 顯示格式化（純函式）
# ---------------------------------------------------------------------------

def format_import_result(result: dict) -> str:
    lines = []
    if result.get("ok"):
        lines.append(f"匯入成功：{result.get('name')}，"
                     f"{result.get('count')} 張，已設為使用中牌組")
    else:
        lines.append(f"匯入失敗：{result.get('error') or '原因未明'}")
        if result.get("count"):
            lines.append(f"已辨識 {result['count']} 張")
    for unknown in result.get("unknown") or []:
        lines.append(f"未知卡名：{unknown}")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    return "\n".join(lines)


def format_training_deck_result(result: dict) -> str:
    lines = []
    if result.get("ok"):
        lines.append(f"已加入訓練池：{result.get('name')}，"
                     f"{result.get('count')} 張")
        lines.append(f"存檔位置：{result.get('path')}")
    else:
        lines.append(f"加入失敗：{result.get('error') or '原因未明'}")
    for unknown in result.get("unknown") or []:
        lines.append(f"未知卡名：{unknown}")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    if result.get("guidance"):
        lines.append(f"引導：{result['guidance']}")
    return "\n".join(lines)


def format_evaluation_result(outcome: dict) -> str:
    if not outcome.get("ready"):
        return outcome.get("message") or "評估功能未就緒"
    if not outcome.get("ok"):
        return outcome.get("message") or "評估執行失敗"
    result = outcome.get("result")
    if isinstance(result, dict):
        lines = ["與主流對弈評估結果："]
        winrate = result.get("winrate")
        if winrate is None:
            lines.append("  綜合勝率：無法評估（主流池為空或無對局）")
        else:
            lines.append(
                f"  綜合勝率：{winrate * 100:.1f}%"
                f"（{result.get('wins', 0)}勝{result.get('losses', 0)}敗"
                f"{result.get('draws', 0)}和，共 {result.get('games', 0)} 局）")
        if result.get("repaired"):
            lines.append("  注意：牌組不合法，已自動修復後評估"
                         "（結果不完全代表原牌表）")
        per_arch = result.get("per_archetype") or {}
        if isinstance(per_arch, dict) and per_arch:
            lines.append("  各主流構築：")
            for slug, stat in per_arch.items():
                if not isinstance(stat, dict):
                    continue
                wr = stat.get("winrate")
                wr_text = f"{wr * 100:.1f}%" if wr is not None else "未評估"
                lines.append(
                    f"    {stat.get('name') or slug}：{wr_text}"
                    f"（{stat.get('games', 0)} 局）")
        for warning in result.get("warnings") or []:
            lines.append(f"  警告：{warning}")
        known = {"winrate", "games", "wins", "losses", "draws",
                 "repaired", "per_archetype", "warnings", "class_id"}
        for key, value in result.items():
            if key not in known:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)
    return f"與主流對弈評估結果：{result}"


def format_training_status(status: dict) -> str:
    w = status["weights"]
    if w["exists"]:
        size_mb = w["size_bytes"] / (1024 * 1024)
        weights_line = (f"訓練權重：存在，{size_mb:.2f} MB，"
                        f"更新時間 {w['mtime_str']}")
    else:
        weights_line = ("訓練權重：尚不存在"
                        "（data/sv_eval_model_v2.pt），請先跑訓練")
    c = status["calibration"]
    if not c["exists"]:
        calib_line = "勝率校準：尚無 calibration.json，請跑 calibrate"
    elif c["error"]:
        calib_line = f"勝率校準：檔案損壞（{c['error']}），請重跑 calibrate"
    else:
        calib_line = (f"勝率校準：方法 {c['method']}，"
                      f"樣本 {c['n_samples']}，"
                      f"Brier {c['brier_before']} -> {c['brier_after']}")
        if c["fitted_at"]:
            calib_line += f"，擬合時間 {c['fitted_at']}"
        if c["weights_match"] is False:
            calib_line += "（警告：權重已更新，校準已失效，請重跑 calibrate）"
        elif c["weights_match"] is True:
            calib_line += "（權重綁定相符）"
    m = status["match_log"]
    if not m["exists"] or not m["total"]:
        match_line = "對局紀錄：尚無紀錄（data/match_log.jsonl）"
    else:
        wr = (f"{m['winrate'] * 100:.1f}%"
              if m["winrate"] is not None else "無已判定局")
        match_line = (f"對局紀錄：共 {m['total']} 局，勝 {m['win']} / "
                      f"敗 {m['lose']} / 未判定 {m['unknown']}，"
                      f"已判定勝率 {wr}")
        if m["bad_lines"]:
            match_line += f"（跳過 {m['bad_lines']} 行損壞紀錄）"
    t = status["train_eval"]
    if not t["exists"] or not t["records"]:
        eval_line = "訓練評估：尚無 train_eval 紀錄"
    else:
        eval_line = (f"訓練評估：共 {t['records']} 筆，"
                     f"最新一筆 {json.dumps(t['latest'], ensure_ascii=False)}")
    return "\n".join([weights_line, calib_line, match_line, eval_line])


# ---------------------------------------------------------------------------
# PyQt6 UI
# ---------------------------------------------------------------------------

class ControlPanel(QWidget):
    """操作 UI 主視窗。deck_manager 可注入（測試 / main 共用）。"""

    def __init__(self, base_dir=None, deck_manager=None, parent=None):
        if not _QT_AVAILABLE:
            raise RuntimeError(f"PyQt6 未安裝，無法開啟操作 UI：{_QT_ERROR}")
        super().__init__(parent)
        self.base_dir = _base(base_dir)
        self._deck_manager = deck_manager
        self._msg_queue = queue.Queue()
        self._evolution_thread = None
        self._evaluate_thread = None
        self._deck_import_thread = None
        self._training_import_thread = None
        self._targeted_thread = None
        self._last_training_deck = None  # {name, path, text}
        self.setWindowTitle("sv_ai_v2 操作面板")
        self.resize(*WINDOW_SIZE)
        try:
            self.setMinimumSize(*WINDOW_MIN_SIZE)
        except Exception:
            pass
        self.setStyleSheet(LIGHT_THEME_QSS)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_import_tab(), "匯入現使用牌組")
        self.tabs.addTab(self._build_training_tab(), "新增訓練牌組")
        self.tabs.addTab(self._build_database_tab(), "訓練資料庫")
        self.tabs.addTab(self._build_status_tab(), "訓練進度與準確度")
        self.tabs.addTab(self._build_evolution_tab(), "自我演進")
        layout = QVBoxLayout()
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        header = QFrame() if QFrame is not None else QWidget()
        header.setObjectName("headerFrame")
        header_layout = QVBoxLayout()
        header_layout.setContentsMargins(18, 14, 18, 14)
        title = QLabel("sv_ai_v2 操作面板")
        title.setObjectName("titleLabel")
        header_layout.addWidget(title)
        self.summary_label = QLabel("載入狀態中…")
        self.summary_label.setObjectName("summaryLabel")
        header_layout.addWidget(self.summary_label)
        header.setLayout(header_layout)
        layout.addWidget(header)
        layout.addWidget(self.tabs)
        self.setLayout(layout)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll_queue)
        self._timer.start(200)
        self.refresh_database()
        self.refresh_status()
        self.refresh_summary()

    # -- 共用小工具 ---------------------------------------------------
    def _manager(self):
        if self._deck_manager is None:
            self._deck_manager = _make_deck_manager()
        return self._deck_manager


    @staticmethod
    def _result_box(placeholder="結果將顯示在這裡"):
        box = QTextEdit()
        box.setReadOnly(True)
        box.setObjectName("logBox")
        box.setPlaceholderText(placeholder)
        if QFont is not None:
            try:
                box.setFont(QFont("Consolas", 11))
            except Exception:
                pass
        return box

    @staticmethod
    def _primary(button):
        button.setObjectName("primaryButton")
        return button

    @staticmethod
    def _progress_bar():
        if QProgressBar is None:
            return None
        bar = QProgressBar()
        bar.setRange(0, 0)  # 不確定進度（背景工作無百分比）
        bar.setTextVisible(False)
        bar.hide()
        return bar

    @staticmethod
    def _set_progress(bar, running):
        if bar is None:
            return
        if running:
            bar.show()
        else:
            bar.hide()

    def _active_deck_name(self):
        mgr = self._deck_manager
        name = getattr(mgr, "active_deck_name", None) if mgr else None
        return name or None

    def refresh_summary(self):
        try:
            db = list_training_database(self.base_dir)
            summary = db["summary"]
        except Exception:
            summary = None
        self.summary_label.setText(format_status_summary(
            training_status(self.base_dir), summary,
            self._active_deck_name()))

    # -- (a) 匯入現使用牌組 -------------------------------------------
    def _build_import_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        hint = QLabel("以官方牌組介面匯入：牌組代碼 / 分享連結 / QR code。")
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)
        self.import_name_edit = QLineEdit()
        self.import_name_edit.setPlaceholderText("牌組名稱（可留空）")
        layout.addWidget(self.import_name_edit)
        # Step46/48：只保留官方牌組代碼 / 分享連結 / QR 圖片匯入
        code_hint = QLabel(
            "4 碼代碼與 hash 解碼未驗證，無法轉牌表時會明示引導"
            "至 Deck Portal 取得分享連結 / QR")
        code_hint.setObjectName("hintLabel")
        layout.addWidget(code_hint)
        code_row = QHBoxLayout()
        self.deck_code_edit = QLineEdit()
        self.deck_code_edit.setPlaceholderText("4 碼牌組代碼（或貼 deck hash）")
        code_row.addWidget(self.deck_code_edit)
        self.deck_code_btn = QPushButton("以代碼匯入")
        self.deck_code_btn.clicked.connect(self._on_import_deck_code)
        code_row.addWidget(self._primary(self.deck_code_btn))
        layout.addLayout(code_row)
        share_row = QHBoxLayout()
        self.share_link_edit = QLineEdit()
        self.share_link_edit.setPlaceholderText(
            "分享連結 https://shadowverse-wb.com/web/Deck/share?hash=...")
        share_row.addWidget(self.share_link_edit)
        self.share_link_btn = QPushButton("以分享連結匯入")
        self.share_link_btn.clicked.connect(self._on_import_share_link)
        share_row.addWidget(self._primary(self.share_link_btn))
        layout.addLayout(share_row)
        qr_row = QHBoxLayout()
        self.qr_image_btn = QPushButton("選 QR 圖片匯入")
        self.qr_image_btn.clicked.connect(self._on_import_qr_image)
        qr_row.addWidget(self._primary(self.qr_image_btn))
        self.qr_path_label = QLabel("尚未選擇 QR 圖片")
        self.qr_path_label.setObjectName("hintLabel")
        qr_row.addWidget(self.qr_path_label)
        layout.addLayout(qr_row)
        self.import_result_box = self._result_box("匯入結果將顯示在這裡（成功張數 / 未知卡名 / 警告）")
        layout.addWidget(self.import_result_box)
        tab.setLayout(layout)
        return tab

    # -- Step46 代碼/分享連結/QR（背景執行緒，抓頁不卡 UI）----------
    def _manager_or_none(self):
        try:
            return self._manager()
        except Exception:
            return None  # 代碼引導/解析不需 manager；掃描失敗會明示

    def _set_deck_import_buttons_enabled(self, enabled):
        for btn in (getattr(self, "deck_code_btn", None),
                    getattr(self, "share_link_btn", None),
                    getattr(self, "qr_image_btn", None)):
            if btn is not None:
                btn.setEnabled(enabled)

    def _start_deck_import(self, work, label):
        if (self._deck_import_thread is not None
                and self._deck_import_thread.is_alive()):
            self.import_result_box.setPlainText(
                "匯入處理中，請等目前這次完成")
            return
        self.import_result_box.setPlainText(f"{label}處理中（背景執行）…")
        self._set_deck_import_buttons_enabled(False)

        def run():
            try:
                result = work()
            except Exception as e:  # 後端應自行回 dict，此為最後防線
                result = {"ok": False, "error": f"匯入失敗：{e}"}
            self._msg_queue.put(("deck_import_done", result))

        self._deck_import_thread = threading.Thread(
            target=run, daemon=True, name="deck-import")
        self._deck_import_thread.start()

    def _on_import_deck_code(self):
        code = self.deck_code_edit.text().strip()
        name = self.import_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_deck_import(
            lambda: import_deck_code(code, manager=manager, name=name),
            "牌組代碼匯入")

    def _on_import_share_link(self):
        link = self.share_link_edit.text().strip()
        name = self.import_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_deck_import(
            lambda: import_share_link(link, manager=manager, name=name),
            "分享連結匯入")

    def _on_import_qr_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 QR 圖片", self.base_dir,
            "圖片檔 (*.png *.jpg *.jpeg *.bmp *.webp);;所有檔案 (*)")
        if not path:
            return
        self.qr_path_label.setText(path)
        name = self.import_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_deck_import(
            lambda: import_qr_image_file(path, manager=manager, name=name),
            "QR 圖片匯入")

    # -- (b) 新增訓練牌組 ---------------------------------------------
    def _build_training_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        hint = QLabel("以官方牌組代碼 / 分享連結 / QR code 加入訓練池"
                      " data/training_decks/（不設為使用中）。")
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)
        self.training_name_edit = QLineEdit()
        self.training_name_edit.setPlaceholderText("訓練牌組名稱（可留空）")
        layout.addWidget(self.training_name_edit)
        code_row = QHBoxLayout()
        self.training_code_edit = QLineEdit()
        self.training_code_edit.setPlaceholderText(
            "4 碼牌組代碼（或貼 deck hash）")
        code_row.addWidget(self.training_code_edit)
        self.training_code_btn = QPushButton("以代碼加入訓練池")
        self.training_code_btn.clicked.connect(
            self._on_add_training_code)
        code_row.addWidget(self._primary(self.training_code_btn))
        layout.addLayout(code_row)
        share_row = QHBoxLayout()
        self.training_share_link_edit = QLineEdit()
        self.training_share_link_edit.setPlaceholderText(
            "分享連結 https://shadowverse-wb.com/web/Deck/share?hash=...")
        share_row.addWidget(self.training_share_link_edit)
        self.training_share_link_btn = QPushButton("以分享連結加入訓練池")
        self.training_share_link_btn.clicked.connect(
            self._on_add_training_share_link)
        share_row.addWidget(self._primary(self.training_share_link_btn))
        layout.addLayout(share_row)
        qr_row = QHBoxLayout()
        self.training_qr_btn = QPushButton("選 QR 圖片加入訓練池")
        self.training_qr_btn.clicked.connect(self._on_add_training_qr)
        qr_row.addWidget(self._primary(self.training_qr_btn))
        self.training_qr_path_label = QLabel("尚未選擇 QR 圖片")
        self.training_qr_path_label.setObjectName("hintLabel")
        qr_row.addWidget(self.training_qr_path_label)
        layout.addLayout(qr_row)
        targeted_hint = QLabel(
            "針對性訓練：使用中牌組為主方，對手輪替全部主流+變體，"
            "顯示各對手勝率與整體精準度變化。")
        targeted_hint.setObjectName("hintLabel")
        layout.addWidget(targeted_hint)
        targeted_row = QHBoxLayout()
        self.targeted_episodes_edit = QLineEdit()
        self.targeted_episodes_edit.setText("200")
        self.targeted_episodes_edit.setPlaceholderText(
            "針對性訓練 episodes（預設 200）")
        targeted_row.addWidget(self.targeted_episodes_edit)
        self.targeted_btn = QPushButton("啟動針對性訓練")
        self.targeted_btn.clicked.connect(self._on_start_targeted)
        targeted_row.addWidget(self._primary(self.targeted_btn))
        layout.addLayout(targeted_row)
        self.training_eval_btn = QPushButton("與主流對弈評估")
        self.training_eval_btn.clicked.connect(self._on_evaluate)
        layout.addWidget(self._primary(self.training_eval_btn))
        self.training_progress = self._progress_bar()
        if self.training_progress is not None:
            layout.addWidget(self.training_progress)
        self.training_result_box = self._result_box(
            "加入訓練池與對弈評估結果將顯示在這裡")
        layout.addWidget(self.training_result_box)
        tab.setLayout(layout)
        return tab

    def _set_training_import_buttons_enabled(self, enabled):
        for btn in (getattr(self, "training_code_btn", None),
                    getattr(self, "training_share_link_btn", None),
                    getattr(self, "training_qr_btn", None)):
            if btn is not None:
                btn.setEnabled(enabled)

    def _start_training_import(self, work, label):
        if (getattr(self, "_training_import_thread", None) is not None
                and self._training_import_thread.is_alive()):
            self.training_result_box.setPlainText(
                "加入訓練池處理中，請等目前這次完成")
            return
        self.training_result_box.setPlainText(
            f"{label}處理中（背景執行）…")
        self._set_training_import_buttons_enabled(False)
        self._set_progress(getattr(self, "training_progress", None), True)

        def run():
            try:
                result = work()
            except Exception as e:
                result = {"ok": False, "error": f"加入失敗：{e}"}
            self._msg_queue.put(("training_import_done", result))

        self._training_import_thread = threading.Thread(
            target=run, daemon=True, name="training-deck-import")
        self._training_import_thread.start()

    def _on_add_training_code(self):
        content = self.training_code_edit.text().strip()
        name = self.training_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_training_import(
            lambda: add_training_deck_from_official(
                content, name=name, base_dir=self.base_dir,
                manager=manager),
            "牌組代碼加入訓練池")

    def _on_add_training_share_link(self):
        content = self.training_share_link_edit.text().strip()
        name = self.training_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_training_import(
            lambda: add_training_deck_from_official(
                content, name=name, base_dir=self.base_dir,
                manager=manager),
            "分享連結加入訓練池")

    def _on_add_training_qr(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 QR 圖片", self.base_dir,
            "圖片檔 (*.png *.jpg *.jpeg *.bmp *.webp);;所有檔案 (*)")
        if not path:
            return
        self.training_qr_path_label.setText(path)
        name = self.training_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_training_import(
            lambda: add_training_deck_from_qr(
                path, name=name, base_dir=self.base_dir,
                manager=manager),
            "QR 圖片加入訓練池")

    def _on_evaluate(self):
        deck = self._last_training_deck or {}
        if not deck:
            self.training_result_box.setPlainText(
                "請先以官方代碼/連結/QR 加入訓練池，再進行評估")
            return
        self.training_result_box.setPlainText("評估進行中（背景執行）…")
        self.training_eval_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None), True)

        def work():
            mgr = self._deck_manager
            outcome = evaluate_deck_vs_meta(
                deck_path=deck.get("path"),
                deck_text=deck.get("text"),
                name=deck.get("name")
                     or self.training_name_edit.text().strip() or None,
                base_dir=self.base_dir,
                db=getattr(mgr, "db", None),
                log_callback=lambda msg: self._msg_queue.put(
                    ("eval_log", str(msg))))
            self._msg_queue.put(("eval_done", outcome))

        self._evaluate_thread = threading.Thread(
            target=work, daemon=True, name="evaluate-deck")
        self._evaluate_thread.start()


    def _on_start_targeted(self):
        if (getattr(self, "_targeted_thread", None) is not None
                and self._targeted_thread.is_alive()):
            self.training_result_box.setPlainText(
                "針對性訓練進行中，請等目前這次完成")
            return
        try:
            episodes = max(1, int(
                self.targeted_episodes_edit.text().strip() or "200"))
        except ValueError:
            self.training_result_box.setPlainText(
                "episodes 須為正整數")
            return
        self.training_result_box.setPlainText(
            "針對性訓練進行中（訓練前評估 -> 訓練 -> 訓練後評估）…")
        self.targeted_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None), True)

        def work():
            try:
                manager = self._manager()
            except Exception:
                manager = None
            outcome = start_targeted_training(
                manager=manager, episodes=episodes,
                base_dir=self.base_dir,
                log_callback=lambda msg: self._msg_queue.put(
                    ("targeted_log", str(msg))),
                progress_callback=lambda info: self._msg_queue.put(
                    ("targeted_progress", info)))
            self._msg_queue.put(("targeted_done", outcome))

        self._targeted_thread = threading.Thread(
            target=work, daemon=True, name="targeted-training")
        self._targeted_thread.start()

    # -- (c) 訓練資料庫 -----------------------------------------------
    def _build_database_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        self.database_summary_label = QLabel("")
        layout.addWidget(self.database_summary_label)
        self.database_table = QTableWidget()
        self.database_table.setColumnCount(5)
        self.database_table.setHorizontalHeaderLabels(
            ["類別", "名稱", "構築/原型", "張數", "路徑"])
        self.database_table.setSortingEnabled(True)
        try:
            self.database_table.setAlternatingRowColors(True)
            self.database_table.setSelectionBehavior(
                self.database_table.SelectionBehavior.SelectRows)
        except Exception:
            pass
        try:  # Step45 列高加大（獨立 try，stub 缺元件不影響其他設定）
            self.database_table.verticalHeader().setDefaultSectionSize(
                TABLE_ROW_HEIGHT)
        except Exception:
            pass
        for col, width in enumerate(TABLE_COLUMN_WIDTHS):
            try:
                self.database_table.setColumnWidth(col, width)
            except Exception:
                pass
        if QHeaderView is not None:
            try:
                header = self.database_table.horizontalHeader()
                header.setStretchLastSection(True)
                header.setSectionResizeMode(
                    1, QHeaderView.ResizeMode.Stretch)
            except Exception:
                pass
        layout.addWidget(self.database_table)
        self.database_refresh_btn = QPushButton("重新整理")
        self.database_refresh_btn.clicked.connect(self.refresh_database)
        layout.addWidget(self.database_refresh_btn)
        tab.setLayout(layout)
        return tab

    def refresh_database(self):
        db = list_training_database(self.base_dir)
        s = db["summary"]
        self.database_summary_label.setText(
            f"主流 {s['meta_count']} 套、變體 {s['variant_count']} 份、"
            f"使用者牌組 {s['user_count']} 套、"
            f"訓練牌組 {s['training_count']} 套，共 {s['total']} 套")
        rows = []
        for e in db["meta"]:
            rows.append(("主流", e["name"],
                         f"{e['archetype']}（變體 {e['variant_count']} 份）",
                         e))
        for e in db["variants"]:
            rows.append(("變體", e["name"], e["archetype"] or "", e))
        for e in db["user_decks"]:
            rows.append(("使用者", e["name"], "", e))
        for e in db["training_decks"]:
            rows.append(("訓練池", e["name"], "", e))
        try:
            self.database_table.setSortingEnabled(False)
        except Exception:
            pass
        if not rows:
            rows = [("—", "尚無牌組資料（請先跑 build-meta / 匯入牌組）",
                     "", {"count": None, "error": "", "path": ""})]
        self.database_table.setRowCount(len(rows))
        for i, (kind, name, arch, entry) in enumerate(rows):
            count = (str(entry["count"]) if entry["count"] is not None
                     else f"讀取失敗：{entry['error']}")
            for j, value in enumerate(
                    (kind, name, arch, count, entry["path"])):
                self.database_table.setItem(
                    i, j, QTableWidgetItem(str(value)))
        try:
            self.database_table.setSortingEnabled(True)
        except Exception:
            pass
        return db

    # -- (d) 訓練進度與準確度 -----------------------------------------
    def _build_status_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        self.status_box = self._result_box("尚無訓練狀態：請先跑 setup_all 訓練與 calibrate")
        layout.addWidget(self.status_box)
        self.winrate_label = QLabel("對局勝率：尚無紀錄")
        self.winrate_label.setObjectName("hintLabel")
        layout.addWidget(self.winrate_label)
        self.winrate_bar = None
        if QProgressBar is not None:
            self.winrate_bar = QProgressBar()
            self.winrate_bar.setRange(0, 100)
            self.winrate_bar.setValue(0)
            layout.addWidget(self.winrate_bar)
        self.status_refresh_btn = QPushButton("重新整理")
        self.status_refresh_btn.clicked.connect(self.refresh_status)
        layout.addWidget(self.status_refresh_btn)
        tab.setLayout(layout)
        return tab

    def refresh_status(self):
        status = training_status(self.base_dir)
        self.status_box.setPlainText(format_training_status(status))
        winrate = (status.get("match_log") or {}).get("winrate")
        if winrate is None:
            self.winrate_label.setText("對局勝率：尚無已判定對局紀錄")
            if self.winrate_bar is not None:
                self.winrate_bar.setValue(0)
        else:
            self.winrate_label.setText(
                f"對局勝率：{winrate * 100:.1f}%")
            if self.winrate_bar is not None:
                self.winrate_bar.setValue(round(winrate * 100))
        return status

    # -- (e) 自我演進 ---------------------------------------------------
    def _build_evolution_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        hint = QLabel("啟動自我演進（evolution.run_evolution）在背景執行，進度顯示於下方 log，不會卡住介面。")
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)
        self.evolution_btn = QPushButton("啟動自我演進")
        self.evolution_btn.clicked.connect(self._on_start_evolution)
        layout.addWidget(self._primary(self.evolution_btn))
        self.evolution_progress = self._progress_bar()
        if self.evolution_progress is not None:
            layout.addWidget(self.evolution_progress)
        self.evolution_log_box = self._result_box("演進 log 將顯示在這裡（世代 / 勝率 / 寫入變體）")
        layout.addWidget(self.evolution_log_box)
        tab.setLayout(layout)
        return tab

    def _on_start_evolution(self):
        if (self._evolution_thread is not None
                and self._evolution_thread.is_alive()):
            self._append_evolution_log("自我演進已在執行中，請等它完成")
            return
        self.evolution_btn.setEnabled(False)
        self._set_progress(getattr(self, "evolution_progress", None), True)
        self._append_evolution_log("啟動自我演進（背景執行）…")

        def work():
            outcome = start_evolution(
                log_callback=lambda msg: self._msg_queue.put(
                    ("evo_log", str(msg))),
                base_dir=self.base_dir)
            self._msg_queue.put(("evo_done", outcome))

        self._evolution_thread = threading.Thread(
            target=work, daemon=True, name="evolution")
        self._evolution_thread.start()

    def _append_evolution_log(self, message):
        self.evolution_log_box.append(str(message))

    # -- 背景訊息輪詢（QTimer，主執行緒更新 UI） ----------------------
    def _poll_queue(self):
        while True:
            try:
                kind, payload = self._msg_queue.get_nowait()
            except queue.Empty:
                return
            if kind == "evo_log":
                self._append_evolution_log(payload)
            elif kind == "evo_done":
                self._append_evolution_log(
                    payload.get("message") or "自我演進結束")
                if payload.get("ok") and payload.get("result") is not None:
                    text = str(payload["result"])
                    if len(text) > 2000:
                        text = text[:2000] + "…（截斷）"
                    self._append_evolution_log(f"結果：{text}")
                self.evolution_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "evolution_progress", None), False)
                self.refresh_database()
                self.refresh_status()
            elif kind == "deck_import_done":
                self.import_result_box.setPlainText(
                    format_deck_import_result(payload))
                self._set_deck_import_buttons_enabled(True)
                if payload.get("ok"):
                    self.refresh_database()
                    self.refresh_summary()
            elif kind == "training_import_done":
                self.training_result_box.setPlainText(
                    format_training_deck_result(payload))
                self._set_training_import_buttons_enabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                if payload.get("ok"):
                    self._last_training_deck = {
                        "name": payload.get("name"),
                        "path": payload.get("path"),
                        "text": "\n".join(
                            payload.get("deck_ids") or [])}
                    self.refresh_database()
                    self.refresh_summary()
            elif kind == "targeted_log":
                self.training_result_box.append(payload)
            elif kind == "targeted_progress":
                stats = (payload or {}).get("targeted_stats") or {}
                wr = stats.get("winrate")
                wr_text = ("n/a" if wr is None
                           else f"{wr * 100:.1f}%")
                self.training_result_box.append(
                    f"針對性訓練進度 {payload.get('episode')}/"
                    f"{payload.get('episodes')} episodes，"
                    f"訓練中主方勝率 {wr_text}")
            elif kind == "targeted_done":
                self.training_result_box.setPlainText(
                    format_targeted_result(payload))
                self.targeted_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                if payload.get("ok"):
                    self.refresh_database()
                    self.refresh_status()
                    self.refresh_summary()
            elif kind == "eval_log":
                self.training_result_box.append(payload)
            elif kind == "eval_done":
                self.training_result_box.setPlainText(
                    format_evaluation_result(payload))
                self.training_eval_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)


def run_control_panel(argv=None, base_dir=None, deck_manager=None) -> int:
    """開啟操作 UI 並跑 Qt 主迴圈；回傳 exit code（main --mode ui）。"""
    if not _QT_AVAILABLE:
        print(f"[UI] PyQt6 未安裝，無法開啟操作面板：{_QT_ERROR}")
        print("[UI] 請先執行 pip install -r requirements.txt")
        return 1
    app = QApplication.instance() or QApplication(
        list(argv) if argv is not None else sys.argv)
    window = ControlPanel(base_dir=base_dir, deck_manager=deck_manager)
    window.show()
    return app.exec()


# main.py 接線別名
launch_control_panel = run_control_panel
main = run_control_panel

if __name__ == "__main__":
    raise SystemExit(run_control_panel())
