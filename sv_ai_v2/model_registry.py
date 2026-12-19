# -*- coding: utf-8 -*-
"""Step118：模型參數時間備份與可選清單。

備份：data/model_backups/sv_eval_model_v2_YYYYMMDD_HHMMSS.pt
（同秒重複加 _2、_3，不覆寫）。清單含現役權重、上述備份，
與舊慣例 data/sv_eval_model_v2.bak-*.pt，供打牌助手選擇。
無任何權重時明示尚無，不捏造。
"""
import glob
import json
import os
import re
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
    from config import data_rel as _data_rel
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    def _data_rel(*parts):
        return os.path.join("data", *parts)

from io_utils import copy_file_unique

CURRENT_REL = _data_rel("sv_eval_model_v2.pt")
BACKUP_DIR_REL = _data_rel("model_backups")
SANDBOX_SELECTED_REL = _data_rel("sandbox_selected_model.json")


def _base(base_dir=None):
    return os.path.abspath(base_dir) if base_dir else _CONFIG_BASE_DIR


def current_weights_path(base_dir=None):
    return os.path.join(_base(base_dir), CURRENT_REL)


def backup_dir(base_dir=None):
    return os.path.join(_base(base_dir), BACKUP_DIR_REL)


_ILLEGAL_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_custom_name(name):
    """Step127：自訂模型名清理；空回 None，非法 raise。

    去除 .pt 尾綴與前後空白/點；路徑分隔與 Windows 非法
    字元一律拒絕（不默默改名），長度上限 60。
    """
    if name is None:
        return None
    text = str(name).strip()
    if _ILLEGAL_NAME_RE.search(text) or text in (".", ".."):
        raise ValueError(
            "模型名稱不可含路徑或非法字元 < > : \" / \\ | ? *")
    if text.lower().endswith(".pt"):
        text = text[:-3].strip()
    text = text.strip(" .")
    if not text:
        return None
    if _ILLEGAL_NAME_RE.search(text) or text in (".", ".."):
        raise ValueError(
            "模型名稱不可含路徑或非法字元 < > : \" / \\ | ? *")
    text = text[:60].strip(" .") or None
    # 線CL255：Windows 保留裝置名不可作檔名（改名/備份共用）
    if text and text.split(".")[0].upper() in (
            {"CON", "PRN", "AUX", "NUL"}
            | {f"COM{i}" for i in range(1, 10)}
            | {f"LPT{i}" for i in range(1, 10)}):
        raise ValueError("模型名稱不可用 Windows 保留字")
    return text


def backup_model_file(src, base_dir=None, now=None,
                      custom_name=None):
    """複製任一權重檔為備份；自訂名加時間後綴防覆寫。"""
    if not src or not (os.path.isfile(src)
                       and os.path.getsize(src) > 0):
        return None
    custom = sanitize_custom_name(custom_name)
    created = time.time() if now is None else now
    stamp = time.strftime("%Y%m%d_%H%M%S",
                          time.localtime(created))
    prefix = custom or "sv_eval_model_v2"
    os.makedirs(backup_dir(base_dir), exist_ok=True)
    directory = backup_dir(base_dir)

    def candidate(seq):
        suffix = "" if seq == 1 else f"_{seq}"
        return os.path.join(
            directory, f"{prefix}_{stamp}{suffix}.pt")

    # 線CT255：唯一 tmp 複製 + 原子搶名落檔。同秒同名
    # 並發備份各自拿到序號名，不共用 tmp、不互相覆寫；
    # 中斷不留半份備份被清單當完整權重選用。
    dst = copy_file_unique(src, candidate)
    # 線CQ255：copy2 保留來源 mtime，新備份會被清單
    # 依 mtime 排到最舊、刪除確認時間也誤示來源時間；
    # 落檔後 mtime 改記備份建立時間（與檔名時間戳一致，
    # CL 改名後無時間戳時排序/顯示改依此 mtime）。
    try:
        os.utime(dst, (created, created))
    except OSError:
        pass
    return dst


def backup_current_model(base_dir=None, now=None,
                         custom_name=None):
    """複製現役權重為備份；無現役回 None。

    custom_name 給定時檔名為 名稱_YYYYMMDD_HHMMSS.pt，
    空名用自動時間命名。複製失敗 raise。
    """
    return backup_model_file(
        current_weights_path(base_dir), base_dir=base_dir,
        now=now, custom_name=custom_name)


def save_sandbox_selected_model(path, base_dir=None):
    """Step127：持久化沙盒選定訓練模型（相對路徑優先）。"""
    base = _base(base_dir)
    target = os.path.abspath(path) if path else \
        current_weights_path(base)
    try:
        rel = os.path.relpath(target, base)
        stored = rel if not rel.startswith("..") else target
    except Exception:
        stored = target
    dst = os.path.join(base, SANDBOX_SELECTED_REL)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"weights_path": stored}, f, ensure_ascii=False)
    os.replace(tmp, dst)
    return target


def load_sandbox_selected_model(base_dir=None):
    """讀沙盒選定模型；未設定/檔案不存在回現役路徑。"""
    base = _base(base_dir)
    try:
        with open(os.path.join(base, SANDBOX_SELECTED_REL),
                  encoding="utf-8-sig") as f:
            stored = json.load(f).get("weights_path")
    except Exception:
        stored = None
    if stored:
        path = stored if os.path.isabs(stored) else \
            os.path.join(base, stored)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return os.path.abspath(path)
    return current_weights_path(base)


def prepare_sandbox_training_weights(path=None, base_dir=None,
                                     now=None):
    """回訓練要寫回的選定權重路徑，不自動複製備份。

    Step318（Nai 定版）：原每次啟動訓練前自動複製一份
    「訓練前」備份會一直累積；改為關閉 UI 前才確認是否
    備份。pre_backup 保留欄位相容舊呼叫端，恆 None。
    """
    target = os.path.abspath(path) if path else \
        load_sandbox_selected_model(base_dir)
    return {"weights_path": target, "pre_backup": None}


# 線CQ255：備份檔名內嵌時間戳（自訂/自動 _YYYYMMDD_HHMMSS[_序]、
# 舊慣例 .bak-YYYYMMDD-HHMMSS[-序]）。舊備份 mtime 是 copy2
# 保留的來源時間、不可靠，排序以檔名時間戳為準。
_NAME_STAMP_RE = re.compile(
    r"(?:_|\.bak-)(\d{8})[_-](\d{6})(?:[_-](\d+))?"
    r"(?:\.pt)?$")


def _name_stamp(path):
    """回 (epoch, seq) 或 None；日期非法回 None 改用 mtime。"""
    m = _NAME_STAMP_RE.search(os.path.basename(path))
    if not m:
        return None
    try:
        epoch = time.mktime(time.strptime(
            m.group(1) + m.group(2), "%Y%m%d%H%M%S"))
    except (ValueError, OverflowError, OSError):
        return None
    return epoch, int(m.group(3) or 1)


def _format_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1048576:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / 1048576:.1f} MB"


def _option(path, is_current, st):
    stamp = None if is_current else _name_stamp(path)
    shown = stamp[0] if stamp else st.st_mtime
    when = time.strftime("%Y-%m-%d %H:%M",
                         time.localtime(shown))
    size = _format_size(st.st_size)
    if is_current:
        label = f"現役模型（sv_eval_model_v2.pt · {when} · {size}）"
    else:
        label = (f"備份 {os.path.basename(path)}"
                 f"（{when} · {size}）")
    return {"label": label, "path": path,
            "is_current": is_current,
            "size_bytes": st.st_size,
            "size_mb": round(st.st_size / 1048576, 2),
            "mtime": time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(st.st_mtime)),
            "_sort_time": shown,
            "_sort_seq": stamp[1] if stamp else 1}


def list_model_options(base_dir=None):
    """[{label,path,is_current,size_bytes,size_mb,mtime}]。

    現役在前，備份新到舊：以檔名內嵌時間戳排序（舊備份
    mtime 為來源時間不可靠），無時間戳者用 mtime；同秒
    序號大者在前，再以檔名定序（不依 glob 順序）。
    label 附日期與大小供下拉清單辨識。檔案於列舉中被刪
    （stat 失敗）跳過不崩；symlink 指向現役/已列備份去重。
    """
    base = _base(base_dir)
    options = []
    cur = current_weights_path(base)
    seen = {os.path.normcase(os.path.realpath(cur))}
    try:
        st = os.stat(cur)
    except OSError:
        st = None
    if st is not None and os.path.isfile(cur) and st.st_size > 0:
        options.append(_option(cur, True, st))
    patterns = [os.path.join(backup_dir(base), "*.pt"),
                os.path.join(base, _data_rel(
                    "sv_eval_model_v2.bak-*.pt")),
                os.path.join(base, _data_rel(
                    "sv_eval_model_v2.pt.bak-*"))]
    backups = []
    for pat in patterns:
        for path in glob.glob(pat):
            key = os.path.normcase(os.path.realpath(path))
            if key in seen:
                continue
            try:
                st = os.stat(path)
            except OSError:
                continue
            if not os.path.isfile(path) or st.st_size <= 0:
                continue
            seen.add(key)
            backups.append(_option(path, False, st))
    backups.sort(key=lambda o: os.path.basename(
        o["path"]).casefold())
    backups.sort(key=lambda o: (o["_sort_time"],
                                o["_sort_seq"]),
                 reverse=True)
    options.extend(backups)
    for opt in options:
        del opt["_sort_time"], opt["_sort_seq"]
    return options


def format_model_options(options):
    if not options:
        return "尚無模型參數（現役與備份皆無）"
    return "\n".join(o["label"] for o in options)


# 線EU255：舊慣例備份（data/ 直屬，清單 list_model_options
# 本就列出）：sv_eval_model_v2.bak-<時間>.pt 與
# sv_eval_model_v2.pt.bak-<時間>。僅此精確 pattern 放行，
# data/ 其他檔案（含現役）仍不可刪/改名。
_LEGACY_BACKUP_RE = re.compile(
    r"^sv_eval_model_v2(?:\.bak-.+\.pt|\.pt\.bak-.+)$",
    re.IGNORECASE)


def is_deletable_backup(path, base_dir=None):
    """Step121/CL255/EU255：備份模型可刪/改名。

    資格：data/model_backups/ 直屬 .pt（含 .bak-時間戳.pt），
    或舊慣例 data/ 直屬 sv_eval_model_v2.bak-*.pt /
    sv_eval_model_v2.pt.bak-*（EU255：Nai 實機兩檔此類，
    原清單列出卻全灰刪不了）。現役、路徑穿越（realpath 後
    目錄不符）、symlink、data/ 其他檔案一律拒絕。
    """
    if not path or os.path.islink(path):
        return False
    try:
        root = os.path.realpath(backup_dir(base_dir))
        data_root = os.path.realpath(
            os.path.join(_base(base_dir), _data_rel()))
        target = os.path.realpath(path)
    except Exception:
        return False
    name = os.path.basename(target)
    parent = os.path.dirname(target)
    if parent == root:
        return (name.lower().endswith(".pt")
                and bool(name[:-3].strip(" .")))
    if parent == data_root:
        return bool(_LEGACY_BACKUP_RE.match(name))
    return False


def describe_model_file(path):
    st = os.stat(path)
    return {"name": os.path.basename(path), "path": path,
            "size_bytes": st.st_size,
            "size_mb": round(st.st_size / 1048576, 2),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                                   time.localtime(st.st_mtime))}


def delete_model_backup(path, base_dir=None, protected_paths=()):
    """刪除舊備份；現役/受保護/穿越一律拒絕，回 {ok,...}。"""
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "檔案不存在或未選取"}
    target = os.path.realpath(path)
    protected = {os.path.realpath(current_weights_path(base_dir))}
    protected.update(os.path.realpath(x) for x in protected_paths if x)
    if target in protected:
        return {"ok": False, "error": "不可刪除現役或使用中的模型"}
    if not is_deletable_backup(path, base_dir):
        return {"ok": False,
                "error": "只能刪除備份模型（model_backups/ 或舊 .bak 備份）"}
    info = describe_model_file(path)
    try:
        os.remove(target)
    except OSError as e:
        return {"ok": False, "error": f"刪除失敗：{e}", **info}
    return {"ok": True, **info}


def rename_model_backup(path, new_name, base_dir=None,
                        protected_paths=()):
    """線CL255：原地改名備份模型（下拉清單「改名」）。

    data/model_backups/ 直屬 .pt 與舊慣例 data/*.bak-*.pt
    可改（EU255，舊備份改名同時移入 model_backups/，清單
    才續列；現役/穿越/symlink 拒絕）；名稱經 sanitize_custom_name 清洗
    （非法字元/保留字拒絕明示、不默默改名），保留 .pt；
    重名（含大小寫不分）拒絕明示不加序號；改名的是沙盒
    選定模型時同步更新 selected 記錄指向新路徑。
    回 {ok, path, name, old_name} 或 {ok:False, error}。
    """
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "檔案不存在或未選取"}
    target = os.path.realpath(path)
    protected = {os.path.realpath(current_weights_path(base_dir))}
    protected.update(os.path.realpath(x) for x in protected_paths if x)
    if target in protected:
        return {"ok": False, "error": "不可改名現役或使用中的模型"}
    if not is_deletable_backup(path, base_dir):
        return {"ok": False,
                "error": "只能改名備份模型（model_backups/ 或舊 .bak 備份）"}
    try:
        clean = sanitize_custom_name(new_name)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    if not clean:
        return {"ok": False, "error": "模型名稱不可空白"}
    os.makedirs(backup_dir(base_dir), exist_ok=True)
    dst = os.path.join(backup_dir(base_dir), clean + ".pt")
    old_name = os.path.basename(target)
    if os.path.realpath(dst) == target:
        return {"ok": True, "path": target, "name": old_name,
                "old_name": old_name, "unchanged": True}
    # 重名檢查大小寫不分（Windows 檔案系統語意）
    try:
        existing = {n.lower() for n in
                    os.listdir(backup_dir(base_dir))}
    except OSError:
        existing = set()
    case_only = (clean + ".pt").lower() == old_name.lower()
    if not case_only and ((clean + ".pt").lower() in existing
                          or os.path.exists(dst)):
        return {"ok": False,
                "error": f"已有同名模型 {clean}.pt，請換一個名稱"}
    # 沙盒選定原始記錄（改名後舊路徑不存在，load 會回退
    # 現役比對不到，必須改名前先讀）
    selected_raw = None
    try:
        with open(os.path.join(_base(base_dir),
                               SANDBOX_SELECTED_REL),
                  encoding="utf-8") as f:
            stored = json.load(f).get("weights_path")
        if stored:
            selected_raw = stored if os.path.isabs(stored) else \
                os.path.join(_base(base_dir), stored)
    except Exception:
        selected_raw = None
    try:
        if case_only:
            # 僅大小寫變更：經暫名中轉（Windows 直接改可能無效）
            tmp = dst + ".rename-tmp"
            os.rename(target, tmp)
            os.rename(tmp, dst)
        else:
            os.rename(target, dst)
    except OSError as e:
        return {"ok": False, "error": f"改名失敗：{e}"}
    # 線CQ255/CL255 相容：改名後檔名無時間戳，清單排序/
    # 顯示改依 mtime；舊備份 mtime 是 copy2 保留的來源
    # 時間不可靠，故把原檔名時間戳寫回 mtime，改名前後
    # 排序位置與顯示日期不跳動（無時間戳者保留原 mtime，
    # 新備份 mtime 本就是備份建立時間）。
    stamp = _name_stamp(target)
    if stamp:
        try:
            os.utime(dst, (stamp[0], stamp[0]))
        except OSError:
            pass
    if selected_raw and \
            os.path.realpath(selected_raw) == target:
        try:
            save_sandbox_selected_model(dst, base_dir)
        except Exception:
            pass
    return {"ok": True, "path": dst, "name": clean + ".pt",
            "old_name": old_name}


def build_model_rows(options, base_dir=None, protected_paths=()):
    """線CL255：下拉清單列資料（純函式，Qt stub 可測）。

    options=list_model_options 輸出；protected_paths=運行中
    權重（沙盒選定/助手使用中）。每列附 can_rename/
    can_delete 與不可操作原因（按鈕 tooltip/明示用）。
    """
    protected = {os.path.realpath(x) for x in protected_paths if x}
    rows = []
    for opt in options or []:
        if not isinstance(opt, dict) or not opt.get("path"):
            continue
        path = opt["path"]
        is_current = bool(opt.get("is_current"))
        in_use = os.path.realpath(path) in protected
        eligible = is_deletable_backup(path, base_dir)
        can = bool(eligible and not is_current and not in_use)
        if is_current:
            reason = "現役模型不可改名/刪除"
        elif in_use:
            reason = "使用中（運行中）不可改名/刪除"
        elif not eligible:
            reason = "僅備份模型可改名/刪除（現役除外）"
        else:
            reason = ""
        rows.append({
            "label": opt.get("label") or os.path.basename(path),
            "path": path,
            "is_current": is_current,
            "can_rename": can,
            "can_delete": can,
            "reason": reason,
        })
    return rows


# Step343：批量刪除備份（Nai 要求）。清單/勾選/彙總/刪除
# 全抽純函式，UI 對話框只負責顯示與收集勾選；保護沿用
# delete_model_backup（現役/protected/穿越逐檔把關）。
def format_size_bytes(size_bytes):
    return _format_size(max(0, int(size_bytes or 0)))


def list_backup_entries(base_dir=None, protected_paths=(),
                        protected_reasons=None):
    """data/model_backups/ 直屬 .pt 備份清單（新到舊）。

    每筆 {name,path,size_bytes,size_label,mtime,label,
    in_use,can_delete,reason}。protected_paths=目前選定/
    訓練中權重，命中者 in_use=True、can_delete=False。
    Step350：protected_reasons={path: 原因} 另標評估快照
    錨/下拉選定者（同樣不可勾選/刪除，reason 明示原因，
    防 006 錨被批量刪除重演）。空目錄/無備份回 []（UI
    明示尚無備份，不捏造）。範圍只含 model_backups/，
    舊慣例 data/*.bak-* 與 data_arm_b 備份不在範圍。
    """
    reasons = {os.path.realpath(k): str(v)
               for k, v in (protected_reasons or {}).items()
               if k and v}
    protected = {os.path.realpath(x)
                 for x in protected_paths if x}
    protected.update(reasons)
    root = os.path.realpath(backup_dir(base_dir))
    entries = []
    for opt in list_model_options(base_dir):
        if opt.get("is_current"):
            continue
        path = opt["path"]
        if os.path.dirname(os.path.realpath(path)) != root:
            continue
        in_use = os.path.realpath(path) in protected
        entries.append({
            "name": os.path.basename(path),
            "path": path,
            "size_bytes": opt["size_bytes"],
            "size_label": _format_size(opt["size_bytes"]),
            "mtime": opt["mtime"],
            "label": opt["label"],
            "in_use": in_use,
            "can_delete": not in_use,
            "reason": (reasons.get(os.path.realpath(path))
                       or ("使用中" if in_use else "")),
        })
    return entries


def select_batch_delete_paths(entries, mode, keep_latest=5):
    """快捷勾選：回應勾選的 path 集合（僅 can_delete 者）。

    mode: "all" 全選可刪、"none" 全不選、
    "keep_latest" 保留清單前 keep_latest 份（新到舊，
    使用中者也佔保留名額）、勾選其餘可刪者。
    未知 mode 回空集合（不誤刪）。
    """
    rows = [e for e in (entries or []) if isinstance(e, dict)]
    if mode == "all":
        return {e["path"] for e in rows if e.get("can_delete")}
    if mode == "keep_latest":
        try:
            keep = max(0, int(keep_latest))
        except (TypeError, ValueError):
            keep = 5
        return {e["path"] for e in rows[keep:]
                if e.get("can_delete")}
    return set()


def summarize_batch_delete(entries, selected_paths):
    """已勾選彙總 {count,total_bytes,size_label,names}。

    只計 entries 內且 can_delete 的勾選（使用中/清單外
    路徑不計入，防 UI 狀態與實際刪除不一致）。
    """
    selected = {os.path.realpath(p)
                for p in (selected_paths or []) if p}
    picked = [e for e in (entries or [])
              if isinstance(e, dict) and e.get("can_delete")
              and os.path.realpath(e["path"]) in selected]
    total = sum(int(e.get("size_bytes") or 0) for e in picked)
    return {"count": len(picked), "total_bytes": total,
            "size_label": _format_size(total),
            "names": [e["name"] for e in picked]}


def delete_model_backups_batch(paths, base_dir=None,
                               protected_paths=()):
    """逐檔刪除備份，回 {deleted,failed,freed_bytes}。

    每檔走 delete_model_backup 既有保護；重複路徑只刪
    一次；失敗逐筆記錄 {name,path,error} 不假成功，
    其餘照常繼續刪。
    """
    deleted, failed, seen = [], [], set()
    freed = 0
    for path in paths or []:
        if not path:
            continue
        key = os.path.realpath(path)
        if key in seen:
            continue
        seen.add(key)
        result = delete_model_backup(
            path, base_dir, protected_paths=protected_paths)
        if result.get("ok"):
            deleted.append(result)
            freed += int(result.get("size_bytes") or 0)
        else:
            failed.append({
                "name": result.get(
                    "name", os.path.basename(str(path))),
                "path": path,
                "error": result.get("error", "刪除失敗")})
    return {"deleted": deleted, "failed": failed,
            "freed_bytes": freed,
            "freed_label": _format_size(freed)}
