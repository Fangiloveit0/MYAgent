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
import shutil
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CURRENT_REL = os.path.join("data", "sv_eval_model_v2.pt")
BACKUP_DIR_REL = os.path.join("data", "model_backups")
SANDBOX_SELECTED_REL = os.path.join(
    "data", "sandbox_selected_model.json")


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
    return text[:60].strip(" .") or None


def backup_model_file(src, base_dir=None, now=None,
                      custom_name=None):
    """複製任一權重檔為備份；自訂名加時間後綴防覆寫。"""
    if not src or not (os.path.isfile(src)
                       and os.path.getsize(src) > 0):
        return None
    custom = sanitize_custom_name(custom_name)
    stamp = time.strftime("%Y%m%d_%H%M%S",
                          time.localtime(now))
    prefix = custom or "sv_eval_model_v2"
    os.makedirs(backup_dir(base_dir), exist_ok=True)
    dst = os.path.join(backup_dir(base_dir),
                       f"{prefix}_{stamp}.pt")
    seq = 2
    while os.path.exists(dst):
        dst = os.path.join(backup_dir(base_dir),
                           f"{prefix}_{stamp}_{seq}.pt")
        seq += 1
    # 模型線H2：tmp 複製後原子改名，中斷不留半份備份
    # 被清單當完整權重選用。
    tmp = dst + ".tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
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
                  encoding="utf-8") as f:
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
    """選定備份檔訓練前先自動時間備份，防覆蓋原備份。

    回 {weights_path, pre_backup}；現役不另備（訓練本身
    有 .prev 備份）。備份失敗 raise，呼叫端中止訓練。
    """
    target = os.path.abspath(path) if path else \
        load_sandbox_selected_model(base_dir)
    pre = None
    if is_deletable_backup(target, base_dir):
        stem = os.path.basename(target)[:-3]
        stem = re.sub(r"_\d{8}_\d{6}(?:_\d+)?$", "", stem)
        pre = backup_model_file(
            target, base_dir=base_dir, now=now,
            custom_name=f"{stem}_訓練前")
    return {"weights_path": target, "pre_backup": pre}


def list_model_options(base_dir=None):
    """[{label,path,is_current}]：現役在前，備份新到舊。"""
    base = _base(base_dir)
    options = []
    cur = current_weights_path(base)
    if os.path.isfile(cur) and os.path.getsize(cur) > 0:
        options.append({"label": "現役模型（sv_eval_model_v2.pt）",
                        "path": cur, "is_current": True})
    patterns = [os.path.join(backup_dir(base), "*.pt"),
                os.path.join(base, "data",
                             "sv_eval_model_v2.bak-*.pt"),
                os.path.join(base, "data",
                             "sv_eval_model_v2.pt.bak-*")]
    seen = {os.path.abspath(cur)}
    backups = []
    for pat in patterns:
        for path in glob.glob(pat):
            ap = os.path.abspath(path)
            if ap in seen or not os.path.isfile(path) \
                    or os.path.getsize(path) <= 0:
                continue
            seen.add(ap)
            backups.append(path)
    backups.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for path in backups:
        options.append({"label": f"備份 {os.path.basename(path)}",
                        "path": path, "is_current": False})
    return options


def format_model_options(options):
    if not options:
        return "尚無模型參數（現役與備份皆無）"
    return "\n".join(o["label"] for o in options)


_BACKUP_NAME_RE = re.compile(
    r"^.+_\d{8}_\d{6}(?:_\d+)?\.pt$")


def is_deletable_backup(path, base_dir=None):
    """Step121：僅 data/model_backups/ 時間命名備份可刪。"""
    if not path:
        return False
    try:
        root = os.path.realpath(backup_dir(base_dir))
        target = os.path.realpath(path)
    except Exception:
        return False
    return (os.path.dirname(target) == root
            and bool(_BACKUP_NAME_RE.match(os.path.basename(target)))
            and not os.path.islink(path))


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
                "error": "只能刪除 data/model_backups/ 的備份（時間/自訂命名）"}
    info = describe_model_file(path)
    try:
        os.remove(target)
    except OSError as e:
        return {"ok": False, "error": f"刪除失敗：{e}", **info}
    return {"ok": True, **info}
