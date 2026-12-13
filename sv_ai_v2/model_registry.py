# -*- coding: utf-8 -*-
"""Step118：模型參數時間備份與可選清單。

備份：data/model_backups/sv_eval_model_v2_YYYYMMDD_HHMMSS.pt
（同秒重複加 _2、_3，不覆寫）。清單含現役權重、上述備份，
與舊慣例 data/sv_eval_model_v2.bak-*.pt，供打牌助手選擇。
無任何權重時明示尚無，不捏造。
"""
import glob
import os
import shutil
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CURRENT_REL = os.path.join("data", "sv_eval_model_v2.pt")
BACKUP_DIR_REL = os.path.join("data", "model_backups")


def _base(base_dir=None):
    return os.path.abspath(base_dir) if base_dir else _CONFIG_BASE_DIR


def current_weights_path(base_dir=None):
    return os.path.join(_base(base_dir), CURRENT_REL)


def backup_dir(base_dir=None):
    return os.path.join(_base(base_dir), BACKUP_DIR_REL)


def backup_current_model(base_dir=None, now=None):
    """複製現役權重為時間命名備份；無現役回 None。

    複製失敗 raise（呼叫端據此中止破壞性操作）。
    """
    src = current_weights_path(base_dir)
    if not (os.path.isfile(src) and os.path.getsize(src) > 0):
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S",
                          time.localtime(now) if now else None)
    os.makedirs(backup_dir(base_dir), exist_ok=True)
    dst = os.path.join(backup_dir(base_dir),
                       f"sv_eval_model_v2_{stamp}.pt")
    seq = 2
    while os.path.exists(dst):
        dst = os.path.join(backup_dir(base_dir),
                           f"sv_eval_model_v2_{stamp}_{seq}.pt")
        seq += 1
    shutil.copy2(src, dst)
    return dst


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
