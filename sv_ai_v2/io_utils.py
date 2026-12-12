"""Step 36：共用 JSON IO（原子寫入 + 備份回退）。

盤點發現 cards/meta/設定等 JSON 寫入分散各模組且多為直接
覆寫：寫入中斷（斷電/程序被殺/磁碟滿）會留下半截檔案，
下次啟動整份資料不可用。本模組統一：

- atomic_write_json：寫同目錄 temp → flush+fsync → os.replace
  原子換上；backup=True 時換上前把既有檔複製為 <path>.bak
  （既有檔不存在則略過）。失敗時清理 temp 並拋出原例外，
  既有檔保持不變（不假成功）。
- read_json_with_backup：讀主檔；主檔損壞/缺失時嘗試 .bak，
  回傳 (data, source) source 為 "main"/"backup"；兩者皆失敗
  拋出主檔的例外，讓呼叫端決定降級方式。
"""
import json
import os
import shutil
import tempfile


def atomic_write_json(path, data, backup=False, indent=2) -> str:
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory,
                               prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if backup and os.path.exists(path):
            shutil.copyfile(path, path + ".bak")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def read_json_with_backup(path):
    """回傳 (data, "main"|"backup")；皆失敗拋主檔例外。"""
    path = os.fspath(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), "main"
    except (OSError, ValueError) as main_err:
        try:
            with open(path + ".bak", "r", encoding="utf-8") as f:
                return json.load(f), "backup"
        except (OSError, ValueError):
            raise main_err


# ------------------------------------------------------------------
# Step62 保留上限/輪替清理：訓練不無限產生歷史資料
#
# 盤點 data/ 寫入：權重/checkpoint/狀態/設定/牌組皆為
# 覆寫更新（只更新參數與牌組資訊，本來有界）；會無限
# 累積的是 append 型 log/jsonl、封存 .bak-時間戳、演進
# evolved_*.txt。以下工具給這些寫入點加上限：append 超
# 過大小自動輪替保留最近紀錄、封存/演進檔只留最新 N 份。
# ------------------------------------------------------------------
import glob as _glob

ARCHIVE_KEEP = 3  # .bak-時間戳封存保留份數


def append_text_capped(path, text, max_lines=1000,
                       max_bytes=2_000_000) -> str:
    """append 文字並輪替：檔案超過 max_bytes 時保留最近紀錄。

    輪替保留 max_lines 的 80%（避免每次 append 都重寫），
    且總大小壓回 max_bytes 內（單行過長時再逐行丟最舊，
    至少保留最後一行）。重寫走同目錄 temp + os.replace
    原子換上，失敗拋 OSError 由呼叫端決定降級（與原本
    append 失敗語意一致），不假成功。
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)
    try:
        size = os.path.getsize(path)
    except OSError:
        return path
    if max_bytes and size <= int(max_bytes):
        return path
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    keep = max(1, int(int(max_lines) * 0.8)) if max_lines else len(lines)
    lines = lines[-keep:]
    if max_bytes:
        total = sum(len(line.encode("utf-8")) for line in lines)
        while len(lines) > 1 and total > int(max_bytes):
            total -= len(lines.pop(0).encode("utf-8"))
    fd, tmp = tempfile.mkstemp(dir=directory,
                               prefix=".tmp-", suffix=".log")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def prune_old_files(paths, keep, protect=None) -> list:
    """只保留最新 keep 個檔案（mtime 新到舊），其餘刪除。

    protect 路徑永遠保留（剛寫入的檔案，mtime 解析度
    相同時不被誤刪）並計入 keep 名額。刪除失敗略過該檔
    不中斷主流程。回傳實際刪除的路徑清單。
    """
    keep = max(0, int(keep))
    protect = os.path.abspath(protect) if protect else None
    candidates = []
    for path in paths or []:
        try:
            candidates.append((os.path.getmtime(path), str(path)))
        except OSError:
            continue
    candidates.sort(key=lambda item: (item[0], item[1]),
                    reverse=True)
    kept, removed = 0, []
    for _mtime, path in candidates:
        is_protected = (protect is not None
                        and os.path.abspath(path) == protect)
        if is_protected or kept < keep:
            kept += 1
            continue
        try:
            os.unlink(path)
            removed.append(path)
        except OSError:
            pass
    return removed


def prune_archives(path, keep=ARCHIVE_KEEP) -> list:
    """清理 <path>.bak-* 封存，只留最新 keep 份。"""
    pattern = _glob.escape(os.fspath(path)) + ".bak-*"
    return prune_old_files(_glob.glob(pattern), keep)


def prune_pattern(directory, pattern, keep, protect=None) -> list:
    """清理目錄下符合 pattern 的檔案，只留最新 keep 份。"""
    paths = _glob.glob(os.path.join(os.fspath(directory), pattern))
    return prune_old_files(paths, keep, protect=protect)
