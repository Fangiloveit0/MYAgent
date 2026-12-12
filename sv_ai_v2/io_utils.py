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
