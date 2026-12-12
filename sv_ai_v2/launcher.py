"""Step 29C：啟動工作目錄校正。

背景：從錯誤目錄執行（例如在 C:\\WINDOWS\\system32 下打
python C:\\...\\sv_ai_v2\\main.py --mode live）時，本地模組
import 不受影響（sys.path[0] 是腳本目錄），但 data/、
examples/、meta_decks/ 等相對路徑以 cwd 為準，會讀錯位置、
把產物寫到錯誤目錄，甚至因權限失敗。故 main.py 在 import
本地模組前先呼叫 ensure_workdir()，cwd 不是程式目錄就自動
chdir 過去並印提示，所有 --mode 一致適用。

本模組只用標準函式庫，邏輯拆成純函式（program_dir /
plan_chdir / resolve_user_path）與薄封裝（ensure_workdir，
chdir/isdir/print 皆可注入），方便單元測試。
"""
import os
import sys


def program_dir(frozen=None, executable=None, file=None):
    """程式目錄：一般執行為腳本所在目錄，frozen 時為 exe 目錄。

    與 config.base_dir() 同規則；此處獨立實作是因為校正必須在
    import 本地模組（含 config）之前完成，不能反過來依賴它們。
    file 預設本檔案（與 main.py 同目錄），呼叫端也可傳 main 的
    __file__ 明確指定。
    """
    if frozen is None:
        frozen = getattr(sys, "frozen", False)
    if frozen:
        exe = executable if executable is not None else sys.executable
        return os.path.dirname(os.path.abspath(exe))
    path = file if file is not None else __file__
    return os.path.dirname(os.path.abspath(path))


def _norm(path):
    """正規化後比較：消尾斜線與 . 元件，Windows 另折大小寫。"""
    return os.path.normcase(os.path.abspath(path))


def plan_chdir(cwd, target, cwd_has_data):
    """純函式：決定是否需要 chdir，回 (need, reason)。

    cwd 已是程式目錄就不動。否則一律切換：即使 cwd 剛好也有
    data/，那也可能是別的專案的 data，相對路徑必須以程式
    目錄為準才不會讀寫錯位置；cwd_has_data 只影響提示措辭。
    """
    if _norm(cwd) == _norm(target):
        return False, "已在程式目錄"
    if not cwd_has_data:
        return True, "目前工作目錄找不到 data/，相對路徑將失效"
    return True, "目前工作目錄不是程式目錄，相對路徑以程式目錄為準"


def ensure_workdir(target=None, cwd=None, chdir=os.chdir,
                   isdir=os.path.isdir, print_fn=print):
    """必要時 chdir 到程式目錄並印中文提示，回結果 dict。

    回傳 {"changed", "from", "to", "reason", "error"}；chdir
    失敗（目錄被刪/無權限）不丟例外，印修復提示後回
    changed=False 與 error，讓呼叫端自行決定是否繼續。
    """
    if target is None:
        target = program_dir()
    if cwd is None:
        cwd = os.getcwd()
    need, reason = plan_chdir(
        cwd, target, isdir(os.path.join(cwd, "data")))
    info = {"changed": False, "from": cwd, "to": target,
            "reason": reason, "error": None}
    if not need:
        return info
    try:
        chdir(target)
    except OSError as e:
        info["error"] = str(e)
        print_fn(f"[啟動] 無法切換工作目錄到 {target}：{e}")
        print_fn("[啟動] 請先 cd 到 sv_ai_v2 目錄再執行，"
                 "或雙擊 start_live.bat。")
        return info
    info["changed"] = True
    print_fn(f"[啟動] {reason}，已自動切換工作目錄："
             f"{cwd} -> {target}")
    return info


def resolve_user_path(path, original_cwd, exists=os.path.exists):
    """解析使用者給的相對路徑（如 import-deck --file）。

    chdir 後相對路徑改以程式目錄為準，但使用者是在原 cwd 下
    打的路徑：原 cwd 下找得到就用那個（尊重輸入當下的語意）；
    找不到才回原字串，讓它以程式目錄解析（例如從別處打
    --file examples\\nai_deck.txt）。絕對路徑原樣回傳。
    Step31 #5：僅供已存在之輸入檔案；輸出路徑勿用（尚不
    存在時會落到程式目錄，而非使用者原 cwd）。
    """
    if not path or os.path.isabs(path):
        return path
    candidate = os.path.join(original_cwd, path)
    if exists(candidate):
        return candidate
    return path
