"""Step50：自動更新（免手打 cd + git pull）。

三個入口共用本模組邏輯：
  1. UI 啟動時背景檢查（git fetch 後比對 HEAD 與 origin/main），
     頂部顯示「已是最新版 / 有新版（落後 N 個 commit）」。
  2. UI 一鍵更新按鈕：git pull --ff-only，成功且有變更時提示重啟。
  3. start_ui.bat / start_live.bat 啟動前自動 pull（bat 內直接
     呼叫 git，失敗只警告不阻擋啟動；SV_AI_NO_AUTO_UPDATE=1 可停用）。

安全原則：
  - 只做 fast-forward pull，不 merge、不 rebase、不 reset、不 stash，
    不覆寫使用者本機修改；工作區有未提交變更時拒絕更新並明示。
  - 不在 main 分支時拒絕更新（避免把 main 拉進開發分支），明示目前分支。
  - 找不到 git / 不是 git repo（例如打包 exe）時明示無法自動更新，
    不假裝已是最新版。
  - 所有 git 呼叫可注入 runner，方便單元測試不碰真實 repo。
"""
import os
import subprocess

DEFAULT_BRANCH = "main"
DEFAULT_REMOTE = "origin"
ENV_DISABLE = "SV_AI_NO_AUTO_UPDATE"
GIT_TIMEOUT_SEC = 60


def find_repo_root(start_dir, exists=os.path.exists):
    """由 start_dir 往上找含 .git 的目錄（repo 根目錄）。

    sv_ai_v2/ 在 repo 根目錄下一層，故 UI 的 base_dir 往上找得到。
    .git 可能是目錄（一般 clone）或檔案（worktree/submodule）。
    找不到回 None。
    """
    if not start_dir:
        return None
    current = os.path.abspath(start_dir)
    while True:
        if exists(os.path.join(current, ".git")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def _default_runner(args, cwd, timeout):
    """預設 git 執行器：回 (returncode, stdout, stderr)。"""
    proc = subprocess.run(
        args, cwd=cwd, timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace")
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _run_git(runner, repo_root, *git_args, timeout=GIT_TIMEOUT_SEC):
    """跑一條 git 指令；runner 例外（git 不存在/逾時）轉成失敗結果。"""
    try:
        code, out, err = runner(["git", *git_args], repo_root, timeout)
    except FileNotFoundError:
        return 127, "", "git not found"
    except subprocess.TimeoutExpired:
        return 124, "", "git timeout"
    except Exception as exc:  # 其他執行錯誤一律明示，不往上丟
        return 1, "", str(exc)
    return code, (out or "").strip(), (err or "").strip()


def parse_ahead_behind(text):
    """解析 `git rev-list --left-right --count HEAD...origin/main`
    輸出（純函式）：回 (ahead, behind)；格式不符回 (None, None)。"""
    parts = (text or "").split()
    if len(parts) != 2:
        return None, None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None, None


def check_for_updates(base_dir=None, runner=None, fetch=True,
                      branch=DEFAULT_BRANCH, remote=DEFAULT_REMOTE,
                      env=None):
    """檢查是否有新版（git fetch 後比對，不改動工作區）。

    回 dict：ok / status（up_to_date|update_available|ahead|
    diverged|unavailable|error|disabled）/ behind / ahead / branch /
    dirty / repo_root / message（繁中，可直接顯示）。
    """
    runner = runner or _default_runner
    env = os.environ if env is None else env
    result = {"ok": False, "status": "error", "behind": None,
              "ahead": None, "branch": None, "dirty": None,
              "repo_root": None, "message": ""}
    if str(env.get(ENV_DISABLE, "")).strip() in ("1", "true", "yes"):
        result.update(status="disabled",
                      message="自動更新已停用（SV_AI_NO_AUTO_UPDATE=1）")
        return result
    start = base_dir or os.path.dirname(os.path.abspath(__file__))
    repo_root = find_repo_root(start)
    if repo_root is None:
        result.update(status="unavailable",
                      message="找不到 git 儲存庫，無法自動更新"
                              "（打包版或手動複製的資料夾請重新下載）")
        return result
    result["repo_root"] = repo_root

    code, out, err = _run_git(runner, repo_root,
                              "rev-parse", "--is-inside-work-tree")
    if code != 0 or out != "true":
        detail = "找不到 git，請先安裝 Git" if code == 127 else (err or out)
        result.update(status="unavailable",
                      message=f"無法檢查更新：{detail}")
        return result

    code, current_branch, _ = _run_git(
        runner, repo_root, "branch", "--show-current")
    result["branch"] = current_branch or None

    code, porcelain, _ = _run_git(
        runner, repo_root, "status", "--porcelain")
    result["dirty"] = bool(porcelain) if code == 0 else None

    if fetch:
        code, _, err = _run_git(runner, repo_root,
                                "fetch", remote, branch, "--quiet")
        if code != 0:
            result.update(status="error",
                          message=f"檢查更新失敗（git fetch）："
                                  f"{err or '網路或遠端錯誤'}")
            return result

    code, counts, err = _run_git(
        runner, repo_root, "rev-list", "--left-right", "--count",
        f"HEAD...{remote}/{branch}")
    ahead, behind = parse_ahead_behind(counts) if code == 0 else (None, None)
    if behind is None:
        result.update(status="error",
                      message=f"檢查更新失敗：{err or counts or '無法比對版本'}")
        return result
    result.update(ok=True, ahead=ahead, behind=behind)
    if behind > 0 and ahead > 0:
        result.update(status="diverged",
                      message=f"本機與遠端已分岔（領先 {ahead}、"
                              f"落後 {behind} 個 commit），"
                              "無法自動更新，請截圖回報")
    elif behind > 0:
        result.update(status="update_available",
                      message=f"有新版可用：落後 {behind} 個 commit，"
                              "按「一鍵更新」即可更新")
    elif ahead > 0:
        result.update(status="ahead",
                      message=f"已是最新版（本機領先遠端 {ahead} 個 commit）")
    else:
        result.update(status="up_to_date", message="已是最新版")
    if result["dirty"]:
        result["message"] += "；注意：本機有未提交變更，更新前請先處理"
    return result


def perform_update(base_dir=None, runner=None,
                   branch=DEFAULT_BRANCH, remote=DEFAULT_REMOTE, env=None):
    """一鍵更新：檢查通過後 git pull --ff-only。

    回 dict：ok / updated（是否真的拉到新版）/ restart_required /
    status / message。拒絕情境（非 main 分支、工作區髒、分岔、
    無 git）一律明示原因，不動工作區。
    """
    runner = runner or _default_runner
    check = check_for_updates(base_dir=base_dir, runner=runner,
                              branch=branch, remote=remote, env=env)
    result = {"ok": False, "updated": False, "restart_required": False,
              "status": check["status"], "behind": check["behind"],
              "message": check["message"]}
    if check["status"] in ("disabled", "unavailable", "error", "diverged"):
        return result
    if check["status"] in ("up_to_date", "ahead"):
        result.update(ok=True,
                      message=check["message"] + "，不需更新")
        return result
    # update_available：更新前防護
    if check["branch"] != branch:
        result.update(status="wrong_branch",
                      message=f"目前在 {check['branch'] or 'detached HEAD'} "
                              f"分支，不是 {branch}，不自動更新；"
                              f"請先切回 {branch} 或截圖回報")
        return result
    if check["dirty"]:
        result.update(status="dirty",
                      message="本機有未提交變更，為避免覆寫不自動更新；"
                              "請先提交/還原變更，或截圖回報")
        return result
    code, out, err = _run_git(runner, check["repo_root"],
                              "pull", "--ff-only", remote, branch)
    if code != 0:
        result.update(status="error",
                      message=f"更新失敗（git pull）：{err or out or '未知錯誤'}；"
                              "程式可繼續使用，請截圖回報")
        return result
    result.update(ok=True, updated=True, restart_required=True,
                  status="updated",
                  message=f"已更新到最新版（{check['behind']} 個 commit）。"
                          "請關閉並重新開啟操作面板，"
                          "新版才會生效")
    return result


def format_update_status(check):
    """更新狀態一行文字（純函式，UI 頂部顯示用）。"""
    if not check:
        return "更新狀態：尚未檢查"
    return f"更新狀態：{check.get('message') or '未知'}"
