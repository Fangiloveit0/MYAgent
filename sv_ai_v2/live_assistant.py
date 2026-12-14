# -*- coding: utf-8 -*-
"""Step80：live 打牌助手（最終用途）程序管理與就緒檢查。

模型訓練的最終用途是實戰輔助：遊戲前景時 Alt+S 顯示 ISMCTS
建議、Alt+H 切換記牌器（main.py --mode live 的 overlay）。
本模組讓操作 UI 能一鍵開啟/停止該程序並顯示狀態，不必再
雙擊 start_live.bat 或手打指令：

- live_readiness()：純函式就緒檢查（權重/卡池/主流構築/
  校準/使用中牌組），缺項明示，不假裝就緒。
- LiveAssistantProcess：以子程序啟動 `main.py --mode live`
  （與 UI 分離，overlay 自有 Qt 主迴圈；停止時 terminate，
  逾時 kill）。popen 可注入供單測，不需真開遊戲。
"""
import math
import os
import subprocess
import sys
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = _CONFIG_BASE_DIR

# 就緒檢查項目：(key, 顯示名, 相對路徑, 是否必要, 缺失引導)
READINESS_ITEMS = (
    ("weights", "模型權重", os.path.join("data", "sv_eval_model_v2.pt"),
     True, "先跑 setup_all.bat 或針對性訓練產生權重"),
    ("cards", "卡牌資料庫", os.path.join("data", "cards.json"),
     True, "先跑 setup_all.bat 重爬最新 6 彈並編譯牌效"),
    ("meta", "主流構築資料庫",
     os.path.join("data", "meta_archetypes.json"),
     True, "先跑 setup_all.bat 的 build-meta"),
    ("calibration", "勝率校準", os.path.join("data", "calibration.json"),
     False, "未校準時勝率為未校準估計，可跑 calibrate"),
)

HOTKEY_HELP = (
    "Alt+S：分析目前局面並顯示建議步驟與預估勝率",
    "Alt+H：展開/收合記牌器側邊欄（剩餘牌庫/對手推斷）",
    "使用前：遊戲開 1920×1080 無邊框視窗，進入對局後保持遊戲前景",
)


def _base(base_dir=None) -> str:
    return os.path.abspath(base_dir) if base_dir else BASE_DIR


def live_readiness(base_dir=None, active_deck_name=None,
                   active_deck_count=None, weights_path=None) -> dict:
    """打牌助手就緒檢查（純函式，只讀檔案系統）。

    回傳 {ready, items:[{key,label,exists,required,path,hint}],
    missing_required:[label...], active_deck:{name,count,ok}}。
    使用中牌組未匯入不擋啟動（記牌器剩餘牌庫會不準），
    明示為警告；權重/卡池/主流缺失則 ready=False。
    """
    base = _base(base_dir)
    items = []
    missing = []
    for key, label, rel, required, hint in READINESS_ITEMS:
        path = weights_path if (key == "weights"
                                and weights_path) \
            else os.path.join(base, rel)
        try:
            exists = os.path.isfile(path) and os.path.getsize(path) > 0
        except OSError:
            exists = False
        items.append({"key": key, "label": label, "exists": exists,
                      "required": required, "path": path,
                      "hint": None if exists else hint})
        if required and not exists:
            missing.append(label)
    # 線F21：空白牌組名原視為已匯入；count 須為整數 40
    # （bool/非有限/非整數不算，40.0 正規化為 40）。
    _name = active_deck_name.strip() \
        if isinstance(active_deck_name, str) else active_deck_name
    _count = active_deck_count
    if isinstance(_count, float) and math.isfinite(_count) \
            and _count == int(_count):
        _count = int(_count)
    deck_ok = bool(_name) and (
        _count is None or (isinstance(_count, int)
                           and not isinstance(_count, bool)
                           and _count == 40))
    return {
        "ready": not missing,
        "items": items,
        "missing_required": missing,
        "active_deck": {"name": _name,
                        "count": _count, "ok": deck_ok},
    }


def format_live_readiness(readiness) -> str:
    """就緒檢查文字（純函式）：逐項 ✓/✗/△ + 缺失引導。"""
    lines = []
    for item in readiness.get("items") or []:
        if item["exists"]:
            mark = "✓"
        elif item["required"]:
            mark = "✗"
        else:
            mark = "△"
        line = f"{mark} {item['label']}"
        if item.get("hint"):
            line += f"（{item['hint']}）"
        lines.append(line)
    deck = readiness.get("active_deck") or {}
    if deck.get("ok"):
        count = deck.get("count")
        suffix = f"（{count} 張）" if count else ""
        lines.append(f"✓ 使用中牌組：{deck.get('name')}{suffix}")
    else:
        lines.append("△ 使用中牌組未匯入（記牌器剩餘牌庫不準，"
                     "請先在「1 匯入牌組」匯入）")
    if readiness.get("ready"):
        lines.append("就緒：可開啟打牌助手")
    else:
        lines.append("未就緒：缺少 " + "、".join(
            readiness.get("missing_required") or []))
    return "\n".join(lines)


def live_command(base_dir=None, python_executable=None, sims=None,
                 weights_path=None):
    """live 子程序指令（純函式）：[python, main.py, --mode, live]。

    frozen（PyInstaller）時 sys.executable 即 exe 本身，直接
    以 --mode live 啟動，不再加 main.py 路徑。
    """
    base = _base(base_dir)
    exe = python_executable or sys.executable
    if getattr(sys, "frozen", False) and not python_executable:
        cmd = [exe, "--mode", "live"]
    else:
        cmd = [exe, os.path.join(base, "main.py"), "--mode", "live"]
    # 線F21：sims NaN/Inf 原崩潰、負值/超大值原樣傳入；
    # 比照 ismcts_config clamp 4..64，非有限/bool 省略。
    if sims is not None and not isinstance(sims, bool):
        try:
            _sf = float(sims)
        except (TypeError, ValueError, OverflowError):
            _sf = None
        if _sf is not None and math.isfinite(_sf):
            cmd += ["--sims", str(max(4, min(64, int(_sf))))]
    if weights_path:
        cmd += ["--weights", str(weights_path)]
    return cmd


class LiveAssistantProcess:
    """live 打牌助手子程序管理（開啟/停止/狀態）。

    popen 可注入（測試用假程序）；clock 可注入驗證運行時間。
    狀態：stopped / running / exited（附 exit code 與原因）。
    """

    def __init__(self, base_dir=None, popen=None, clock=None,
                 python_executable=None):
        self.base_dir = _base(base_dir)
        self._popen = popen or subprocess.Popen
        self._clock = clock or time.time
        self._python = python_executable
        self._proc = None
        self._started_at = None
        self._exit_code = None
        self._stop_requested = False

    def start(self, sims=None, weights_path=None) -> dict:
        """開啟打牌助手；已在運行時不重複開啟。"""
        status = self.status()
        if status["state"] == "running":
            return {"ok": True, "already_running": True,
                    "message": "打牌助手已在運行中", **status}
        cmd = live_command(self.base_dir, self._python, sims=sims,
                           weights_path=weights_path)
        try:
            self._proc = self._popen(
                cmd, cwd=self.base_dir,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._proc = None
            return {"ok": False, "already_running": False,
                    "message": f"開啟打牌助手失敗：{exc}",
                    **self.status()}
        self._started_at = self._clock()
        self._exit_code = None
        self._stop_requested = False
        self.weights_path = weights_path
        return {"ok": True, "already_running": False,
                "weights_path": weights_path,
                "message": "打牌助手已開啟：切回遊戲，"
                           "Alt+S 分析、Alt+H 記牌器",
                **self.status()}

    def stop(self, timeout=5.0) -> dict:
        """停止打牌助手：terminate，逾時 kill；未運行明示。"""
        if self._proc is None or self._proc.poll() is not None:
            return {"ok": True, "message": "打牌助手未在運行",
                    **self.status()}
        self._stop_requested = True
        # 線F21：timeout NaN/負值/非數值原使 wait 拋錯、
        # 程序停不掉；非有限退回 5 秒，負值夾 0。
        if isinstance(timeout, bool):
            timeout = 5.0
        else:
            try:
                _tf = float(timeout)
                timeout = max(0.0, _tf) if math.isfinite(_tf) else 5.0
            except (TypeError, ValueError, OverflowError):
                timeout = 5.0
        try:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=timeout)
            except Exception:
                self._proc.kill()
                self._proc.wait(timeout=timeout)
        except Exception as exc:
            return {"ok": False,
                    "message": f"停止打牌助手失敗：{exc}",
                    **self.status()}
        return {"ok": True, "message": "打牌助手已停止",
                **self.status()}

    def status(self) -> dict:
        """目前狀態（純讀取）：state/pid/uptime_sec/exit_code。"""
        if self._proc is None:
            return {"state": "stopped", "pid": None,
                    "uptime_sec": None, "exit_code": self._exit_code,
                    "stop_requested": self._stop_requested}
        code = self._proc.poll()
        if code is None:
            uptime = (max(0.0, self._clock() - self._started_at)
                      if self._started_at is not None else None)
            return {"state": "running",
                    "pid": getattr(self._proc, "pid", None),
                    "uptime_sec": uptime, "exit_code": None,
                    "stop_requested": self._stop_requested}
        self._exit_code = code
        return {"state": "exited",
                "pid": getattr(self._proc, "pid", None),
                "uptime_sec": None, "exit_code": code,
                "stop_requested": self._stop_requested}


def format_live_status(status) -> str:
    """狀態列文字（純函式）。"""
    state = (status or {}).get("state")
    if state == "running":
        uptime = status.get("uptime_sec")
        # 線F21：uptime NaN/Inf 原 int() 崩潰、負值顯示負分鐘。
        try:
            _uf = float(uptime)
        except (TypeError, ValueError, OverflowError):
            _uf = None
        if _uf is not None and (not math.isfinite(_uf) or _uf < 0):
            _uf = None
        mins = f"，已運行 {int(_uf // 60)} 分 {int(_uf % 60)} 秒" \
            if _uf is not None else ""
        return (f"打牌助手運行中{mins}｜Alt+S 分析建議｜"
                "Alt+H 記牌器")
    if state == "exited":
        if status.get("stop_requested"):
            return "打牌助手已停止"
        return (f"打牌助手已結束（exit code "
                f"{status.get('exit_code')}），可重新開啟；"
                "若反覆結束請截圖回報")
    return "打牌助手未開啟"


# UI 功能盤點（Step80）：現有分頁未涵蓋、後端已有或可加的功能。
# (功能, 現況, 建議優先級)；供報告與 UI 提示引用，不假裝已實作。
UI_FEATURE_INVENTORY = (
    ("打牌助手開啟/停止（live overlay）", "Step80 新增第 7 分頁+頂部按鈕", "已完成"),
    ("感知診斷 diag（一鍵截圖辨識檢查）", "CLI --mode diag；UI 第 7 分頁「診斷與報告」", "高"),
    ("勝率校準 calibrate", "CLI --mode calibrate，UI 只顯示狀態", "高"),
    ("效能 bench（Alt+S sims 推薦）", "CLI --mode bench，UI 無入口", "中"),
    ("實戰勝率報告 match-report", "CLI --mode match-report；UI 第 7 分頁「診斷與報告」", "中"),
    ("主流構築過期檢查 check-meta", "CLI --mode check-meta；UI 第 7 分頁「診斷與報告」", "中"),
    ("重爬卡池+重編牌效 crawl/compile", "setup_all.bat，UI 無一鍵", "中"),
    ("牌效稽核報告檢視（needs_llm/人工覆寫覆蓋）", "data/*.txt 產出；UI 第 7 分頁「診斷與報告」檢視", "高"),
    ("環境變化警報（主流/變體更新提醒）", "未實作", "低"),
    ("桌面捷徑/打包 exe", "install_shortcut.bat/build_exe.bat，UI 無入口", "低"),
)
