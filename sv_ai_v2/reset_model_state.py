"""Step73：模型參數重設（setup_all 訓練前執行）。

背景：Step70-72 修正開局抽牌/留換與大量牌效後，舊權重
是在錯誤規則與錯誤效果下訓練的，參數已受污染；只拿掉
train 的 --resume 仍不夠，因為 train_offline_v2 在無
checkpoint 進度時仍會載入 data/sv_eval_model_v2.pt 現有
權重繼續訓練（warm start）。要真正從零訓練，必須先把
現役權重與 checkpoint 移走。

本模組在 setup_all 第 6 步訓練前執行：
- 舊權重、checkpoint、.prev/.candidate 與舊校準檔
  calibration.json 一律改名為加日期時間後綴的備份保留
  （如 sv_eval_model_v2.bak-20261213-075341.pt），不刪除，
  現役位置清空，train 因此隨機初始化從零開始且不 resume。
- 天梯沙盒 data/ladder_sandbox.json 先複製日期備份，再
  保留現役名單/牌組/基準差異與每職業 AI 數量，只把全體
  CR 重置為起始 1500、戰績/輪數/淘汰/歷史歸零，避免舊
  規則下累積的 CR 繼續污染排名與淘汰判定。
- Step78 沙盒回饋 buffer data/sandbox_training_buffer.npz
  同樣日期備份移出現役，舊規則/舊模型樣本不混入新訓練；
  沙盒 shared_model 指紋清除（權重已移走）。
- 模型天梯 data/ladder_cr.json 同理備份後重置為初始狀態
  （模型 CR 1500、對手與歷史清空），與新模型重新定位。
- 模型線H2：沙盒訓練狀態 sandbox_train_state.json（舊
  total_steps 會關閉空過防呆/退火探索）、沙盒選定模型
  sandbox_selected_model.json（指向舊備份權重會繞過重設
  續訓污染權重）、overnight_state.json（舊最佳變體/CR
  比較基準）同樣日期備份移出現役，新訓練自起始狀態開始。
- 沙盒/天梯狀態不存在時不捏造檔案，下次啟動自然以起始
  CR 新建；沙盒狀態損壞無法解析時整檔封存為日期備份並
  移出現役位置，下次啟動重新建立族群，明示不假裝重置。

setup_all 每次執行都會在訓練前重設（開頭有警告、備份
保留可手動還原）；只想補跑 calibrate 等單一步驟時不要
重跑整個 setup_all。核心契約：ACTION_SIZE=246、
GLOBAL_DIM=32、hand (9,24)、board (5,24)。
"""
import argparse
import copy
import os
import re
import sys
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from io_utils import copy_file_unique, move_file_unique

WEIGHTS_REL = os.path.join("data", "sv_eval_model_v2.pt")
CALIBRATION_REL = os.path.join("data", "calibration.json")
SANDBOX_REL = os.path.join("data", "ladder_sandbox.json")
LADDER_REL = os.path.join("data", "ladder_cr.json")
try:
    from shared_model import BUFFER_REL as SANDBOX_BUFFER_REL
except Exception:
    SANDBOX_BUFFER_REL = os.path.join(
        "data", "sandbox_training_buffer.npz")

# 現役參數檔：備份後移出現役位置（train 不得再載入）。
# checkpoint 含 optimizer/episode，.prev/.candidate 為舊
# 參數副本，calibration 綁舊權重擬合，皆屬污染狀態。
ACTIVE_PARAM_RELS = (
    WEIGHTS_REL,
    WEIGHTS_REL + ".checkpoint.pt",
    WEIGHTS_REL + ".prev.pt",
    WEIGHTS_REL + ".candidate.pt",
    CALIBRATION_REL,
    SANDBOX_BUFFER_REL,
    # 模型線H2：舊訓練進度/選定舊權重/overnight 比較基準
    os.path.join("data", "sandbox_train_state.json"),
    os.path.join("data", "sandbox_selected_model.json"),
    os.path.join("data", "overnight_state.json"),
)

_STAMP_RE = re.compile(r"^[0-9]{8}-[0-9]{6}$")


def _base(base_dir=None) -> str:
    return base_dir or _CONFIG_BASE_DIR


def make_stamp(now=None) -> str:
    """備份日期時間後綴 YYYYMMDD-HHMMSS（本機時間）。"""
    return time.strftime("%Y%m%d-%H%M%S",
                         time.localtime(now))


def dated_backup_path(path: str, stamp: str) -> str:
    """日期備份路徑：副檔名前插入 .bak-<stamp>，重名加序號。

    例：sv_eval_model_v2.pt ->
    sv_eval_model_v2.bak-20261213-075341.pt；
    ladder_sandbox.json -> ladder_sandbox.bak-...json。
    同一秒重跑或已有同名備份時依序加 -2、-3，不覆寫舊備份。
    """
    if not _STAMP_RE.match(str(stamp or "")):
        raise ValueError(f"備份時間戳格式須為 YYYYMMDD-HHMMSS：{stamp!r}")
    root, ext = os.path.splitext(path)
    candidate = f"{root}.bak-{stamp}{ext}"
    suffix = 2
    while os.path.exists(candidate):
        candidate = f"{root}.bak-{stamp}-{suffix}{ext}"
        suffix += 1
    return candidate


def _dated_candidate(path: str, stamp: str):
    """seq -> 日期備份候選路徑（1=基本名，>=2 加序號）。"""
    if not _STAMP_RE.match(str(stamp or "")):
        raise ValueError(f"備份時間戳格式須為 YYYYMMDD-HHMMSS：{stamp!r}")
    root, ext = os.path.splitext(path)

    def candidate(seq):
        suffix = "" if seq == 1 else f"-{seq}"
        return f"{root}.bak-{stamp}{suffix}{ext}"

    return candidate


def _copy_backup(path: str, stamp: str):
    """複製日期備份（原檔保留）；不存在回 None。"""
    if not os.path.exists(path):
        return None
    # 線CT255：唯一 tmp + 原子搶名，同秒並發不共用 tmp、
    # 不覆寫先到備份；中斷不留半份備份冒充完整備份。
    return copy_file_unique(path, _dated_candidate(path, stamp))


def _move_backup(path: str, stamp: str):
    """改名為日期備份（現役位置清空）；不存在回 None。"""
    if not os.path.exists(path):
        return None
    # 線CT255：原子搶名後才移除原檔，不覆寫同名備份。
    return move_file_unique(path, _dated_candidate(path, stamp))


def reset_sandbox_cr(state: dict, reset_at: str = None) -> dict:
    """沙盒狀態 CR 重置（純函式，不改傳入 state）。

    保留現役名單、牌組、基準差異、每職業 AI 數量與
    next_agent_seq（避免新 AI id 與備份紀錄撞號）；全體
    CR 回起始 1500，局數/勝負/和局/先攻統計/對職業戰績
    歸零，輪數/總局數歸零，淘汰與歷史紀錄清空（舊紀錄
    在日期備份檔中保留）。
    """
    from ladder_sandbox import CR_SCALE_VERSION, INITIAL_CR
    reset = copy.deepcopy(state or {})
    for agent in reset.get("agents") or []:
        if not isinstance(agent, dict):
            continue
        agent["cr"] = INITIAL_CR
        for key in ("games", "wins", "losses", "draws",
                    "first_games", "first_wins"):
            agent[key] = 0
        agent["vs_class"] = {}
        agent["created_round"] = 0
        agent["status"] = "active"
    reset["round"] = 0
    reset["total_games"] = 0
    reset["eliminated"] = []
    reset["history"] = []
    reset["cr_scale_version"] = CR_SCALE_VERSION
    reset["shared_model"] = None  # Step78：權重已移走，清舊指紋
    reset["last_reset_at"] = reset_at
    reset["last_reset_reason"] = (
        "Step73/78 模型參數重設：舊規則/牌效下 CR 污染，"
        "備份後全體 CR 重置 1500")
    return reset


def _reset_sandbox(base_dir: str, stamp: str,
                   reset_at: str) -> dict:
    """備份沙盒狀態並重置 CR；回狀態摘要 dict。"""
    from ladder_sandbox import (INITIAL_CR, load_state,
                                save_state)
    path = os.path.join(base_dir, SANDBOX_REL)
    info = {"status": "missing", "backup": None,
            "agents_reset": 0, "initial_cr": INITIAL_CR}
    if not os.path.exists(path):
        return info
    state = load_state(base_dir)
    info["backup"] = _copy_backup(path, stamp)
    if state is None:
        # 損壞狀態無法保留名單重置：整檔封存（備份已複製）
        # 並移出現役位置，下次啟動重新建立族群。
        os.remove(path)
        info["status"] = "corrupt_archived"
        return info
    reset = reset_sandbox_cr(state, reset_at=reset_at)
    save_state(reset, base_dir)
    # 存檔後重讀驗證：CR 必須全體回到起始分，否則明示失敗
    # 讓 setup_all 停在訓練前，不帶半重置狀態續跑。
    reloaded = load_state(base_dir)
    agents = (reloaded or {}).get("agents") or []
    if reloaded is None or len(agents) != len(
            reset.get("agents") or []) or any(
            float(a.get("cr", -1)) != INITIAL_CR
            or int(a.get("games") or 0) != 0
            for a in agents if isinstance(a, dict)) or \
            (reloaded or {}).get("shared_model") is not None:
        raise RuntimeError(
            "沙盒 CR 重置後重讀驗證失敗，舊狀態備份保留於 "
            f"{info['backup']}")
    info["status"] = "reset"
    info["agents_reset"] = len(agents)
    return info


def _reset_ladder(base_dir: str, stamp: str) -> dict:
    """備份模型天梯 CR 並重置初始狀態；回狀態摘要 dict。"""
    from ladder_cr import (INITIAL_CR, default_state, load_state,
                           save_state)
    path = os.path.join(base_dir, LADDER_REL)
    info = {"status": "missing", "backup": None,
            "initial_cr": INITIAL_CR}
    if not os.path.exists(path):
        return info
    info["backup"] = _copy_backup(path, stamp)
    save_state(default_state(), base_dir)
    reloaded = load_state(base_dir)
    if float(reloaded.get("model_cr", -1)) != INITIAL_CR or \
            reloaded.get("opponents"):
        raise RuntimeError(
            "模型天梯 CR 重置後重讀驗證失敗，舊狀態備份保留於 "
            f"{info['backup']}")
    info["status"] = "reset"
    return info


def reset_model_state(base_dir=None, stamp: str = None,
                      now=None) -> dict:
    """執行 Step73 重設，回傳結果 dict（供 UI/測試/CLI）。

    順序刻意為：先備份並重置沙盒/天梯 CR（失敗時現役
    權重尚未被動，setup_all 停下後仍可還原），最後才把
    權重/checkpoint/校準改名為日期備份清空現役位置。
    任一步失敗 raise，呼叫端不得繼續訓練。
    """
    base = _base(base_dir)
    stamp = stamp or make_stamp(now)
    reset_at = time.strftime(
        "%Y-%m-%dT%H:%M:%S",
        time.localtime(now))
    os.makedirs(os.path.join(base, "data"), exist_ok=True)
    sandbox = _reset_sandbox(base, stamp, reset_at)
    ladder = _reset_ladder(base, stamp)
    backups = {}
    for rel in ACTIVE_PARAM_RELS:
        backup = _move_backup(os.path.join(base, rel), stamp)
        if backup:
            backups[rel] = backup
    return {
        "ok": True,
        "stamp": stamp,
        "reset_at": reset_at,
        "backups": backups,
        "weights_backup": backups.get(WEIGHTS_REL),
        "sandbox": sandbox,
        "ladder": ladder,
        "active_weights_removed": not os.path.exists(
            os.path.join(base, WEIGHTS_REL)),
    }


def format_reset_summary(result: dict) -> str:
    """重設結果中文摘要（CLI/UI 顯示用，純函式）。"""
    result = result or {}
    lines = ["[Reset] Step73 模型參數重設完成："
             "舊參數已備份保留，訓練將從零開始（不 resume）。"]
    backups = result.get("backups") or {}
    if backups:
        for rel in ACTIVE_PARAM_RELS:
            if rel in backups:
                lines.append(
                    f"[Reset] 備份 {rel} -> "
                    f"{os.path.basename(backups[rel])}")
    else:
        lines.append("[Reset] 無既有權重/checkpoint/校準檔，"
                     "直接從零訓練。")
    sandbox = result.get("sandbox") or {}
    if sandbox.get("status") == "reset":
        lines.append(
            f"[Reset] 沙盒狀態已備份 "
            f"{os.path.basename(sandbox.get('backup') or '')}；"
            f"保留 {sandbox.get('agents_reset', 0)} 名 AI 名單/牌組，"
            f"全體 CR 重置為 {float(sandbox.get('initial_cr') or 1500):.0f}、"
            "戰績與輪數歸零。")
    elif sandbox.get("status") == "corrupt_archived":
        lines.append(
            "[Reset] 沙盒狀態損壞無法解析，已封存備份 "
            f"{os.path.basename(sandbox.get('backup') or '')} 並移出"
            "現役位置，下次啟動沙盒將重新建立族群。")
    else:
        lines.append("[Reset] 無既有沙盒狀態，下次啟動沙盒"
                     "以起始 CR 1500 新建。")
    ladder = result.get("ladder") or {}
    if ladder.get("status") == "reset":
        lines.append(
            f"[Reset] 模型天梯 CR 已備份 "
            f"{os.path.basename(ladder.get('backup') or '')} 並重置為 "
            f"{float(ladder.get('initial_cr') or 1500):.0f}。")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Step73 模型參數重設：備份舊權重與沙盒"
                    "狀態、重置 CR，訓練從零開始")
    parser.add_argument("--base-dir", default=None,
                        help="程式基準目錄（預設 config.BASE_DIR）")
    args = parser.parse_args(argv)
    try:
        result = reset_model_state(base_dir=args.base_dir)
    except Exception as e:
        print(f"[Reset] 模型參數重設失敗：{e}")
        print("[Reset] 已產生的日期備份保留不刪除；"
              "請截圖此輸出回報，不要跳過重設直接訓練，"
              "否則會載入受污染的舊參數。")
        return 1
    # 線A32：現役權重未移出（競態被重建等）不得回成功，
    # 否則 setup_all 續訓會載入舊污染權重。
    if not result.get("active_weights_removed"):
        print("[Reset] 模型參數重設未完成：現役權重仍存在，"
              "請確認無其他程式（UI/live）正在寫入後重跑。")
        return 1
    print(format_reset_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
