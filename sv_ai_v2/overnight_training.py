"""Step58：睡眠持續訓練（overnight training）。

Nai 睡覺時長時間自動循環：每輪 = 針對性訓練
（反方同步變強 + league + 零和獎勵 + 防過擬合早停）
-> 變體演進（以使用中牌組為母體換牌探索）-> 天梯
CR 更新（針對性訓練後評估已記入，見 targeted_training
ladder 整合）。每輪結束寫 checkpoint 狀態
data/overnight_state.json + log data/overnight_log.txt，
中斷（停電/關機/按停止）後可續跑，不重頭來。

保護機制：
- 總時長上限（hours，預設 8 小時）與最大輪數，逾時
  在輪次邊界停止（不中斷進行中的訓練存檔）。
- should_stop 隨時可停（UI 停止按鈕），輪次邊界生效。
- 單輪失敗不整夜崩：記錄錯誤、連續失敗達上限才停。
- 防過擬合沿用 Step55 早停（驗證回落還原最佳快照）；
  訓練權重由 train 流程 checkpoint + 新舊評估守門。
- 每輪狀態原子寫入，含累計 episodes/輪數/CR/最佳
  變體，早上醒來 UI/狀態檔可看整夜成果。

誠實標示：程式無法阻止 Windows 睡眠/休眠，啟動前
請將電源設定改為「永不睡眠」（UI 明示）；CR/勝率為
自我對局相對指標，非實戰成績。
"""
import json
import math
import os
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATE_REL = os.path.join("data", "overnight_state.json")
LOG_REL = os.path.join("data", "overnight_log.txt")
DEFAULT_HOURS = 8.0
DEFAULT_EPISODES_PER_ROUND = 200
DEFAULT_MAX_ROUNDS = 100
DEFAULT_MAX_CONSECUTIVE_FAILURES = 3

OVERNIGHT_HINT = (
    "睡眠持續訓練：整夜自動循環「針對性訓練 -> 變體"
    "演進 -> 天梯 CR 更新」，每輪存 checkpoint，中斷可"
    "續跑。啟動前請把 Windows 電源設定改為「永不睡眠」"
    "（設定 > 系統 > 電源），否則電腦睡著訓練會停。")


def state_path(base_dir=None) -> str:
    return os.path.join(base_dir or _CONFIG_BASE_DIR, STATE_REL)


def log_path(base_dir=None) -> str:
    return os.path.join(base_dir or _CONFIG_BASE_DIR, LOG_REL)


def default_state() -> dict:
    return {"rounds_completed": 0, "total_episodes": 0,
            "total_seconds": 0.0, "started_at": None,
            "last_round_at": None, "last_cr": None,
            "last_tier": None, "best_variant_winrate": None,
            "best_variant_path": None, "history": []}


def load_state(base_dir=None) -> dict:
    try:
        with open(state_path(base_dir), encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return default_state()
    state = default_state()
    if isinstance(data, dict):
        for key in state:
            if key in data:
                state[key] = data[key]
    if not isinstance(state["history"], list):
        state["history"] = []
    return state


def save_state(state, base_dir=None) -> str:
    path = state_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def _append_log(base_dir, message):
    try:
        path = log_path(base_dir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        from io_utils import append_text_capped
        # Step62 log 輪替：只留最近 2000 行/1MB
        append_text_capped(path, f"[{stamp}] {message}\n",
                           max_lines=2000, max_bytes=1_000_000)
    except OSError:
        pass  # log 失敗不中斷訓練


def _finite_or_none(value):
    """線CM255：摘要顯示用有限 float（bool/NaN/Inf/壞值回
    None）；狀態檔 JSON 字面 NaN 原印 nan 小時/CR/inf%。"""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def format_overnight_summary(result) -> str:
    """睡眠訓練結果顯示（純函式）。"""
    result = result if isinstance(result, dict) else {}
    lines = []
    if result.get("error"):
        lines.append(f"睡眠持續訓練未完成：{result['error']}")
        if result.get("guidance"):
            lines.append(f"引導：{result['guidance']}")
        return "\n".join(lines)
    elapsed = _finite_or_none(result.get("elapsed_hours", 0))
    elapsed_text = (f"{elapsed:.2f} 小時"
                    if elapsed is not None else "—")
    lines.append(
        f"睡眠持續訓練結束（{result.get('stop_reason', '完成')}）："
        f"本夜 {result.get('rounds_run', 0)} 輪、"
        f"{result.get('episodes_run', 0)} episodes、"
        f"耗時 {elapsed_text}")
    state = result.get("state")
    state = state if isinstance(state, dict) else {}
    lines.append(
        f"累計：{state.get('rounds_completed', 0)} 輪、"
        f"{state.get('total_episodes', 0)} episodes")
    last_cr = _finite_or_none(state.get("last_cr"))
    if last_cr is not None:
        lines.append(
            f"天梯 CR：{last_cr:.0f}"
            f"（{state.get('last_tier') or ''}）")
    best_wr = _finite_or_none(state.get("best_variant_winrate"))
    if best_wr is not None:
        lines.append(
            "整夜最佳演進變體勝率（相對指標）："
            f"{best_wr * 100:.1f}%"
            + (f"，存於 {state['best_variant_path']}"
               if state.get("best_variant_path") else ""))
    history = result.get("round_history")
    history = history if isinstance(history, list) else []
    for entry in [e for e in history if isinstance(e, dict)][-5:]:
        entry_cr = _finite_or_none(entry.get("cr"))
        lines.append(
            f"  第 {entry.get('round')} 輪："
            f"訓練{'成功' if entry.get('train_ok') else '失敗'}、"
            f"演進{'成功' if entry.get('evolve_ok') else '略過/失敗'}"
            + (f"、CR {entry_cr:.0f}"
               if entry_cr is not None else "")
            + (f"、錯誤：{entry['error']}"
               if entry.get("error") else ""))
    lines.append("註：CR/勝率為自我對局相對指標，非實戰成績；"
                 "詳細 log 見 data/overnight_log.txt。")
    return "\n".join(lines)


def run_overnight(main_deck_ids, main_name=None, db=None,
                  hours=DEFAULT_HOURS,
                  episodes_per_round=DEFAULT_EPISODES_PER_ROUND,
                  max_rounds=DEFAULT_MAX_ROUNDS, workers=0,
                  evolve_generations=5, evolve_population=16,
                  base_dir=None, log_callback=None,
                  should_stop=None, train_round_fn=None,
                  evolve_round_fn=None, clock=None,
                  max_consecutive_failures=(
                      DEFAULT_MAX_CONSECUTIVE_FAILURES)) -> dict:
    """睡眠持續訓練主迴圈（同步，UI 放背景執行緒）。

    train_round_fn(round_no) -> dict（ok/episodes/cr/tier），
    evolve_round_fn(round_no) -> dict（ok/best_winrate/
    saved_path）可注入測試；未注入時用 targeted_training
    + evolution 真實流程。clock 可注入（秒）。
    回傳 {ok, stop_reason, rounds_run, episodes_run,
    elapsed_hours, state, round_history, error, guidance}。
    """
    clock = clock or time.time
    result = {"ok": False, "stop_reason": None, "rounds_run": 0,
              "episodes_run": 0, "elapsed_hours": 0.0,
              "state": None, "round_history": [],
              "error": None, "guidance": None}
    main_ids = [str(c) for c in (main_deck_ids or [])]
    if len(main_ids) != 40:
        result["error"] = (
            f"使用中牌組為 {len(main_ids)} 張（須 40 張）")
        result["guidance"] = "請先以分享連結/QR 匯入使用中牌組"
        return result
    try:
        hours = float(hours)
        episodes_per_round = max(1, int(episodes_per_round))
        max_rounds = max(1, int(max_rounds))
    except (TypeError, ValueError):
        result["error"] = "時長/episodes/輪數參數須為數字"
        return result
    if hours <= 0:
        result["error"] = "總時長須大於 0 小時"
        return result

    def log(message):
        _append_log(base_dir, message)
        if log_callback is not None:
            log_callback(str(message))

    if train_round_fn is None or evolve_round_fn is None:
        if db is None:
            try:
                from module_1_database import CardDatabase
                db = CardDatabase()
            except Exception as e:
                result["error"] = f"卡池載入失敗：{e}"
                result["guidance"] = "請先跑 crawl / build-meta"
                return result
    if train_round_fn is None:
        def train_round_fn(round_no):
            from targeted_training import run_targeted_training
            outcome = run_targeted_training(
                main_ids, main_name=main_name or "使用中牌組",
                db=db, episodes=episodes_per_round,
                base_dir=base_dir, workers=workers,
                log_callback=log, should_stop=should_stop)
            ladder = outcome.get("ladder") or {}
            return {"ok": bool(outcome.get("ok")),
                    "episodes": episodes_per_round
                    if outcome.get("ok") else 0,
                    "cr": ladder.get("cr_after"),
                    "tier": ladder.get("tier_after"),
                    "error": outcome.get("error")}
    if evolve_round_fn is None:
        def evolve_round_fn(round_no):
            from evolution import run_evolution_from_deck
            outcome = run_evolution_from_deck(
                main_ids, deck_name=main_name or "使用中牌組",
                generations=evolve_generations,
                population=evolve_population, db=db,
                log_callback=log, should_stop=should_stop)
            best = outcome.get("best_variant") or {}
            return {"ok": bool(outcome.get("ok")),
                    "best_winrate": best.get("winrate"),
                    "saved_path": outcome.get("saved_path"),
                    "error": outcome.get("error")}

    state = load_state(base_dir)
    if not state.get("started_at"):
        state["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    result["state"] = state
    start = clock()
    deadline = start + hours * 3600.0
    consecutive_failures = 0
    log(f"睡眠持續訓練啟動：主方 {main_name or '使用中牌組'}，"
        f"上限 {hours} 小時/{max_rounds} 輪，"
        f"每輪 {episodes_per_round} episodes 針對性訓練"
        " + 變體演進；累計已完成 "
        f"{state['rounds_completed']} 輪（續跑）")
    while result["rounds_run"] < max_rounds:
        if should_stop is not None and should_stop():
            result["stop_reason"] = "使用者停止"
            break
        if clock() >= deadline:
            result["stop_reason"] = f"達到時長上限 {hours} 小時"
            break
        round_no = int(state["rounds_completed"]) + 1
        entry = {"round": round_no, "train_ok": False,
                 "evolve_ok": False, "cr": None, "error": None}
        round_start = clock()
        try:
            train_out = train_round_fn(round_no) or {}
            entry["train_ok"] = bool(train_out.get("ok"))
            entry["cr"] = train_out.get("cr")
            if train_out.get("tier"):
                state["last_tier"] = train_out["tier"]
            if entry["cr"] is not None:
                state["last_cr"] = entry["cr"]
            episodes_done = int(train_out.get("episodes") or 0)
            result["episodes_run"] += episodes_done
            state["total_episodes"] = int(
                state.get("total_episodes", 0)) + episodes_done
            if not entry["train_ok"]:
                entry["error"] = (train_out.get("error")
                                  or "針對性訓練失敗")
        except Exception as e:
            entry["error"] = f"訓練例外：{e}"
        # 演進在訓練成功後跑（失敗不影響訓練成果）
        if entry["train_ok"] and not (
                should_stop is not None and should_stop()):
            try:
                evolve_out = evolve_round_fn(round_no) or {}
                entry["evolve_ok"] = bool(evolve_out.get("ok"))
                best_wr = evolve_out.get("best_winrate")
                if best_wr is not None and (
                        state.get("best_variant_winrate") is None
                        or best_wr > state["best_variant_winrate"]):
                    state["best_variant_winrate"] = best_wr
                    state["best_variant_path"] = evolve_out.get(
                        "saved_path")
                if not entry["evolve_ok"] and not entry["error"]:
                    entry["error"] = (evolve_out.get("error")
                                      or "變體演進失敗")
            except Exception as e:
                if not entry["error"]:
                    entry["error"] = f"演進例外：{e}"
        # 每輪 checkpoint（中斷可續跑）
        state["rounds_completed"] = round_no
        state["last_round_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        state["total_seconds"] = float(
            state.get("total_seconds", 0.0)) + max(
                0.0, clock() - round_start)
        state.setdefault("history", []).append(entry)
        del state["history"][:-100]
        try:
            save_state(state, base_dir)
        except OSError as e:
            log(f"警告：checkpoint 存檔失敗：{e}")
        result["round_history"].append(entry)
        result["rounds_run"] += 1
        log(f"第 {round_no} 輪完成：訓練"
            f"{'成功' if entry['train_ok'] else '失敗'}、演進"
            f"{'成功' if entry['evolve_ok'] else '略過/失敗'}"
            + (f"、CR {entry['cr']:.0f}"
               if entry["cr"] is not None else "")
            + (f"、錯誤：{entry['error']}" if entry["error"] else ""))
        if entry["train_ok"]:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            if consecutive_failures >= max(
                    1, int(max_consecutive_failures)):
                result["stop_reason"] = (
                    f"連續 {consecutive_failures} 輪訓練失敗，停止"
                    "（避免整夜空轉）")
                break
    else:
        result["stop_reason"] = f"達到最大輪數 {max_rounds}"
    if result["stop_reason"] is None:
        result["stop_reason"] = "完成"
    result["elapsed_hours"] = round(
        max(0.0, clock() - start) / 3600.0, 4)
    result["ok"] = result["rounds_run"] > 0 and any(
        e["train_ok"] for e in result["round_history"])
    log(f"睡眠持續訓練結束：{result['stop_reason']}，"
        f"本夜 {result['rounds_run']} 輪/"
        f"{result['episodes_run']} episodes")
    return result
