"""Step 17：對局紀錄（data/match_log.jsonl）。

live 每局結束（或新局開始/程式結束時收尾上一局）自動寫入
一行 JSON：時間、我方牌組名、對手推斷構築、結果（可判定時）、
辨識信心統計、Alt+S 分析次數。不含截圖、不含個資（無帳號、
無對手名稱；僅牌組/構築名稱與統計數字）。

寫入失敗（權限/磁碟）只印警告不崩潰 live。同一 match_id
只寫一次，背景 tick 重複 observe 不會重複紀錄。
"""
import json
import os
import threading
import time
from datetime import datetime, timezone

from config import DATA_DIR
from io_utils import append_text_capped

MATCH_LOG_PATH = os.path.join(DATA_DIR, "match_log.jsonl")
# Step62 保留上限：只留最近對局，不無限累積歷史
MATCH_LOG_MAX_LINES = 1000
MATCH_LOG_MAX_BYTES = 2_000_000


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(
    ).isoformat(timespec="seconds")


def judge_result(phase: str, my_hp, opp_hp) -> str:
    """由階段與血量判定結果：win / lose / unknown（不臆測）。

    僅 GAME_OVER 且一方血量 <=0（OCR 明確讀到）才判定；
    投降/斷線等血量未歸零的結束一律 unknown。
    """
    if phase != "GAME_OVER":
        return "unknown"
    try:
        my_hp, opp_hp = int(my_hp), int(opp_hp)
    except (TypeError, ValueError):
        return "unknown"
    if opp_hp <= 0 and my_hp > 0:
        return "win"
    if my_hp <= 0 and opp_hp > 0:
        return "lose"
    return "unknown"


class MatchLogRecorder:
    """對局紀錄器：observe 快照驅動開始/結束，執行緒安全。"""

    def __init__(self, path: str = None):
        self.path = path or MATCH_LOG_PATH
        self._lock = threading.RLock()
        self._current = None        # 進行中對局的累積資料
        self._finished_ids = set()  # 已寫入的 match_id（防重複）

    # --- 累積事件 ---
    def record_analysis(self, win_prob, elapsed_ms, steps: int):
        """Alt+S 分析完成時記錄（勝率/耗時/建議步數）。"""
        with self._lock:
            if self._current is None:
                return
            self._current["analyses"].append({
                "win_prob": win_prob,
                "elapsed_ms": elapsed_ms,
                "steps": int(steps),
            })

    def observe(self, snapshot: dict, belief_snapshot: dict = None,
                deck_name: str = "") -> dict | None:
        """以感知快照推進紀錄狀態；寫入一局時回傳該筆 dict。

        snapshot 欄位：match_id, phase（MatchPhase 名稱）, turn,
        my_hp, opp_hp, recognition（信心計數 dict）。
        新 match_id 出現時先收尾上一局（result 依當時資訊，
        多為 unknown）；phase=GAME_OVER 時收尾本局並判定結果。
        match_id=0（尚未進入任何對局）不紀錄。
        """
        if not snapshot:
            return None
        match_id = snapshot.get("match_id") or 0
        if not match_id:
            return None
        with self._lock:
            written = None
            if self._current is not None \
                    and self._current["match_id"] != match_id:
                written = self._finish_locked("unknown", snapshot)
            if self._current is None \
                    and match_id not in self._finished_ids:
                self._current = {
                    "match_id": match_id,
                    "started_at": time.time(),
                    "deck_name": deck_name or "",
                    "analyses": [],
                }
            if self._current is not None:
                # 持續更新最新觀測，結束時以最後狀態為準
                self._current["last_snapshot"] = dict(snapshot)
                if belief_snapshot:
                    self._current["belief"] = belief_snapshot
                if deck_name:
                    self._current["deck_name"] = deck_name
                if snapshot.get("phase") == "GAME_OVER":
                    result = judge_result(
                        "GAME_OVER", snapshot.get("my_hp"),
                        snapshot.get("opp_hp"))
                    written = self._finish_locked(result, snapshot) \
                        or written
            return written

    def finish_current(self, result: str = "unknown") -> dict | None:
        """程式結束時收尾進行中對局（live Ctrl+C 前呼叫）。"""
        with self._lock:
            if self._current is None:
                return None
            return self._finish_locked(
                result, self._current.get("last_snapshot") or {})

    # --- 內部 ---
    def _finish_locked(self, result: str, snapshot: dict):
        current, self._current = self._current, None
        if current is None:
            return None
        match_id = current["match_id"]
        if match_id in self._finished_ids:
            return None
        self._finished_ids.add(match_id)
        last = current.get("last_snapshot") or snapshot or {}
        belief = current.get("belief") or {}
        analyses = current.get("analyses") or []
        ended_at = time.time()
        record = {
            "match_id": match_id,
            "started_at": _iso(current["started_at"]),
            "ended_at": _iso(ended_at),
            "duration_s": round(ended_at - current["started_at"], 1),
            "result": result,
            "final_turn": last.get("turn"),
            "my_deck_name": current.get("deck_name") or "",
            "opp_class_id": belief.get("active_class_id", "unknown"),
            "opp_archetypes": [
                {"name": name, "prob": prob}
                for name, prob in (belief.get("posteriors") or [])[:3]
            ],
            "opp_exposed_count": sum(
                (belief.get("exposed_cards") or {}).values()),
            "recognition": last.get("recognition") or {},
            "analysis_count": len(analyses),
            "analysis_avg_ms": (
                round(sum(a["elapsed_ms"] for a in analyses)
                      / len(analyses), 1) if analyses else None),
            "last_win_prob": (analyses[-1]["win_prob"]
                              if analyses else None),
        }
        self._append(record)
        return record

    def _append(self, record: dict):
        try:
            append_text_capped(
                self.path,
                json.dumps(record, ensure_ascii=False) + "\n",
                max_lines=MATCH_LOG_MAX_LINES,
                max_bytes=MATCH_LOG_MAX_BYTES)
            print(f"[MatchLog] 對局 #{record['match_id']} 已紀錄"
                  f"（結果 {record['result']}）-> {self.path}")
        except Exception as e:
            print(f"[MatchLog] 警告：紀錄寫入失敗（{e}），略過本局。")
