"""Step 23：對局紀錄分析（--mode match-report）。

讀 data/match_log.jsonl，統計勝率（僅已判定局）、對手構築
分布（top1 推斷）、辨識信心、Alt+S 耗時，印中文摘要。
損壞行跳過並計數；無紀錄印修復提示，不崩潰、不臆測結果。
"""
import json
import math
import os
from collections import Counter

from config import DATA_DIR

MATCH_LOG_PATH = os.path.join(DATA_DIR, "match_log.jsonl")


def load_match_records(path: str = None):
    """回傳 (records, bad_lines)；檔案不存在回 ([], 0)。"""
    path = path or MATCH_LOG_PATH
    if not os.path.exists(path):
        return [], 0
    records, bad = [], 0
    try:
        f = open(path, "r", encoding="utf-8-sig",
                 errors="replace")
    except OSError:
        return [], 0
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError("not dict")
                records.append(rec)
            except Exception:
                bad += 1
    return records, bad


def _finite(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value))


def summarize_matches(records: list) -> dict:
    """純函式統計：勝負/勝率/對手構築/信心/耗時。

    損壞欄位（非 dict 紀錄、型別錯誤、NaN/inf/bool 數值）
    一律略過該欄位，不崩潰、不以假值計入平均。
    """
    records = [r for r in records if isinstance(r, dict)] \
        if isinstance(records, (list, tuple)) else []
    results = Counter(str(r.get("result") or "unknown") for r in records)
    decided = results.get("win", 0) + results.get("lose", 0)
    opp = Counter()
    for r in records:
        archs = r.get("opp_archetypes")
        archs = archs if isinstance(archs, list) else []
        name = archs[0].get("name") if archs and isinstance(archs[0], dict) else None
        opp[name or "未知"] += 1
    conf = Counter()
    for r in records:
        recog = r.get("recognition")
        for k, v in (recog.items() if isinstance(recog, dict) else []):
            if _finite(v):
                conf[str(k)] += int(v)
    ms = [r["analysis_avg_ms"] for r in records
          if _finite(r.get("analysis_avg_ms"))]
    turns = [r["final_turn"] for r in records
             if _finite(r.get("final_turn"))]
    return {
        "total": len(records),
        "win": results.get("win", 0), "lose": results.get("lose", 0),
        "unknown": results.get("unknown", 0),
        "winrate": round(results.get("win", 0) / decided, 4) if decided else None,
        "opp_archetypes": opp.most_common(),
        "recognition": dict(conf),
        "analysis_avg_ms": round(sum(ms) / len(ms), 1) if ms else None,
        "avg_final_turn": round(sum(turns) / len(turns), 1) if turns else None,
    }


def format_match_report(summary: dict, bad_lines: int = 0) -> str:
    summary = summary if isinstance(summary, dict) else {}
    if not summary.get("total"):
        return ("[MatchReport] 尚無對局紀錄。先跑 live 完成一局，"
                "紀錄會寫入 data/match_log.jsonl 後再執行本模式。")
    wr = (f"{summary['winrate'] * 100:.1f}%"
          if _finite(summary.get("winrate")) else "無已判定局")
    lines = [
        f"[MatchReport] 共 {summary.get('total', 0)} 局：勝 {summary.get('win', 0)} / "
        f"敗 {summary.get('lose', 0)} / 未判定 {summary.get('unknown', 0)}，"
        f"已判定勝率 {wr}",
    ]
    if summary.get("avg_final_turn") is not None:
        lines.append(f"[MatchReport] 平均結束回合 {summary['avg_final_turn']}")
    lines.append("[MatchReport] 對手構築分布（top1 推斷）：")
    archs = summary.get("opp_archetypes")
    for item in archs if isinstance(archs, (list, tuple)) else []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            lines.append(f"  {item[0]}: {item[1]} 局")
    if isinstance(summary.get("recognition"), dict) and summary["recognition"]:
        conf = "、".join(f"{k} {v}" for k, v in
                         sorted(summary.get("recognition").items()))
        lines.append(f"[MatchReport] 辨識信心累計：{conf}")
    if summary.get("analysis_avg_ms") is not None:
        lines.append(f"[MatchReport] Alt+S 平均耗時 "
                     f"{summary['analysis_avg_ms']}ms")
    if bad_lines:
        lines.append(f"[MatchReport] 警告：跳過 {bad_lines} 行損壞紀錄")
    return "\n".join(lines)


def run_match_report(path: str = None) -> dict:
    records, bad = load_match_records(path)
    summary = summarize_matches(records)
    print(format_match_report(summary, bad))
    return summary
