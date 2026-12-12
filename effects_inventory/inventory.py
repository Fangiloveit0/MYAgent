#!/usr/bin/env python3
"""Step72C：effects needs_llm 盤點（合成語料擴大至 332 例）。

以合成中文語料 corpus.json 跑 compile_with_local_heuristic，
統計 needs_llm 比例、exact/approx/flagged 分類、未覆蓋句式排行、
靜默誤解析（應標未標）與過度標記，輸出 results.json 與 REPORT.md。

用法：python3 inventory.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
COMPILER_DIR = os.path.join(HERE, "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(COMPILER_DIR))

try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    # 本 VM 無 pydantic；編譯器只用 BaseModel/Field 定義 schema，
    # 規則式路徑不依賴驗證，故注入最小 stub 讓 import 成功。
    import types
    stub = types.ModuleType("pydantic")

    class _BaseModel:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

        def model_dump(self):
            return dict(self.__dict__)

    def _field(default=None, default_factory=None, description=""):
        return default_factory() if default_factory else default

    stub.BaseModel = _BaseModel
    stub.Field = _field
    sys.modules["pydantic"] = stub

from compile_effects_llm import compile_with_local_heuristic, _COMPLEX_MARKERS  # noqa: E402


def outcome(entry, flagged):
    if entry["expect_flag"] and flagged:
        return "correctly_flagged"
    if entry["expect_flag"] and not flagged:
        return "silent_misparse"
    if not entry["expect_flag"] and flagged:
        return "over_flagged"
    return "ok_parsed"


def main():
    with open(os.path.join(HERE, "corpus.json"), encoding="utf-8") as f:
        entries = json.load(f)["entries"]

    rows = []
    for e in entries:
        c = compile_with_local_heuristic(e["text"])
        acts = [a for br in c["branches"] for a in br["actions"]]
        rows.append({
            **e,
            "needs_llm": c["needs_llm"],
            "outcome": outcome(e, c["needs_llm"]),
            "target_mode": c["target_mode"],
            "keywords": c["keywords"],
            "branches": c["branches"],
            "action_types": [a["action_type"] for a in acts],
            "unparsed_segments": c["unparsed_segments"],
            "complex_markers_hit": [m for m in _COMPLEX_MARKERS if m in e["text"]],
        })

    total = len(rows)
    flagged = [r for r in rows if r["needs_llm"]]
    by_outcome = Counter(r["outcome"] for r in rows)
    by_schema = {}
    for schema in ("exact", "approx", "gap"):
        sub = [r for r in rows if r["schema"] == schema]
        n_flag = sum(r["needs_llm"] for r in sub)
        by_schema[schema] = {
            "n": len(sub),
            "needs_llm": n_flag,
            "coverage": (1 - n_flag / len(sub)) if sub else None,
        }

    cat_stats = defaultdict(lambda: {"n": 0, "needs_llm": 0, "silent": 0})
    for r in rows:
        s = cat_stats[r["cat"]]
        s["n"] += 1
        s["needs_llm"] += r["needs_llm"]
        s["silent"] += r["outcome"] == "silent_misparse"
    ranking = sorted(
        ({"cat": k, **v, "uncovered_rate": v["needs_llm"] / v["n"]}
         for k, v in cat_stats.items()),
        key=lambda x: (-x["needs_llm"], -x["uncovered_rate"], x["cat"]))

    stats = {
        "total": total,
        "needs_llm": len(flagged),
        "needs_llm_rate": len(flagged) / total,
        "coverage": 1 - len(flagged) / total,
        "by_outcome": dict(by_outcome),
        "by_schema": by_schema,
        "category_ranking": ranking,
        "flagged_with_partial_actions": sum(1 for r in flagged if r["action_types"]),
        "flagged_no_actions": sum(1 for r in flagged if not r["action_types"]),
        "approx_count": sum(1 for r in rows if r["schema"] == "approx"),
        "exact_count": sum(1 for r in rows
                           if r["schema"] == "exact" and not r["needs_llm"]),
        "silent_ids": [r["id"] for r in rows
                       if r["outcome"] == "silent_misparse"],
        "over_flagged_ids": [r["id"] for r in rows
                             if r["outcome"] == "over_flagged"],
        "step72c_new": sum(1 for r in rows if r.get("src") == "step72c"),
        "action_type_dist": dict(Counter(
            a for r in rows for a in r["action_types"]).most_common()),
        "trigger_dist": dict(Counter(
            br["trigger"] for r in rows for br in r["branches"]).most_common()),
        "condition_dist": dict(Counter(
            br["condition_type"] for r in rows for br in r["branches"]).most_common()),
        "complex_marker_hits": dict(Counter(
            m for r in rows for m in r["complex_markers_hit"]).most_common()),
    }

    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "rows": rows}, f, ensure_ascii=False, indent=2)

    silent = [r for r in rows if r["outcome"] == "silent_misparse"]
    over = [r for r in rows if r["outcome"] == "over_flagged"]

    def pct(x):
        return f"{x:.1%}"

    lines = [
        "# Step72C effects needs_llm 盤點（合成語料 332 例）",
        "",
        f"- 語料：合成中文技能文字 {total} 例（`corpus.json`，模仿 WB 卡面句式，"
        "非真實卡表；類別件數為設計配比，不代表實卡盛行率）",
        "- 編譯器：`../sv_ai_v2/compile_effects_llm.py` 的 `compile_with_local_heuristic`",
        "- 對照：Step70 語料 222 例 needs_llm 8、靜默 0、過度標記 0；Step72C 新增 110 例對抗性句式（src=step72c）後之統計如下，靜默/過度標記為本輪新發現，待編譯器修正（本輪不改編譯器）",
        f"- 分類：exact（完整解析）{stats['exact_count']}、approx（文件化近似）"
        f"{stats['approx_count']}、needs_llm {len(flagged)}；"
        "approx 不計入 exact，覆蓋率含 approx 須連同此行解讀",
        f"- **覆蓋率（未標 needs_llm）：{total - len(flagged)}/{total} = {pct(stats['coverage'])}**；"
        f"needs_llm {len(flagged)} 例（{pct(stats['needs_llm_rate'])}）",
        f"- 結果分類：正確解析 {by_outcome.get('ok_parsed', 0)}、"
        f"正確標記 {by_outcome.get('correctly_flagged', 0)}、"
        f"**靜默誤解析（應標未標）{by_outcome.get('silent_misparse', 0)}**、"
        f"過度標記 {by_outcome.get('over_flagged', 0)}",
        f"- needs_llm 中仍抽出部分 actions 者 {stats['flagged_with_partial_actions']} 例"
        "（sim 會執行這些部分效果，需留意 choose/條件類的「全執行」風險），"
        f"完全無 actions 者 {stats['flagged_no_actions']} 例",
        "",
        "## 依 schema 可表達程度",
        "",
        "| schema | 例數 | needs_llm | 覆蓋率 |",
        "|---|---|---|---|",
    ]
    for schema, label in (("exact", "exact（完整可表達）"),
                          ("approx", "approx（文件化近似）"),
                          ("gap", "gap（無法表達，應標 needs_llm）")):
        if by_schema[schema]["n"] == 0:
            continue
        s = by_schema[schema]
        lines.append(f"| {label} | {s['n']} | {s['needs_llm']} | {pct(s['coverage'])} |")
    lines += [
        "",
        "解讀：approx 為已支援但語意經文件化近似且主效果保留（計數器/"
        "choose 啟發式/佔位身材等）；gap 被標記是正確行為，真正的問題"
        "是其中未被標記的靜默誤解析（整段遺失/錯邊/錯觸發/錯 metric）。",
        "",
        "## 未覆蓋句式類型排行（needs_llm 件數）",
        "",
        "| 類型 | 例數 | needs_llm | 未覆蓋率 | 其中靜默誤解析 |",
        "|---|---|---|---|---|",
    ]
    for r in ranking:
        lines.append(f"| {r['cat']} | {r['n']} | {r['needs_llm']} | "
                     f"{pct(r['uncovered_rate'])} | {r['silent']} |")

    lines += ["", f"## 靜默誤解析清單（{len(silent)} 例，最危險：sim 會照錯誤語意執行）", ""]
    for r in silent:
        lines.append(f"- `{r['id']}` [{r['cat']}/{r['schema']}] {r['text']}"
                     f" → actions={r['action_types'] or '無'}"
                     f" target={r['target_mode']} keywords={r['keywords']}"
                     + (f"；{r['note']}" if r.get("note") else ""))
    lines += ["", f"## 過度標記清單（{len(over)} 例）", ""]
    lines += [f"- `{r['id']}` [{r['cat']}] {r['text']}" for r in over] or ["- 無"]

    lines += [
        "",
        "## 分布",
        "",
        f"- action_types：{stats['action_type_dist']}",
        f"- triggers：{stats['trigger_dist']}",
        f"- conditions：{stats['condition_dist']}",
        f"- _COMPLEX_MARKERS 命中：{stats['complex_marker_hits']}",
        "",
        "## Step72C 結論與剩餘缺口",
        "",
        "- 本輪僅擴大語料與盤點，不改編譯器；靜默誤解析與過度標記"
        "清單如上，供主代理排修正優先序（靜默優先：未知觸發誤歸"
        "fanfare、條件/捨棄/融合段遺失、敵我 metric 誤映射、"
        "choose-2/else/雙門檻合併）。",
        "- 仍正確標 needs_llm（不臆測）：激奏/結晶替代形態、紋章/"
        "倒數、沉默、交換手牌、具名 token 身材未知、X 依未支援"
        "數量來源等——需 schema 擴充或 LLM 補編譯。真實最新 6 彈"
        "覆蓋率以 Nai 本機重新 crawl 後 compile 的 "
        "effects_audit_report.txt 為準；合成語料類別配比不代表實卡盛行率。",
    ]

    with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"total={total} needs_llm={len(flagged)} coverage={stats['coverage']:.1%} "
          f"outcomes={dict(by_outcome)}")
    print("ranking:", [(r["cat"], r["needs_llm"], r["n"], r["silent"]) for r in ranking])
    print("silent:", stats["silent_ids"])
    print("over_flagged:", stats["over_flagged_ids"])


if __name__ == "__main__":
    main()
