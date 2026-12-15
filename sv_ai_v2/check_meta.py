"""主流構築更新檢查工具（Step 35B）。

純本地檢查，不連網、不臆測現行環境：只依 meta_decks/*.txt
檔頭記載的蒐集日期與來源 URL、牌表張數，以及本機
data/meta_archetypes.json 的 deck_ids 填寫狀態，判斷構築
是否過期或不完整，並給出下一步建議（重新蒐集 / 重跑
build-meta）。天數僅代表距檔頭蒐集日多久，不代表環境
是否已變動——是否需要更新仍須人工查證來源頁。

判定門檻：
- 蒐集後超過 30 天：警告過期，建議重新蒐集確認。
- 蒐集後超過 60 天：強烈警告，強烈建議重新蒐集後
  再重跑 build-meta（舊牌表對應出的 deck_ids 一併過期）。
- 每套須恰為 40 張；無蒐集日期 / 日期在未來 / 有無法
  解析的行，皆列為問題，不靜默放行。
- data/meta_archetypes.json 若存在，每套 deck_ids 須填滿
  40 張（非空、無 null/空字串），且構築名稱須與
  meta_decks/*.txt 對得上；缺檔或未填滿建議重跑
  python main.py --mode build-meta。

用法：python main.py --mode check-meta [--check-date YYYY-MM-DD]
      或 python check_meta.py [--check-date YYYY-MM-DD]
--check-date 指定「今天」以便重現檢查結果（預設本機日期）。
離開碼：全部正常 0；有警告/過期/不完整 1。
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import date

WARN_DAYS = 30
STALE_DAYS = 60
EXPECTED_DECK_SIZE = 40

_DATE_RE = r"(\d{4})-(\d{1,2})-(\d{1,2})"
# 蒐集日期寫法（依優先序）：「2026-12-12 蒐集」、
# 「蒐集日期: 2026-12-12」「蒐集日 2026-12-12」等。
_COLLECTED_PATTERNS = [
    re.compile(_DATE_RE + r"\s*(?:蒐集|收集)"),
    re.compile(r"(?:蒐集|收集)(?:日期|日)?\s*[:：]?\s*" + _DATE_RE),
]
_URL_RE = re.compile(r"https?://[^\s）)]+")
_NAME_RE = re.compile(
    r"^(?:牌組名稱|deck(?:\s*name)?)\s*[:：]\s*(.+)$", re.I)
# 與 module_3_belief_tracker.parse_deck_text 相同的數量寫法，
# 但此處不需 cards.json、只數張數，故不 import 該模組
# （避免連帶載入感知/資料庫相依，維持純本地輕量檢查）。
_DECK_LINE_PATTERNS = [
    re.compile(r"^(.+?)\s*[x×*]\s*(\d{1,2})\s*張?$", re.I),
    re.compile(r"^(.+?)\s+(\d{1,2})\s*張$"),
    re.compile(r"^(\d{1,2})\s*[x×*]\s*(.+)$", re.I),
    re.compile(r"^(\d{1,2})\s+(.+)$"),
]


def _to_date(match):
    """regex 三個群組 -> date；非法日期（如 2026-13-40）回 None。"""
    try:
        return date(int(match.group(1)), int(match.group(2)),
                    int(match.group(3)))
    except (ValueError, AttributeError):
        return None


def parse_deck_header(text):
    """解析檔頭註解，回傳 {collected_date, source_url}。

    collected_date 為 date 或 None。只認明示「蒐集」的日期，
    不把說明行裡的來源頁更新日誤當蒐集日；唯一例外是
    第一行註解本身帶日期但未寫蒐集字樣時，視為檔頭日期。
    明示蒐集但日期非法（如 2026-13-40）回 None 並由呼叫端
    列為問題，不退而猜其他日期。
    """
    comments = [ln.strip().lstrip("#").strip()
                for ln in str(text or "").splitlines()
                if ln.strip().startswith("#")]
    collected = None
    for pat in _COLLECTED_PATTERNS:
        for line in comments:
            m = pat.search(line)
            if m:
                collected = _to_date(m)
                break
        if collected is not None:
            break
        # 命中蒐集字樣但日期非法：不繼續猜，交呼叫端警告。
        if any(pat.search(line) for line in comments):
            break
    if collected is None and comments:
        # 第一行註解的日期（且該行未明示蒐集，否則上面已處理）
        if not any(p.search(comments[0])
                   for p in _COLLECTED_PATTERNS):
            m = re.search(_DATE_RE, comments[0])
            if m:
                collected = _to_date(m)
    source_url = None
    for line in comments:
        if "來源" in line or "source" in line.lower():
            m = _URL_RE.search(line)
            if m:
                source_url = m.group(0)
                break
    if source_url is None:
        for line in comments:
            m = _URL_RE.search(line)
            if m:
                source_url = m.group(0)
                break
    return {"collected_date": collected, "source_url": source_url}


def parse_deck_counts(text):
    """數牌表張數（純函式，不需卡片庫）。

    回傳 {name, total, distinct, entries, no_qty_lines}：
    entries 為 [(卡名, 張數)]（同名合併、依出現順序）；
    無數量寫法的行依 import-deck 慣例視為 1 張，但列入
    no_qty_lines 提醒確認不是誤寫。
    """
    name = None
    counts = Counter()
    order = []
    no_qty_lines = []
    for raw in str(text or "").splitlines():
        line = raw.strip().strip(",，")
        if not line or line.startswith("#"):
            continue
        m = _NAME_RE.match(line)
        if m:
            name = m.group(1).strip()
            continue
        # Step 77：evolved 變體逐行尾註 card_id，不計入卡名
        line = re.sub(r"\s*#\s*card_id\s*[:：]\s*\d+\s*$", "",
                      line, flags=re.I)
        if not line:
            continue
        tokens = [t for t in re.split(r"[\s,，;；]+", line) if t]
        if tokens and all(t.isdigit() and len(t) >= 4
                           for t in tokens):
            for tok in tokens:  # 純 card_id 列表，每個 1 張
                if tok not in counts:
                    order.append(tok)
                counts[tok] += 1
            continue
        matched = False
        for i, pat in enumerate(_DECK_LINE_PATTERNS):
            m = pat.match(line)
            if not m:
                continue
            if i < 2:
                key, qty = m.group(1).strip(), int(m.group(2))
            else:
                qty, key = int(m.group(1)), m.group(2).strip()
            if key not in counts:
                order.append(key)
            counts[key] += qty
            matched = True
            break
        if not matched:
            no_qty_lines.append(line)
            if line not in counts:
                order.append(line)
            counts[line] += 1
    return {
        "name": name,
        "total": sum(counts.values()),
        "distinct": len(counts),
        "entries": [(k, counts[k]) for k in order],
        "no_qty_lines": no_qty_lines,
    }


def freshness_status(age_days):
    """距蒐集天數 -> fresh/warn/stale/unknown/future。

    超過 30 天警告、超過 60 天強烈警告（恰 30/60 天
    不跨門檻）。未來日期代表檔頭或本機日期有誤。
    """
    if age_days is None:
        return "unknown"
    if age_days < 0:
        return "future"
    if age_days > STALE_DAYS:
        return "stale"
    if age_days > WARN_DAYS:
        return "warn"
    return "fresh"


_STATUS_LABEL = {
    "ok": "正常",
    "warn": "警告：已過期",
    "stale": "強烈警告：嚴重過期",
    "error": "異常",
}


def check_deck_text(text, filename, today):
    """檢查單套牌表文字，回傳狀態 dict（純函式）。"""
    header = parse_deck_header(text)
    parsed = parse_deck_counts(text)
    collected = header["collected_date"]
    age = (today - collected).days if collected else None
    fresh = freshness_status(age)
    issues = []
    if collected is None:
        issues.append("檔頭缺蒐集日期（或日期非法），"
                      "無法判斷新舊，請補上「YYYY-MM-DD 蒐集」")
    elif fresh == "future":
        issues.append(f"蒐集日期 {collected.isoformat()} 在未來"
                      f"（距今天 {age} 天），請確認檔頭日期"
                      "或本機系統日期")
    elif fresh == "stale":
        issues.append(f"已蒐集 {age} 天（超過 {STALE_DAYS} 天），"
                      "強烈建議重新蒐集主流構築")
    elif fresh == "warn":
        issues.append(f"已蒐集 {age} 天（超過 {WARN_DAYS} 天），"
                      "建議重新蒐集確認是否仍為主流")
    if not header["source_url"]:
        issues.append("檔頭缺來源 URL，重新蒐集時無從回查原頁")
    if parsed["total"] != EXPECTED_DECK_SIZE:
        issues.append(f"牌表共 {parsed['total']} 張，"
                      f"須為 {EXPECTED_DECK_SIZE} 張")
    for line in parsed["no_qty_lines"]:
        issues.append(f"行「{line}」無數量寫法，已以 1 張計，"
                      "請確認不是誤寫")
    if parsed["total"] != EXPECTED_DECK_SIZE or collected is None \
            or fresh == "future":
        status = "error"
    elif fresh == "stale":
        status = "stale"
    elif issues:
        status = "warn"
    else:
        status = "ok"
    return {
        "file": filename,
        "name": parsed["name"] or filename,
        "collected_date": (collected.isoformat()
                           if collected else None),
        "age_days": age,
        "freshness": fresh,
        "source_url": header["source_url"],
        "total": parsed["total"],
        "distinct": parsed["distinct"],
        "status": status,
        "issues": issues,
    }


def _norm_name(name):
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def check_meta_archetypes(path, expected_names=None):
    """檢查 data/meta_archetypes.json（若存在）deck_ids 是否填滿。

    expected_names 為 meta_decks/*.txt 的構築名稱清單；
    提供時一併核對名稱是否對得上（缺套/多套代表 txt 已
    更新但未重跑 build-meta，或反之）。
    """
    result = {
        "path": path,
        "exists": os.path.isfile(path),
        "ok": False,
        "total_archetypes": 0,
        "filled": 0,
        "incomplete": [],
        "issues": [],
        "names": [],
    }
    if not result["exists"]:
        result["issues"].append(
            "data/meta_archetypes.json 不存在，belief/訓練將"
            "退回 fallback；請執行 python main.py --mode "
            "build-meta 建立")
        return result
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        result["issues"].append(
            f"data/meta_archetypes.json 讀取/解析失敗（{e}），"
            "請重跑 python main.py --mode build-meta 重建")
        return result
    if not isinstance(data, dict):
        result["issues"].append(
            "data/meta_archetypes.json 格式不符（應為 "
            "class_id -> 構築清單的 dict），請重跑 build-meta")
        return result
    for class_id in sorted(data, key=lambda k: str(k)):
        archs = data.get(class_id)
        if not isinstance(archs, list):
            result["issues"].append(
                f"class_id {class_id} 的值不是構築清單，"
                "請重跑 build-meta")
            continue
        for arch in archs:
            if not isinstance(arch, dict):
                result["issues"].append(
                    f"class_id {class_id} 有非 dict 構築項目，"
                    "請重跑 build-meta")
                continue
            name = arch.get("name") or f"(class {class_id} 未命名)"
            result["total_archetypes"] += 1
            result["names"].append(str(name))
            deck_ids = arch.get("deck_ids")
            if not isinstance(deck_ids, list) or not deck_ids:
                result["incomplete"].append({
                    "class_id": str(class_id), "name": str(name),
                    "deck_ids_count": 0,
                    "issue": "deck_ids 為空，尚未對應 card_id"})
                continue
            blank = sum(1 for d in deck_ids
                        if d is None or str(d).strip() == "")
            if blank:
                result["incomplete"].append({
                    "class_id": str(class_id), "name": str(name),
                    "deck_ids_count": len(deck_ids),
                    "issue": f"deck_ids 含 {blank} 個空值/null"})
            elif len(deck_ids) != EXPECTED_DECK_SIZE:
                result["incomplete"].append({
                    "class_id": str(class_id), "name": str(name),
                    "deck_ids_count": len(deck_ids),
                    "issue": f"deck_ids 共 {len(deck_ids)} 張，"
                             f"須填滿 {EXPECTED_DECK_SIZE} 張"})
            else:
                result["filled"] += 1
    if result["total_archetypes"] == 0:
        result["issues"].append(
            "data/meta_archetypes.json 內無任何構築，"
            "請重跑 build-meta")
    for inc in result["incomplete"]:
        result["issues"].append(
            f"構築「{inc['name']}」(class {inc['class_id']}) "
            f"{inc['issue']}，請重跑 build-meta")
    if expected_names:
        have = {_norm_name(n) for n in result["names"]}
        want = {_norm_name(n) for n in expected_names}
        for n in expected_names:
            if _norm_name(n) not in have:
                result["issues"].append(
                    f"meta_decks 構築「{n}」不在 "
                    "meta_archetypes.json 內（txt 已新增/改名？），"
                    "請重跑 build-meta")
        for n in result["names"]:
            if _norm_name(n) not in want:
                result["issues"].append(
                    f"meta_archetypes.json 構築「{n}」在 "
                    "meta_decks 無對應 txt（txt 已移除/改名？），"
                    "請重跑 build-meta")
    result["ok"] = not result["issues"]
    return result



def check_variant_decks(meta_decks_dir, today):
    """檢查 meta_decks/variants/**/*.txt 變體牌表（Step 38）。

    回傳 {total, decks:[check_deck_text 結果+archetype_slug],
    issues:[...]}。無 variants 目錄回 total=0（不視為異常，
    belief 以啟發式彈性位推估）；有檔案但張數/日期異常列
    issues，check_meta 整體 ok=False。
    """
    root = os.path.join(str(meta_decks_dir or ""), "variants")
    result = {"total": 0, "decks": [], "issues": []}
    if not os.path.isdir(root):
        return result
    paths = []
    for dirpath, _dirs, files in os.walk(root):
        for fname in sorted(files):
            if fname.lower().endswith(".txt") \
                    and not fname.startswith("_"):
                paths.append(os.path.join(dirpath, fname))
    for path in sorted(paths):
        rel = os.path.relpath(path, root)
        slug = rel.split(os.sep)[0] if os.sep in rel else \
            rel[:-4].split("__", 1)[0]
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            result["issues"].append(
                f"variant 牌表 {rel} 讀取失敗（{e}）")
            continue
        deck = check_deck_text(text, rel, today)
        deck["archetype_slug"] = slug
        result["decks"].append(deck)
        result["total"] += 1
        for issue in deck["issues"]:
            result["issues"].append(
                f"variant [{rel}] {issue}")
    return result


def _default_paths():
    """預設路徑：優先 config（frozen/exe 旁基準），失敗退回
    本檔案所在目錄推導，維持 check_meta 可獨立執行。"""
    try:
        from config import META_ARCHETYPES_PATH, resource_path
        return resource_path("meta_decks"), META_ARCHETYPES_PATH
    except Exception:
        base = os.path.dirname(os.path.abspath(__file__))
        return (os.path.join(base, "meta_decks"),
                os.path.join(base, "data", "meta_archetypes.json"))


def check_meta(meta_decks_dir=None, archetypes_path=None, today=None):
    """執行完整本地檢查，回傳 report dict（不印出、不連網）。"""
    default_dir, default_arch = _default_paths()
    meta_decks_dir = meta_decks_dir or default_dir
    archetypes_path = archetypes_path or default_arch
    today = today or date.today()
    decks = []
    dir_issues = []
    if not os.path.isdir(meta_decks_dir):
        dir_issues.append(
            f"找不到 meta_decks 目錄：{meta_decks_dir}，"
            "請確認已 git pull 更新到最新版")
    else:
        files = sorted(f for f in os.listdir(meta_decks_dir)
                       if f.lower().endswith(".txt"))
        if not files:
            dir_issues.append(
                f"meta_decks 目錄內無構築 txt：{meta_decks_dir}")
        for fname in files:
            path = os.path.join(meta_decks_dir, fname)
            try:
                with open(path, "r", encoding="utf-8-sig") as f:
                    text = f.read()
            except (OSError, UnicodeDecodeError) as e:
                decks.append({
                    "file": fname, "name": fname,
                    "collected_date": None, "age_days": None,
                    "freshness": "unknown", "source_url": None,
                    "total": 0, "distinct": 0, "status": "error",
                    "issues": [f"讀取失敗（{e}），"
                               "請確認檔案為 UTF-8"]})
                continue
            decks.append(check_deck_text(text, fname, today))
    archetypes = check_meta_archetypes(
        archetypes_path,
        expected_names=[d["name"] for d in decks] or None)
    variants = check_variant_decks(meta_decks_dir, today)
    summary = Counter(d["status"] for d in decks)
    recommendations = []
    stale = [d for d in decks if d["status"] == "stale"]
    warn = [d for d in decks if d["status"] == "warn"]
    error = [d for d in decks if d["status"] == "error"]
    if stale:
        recommendations.append(
            f"{len(stale)} 套構築蒐集超過 {STALE_DAYS} 天："
            "強烈建議重新蒐集現行主流構築（更新 meta_decks/*.txt "
            "檔頭日期與來源），完成後重跑 "
            "python main.py --mode build-meta")
    if warn:
        recommendations.append(
            f"{len(warn)} 套構築蒐集超過 {WARN_DAYS} 天或有小問題："
            "建議回來源頁確認是否仍為主流，必要時重新蒐集，"
            "更新後重跑 python main.py --mode build-meta")
    if error:
        recommendations.append(
            f"{len(error)} 套構築異常（張數不為 "
            f"{EXPECTED_DECK_SIZE} / 缺蒐集日期 / 日期在未來）："
            "先修正 meta_decks/*.txt，再重跑 build-meta")
    if dir_issues:
        recommendations.append(
            "meta_decks 目錄異常：先 git pull（或雙擊 update.bat）"
            "確認構築檔齊全，再重跑 check-meta")
    if not archetypes["ok"]:
        recommendations.append(
            "data/meta_archetypes.json 缺失或 deck_ids 未填滿："
            "執行 python main.py --mode build-meta "
            "（只用本機資料可加 --offline）")
    if variants["issues"]:
        recommendations.append(
            "variant 變體牌表有異常（見上）：修正 "
            "meta_decks/variants/ 後重跑 build-meta 合併")
    elif variants["total"] == 0:
        recommendations.append(
            "尚無 variant 變體牌表：belief 以啟發式彈性位模型"
            "推估變體不確定性；將同 archetype 的其他構築放入 "
            "meta_decks/variants/<slug>/*.txt 後重跑 build-meta，"
            "可升級為 empirical inclusion 頻率")
    ok = (bool(decks) and not dir_issues
          and all(d["status"] == "ok" for d in decks)
          and archetypes["ok"] and not variants["issues"])
    if ok:
        recommendations.append(
            "構築新鮮且 deck_ids 已填滿，無需更新；"
            f"建議最遲於蒐集後 {WARN_DAYS} 天再跑一次 check-meta")
    return {
        "today": today.isoformat(),
        "meta_decks_dir": meta_decks_dir,
        "decks": decks,
        "dir_issues": dir_issues,
        "archetypes": archetypes,
        "variants": variants,
        "summary": {
            "total": len(decks),
            "ok": summary.get("ok", 0),
            "warn": summary.get("warn", 0),
            "stale": summary.get("stale", 0),
            "error": summary.get("error", 0),
        },
        "recommendations": recommendations,
        "ok": ok,
    }


def _display_width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
               for c in str(text))


def _pad(text, width):
    text = str(text)
    return text + " " * max(0, width - _display_width(text))


def format_check_meta_report(report):
    """report -> 人讀狀態表 + 問題清單 + 建議（純函式）。"""
    lines = [
        f"主流構築更新檢查（{report['today']}，純本地檢查、"
        "未連網；天數僅依檔頭蒐集日期，"
        "不代表現行環境是否已變動）",
        f"meta_decks：{report['meta_decks_dir']}",
        "",
    ]
    decks = report["decks"]
    if decks:
        rows = []
        for d in decks:
            rows.append([
                d["file"], d["name"],
                d["collected_date"] or "（缺）",
                ("—" if d["age_days"] is None
                 else f"{d['age_days']} 天"),
                f"{d['total']}/{EXPECTED_DECK_SIZE} 張",
                _STATUS_LABEL.get(d["status"], d["status"]),
            ])
        header = ["檔案", "構築", "蒐集日期", "距今天數",
                  "張數", "狀態"]
        widths = [max(_display_width(r[i]) for r in [header] + rows)
                  for i in range(len(header))]
        lines.append(" | ".join(_pad(h, widths[i])
                                 for i, h in enumerate(header)))
        lines.append("-+-".join("-" * w for w in widths))
        for r in rows:
            lines.append(" | ".join(_pad(c, widths[i])
                                     for i, c in enumerate(r)))
        lines.append("")
        for d in decks:
            if d["issues"]:
                lines.append(f"[{d['file']}] {d['name']}")
                for issue in d["issues"]:
                    lines.append(f"  - {issue}")
                if d["source_url"]:
                    lines.append(f"  來源：{d['source_url']}")
    for issue in report["dir_issues"]:
        lines.append(f"- {issue}")
    arch = report["archetypes"]
    lines.append("")
    if arch["exists"]:
        lines.append(
            f"data/meta_archetypes.json：存在，共 "
            f"{arch['total_archetypes']} 套，deck_ids 填滿 "
            f"{arch['filled']} 套"
            + ("（正常）" if arch["ok"] else "（有問題）"))
    else:
        lines.append("data/meta_archetypes.json：不存在")
    for issue in arch["issues"]:
        lines.append(f"  - {issue}")
    variants = report.get("variants") or {"total": 0, "issues": []}
    lines.append("")
    if variants.get("total"):
        slugs = sorted({d.get("archetype_slug", "?")
                        for d in variants.get("decks", [])})
        lines.append(
            f"variant 變體牌表：共 {variants['total']} 份"
            f"（archetype：{'、'.join(slugs)}）")
    else:
        lines.append(
            "variant 變體牌表：0 份（belief 以啟發式彈性位"
            "推估，見 meta_decks/variants/README.md）")
    for issue in variants.get("issues", []):
        lines.append(f"  - {issue}")
    s = report["summary"]
    lines.append("")
    lines.append(
        f"彙總：共 {s['total']} 套，正常 {s['ok']}、"
        f"警告 {s['warn']}、強烈警告 {s['stale']}、"
        f"異常 {s['error']}；meta_archetypes "
        + ("正常" if arch["ok"] else "待處理"))
    lines.append("建議：")
    for rec in report["recommendations"]:
        lines.append(f"  - {rec}")
    return "\n".join(lines)


def run_check_meta(meta_decks_dir=None, archetypes_path=None,
                   today=None):
    """執行檢查並印出報告，回傳 report dict。"""
    report = check_meta(meta_decks_dir=meta_decks_dir,
                        archetypes_path=archetypes_path,
                        today=today)
    print(format_check_meta_report(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="主流構築更新檢查（純本地、不連網）")
    parser.add_argument("--check-date", default=None,
                        help="指定「今天」YYYY-MM-DD"
                             "（預設本機日期；供重現檢查）")
    parser.add_argument("--meta-decks-dir", default=None,
                        help="meta_decks 目錄（預設程式目錄旁）")
    parser.add_argument("--meta-archetypes", default=None,
                        help="meta_archetypes.json 路徑"
                             "（預設 data/meta_archetypes.json）")
    args = parser.parse_args(argv)
    today = None
    if args.check_date:
        try:
            today = date.fromisoformat(args.check_date)
        except ValueError:
            print(f"[CheckMeta] --check-date 格式須為 "
                  f"YYYY-MM-DD：{args.check_date}")
            return 2
    report = run_check_meta(meta_decks_dir=args.meta_decks_dir,
                            archetypes_path=args.meta_archetypes,
                            today=today)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
