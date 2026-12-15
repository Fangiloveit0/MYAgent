# -*- coding: utf-8 -*-
"""Step82 追加：實戰卡牌辨識準確度評測。

Nai 指示：模型最終要實際上場打牌用，卡牌辨識準確度
一併確認。辨識錯誤（手牌/場上認錯卡）會直接污染
Alt+S 建議與記牌器，準確度必須以真實對局截圖量測，
不能用合成圖或信心分佈自我感覺良好。

用法：準備標註清單 manifest JSON（截圖路徑相對 manifest
所在目錄；expected 填 card_id，或卡名中/日文皆可）：

    {"samples": [
      {"image": "shots/game1.png",
       "hand": ["10461210", "好奇的探鼠"],
       "my_board": ["..."], "opp_board": ["..."]}
    ]}

    python recognition_audit.py --manifest data/recognition_manifest.json
    python main.py --mode recognition-audit \
        --audit-manifest data/recognition_manifest.json

評測走與 live 完全相同的辨識路徑（ScreenPerception.
diagnose_hand_cards 手牌卡名 OCR+pHash 雙證據、
detect_board_boxes + identify_board_slot 場上 pHash+
攻防消歧），逐區（手牌/我方場/對手場）計算：
- 逐格準確率（位置對齊，live 建議依賴位置）
- 張數判定正確率（手牌張數/場上隻數）
- 未辨識率（unknown_hand / None）
- 混淆對（預期→誤認）與信心等級別準確率
- 整體準確率 Wilson 95% 信賴區間；樣本太少明示
  統計力不足，不宣稱已確認準確度。

誠實邊界：本工具量測的是「標註截圖集」上的辨識率；
沒有 Nai 本機真實對局截圖與標註，就沒有實測數字。
報告寫入 data/recognition_audit_report.txt。
"""
import argparse
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime

from config import DATA_DIR

MANIFEST_PATH = os.path.join(DATA_DIR, "recognition_manifest.json")
REPORT_PATH = os.path.join(DATA_DIR, "recognition_audit_report.txt")
ZONES = ("hand", "my_board", "opp_board")
ZONE_LABELS = {"hand": "手牌", "my_board": "我方場上",
               "opp_board": "對手場上"}
UNKNOWN_IDS = {None, "", "unknown_hand", "unknown"}


def _norm_id(value) -> str:
    if isinstance(value, dict):
        value = value.get("id") or value.get("card_id") \
            or value.get("name") or ""
    return str(value or "").strip()


def load_manifest(path: str = MANIFEST_PATH) -> list:
    """讀標註清單，回傳 [{image, hand, my_board, opp_board}]。

    image 路徑相對 manifest 目錄解析為絕對路徑。格式錯誤
    raise ValueError 明示，不靜默跳過樣本灌水準確率。
    """
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    samples = data.get("samples") if isinstance(data, dict) else data
    if not isinstance(samples, list) or not samples:
        raise ValueError("manifest 需含非空 samples 清單")
    base = os.path.dirname(os.path.abspath(path))
    result = []
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict) or not sample.get("image"):
            raise ValueError(f"manifest 第 {i} 筆缺 image")
        image = str(sample["image"])
        if not os.path.isabs(image):
            image = os.path.join(base, image)
        entry = {"image": image}
        for zone in ZONES:
            expected = sample.get(zone)
            if expected is None:
                entry[zone] = None  # 未標註此區，不評測
            elif isinstance(expected, list):
                entry[zone] = [_norm_id(x) for x in expected]
            else:
                raise ValueError(
                    f"manifest 第 {i} 筆 {zone} 須為清單")
        result.append(entry)
    return result


def resolve_expected_ids(samples, cards: dict) -> list:
    """把標註中的卡名（中/日）解析為 card_id（純函式）。

    已是 card_id（在卡池中或純數字）原樣保留；卡名以
    name/name_ja/card_name 對照，同名多版本無法消歧時
    保留卡名原文並標 unresolved，評測時計為標註問題
    而非辨識錯誤（不冤枉辨識、也不灌水）。
    """
    name_index = {}
    for cid, card in (cards or {}).items():
        if not isinstance(card, dict):
            continue
        for key in ("name", "name_ja", "card_name"):
            name = str(card.get(key) or "").strip()
            if name:
                name_index.setdefault(name, set()).add(str(cid))
    resolved = []
    for sample in samples:
        entry = dict(sample)
        unresolved = []
        for zone in ZONES:
            if entry.get(zone) is None:
                continue
            ids = []
            for value in entry[zone]:
                if value in (cards or {}) or value.isdigit():
                    ids.append(value)
                elif len(name_index.get(value, ())) == 1:
                    ids.append(next(iter(name_index[value])))
                else:
                    ids.append(value)
                    unresolved.append(value)
            entry[zone] = ids
        entry["unresolved_labels"] = unresolved
        resolved.append(entry)
    return resolved


def score_zone(expected, predicted) -> dict:
    """單區逐格評分（純函式）：位置對齊為主指標。

    predicted 元素可為 id 字串或 {id, confidence, method}。
    total 取 max(預期, 預測) 張數，多報/漏報都計錯。
    """
    expected = [_norm_id(x) for x in (expected or [])]
    pred_ids, pred_meta = [], []
    for item in predicted or []:
        pred_ids.append(_norm_id(item))
        pred_meta.append(item if isinstance(item, dict) else {})
    total = max(len(expected), len(pred_ids))
    correct = sum(1 for i in range(min(len(expected), len(pred_ids)))
                  if expected[i] == pred_ids[i]
                  and pred_ids[i] not in UNKNOWN_IDS)
    unknown = sum(1 for pid in pred_ids if pid in UNKNOWN_IDS)
    confusions = []
    for i in range(total):
        exp = expected[i] if i < len(expected) else "(無)"
        got = pred_ids[i] if i < len(pred_ids) else "(漏報)"
        if exp != got:
            confusions.append((exp, got))
    by_confidence = {}
    for i, meta in enumerate(pred_meta):
        conf = str(meta.get("confidence") or "unknown")
        bucket = by_confidence.setdefault(
            conf, {"correct": 0, "total": 0})
        bucket["total"] += 1
        if i < len(expected) and expected[i] == pred_ids[i]:
            bucket["correct"] += 1
    return {
        "correct": correct, "total": total,
        "accuracy": correct / total if total else None,
        "count_exact": len(expected) == len(pred_ids),
        "unknown": unknown,
        "confusions": confusions,
        "by_confidence": by_confidence,
    }


def wilson_interval(correct: int, total: int, z: float = 1.96):
    """Wilson 95% 信賴區間（純函式），小樣本不假裝精確。"""
    if total <= 0:
        return (None, None)
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(
        p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def evaluate_predictions(samples) -> dict:
    """彙總評測（純函式）：samples 每筆含 expected 區與
    predicted 區（{zone}_pred）。未標註區（None）不計。"""
    zones = {zone: {"correct": 0, "total": 0, "unknown": 0,
                    "count_exact": 0, "count_total": 0,
                    "confusions": Counter(),
                    "by_confidence": {}}
             for zone in ZONES}
    unresolved = 0
    for sample in samples:
        unresolved += len(sample.get("unresolved_labels") or [])
        for zone in ZONES:
            expected = sample.get(zone)
            if expected is None:
                continue
            score = score_zone(expected,
                               sample.get(f"{zone}_pred") or [])
            agg = zones[zone]
            agg["correct"] += score["correct"]
            agg["total"] += score["total"]
            agg["unknown"] += score["unknown"]
            agg["count_total"] += 1
            agg["count_exact"] += 1 if score["count_exact"] else 0
            agg["confusions"].update(score["confusions"])
            for conf, bucket in score["by_confidence"].items():
                target = agg["by_confidence"].setdefault(
                    conf, {"correct": 0, "total": 0})
                target["correct"] += bucket["correct"]
                target["total"] += bucket["total"]
    total_correct = sum(z["correct"] for z in zones.values())
    total = sum(z["total"] for z in zones.values())
    for agg in zones.values():
        agg["accuracy"] = (agg["correct"] / agg["total"]
                           if agg["total"] else None)
        agg["confusions"] = agg["confusions"].most_common(20)
    low, high = wilson_interval(total_correct, total)
    return {
        "samples": len(samples),
        "zones": zones,
        "overall_correct": total_correct,
        "overall_total": total,
        "overall_accuracy": (total_correct / total
                             if total else None),
        "wilson95": (low, high),
        "unresolved_labels": unresolved,
        "sufficient": len(samples) >= 20 and total >= 100,
    }


def predict_frame(perception, frame) -> dict:
    """以 live 相同辨識路徑預測一幀（手牌+雙方場上）。"""
    hand_pred = []
    for entry in perception.diagnose_hand_cards(frame):
        card = entry.get("card") or {}
        hand_pred.append({
            "id": card.get("id") or "unknown_hand",
            "confidence": entry.get("confidence") or "unknown",
            "method": entry.get("method") or "unknown",
        })
    result = {"hand_pred": hand_pred}
    for zone, side in (("my_board", "my"), ("opp_board", "opp")):
        pred = []
        for box in perception.detect_board_boxes(frame, side):
            slot = perception._crop(frame, box)
            card, _atk, _hp = perception.identify_board_slot(slot)
            pred.append({
                "id": (card or {}).get("id") or "unknown",
                "confidence": (card or {}).get(
                    "id_confidence", "unknown"),
                "method": (card or {}).get("id_method", "board"),
            })
        result[f"{zone}_pred"] = pred
    return result


def _pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def format_audit_report(result, meta=None) -> str:
    meta = meta or {}
    lines = [
        "sv_ai_v2 實戰卡牌辨識準確度報告（Step82）",
        f"產生時間：{meta.get('generated_at', '-')}",
        f"標註截圖：{result['samples']} 張"
        f"（{meta.get('manifest_path', MANIFEST_PATH)}）",
        f"整體逐格準確率：{_pct(result['overall_accuracy'])}"
        f"（{result['overall_correct']}/{result['overall_total']}，"
        f"Wilson 95% CI {_pct(result['wilson95'][0])}–"
        f"{_pct(result['wilson95'][1])}）",
    ]
    if not result["sufficient"]:
        lines.append(
            "警告：樣本不足（建議 >=20 張截圖且 >=100 張卡），"
            "此數字統計力不足，不可宣稱已確認實戰準確度。")
    if result["unresolved_labels"]:
        lines.append(
            f"警告：{result['unresolved_labels']} 個標註卡名"
            "無法唯一對應 card_id（同名多版本/不在卡池），"
            "請改填 card_id 後重跑。")
    for zone in ZONES:
        agg = result["zones"][zone]
        if not agg["total"] and not agg["count_total"]:
            continue
        lines += [
            "",
            f"[{ZONE_LABELS[zone]}] 逐格準確率 "
            f"{_pct(agg['accuracy'])}"
            f"（{agg['correct']}/{agg['total']}）、"
            f"張數判定正確 {agg['count_exact']}/"
            f"{agg['count_total']}、未辨識 {agg['unknown']} 格",
        ]
        for conf in sorted(agg["by_confidence"]):
            bucket = agg["by_confidence"][conf]
            acc = (bucket["correct"] / bucket["total"]
                   if bucket["total"] else None)
            lines.append(
                f"  信心 {conf}: {_pct(acc)}"
                f"（{bucket['correct']}/{bucket['total']}）")
        if agg["confusions"]:
            lines.append("  混淆（預期→誤認，次數）：")
            for (exp, got), count in agg["confusions"]:
                lines.append(f"    {exp} → {got} ×{count}")
    lines += [
        "",
        "說明：逐格位置對齊計分（多報/漏報/未辨識皆計錯），"
        "與 live Alt+S/記牌器實際使用方式一致；準確率只代表"
        "此標註截圖集，換解析度/視窗模式需重新量測。",
    ]
    return "\n".join(lines) + "\n"


def _default_perception_factory():
    from module_1_database import CardDatabase
    from module_3_belief_tracker import (
        OpponentBeliefTracker, PlayerDeckManager)
    from module_5_perception import ScreenPerception
    db = CardDatabase()
    if not db.cards:
        raise RuntimeError(
            "本機 cards.json 為空，請先 crawl+compile 再評測辨識")
    perception = ScreenPerception(
        db, PlayerDeckManager(db), OpponentBeliefTracker(db))
    return perception, db.cards


def _default_image_loader(path):
    import cv2
    import numpy as np
    # 中文路徑相容（Step47 教訓：cv2.imread 不支援中文路徑）
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def run_audit(manifest_path: str = MANIFEST_PATH,
              report_path: str = REPORT_PATH,
              min_accuracy: float = None,
              perception_factory=None, image_loader=None,
              cards=None, log=print, generated_at: str = None) -> int:
    """執行辨識評測並寫報告；回傳 exit code。

    0=評測完成（且達 min_accuracy 若有指定）；1=未達門檻
    或資料/環境問題。perception_factory/image_loader 可注入
    供測試；預設走 live 相同 ScreenPerception 路徑。
    """
    generated_at = generated_at or datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S")
    try:
        samples = load_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        log(f"[RecognitionAudit] 讀不到標註清單"
            f"（{manifest_path}）：{exc}")
        log("[RecognitionAudit] 請準備真實對局截圖與標註"
            "（格式見 recognition_audit.py 說明），"
            "沒有標註截圖就沒有實測準確度。")
        return 1
    try:
        if perception_factory is not None:
            perception = perception_factory()
            pool = cards or {}
        else:
            perception, pool = _default_perception_factory()
            if cards:
                pool = cards
    except Exception as exc:
        log(f"[RecognitionAudit] 無法建立辨識器：{exc}")
        return 1
    loader = image_loader or _default_image_loader
    samples = resolve_expected_ids(samples, pool)
    evaluated, failed_images = [], []
    for sample in samples:
        frame = loader(sample["image"])
        if frame is None:
            failed_images.append(sample["image"])
            continue
        entry = dict(sample)
        entry.update(predict_frame(perception, frame))
        evaluated.append(entry)
    if failed_images:
        log(f"[RecognitionAudit] {len(failed_images)} 張截圖"
            f"讀不到（不計入評測）：{failed_images[:5]}")
    if not evaluated:
        log("[RecognitionAudit] 無可用截圖，評測中止")
        return 1
    result = evaluate_predictions(evaluated)
    report = format_audit_report(result, meta={
        "generated_at": generated_at,
        "manifest_path": manifest_path})
    os.makedirs(os.path.dirname(os.path.abspath(report_path)),
                exist_ok=True)
    tmp = report_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(report)
    os.replace(tmp, report_path)
    log(f"[RecognitionAudit] 整體逐格準確率 "
        f"{_pct(result['overall_accuracy'])}"
        f"（{result['overall_correct']}/{result['overall_total']}，"
        f"{result['samples']} 張截圖）；報告 {report_path}")
    if not result["sufficient"]:
        log("[RecognitionAudit] 警告：樣本不足，數字僅供參考，"
            "請累積 >=20 張真實對局截圖再確認。")
    if min_accuracy is not None and (
            result["overall_accuracy"] is None
            or result["overall_accuracy"] < min_accuracy):
        log(f"[RecognitionAudit] 未達門檻 {_pct(min_accuracy)}")
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="實戰卡牌辨識準確度評測（Step82）")
    parser.add_argument("--manifest", default=MANIFEST_PATH,
                        help="標註截圖清單 JSON 路徑")
    parser.add_argument("--report", default=REPORT_PATH,
                        help="報告輸出路徑")
    parser.add_argument("--min-accuracy", type=float, default=None,
                        help="整體準確率門檻 0-1（未達回傳 1）")
    args = parser.parse_args(argv)
    return run_audit(manifest_path=args.manifest,
                     report_path=args.report,
                     min_accuracy=args.min_accuracy)


if __name__ == "__main__":
    sys.exit(main())
