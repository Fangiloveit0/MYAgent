import os
import time
import argparse
import cv2
from PIL import Image
import keyboard
from config import (DATA_DIR, ROI_MAP, UNCALIBRATED_ROIS, HSV_EP_ORB,
                    HSV_SEP_ORB, mulligan_slot_boxes)
from module_1_database import CardDatabase, compute_art_phash
from module_5_perception import ScreenPerception
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker

DEBUG_IMG_PATH = os.path.join(DATA_DIR, "roi_debug_preview.png")


def label_position(x1: int, y1: int, img_w: int, img_h: int,
                   label_w: int = 150, label_h: int = 16) -> tuple[int, int]:
    """計算 ROI 標籤繪製位置，避免貼邊截斷（純函式，可測試）。"""
    x = max(0, min(x1, max(0, img_w - label_w)))
    y = y1 - 6
    if y < label_h:  # 上方空間不足時改畫在框內下方
        y = min(img_h - 2, y1 + label_h + 2)
    return x, max(label_h, min(y, img_h - 2))


def format_diag_summary(db=None, belief=None,
                        counter_state=None) -> list:
    """Step 14 diag 摘要（純函式）：effects 覆蓋率 + belief top 構築。

    方便實機回報截圖一次帶齊：覆蓋率/needs_llm 數、對手職業、
    top 3 構築後驗與已曝光卡數。db/belief 缺失時降級標示。
    """
    lines = ["[Diag] === 摘要（Step 14）==="]
    cards = getattr(db, "cards", None) if db is not None else None
    if cards:
        try:
            from compile_effects_llm import (effects_coverage,
                                             format_coverage_summary)
            lines += format_coverage_summary(effects_coverage(cards))
        except Exception as exc:
            lines.append(f"[Diag] effects 覆蓋率計算失敗: {exc}")
    else:
        lines.append("[Diag] effects 覆蓋率: 無卡片資料庫")
    if belief is not None:
        try:
            snap = belief.snapshot_state()
            lines.append(f"[Diag] 對手職業: {snap['active_class_id']} | "
                         f"已曝光: {sum(snap['exposed_cards'].values())} 張")
            # Step 24: 職業來源/證據/不確定，供確認推斷收斂路徑
            lines.append(
                f"[Diag] 職業來源: {snap.get('class_source')} | "
                f"證據: {snap.get('class_evidence')} | "
                f"不確定: {snap.get('class_uncertain')}")
            posts = snap["posteriors"][:3]
            if posts:
                top = "、".join(f"{name} {prob:.1%}" for name, prob in posts)
                lines.append(f"[Diag] belief top 構築: {top}")
            else:
                lines.append("[Diag] belief top 構築: 無（職業未知或無構築資料）")
        except Exception as exc:
            lines.append(f"[Diag] belief 摘要失敗: {exc}")
    else:
        lines.append("[Diag] belief: 未提供")
    # Step 25A: live 計數器值/來源/信心（推估，非實測）
    if counter_state:
        try:
            from module_5_perception import format_counter_state
            lines.append(
                f"[Diag] {format_counter_state(counter_state)} | "
                f"先手: {counter_state.get('is_first_player')}"
                f"({counter_state.get('first_player_source')}) | "
                f"來源: {counter_state.get('sources')} | "
                f"信心: {counter_state.get('confidence')}")
        except Exception as exc:
            lines.append(f"[Diag] 計數器摘要失敗: {exc}")
    return lines


def format_mulligan_diag(detail: dict) -> list:
    """格式化換牌 diag 結果（Step 27/28B 純函式）。

    印出多訊號分數/各訊號命中/決定鈕藍色比例/先後手、
    各 ROI OCR 原文、8 格佔據統計與辨識結果、完整或
    部分建議（含不確定原因）或扣留理由，供實機校準。
    先攻/後攻起手皆 4 張，預期張數恆 4。
    """
    detail = detail or {}
    screen = detail.get("screen") or {}
    signals = screen.get("signals") or {}
    texts = screen.get("texts") or {}
    is_second = screen.get("is_second")
    side = ("後攻" if is_second is True
            else "先攻" if is_second is False else "未知")
    lines = [
        "[Diag] === 換牌（mulligan）偵測（Step 27）===",
        f"[Diag] 分數 {screen.get('score')}/{screen.get('max_score')}"
        f"（門檻 {screen.get('threshold')}）認定換牌: "
        f"{'是' if screen.get('is_mulligan') else '否'} | "
        f"決定鈕藍色比例: {screen.get('blue_ratio')} | "
        f"行動順序: {side}",
        "[Diag] 訊號: " + "、".join(
            f"{name}={'命中' if hit else '未命中'}"
            for name, hit in signals.items()),
    ]
    for key in ("change_title_text", "keep_title_text",
                "decide_text", "order_text"):
        lines.append(f"[Diag] OCR {key}: {texts.get(key)!r}")
    lines.append(
        f"[Diag] 佔據格 {detail.get('occupied_count')} 張"
        f"（預期 {detail.get('expected_count')}，"
        f"已辨識 {detail.get('identified_count')}）")
    for slot in detail.get("slots") or []:
        stats = slot.get("stats") or {}
        card = slot.get("card")
        nm = slot.get("name_match") or {}
        ph = slot.get("phash_best") or {}
        lines.append(
            f"  {slot.get('zone', '?').upper()}#{slot.get('index')}"
            f" | 框 {slot.get('box_px')}"
            f" | {'有卡' if slot.get('occupied') else '空位'}"
            f"（統計分類 {slot.get('occupancy')}，"
            f"std={stats.get('std')} edge={stats.get('edge_density')}）"
            f" | OCR卡名 {slot.get('ocr_name')!r}"
            f" 費用 {slot.get('ocr_cost')}"
            f" | 辨識 {card.get('name') if card else '未辨識'}"
            f" 方法={slot.get('method')} 信心={slot.get('confidence')}"
            + (f" | 卡名比對 {nm.get('name')} score={nm.get('score')}"
               f" margin={nm.get('margin')}" if nm else "")
            + (f" | pHash最佳 {ph.get('name')} dist={ph.get('dist')}"
               if ph else ""))
    advice = detail.get("advice")
    preview = detail.get("advice_preview")
    shown = advice or preview
    if shown:
        tag = "建議" if advice else "建議預覽（未達偵測門檻，不顯示）"
        if shown.get("partial"):
            tag += "（部分建議，不確定，僅供參考）"
        lines.append(f"[Diag] {tag}: {shown.get('summary')}")
        for reason in shown.get("uncertain_reasons") or []:
            lines.append(f"[Diag] 不確定原因: {reason}")
        for mark in shown.get("marks") or []:
            cost = mark.get("cost")
            lines.append(
                f"  [{mark.get('label')}] "
                f"{str(mark.get('zone')).upper()}"
                f"#{mark.get('slot_index')} "
                f"{cost if cost is not None else '?'}費 "
                f"{mark.get('name')} — {mark.get('reason')}")
    if detail.get("withheld_reason"):
        lines.append(f"[Diag] 扣留理由: {detail['withheld_reason']}")
    lines.append(
        "[Diag] 裁切已存 data/mulligan_*.png"
        "（標題/提示/決定鈕/行動順序/8格/橫幅），請連同上方"
        "輸出回傳校準。")
    return lines


def run_roi_diagnostic(perception: ScreenPerception):
    """擷取一幀遊戲畫面，繪製所有 ROI 座標框並輸出 OCR 實際辨識結果"""
    if perception.camera is None:
        print("[Calibrator] 無法初始化 dxcam，請確認已開啟遊戲視窗。")
        return

    frame = None
    for _ in range(10):
        frame = perception.camera.grab()
        if frame is not None:
            break
        time.sleep(0.1)

    if frame is None:
        print("[Calibrator] 畫面擷取逾時，請確認遊戲處於「無邊框視窗模式」（勿用獨佔全螢幕）。")
        return

    h, w, _ = frame.shape
    vis = frame.copy()
    print(f"\n[Calibrator] 成功擷取畫面 ({w}x{h})，開始檢驗各區域 OCR 讀數：")

    def draw_and_log(name: str, box: tuple, color: tuple, read_ocr: bool = True):
        x1, y1, x2, y2 = int(box[0]*w), int(box[1]*h), int(box[2]*w), int(box[3]*h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        lx, ly = label_position(x1, y1, w, h)
        cv2.putText(vis, name, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if read_ocr:
            crop = frame[y1:y2, x1:x2]
            # 與感知層共用前處理（放大）與多段合併，避免兩處分歧
            text = perception._ocr_text(crop) or "[未讀到文字]"
            print(f"  - {name:16s} | 像素框: ({x1},{y1})-({x2},{y2}) | OCR結果: {text}")

    draw_and_log("opp_hp", ROI_MAP["opp_hp"], (0, 0, 255))
    draw_and_log("my_hp", ROI_MAP["my_hp"], (255, 128, 0))
    draw_and_log("my_pp", ROI_MAP["my_pp"], (0, 255, 255))
    if "opp_pp" in ROI_MAP:
        draw_and_log("opp_pp", ROI_MAP["opp_pp"], (0, 255, 255))
    draw_and_log("extra_pp_btn", ROI_MAP["extra_pp_btn"], (0, 165, 255), read_ocr=False)
    draw_and_log("end_turn_btn", ROI_MAP["end_turn_btn"], (255, 255, 0), read_ocr=False)

    # 場上依數量置中：畫偵測到的實際格子（無偵測方法時退回滿額模板）
    detect = getattr(perception, "detect_board_boxes", None)
    my_boxes = detect(frame, "my") if detect else ROI_MAP["my_board_slots"]
    opp_boxes = detect(frame, "opp") if detect else ROI_MAP["opp_board_slots"]
    print(f"  [場上偵測] 我方 {len(my_boxes)} 格 / 對手 {len(opp_boxes)} 格")
    for idx, box in enumerate(my_boxes):
        draw_and_log(f"my_board_{idx}", box, (0, 255, 0), read_ocr=False)
    for idx, box in enumerate(opp_boxes):
        draw_and_log(f"opp_board_{idx}", box, (255, 0, 255), read_ocr=False)
    for name in ("my_hand_count", "opp_hand_count",
                 "my_deck_count", "opp_deck_count"):
        if name in ROI_MAP:
            draw_and_log(name, ROI_MAP[name], (0, 255, 128))

    # 資源 ROI（2026-12-12 實機校準；UNCALIBRATED 者語意/閾值待確認）
    print("  [資源 ROI]")
    for name in ("my_graveyard", "opp_graveyard", "ep_orbs", "sep_orbs",
                 "opp_ep_orbs", "opp_sep_orbs", "opp_class_icon",
                 "my_class_icon"):
        box = ROI_MAP.get(name)
        if box:
            suffix = "（語意待確認）" if name in UNCALIBRATED_ROIS else ""
            draw_and_log(name, box, (0, 255, 128),
                         read_ocr=name.endswith(
                             ("graveyard", "deck_count")))
            if suffix:
                print(f"    ^ {name}{suffix}")
    if hasattr(perception, "_read_orb_count"):
        for roi_key, hsv, key in (
            ("ep_orbs", HSV_EP_ORB, "ep"), ("sep_orbs", HSV_SEP_ORB, "sep"),
            ("opp_ep_orbs", HSV_EP_ORB, "opp_ep"),
            ("opp_sep_orbs", HSV_SEP_ORB, "opp_sep"),
        ):
            count, ok = perception._read_orb_count(frame, roi_key, hsv, key)
            print(f"  - {roi_key:16s} | 剩餘點數: {count} | "
                  f"信心: {'ok' if ok else '低（讀取失敗，回退 last-known）'}")
    if hasattr(perception, "_extract_class_icon"):
        # Step 24: 雙方職業圖示裁切路徑與中心像素，供校準
        for roi_key in ("opp_class_icon", "my_class_icon"):
            info = perception._extract_class_icon(frame, roi_key)
            print(f"  - {roi_key:16s} | 擷取形狀: {info['icon_shape']} | "
                  f"中心像素: {info.get('center_px')} | "
                  f"裁切路徑: {info.get('crop_path')} | "
                  f"模板: {info.get('templates')} | "
                  f"職業: {info['opp_class_id']}")
    if hasattr(perception, "_read_deck_count"):
        for roi_key in ("my_deck_count", "opp_deck_count"):
            value, ok = perception._read_deck_count(frame, roi_key)
            print(f"  - {roi_key:16s} | 牌庫張數 OCR: {value} | "
                  f"信心: {'ok' if ok else '低（ROI 待校準）'} | "
                  f"裁切路徑: data/{roi_key}_crop.png")

    # Step 27: 換牌 ROI 對位（標題/提示/決定鈕/行動順序/8格）
    # 與多訊號分數；在換牌畫面執行 check 可直接核對框位。
    print("  [換牌 ROI（Step 27/28B）]")
    for name in ("mulligan_change_title", "mulligan_keep_title",
                 "mulligan_prompt", "mulligan_btn",
                 "mulligan_order_panel"):
        if name in ROI_MAP:
            draw_and_log(name, ROI_MAP[name], (0, 200, 255),
                         read_ocr=False)
    for zone, boxes in mulligan_slot_boxes().items():
        for idx, box in enumerate(boxes):
            draw_and_log(f"mulligan_{zone}_{idx}", box,
                         (0, 255, 255) if zone == "keep"
                         else (255, 0, 255), read_ocr=False)
    if hasattr(perception, "probe_mulligan_screen"):
        try:
            screen = perception.probe_mulligan_screen(frame)
            print(f"  [換牌偵測] 分數 {screen.get('score')}/"
                  f"{screen.get('max_score')}（門檻 "
                  f"{screen.get('threshold')}）認定: "
                  f"{screen.get('is_mulligan')} | 訊號: "
                  f"{screen.get('signals')} | 決定鈕藍色比例: "
                  f"{screen.get('blue_ratio')} | 先後手: "
                  f"{screen.get('is_second')} | OCR: "
                  f"{screen.get('texts')}")
        except Exception as exc:
            print(f"  [換牌偵測] probe 失敗: {exc}")

    cv2.imwrite(DEBUG_IMG_PATH, vis)
    print(f"\n[Calibrator] 視覺化對位圖已儲存至：{DEBUG_IMG_PATH}")


def format_hand_count_strategies(strategies: dict) -> list:
    """格式化手牌張數三策略原始結果（Step 9，純函式）。

    diag 開頭印出，供定版張數偵測：OCR 各前處理原始文字與
    票、費用錨點數、橫幅群集數、投票採用值與來源。
    """
    s = strategies or {}
    ocr_texts = s.get("ocr_texts") or {}
    ocr_part = "、".join(
        f"{name}={text!r}" for name, text in ocr_texts.items())
    return [
        f"  [手牌張數策略] OCR: {ocr_part or '（無）'}"
        f" 票={s.get('ocr_votes')}",
        f"  [手牌張數策略] 費用錨點={s.get('anchors')}、"
        f"卡名橫幅群集={s.get('banner')}",
        f"  [手牌張數策略] 投票採用: {s.get('count')} 張"
        f"（來源: {s.get('source')}，"
        f"信心: {'ok' if s.get('ok') else '低'}）",
    ]


def format_identify_entry(entry: dict) -> list:
    """把 diagnose_hand_cards 單筆結果格式化為印出列（純函式）。"""
    idx = entry.get("index", 0)
    box_px = entry.get("box_px", (0, 0, 0, 0))
    lines = [f"  手牌 #{idx} | 裁切框像素: {box_px} | "
             f"存檔: data/hand_crop_{idx}.png"]
    candidates = entry.get("candidates") or []
    if not candidates:
        lines.append("    pHash 候選: （無，cards.json 無 phash 或裁切為空）")
    for rank, cand in enumerate(candidates):
        lines.append(
            f"    候選{rank + 1}: {cand.get('name')} "
            f"(id={cand.get('id')}) 距離={cand.get('dist')} "
            f"假設窗={cand.get('fractions')}")
    if len(candidates) >= 2:
        margin = candidates[1]["dist"] - candidates[0]["dist"]
        lines.append(f"    margin（次佳-最佳）: {margin}")
    # Step 8：卡名 OCR 為主要辨識，pHash 候選為輔助對照
    lines.append(f"    OCR 卡名: {entry.get('ocr_name')!r} "
                 f"OCR 費用: {entry.get('ocr_cost')}")
    nm = entry.get("name_match")
    if nm:
        lines.append(
            f"    卡名比對: {nm.get('name')} (id={nm.get('id')}) "
            f"score={nm.get('score')} margin={nm.get('margin')}")
    card = entry.get("card")
    if card:
        lines.append(
            f"    辨識結果: {card.get('name')} "
            f"方法={entry.get('method')} 信心={entry.get('confidence')}"
            + ("（卡名與 pHash 衝突）" if entry.get("conflict") else ""))
    else:
        lines.append("    辨識結果: 未辨識（卡名比對與 pHash 皆未達門檻）")
    return lines


def run_identify_diagnostic(perception: ScreenPerception,
                            out_dir: str = DATA_DIR):
    """擷取一幀，逐張手牌印出 pHash 候選並存裁切圖（Step 7）。

    產出 data/hand_crop_<i>.png，請使用者連同終端機輸出回傳，
    以校準裁切假設與門檻。
    """
    if perception.camera is None:
        print("[Calibrator] 無法初始化 dxcam，請確認已開啟遊戲視窗。")
        return []
    frame = None
    for _ in range(10):
        frame = perception.camera.grab()
        if frame is not None:
            break
        time.sleep(0.1)
    if frame is None:
        print("[Calibrator] 畫面擷取逾時，請確認遊戲處於「無邊框視窗模式」。")
        return []
    h, w, _ = frame.shape
    entries = perception.diagnose_hand_cards(frame)
    print(f"\n[Calibrator] 手牌辨識診斷 ({w}x{h})，共 {len(entries)} 格：")
    # Step 9：開頭印三策略原始結果，即使 0 格也印，方便定版
    strategies = (entries[0].get("hand_count_strategies")
                  if entries else
                  getattr(perception, "last_hand_count_strategies", {}))
    for line in format_hand_count_strategies(strategies):
        print(line)
    if entries:
        print(f"  手牌張數: {entries[0].get('hand_count')} "
              f"（來源: {entries[0].get('hand_count_source')}）")
        if not entries[0].get("hand_count_ok"):
            print("  [警告] 手牌張數策略未一致，格位可能不準，"
                  "請回傳上方策略原始結果。")
    else:
        print("  [警告] 未偵測到手牌張數（三策略皆失敗或空手），"
              "請確認遊戲在最前景且手牌有卡。")
    os.makedirs(out_dir, exist_ok=True)
    for entry in entries:
        crop_path = os.path.join(
            out_dir, f"hand_crop_{entry['index']}.png")
        try:
            cv2.imwrite(crop_path, entry["crop"])
        except Exception as exc:
            print(f"  [警告] 存檔失敗 {crop_path}: {exc}")
        for line in format_identify_entry(entry):
            print(line)
    # Step 15: 對手職業徽章 ROI 裁切存檔，供人工確認職業後
    # 改名放入 data/class_icons/<class_id>.png 作為模板
    try:
        icon_info = perception._extract_opp_class_icon(frame)
        crop = getattr(perception, "last_opp_class_crop", None)
        if crop is not None and getattr(crop, "size", 0):
            icon_path = os.path.join(out_dir, "opp_class_icon_crop.png")
            cv2.imwrite(icon_path, crop)
            print(f"[Diag] 對手職業徽章裁切已存: {icon_path} "
                  f"（模板 {icon_info.get('templates', 0)} 個，"
                  f"比對結果: {icon_info.get('opp_class_id')}，"
                  f"score={icon_info.get('score')}）")
            print("[Diag] 確認對手職業後，將裁切改名為 "
                  "data/class_icons/<class_id>.png"
                  "（1精靈 2皇家 3巫師 4龍族 5夜魔 6主教 7超越者）"
                  "即可啟用自動辨識。")
        # Step 24: 我方職業圖示與雙方牌庫數字裁切一併存檔校準
        my_info = perception._extract_class_icon(frame, "my_class_icon")
        my_crop = getattr(perception, "last_my_class_crop", None)
        if my_crop is not None and getattr(my_crop, "size", 0):
            my_path = os.path.join(out_dir, "my_class_icon_crop.png")
            cv2.imwrite(my_path, my_crop)
            print(f"[Diag] 我方職業圖示裁切已存: {my_path} "
                  f"（中心像素 {my_info.get('center_px')}）")
        for roi_key in ("my_deck_count", "opp_deck_count"):
            box = ROI_MAP.get(roi_key)
            if box:
                crop_path = os.path.join(out_dir, f"{roi_key}_crop.png")
                cv2.imwrite(crop_path, perception._crop(frame, box))
                value, ok = perception._read_deck_count(frame, roi_key)
                print(f"[Diag] {roi_key} 裁切已存: {crop_path} "
                      f"（OCR: {value}，ok={ok}；牌庫>40 或血量>20 "
                      "標示單人/特殊模式）")
    except Exception as exc:
        print(f"[Diag] 職業徽章裁切失敗: {exc}")
    # Step 27/28B: 換牌 diag（分數/訊號/8格統計/完整或
    # 部分建議或扣留理由 + ROI 與格位裁切存檔），在換牌
    # 畫面執行 diag 校準。
    try:
        detail = perception.diagnose_mulligan(frame)
        for name in ("mulligan_change_title", "mulligan_keep_title",
                     "mulligan_prompt", "mulligan_btn",
                     "mulligan_order_panel"):
            box = ROI_MAP.get(name)
            if box:
                cv2.imwrite(os.path.join(out_dir, f"{name}.png"),
                            perception._crop(frame, box))
        for slot in detail.get("slots") or []:
            zone, idx = slot["zone"], slot["index"]
            cv2.imwrite(
                os.path.join(
                    out_dir, f"mulligan_slot_{zone}_{idx}.png"),
                perception._crop(frame, slot["box"]))
            bx1, by1, bx2, by2 = slot["banner_px"]
            cv2.imwrite(
                os.path.join(
                    out_dir, f"mulligan_banner_{zone}_{idx}.png"),
                frame[by1:by2, bx1:bx2])
        for line in format_mulligan_diag(detail):
            print(line)
    except Exception as exc:
        print(f"[Diag] 換牌診斷失敗: {exc}")
    _fsm = getattr(perception, "fsm", None)
    for line in format_diag_summary(
            getattr(perception, "db", None),
            getattr(perception, "belief", None),
            counter_state=(_fsm.counter_state()
                           if _fsm is not None else None)):
        print(line)
    print("\n[Calibrator] 請把上方輸出與 data/hand_crop_*.png "
          "一併回傳開發者校準辨識門檻。")
    return entries


def run_ingame_card_recorder(db: CardDatabase, perception: ScreenPerception):
    """實戰卡圖錄製模式：在練習模式中按 Alt+C 擷取第 1 格手牌或第 1 格從者插畫綁定至 card_id"""
    print("\n=== 遊戲內卡圖指紋錄製器 ===")
    while True:
        target_cid = input("\n請輸入要綁定的 card_id (輸入 q 離開): ").strip()
        if target_cid.lower() == "q":
            break
        if target_cid not in db.cards:
            print(f"找不到 card_id={target_cid}，請先確認該 ID 已存在於 data/cards.json。")
            continue

        card_name = db.cards[target_cid]["name"]
        source_type = input(f"準備錄製「{card_name}」，請選擇位置 [1=手牌第1格 / 2=場上第1格]: ").strip()
        print("請切換至遊戲視窗並按下 Alt + C 完成擷取...")

        while not keyboard.is_pressed("alt+c"):
            time.sleep(0.05)

        frame = perception.camera.grab()
        if frame is None:
            print("擷取失敗，請重試。")
            continue

        box = ROI_MAP["my_hand_slots"][0] if source_type == "1" else ROI_MAP["my_board_slots"][0]
        crop_bgr = perception._crop(frame, box)
        pil_rgb = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        new_hash = compute_art_phash(pil_rgb)

        db.cards[target_cid]["phash"] = new_hash
        db.save()
        db.load()
        print(f"[成功] 已將「{card_name}」的實戰指紋更新為 {new_hash}！")
        time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SV AI 視覺座標校準與實戰卡圖錄製器")
    parser.add_argument("--mode", choices=["check", "record", "identify"],
                        default="check")
    args = parser.parse_args()

    db = CardDatabase()
    if not db.cards:
        db.create_starter_seed()
    deck_mgr = PlayerDeckManager(db)
    belief = OpponentBeliefTracker(db)
    perception = ScreenPerception(db, deck_mgr, belief)

    if args.mode == "check":
        run_roi_diagnostic(perception)
    elif args.mode == "identify":
        run_identify_diagnostic(perception)
    else:
        run_ingame_card_recorder(db, perception)
