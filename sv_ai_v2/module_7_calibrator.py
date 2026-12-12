import os
import time
import argparse
import cv2
from PIL import Image
import keyboard
from config import DATA_DIR, ROI_MAP
from module_1_database import CardDatabase, compute_art_phash
from module_5_perception import ScreenPerception
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker

DEBUG_IMG_PATH = os.path.join(DATA_DIR, "roi_debug_preview.png")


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
        cv2.putText(vis, name, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if read_ocr:
            crop = frame[y1:y2, x1:x2]
            res, _ = perception.ocr(crop)
            text = res[0][1] if res else "[未讀到文字]"
            print(f"  - {name:16s} | 像素框: ({x1},{y1})-({x2},{y2}) | OCR結果: {text}")

    draw_and_log("opp_hp", ROI_MAP["opp_hp"], (0, 0, 255))
    draw_and_log("my_hp", ROI_MAP["my_hp"], (255, 128, 0))
    draw_and_log("my_pp", ROI_MAP["my_pp"], (0, 255, 255))
    draw_and_log("extra_pp_btn", ROI_MAP["extra_pp_btn"], (0, 165, 255), read_ocr=False)
    draw_and_log("end_turn_btn", ROI_MAP["end_turn_btn"], (255, 255, 0), read_ocr=False)

    for idx, box in enumerate(ROI_MAP["my_board_slots"]):
        draw_and_log(f"my_board_{idx}", box, (0, 255, 0), read_ocr=False)
    for idx, box in enumerate(ROI_MAP["opp_board_slots"]):
        draw_and_log(f"opp_board_{idx}", box, (255, 0, 255), read_ocr=False)

    cv2.imwrite(DEBUG_IMG_PATH, vis)
    print(f"\n[Calibrator] 視覺化對位圖已儲存至：{DEBUG_IMG_PATH}")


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
    parser.add_argument("--mode", choices=["check", "record"], default="check")
    args = parser.parse_args()

    db = CardDatabase()
    if not db.cards:
        db.create_starter_seed()
    deck_mgr = PlayerDeckManager(db)
    belief = OpponentBeliefTracker(db)
    perception = ScreenPerception(db, deck_mgr, belief)

    if args.mode == "check":
        run_roi_diagnostic(perception)
    else:
        run_ingame_card_recorder(db, perception)
