import sys
import time
import argparse
import threading
import keyboard
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication
from module_1_database import CardDatabase
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker
from module_4_brain import train_offline_v2, TacticalBrainV2
from module_5_perception import ScreenPerception
from module_6_overlay import TacticalOverlay


class UIBridge(QObject):
    """跨執行緒安全訊號橋接器，確保背景推演不阻塞 PyQt6 主迴圈"""
    sig_full_hud = pyqtSignal(list, str)
    sig_status = pyqtSignal(str)


def run_live_suite(db: CardDatabase):
    app = QApplication(sys.argv)
    geo = app.primaryScreen().geometry()
    overlay = TacticalOverlay(geo.width(), geo.height())
    overlay.show()

    bridge = UIBridge()
    bridge.sig_full_hud.connect(overlay.update_hud)
    bridge.sig_status.connect(overlay.update_status_bar)

    deck_mgr = PlayerDeckManager(db)
    deck_mgr.start_clipboard_watcher()
    belief = OpponentBeliefTracker(db)
    perception = ScreenPerception(db, deck_mgr, belief)
    brain = TacticalBrainV2(db)

    def background_daemon():
        while True:
            status_msg = perception.background_tick()
            bridge.sig_status.emit(status_msg)
            time.sleep(0.25)

    def hotkey_worker():
        last_trigger = 0.0
        while True:
            if keyboard.is_pressed("alt+s") and (time.time() - last_trigger) > 0.45:
                last_trigger = time.time()
                bridge.sig_status.emit("⚡ 正在進行 8 樹平行 ISMCTS 推演...")
                t0 = time.perf_counter()
                live_env, hand_boxes = perception.capture_full_snapshot()
                if live_env is None:
                    bridge.sig_full_hud.emit([], "擷取失敗：請確認遊戲處於無邊框視窗模式")
                    continue
                actions, win_prob = brain.plan_turn_safe(live_env, belief, hand_boxes, num_trees=8)
                ms = round((time.perf_counter() - t0) * 1000, 1)
                summary = f"預估勝率: {win_prob}% | 建議步驟: {len(actions)} | 耗時: {ms}ms | 對手: {belief.get_top_prediction_label()}"
                bridge.sig_full_hud.emit(actions, summary)
            time.sleep(0.05)

    threading.Thread(target=background_daemon, daemon=True).start()
    threading.Thread(target=hotkey_worker, daemon=True).start()
    sys.exit(app.exec())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shadowverse: Worlds Beyond AI Suite v2.0")
    parser.add_argument("--mode", choices=["crawl", "train", "live"], default="live")
    parser.add_argument("--episodes", type=int, default=400)
    args = parser.parse_args()

    db = CardDatabase()
    if args.mode == "crawl":
        db.crawl_via_playwright()
    elif args.mode == "train":
        if not db.cards:
            db.create_starter_seed()
        train_offline_v2(db, episodes=args.episodes)
    elif args.mode == "live":
        if not db.cards:
            db.create_starter_seed()
        run_live_suite(db)
