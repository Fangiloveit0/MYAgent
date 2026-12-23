import os
import sys

# Step244: Windows cp950 console cannot encode some CJK chars in
# sandbox summary (e.g. U+5B9F) and crashed after a full round.
# Force UTF-8 output with replacement so prints never crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Step 29C：啟動工作目錄校正，必須在 import 本地模組之前。
# 從任意目錄執行 python C:\...\sv_ai_v2\main.py --mode live 時，
# sys.path[0] 雖已是腳本目錄（本地模組 import 不受影響），但
# data/、examples/ 等相對路徑以 cwd 為準，cwd 錯誤（例如
# C:\WINDOWS\system32）會讀錯/寫錯位置。故先把程式目錄
# （frozen 時 exe 目錄）加入 sys.path，再 chdir 過去並印提示；
# 所有 --mode 共用此路徑。僅以 __main__ 執行時 chdir，
# 被 import 時不改變呼叫端 cwd。
_PROGRAM_DIR = os.path.dirname(os.path.abspath(
    sys.executable if getattr(sys, "frozen", False) else __file__))
if _PROGRAM_DIR not in sys.path:
    sys.path.insert(0, _PROGRAM_DIR)
from launcher import ensure_workdir, resolve_user_path

ORIGINAL_CWD = os.getcwd()
if __name__ == "__main__":
    ORIGINAL_CWD = ensure_workdir(_PROGRAM_DIR)["from"]

import time
import argparse
import threading
import keyboard
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication
from module_1_database import CardDatabase, DEFAULT_CRAWL_MAX_PAGES
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker
from module_4_brain import train_offline_v2, TacticalBrainV2
from module_5_perception import ScreenPerception, format_counter_state
from module_6_overlay import TacticalOverlay
from tracker_panel import build_from_managers
# Step37B：calibrate 預設局數單一來源（90 局；舊 60 局
# 實測 175 樣本 <200 被拒），避免 main/calibration 漂移。
from calibration import DEFAULT_GAMES, DEFAULT_SAMPLE_EVERY


class UIBridge(QObject):
    """跨執行緒安全訊號橋接器，確保背景推演不阻塞 PyQt6 主迴圈。

    背景執行緒一律經 signal 更新 UI，不直接碰 Qt widget。
    """
    sig_full_hud = pyqtSignal(list, str)
    sig_status = pyqtSignal(str)
    # Step 2: 記牌器面板資料（tracker_panel 組裝的 plain dict）與收合切換
    sig_tracker = pyqtSignal(dict)
    sig_toggle_tracker = pyqtSignal()
    # Step 17: 換牌建議（dict；空 dict 表示清除/不顯示）
    sig_mulligan = pyqtSignal(dict)


def run_live_suite(db: CardDatabase, sims: int = None,
                   weights_path=None):
    app = QApplication(sys.argv)
    geo = app.primaryScreen().geometry()
    overlay = TacticalOverlay(geo.width(), geo.height())
    overlay.show()

    bridge = UIBridge()
    bridge.sig_full_hud.connect(overlay.update_hud)
    bridge.sig_status.connect(overlay.update_status_bar)
    bridge.sig_tracker.connect(overlay.update_tracker)
    bridge.sig_toggle_tracker.connect(overlay.toggle_tracker)
    bridge.sig_mulligan.connect(
        lambda advice: overlay.update_mulligan(advice or None))

    deck_mgr = PlayerDeckManager(db)
    deck_mgr.start_clipboard_watcher()
    belief = OpponentBeliefTracker(db)
    perception = ScreenPerception(db, deck_mgr, belief)
    # Step 18: sims 手動覆寫優先，否則讀 ismcts_config.json
    brain = TacticalBrainV2(db, sims=sims,
                            weights_path=weights_path)
    # Step 17: 對局紀錄（data/match_log.jsonl），結束/新局自動寫入
    from match_log import MatchLogRecorder
    match_log = MatchLogRecorder()
    import atexit
    atexit.register(match_log.finish_current)

    def emit_tracker(hand_ids=None):
        """組裝記牌器面板並經 signal 送往 overlay（背景執行緒安全）。

        Step 20: 非對局畫面只送等待面板，不殘留上一局記牌/推斷；
        手牌尚未觀測時 hand_ids=None，面板標示未扣手牌。
        """
        if not perception.in_match_snapshot():
            bridge.sig_tracker.emit({"waiting": True})
            return
        if hand_ids is None:
            hand_ids = (perception.hand_ids_snapshot()
                        if perception.hand_observed_snapshot() else None)
        panel = build_from_managers(
            deck_mgr, belief,
            hand_ids=hand_ids,
            seen_ids=perception.seen_self_cards_snapshot(),
            # Step 24: 單人/特殊模式標示（牌庫 45 / 血量 25）
            special_mode=perception.special_mode_snapshot(),
        )
        bridge.sig_tracker.emit(panel)

    def background_daemon():
        tick = 0
        last_mulligan_key = None
        errors = 0
        while True:
            # Step36：迴圈守護——單 tick 例外不再殺死執行緒使
            # overlay 凍結；明示錯誤狀態並退避，連續錯誤計數。
            try:
                status_msg = perception.background_tick()
                errors = 0
            except Exception as e:
                errors += 1
                status_msg = (f"感知暫時錯誤（連續 {errors} 次）: {e}")
                time.sleep(min(2.0, 0.25 * errors))
            bridge.sig_status.emit(status_msg)
            tick += 1
            # Step 17: 對局紀錄推進（新局/結束自動寫入 jsonl）
            try:
                match_log.observe(
                    perception.match_log_snapshot(),
                    belief_snapshot=belief.snapshot_state(),
                    deck_name=deck_mgr.active_deck_name)
            except Exception:
                pass
            # Step 17: 換牌建議僅在內容變化時送 overlay；
            # 階段未確認時 advice=None，清除面板不臆測。
            try:
                advice = perception.mulligan_advice()
            except Exception:
                advice = None
            advice_key = repr(advice) if advice else None
            if advice_key != last_mulligan_key:
                last_mulligan_key = advice_key
                bridge.sig_mulligan.emit(advice or {})
            # Step 2: 約每 2 秒更新一次記牌器面板（tick 間隔 0.25 秒）
            if tick % 8 == 0:
                try:
                    emit_tracker()
                except Exception:
                    pass
            time.sleep(0.25)

    def hotkey_worker():
        last_trigger = 0.0
        last_toggle = 0.0
        while True:
          # Step36：守護迴圈，單次分析例外不殺死 hotkey 執行緒
          try:
            # Step 2: Alt+H 收合/展開記牌器（與 Alt+S 相同防抖模式）
            if keyboard.is_pressed("alt+h") and (time.time() - last_toggle) > 0.45:
                last_toggle = time.time()
                bridge.sig_toggle_tracker.emit()
            if keyboard.is_pressed("alt+s") and (time.time() - last_trigger) > 0.45:
                last_trigger = time.time()
                # Step 20: 非對局不分析選單畫面
                if not perception.in_match_snapshot():
                    bridge.sig_full_hud.emit(
                        [], "等待對局（進入對局後按 Alt+S 分析）")
                    continue
                bridge.sig_status.emit("⚡ 正在進行 8 樹平行 ISMCTS 推演...")
                t0 = time.perf_counter()
                live_env, hand_boxes = perception.capture_full_snapshot()
                if live_env is None:
                    bridge.sig_full_hud.emit([], "擷取失敗：請確認遊戲處於無邊框視窗模式")
                    continue
                # Step 2: 分析前以最新手牌/seen 立即刷新記牌器面板
                emit_tracker(hand_ids=[c["id"] for c in live_env.hands[0]])
                # Step 3: 傳入感知層偵測到的實際場上格子，overlay 框位對準從者
                actions, win_prob = brain.plan_turn_safe(
                    live_env, belief, hand_boxes, num_trees=8,
                    dynamic_board_boxes=perception.board_boxes_snapshot())
                ms = round((time.perf_counter() - t0) * 1000, 1)
                # Step 17: 分析事件計入對局紀錄統計
                match_log.record_analysis(win_prob, ms, len(actions))
                # Step 24: 勝率顯示下限/未校準標記，不顯示 0.0%
                # Step 32: 有校準時顯示校準後勝率與樣本數
                from explain import format_win_prob
                summary = f"預估勝率: {format_win_prob(win_prob, getattr(brain, 'last_win_prob_uncalibrated', False), calibrated=getattr(brain, 'last_win_prob_calibrated', False), calibration_n=getattr(brain, 'last_calibration_n', None), calibration_games=getattr(brain, 'last_calibration_games', None))} | 建議步驟: {len(actions)} | 耗時: {ms}ms | sims: {brain.sims} | {format_counter_state(perception.counter_state_snapshot())} | 對手: {belief.get_top_prediction_label()}"
                bridge.sig_full_hud.emit(actions, summary)
                # 線F2：分析結束才更新防抖起點，長按 Alt+S
                # 不會在分析剛結束就立刻重觸發連續分析。
                last_trigger = time.time()
          except Exception as e:
            bridge.sig_full_hud.emit([], f"分析暫時錯誤: {e}")
          time.sleep(0.05)

    threading.Thread(target=background_daemon, daemon=True).start()
    threading.Thread(target=hotkey_worker, daemon=True).start()
    sys.exit(app.exec())


if __name__ == "__main__":
    # Step49A：Windows spawn / PyInstaller 打包版平行訓練
    # worker 子程序入口保護；須在任何 Pool 建立前呼叫，
    # 子程序重跑 exe 時由此分流，不重跑主程式邏輯。
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Shadowverse: Worlds Beyond AI Suite v2.0")
    parser.add_argument("--mode", choices=["crawl", "compile", "train", "live", "diag", "import-deck", "build-meta", "check-meta", "bench", "match-report", "calibrate", "ui", "sandbox", "manual-effects", "verify-cards", "recognition-audit"],
                        default="live",
                        help="diag: 手牌辨識診斷，存 data/hand_crop_*.png "
                             "並印出 pHash 候選距離；"
                             "bench: ISMCTS 延遲量測（合成狀態）；"
                             "check-meta: 主流構築更新檢查（純本地、"
                             "不連網；檔頭蒐集日逾 30/60 天警告、"
                             "每套 40 張與 meta_archetypes deck_ids "
                             "完整性）；"
                             "calibrate: 自我對局蒐集 value/勝負"
                             "擬合勝率校準，存 data/calibration.json"
                             "（需先 train 有權重）；"
                             "ui: 操作 UI（匯入使用牌組/新增訓練"
                             "牌組對弈評估/訓練資料庫與進度/"
                             "自我演進變體/天梯沙盒，雙擊 "
                             "start_ui.bat）；"
                             "sandbox: 天梯沙盒（每職業AI數量可調、預設10名，拿"
                             "主流/變體構築依CR配對，CR<1500淘汰"
                             "填補新變體，整夜推演看排行榜；預設以"
                             "與針對性訓練相同模型批次推演，無權重"
                             "降級貪婪並明示）；"
                             "manual-effects: 牌效逐張人工編寫（Step81，"
                             "--manual-cmd queue/template/check/submit/"
                             "progress/verify-all，工具不自動生成牌效，"
                             "見 MANUAL_EFFECTS.md）")
    # Step 35B：check-meta 指定「今天」以便重現檢查結果
    parser.add_argument("--check-date", type=str, default=None,
                        help="check-meta: 指定今天 YYYY-MM-DD"
                             "（預設本機日期）")
    # Step81：牌效逐張人工編寫（manual_authoring.py）
    parser.add_argument("--manual-cmd", type=str, default="queue",
                        choices=["queue", "show", "template",
                                 "check", "submit", "progress",
                                 "verify-all", "clear-overrides"],
                        help="manual-effects: 子指令（預設 queue）")
    parser.add_argument("--manual-target", type=str, default="",
                        help="manual-effects: 卡名/card_id"
                             "（show/template）或工作表路徑"
                             "（check/submit）")
    parser.add_argument("--manual-limit", type=int, default=20,
                        help="manual-effects queue: 顯示張數"
                             "（預設 20）")
    # Step82：卡文比對驗證（card_text_verify.py）
    parser.add_argument("--verify-sample", type=int, default=0,
                        help="verify-cards: 抽樣張數"
                             "（0=全量；可疑卡強制納入）")
    parser.add_argument("--verify-detail-sample", type=int, default=0,
                        help="verify-cards: 詳情頁第二來源抽查"
                             "張數（0=不查）")
    parser.add_argument("--verify-save-official",
                        action="store_true",
                        help="verify-cards: 存官網中/日文原文快照"
                             "到 data/official_cht.json / "
                             "official_ja.json（人工編寫引用/"
                             "離線重跑比對）")
    # Step82 追加：實戰辨識準確度評測（recognition_audit.py）
    parser.add_argument("--audit-manifest", type=str, default=None,
                        help="recognition-audit: 標註截圖清單 JSON"
                             "（預設 data/recognition_manifest.json；"
                             "格式見 recognition_audit.py）")
    parser.add_argument("--audit-min-accuracy", type=float,
                        default=None,
                        help="recognition-audit: 整體逐格準確率"
                             "門檻 0-1（未達回傳失敗）")
    # Step 32：勝率校準蒐集參數（Step37B 預設 60->90 局：
    # 60 局實測 175 樣本 <200 被拒，90 局預期約 260 點）
    parser.add_argument("--games", type=int,
                        default=DEFAULT_GAMES,
                        help="calibrate: 自我對局局數（預設 90；"
                             "樣本門檻 n>=200 且 >=20 局，"
                             "不足時拒絕擬合不寫檔）")
    parser.add_argument("--sample-every", type=int,
                        default=DEFAULT_SAMPLE_EVERY,
                        help="calibrate: 每 N 步取樣一點 value"
                             "（預設 10；同局樣本相關，"
                             "調小不增加有效獨立樣本）")
    parser.add_argument("--seed", type=int, default=None,
                        help="calibrate: 自我對局洗牌種子"
                             "（預設隨機；指定可重現蒐集）")
    parser.add_argument("--bench-iters", type=int, default=10,
                        help="bench: Alt+S 分析量測次數（預設 10）")
    parser.add_argument("--sims", type=int, default=None,
                        help="live/bench/train: ISMCTS sims 手動覆寫"
                             "（live/bench 預設讀 "
                             "data/ismcts_config.json，bench 推薦"
                             "寫入、live 會依實測微調；train 未指定"
                             "維持預設 32，調低可加速訓練）")
    parser.add_argument("--weights", type=str, default=None,
                        help="live: 指定模型參數檔（Step118，"
                             "預設現役 data/sv_eval_model_v2.pt）")
    parser.add_argument("--no-write-config", action="store_true",
                        help="bench: 不寫入 ismcts_config.json")
    parser.add_argument("--eval-games", type=int, default=30,
                        help="train: 結束後評估第一階段局數"
                             "（新 vs 舊/隨機各 N 局，預設 30；"
                             "新 vs 舊勝率 <45%% 時加跑至累計 "
                             "120 局、總勝率 <43%% 判退步；"
                             "0 略過評估）")
    # Step 26C：訓練課程（前段均勻、後段使用者牌組加權）
    parser.add_argument("--curriculum", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="train: 訓練課程開關（預設啟用；"
                             "--no-curriculum 全程均勻配對）")
    parser.add_argument("--curriculum-split", type=float, default=0.6,
                        help="train: 課程前段（均勻配對）佔本次 "
                             "episodes 比例（預設 0.6，後段使用者"
                             "牌組加權）")
    parser.add_argument("--user-deck-weight", type=float, default=3.0,
                        help="train: 課程後段使用者牌組"
                             "（examples/nai_deck.txt）槽位權重"
                             "（預設 3，每套主流構築權重 1）")
    parser.add_argument("--targeted", action="store_true",
                        help="train: 針對性訓練（使用中牌組為主方，"
                             "對手輪替全部主流+變體，訓練前/後"
                             "評估各對手勝率與整體精準度變化；"
                             "反方 self-play 同步變強 + league "
                             "歷史快照池，見 --no-opponent-league；"
                             "沙盒高CR對手與回饋樣本相輔相成，"
                             "見 --no-sandbox-feedback）")
    parser.add_argument("--no-opponent-league", action="store_true",
                        help="train --targeted: 停用 league 歷史"
                             "快照池（對手全程用最新權重，仍是"
                             "self-play 同步變強）")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="train: AdamW weight decay 防過擬合"
                             "（預設 0.0001）")
    parser.add_argument("--dropout", type=float, default=None,
                        help="train: dropout 率防過擬合（預設 "
                             "0.10，僅梯度更新開啟、推論關閉）")
    parser.add_argument("--overnight", action="store_true",
                        help="train: 睡眠持續訓練（整夜循環針對性"
                             "訓練+演進+天梯CR，每輪checkpoint）")
    parser.add_argument("--hours", type=float, default=8.0,
                        help="train --overnight / sandbox: 總時長"
                             "上限（小時，預設 8）")
    parser.add_argument("--sandbox-rounds", type=int, default=None,
                        help="sandbox: 最大輪數（未指定依 --hours "
                             "時長運行，睡覺整夜推演）")
    parser.add_argument("--sandbox-games", type=int, default=6,
                        help="sandbox: 每輪每名 AI 局數（預設 6）")
    parser.add_argument("--sandbox-agents", type=int, default=10,
                        help="sandbox: 每職業 AI 數量（預設 10，"
                             "範圍 1-100（填 100 共 700 名）；既有沙盒調大補新 AI、"
                             "調小保留高 CR）")
    parser.add_argument("--sandbox-workers", type=int, default=-1,
                        help="sandbox: 同時打牌 worker 數"
                             "（-1 自動偵測、1/2/4/8；model 策略"
                             "映射批次併發 8/16/32/64 局，"
                             "heuristic 策略為平行程序數）")
    parser.add_argument("--sandbox-policy",
                        choices=["model", "heuristic"],
                        default="model",
                        help="sandbox: 推演策略（預設 model：與"
                             "針對性訓練同一權重批次推論、樣本"
                             "回饋訓練；無權重降級貪婪明示；"
                             "heuristic 強制一步前瞻貪婪）")
    parser.add_argument("--sandbox-batch-size", type=int,
                        default=None,
                        help="sandbox: 模型批次併發局數覆寫"
                             "（1-128，未指定依 workers 映射）")
    parser.add_argument("--no-sandbox-feedback",
                        action="store_true",
                        help="train --targeted: 停用沙盒相輔相成"
                             "（不加沙盒高CR對手、不混入沙盒"
                             "回饋樣本、訓練後不同步沙盒CR）")
    parser.add_argument("--sandbox-reset", action="store_true",
                        help="sandbox: 封存舊沙盒狀態（不刪除）"
                             "並重新建立族群")
    parser.add_argument("--sandbox-mode",
                        choices=["general", "meta_only"],
                        default="general",
                        help="sandbox: 訓練環境（平行雙臂 B 臂"
                             "子程序用，預設 general）")
    parser.add_argument("--sandbox-copies", type=int, default=None,
                        help="sandbox: 主流專用每套副本數")
    parser.add_argument("--sandbox-weights", type=str, default=None,
                        help="sandbox: 訓練權重路徑（未指定用"
                             "選定/現役）")
    parser.add_argument("--sandbox-record-replays",
                        action="store_true",
                        help="sandbox: 推演中記錄冠軍/精選回放"
                             "（預設不錄製、不一直產生資料；"
                             "想看對局用 UI 現場推演一局）")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="train: 停用驗證集早停（預設啟用："
                             "保留驗證對手、驗證勝率連續回落"
                             "即停並還原最佳快照）")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--resume", action="store_true",
                        help="train: 自 checkpoint 續訓（含 optimizer 狀態）")
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="train: 每 N episodes 存 checkpoint（預設 50）")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="train: 初始學習率（cosine decay，預設 0.001）")
    # Step 5: crawl 優先走 CardList API（含完整數值/技能）；
    # --detail 僅在 API 未完整成功、改 DOM fallback 時逐張補詳情
    parser.add_argument("--detail", action="store_true",
                        help="crawl 時逐張開啟詳情頁補卡名/費用/攻防/技能"
                             "（API 成功時自動略過；DOM fallback 時"
                             "耗時長，可中斷續跑）")
    parser.add_argument(
        "--max-pages", type=int, default=DEFAULT_CRAWL_MAX_PAGES,
        help="crawl 分頁上限（預設 60，每頁 30 張；抓到不足一頁即停）")
    parser.add_argument("--file", default=None,
                        help="import-deck: 文字牌表檔案路徑"
                             "（格式見 examples/deck_example.txt）")
    parser.add_argument("--deck-name", default=None,
                        help="import-deck: 牌組名稱（覆蓋牌表內名稱）")
    parser.add_argument("--offline", action="store_true",
                        help="build-meta: 只用本機 cards.json/快取"
                             "對應日文卡名，不連網")
    # Step 31：compile 模式（效果編譯）。打包版 exe 無法執行
    # compile_effects_llm.py，首次引導 crawl -> compile ->
    # build-meta -> import-deck 必須在 exe 內可完成，故把編譯
    # 入口收進 main；原始碼版兩種跑法等價。
    parser.add_argument("--provider", choices=["gemini", "openai", "local"],
                        default="local",
                        help="compile: 編譯引擎（預設 local 本機"
                             "規則式，不需 API 金鑰；gemini/openai"
                             "無金鑰時自動退回 local；直接執行 "
                             "compile_effects_llm.py 預設 gemini）")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash",
                        help="compile: LLM 模型名稱（local 時忽略）")
    # Step49A/83：--workers 同時供 compile 與 train，預設
    # 依模式決定（None = 未指定）：compile 維持預設 6
    # 執行緒；train 預設 -1 平行自動偵測（Step83：單程序
    # 實測 0.163 eps/s、平行 1.23 eps/s，setup_all 過去
    # 未傳 workers 等於沒啟用平行），保留 1 核、上限 8；
    # >1 指定平行蒐集 worker 數、0/1 強制單程序。
    parser.add_argument("--workers", type=int, default=None,
                        help="compile: 平行編譯執行緒數（未指定"
                             "預設 6；<=0 自動調整為 1）；"
                             "train: 平行自我對局蒐集 worker 數"
                             "（未指定/-1 自動偵測；0/1 單程序"
                             " CPU 核心保留 1 核、上限 8；>1 指定"
                             " worker 數，失敗自動降級單程序並明示）")
    parser.add_argument("--force", action="store_true",
                        help="compile: 強制重新編譯全部卡片")
    parser.add_argument("--save-interval", type=int, default=25,
                        help="compile: 每編譯 N 張存檔一次（預設 25；"
                             "<=0 自動調整為 1）")
    parser.add_argument("--latest-packs", type=int, default=6,
                        help="compile: 只編譯最新 N 彈卡包（預設 6；"
                             "舊彈標 skipped_old_pack）")
    parser.add_argument("--all-packs", action="store_true",
                        help="compile: 編譯全部卡包（覆寫 "
                             "--latest-packs）")
    args = parser.parse_args()

    # Step 31：首次執行自動建立 data/、data/decks/、
    # data/class_icons/（失敗只印中文提示不崩潰）。live 模式
    # 另跑完整啟動自我檢查與首次引導（見下方）。
    from startup_check import ensure_data_dirs
    ensure_data_dirs()

    if args.mode == "compile":
        from compile_effects_llm import (batch_compile_database,
                                         resolve_provider)
        ok = batch_compile_database(
            resolve_provider(args.provider), args.model,
            # Step49A：compile 未指定/-1（train 自動語意）
            # 維持舊預設 6，其餘原樣（含 <=0 由編譯端夾值）
            6 if args.workers in (None, -1) else args.workers,
            args.force, args.save_interval,
            latest_packs=0 if args.all_packs else args.latest_packs)
        sys.exit(0 if ok else 1)

    if args.mode == "match-report":
        from match_report import run_match_report
        run_match_report()
        sys.exit(0)
    if args.mode == "check-meta":
        # Step 35B：純本地檢查，不需卡片庫/不連網，故在
        # CardDatabase 建立前執行；有警告/過期/不完整回 1。
        from datetime import date as _date
        from check_meta import run_check_meta
        _today = None
        if args.check_date:
            try:
                _today = _date.fromisoformat(args.check_date)
            except ValueError:
                print("[CheckMeta] --check-date 格式須為 "
                      f"YYYY-MM-DD：{args.check_date}")
                sys.exit(2)
        _report = run_check_meta(today=_today)
        sys.exit(0 if _report["ok"] else 1)
    if args.mode == "bench":
        # Step 17/18: 合成狀態量測，不需卡片庫；推薦 sims
        # 寫入 ismcts_config.json（--no-write-config 略過）
        from bench import run_bench
        try:
            _bench = run_bench(iters=args.bench_iters, sims=args.sims,
                               write_config=not args.no_write_config)
        except Exception as e:
            print(f"[Bench] 量測失敗：{e}")
            print("[Bench] 若缺模型權重，請先訓練："
                  "python main.py --mode train --episodes 500；"
                  "stub 量測結果仍可參考。")
            sys.exit(1)
        # 線A32：真實模型量測失敗（real=None）原回 0，
        # setup_all 第 5 步不警告、摘要假裝全過；回 1 讓
        # setup_all 走既有 warn-and-continue 路徑。
        if not isinstance(_bench, dict) or _bench.get("real") is None:
            print("[Bench] 真實模型量測未完成（見上），"
                  "stub 數字僅供參考。")
            sys.exit(1)
        sys.exit(0)
    if args.mode == "ui":
        # Step 43：操作 UI。control_panel 自行載入所需資料
        # （缺 cards/meta 時各分頁明示未就緒，不在此先建
        # CardDatabase 避免啟動等待/種子寫入）。
        from control_panel import run_control_panel
        sys.exit(run_control_panel())
    if args.mode == "recognition-audit":
        # Step82：以標註真實截圖量測 live 辨識路徑準確度，
        # 自行建立 perception，不需 CardDatabase 種子寫入。
        from recognition_audit import MANIFEST_PATH, run_audit
        sys.exit(run_audit(
            manifest_path=args.audit_manifest or MANIFEST_PATH,
            min_accuracy=args.audit_min_accuracy))
    if args.mode == "verify-cards":
        # Step82：卡文比對自行讀 data/cards.json 並重抓官網
        # 中/日文原文，不需 CardDatabase（避免種子寫入）。
        from card_text_verify import run_verify
        sys.exit(run_verify(
            sample=args.verify_sample,
            seed=args.seed if args.seed is not None else 82,
            detail_sample=args.verify_detail_sample,
            max_pages=args.max_pages,
            save_official=args.verify_save_official))
    if args.mode == "manual-effects":
        # Step81：人工編寫工具自行讀 data/cards.json，
        # 不需 CardDatabase（避免種子寫入/啟動等待）。
        from manual_authoring import run_manual_authoring
        if args.manual_cmd in ("show", "template"):
            sys.exit(run_manual_authoring(
                args.manual_cmd, card_query=args.manual_target,
                limit=args.manual_limit))
        sys.exit(run_manual_authoring(
            args.manual_cmd, file_path=args.manual_target,
            limit=args.manual_limit))
    db = CardDatabase()
    if args.mode == "build-meta":
        from build_meta import build_meta
        result = build_meta(offline=args.offline)
        sys.exit(0 if result["ok"] else 1)
    elif args.mode == "crawl":
        ok = db.crawl_via_playwright(max_pages=args.max_pages,
                                     detail=args.detail)
        sys.exit(0 if ok else 1)
    elif args.mode == "train":
        if not db.cards:
            db.create_starter_seed()
        # Step28C：--sims 可覆寫 train 每步搜尋量（預設 32 不變）
        # Step29（Gemini 審查 Step28 #3，修正版）：明示 None 檢查
        # 取代真值判斷；但 sims<=0 會使搜尋零步、pi 全零，
        # np.random.choice(p=pi) 直接拋錯，故下限夾 1（不套
        # live 的 clamp_sims 上下限，train 允許使用者自訂範圍）。
        if args.overnight:
            from module_3_belief_tracker import PlayerDeckManager
            from overnight_training import (format_overnight_summary,
                                            run_overnight)
            mgr = PlayerDeckManager(db)
            result = run_overnight(
                list(mgr.active_deck_ids or []),
                main_name=mgr.active_deck_name or "使用中牌組",
                db=db, hours=args.hours,
                episodes_per_round=args.episodes,
                workers=(args.workers
                         if args.workers is not None else -1),
                log_callback=print)
            print(format_overnight_summary(result))
            sys.exit(0 if result["ok"] else 1)
        if args.targeted:
            from module_3_belief_tracker import PlayerDeckManager
            from targeted_training import (format_targeted_result,
                                           run_targeted_training)
            mgr = PlayerDeckManager(db)
            # Step49A：targeted 訓練同樣支援 --workers；
            # 經 run_targeted_training 的 train_fn 注入點
            # 傳入 train_offline_v2（配對/統計在主程序，
            # 平行下保持正確）。未指定/0 時走原路徑不變。
            _train_workers = (args.workers
                              if args.workers is not None else -1)
            _targeted_train_fn = None
            if _train_workers != 0:
                def _targeted_train_fn(main_ids, main_name,
                                       episodes_, progress_cb,
                                       weight_decay=None,
                                       dropout_rate=None,
                                       early_stopping=True):
                    _model = train_offline_v2(
                        db, episodes=episodes_, resume=True,
                        targeted=True,
                        targeted_main_deck_ids=main_ids,
                        targeted_main_name=main_name,
                        progress_callback=progress_cb,
                        workers=_train_workers,
                        opponent_league=not args.no_opponent_league,
                        early_stopping=early_stopping,
                        **{k: v for k, v in (
                            ("weight_decay", weight_decay),
                            ("dropout_rate", dropout_rate))
                           if v is not None})
                    return getattr(_model, "_targeted_stats", None)
            result = run_targeted_training(
                list(mgr.active_deck_ids or []),
                main_name=mgr.active_deck_name or "使用中牌組",
                db=db, episodes=args.episodes,
                opponent_league=not args.no_opponent_league,
                sandbox_feedback=not args.no_sandbox_feedback,
                weight_decay=args.weight_decay,
                dropout_rate=args.dropout,
                early_stopping=not args.no_early_stopping,
                log_callback=print, train_fn=_targeted_train_fn,
                progress_callback=lambda info: print(
                    f"[Targeted] {info.get('episode')}/"
                    f"{info.get('episodes')} episodes", flush=True))
            print(format_targeted_result(result))
            sys.exit(0 if result["ok"] else 1)
        _model = train_offline_v2(
                         db, episodes=args.episodes, resume=args.resume,
                         sims=(max(1, args.sims)
                               if args.sims is not None else 32),
                         checkpoint_every=args.checkpoint_every,
                         lr=args.lr, eval_games=args.eval_games,
                         curriculum=args.curriculum,
                         curriculum_split=args.curriculum_split,
                         user_deck_weight=args.user_deck_weight,
                         # Step83：未指定預設平行自動（-1，
                         # 單程序 0.163 eps/s vs 平行實測
                         # 1.23 eps/s）；--workers 0 強制單程序
                         workers=(args.workers
                                  if args.workers is not None
                                  else -1),
                         early_stopping=not args.no_early_stopping,
                         **{k: v for k, v in (
                             ("weight_decay", args.weight_decay),
                             ("dropout_rate", args.dropout))
                            if v is not None})
        # 線A32：空牌組等早退原回 0，setup_all 第 6 步
        # 誤判訓練成功續跑 calibrate；依 _train_ok 回碼。
        if getattr(_model, "_train_ok", None) is False:
            print("[Train] 訓練未完成："
                  f"{getattr(_model, '_train_error', None) or '原因未明'}"
                  "，權重未更新。")
            sys.exit(1)
        sys.exit(0)
    elif args.mode == "sandbox":
        # Step59：天梯沙盒整夜推演（不需使用中牌組）
        if not db.cards:
            db.create_starter_seed()
        from ladder_sandbox import (format_sandbox_summary,
                                    run_sandbox)
        result = run_sandbox(
            db=db, hours=args.hours,
            max_rounds=args.sandbox_rounds,
            games_per_agent=max(1, args.sandbox_games),
            agents_per_class=args.sandbox_agents,
            workers=args.sandbox_workers,
            reset=args.sandbox_reset, log_callback=print,
            record_replays=args.sandbox_record_replays,
            policy_mode=args.sandbox_policy,
            sandbox_mode=args.sandbox_mode,
            copies_per_deck=args.sandbox_copies,
            weights_path=args.sandbox_weights,
            model_batch_size=args.sandbox_batch_size,
            alias_probe_persist=True)
        print(format_sandbox_summary(result))
        sys.exit(0 if result["ok"] else 1)
    elif args.mode == "calibrate":
        # Step 32：自我對局蒐集 (value, 勝負) 擬合校準；
        # 無權重/樣本不足時 calibration 印中文原因並回失敗，
        # 不寫檔、顯示維持未校準。
        if not db.cards:
            db.create_starter_seed()
        from calibration import run_calibration
        result = run_calibration(
            games=max(1, args.games),
            sample_every=max(1, args.sample_every),
            seed=args.seed, db=db)
        sys.exit(0 if result["ok"] else 1)
    elif args.mode == "diag":
        if not db.cards:
            db.create_starter_seed()
        from module_7_calibrator import run_identify_diagnostic
        deck_mgr = PlayerDeckManager(db)
        belief = OpponentBeliefTracker(db)
        perception = ScreenPerception(db, deck_mgr, belief)
        run_identify_diagnostic(perception)
    elif args.mode == "import-deck":
        if not db.cards:
            db.create_starter_seed()
        if not args.file:
            print("[Deck] 請以 --file 指定文字牌表檔案，"
                  "格式見 examples/deck_example.txt")
            sys.exit(2)
        # Step 19: 檔案不存在/編碼錯誤印中文修復提示，不丟 traceback
        # （常見原因：尚未 git pull 更新，牌表檔還不在本機）
        # Step 29C: 啟動時已 chdir 到程式目錄，相對路徑先回原
        # cwd 解析（使用者輸入當下的語意），找不到才以程式目錄
        # 解析（例如從別處打 --file examples\nai_deck.txt）。
        deck_path = resolve_user_path(args.file, ORIGINAL_CWD)
        try:
            with open(deck_path, "r", encoding="utf-8-sig") as f:
                deck_text = f.read()
        except FileNotFoundError:
            print(f"[Deck] 找不到牌表檔案：{args.file}")
            print("[Deck] 請確認：1) 已 git pull 更新到最新版"
                  "（雙擊 update.bat）；"
                  "2) 路徑拼字正確，例如 examples\\nai_deck.txt"
                  "（相對路徑以執行指令時所在目錄或 sv_ai_v2 "
                  "目錄解析）")
            sys.exit(2)
        except UnicodeDecodeError:
            print(f"[Deck] 牌表檔案編碼不是 UTF-8：{args.file}，"
                  "請以 UTF-8 重新存檔後再匯入。")
            sys.exit(2)
        deck_mgr = PlayerDeckManager(db)
        result = deck_mgr.import_deck_text(deck_text,
                                           name=args.deck_name)
        for w in result["warnings"]:
            print(f"[Deck] 警告：{w}")
        if result["ok"]:
            print(f"[Deck] 匯入成功：{result['name']}，"
                  f"共 {result['count']} 張，已設為使用中牌組。"
                  "live 記牌器將顯示真實剩餘牌庫。")
        else:
            print(f"[Deck] 匯入失敗：{result['error']}")
            for line in result["unknown"]:
                print(f"[Deck]   無法辨識：{line}")
            sys.exit(1)
    elif args.mode == "live":
        # Step 15: 啟動自我檢查，缺失印修復指令並降級啟動，不崩潰
        from startup_check import run_startup_check
        run_startup_check()
        if not db.cards:
            db.create_starter_seed()
        run_live_suite(db, sims=args.sims,
                       weights_path=args.weights)
