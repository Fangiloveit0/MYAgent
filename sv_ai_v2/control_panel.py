"""Step 43A/44/45/46/48/49C/50/53/56/57：sv_ai_v2 操作 UI（PyQt6，繁中，淺色 iOS 主題）。

Step49C 依 Nai 流程重整分頁：匯入牌組 → 針對性訓練 →
針對匯入牌組開發變體自然演進；頂部流程指示依使用中牌組
是否存在標示目前步驟，未匯入時後兩步明示先匯入。
分頁：
  1 匯入牌組：只用官方牌組介面（分享連結 / QR 圖片，
      deck_import），匯入並設為使用中；Step57 新增資料庫
      已有牌組選取（選取即顯示內容、一鍵設為使用中免重匯入）、
      自動刪除同目錄完全相同重複牌組、未命名自動職業_日期命名。Step48 移除文字牌表
      貼上/選檔入口、Step56 移除 4 碼牌組代碼入口（後端文字
      解析與 4 碼分類保留供內部/QR 內容引導，UI 不暴露）；
      hash token 解碼未驗證，無法轉牌表時明示並引導至
      Deck Portal 取得分享連結/QR，不假裝匯入成功。
  2 針對性訓練：分享連結/QR 加入訓練池
      data/training_decks/（不設為使用中）、「與主流對弈評估」
      （evolution.evaluate_deck_vs_meta）、針對性訓練啟動
      （episodes + 平行 worker 數選擇，workers=-1 自動偵測；
      後端不支援 workers 時明示降級，不假裝平行）。
      Step114 新增訓練流程一鍵入口：重訓全流程 setup_all、
      crawl／compile／build-meta 單步、校準 calibrate、
      一般訓練（非針對性）、重置模型（權重），皆背景執行。
  3 變體演進：以匯入的使用中牌組為母體呼叫
      evolution.run_evolution_from_deck（並行子任務介面；
      缺席時明示未就緒）；無使用中牌組明示先匯入。
      原全主流演進（evolution.run_evolution）保留為次要選項。
  4 訓練資料庫：meta_decks/ 主流 + variants/ 變體 +
      data/decks/ 使用者牌組 + data/training_decks/ 訓練牌組表格。
  5 訓練進度與準確度：權重檔時間/大小、calibration 狀態、
      match_log 統計、train_eval 最新結果。線KO255 新增
      模型訓練進度驗證（model_progress 固定 seed 基準評估：
      14 套輪替 vs 隨機/啟發式/凍結快照、歷史比對判讀）。
      Step108B 新增
      訓練曲線（評估勝率趨勢 + 最近 20 局對局勝率）與
      效能量測 bench 入口（結果呈現、不寫入設定）。
      Step114 新增 bench「套用建議 sims」確認按鈕（寫入
      ismcts_config.json，run_bench_for_ui 本身仍唯讀）。
  6 天梯沙盒（Step59/60/64/66，線MC255整頁捲動）
      （①~⑥單一捲動區整頁一起捲，輸入框限寬防按鈕
      擠出右側），每職業 AI 數量與同時
      打牌 worker 數（自動/1/2/4/8）可調整
      （預設 10）拿主流/變體構築依 CR 配對如真實天梯，
      CR<1500 淘汰並自動填補新變體維持設定名額；可捲動
      分頁完整顯示排行榜表格、冠軍構築與最終 CR>1800
      職業圓餅圖 + 啟動/停止（睡眠整夜運行）+ 淘汰填補
      紀錄 + 冠軍/精選對局回放（選對局
      上一步/下一步逐步看手牌/場面/血量/PP 變化），
      整合在同一 UI 不另開視窗。Step108B 新增即時推演
      速度（局/秒，排行榜刷新時由 total_games 推算）
      與結束後本段平均速度顯示。Step114 D 回放收斂：
      篩選／統計／時間線改由 replay_query.py 為單一來源，
      另加跳至指定回合、單局匯出（JSON／文字）、現場推演
      結果專用框（不再覆寫推演紀錄）。Step78 沙盒預設以與
      針對性訓練相同模型批次推演（無權重降級貪婪明示），
      對局樣本回饋訓練、高 CR 構築入訓練對手池。
  7 打牌助手（Step80，最終用途）：一鍵開啟/停止 live
      overlay（Alt+S 建議/Alt+H 記牌器）+ 就緒檢查
      （權重/卡池/主流/校準/使用中牌組）+ 運行狀態；
      頂部另有快捷開啟/停止按鈕，任何分頁都能開。

後端純函式與 UI 分離（list_training_database / training_status /
add_training_deck / import_active_deck / evaluate_deck_vs_meta /
start_evolution 等），不需 Qt 顯示即可單測；PyQt6 import 失敗時
後端仍可用，只有建 UI 會明確報錯。main.py 接線：
    from control_panel import run_control_panel
    run_control_panel()   # --mode ui
"""
import hashlib
import inspect
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter

try:  # Step50 自動更新後端（缺席時 UI 明示不可用，不影響其他功能）
    import auto_update as _auto_update
except Exception:
    _auto_update = None

try:  # Step80 live 打牌助手後端（缺席時分頁明示不可用）
    import live_assistant as _live_assistant
except Exception:
    _live_assistant = None

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:  # config 不可用時退回本檔所在目錄
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = _CONFIG_BASE_DIR
TRAINING_DECKS_SUBDIR = os.path.join("data", "training_decks")
WEIGHTS_REL = os.path.join("data", "sv_eval_model_v2.pt")
CALIBRATION_REL = os.path.join("data", "calibration.json")
MATCH_LOG_REL = os.path.join("data", "match_log.jsonl")
TRAIN_EVAL_REL = os.path.join("data", "train_eval.jsonl")
# Step53：匯入後核對用參考牌表（Nai 證據連携皇家，日文卡名）
REFERENCE_DECK_REL = os.path.join("examples", "nai_deck.txt")
REFERENCE_DECK_LABEL = "證據連携皇家（examples/nai_deck.txt）"

try:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import (
        QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QTabWidget, QTableWidget, QTableWidgetItem,
        QTextEdit, QVBoxLayout, QWidget,
    )
    _QT_AVAILABLE = True
    _QT_ERROR = None
    try:  # Step44 進階元件；舊 stub/環境缺席時降級不影響功能
        from PyQt6.QtWidgets import (QFrame, QHeaderView,
                                     QProgressBar, QSizePolicy)
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QFont
    except Exception:
        QFrame = QHeaderView = QProgressBar = Qt = QFont = None
        QSizePolicy = None
    try:  # Step49C worker 數下拉；缺席時退回文字輸入（獨立 try，
        # 不連帶 null 掉上方進階元件）
        from PyQt6.QtWidgets import QComboBox
    except Exception:
        QComboBox = None
    try:  # Step61 錄製開關勾選框；缺席時退回按鈕切換
        from PyQt6.QtWidgets import QCheckBox
    except Exception:
        QCheckBox = None
    try:  # Step114 破壞性操作確認對話框；缺席時（測試 stub）
        # 改用兩段式按鈕確認，見 ControlPanel._confirm_step
        from PyQt6.QtWidgets import QMessageBox
    except Exception:
        QMessageBox = None
    try:  # Step119 回放大彈窗；缺席時按鈕明示不可用
        from PyQt6.QtWidgets import QDialog, QSlider
    except Exception:
        QDialog = QSlider = None
    try:  # Step120 回放彈窗記住上次尺寸；缺席時用預設尺寸
        from PyQt6.QtCore import QSettings
    except Exception:
        QSettings = None
    try:  # Step129 主流選擇下拉選單；缺席時明示不可用
        from PyQt6.QtWidgets import QMenu, QToolButton, QWidgetAction
    except Exception:
        QMenu = QToolButton = QWidgetAction = None
    try:  # 線CL255 模型改名/備份命名輸入框；缺席時明示不可用
        from PyQt6.QtWidgets import QInputDialog
    except Exception:
        QInputDialog = None
    try:  # Step64 沙盒分頁捲動 + CR 圓餅圖；缺席時文字圖例備援
        from PyQt6.QtWidgets import QScrollArea
        from PyQt6.QtCore import QRectF
        from PyQt6.QtGui import QColor, QPainter, QPen
    except Exception:
        QScrollArea = QRectF = QColor = QPainter = QPen = None
    try:  # 線MC255 整頁捲動滾輪轉交（缺席時僅不轉交）
        from PyQt6.QtCore import QObject, QEvent
    except Exception:
        QObject = QEvent = None
except Exception as _e:  # 無 PyQt6 時後端仍可 import / 單測
    _QT_AVAILABLE = False
    _QT_ERROR = _e
    QWidget = object  # type: ignore
    QTimer = QApplication = QFileDialog = None  # type: ignore
    # 線H26：原漏列以下名稱，無 Qt 時 handler 觸發 NameError
    QHBoxLayout = QLabel = QLineEdit = QPushButton = None  # type: ignore
    QTabWidget = QTableWidget = QTableWidgetItem = None  # type: ignore
    QTextEdit = QVBoxLayout = None  # type: ignore
    QFrame = QHeaderView = QProgressBar = Qt = QFont = None
    QSizePolicy = None
    QComboBox = None
    QCheckBox = None
    QDialog = QSlider = None
    QSettings = None
    QScrollArea = QRectF = QColor = QPainter = QPen = None
    QObject = QEvent = None
    QMenu = QToolButton = QWidgetAction = None
    QInputDialog = None


def _settings_app_name() -> str:
    """QSettings 應用名依臂別區分（平行雙臂參數不互蓋）。

    A 臂（無 SV_ARM）維持 control_panel 向後相容；
    B 臂子程序 SV_ARM=arm_b 用 control_panel_arm_b。"""
    arm = (os.environ.get("SV_ARM") or "").strip()
    return f"control_panel_{arm}" if arm else "control_panel"

def sandbox_table_height(row_count, max_visible_rows,
                         min_height=None):
    """線MC255：表格適高（表頭+可見列），封頂不無限長。

    彙總14列全高顯示；明細350列封頂15列，整頁捲動+
    表格捲軸拖曳看其餘列，頁面長度合理。"""
    try:
        rows = max(0, int(row_count))
    except (TypeError, ValueError):
        rows = 0
    visible = min(rows, max(1, int(max_visible_rows)))
    if min_height is None:
        min_height = SANDBOX_TABLE_MIN_HEIGHT
    return max(int(min_height),
               SANDBOX_TABLE_HEADER_HEIGHT
               + visible * TABLE_ROW_HEIGHT)


def wheel_scroll_delta(angle_y, pixel_y=0):
    """線MC255：滾輪位移換算整頁捲軸位移（正=往下捲）。

    觸控板 pixelDelta 優先；滑鼠一格 angleDelta=120，
    換算捲 60px（約1.5列），不跳太遠。"""
    try:
        pixel = int(pixel_y or 0)
    except (TypeError, ValueError):
        pixel = 0
    if pixel:
        return -pixel
    try:
        angle = int(angle_y or 0)
    except (TypeError, ValueError):
        angle = 0
    return -angle // 2


class _PageWheelFilter(QObject if QObject else object):
    """線MC255：內層表格/文字框/下拉的滾輪轉交整頁捲動。

    巢狀捲動衝突根因：滑鼠停在排行榜/回放框上滾輪被
    內層吃掉、整頁不動。轉交後任何位置滾輪都捲整頁；
    內層內容超出封頂高度時仍可拖其自身捲軸。"""

    def __init__(self, scroll_getter):
        try:
            super().__init__()
        except Exception:
            pass
        self._scroll_getter = scroll_getter

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        try:
            if QEvent is None or event.type() != QEvent.Type.Wheel:
                return False
            scroll = self._scroll_getter()
            if scroll is None:
                return False
            bar = scroll.verticalScrollBar()
            delta = wheel_scroll_delta(
                event.angleDelta().y(), event.pixelDelta().y())
            if delta:
                bar.setValue(bar.value() + delta)
            return True
        except Exception:
            return False


class _ModelComboBox(QComboBox if QComboBox else object):
    """線CL255：模型下拉自訂彈出清單（沙盒/助手共用）。

    每列：模型名（點列選取）＋「改名」＋「刪除」小按鈕
    （點按鈕不選取、直接操作該列）；清單底部一列
    「＋備份目前模型」。列資料與操作由 panel 以
    set_model_menu_handlers 注入；QMenu 缺席（stub）時
    退回原生下拉。選取仍走 setCurrentIndex，既有
    currentIndexChanged 接線不變。
    """

    def set_model_menu_handlers(self, rows_provider, on_select,
                                on_rename, on_delete, on_backup):
        self._model_rows_provider = rows_provider
        self._model_on_select = on_select
        self._model_on_rename = on_rename
        self._model_on_delete = on_delete
        self._model_on_backup = on_backup

    def showPopup(self):
        provider = getattr(self, "_model_rows_provider", None)
        if provider is None or QMenu is None \
                or QWidgetAction is None:
            try:
                return super().showPopup()
            except Exception:
                return None
        try:
            rows = provider() or []
        except Exception:
            rows = []
        menu = QMenu(self)
        try:
            menu.setMinimumWidth(max(self.width(), 420))
        except Exception:
            pass
        if not rows:
            act = menu.addAction("尚無模型參數（現役與備份皆無）")
            try:
                act.setEnabled(False)
            except Exception:
                pass
        for row in rows:
            menu.addAction(self._row_action(menu, row))
        try:
            menu.addSeparator()
        except Exception:
            pass
        backup_btn = QPushButton("＋備份目前模型")
        backup_btn.clicked.connect(
            lambda checked=False: self._menu_then(
                menu, self._model_on_backup))
        wa = QWidgetAction(menu)
        wa.setDefaultWidget(backup_btn)
        menu.addAction(wa)
        try:
            menu.exec(self.mapToGlobal(self.rect().bottomLeft()))
        except Exception:
            try:
                menu.popup(self.mapToGlobal(
                    self.rect().bottomLeft()))
            except Exception:
                pass
        return None

    @staticmethod
    def _menu_then(menu, fn, *args):
        # 先關清單再操作（改名/刪除/備份會彈對話框，
        # 清單留著會擋住或搶焦點）
        try:
            menu.close()
        except Exception:
            pass
        if fn is not None:
            fn(*args)

    def _row_action(self, menu, row):
        widget = QWidget()
        layout = QHBoxLayout()
        try:
            layout.setContentsMargins(6, 2, 6, 2)
            layout.setSpacing(6)
        except Exception:
            pass
        name_btn = QPushButton(str(row.get("label") or ""))
        try:
            name_btn.setFlat(True)
            name_btn.setStyleSheet("text-align:left;")
            name_btn.setToolTip(str(row.get("path") or ""))
        except Exception:
            pass
        name_btn.clicked.connect(
            lambda checked=False, p=row.get("path"):
            self._menu_then(menu, self._model_on_select, p))
        try:
            layout.addWidget(name_btn, 1)
        except TypeError:  # 舊 stub layout 不收 stretch
            layout.addWidget(name_btn)
        for text, key, handler in (
                ("改名", "can_rename", self._model_on_rename),
                ("刪除", "can_delete", self._model_on_delete)):
            btn = QPushButton(text)
            btn.setEnabled(bool(row.get(key)))
            if row.get("reason"):
                try:
                    btn.setToolTip(str(row["reason"]))
                except Exception:
                    pass
            btn.clicked.connect(
                lambda checked=False, p=row.get("path"), h=handler:
                self._menu_then(menu, h, p))
            layout.addWidget(btn)
        widget.setLayout(layout)
        wa = QWidgetAction(menu)
        wa.setDefaultWidget(widget)
        return wa



# Step45：淺色 iOS 風主題（QSS 純字串，可單測；不依賴外部檔案）
# 白/淺灰底、iOS 藍主色 #007aff、圓角 10-16px、膠囊分頁、
# 基準字體 15px（Step44 深色版 14px，Nai 反饋文字太小而放大）。
LIGHT_THEME_QSS = """
QWidget { background:#f2f2f7; color:#1c1c1e; font-size:15px;
  font-family:"Microsoft JhengHei UI","Noto Sans TC",sans-serif; }
QLabel#titleLabel { font-size:24px; font-weight:700; color:#1c1c1e; }
QLabel#summaryLabel { color:#636366; font-size:14px; }
QLabel#sectionLabel { font-size:16px; font-weight:700; color:#1c1c1e; }
QLabel#hintLabel { color:#636366; font-size:14px; }
QLabel#dangerLabel { color:#b3261e; font-size:15px; font-weight:700; }
QPushButton#dangerButton { color:#b3261e; border:1px solid #e5a09c; }
QLabel#updateLabel { color:#636366; font-size:14px; }
QLabel#workflowLabel { color:#007aff; font-size:15px; font-weight:600; }
QTabWidget::pane { background:#ffffff; border:1px solid #e5e5ea;
  border-radius:16px; top:-1px; padding:6px; }
QTabBar::tab { background:#e9e9ee; color:#3a3a3c; padding:10px 22px;
  border:none; border-radius:12px; margin:4px 3px; font-size:15px;
  min-height:21px; }
QTabBar::tab:selected { background:#007aff; color:#ffffff; font-weight:600; }
QTabBar::tab:hover:!selected { background:#dcdce2; }
QLineEdit { background:#ffffff; color:#1c1c1e;
  border:1px solid #d1d1d6; border-radius:12px; padding:10px 12px;
  font-size:15px; min-height:21px;
  selection-background-color:#007aff; }
QTextEdit { background:#ffffff; color:#1c1c1e;
  border:1px solid #d1d1d6; border-radius:12px; padding:10px 12px;
  font-size:15px; min-height:60px;
  selection-background-color:#007aff; }
QLineEdit:focus, QTextEdit:focus { border:2px solid #007aff; }
QComboBox { background:#ffffff; color:#1c1c1e;
  border:1px solid #d1d1d6; border-radius:12px; padding:10px 12px;
  font-size:15px; min-height:21px; }
QComboBox:focus { border:2px solid #007aff; }
QTextEdit#logBox { font-family:Consolas,"Cascadia Mono",monospace;
  font-size:14px; background:#fbfbfd; }
/* 線KS255：回放彈窗訊息框字級/留白收斂，固定高內容完整顯示 */
QTextEdit#replayMessage { font-size:14px; padding:6px 10px;
  min-height:0px; background:#ffffff; }
QPushButton { background:#e9e9ee; color:#1c1c1e; border:none;
  border-radius:12px; padding:11px 22px; font-size:15px;
  min-height:21px; }
QPushButton:hover { background:#dcdce2; }
QPushButton:pressed { background:#c7c7cc; }
QPushButton:disabled { background:#e5e5ea; color:#aeaeb2; }
QPushButton#primaryButton { background:#007aff; color:#ffffff;
  font-weight:600; }
QPushButton#primaryButton:hover { background:#0a84ff; }
QPushButton#primaryButton:pressed { background:#0066d6; }
QPushButton#primaryButton:disabled { background:#bcd9ff; color:#ffffff; }
QTableWidget { background:#ffffff; alternate-background-color:#f2f2f7;
  gridline-color:#e5e5ea; border:1px solid #e5e5ea; border-radius:12px;
  font-size:15px; selection-background-color:#007aff;
  selection-color:#ffffff; }
QTableWidget::item { padding:8px 6px; }
QHeaderView::section { background:#f2f2f7; color:#3a3a3c; padding:10px;
  border:none; border-right:1px solid #e5e5ea; font-weight:600;
  font-size:15px; }
QProgressBar { background:#e5e5ea; border:none; border-radius:8px;
  height:22px; text-align:center; color:#3a3a3c; font-size:13px; }
QProgressBar::chunk { background:#007aff; border-radius:8px; }
QScrollBar:vertical { background:#f2f2f7; width:12px; border:none; }
QScrollBar::handle:vertical { background:#c7c7cc; border-radius:6px;
  min-height:32px; }
QScrollBar::handle:vertical:hover { background:#aeaeb2; }
QFrame#headerFrame { background:#ffffff; border:1px solid #e5e5ea;
  border-radius:16px; }
/* Step62 回放仿遊戲畫面：深色戰場面板 + 卡片，重要訊息即可 */
QWidget#gameBoard { background:#20384a; border:1px solid #16283a;
  border-radius:16px; }
QLabel#boardTitle { color:#ffffff; font-size:16px; font-weight:700;
  background:transparent; }
QLabel#boardAction { color:#ffd60a; font-size:15px; font-weight:600;
  background:#16283a; border-radius:10px; padding:4px 12px; }
QLabel#boardDelta { color:#a7c4d8; font-size:13px;
  background:transparent; }
QLabel#leaderBar { color:#ffffff; font-size:15px; font-weight:600;
  background:#2c4a63; border-radius:12px; padding:8px 12px; }
QLabel#leaderBarActive { color:#ffffff; font-size:15px;
  font-weight:700; background:#0a5c8c; border:2px solid #ffd60a;
  border-radius:12px; padding:8px 12px; }
QLabel#boardCenter { color:#a7c4d8; font-size:13px; font-weight:600;
  background:transparent; }
QLabel#followerCard { color:#1c1c1e; font-size:13px;
  background:#f5eeda; border:2px solid #b8a888; border-radius:10px;
  padding:6px 8px; }
QLabel#followerCardReady { color:#1c1c1e; font-size:13px;
  font-weight:600; background:#fff6d8; border:2px solid #34c759;
  border-radius:10px; padding:6px 8px; }
QLabel#emptySlot { color:#5b7a90; font-size:13px;
  background:#274257; border:1px dashed #41627c; border-radius:10px;
  padding:6px 8px; }
QLabel#handCard { color:#1c1c1e; font-size:12px;
  background:#eef3f8; border:1px solid #9fb6c6; border-radius:8px;
  padding:4px 6px; }
QLabel#handCardPlayable { color:#1c1c1e; font-size:12px;
  font-weight:600; background:#ffffff; border:2px solid #007aff;
  border-radius:8px; padding:4px 6px; }
/* Step114E：護符／紋章 label（_add_player_rows 用 amuletCard／
  emblemCard；先前 QSS 無對應規則，深色戰場上與其他卡片樣式
  不一致。字級／圓角／留白比照 followerCard，底色區分種類） */
QLabel#amuletCard { color:#1c1c1e; font-size:13px;
  background:#e6f4e3; border:2px solid #7fb069; border-radius:10px;
  padding:6px 8px; }
QLabel#emblemCard { color:#1c1c1e; font-size:13px;
  background:#f4e9f9; border:2px solid #a06fc0; border-radius:10px;
  padding:6px 8px; }
/* Step76 回放動畫：行動高亮/血量變化/進化特效 */
QLabel#boardBanner { color:#ffffff; font-size:20px; font-weight:800;
  background:#7d3ff2; border:2px solid #ffd60a; border-radius:12px;
  padding:4px 12px; }
QDialog#replayDialog { background:#f2f2f7; }
/* 線KA255：禁止彈窗 blanket 字級覆寫卡片 label（18px 覆寫
  12/13px 卡片字級，固定列高下文字被垂直裁切）；僅位置列大字 */
QDialog#replayDialog QLabel#replayPosition { font-size:18px; }
QDialog#replayDialog QPushButton { font-size:17px; padding:8px 16px; }
QDialog#replayDialog QComboBox { font-size:17px; padding:6px 12px; }
QLabel#followerCardHighlight { color:#1c1c1e; font-size:13px;
  font-weight:700; background:#ffe58a; border:3px solid #ffd60a;
  border-radius:10px; padding:6px 8px; }
QLabel#followerCardEvolve { color:#ffffff; font-size:13px;
  font-weight:700; background:#7d3ff2; border:3px solid #ffd60a;
  border-radius:10px; padding:6px 8px; }
QLabel#handCardHighlight { color:#1c1c1e; font-size:12px;
  font-weight:700; background:#ffe58a; border:3px solid #ffd60a;
  border-radius:8px; padding:4px 6px; }
/* Step160 回放場面變化/抽牌凸顯 */
QLabel#followerCardChanged { color:#1c1c1e; font-size:13px;
  font-weight:800; background:#7df9ff; border:4px solid #ff9500;
  border-radius:10px; padding:6px 8px; }
QLabel#amuletCardChanged { color:#1c1c1e; font-size:13px;
  font-weight:800; background:#b8ffd0; border:4px solid #ff9500;
  border-radius:10px; padding:6px 8px; }
QLabel#handCardDrawn { color:#ffffff; font-size:12px;
  font-weight:800; background:#0a84ff; border:4px solid #ffd60a;
  border-radius:8px; padding:4px 6px; }
/* 線MD255 攻擊連線/降費/破壞消失 */
QLabel#boardAttackLink { color:#ffffff; font-size:16px;
  font-weight:800; background:#c81e1e; border:3px solid #ffd60a;
  border-radius:12px; padding:4px 12px; }
QLabel#followerCardAttacker { color:#ffffff; font-size:13px;
  font-weight:800; background:#c81e1e; border:4px solid #ffd60a;
  border-radius:10px; padding:6px 8px; }
QLabel#followerCardTarget { color:#1c1c1e; font-size:13px;
  font-weight:800; background:#ffd6d6; border:4px solid #c81e1e;
  border-radius:10px; padding:6px 8px; }
QLabel#handCardCostChanged { color:#1c1c1e; font-size:12px;
  font-weight:800; background:#b8ffd0; border:4px solid #1e7d46;
  border-radius:8px; padding:4px 6px; }
QLabel#leaderBarHit { color:#ffffff; font-size:15px; font-weight:700;
  background:#c81e1e; border:2px solid #ffd60a; border-radius:12px;
  padding:8px 12px; }
QLabel#leaderBarHeal { color:#ffffff; font-size:15px; font-weight:700;
  background:#1e7d46; border:2px solid #ffd60a; border-radius:12px;
  padding:8px 12px; }
QLabel#boardEmpty { color:#a7c4d8; font-size:14px;
  background:transparent; padding:18px 12px; }
QLabel#sectionLabel { font-size:17px; font-weight:700; color:#1c1c1e; }
QWidget#pieChart { background:#ffffff; border:1px solid #e5e5ea;
  border-radius:16px; }
QScrollArea { background:transparent; border:none; }
QWidget#sandboxControlBar { background:#ffffff; border:1px solid #e5e5ea; border-radius:16px; }
"""
# 相容別名（舊測試/外部引用）；主題已改淺色，名稱保留不代表深色
THEME_QSS = LIGHT_THEME_QSS
DARK_THEME_QSS = LIGHT_THEME_QSS

WINDOW_SIZE = (1180, 820)
WINDOW_MIN_SIZE = (960, 640)
TABLE_COLUMN_WIDTHS = (100, 280, 260, 90, 440)
TABLE_ROW_HEIGHT = 42
BASE_FONT_SIZE = 15
# 線KF255：控制項最小總高 = 行距(15*1.4=21)+垂直padding+border。
# QSS min-height 為內容高（21），padding 另加；版面不得把按鈕/
# 輸入框壓到此高度以下（Nai截圖藍條無字即被壓縮裁切）。
CONTROL_MIN_TOTAL_HEIGHT = 43
# Step64 沙盒展示尺寸：排行榜至少看得到約 11 列，其餘捲動
SANDBOX_TABLE_MIN_HEIGHT = 440
# 線MC255 整頁捲動：排行榜高度依列數適高（表頭+列高），
# 彙總14套全顯示不需內捲；明細封頂可見列數，超出拖
# 表格自身捲軸（滾輪一律轉交整頁，不巢狀搶捲）
SANDBOX_TABLE_HEADER_HEIGHT = 46
SANDBOX_TABLE_MAX_VISIBLE_ROWS = 15
SANDBOX_USER_TABLE_MIN_HEIGHT = 120
SANDBOX_USER_TABLE_MAX_VISIBLE_ROWS = 8
SANDBOX_LOG_MAX_HEIGHT = 170
SANDBOX_CHAMPIONS_MIN_HEIGHT = 320
SANDBOX_PIE_MIN_HEIGHT = 260
SANDBOX_AGENTS_PER_CLASS_DEFAULT = 10
SANDBOX_AGENTS_PER_CLASS_RANGE = (1, 100)  # Step69 上限 100/職業
# 線MB255：主流專用每套相同副本數下拉（原每職業名額分套
# 致單套職業副本過多偏科）；預設10x14套=140名
SANDBOX_COPIES_PER_DECK_OPTIONS = (1, 2, 5, 10, 15, 20, 25, 50)
SANDBOX_COPIES_PER_DECK_DEFAULT = 10
SANDBOX_AUTO_REFRESH_SEC = 5.0  # Step66 推演中自動刷新排行榜間隔
# 線MG255 第6頁水平溢出根因：QScrollArea widgetResizable 只把
# 內容縮到 viewport 與內容 minimumSizeHint 的較大者；水平捲軸
# AlwaysOff 時，任一列 minimum 寬超過 viewport 就整頁被撐寬、
# 右側裁切（Nai 2026-12-16 截圖：內容約1365 > viewport約1118）。
# 預算：最小視窗960 - 外邊距36 - 分頁框14 - 捲軸12 - 內容
# 邊距32 = 866；每列 minimum 估計須 <=840，寬列拆兩列、
# 下拉 minimum 不隨最長項目膨脹（見 _cap_combo_min_width）。
SANDBOX_ROW_MIN_WIDTH_BUDGET = 840
SANDBOX_COMBO_MIN_CONTENTS_LENGTH = 16
SANDBOX_MODEL_COMBO_MIN_CONTENTS_LENGTH = 24
SANDBOX_CR_PIE_THRESHOLD = 1800
# 線KS255：回放文字框自動適高。logBox 14px 微軟正黑體行高約
# 21-22px，QSS padding 10+10+border 2；舊 maxHeight=110 只容
# 約 4 行，現場推演結果 5 視覺行第 5 行被裁一半+右滾輪
# （Nai 2026-12-15 截圖）。框高依文件實際高度伸展，容得下
# 不出滾輪，超過上限才捲動（不裁切半行假裝完整）。
RESULT_BOX_LINE_HEIGHT = 22
RESULT_BOX_VERTICAL_PADDING = 24
SHOWCASE_BOX_MIN_HEIGHT = 6 * RESULT_BOX_LINE_HEIGHT + \
    RESULT_BOX_VERTICAL_PADDING  # 156：結果文 4 段折行約 5-6 行
SHOWCASE_BOX_MAX_HEIGHT = 280
REPLAY_DETAIL_BOX_MIN_HEIGHT = SHOWCASE_BOX_MIN_HEIGHT
REPLAY_DETAIL_BOX_MAX_HEIGHT = 340
REPLAY_SUMMARY_BOX_MIN_HEIGHT = SHOWCASE_BOX_MIN_HEIGHT
REPLAY_SUMMARY_BOX_MAX_HEIGHT = 340
REPLAY_TIMELINE_BOX_MIN_HEIGHT = 220
REPLAY_TIMELINE_BOX_MAX_HEIGHT = 460
# 彈窗訊息：標題/精選原因/步數 3 段，長名折行至 4-5 行；
# 14px 字+padding 6+6，104 容 4 行完整（舊 80+15px 只容 3 行）
REPLAY_MESSAGE_BOX_HEIGHT = 112


def result_box_height_for_lines(lines):
    """結果框容納 lines 視覺行所需總高（純函式，可單測）。"""
    try:
        n = max(1, int(lines))
    except Exception:
        n = 1
    return n * RESULT_BOX_LINE_HEIGHT + RESULT_BOX_VERTICAL_PADDING


def fit_result_box_height(content_height, min_height, max_height):
    """文件內容高夾進 [min,max]（純函式）：容得下全顯示，
    超過上限才由滾輪捲動，不把最後一行裁一半。"""
    try:
        h = int(content_height)
    except Exception:
        h = int(min_height)
    return max(int(min_height), min(int(max_height), h))

# Step49C：分頁順序即 Nai 流程（匯入 → 針對性訓練 → 變體演進），
# 資料庫/進度為輔助分頁置後。UI 與測試共用此常數，避免字串漂移。
TAB_LABELS = ("1 匯入牌組", "2 針對性訓練", "3 變體演進",
              "4 訓練資料庫", "5 訓練進度與準確度", "6 天梯沙盒",
              "7 打牌助手")
FLOW_STEPS = ((1, "匯入牌組"), (2, "針對性訓練"), (3, "變體演進"))
# 平行訓練 worker 數選擇（顯示文字, 傳入值）；-1 = 自動偵測
WORKER_OPTIONS = (("自動", -1), ("1", 1), ("2", 2), ("4", 4), ("8", 8), ("12", 12), ("16", 16))
DEFAULT_WORKERS = -1
DEFAULT_EVOLUTION_GENERATIONS = 5
DEFAULT_EVOLUTION_POPULATION = 16


def parse_workers(value) -> int:
    """worker 數選擇正規化（純函式）：自動/auto/None/-1 -> -1（自動
    偵測）；正整數原樣回傳；其餘拋 ValueError（UI 明示，不亂猜）。"""
    if value is None:
        return DEFAULT_WORKERS
    if isinstance(value, bool):
        raise ValueError("worker 數須為自動或正整數")
    if isinstance(value, int):
        if value == -1 or value >= 1:
            return value
        raise ValueError("worker 數須為自動（-1）或正整數")
    text = str(value).strip()
    if text in ("", "自動", "auto", "Auto", "AUTO", "-1"):
        return DEFAULT_WORKERS
    try:
        number = int(text)
    except ValueError:
        raise ValueError("worker 數須為自動或正整數") from None
    if number == -1 or number >= 1:
        return number
    raise ValueError("worker 數須為自動（-1）或正整數")


def format_workers(workers) -> str:
    """worker 數顯示文字（純函式）。"""
    try:
        value = parse_workers(workers)
    except ValueError:
        return str(workers)
    return "自動" if value == -1 else str(value)


def workflow_state(active_deck_name=None, active_deck_count=None) -> dict:
    """流程步驟狀態（純函式）：依使用中牌組是否存在標示目前步驟。

    有使用中牌組 = 名稱非空，且張數未提供或恰好 40 張。
    未匯入：步驟 1 為目前，2/3 blocked（明示先匯入）；
    已匯入：步驟 1 完成、2 為目前、3 可進行。
    回傳 {has_active_deck, active_deck_name, active_deck_count,
    current_step, steps:[{step,label,state,hint}], text}，
    state ∈ current/done/available/blocked。
    """
    name = str(active_deck_name or "").strip() or None
    count = active_deck_count
    has_active = bool(name) and (count is None or count == 40)
    steps = []
    for number, label in FLOW_STEPS:
        if not has_active:
            state = "current" if number == 1 else "blocked"
            hint = "" if number == 1 else "先匯入牌組"
        elif number == 1:
            state, hint = "done", name
        elif number == 2:
            state, hint = "current", ""
        else:
            state, hint = "available", ""
        steps.append({"step": number, "label": label,
                      "state": state, "hint": hint})
    state = {
        "has_active_deck": has_active,
        "active_deck_name": name if has_active else None,
        "active_deck_count": count,
        "current_step": 2 if has_active else 1,
        "steps": steps,
    }
    state["text"] = format_workflow_indicator(state)
    return state


def format_workflow_indicator(state) -> str:
    """頂部流程指示文字（純函式）：1匯入 → 2針對性訓練 → 3變體演進，
    標示（目前）/（完成：牌組名）/（先匯入牌組）。"""
    marks = {"current": "（目前）", "available": "（可進行）",
             "blocked": "（先匯入牌組）"}
    parts = []
    for step in (state or {}).get("steps") or []:
        if step.get("state") == "done":
            mark = f"（完成：{step['hint']}）" if step.get("hint") \
                else "（完成）"
        else:
            mark = marks.get(step.get("state"), "")
        parts.append(f"{step['step']} {step['label']}{mark}")
    return "流程：" + " → ".join(parts)


def format_status_summary(status, summary=None, active_deck_name=None):
    """頂部狀態摘要（純函式）：使用中牌組/權重/校準/資料庫規模。"""
    deck = active_deck_name or "未載入（匯入後顯示）"
    w = (status or {}).get("weights") or {}
    weights = (f"權重 {w['size_bytes']/(1024*1024):.1f} MB"
               if w.get("exists") and w.get("size_bytes") is not None
               else "權重 尚不存在")
    c = (status or {}).get("calibration") or {}
    if not c.get("exists"):
        calib = "校準 未建立"
    elif c.get("error"):
        calib = "校準 檔案損壞"
    elif c.get("weights_match") is False:
        calib = "校準 已失效（權重更新）"
    else:
        calib = f"校準 {c.get('method') or '已建立'}"
    parts = [f"使用中牌組：{deck}", weights, calib]
    if summary:
        parts.append(f"主流 {summary.get('meta_count', 0)} 套 · "
                     f"變體 {summary.get('variant_count', 0)} 份 · "
                     f"訓練池 {summary.get('training_count', 0)} 套")
    return "　|　".join(parts)

# ---------------------------------------------------------------------------
# 後端純函式
# ---------------------------------------------------------------------------

def _base(base_dir=None) -> str:
    return os.path.abspath(base_dir) if base_dir else BASE_DIR


def _safe_name(name, fallback="custom_deck") -> str:
    safe = re.sub(r'[\\/*?:"<>|]', "_", str(name or "")).strip()
    return safe or fallback


# CO255：貼上牌表清理（同 module_3._clean_pasted_deck_text）：
# BOM/零寬字元 strip 不去除，會使註解/牌組名稱行被誤計；
# 全形 ｘ/Ｘ 轉半形才符合數量寫法。全形空白屬 \s 無需處理。
_PASTED_TEXT_TRANSLATE = {
    0xFEFF: None, 0x200B: None, 0x2060: None,
    0xFF58: "x", 0xFF38: "X", 0xFF0A: "*",
}


def _clean_pasted_deck_text(text) -> str:
    return str(text or "").translate(_PASTED_TEXT_TRANSLATE)


def count_deck_text_cards(text) -> int:
    """粗估文字牌表總張數（純函式，不驗證卡名）。

    支援 `卡名 x3` / `卡名 ×3` / `3x 卡名` / `卡名 3張` /
    TSV `卡名<TAB>3`；無數量標記者以 1 張計；註解與空行不計。
    """
    total = 0
    for raw in _clean_pasted_deck_text(text).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^(牌組名稱|deck\s*name)\s*[:：]", line, re.I):
            continue
        m = (re.search(r"[x×]\s*(\d+)\s*$", line, re.I)
             or re.match(r"^(\d+)\s*[x×]\s+", line, re.I)
             or re.search(r"(\d+)\s*張\s*$", line)
             or re.search(r"\t(\d+)\s*$", line))
        total += int(m.group(1)) if m else 1
    return total


def _read_text(path) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def _deck_entry(path, source, archetype=None) -> dict:
    name = os.path.splitext(os.path.basename(path))[0]
    count, error = None, None
    try:
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if isinstance(data, dict):
                name = str(data.get("name") or name)
                ids = data.get("deck_ids")
                count = len(ids) if isinstance(ids, list) else None
            else:
                error = "格式不符（應為 dict）"
        else:
            count = count_deck_text_cards(_read_text(path))
    except Exception as e:  # 損壞檔明示，不讓清單 crash
        error = str(e)
    return {"name": name, "path": path, "count": count,
            "source": source, "archetype": archetype, "error": error}


def _list_dir_decks(directory, source, archetype=None,
                    extensions=(".txt", ".json")) -> list:
    try:
        fnames = sorted(os.listdir(directory))
    except OSError:
        return []
    return [_deck_entry(os.path.join(directory, fn), source, archetype)
            for fn in fnames
            if fn.lower().endswith(extensions)
            and os.path.isfile(os.path.join(directory, fn))]


def list_training_database(base_dir=None) -> dict:
    """訓練資料庫牌組清單（純函式，只讀檔案系統）。

    回傳 {meta, variants, user_decks, training_decks, summary}；
    每筆 {name, path, count, source, archetype, error}，meta 另含
    variant_count。count 為文字牌表粗估張數 / json deck_ids 長度，
    讀不到時為 None 並在 error 明示（不捏造）。
    """
    base = _base(base_dir)
    meta_dir = os.path.join(base, "meta_decks")
    variants_dir = os.path.join(meta_dir, "variants")
    variants = []
    try:
        arch_dirs = sorted(os.listdir(variants_dir))
    except OSError:
        arch_dirs = []
    for arch in arch_dirs:
        sub = os.path.join(variants_dir, arch)
        if os.path.isdir(sub):
            variants.extend(_list_dir_decks(sub, "variant", arch))
    # 主流只計 .txt 牌表（meta_archetypes_draft.json 不是牌組）
    meta = _list_dir_decks(meta_dir, "meta", extensions=(".txt",))
    # meta 檔名如 01_combo_forestcraft -> archetype combo_forestcraft
    for entry in meta:
        arch = re.sub(r"^\d+_", "", entry["name"])
        entry["archetype"] = arch
        entry["variant_count"] = sum(
            1 for v in variants if v["archetype"] == arch)
    user_decks = _list_dir_decks(
        os.path.join(base, "data", "decks"), "user")
    training_decks = _list_dir_decks(
        os.path.join(base, TRAINING_DECKS_SUBDIR), "training")
    summary = {
        "meta_count": len(meta),
        "variant_count": len(variants),
        "user_count": len(user_decks),
        "training_count": len(training_decks),
        "total": len(meta) + len(variants) + len(user_decks)
                 + len(training_decks),
    }
    return {"meta": meta, "variants": variants,
            "user_decks": user_decks,
            "training_decks": training_decks, "summary": summary}


def _file_info(path) -> dict:
    try:
        st = os.stat(path)
    except OSError:
        return {"exists": False, "path": path, "size_bytes": None,
                "mtime": None, "mtime_str": None}
    return {"exists": True, "path": path, "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "mtime_str": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}


def _read_jsonl(path):
    records, bad = [], 0
    try:
        f = open(path, "rb")
    except OSError:
        return records, bad
    with f:
        for raw in f:
            # 線CS255：逐行嚴格解碼（同 replay_query）——
            # BOM 首筆不再計 bad 丟棄、壞 UTF-8 只計該行
            # bad（原 errors=replace 使損壞行冒充有效紀錄
            # 進曲線）、深巢狀只計 bad 不崩。
            try:
                line = raw.decode("utf-8-sig").strip()
            except UnicodeDecodeError:
                bad += 1
                continue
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


def _eval_winrate(result):
    """train_eval 勝率（線CS255）：只採信有限且在 [0,1]
    的數字（數字字串寬容轉換）；bool/NaN/Infinity/越界/
    壞值回 None，不顯示 nan%/150% 假趨勢。"""
    if not isinstance(result, dict):
        return None
    value = result.get("winrate")
    if value is None or isinstance(value, (bool, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _eval_games(result):
    """train_eval 局數（線CS255）：只採信非負整數；
    bool/壞字串/NaN/負數回 None。"""
    if not isinstance(result, dict):
        return None
    value = result.get("games")
    if value is None or isinstance(value, (bool, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0 \
            or number != int(number):
        return None
    return int(number)


def _sha256(path):
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def training_status(base_dir=None) -> dict:
    """訓練進度與準確度狀態（純函式，只讀檔案系統）。

    回傳 {weights, calibration, match_log, train_eval}：
    - weights: exists/path/size_bytes/mtime/mtime_str
    - calibration: exists/path/method/n_samples/brier_before/
      brier_after/fitted_at/weights_match（綁定 hash 與現權重比對；
      無綁定為 None）/error
    - match_log: exists/total/win/lose/unknown/winrate/bad_lines
    - train_eval: exists/records/latest（最後一筆 dict 或 None）/bad_lines
    缺檔一律 exists=False，不捏造數值。
    """
    base = _base(base_dir)
    weights = _file_info(os.path.join(base, WEIGHTS_REL))

    calib_path = os.path.join(base, CALIBRATION_REL)
    calibration = {"exists": os.path.exists(calib_path),
                   "path": calib_path, "method": None,
                   "n_samples": None, "brier_before": None,
                   "brier_after": None, "fitted_at": None,
                   "weights_match": None, "error": None}
    if calibration["exists"]:
        try:
            with open(calib_path, "r", encoding="utf-8-sig") as f:
                calib = json.load(f)
            if not isinstance(calib, dict):
                raise ValueError("格式不符（應為 dict）")
            for key in ("method", "n_samples", "brier_before",
                        "brier_after", "fitted_at"):
                calibration[key] = calib.get(key)
            bound = calib.get("weights_sha256")
            if bound:
                calibration["weights_match"] = (
                    _sha256(weights["path"]) == bound)
        except Exception as e:
            calibration["error"] = str(e)

    match_path = os.path.join(base, MATCH_LOG_REL)
    records, bad = _read_jsonl(match_path)
    win = sum(1 for r in records if r.get("result") == "win")
    lose = sum(1 for r in records if r.get("result") == "lose")
    decided = win + lose
    match_log = {
        "exists": os.path.exists(match_path), "path": match_path,
        "total": len(records), "win": win, "lose": lose,
        "unknown": len(records) - decided,
        "winrate": round(win / decided, 4) if decided else None,
        "bad_lines": bad,
    }

    eval_path = os.path.join(base, TRAIN_EVAL_REL)
    eval_records, eval_bad = _read_jsonl(eval_path)
    train_eval = {
        "exists": os.path.exists(eval_path), "path": eval_path,
        "records": len(eval_records),
        "latest": eval_records[-1] if eval_records else None,
        "bad_lines": eval_bad,
    }
    return {"weights": weights, "calibration": calibration,
            "match_log": match_log, "train_eval": train_eval}


def _make_deck_manager():
    """建立 CardDatabase + PlayerDeckManager（lazy import 重依賴）。"""
    from module_1_database import CardDatabase
    from module_3_belief_tracker import PlayerDeckManager
    return PlayerDeckManager(CardDatabase())


def import_active_deck(text, name=None, manager=None) -> dict:
    """匯入現使用牌組並設為使用中。

    manager 可注入（測試用）；未注入時自行建立。回傳正規化 dict
    {ok, name, count, warnings, unknown, error}，任何失敗都不拋
    例外（UI 直接顯示 error）。
    """
    result = {"ok": False, "name": None, "count": 0,
              "warnings": [], "unknown": [], "error": None}
    if not str(text or "").strip():
        result["error"] = "牌表內容為空"
        return result
    try:
        mgr = manager if manager is not None else _make_deck_manager()
        raw = mgr.import_deck_text(text, name=name or None)
    except Exception as e:
        result["error"] = f"匯入失敗：{e}"
        return result
    if not isinstance(raw, dict):
        result["error"] = f"匯入回傳格式異常：{raw!r}"
        return result
    result.update({
        "ok": bool(raw.get("ok")),
        "name": raw.get("name"),
        "count": raw.get("count") or 0,
        "warnings": list(raw.get("warnings") or []),
        "unknown": list(raw.get("unknown") or []),
        "error": raw.get("error"),
    })
    if not result["ok"] and not result["error"]:
        result["error"] = "匯入未成功（原因未明，請檢查牌表）"
    if result["ok"]:
        result["deck_ids"] = list(
            raw.get("deck_ids")
            or getattr(mgr, "active_deck_ids", None) or [])
        _attach_deck_content(result, manager=mgr)
    return result


# ---------------------------------------------------------------------------
# Step46/56：分享連結 / QR 匯入（deck_import 誠實版）
# ---------------------------------------------------------------------------

def _deck_import_module():
    import deck_import
    return deck_import


def import_share_link(link, manager=None, fetcher=None, name=None,
                      import_active=True) -> dict:
    """以分享連結（或裸 hash）匯入：解析 + 分享頁掃描備援。"""
    try:
        return _attach_deck_content(
            _deck_import_module().resolve_import_input(
                link, manager=manager, fetcher=fetcher, name=name,
                import_active=import_active), manager=manager)
    except Exception as e:
        return {"ok": False, "kind": "share_url", "content": link,
                "error": f"分享連結匯入失敗：{e}", "guidance": None}


def import_qr_image_file(path, manager=None, fetcher=None,
                         name=None, import_active=True) -> dict:
    """選 QR 圖片匯入：解碼後依內容分類處理。

    多個 QR 內容時逐一嘗試，任一匯入成功即回傳；全失敗回
    第一個結果並在 qr_contents 列出全部內容。解碼失敗
    （含 opencv/pyzbar 缺席）明示原因。
    """
    try:
        deck_import = _deck_import_module()
    except Exception as e:
        return {"ok": False, "kind": "qr", "content": None,
                "error": f"QR 匯入模組載入失敗：{e}", "guidance": None,
                "qr_contents": [], "decoder": None}
    decoded = deck_import.decode_qr_image(path)
    if not decoded["ok"]:
        return {"ok": False, "kind": "qr", "content": None,
                "error": decoded["error"], "guidance": None,
                "qr_contents": [], "decoder": decoded["decoder"]}
    first = None
    for content in decoded["contents"]:
        result = deck_import.resolve_import_input(
            content, manager=manager, fetcher=fetcher, name=name,
            import_active=import_active)
        result["qr_contents"] = decoded["contents"]
        result["decoder"] = decoded["decoder"]
        if result["ok"]:
            return _attach_deck_content(result, manager=manager)
        if first is None:
            first = result
    return first


# ---------------------------------------------------------------------------
# Step53：匯入牌組內容顯示驗證（卡名清單 + 與 nai_deck.txt 比對）
# ---------------------------------------------------------------------------

def _normalize_card_name(name) -> str:
    """卡名比對正規化：NFKC、去空白與連接符（＆/・等）。"""
    text = unicodedata.normalize("NFKC", str(name or "")).lower()
    # CO255：貼上卡名可能夾 BOM/零寬空格（strip/\s 不涵蓋）
    return re.sub(r"[\s\ufeff\u200b\u2060&・·.\-—_'\u2019\"「」『』()（）]+",
                  "", text)


def _card_display_name(card, card_id=None) -> str:
    if isinstance(card, dict):
        for field in ("name", "card_name", "name_ja"):
            value = str(card.get(field) or "").strip()
            if value:
                return value
    return f"（卡池查無 card_id {card_id}）" if card_id else "（未知卡）"


def _card_cost(card):
    if isinstance(card, dict):
        try:
            return int(card.get("cost"))
        except (TypeError, ValueError):
            return None
    return None


def deck_content_rows(deck_ids, cards=None) -> list:
    """牌組內容列（純函式）：同卡合併張數，依費用→卡名排序。

    每列 {card_id, name, cost, count, known}；卡池查無的 id
    known=False、cost=None 排最後並明示，不捏造卡名。
    """
    cards = cards if isinstance(cards, dict) else {}
    rows = []
    for cid, count in Counter(str(i) for i in (deck_ids or [])).items():
        card = cards.get(cid)
        rows.append({
            "card_id": cid,
            "name": _card_display_name(card, cid),
            "cost": _card_cost(card),
            "count": count,
            "known": isinstance(card, dict) and bool(
                _card_display_name(card) != "（未知卡）"),
        })
    rows.sort(key=lambda r: (r["cost"] is None,
                             r["cost"] if r["cost"] is not None else 0,
                             r["name"], r["card_id"]))
    return rows


def format_deck_content(deck_ids, cards=None) -> str:
    """匯入牌組內容清單（純函式）：總張數/種數 + 費用排序卡名×張數。"""
    ids = [str(i) for i in (deck_ids or [])]
    rows = deck_content_rows(ids, cards)
    lines = [f"牌組內容（共 {len(ids)} 張、{len(rows)} 種，"
             "依費用排序，請核對是否為你要的牌組）："]
    if not rows:
        lines.append("  （無 deck_ids，無法顯示內容）")
        return "\n".join(lines)
    if not cards:
        lines.append("  注意：卡片資料庫未載入，只能顯示 card_id，"
                     "無法顯示卡名核對")
    for row in rows:
        cost = f"{row['cost']}費" if row["cost"] is not None else "?費"
        lines.append(f"  {cost} {row['name']} ×{row['count']}")
    unknown = [r for r in rows if not r["known"]]
    if unknown and cards:
        lines.append(f"  注意：{len(unknown)} 種 card_id 在卡池查無卡名"
                     "（卡池可能未更新），已在上方明示")
    return "\n".join(lines)


def parse_reference_deck_text(text) -> list:
    """解析參考牌表文字 -> [(卡名, 張數)]（純函式）。

    支援 `卡名 x3` / `卡名 ×3` / `3x 卡名` / `卡名 3張`，
    註解與空行略過。
    """
    entries = []
    for raw in _clean_pasted_deck_text(text).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^(牌組名稱|deck\s*name)\s*[:：]", line, re.I):
            continue
        m = re.search(r"^(.*?)\t+(\d+)\s*張?\s*$", line)
        if m:
            entries.append((m.group(1).strip(), int(m.group(2))))
            continue
        m = re.search(r"^(.*?)\s*[x×]\s*(\d+)\s*$", line, re.I)
        if m:
            entries.append((m.group(1).strip(), int(m.group(2))))
            continue
        m = re.match(r"^(\d+)\s*[x×]\s+(.*)$", line, re.I)
        if m:
            entries.append((m.group(2).strip(), int(m.group(1))))
            continue
        m = re.search(r"^(.*?)\s*(\d+)\s*張\s*$", line)
        if m:
            entries.append((m.group(1).strip(), int(m.group(2))))
            continue
        entries.append((line, 1))
    return [(name, count) for name, count in entries if name]


def compare_deck_with_reference(deck_ids, cards=None,
                                reference_text=None) -> dict:
    """與參考牌表比對（純函式）。

    參考卡名以卡池 name/card_name/name_ja 正規化對照 card_id；
    對不到或同名多版本無法消歧者列入 unresolved，此時
    comparable=False、identical=None（不判定相同/不同）。
    全部對照成功才給 identical 與逐卡差異。
    """
    cards = cards if isinstance(cards, dict) else {}
    imported = Counter(str(i) for i in (deck_ids or []))
    name_index = {}
    for cid, card in cards.items():
        if not isinstance(card, dict):
            continue
        for field in ("name", "card_name", "name_ja"):
            key = _normalize_card_name(card.get(field))
            if key:
                name_index.setdefault(key, set()).add(str(cid))
    reference = Counter()
    unresolved = []
    reference_total = 0
    for name, count in parse_reference_deck_text(reference_text):
        reference_total += count
        candidates = name_index.get(_normalize_card_name(name)) or set()
        if len(candidates) == 1:
            reference[next(iter(candidates))] += count
        elif len(candidates) > 1:
            in_deck = [c for c in candidates if c in imported]
            if len(in_deck) == 1:
                reference[in_deck[0]] += count
            else:
                unresolved.append(
                    f"{name}（同名 {len(candidates)} 個版本無法消歧）")
        else:
            unresolved.append(name)
    diffs = []
    for cid in sorted(set(imported) | set(reference)):
        if imported.get(cid, 0) != reference.get(cid, 0):
            diffs.append({
                "card_id": cid,
                "name": _card_display_name(cards.get(cid), cid),
                "cost": _card_cost(cards.get(cid)),
                "imported": imported.get(cid, 0),
                "reference": reference.get(cid, 0),
            })
    diffs.sort(key=lambda d: (d["cost"] is None,
                              d["cost"] if d["cost"] is not None else 0,
                              d["name"]))
    comparable = not unresolved
    return {
        "comparable": comparable,
        "identical": (not diffs) if comparable else None,
        "unresolved": unresolved,
        "diffs": diffs,
        "imported_count": sum(imported.values()),
        "reference_count": reference_total,
    }


def format_reference_comparison(comparison: dict,
                                label=REFERENCE_DECK_LABEL) -> str:
    """參考牌表比對結果顯示（純函式，誠實標示無法比對情形）。"""
    comparison = comparison or {}
    if not comparison.get("comparable"):
        unresolved = comparison.get("unresolved") or []
        lines = [f"與{label}比對：參考牌表有 {len(unresolved)} 種卡名"
                 "在目前卡池對不到（可能尚未跑 build-meta 建立"
                 "日文卡名對照），無法完整比對，"
                 "不判定相同或不同。對不到的卡名："]
        lines.extend(f"  {name}" for name in unresolved)
        lines.append("請以上方牌組內容清單自行核對；"
                     "跑過 build-meta 後重新匯入即可完整比對。")
        return "\n".join(lines)
    if comparison.get("identical"):
        return (f"與{label}比對：完全相同"
                f"（{comparison.get('imported_count')} 張一致）。")
    lines = [f"與{label}比對：有差異"
             f"（匯入 {comparison.get('imported_count')} 張 / "
             f"參考 {comparison.get('reference_count')} 張）："]
    for diff in comparison.get("diffs") or []:
        cost = (f"{diff['cost']}費" if diff.get("cost") is not None
                else "?費")
        lines.append(f"  {cost} {diff['name']}：匯入 ×{diff['imported']}"
                     f" / 參考 ×{diff['reference']}")
    return "\n".join(lines)


def _attach_deck_content(result, manager=None, base_dir=None) -> dict:
    """匯入成功時附上牌組內容清單與參考比對（Step53）。

    顯示失敗不影響匯入結果本身，明示原因；無 deck_ids 時
    退回 manager.active_deck_ids。
    """
    if not isinstance(result, dict) or not result.get("ok"):
        return result
    try:
        ids = list(result.get("deck_ids") or
                   getattr(manager, "active_deck_ids", None) or [])
        if not ids:
            result["deck_content_text"] = (
                "牌組內容：匯入結果未帶 deck_ids，無法顯示卡名清單核對")
            return result
        result["deck_ids"] = ids
        cards = getattr(getattr(manager, "db", None), "cards", None)
        result["deck_content"] = deck_content_rows(ids, cards)
        result["deck_content_text"] = format_deck_content(ids, cards)
        ref_path = os.path.join(_base(base_dir), REFERENCE_DECK_REL)
        try:
            reference_text = _read_text(ref_path)
        except OSError:
            result["reference_comparison_text"] = (
                f"與{REFERENCE_DECK_LABEL}比對：找不到參考牌表檔，"
                "無法比對，請以上方清單自行核對。")
            return result
        comparison = compare_deck_with_reference(
            ids, cards, reference_text=reference_text)
        result["reference_comparison"] = comparison
        result["reference_comparison_text"] = \
            format_reference_comparison(comparison)
    except Exception as e:  # 顯示層失敗不推翻已成功的匯入
        result["deck_content_text"] = (
            f"牌組內容顯示失敗：{e}（匯入本身已成功）")
    return result


def format_deck_import_result(result: dict) -> str:
    """分享連結/QR 匯入結果顯示（純函式）。"""
    result = result or {}
    lines = []
    if result.get("qr_contents"):
        lines.append(
            f"QR 解碼（{result.get('decoder') or '未知'}）："
            + "；".join(str(c) for c in result["qr_contents"]))
    if result.get("token_count"):
        lines.append(
            f"解析結果：format={result.get('format')}、"
            f"class={result.get('class_id')}"
            f"（{result.get('class_name_zh') or '未知職業'}）、"
            f"{result['token_count']} 張")
    if result.get("ok"):
        source = {"static": "頁面掃描", "network": "瀏覽器渲染·網路攔截",
                  "dom": "瀏覽器渲染·DOM"}.get(result.get("source"))
        lines.append(f"匯入成功：{result.get('name')}，"
                     f"{result.get('count')} 張，已設為使用中牌組"
                     + (f"（來源：{source}）" if source else ""))
    else:
        lines.append(f"匯入未成功：{result.get('error') or '原因未明'}")
    if result.get("guidance"):
        lines.append(f"引導：{result['guidance']}")
    if result.get("ok") and result.get("deck_content_text"):
        lines.append(result["deck_content_text"])
    if result.get("ok") and result.get("reference_comparison_text"):
        lines.append(result["reference_comparison_text"])
    return "\n".join(lines)



# ---------------------------------------------------------------------------
# Step57：牌組資料庫選取 / 自動去重 / 自動命名
# ---------------------------------------------------------------------------

CLASS_NAMES_ZH = {1: "精靈", 2: "皇家", 3: "巫師", 4: "龍族",
                  5: "夢魘", 6: "主教", 7: "超越者"}
USER_DECKS_SUBDIR = os.path.join("data", "decks")
SOURCE_LABELS = {"user": "使用者牌組", "training": "訓練池",
                 "meta": "主流", "variant": "變體"}


def deck_fingerprint(deck_ids):
    """牌組指紋（純函式）：card_id 多重集，與順序無關。

    空牌組回 None（不把空檔/損壞檔當重複刪除）。
    """
    ids = [str(i) for i in (deck_ids or []) if str(i).strip()]
    if not ids:
        return None
    return tuple(sorted(Counter(ids).items()))


def infer_deck_class(deck_ids, cards=None, class_id_hint=None) -> dict:
    """推斷牌組職業（純函式）。

    class_id_hint（hash 解析的職業，1-7）優先；否則依卡池
    非中立卡 class_id/clan/class 多數決。並列/全中立/無卡池
    回 class_id=None 明示未知，不亂猜。
    """
    try:
        hint = int(class_id_hint)
    except (TypeError, ValueError):
        hint = None
    if hint in CLASS_NAMES_ZH:
        return {"class_id": hint, "class_name_zh": CLASS_NAMES_ZH[hint],
                "source": "hint", "counts": {}}
    cards = cards if isinstance(cards, dict) else {}
    counts = Counter()
    for cid in deck_ids or []:
        card = cards.get(str(cid))
        if not isinstance(card, dict):
            continue
        for field in ("class_id", "clan", "class", "raw_class"):
            try:
                value = int(card.get(field))
            except (TypeError, ValueError):
                continue
            if 1 <= value <= 7:
                counts[value] += 1
            break
    class_id = None
    if counts:
        top = max(counts.values())
        winners = [c for c, n in counts.items() if n == top]
        if len(winners) == 1:
            class_id = winners[0]
    return {"class_id": class_id,
            "class_name_zh": CLASS_NAMES_ZH.get(class_id),
            "source": "cards" if class_id else None,
            "counts": dict(counts)}


def auto_deck_name(class_name_zh=None, existing_names=(), when=None):
    """自動命名（純函式）：職業_日期，如 皇家_20261212。

    職業未知用「牌組_日期」；同名衝突依序加 _2、_3 不覆寫。
    when 可注入（epoch 秒或 YYYYMMDD 字串，測試用）。
    """
    if isinstance(when, str) and re.fullmatch(r"\d{8}", when.strip()):
        date = when.strip()
    else:
        stamp = time.time() if when is None else when
        date = time.strftime("%Y%m%d", time.localtime(stamp))
    base = f"{str(class_name_zh or '').strip() or '牌組'}_{date}"
    existing = {str(n) for n in (existing_names or ())}
    if base not in existing:
        return base
    suffix = 2
    while f"{base}_{suffix}" in existing:
        suffix += 1
    return f"{base}_{suffix}"


def _parse_id_lines(text) -> list:
    """文字檔是否為純 card_id 列表；是回 ids，否則回 []。"""
    ids = []
    for raw in str(text or "").splitlines():
        line = raw.strip().strip(",，")
        if not line or line.startswith("#"):
            continue
        tokens = [t for t in re.split(r"[\s,，;；]+", line) if t]
        if tokens and all(t.isdigit() and len(t) >= 4 for t in tokens):
            ids.extend(tokens)
        else:
            return []
    return ids


def _selectable_entry(path, source, cards=None) -> dict:
    entry = _deck_entry(path, source)
    deck_ids, error = [], entry.get("error")
    try:
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(
                    data.get("deck_ids"), list):
                deck_ids = [str(i) for i in data["deck_ids"]]
        else:
            deck_ids = _parse_id_lines(_read_text(path))
    except Exception as e:
        error = str(e)
    entry["deck_ids"] = deck_ids
    if deck_ids:
        entry["count"] = len(deck_ids)
    info = infer_deck_class(deck_ids, cards)
    entry.update({"key": f"{source}:{path}", "error": error,
                  "class_id": info["class_id"],
                  "class_name_zh": info["class_name_zh"],
                  "fingerprint": deck_fingerprint(deck_ids),
                  "duplicate_of": None,
                  "mtime": _file_info(path).get("mtime")})
    return entry


def list_selectable_decks(base_dir=None, cards=None) -> list:
    """可選取的已存牌組（純函式，只讀檔案系統）。

    使用者牌組 data/decks/ + 訓練池 data/training_decks/，
    免反覆匯入：選取即可顯示內容/設為使用中。每筆含
    {name,path,source,count,deck_ids,class_id,class_name_zh,
    fingerprint,duplicate_of,error}；同目錄內完全相同（指紋
    相同）者標 duplicate_of=保留者名稱（跨目錄不標、不刪，
    訓練池與使用中牌組相同可能是刻意保留）。
    """
    base = _base(base_dir)
    entries = []
    for subdir, source in ((USER_DECKS_SUBDIR, "user"),
                           (TRAINING_DECKS_SUBDIR, "training")):
        directory = os.path.join(base, subdir)
        try:
            fnames = sorted(os.listdir(directory))
        except OSError:
            continue
        for fn in fnames:
            path = os.path.join(directory, fn)
            if fn.lower().endswith((".txt", ".json")) \
                    and os.path.isfile(path):
                entries.append(_selectable_entry(path, source, cards))
    _mark_duplicates(entries)
    return entries


def _duplicate_groups(entries) -> list:
    """同來源內指紋相同的重複群組（每群 >=2 筆）。"""
    groups = {}
    for entry in entries or []:
        fp = entry.get("fingerprint")
        if fp:
            groups.setdefault((entry.get("source"), fp), []).append(entry)
    return [g for g in groups.values() if len(g) >= 2]


def _keeper(group, active_name=None):
    """重複群組保留者：使用中牌組優先，其次最舊檔案，再名稱。"""
    for entry in group:
        if active_name and entry.get("source") == "user" \
                and entry.get("name") == active_name:
            return entry
    return sorted(group, key=lambda e: (
        e.get("mtime") is None, e.get("mtime") or 0,
        str(e.get("name") or "")))[0]


def _mark_duplicates(entries, active_name=None):
    for group in _duplicate_groups(entries):
        keeper = _keeper(group, active_name)
        for entry in group:
            if entry is not keeper:
                entry["duplicate_of"] = keeper.get("name")
    return entries


def format_saved_deck_content(entry, cards=None) -> str:
    """選取牌組後自動顯示的內容（純函式）。

    有 deck_ids 顯示費用排序卡名清單；文字牌表（主流/變體）
    顯示原文；損壞/空檔明示，不捏造。
    """
    entry = entry or {}
    source = SOURCE_LABELS.get(entry.get("source"),
                               entry.get("source") or "資料庫")
    class_zh = entry.get("class_name_zh") or "職業未知"
    lines = [f"已選取牌組：{entry.get('name') or '（未命名）'}"
             f"（{source}，{class_zh}，"
             f"{entry.get('count') if entry.get('count') is not None else '?'} 張）"]
    if entry.get("duplicate_of"):
        lines.append(f"注意：與「{entry['duplicate_of']}」內容完全相同"
                     "（重複牌組，可用清除重複牌組刪除）")
    if entry.get("error"):
        lines.append(f"讀取失敗：{entry['error']}")
        return "\n".join(lines)
    deck_ids = entry.get("deck_ids") or []
    if deck_ids:
        lines.append(format_deck_content(deck_ids, cards))
        return "\n".join(lines)
    path = entry.get("path")
    if path and os.path.isfile(path):
        try:
            text = _read_text(path).strip()
        except OSError as e:
            lines.append(f"讀取失敗：{e}")
            return "\n".join(lines)
        lines.append("牌表內容：")
        lines.append(text or "（空檔）")
        return "\n".join(lines)
    lines.append("（無 deck_ids 且找不到牌表檔，無法顯示內容）")
    return "\n".join(lines)


def deduplicate_saved_decks(base_dir=None, manager=None,
                            dry_run=False) -> dict:
    """自動刪除重複牌組（同目錄內指紋完全相同才刪）。

    只處理 data/decks/ 與 data/training_decks/ 內部重複，
    每群保留一份（使用中優先、其次最舊），其餘刪檔；
    主流/變體與跨目錄相同不刪。dry_run 只報告不刪。
    同步 manager.saved_decks（刪掉的名稱移除）。
    """
    base = _base(base_dir)
    active_name = getattr(manager, "active_deck_name", None) or None
    entries = list_selectable_decks(base)
    removed, errors, groups_info = [], [], []
    allowed_dirs = tuple(os.path.abspath(os.path.join(base, sub))
                         for sub in (USER_DECKS_SUBDIR,
                                     TRAINING_DECKS_SUBDIR))
    for group in _duplicate_groups(entries):
        keeper = _keeper(group, active_name)
        groups_info.append({"kept": keeper.get("name"),
                            "source": keeper.get("source"),
                            "duplicates": [e.get("name") for e in group
                                           if e is not keeper]})
        for entry in group:
            if entry is keeper:
                continue
            path = os.path.abspath(entry.get("path") or "")
            if not any(path.startswith(d + os.sep)
                       for d in allowed_dirs):
                errors.append(f"略過（不在牌組目錄內）：{path}")
                continue
            if not dry_run:
                try:
                    os.remove(path)
                except OSError as e:
                    errors.append(f"刪除失敗 {entry.get('name')}：{e}")
                    continue
                saved = getattr(manager, "saved_decks", None)
                if isinstance(saved, dict) \
                        and entry.get("source") == "user":
                    saved.pop(entry.get("name"), None)
            removed.append({"name": entry.get("name"), "path": path,
                            "source": entry.get("source"),
                            "kept": keeper.get("name")})
    result = {"ok": not errors, "dry_run": bool(dry_run),
              "removed": removed, "errors": errors,
              "groups": groups_info}
    result["message"] = format_dedupe_result(result)
    return result


def format_dedupe_result(result) -> str:
    result = result or {}
    removed = result.get("removed") or []
    if not removed and not result.get("errors"):
        return "重複牌組檢查：沒有完全相同的重複牌組，未刪除任何檔案。"
    verb = "將刪除" if result.get("dry_run") else "已刪除"
    lines = [f"重複牌組清理：{verb} {len(removed)} 份重複牌組："]
    for item in removed:
        lines.append(f"  {item.get('name')}（與保留的"
                     f"「{item.get('kept')}」完全相同）")
    for error in result.get("errors") or []:
        lines.append(f"  錯誤：{error}")
    return "\n".join(lines)


def select_saved_deck(entry, manager=None, base_dir=None) -> dict:
    """選取資料庫已有牌組並設為使用中（免反覆匯入）。

    entry 可為 list_selectable_decks 的一筆或牌組名稱。
    40 張 deck_ids 直接設為使用中（已在 manager.saved_decks
    且內容相同者只切換、不重寫檔；訓練池牌組複製一份到
    使用者牌組保存，訓練池原檔保留）；文字牌表經
    manager.import_deck_text 解析。張數不完整/無 manager
    明示失敗，不設錯牌。
    """
    result = {"ok": False, "name": None, "count": 0, "deck_ids": [],
              "error": None}
    if isinstance(entry, str):
        matches = [e for e in list_selectable_decks(base_dir)
                   if e.get("name") == entry]
        if not matches:
            result["error"] = f"資料庫找不到牌組：{entry}"
            return result
        entry = matches[0]
    entry = entry or {}
    if manager is None:
        result["error"] = "牌組管理器未載入，無法設為使用中"
        return result
    deck_ids = [str(i) for i in (entry.get("deck_ids") or [])]
    name = str(entry.get("name") or "").strip()
    cards = getattr(getattr(manager, "db", None), "cards", None)
    try:
        if len(deck_ids) == 40:
            saved = getattr(manager, "saved_decks", None)
            if isinstance(saved, dict) and name in saved and \
                    deck_fingerprint(saved[name]) == \
                    deck_fingerprint(deck_ids) and \
                    hasattr(manager, "set_active_deck"):
                manager.set_active_deck(name)
            elif hasattr(manager, "save_deck"):
                # 同名但內容不同不覆寫，改唯一名稱
                if isinstance(saved, dict) and name in saved:
                    info = infer_deck_class(deck_ids, cards)
                    name = auto_deck_name(
                        entry.get("class_name_zh")
                        or info.get("class_name_zh"), list(saved))
                manager.save_deck(name or auto_deck_name(
                    entry.get("class_name_zh")), deck_ids)
                name = getattr(manager, "active_deck_name", None) or name
            elif hasattr(manager, "import_deck_text"):
                raw = manager.import_deck_text(
                    "\n".join(deck_ids), name=name or None)
                if not (isinstance(raw, dict) and raw.get("ok")):
                    result["error"] = (
                        "選取牌組驗證未通過："
                        f"{(raw or {}).get('error') if isinstance(raw, dict) else raw}")
                    return result
                name = raw.get("name") or name
            else:
                manager.active_deck_name = name
                manager.active_deck_ids = list(deck_ids)
        elif entry.get("path") and os.path.isfile(entry["path"]) \
                and hasattr(manager, "import_deck_text"):
            raw = manager.import_deck_text(
                _read_text(entry["path"]), name=name or None)
            if not (isinstance(raw, dict) and raw.get("ok")):
                result["error"] = (
                    "選取牌組解析未通過："
                    f"{(raw or {}).get('error') if isinstance(raw, dict) else raw}")
                return result
            name = raw.get("name") or name
            deck_ids = list(raw.get("deck_ids") or
                            getattr(manager, "active_deck_ids", None)
                            or [])
        else:
            result["error"] = (
                f"選取的牌組不是完整 40 張（目前 "
                f"{len(deck_ids) or entry.get('count') or 0} 張），"
                "不設為使用中")
            return result
    except Exception as e:
        result["error"] = f"設為使用中失敗：{e}"
        return result
    active_ids = list(getattr(manager, "active_deck_ids", None)
                      or deck_ids)
    result.update({"ok": len(active_ids) == 40,
                   "name": getattr(manager, "active_deck_name", None)
                   or name,
                   "count": len(active_ids), "deck_ids": active_ids})
    if not result["ok"]:
        result["error"] = "設為使用中後張數不完整，請檢查牌組檔"
        return result
    _attach_deck_content(result, manager=manager, base_dir=base_dir)
    return result


def add_training_deck(text, name=None, base_dir=None, cards=None,
                      alias_index=None) -> dict:
    """把牌表加入訓練池 data/training_decks/<名稱>.txt。

    cards 提供時先以 parse_deck_text 驗證（不通過不存檔）；
    未提供時只粗估張數存檔並在 warnings 明示未驗證卡名。
    回傳 {ok, name, path, count, warnings, unknown, error}。
    """
    result = {"ok": False, "name": None, "path": None, "count": 0,
              "warnings": [], "unknown": [], "error": None}
    if not str(text or "").strip():
        result["error"] = "牌表內容為空"
        return result
    deck_name = _safe_name(name, fallback="")
    if cards:
        try:
            from module_3_belief_tracker import parse_deck_text
            parsed = parse_deck_text(text, cards,
                                     alias_index=alias_index)
        except Exception as e:
            result["error"] = f"牌表驗證失敗：{e}"
            return result
        result["count"] = parsed.get("count") or 0
        result["warnings"] = list(parsed.get("warnings") or [])
        result["unknown"] = list(parsed.get("unknown") or [])
        if not parsed.get("ok"):
            result["error"] = parsed.get("error") or "牌表驗證未通過"
            return result
        deck_name = deck_name or _safe_name(parsed.get("name"),
                                            fallback="")
    else:
        result["count"] = count_deck_text_cards(text)
        result["warnings"].append(
            "未驗證卡名（卡片資料庫未載入），僅粗估張數存檔")
        if result["count"] != 40:
            result["warnings"].append(
                f"粗估張數 {result['count']}，不是 40 張")
    if not deck_name:
        # Step57：未命名自動以職業_日期命名（推斷不出用牌組_日期）
        ids = []
        if cards:
            try:
                from module_3_belief_tracker import parse_deck_text
                ids = parse_deck_text(text, cards,
                                      alias_index=alias_index
                                      ).get("deck_ids") or []
            except Exception:
                ids = []
        info = infer_deck_class(ids, cards)
        directory = os.path.join(_base(base_dir), TRAINING_DECKS_SUBDIR)
        try:
            existing = {os.path.splitext(fn)[0]
                        for fn in os.listdir(directory)}
        except OSError:
            existing = set()
        deck_name = auto_deck_name(info.get("class_name_zh"), existing)
    directory = os.path.join(_base(base_dir), TRAINING_DECKS_SUBDIR)
    path = os.path.join(directory, f"{deck_name}.txt")
    try:
        os.makedirs(directory, exist_ok=True)
        if os.path.exists(path):
            result["warnings"].append(f"覆寫既有訓練牌組：{deck_name}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(text).rstrip() + "\n")
    except OSError as e:
        result["error"] = f"存檔失敗：{e}"
        return result
    result.update({"ok": True, "name": deck_name, "path": path})
    return result


def _save_training_official(result, name, base_dir):
    """存官方匯入的 40 張 deck_ids 到訓練池。

    deck_ids 已由分享頁掃描確認恰好 40 張（有卡池時已過濾
    衍生物），存檔時不再重跑文字驗證。
    """
    deck_name = name or result.get("name") or auto_deck_name(
        result.get("class_name_zh"))
    if not name:
        # Step57 自動命名不覆寫既有訓練牌組：同名不同內容加序號
        directory = os.path.join(_base(base_dir), TRAINING_DECKS_SUBDIR)
        try:
            existing = {os.path.splitext(fn)[0]
                        for fn in os.listdir(directory)}
        except OSError:
            existing = set()
        if deck_name in existing:
            deck_name = auto_deck_name(
                result.get("class_name_zh"), existing)
    saved = add_training_deck(
        "\n".join(result["deck_ids"]), name=deck_name,
        base_dir=base_dir)
    saved["warnings"] = [w for w in saved.get("warnings") or []
                         if "未驗證卡名" not in w]
    saved["kind"] = result.get("kind")
    saved["deck_ids"] = result["deck_ids"]
    return saved


def add_training_deck_from_official(content, name=None, base_dir=None,
                                    manager=None, fetcher=None) -> dict:
    """以官方分享連結加入訓練池（不設為使用中）。

    解析出恰好 40 個 deck_ids 才存檔（內部以 card_id 文字格式
    保存，供既有訓練輪替解析）；失敗明示原因與引導。
    """
    result = _deck_import_module().resolve_import_input(
        content, manager=manager, fetcher=fetcher, name=name,
        import_active=False)
    if not result.get("ok") or len(result.get("deck_ids") or []) != 40:
        return {"ok": False, "name": None, "path": None, "count": 0,
                "warnings": [], "unknown": [],
                "error": result.get("error") or "官方匯入未成功",
                "guidance": result.get("guidance"),
                "kind": result.get("kind")}
    return _attach_deck_content(
        _save_training_official(result, name, base_dir),
        manager=manager, base_dir=base_dir)


def add_training_deck_from_qr(path, name=None, base_dir=None,
                              manager=None, fetcher=None) -> dict:
    """以官方 QR 圖片加入訓練池（不設為使用中）。"""
    result = import_qr_image_file(
        path, manager=manager, fetcher=fetcher, name=name,
        import_active=False)
    if not result.get("ok") or len(result.get("deck_ids") or []) != 40:
        return {"ok": False, "name": None, "path": None, "count": 0,
                "warnings": [], "unknown": [],
                "error": result.get("error") or "QR 匯入未成功",
                "guidance": result.get("guidance"),
                "kind": result.get("kind"),
                "qr_contents": result.get("qr_contents") or [],
                "decoder": result.get("decoder")}
    saved = _attach_deck_content(
        _save_training_official(result, name, base_dir),
        manager=manager, base_dir=base_dir)
    saved["qr_contents"] = result.get("qr_contents") or []
    saved["decoder"] = result.get("decoder")
    return saved


def _call_with_supported_kwargs(func, candidates: dict):
    """依函式簽名只傳它接受的參數（evolution 介面由子任務 B 定義，
    此處容忍參數命名差異，不盲猜位置參數）。"""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD
           for p in params.values()):
        return func(**candidates)
    kwargs = {k: v for k, v in candidates.items() if k in params}
    return func(**kwargs)


def _evolution_func(attr):
    """try import evolution.<attr>；不存在回 (None, 原因)。"""
    try:
        import evolution
    except Exception as e:
        return None, f"evolution 模組未就緒（{e}）"
    func = getattr(evolution, attr, None)
    if not callable(func):
        return None, f"evolution.{attr} 未就緒（函式不存在）"
    return func, None


def evaluate_deck_vs_meta(deck_path=None, deck_text=None, name=None,
                          base_dir=None, log_callback=None,
                          db=None, deck_ids=None, games=None) -> dict:
    """與主流對弈評估（呼叫 evolution.evaluate_deck_vs_meta）。

    evolution 未就緒時回 {ok: False, ready: False, message}，
    不 crash。成功回 {ok: True, ready: True, result}。
    實際介面（子任務 B）：evaluate_deck_vs_meta(deck_ids, db, ...)
    -> {winrate, games, wins, losses, draws, per_archetype, ...}；
    本 wrapper 負責把牌表文字/檔案解析成 deck_ids 並載入 db。
    """
    func, reason = _evolution_func("evaluate_deck_vs_meta")
    if func is None:
        return {"ok": False, "ready": False, "result": None,
                "message": f"評估功能未就緒：{reason}，"
                           "請等自我演進模組完成後再試"}
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        params = {}
    if "deck_ids" in params:
        return _evaluate_with_deck_ids(
            func, params, deck_path=deck_path, deck_text=deck_text,
            db=db, deck_ids=deck_ids, games=games)
    candidates = {
        "deck_path": deck_path, "path": deck_path,
        "deck_text": deck_text, "text": deck_text,
        "name": name, "deck_name": name,
        "base_dir": _base(base_dir),
        "log_callback": log_callback, "callback": log_callback,
        "on_log": log_callback,
    }
    try:
        result = _call_with_supported_kwargs(func, candidates)
    except Exception as e:
        return {"ok": False, "ready": True, "result": None,
                "message": f"評估執行失敗：{e}"}
    return {"ok": True, "ready": True, "result": result,
            "message": "評估完成"}


def _evaluate_with_deck_ids(func, params, deck_path=None,
                            deck_text=None, db=None, deck_ids=None,
                            games=None) -> dict:
    """evolution 實際介面路徑：解析牌表 -> deck_ids，載入 db 後評估。"""
    try:
        if db is None:
            from module_1_database import CardDatabase
            db = CardDatabase()
        cards = getattr(db, "cards", db)
        if not cards:
            return {"ok": False, "ready": True, "result": None,
                    "message": "評估失敗：卡片資料庫為空，"
                               "請先跑 crawl / build-meta"}
        if deck_ids is None:
            text = deck_text
            if not str(text or "").strip() and deck_path:
                text = _read_text(deck_path)
            if not str(text or "").strip():
                return {"ok": False, "ready": True, "result": None,
                        "message": "評估失敗：沒有牌表內容，"
                                   "請先以分享連結/QR 加入訓練池"}
            try:
                from build_meta import load_name_ja_cache
                alias_index = load_name_ja_cache()
            except Exception:
                alias_index = {}
            from module_3_belief_tracker import parse_deck_text
            parsed = parse_deck_text(text, cards,
                                     alias_index=alias_index)
            if not parsed.get("ok"):
                detail = parsed.get("error") or "牌表解析未通過"
                unknown = parsed.get("unknown") or []
                if unknown:
                    detail += "；未知卡名：" + "、".join(
                        str(u) for u in unknown[:10])
                return {"ok": False, "ready": True, "result": None,
                        "message": f"評估失敗：{detail}"}
            deck_ids = parsed["deck_ids"]
        kwargs = {}
        if games is not None and "games" in params:
            kwargs["games"] = games
        result = func(deck_ids, db, **kwargs)
    except Exception as e:
        return {"ok": False, "ready": True, "result": None,
                "message": f"評估執行失敗：{e}"}
    return {"ok": True, "ready": True, "result": result,
            "message": "評估完成"}


def start_evolution(log_callback=None, base_dir=None, **kwargs) -> dict:
    """同步呼叫 evolution.run_evolution（UI 會放背景執行緒跑）。

    未就緒回 {ok: False, ready: False, message}，不 crash。
    log_callback 若 run_evolution 接受 log_callback/callback/on_log
    參數會傳入，供 UI log 區即時顯示。
    """
    func, reason = _evolution_func("run_evolution")
    if func is None:
        return {"ok": False, "ready": False, "result": None,
                "message": f"自我演進未就緒：{reason}，"
                           "請等自我演進模組完成後再試"}
    candidates = {
        "base_dir": _base(base_dir),
        "log_callback": log_callback, "callback": log_callback,
        "on_log": log_callback, "progress_callback": log_callback,
        **kwargs,
    }
    try:
        result = _call_with_supported_kwargs(func, candidates)
    except Exception as e:
        return {"ok": False, "ready": True, "result": None,
                "message": f"自我演進執行失敗：{e}"}
    return {"ok": True, "ready": True, "result": result,
            "message": "自我演進完成"}


def _active_deck_from_manager(manager):
    """(name, deck_ids)；manager 無使用中牌組時 ids 為 []。"""
    ids = list(getattr(manager, "active_deck_ids", None) or [])
    name = getattr(manager, "active_deck_name", None) or None
    return name, ids


def start_variant_evolution(manager=None,
                            generations=DEFAULT_EVOLUTION_GENERATIONS,
                            population=DEFAULT_EVOLUTION_POPULATION,
                            base_dir=None, log_callback=None,
                            should_stop=None) -> dict:
    """變體演進：以匯入的使用中牌組為母體自然演進（Step49C 主流程）。

    呼叫並行子任務介面 evolution.run_evolution_from_deck(
    deck_ids, deck_name=None, generations=5, population=16,
    log_callback=None, should_stop=None) -> dict（ok/原勝率/
    最佳變體/歷史）。無使用中牌組明示先匯入、不呼叫演進；
    函式缺席明示未就緒（友善降級，不 crash、不假裝成功）。
    回傳 {ok, ready, result, message, guidance, parent_name,
    parent_count}。
    """
    outcome = {"ok": False, "ready": True, "result": None,
               "message": None, "guidance": None,
               "parent_name": None, "parent_count": 0}
    try:
        mgr = manager if manager is not None else _make_deck_manager()
    except Exception as e:
        outcome["message"] = f"卡片資料庫載入失敗：{e}"
        outcome["guidance"] = "請先跑 crawl / build-meta"
        return outcome
    parent_name, deck_ids = _active_deck_from_manager(mgr)
    outcome["parent_name"] = parent_name
    outcome["parent_count"] = len(deck_ids)
    if len(deck_ids) != 40:
        outcome["message"] = "尚無使用中牌組（或張數不完整），無法演進變體"
        outcome["guidance"] = (
            "請先在「1 匯入牌組」以分享連結/QR "
            "匯入使用中牌組，再回來演進")
        return outcome
    func, reason = _evolution_func("run_evolution_from_deck")
    if func is None:
        outcome["ready"] = False
        outcome["message"] = (
            f"變體演進未就緒：{reason}，"
            "請等 evolution.run_evolution_from_deck 完成後再試")
        return outcome
    try:
        generations = max(1, int(generations))
        population = max(2, int(population))
    except (TypeError, ValueError):
        outcome["message"] = "世代/族群參數須為正整數"
        return outcome
    candidates = {
        "deck_ids": deck_ids,
        "deck_name": parent_name or "使用中牌組",
        "generations": generations,
        "population": population,
        "log_callback": log_callback,
        "should_stop": should_stop,
    }
    # base_dir 非約定介面參數：對方明確接受才傳，避免 **kwargs 污染
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        params = {}
    if "base_dir" in params:
        candidates["base_dir"] = _base(base_dir)
    try:
        result = _call_with_supported_kwargs(func, candidates)
    except Exception as e:
        outcome["message"] = f"變體演進執行失敗：{e}"
        return outcome
    outcome["result"] = result
    if isinstance(result, dict) and result.get("ok") is False:
        outcome["message"] = (result.get("error")
                              or result.get("message")
                              or "變體演進未成功（原因未明）")
        outcome["guidance"] = result.get("guidance")
        return outcome
    outcome["ok"] = True
    outcome["message"] = "變體演進完成"
    return outcome


def _first_value(mapping, keys):
    for key in keys:
        if isinstance(mapping, dict) and mapping.get(key) is not None:
            return mapping[key]
    return None


def _winrate_text(value):
    if value is None:
        return "n/a（未提供）"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(value)


def format_variant_evolution_result(outcome: dict) -> str:
    """變體演進結果顯示（純函式）：母體/原勝率/最佳變體勝率與
    存檔路徑/歷史。容忍中英鍵名（並行子任務回傳格式未定版時
    不捏造缺席欄位，明示未提供）。"""
    outcome = outcome or {}
    lines = []
    parent = outcome.get("parent_name")
    if parent:
        lines.append(f"母體牌組：{parent}"
                      f"（{outcome.get('parent_count')} 張）")
    if not outcome.get("ok"):
        lines.append(outcome.get("message") or "變體演進未完成")
        if outcome.get("guidance"):
            lines.append(f"引導：{outcome['guidance']}")
        return "\n".join(lines)
    result = outcome.get("result")
    lines.append(outcome.get("message") or "變體演進完成")
    if not isinstance(result, dict):
        lines.append(f"結果：{result}")
        return "\n".join(lines)
    original = _first_value(result, (
        "original_winrate", "base_winrate", "parent_winrate",
        "seed_winrate", "原勝率", "母體勝率"))
    lines.append(f"母體原勝率：{_winrate_text(original)}")
    best = _first_value(result, (
        "best_variant", "best", "最佳變體", "best_deck"))
    if isinstance(best, dict):
        best_wr = _first_value(best, ("winrate", "勝率", "best_winrate"))
        lines.append(f"最佳變體勝率：{_winrate_text(best_wr)}")
        best_name = _first_value(best, ("name", "deck_name", "名稱"))
        if best_name:
            lines.append(f"最佳變體：{best_name}")
        saved = _first_value(best, (
            "saved_path", "path", "save_path", "存檔路徑"))
        if saved:
            lines.append(f"最佳變體存檔：{saved}")
        if best.get("note"):
            lines.append(f"最佳變體說明：{best['note']}")
        # Step58：明示換了哪些牌（原牌組 vs 變體逐卡差異）
        diff_text = best.get("diff_text")
        if not diff_text and isinstance(best.get("diff"), dict):
            try:
                from evolution import format_deck_diff
                diff_text = format_deck_diff(
                    best["diff"],
                    base_name=outcome.get("parent_name") or "原牌組")
            except Exception:
                diff_text = None
        if diff_text:
            lines.append(diff_text)
        elif best.get("diff_count") is not None:
            lines.append(
                f"與原牌組差 {best['diff_count']} 張"
                "（明細未提供）")
    elif best is not None:
        lines.append(f"最佳變體：{best}")
    saved_top = _first_value(result, (
        "saved_path", "save_path", "path", "存檔路徑"))
    if saved_top and not any(str(saved_top) in ln for ln in lines):
        lines.append(f"存檔路徑：{saved_top}")
    history = _first_value(result, ("history", "歷史")) or []
    if isinstance(history, list) and history:
        lines.append("演進歷史：")
        for entry in history:
            if isinstance(entry, dict):
                gen = _first_value(entry, ("generation", "世代", "gen"))
                wr = _first_value(entry, (
                    "best_winrate", "winrate", "最佳勝率", "勝率"))
                lines.append(f"  第 {gen} 代：最佳勝率 "
                             f"{_winrate_text(wr)}")
            else:
                lines.append(f"  {entry}")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    if result.get("note"):
        lines.append(f"註：{result['note']}")
    return "\n".join(lines)


def extract_episodes_per_sec(result):
    """從 targeted 結果/progress 取 episodes/sec（純函式）；
    後端未提供回 None（不自行推算冒充實測）。"""
    if not isinstance(result, dict):
        return None
    value = _first_value(result, (
        "episodes_per_sec", "episodes_sec", "eps", "ep_per_sec",
        "throughput_eps", "episodes_per_second"))
    if value is not None:
        return value
    for nested_key in ("training_stats", "stats", "train_stats",
                       "targeted_stats"):
        nested = result.get(nested_key)
        if isinstance(nested, dict):
            value = extract_episodes_per_sec(nested)
            if value is not None:
                return value
    return None


def start_overnight_training(manager=None, hours=8.0,
                             episodes_per_round=200, workers=0,
                             base_dir=None, log_callback=None,
                             should_stop=None) -> dict:
    """睡眠持續訓練（Step58）：整夜循環針對性訓練+演進+CR。

    無使用中牌組明示先匯入；回傳 overnight_training
    .run_overnight 結果（含 state/checkpoint 資訊）。
    """
    try:
        mgr = manager if manager is not None else _make_deck_manager()
    except Exception as e:
        return {"ok": False, "error": f"卡片資料庫載入失敗：{e}",
                "guidance": "請先跑 crawl / build-meta"}
    main_ids = list(getattr(mgr, "active_deck_ids", None) or [])
    main_name = getattr(mgr, "active_deck_name", None) or "使用中牌組"
    if len(main_ids) != 40:
        return {"ok": False,
                "error": "尚無使用中牌組（或張數不完整）",
                "guidance": "請先在「1 匯入牌組」以分享連結/QR 匯入"}
    from overnight_training import run_overnight
    return run_overnight(
        main_ids, main_name=main_name,
        db=getattr(mgr, "db", None), hours=hours,
        episodes_per_round=episodes_per_round, workers=workers,
        base_dir=base_dir, log_callback=log_callback,
        should_stop=should_stop)


def start_ladder_sandbox(manager=None, hours=8.0, max_rounds=None,
                         games_per_agent=6, base_dir=None,
                         log_callback=None, should_stop=None,
                         reset=False, record_replays=False,
                         agents_per_class=(
                             SANDBOX_AGENTS_PER_CLASS_DEFAULT),
                         workers=DEFAULT_WORKERS,
                         policy_mode="model",
                         model_batch_size=None,
                         progress_callback=None,
                         weights_path=None,
                         sandbox_mode="general",
                         copies_per_deck=None) -> dict:
    """天梯沙盒（Step59/64/66）：每職業 AI 數量與同時
    打牌 worker 數可調整、CR 配對。

    agents_per_class 預設 10、範圍 1-100；既有沙盒調大自動
    補新 AI、調小保留高 CR 其餘封存。workers -1 自動/
    1 單程序/2/4/8 同時打牌（spawn 平行，失敗後端
    明示降級）。不需使用中牌組；manager 有 db 時共用
    卡池，否則 ladder_sandbox 自行載入。
    """
    from ladder_sandbox import (parse_agents_per_class,
                                parse_copies_per_deck,
                                parse_sandbox_mode, run_sandbox)
    agents_per_class = parse_agents_per_class(agents_per_class)
    if copies_per_deck is not None:
        copies_per_deck = parse_copies_per_deck(copies_per_deck)
    sandbox_mode = parse_sandbox_mode(sandbox_mode)
    workers = parse_workers(workers)
    db = getattr(manager, "db", None) if manager is not None else None
    return run_sandbox(
        db=db, hours=hours, max_rounds=max_rounds,
        games_per_agent=games_per_agent,
        agents_per_class=agents_per_class, base_dir=base_dir,
        log_callback=log_callback, should_stop=should_stop,
        reset=reset, record_replays=record_replays,
        workers=workers, policy_mode=policy_mode,
        model_batch_size=model_batch_size,
        progress_callback=progress_callback,
        weights_path=weights_path, sandbox_mode=sandbox_mode,
        copies_per_deck=copies_per_deck,
        alias_probe_persist=True)

def run_sandbox_showcase(manager=None, base_dir=None,
                         seed=None, policy_mode="model",
                         selected_deck=None,
                         sandbox_mode="general") -> dict:
    """現場推演一局展示訓練成果（Step61，不存檔不改 CR）。

    Step160：selected_deck 給定時改以選取的已匯入牌組
    隨機配相近段位（CR）對手推演一局供回放。
    """
    from ladder_sandbox import run_showcase_game
    db = getattr(manager, "db", None) if manager is not None else None
    # 線KS255：傳訓練環境模式，主流專用只配主流代表
    return run_showcase_game(db=db, base_dir=base_dir, seed=seed,
                             policy_mode=policy_mode,
                             selected_deck=selected_deck,
                             sandbox_mode=sandbox_mode)


def list_imported_decks_for_replay(base_dir=None, cards=None) -> list:
    """Step160：回放可選取的已匯入牌組（data/decks/，40 張）。

    只列使用者匯入牌組（source=user）且 deck_ids 完整 40 張
    者；尚無回空列，UI 明示先匯入，不捏造。
    """
    return [e for e in list_selectable_decks(base_dir, cards=cards)
            if e.get("source") == "user"
            and len(e.get("deck_ids") or []) == 40
            and not e.get("error")]


def load_sandbox_leaderboard(base_dir=None,
                             sandbox_mode="general") -> dict:
    """讀既有沙盒狀態供排行榜/圓餅圖/冠軍顯示（不建立新狀態）。"""
    from ladder_sandbox import (
        class_champions, cr_class_distribution,
        filter_user_decks, format_cr_class_distribution,
        format_leaderboard, leaderboard, load_selected_user_decks,
        load_state, load_user_decks, meta_deck_standings,
        parse_sandbox_mode,
        sandbox_mode_label, user_deck_rankings)
    sandbox_mode = parse_sandbox_mode(sandbox_mode)
    state = load_state(base_dir, sandbox_mode)
    if state is None:
        distribution = cr_class_distribution(None)
        return {"exists": False, "state": None, "rows": [],
                "sandbox_mode": sandbox_mode,
                "sandbox_mode_label":
                    sandbox_mode_label(sandbox_mode),
                "agents_per_class":
                    SANDBOX_AGENTS_PER_CLASS_DEFAULT,
                "copies_per_deck":
                    SANDBOX_COPIES_PER_DECK_DEFAULT,
                "cr_distribution": distribution,
                "cr_distribution_text":
                    format_cr_class_distribution(
                        distribution=distribution),
                "champions": [], "user_rows": [], "meta_rows": [],
                "text": "尚無天梯沙盒紀錄：按「啟動天梯沙盒」"
                        "建立族群（每職業 AI 數量可調整，"
                        "預設 10 名；需先 build-meta 填滿"
                        "主流構築）。"}
    distribution = cr_class_distribution(state)
    return {"exists": True, "state": state,
            "sandbox_mode": sandbox_mode,
            "sandbox_mode_label": sandbox_mode_label(sandbox_mode),
            "rows": leaderboard(state),
            # 線KU255：主流專用按套牌彙總（一般模式空列，
            # 維持原副本明細榜）
            "meta_rows": (meta_deck_standings(state)
                          if sandbox_mode == "meta_only"
                          else []),
            "agents_per_class": _sandbox_ui_int(
                state.get("agents_per_class"),
                SANDBOX_AGENTS_PER_CLASS_DEFAULT)
            or SANDBOX_AGENTS_PER_CLASS_DEFAULT,
            "copies_per_deck": _sandbox_ui_int(
                state.get("copies_per_deck"),
                SANDBOX_COPIES_PER_DECK_DEFAULT)
            or SANDBOX_COPIES_PER_DECK_DEFAULT,
            "cr_distribution": distribution,
            "cr_distribution_text":
                format_cr_class_distribution(
                    distribution=distribution),
            # 線KX255：冠軍依模式挑（meta_only 僅主流代表）；
            # 匯入牌組不入主流專用名單，該模式不顯示匯入
            # 排名（原顯示未進名單金色列，易誤認混入訓練）
            "champions": class_champions(
                state, sandbox_mode=sandbox_mode),
            "user_rows": ([] if sandbox_mode == "meta_only"
                          else user_deck_rankings(
                              state, filter_user_decks(
                                  load_user_decks(base_dir),
                                  load_selected_user_decks(
                                      base_dir)))),
            "text": format_leaderboard(state)}

def reset_ladder_sandbox(base_dir=None,
                         sandbox_mode="general") -> dict:
    """重置沙盒：封存舊狀態與回放（不刪除），下次啟動重建。"""
    from ladder_sandbox import archive_state, parse_sandbox_mode
    backup = archive_state(base_dir,
                           parse_sandbox_mode(sandbox_mode))
    replay_backup = None
    try:
        from sandbox_replay import archive_replays
        replay_backup = archive_replays(base_dir)
    except Exception:
        pass
    if backup is None and replay_backup is None:
        return {"ok": True, "archived": None,
                "message": "尚無沙盒狀態，無需重置"}
    parts = []
    if backup:
        parts.append(f"舊沙盒狀態已封存為 {backup}")
    if replay_backup:
        parts.append(f"舊對局回放已封存為 {replay_backup}")
    return {"ok": True, "archived": backup,
            "message": "，".join(parts) + "，下次啟動將重新建立族群"}


def load_sandbox_replays(base_dir=None,
                         sandbox_mode="general") -> dict:
    """讀冠軍/精選對局回放清單（Step60，不建立新回放）。

    線KX255：回放檔兩模式共用，主流專用清單過濾含
    新變體的舊一般模式回放，不洩漏變體對局；一般
    模式維持全清單。
    """
    from ladder_sandbox import parse_sandbox_mode
    from sandbox_replay import (format_replay_list, load_replays,
                                replay_summary)
    replays = load_replays(base_dir)
    if parse_sandbox_mode(sandbox_mode) == "meta_only":
        def _is_variant_replay(replay):
            meta = replay.get("meta") or {}
            names = list(replay.get("player_names") or []) + [
                meta.get("agent_a_name"),
                meta.get("agent_b_name")]
            return any("新變體" in str(name or "")
                       for name in names)
        replays = [r for r in replays
                   if isinstance(r, dict)
                   and not _is_variant_replay(r)]
    return {"exists": bool(replays), "replays": replays,
            "summaries": [replay_summary(r) for r in replays],
            "text": format_replay_list(replays)}


# Step54：對手機制明示（反方同步變強 + league 快照池）
# Step55：正反方零和獎勵 + 防過擬合明示
try:
    from anti_overfit import ANTI_OVERFIT_HINT as _ANTI_HINT
    from reward_system import REWARD_MECHANISM_HINT as _REWARD_HINT
except Exception:  # 模組缺席時明示文字仍完整（不假裝功能）
    _ANTI_HINT = "防過擬合機制載入失敗，請更新程式。"
    _REWARD_HINT = "獎勵機制載入失敗，請更新程式。"
TARGETED_MECHANISM_HINT = (
    "對手機制：反方會同步變強（self-play 共用模型，約半數"
    "對局對手用最新權重、雙方樣本都訓練）+ league 歷史"
    "快照池（其餘對局輪替初始/歷史快照，防策略循環與"
    "遺忘舊策略；歷史局只訓練主方樣本）。訓練前/後勝率"
    "為相對指標（對手也變強，持平不代表沒進步）。"
    + _REWARD_HINT + _ANTI_HINT
    + "天梯 CR：模型與對手構築依 CR 配對、勝負增減分"
      "（Epic 1650/Ultimate 1750/Legend 1850，"
      "CR>=1850 且全體前 5% 為 Beyond），"
      "結果顯示 CR 變化。"
      "沙盒相輔相成（Step78）：沙盒與訓練共用同一模型，"
      "沙盒高 CR 構築加入對手池、模型對局樣本混入梯度"
      "更新，訓練後沙盒 CR 向 1500 壓縮以新模型重新定位。")


def start_targeted_training(manager=None, episodes=200,
                            games_per_opponent=2, base_dir=None,
                            log_callback=None,
                            progress_callback=None,
                            workers=DEFAULT_WORKERS,
                            should_stop=None) -> dict:
    """針對性訓練：使用中牌組為主方 vs 全部主流+變體輪替。

    manager 未注入時自行建立（載入已存牌組並設使用中）；
    無使用中牌組明示先以分享連結/QR 匯入。
    Step54：opponent_league 預設啟用（反方同步變強 +
    league 歷史快照池，見 TARGETED_MECHANISM_HINT）；
    後端不支援時不傳入、結果明示。
    workers：平行訓練 worker 數（-1 自動偵測，Step49C）；
    targeted_training.run_targeted_training 接受 workers 才傳入，
    不接受時明示降級警告（workers_applied=False），不假裝平行。
    Step114：should_stop() 回 True 時在階段邊界提前結束
    （前/後評估為對手邊界，訓練中為 episode 邊界）；
    後端不接受時不傳入。
    """
    try:
        mgr = manager if manager is not None else _make_deck_manager()
    except Exception as e:
        return {"ok": False, "error": f"卡片資料庫載入失敗：{e}",
                "guidance": "請先跑 crawl / build-meta"}
    main_ids = list(getattr(mgr, "active_deck_ids", None) or [])
    main_name = getattr(mgr, "active_deck_name", None) or "使用中牌組"
    if len(main_ids) != 40:
        return {"ok": False,
                "error": "尚無使用中牌組（或張數不完整）",
                "guidance": "請先在「1 匯入牌組」以分享連結/QR "
                            "匯入使用中牌組"}
    try:
        workers_value = parse_workers(workers)
    except ValueError as e:
        return {"ok": False, "error": str(e),
                "guidance": "worker 數請選自動/1/2/4/8"}
    try:
        from targeted_training import run_targeted_training
    except Exception as e:
        return {"ok": False, "error": f"針對性訓練模組未就緒：{e}"}
    kwargs = {
        "main_name": main_name,
        "db": getattr(mgr, "db", None), "episodes": episodes,
        "games_per_opponent": games_per_opponent,
        "base_dir": base_dir,
        "log_callback": log_callback,
        "progress_callback": progress_callback,
    }
    try:
        params = inspect.signature(run_targeted_training).parameters
    except (TypeError, ValueError):
        params = {}
    workers_applied = ("workers" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params.values()))
    if workers_applied:
        kwargs["workers"] = workers_value
    league_applied = ("opponent_league" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params.values()))
    if league_applied:
        kwargs["opponent_league"] = True
    stop_applied = ("should_stop" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params.values()))
    if stop_applied:
        kwargs["should_stop"] = should_stop
    result = run_targeted_training(main_ids, **kwargs)
    if isinstance(result, dict):
        result = dict(result)
        result.setdefault("workers_requested", workers_value)
        result["workers_applied"] = workers_applied
        result["opponent_league_applied"] = league_applied
        if not workers_applied:
            warnings = list(result.get("warnings") or [])
            warnings.append(
                f"平行訓練未就緒：targeted_training 尚不支援 "
                f"workers={format_workers(workers_value)}，"
                "本次以既有單程序方式執行")
            result["warnings"] = warnings
    return result


def format_targeted_result(result: dict) -> str:
    """針對性訓練結果顯示：委派 targeted_training 格式化（各對手
    勝率前後/整體精準度），再補 workers 與 episodes/sec
    （後端有提供才顯示，不推算冒充）。"""
    try:
        from targeted_training import format_targeted_result as _fmt
        text = _fmt(result)
    except Exception:
        text = str(result)
    if not isinstance(result, dict):
        return text
    extra = []
    if result.get("workers_requested") is not None \
            and "平行 worker" not in text:
        applied = result.get("workers_applied")
        suffix = "" if applied else "（後端未支援，已降級）"
        extra.append(
            f"平行 worker 數："
            f"{format_workers(result['workers_requested'])}{suffix}")
    eps = extract_episodes_per_sec(result)
    if eps is not None and "episodes/sec" not in text:
        try:
            extra.append(f"訓練速度：{float(eps):.2f} episodes/sec")
        except (TypeError, ValueError):
            extra.append(f"訓練速度：{eps} episodes/sec")
    return "\n".join([text, *extra]) if extra else text


# ---------------------------------------------------------------------------
# 顯示格式化（純函式）
# ---------------------------------------------------------------------------

def format_import_result(result: dict) -> str:
    lines = []
    if result.get("ok"):
        lines.append(f"匯入成功：{result.get('name')}，"
                     f"{result.get('count')} 張，已設為使用中牌組")
    else:
        lines.append(f"匯入失敗：{result.get('error') or '原因未明'}")
        if result.get("count"):
            lines.append(f"已辨識 {result['count']} 張")
    for unknown in result.get("unknown") or []:
        lines.append(f"未知卡名：{unknown}")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    return "\n".join(lines)


def format_training_deck_result(result: dict) -> str:
    lines = []
    if result.get("ok"):
        lines.append(f"已加入訓練池：{result.get('name')}，"
                     f"{result.get('count')} 張")
        lines.append(f"存檔位置：{result.get('path')}")
    else:
        lines.append(f"加入失敗：{result.get('error') or '原因未明'}")
    for unknown in result.get("unknown") or []:
        lines.append(f"未知卡名：{unknown}")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    if result.get("guidance"):
        lines.append(f"引導：{result['guidance']}")
    if result.get("ok") and result.get("deck_content_text"):
        lines.append(result["deck_content_text"])
    if result.get("ok") and result.get("reference_comparison_text"):
        lines.append(result["reference_comparison_text"])
    return "\n".join(lines)


def format_evaluation_result(outcome: dict) -> str:
    if not outcome.get("ready"):
        return outcome.get("message") or "評估功能未就緒"
    if not outcome.get("ok"):
        return outcome.get("message") or "評估執行失敗"
    result = outcome.get("result")
    if isinstance(result, dict):
        lines = ["與主流對弈評估結果："]
        winrate = result.get("winrate")
        if winrate is None:
            lines.append("  綜合勝率：無法評估（主流池為空或無對局）")
        else:
            lines.append(
                f"  綜合勝率：{winrate * 100:.1f}%"
                f"（{result.get('wins', 0)}勝{result.get('losses', 0)}敗"
                f"{result.get('draws', 0)}和，共 {result.get('games', 0)} 局）")
        if result.get("repaired"):
            lines.append("  注意：牌組不合法，已自動修復後評估"
                         "（結果不完全代表原牌表）")
        per_arch = result.get("per_archetype") or {}
        if isinstance(per_arch, dict) and per_arch:
            lines.append("  各主流構築：")
            for slug, stat in per_arch.items():
                if not isinstance(stat, dict):
                    continue
                wr = stat.get("winrate")
                wr_text = f"{wr * 100:.1f}%" if wr is not None else "未評估"
                lines.append(
                    f"    {stat.get('name') or slug}：{wr_text}"
                    f"（{stat.get('games', 0)} 局）")
        for warning in result.get("warnings") or []:
            lines.append(f"  警告：{warning}")
        known = {"winrate", "games", "wins", "losses", "draws",
                 "repaired", "per_archetype", "warnings", "class_id"}
        for key, value in result.items():
            if key not in known:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)
    return f"與主流對弈評估結果：{result}"


def format_training_status(status: dict) -> str:
    w = status["weights"]
    if w["exists"]:
        size_mb = w["size_bytes"] / (1024 * 1024)
        weights_line = (f"訓練權重：存在，{size_mb:.2f} MB，"
                        f"更新時間 {w['mtime_str']}")
    else:
        weights_line = ("訓練權重：尚不存在"
                        "（data/sv_eval_model_v2.pt），請先跑訓練")
    c = status["calibration"]
    if not c["exists"]:
        calib_line = "勝率校準：尚無 calibration.json，請跑 calibrate"
    elif c["error"]:
        calib_line = f"勝率校準：檔案損壞（{c['error']}），請重跑 calibrate"
    else:
        calib_line = (f"勝率校準：方法 {c['method']}，"
                      f"樣本 {c['n_samples']}，"
                      f"Brier {c['brier_before']} -> {c['brier_after']}")
        if c["fitted_at"]:
            calib_line += f"，擬合時間 {c['fitted_at']}"
        if c["weights_match"] is False:
            calib_line += "（警告：權重已更新，校準已失效，請重跑 calibrate）"
        elif c["weights_match"] is True:
            calib_line += "（權重綁定相符）"
    m = status["match_log"]
    if not m["exists"] or not m["total"]:
        match_line = "對局紀錄：尚無紀錄（data/match_log.jsonl）"
    else:
        wr = (f"{m['winrate'] * 100:.1f}%"
              if m["winrate"] is not None else "無已判定局")
        match_line = (f"對局紀錄：共 {m['total']} 局，勝 {m['win']} / "
                      f"敗 {m['lose']} / 未判定 {m['unknown']}，"
                      f"已判定勝率 {wr}")
        if m["bad_lines"]:
            match_line += f"（跳過 {m['bad_lines']} 行損壞紀錄）"
    t = status["train_eval"]
    if not t["exists"] or not t["records"]:
        eval_line = "訓練評估：尚無 train_eval 紀錄"
    else:
        eval_line = (f"訓練評估：共 {t['records']} 筆，"
                     f"最新一筆 {json.dumps(t['latest'], ensure_ascii=False)}")
    return "\n".join([weights_line, calib_line, match_line, eval_line])


# ---------------------------------------------------------------------------
# Step108 B 線：沙盒即時速度 / bench 呈現 / 訓練曲線（純函式，
# 只讀檔案系統或純計算，不碰 sim 語義與 live 感知路徑）
# ---------------------------------------------------------------------------

_SPARKLINE_BLOCKS = "▁▂▃▄▅▆▇█"


def _sparkline(values) -> str:
    """勝率序列轉迷你趨勢字串（純函式）；不足 2 點回空字串。"""
    # 線CM255：NaN/Inf 原 int(nan) 崩潰、字串/bool 污染趨勢；
    # 只採信有限數字，壞點略過（不捏造位置）。
    vals = [v for v in (_sandbox_ui_float(v) for v in values or [])
            if v is not None]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return _SPARKLINE_BLOCKS[3] * len(vals)
    n = len(_SPARKLINE_BLOCKS) - 1
    return "".join(
        _SPARKLINE_BLOCKS[min(n, int((v - lo) / (hi - lo) * n))]
        for v in vals)


def _sandbox_ui_float(value, default=None):
    """線H26：沙盒頁顯示用有限 float（bool/NaN/Inf/壞值回 default）。"""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _sandbox_ui_int(value, default=0):
    """線H26：沙盒頁顯示用 int（bool/NaN/Inf/壞值回 default）。"""
    number = _sandbox_ui_float(value)
    return default if number is None else int(number)


def sandbox_speed_text(prev, games, now, running=True):
    """沙盒即時推演速度文字（純函式）。

    prev：上次 (total_games, timestamp) 或 None；games：本次
    state total_games（無狀態時 None）；now：本次 timestamp
    （秒）；running：沙盒執行緒是否執行中。
    回傳 (顯示文字, 新 prev)：未執行時 prev 歸零，下次啟動
    重新累積；首筆樣本只顯示「計算中」，不捏造速率。
    """
    if not running:
        return "推演速度：—（沙盒未執行）", None
    if games is None:
        return "推演速度：—（尚無對局數據）", prev
    # 線H26：NaN/Inf/bool/負局數與損壞 prev 原顯示 nan 速率或崩潰
    games_value = _sandbox_ui_float(games)
    now_value = _sandbox_ui_float(now)
    if games_value is None or games_value < 0 or now_value is None:
        return "推演速度：—（對局數據異常）", prev
    games = int(games_value)
    prev_games = prev_time = None
    if isinstance(prev, (tuple, list)) and len(prev) == 2:
        prev_games_value = _sandbox_ui_float(prev[0])
        prev_time = _sandbox_ui_float(prev[1])
        if prev_games_value is not None and prev_games_value >= 0 \
                and prev_time is not None:
            prev_games = int(prev_games_value)
    if prev_games is None:
        return ("推演速度：計算中…（等下一輪刷新）",
                (games, now_value))
    dt = now_value - prev_time
    dg = games - prev_games
    if dt <= 0 or dg < 0:
        return "推演速度：計算中…", (games, now_value)
    rate = dg / dt
    return (f"推演速度：{rate:.2f} 局/秒"
            f"（最近 {dt:.0f} 秒新增 {dg} 局，累計 {games} 局）",
            (games, now_value))


def format_sandbox_final_speed(result) -> str | None:
    """沙盒結束後本段平均速度（純函式）；數據不足回 None。"""
    if not isinstance(result, dict) or result.get("error"):
        return None
    games_value = _sandbox_ui_float(result.get("games_run"))
    hours = _sandbox_ui_float(result.get("elapsed_hours"))
    if games_value is None or hours is None:
        return None
    games = int(games_value)
    seconds = hours * 3600.0
    if seconds <= 0 or games < 0:
        return None
    return (f"本段平均速度：{games / seconds:.2f} 局/秒"
            f"（共 {games} 局，耗時 {hours:.2f} 小時）")


# Step116：沙盒參數預設值與重設備份（純函式）。
# 預設值與 _build_sandbox_tab 建構時一致：時長 8 小時、
# 每輪每名 6 局、每職業 10 名、worker 自動、策略模型。
SANDBOX_PARAMS_DEFAULTS = {
    "hours": "8",
    "games_per_agent": "6",
    "agents_per_class": str(SANDBOX_AGENTS_PER_CLASS_DEFAULT),
    "workers": "自動",
    "policy": "模型（預設）",
    "sandbox_mode": "一般（主流+變體演化）",
    "copies_per_deck": str(SANDBOX_COPIES_PER_DECK_DEFAULT),
}

SANDBOX_PARAMS_SETTINGS_PREFIX = "sandbox/params/"


def sanitize_sandbox_params(raw) -> dict:
    """線AV254：沙盒參數還原逐欄驗證（純函式）。

    保存值可能來自舊版/手改 QSettings，非法欄位只退回該欄
    預設、不整組丟棄；合法值正規化為 UI 顯示字串。
    """
    raw = raw if isinstance(raw, dict) else {}
    out = dict(SANDBOX_PARAMS_DEFAULTS)
    try:
        hours = float(str(raw.get("hours", "")).strip())
        if math.isfinite(hours) and hours > 0:
            out["hours"] = ("%g" % hours)
    except (TypeError, ValueError):
        pass
    for key, lo, hi in (("games_per_agent", 1, None),
                        ("agents_per_class",
                         SANDBOX_AGENTS_PER_CLASS_RANGE[0],
                         SANDBOX_AGENTS_PER_CLASS_RANGE[1])):
        try:
            value = int(str(raw.get(key, "")).strip())
        except (TypeError, ValueError):
            continue
        if value >= lo and (hi is None or value <= hi):
            out[key] = str(value)
    try:
        out["workers"] = format_workers(
            parse_workers(raw.get("workers")))
    except (TypeError, ValueError):
        pass
    policy = str(raw.get("policy") or "").strip()
    if policy in ("模型（預設）", "model"):
        out["policy"] = "模型（預設）"
    elif policy in ("貪婪", "heuristic"):
        out["policy"] = "貪婪"
    try:
        copies = int(str(raw.get("copies_per_deck", "")).strip())
        if copies in SANDBOX_COPIES_PER_DECK_OPTIONS:
            out["copies_per_deck"] = str(copies)
    except (TypeError, ValueError):
        pass
    mode = str(raw.get("sandbox_mode") or "").strip()
    if mode in ("主流專用（僅14套主流）", "meta_only"):
        out["sandbox_mode"] = "主流專用（僅14套主流）"
    elif mode in ("一般（主流+變體演化）", "general"):
        out["sandbox_mode"] = "一般（主流+變體演化）"
    return out


def sandbox_params_backup_payload(hours, games, agents, workers,
                                  policy, copies_per_deck=None,
                                  workers_value=None,
                                  policy_value=None,
                                  timestamp=None) -> dict:
    """沙盒參數重設備份 payload（純函式）。

    各欄位以原始字串原樣保存（非法值亦然，不解析、不報錯）；
    workers/policy 另附正規化現值（workers_value：自動=-1；
    policy_value：model/heuristic），方便日後手動還原。
    timestamp 未給時取當地時間 YYYYMMDD_HHMMSS。
    """
    return {
        "timestamp": timestamp or time.strftime("%Y%m%d_%H%M%S"),
        "hours": "" if hours is None else str(hours),
        "games_per_agent": "" if games is None else str(games),
        "agents_per_class": "" if agents is None else str(agents),
        "workers": "" if workers is None else str(workers),
        "workers_value": workers_value,
        "policy": "" if policy is None else str(policy),
        "policy_value": policy_value,
        "copies_per_deck": ("" if copies_per_deck is None
                            else str(copies_per_deck)),
    }


def sandbox_params_backup_filename(timestamp) -> str:
    """沙盒參數備份檔名（純函式）。"""
    return f"sandbox_params_backup_{timestamp}.json"


# Step114E：診斷與報告（P2-3/4/5/6，live 分頁「診斷與報告」區用）
# 牌效稽核報告檔名（compile_effects_llm.py 寫出的 data/*.txt）。
AUDIT_REPORT_FILES = ("needs_llm_report.txt",
                      "effects_audit_report.txt")
AUDIT_REPORT_LABELS = {
    "needs_llm_report.txt": "未解析牌效清單（needs_llm）",
    "effects_audit_report.txt": "牌效稽核覆蓋報告（人工覆寫覆蓋）",
}


def format_audit_reports_text(base_dir=None) -> str:
    """讀 data/ 下牌效稽核報告檔並組顯示文字（純函式，只讀檔）。

    兩檔皆不存在時明示「尚無稽核報告」，不報錯、不捏造；
    單檔缺失只顯示該檔的缺失提示，另一檔仍照常顯示；
    讀取失敗顯示錯誤原因，不拋例外。
    """
    base = _base(base_dir)
    parts = []
    found = 0
    for name in AUDIT_REPORT_FILES:
        path = os.path.join(base, "data", name)
        label = AUDIT_REPORT_LABELS.get(name, name)
        if not os.path.exists(path):
            parts.append(f"【{label}】\n尚無報告檔：{name}\n"
                         "（請先跑 compile 或 setup_all 產生）")
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            parts.append(f"【{label}】\n讀取失敗：{e}")
            continue
        found += 1
        parts.append(f"【{label}】（{name}）\n{text.rstrip()}")
    if found == 0:
        return ("尚無稽核報告：data/needs_llm_report.txt 與 "
                "data/effects_audit_report.txt 皆不存在，"
                "請先跑 compile（或 setup_all）產生後再檢視。")
    return "\n\n".join(parts)


def run_match_report_text(base_dir=None) -> str:
    """實戰勝率報告文字（lazy import match_report，只讀檔）。

    無對局紀錄時 match_report 側明示「尚無對局紀錄」，
    不捏造勝率。供背景執行緒呼叫。
    """
    from match_report import (format_match_report, load_match_records,
                              summarize_matches)
    path = os.path.join(_base(base_dir), MATCH_LOG_REL)
    records, bad = load_match_records(path)
    return format_match_report(summarize_matches(records), bad)


def run_check_meta_text() -> str:
    """主流構築過期檢查文字（lazy import check_meta，純本地檢查）。

    不連網、不寫檔。供背景執行緒呼叫。
    """
    from check_meta import check_meta, format_check_meta_report
    return format_check_meta_report(check_meta())


def run_diag_capture() -> str:
    """感知診斷輸出文字：照 main.py --mode diag 建 perception 並
    擷取一幀診斷，stdout 攔截成字串回傳（供背景執行緒呼叫）。

    相機/遊戲視窗缺席時後端印中文提示即回傳，不拋例外；
    其餘例外轉成一行錯誤文字，不讓背景執行緒靜默消失。
    """
    import io
    from contextlib import redirect_stdout
    try:
        from module_1_database import CardDatabase
        from module_3_belief_tracker import (
            OpponentBeliefTracker, PlayerDeckManager)
        from module_5_perception import ScreenPerception
        from module_7_calibrator import run_identify_diagnostic
        db = CardDatabase()
        if not db.cards:
            db.create_starter_seed()
        deck_mgr = PlayerDeckManager(db)
        belief = OpponentBeliefTracker(db)
        perception = ScreenPerception(db, deck_mgr, belief)
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_identify_diagnostic(perception)
        text = buf.getvalue().strip()
        return text or "[感知診斷] 診斷完成，但無輸出文字。"
    except Exception as e:
        return (f"[感知診斷] 執行失敗：{type(e).__name__}: {e}\n"
                "請確認遊戲視窗已開啟（1920×1080 無邊框、前景），"
                "或改打 python main.py --mode diag 看完整訊息。")


def run_bench_for_ui(iters=10, sims=None, runner=None) -> dict:
    """UI 用 bench 執行（背景執行緒呼叫；lazy import bench）。

    runner 可注入（測試用）；預設跑 bench.run_bench。為避免
    UI 量測改寫 live 設定，一律 write_config=False（CLI
    --mode bench 才寫入 ismcts_config.json）。任何失敗回
    {ok: False, error}，不拋例外。
    """
    try:
        run_bench = runner
        if run_bench is None:
            from bench import run_bench as _run_bench
            run_bench = _run_bench
        result = run_bench(iters=iters, sims=sims,
                           write_config=False)
        if not isinstance(result, dict):
            return {"ok": False,
                    "error": f"bench 回傳格式異常：{result!r}"}
        return {"ok": True, **result}
    except Exception as e:
        return {"ok": False, "error": f"效能量測失敗：{e}"}


def format_bench_result(result: dict) -> str:
    """bench 結果顯示文字（純函式）；缺項明示，不捏造數字。"""
    result = result or {}
    if not result.get("ok", True):
        return f"效能量測未完成：{result.get('error') or '原因未明'}"
    lines = ["效能量測結果（合成狀態，UI 執行不寫入設定）："]
    micro = result.get("micro") or {}
    if micro:
        lines.append(
            "微量測（每次平均）："
            f"clone {micro.get('clone_us', '—')}us、"
            f"legal_mask {micro.get('legal_mask_us', '—')}us、"
            f"encode {micro.get('encode_us', '—')}us、"
            f"clone+step {micro.get('clone_step_us', '—')}us")
    train_stub = result.get("train_stub") or {}
    if train_stub:
        lines.append(
            "stub 訓練速度（不含 NN forward/backward，"
            "為完整訓練速度上限參考）："
            f"{train_stub.get('episodes_per_sec', '—')} episodes/sec"
            f"（{train_stub.get('episodes', '—')} episodes、"
            f"平均 {train_stub.get('avg_steps', '—')} 步/episode、"
            f"sims={train_stub.get('sims', '—')}）")
    stub = result.get("stub") or {}
    if stub:
        lines.append(
            "Alt+S 分析（stub evaluator，不含 NN forward）："
            f"中位數 {stub.get('median_ms', '—')}ms、"
            f"mean {stub.get('mean_ms', '—')}ms、"
            f"p90 {stub.get('p90_ms', '—')}ms、"
            f"p95 {stub.get('p95_ms', '—')}ms、"
            f"min {stub.get('min_ms', '—')}ms、"
            f"max {stub.get('max_ms', '—')}ms"
            f"（{stub.get('n', '—')} 次，sims={stub.get('sims', '—')}）")
    real = result.get("real")
    if real:
        lines.append(
            "Alt+S 分析（真實模型 "
            f"{real.get('device', '—')}，權重"
            f"{'已載入' if real.get('weights_loaded') else '隨機初始化'}）："
            f"中位數 {real.get('median_ms', '—')}ms、"
            f"mean {real.get('mean_ms', '—')}ms、"
            f"p90 {real.get('p90_ms', '—')}ms、"
            f"p95 {real.get('p95_ms', '—')}ms、"
            f"min {real.get('min_ms', '—')}ms、"
            f"max {real.get('max_ms', '—')}ms"
            f"（{real.get('n', '—')} 次）")
        verdict = result.get("verdict") or {}
        if verdict:
            lines.append(
                f"判定：{'達標' if verdict.get('ok') else '未達標'}"
                "（目標中位數<500ms、p95<750ms"
                + ("" if verdict.get("p95_reliable") else
                   "；樣本<20，p95 近乎 max 僅供參考") + "）")
    else:
        lines.append("Alt+S 分析（真實模型）：略過"
                     "（此環境無 torch 或建模失敗，"
                     "請在 Windows 實機跑 --mode bench 取得含 "
                     "forward 數字）")
    lines.append(
        f"sims 推薦：目前 {result.get('bench_sims', '—')}（p95 "
        f"{result.get('measured_ms', '—')}ms，"
        f"{result.get('source', '—')}）→ 建議 "
        f"{result.get('recommended_sims', '—')}；"
        "未寫入 ismcts_config.json（UI 量測僅供參考，"
        "要套用請按「套用建議 sims」）")
    return "\n".join(lines)


# -- Step114：訓練流程一鍵入口（P0-1/2/3/6/7/8） ------------------
# 後端純函式與 UI 分離：不需 Qt 顯示即可單測；runner 可注入
# （測試用假執行器，不真的啟動 bat 或訓練）。setup_all 步驟
# 與 setup_all.bat 等價（同順序、同致命／警告政策），但不跑
# bat 本身：bat 內有 pause 等待按鍵，背景執行會卡住。
SETUP_ALL_EPISODES = 1000
GENERAL_TRAIN_DEFAULT_EPISODES = 500  # start_train.bat 預設
CALIBRATE_DEFAULT_GAMES = 90  # calibration.DEFAULT_GAMES
_PIPELINE_CWD = os.path.dirname(os.path.abspath(__file__))


def _default_command_runner(cmd, cwd=None):
    """預設指令執行器：subprocess.run 並合併 stdout/stderr。"""
    completed = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace")
    output = (completed.stdout or "") + (completed.stderr or "")
    return {"returncode": completed.returncode, "output": output}


def run_command(cmd, cwd=None, runner=None) -> dict:
    """跑一條外部指令（setup_all／crawl 等共用；runner 可注入測試用）。

    runner(cmd, cwd=None) 回傳 {returncode, output} 或
    CompletedProcess；任何失敗回 {ok: False, error}，不拋例外；
    輸出只留尾段 2000 字，避免 log 框被長輸出塞爆。
    """
    run = runner or _default_command_runner
    try:
        result = run(cmd, cwd=cwd)
    except Exception as e:
        return {"ok": False, "cmd": list(cmd),
                "error": f"指令執行失敗：{e}"}
    if isinstance(result, dict):
        rc = result.get("returncode")
        output = result.get("output") or ""
    else:  # 相容 subprocess.CompletedProcess
        rc = getattr(result, "returncode", None)
        output = ((getattr(result, "stdout", None) or "")
                  + (getattr(result, "stderr", None) or ""))
    output = str(output)
    tail = output[-2000:] if len(output) > 2000 else output
    if rc != 0:
        return {"ok": False, "cmd": list(cmd), "returncode": rc,
                "error": f"指令結束碼 {rc}", "output": tail}
    return {"ok": True, "cmd": list(cmd), "returncode": rc,
            "output": tail}


def _setup_all_step_commands():
    """setup_all 步驟表（與 setup_all.bat 同順序、同政策）。

    fatal=True 的步驟失敗即停；bench／calibrate 失敗只警告、
    繼續（與 bat 的 WARN_BENCH／WARN_CALIBRATE 一致）。
    """
    python = sys.executable or "python"
    return [
        {"label": "[1/7] git 更新",
         "cmd": ["git", "checkout", "main"], "fatal": True},
        {"label": "[1/7] git 更新",
         "cmd": ["git", "pull"], "fatal": True},
        {"label": "[2/7] 爬蟲 crawl",
         "cmd": [python, "main.py", "--mode", "crawl",
                 "--max-pages", "60"], "fatal": True},
        {"label": "[3/7] 重編譯 compile",
         "cmd": [python, "compile_effects_llm.py",
                 "--provider", "local", "--force"], "fatal": True},
        {"label": "[4/7] build-meta",
         "cmd": [python, "main.py", "--mode", "build-meta"],
         "fatal": True},
        {"label": "[5/7] bench",
         "cmd": [python, "main.py", "--mode", "bench"],
         "fatal": False},
        {"label": "[6/7] 重置模型",
         "cmd": [python, "reset_model_state.py"], "fatal": True},
        {"label": "[6/7] 訓練 1000 局",
         "cmd": [python, "main.py", "--mode", "train",
                 "--episodes", str(SETUP_ALL_EPISODES),
                 "--workers", "-1"], "fatal": True},
        {"label": "[7/7] 校準 calibrate",
         "cmd": [python, "main.py", "--mode", "calibrate",
                 "--games", str(CALIBRATE_DEFAULT_GAMES)],
         "fatal": False},
    ]


def run_setup_all(runner=None, log_callback=None) -> dict:
    """重訓全流程（setup_all 等價步驟；背景執行緒呼叫）。

    依序跑 _setup_all_step_commands（git 更新 → crawl →
    compile → build-meta → bench → 重置模型＋訓練 1000 局
    → 校準）；致命步失敗即停，bench／calibrate 失敗只警告。
    回傳 {ok, steps: [{label, ok, fatal, error}], warnings,
    error}；不拋例外。
    """
    steps = []
    warnings = []
    for spec in _setup_all_step_commands():
        label = spec["label"]
        if log_callback is not None:
            log_callback(f"{label} 執行中…")
        outcome = run_command(spec["cmd"], cwd=_PIPELINE_CWD,
                              runner=runner)
        steps.append({"label": label,
                      "ok": outcome.get("ok", False),
                      "fatal": spec["fatal"],
                      "error": outcome.get("error"),
                      "output": outcome.get("output") or ""})
        if log_callback is not None:
            if outcome.get("ok"):
                log_callback(f"{label} 完成")
            else:
                log_callback(
                    f"{label} 失敗：{outcome.get('error')}")
        if not outcome.get("ok"):
            if spec["fatal"]:
                return {"ok": False, "steps": steps,
                        "warnings": warnings,
                        "error": f"{label} 失敗，已停止："
                                f"{outcome.get('error')}"}
            warnings.append(
                f"{label} 失敗（僅警告，已繼續）："
                f"{outcome.get('error')}")
    return {"ok": True, "steps": steps, "warnings": warnings,
            "error": None}


def format_setup_all_result(result: dict) -> str:
    """重訓全流程結果顯示文字（純函式）。"""
    result = result or {}
    lines = ["重訓全流程（setup_all）結果："]
    for step in result.get("steps") or []:
        if step.get("ok"):
            lines.append(f"✓ {step.get('label')}")
        elif step.get("fatal"):
            lines.append(f"✗ {step.get('label')}（致命）："
                         f"{step.get('error') or '原因未明'}")
        else:
            lines.append(f"△ {step.get('label')}（警告）："
                         f"{step.get('error') or '原因未明'}")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    if result.get("ok"):
        if result.get("warnings"):
            lines.append("全流程結束（有警告）：訓練已完成，"
                         "警告步驟可單獨重跑，不需重跑全流程。")
        else:
            lines.append("全流程成功：更新、爬蟲、重編譯、"
                         "build-meta、bench、重置＋訓練 1000 局、"
                         "校準皆完成。下一步：開啟打牌助手。")
    else:
        lines.append(f"全流程未完成："
                     f"{result.get('error') or '原因未明'}；"
                     "後續步驟未執行。")
    return "\n".join(lines)


def _data_refresh_spec(step):
    """crawl／compile／build-meta 單步指令（與 setup_all.bat
    第 2–4 步相同參數）；未知步驟回 None。"""
    python = sys.executable or "python"
    specs = {
        "crawl": {"label": "爬蟲 crawl",
                  "cmd": [python, "main.py", "--mode", "crawl",
                          "--max-pages", "60"]},
        "compile": {"label": "重編譯 compile",
                    "cmd": [python, "compile_effects_llm.py",
                            "--provider", "local", "--force"]},
        "build-meta": {"label": "更新主流 build-meta",
                       "cmd": [python, "main.py",
                               "--mode", "build-meta"]},
    }
    return specs.get(step)


def run_data_refresh_step(step, runner=None,
                          log_callback=None) -> dict:
    """跑 crawl／compile／build-meta 其中一步（背景執行緒呼叫）。

    回傳 {ok, step, label, error, output}；不拋例外。
    """
    spec = _data_refresh_spec(step)
    if spec is None:
        return {"ok": False, "step": step, "label": step,
                "error": f"未知步驟：{step}", "output": ""}
    if log_callback is not None:
        log_callback(f"{spec['label']} 執行中…")
    outcome = run_command(spec["cmd"], cwd=_PIPELINE_CWD,
                          runner=runner)
    if log_callback is not None:
        if outcome.get("ok"):
            log_callback(f"{spec['label']} 完成")
        else:
            log_callback(f"{spec['label']} 失敗："
                         f"{outcome.get('error')}")
    return {"ok": outcome.get("ok", False), "step": step,
            "label": spec["label"],
            "error": outcome.get("error"),
            "output": outcome.get("output") or ""}


def format_data_refresh_result(result: dict) -> str:
    """單步資料更新結果顯示文字（純函式）。"""
    result = result or {}
    label = result.get("label") or result.get("step") or "資料更新"
    if not result.get("ok"):
        text = (f"{label}未完成："
                f"{result.get('error') or '原因未明'}")
        output = (result.get("output") or "").strip()
        if output:
            text += f"\n輸出尾段：\n{output}"
        return text
    text = f"{label}完成。"
    output = (result.get("output") or "").strip()
    if output:
        text += f"\n輸出尾段：\n{output}"
    return text


def start_calibration(manager=None, games=90, base_dir=None,
                      log_callback=None) -> dict:
    """執行校準 calibrate（背景執行緒呼叫；包裝
    calibration.run_calibration，games 預設 90）。

    manager 未注入時自行建立；任何失敗回 {ok: False, error}，
    不拋例外。run_calibration 的 print_fn 接 log_callback，
    進度逐行回 UI。
    """
    try:
        games_value = max(1, int(games))
    except (TypeError, ValueError):
        return {"ok": False, "error": "校準局數須為正整數"}
    try:
        mgr = manager if manager is not None else _make_deck_manager()
    except Exception as e:
        return {"ok": False, "error": f"卡片資料庫載入失敗：{e}",
                "guidance": "請先跑 crawl / build-meta"}
    try:
        from calibration import run_calibration
    except Exception as e:
        return {"ok": False, "error": f"校準模組未就緒：{e}"}

    def _print(msg):
        if log_callback is not None:
            log_callback(str(msg))

    try:
        result = run_calibration(
            games=games_value, db=getattr(mgr, "db", None),
            print_fn=_print)
    except Exception as e:
        return {"ok": False, "error": f"校準執行失敗：{e}"}
    if not isinstance(result, dict):
        return {"ok": False, "error": f"校準回傳格式異常：{result!r}"}
    return dict(result)


def format_calibration_result(result: dict) -> str:
    """校準結果顯示文字（純函式）。"""
    result = result or {}
    if not result.get("ok"):
        reason = (result.get("reason") or result.get("error")
                  or "原因未明")
        return (f"校準未完成：{reason}"
                "（既有校準檔保留不動，可重跑校準）")
    calib = result.get("calib") or {}
    lines = ["校準完成：",
             f"自我對局 {result.get('n_games')} 局、"
             f"樣本 n={result.get('n_samples')}"
             f"（勝 {calib.get('n_pos', '—')} / "
             f"敗 {calib.get('n_neg', '—')}），"
             f"方法 {calib.get('method', '—')}"]
    brier_before = calib.get("brier_before")
    brier_after = calib.get("brier_after")
    if brier_before is not None and brier_after is not None:
        lines.append(f"Brier {brier_before:.4f} -> "
                     f"{brier_after:.4f}（CV）")
    path = result.get("path")
    if path:
        lines.append(f"已存 {path}；live 顯示將標示校準狀態。")
    return "\n".join(lines)


def start_general_training(
        manager=None, episodes=GENERAL_TRAIN_DEFAULT_EPISODES,
        workers=DEFAULT_WORKERS, base_dir=None, log_callback=None,
        progress_callback=None) -> dict:
    """一般訓練（非針對性；背景執行緒呼叫；包裝
    module_4_brain.train_offline_v2）。

    等價於 start_train.bat：resume 續訓、episodes 預設 500、
    workers 沿用訓練分頁選擇（-1 自動偵測）。與針對性訓練
    不同：不綁使用中牌組、不走 targeted 流程。任何失敗回
    {ok: False, error}，不拋例外。
    """
    try:
        episodes_value = max(1, int(episodes))
    except (TypeError, ValueError):
        return {"ok": False, "error": "episodes 須為正整數"}
    try:
        mgr = manager if manager is not None else _make_deck_manager()
    except Exception as e:
        return {"ok": False, "error": f"卡片資料庫載入失敗：{e}",
                "guidance": "請先跑 crawl / build-meta"}
    try:
        from module_4_brain import train_offline_v2
    except Exception as e:
        return {"ok": False, "error": f"訓練模組未就緒：{e}"}
    try:
        workers_value = parse_workers(workers)
    except ValueError as e:
        return {"ok": False, "error": str(e),
                "guidance": "worker 數請選自動/1/2/4/8"}
    kwargs = {"episodes": episodes_value, "resume": True}
    try:
        params = inspect.signature(train_offline_v2).parameters
    except (TypeError, ValueError):
        params = {}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD
                     for p in params.values())
    workers_applied = ("workers" in params or has_var_kw)
    if workers_applied:
        kwargs["workers"] = workers_value
    if "progress_callback" in params or has_var_kw:
        kwargs["progress_callback"] = progress_callback
    try:
        _model = train_offline_v2(getattr(mgr, "db", None), **kwargs)
    except Exception as e:
        return {"ok": False, "error": f"一般訓練失敗：{e}"}
    # 線A32：空牌組等早退原假成功顯示「權重已更新」
    if getattr(_model, "_train_ok", None) is False:
        return {"ok": False,
                "error": (getattr(_model, "_train_error", None)
                          or "訓練未完成，權重未更新")}
    result = {"ok": True, "episodes": episodes_value,
              "workers_requested": workers_value,
              "workers_applied": workers_applied}
    if not workers_applied:
        result["warnings"] = [
            f"平行訓練未就緒：train_offline_v2 尚不支援 "
            f"workers={format_workers(workers_value)}，"
            "本次以既有單程序方式執行"]
    return result


def format_general_training_result(result: dict) -> str:
    """一般訓練結果顯示文字（純函式）。"""
    result = result or {}
    if not result.get("ok"):
        return (f"一般訓練未完成："
                f"{result.get('error') or '原因未明'}")
    lines = [f"一般訓練完成：{result.get('episodes')} episodes"
             f"（非針對性，resume 續訓，worker 數 "
             f"{format_workers(result.get('workers_requested'))}）；"
             "權重已更新，校準已失效，請重跑校準。"]
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    return "\n".join(lines)


def start_reset_model(base_dir=None) -> dict:
    """重置模型權重（背景執行緒呼叫；包裝
    reset_model_state.reset_model_state）。

    備份舊權重／checkpoint／校準檔（日期後綴保留）後清空現役
    位置，並把沙盒／天梯 CR 重置為 1500。與「重置沙盒」
    （reset_ladder_sandbox，只動沙盒狀態）不同。任何失敗回
    {ok: False, error}，不拋例外；失敗時已產生的日期備份保留。
    """
    try:
        from reset_model_state import (
            format_reset_summary, reset_model_state)
    except Exception as e:
        return {"ok": False, "error": f"模型重置模組未就緒：{e}"}
    try:
        result = reset_model_state(base_dir=base_dir)
    except Exception as e:
        return {"ok": False,
                "error": f"模型重置失敗：{e}"
                         "（已產生的日期備份保留不刪除）"}
    if not isinstance(result, dict):
        return {"ok": False, "error": f"模型重置回傳格式異常：{result!r}"}
    outcome = {"ok": True, "message": format_reset_summary(result)}
    outcome.update(result)
    return outcome


def apply_bench_sims(bench_result, config_path=None,
                     saver=None, loader=None) -> dict:
    """把 bench 推薦 sims 寫入 ismcts_config.json（Step114 P0-8）。

    只在使用者按下「套用建議 sims」確認後呼叫；
    run_bench_for_ui 本身仍一律 write_config=False（唯讀預設
    不動）。bench_result 無 recommended_sims 時回
    {ok: False}，不寫檔。寫入時保留現有 target_ms，只改
    sims／source／measured_ms（與 bench.py 寫入路徑一致）。
    saver／loader 可注入（測試用）；預設用
    ismcts_config.save/load。
    """
    bench_result = bench_result or {}
    # 線BW255：bool 原 int(True)=1 被 clamp 成 4 寫入、inf 原
    # OverflowError 未捕捉崩潰；異常推薦一律不寫檔。
    _raw_rec = bench_result.get("recommended_sims") \
        if isinstance(bench_result, dict) else None
    try:
        if isinstance(_raw_rec, bool):
            raise ValueError("bool")
        recommended = int(_raw_rec)
        if isinstance(_raw_rec, float) \
                and not math.isfinite(_raw_rec):
            raise ValueError("non-finite")
    except (TypeError, ValueError, OverflowError):
        return {"ok": False,
                "error": "尚無可套用的 sims 建議，"
                         "請先執行效能量測（bench）"}
    if recommended <= 0:
        return {"ok": False,
                "error": f"sims 建議值異常：{recommended}"}
    try:
        from ismcts_config import (
            clamp_sims, load_ismcts_config, save_ismcts_config)
    except Exception as e:
        return {"ok": False, "error": f"設定寫入模組未就緒：{e}"}
    load = loader or load_ismcts_config
    save = saver or save_ismcts_config
    try:
        current = load(config_path) or {}
        target_ms = current.get("target_ms")
        if isinstance(target_ms, bool) or \
                not isinstance(target_ms, (int, float)) or \
                not math.isfinite(float(target_ms)) or \
                not 100.0 <= float(target_ms) <= 10000.0:
            target_ms = 500.0
    except Exception:
        target_ms = 500.0
    sims_value = clamp_sims(recommended)
    source = str(bench_result.get("source") or "ui-bench")
    measured_ms = bench_result.get("measured_ms")
    if isinstance(measured_ms, bool) or \
            not isinstance(measured_ms, (int, float)) or \
            not math.isfinite(float(measured_ms)) or \
            float(measured_ms) < 0:
        measured_ms = None
    payload = {"sims": sims_value, "target_ms": float(target_ms),
               "source": source}
    if measured_ms is not None:
        payload["measured_ms"] = float(measured_ms)
    try:
        written_path = save(payload, path=config_path)
    except Exception as e:
        return {"ok": False, "error": f"寫入設定失敗：{e}"}
    return {"ok": True, "sims": sims_value, "source": source,
            "measured_ms": measured_ms, "path": written_path}


def format_apply_bench_sims_result(result: dict) -> str:
    """套用 sims 結果顯示文字（純函式）。"""
    result = result or {}
    if not result.get("ok"):
        return (f"套用 sims 失敗："
                f"{result.get('error') or '原因未明'}"
                "（設定未改動）")
    return (f"已套用 sims 建議：sims={result.get('sims')}"
            f"（來源 {result.get('source')}，p95 "
            f"{result.get('measured_ms', '—')}ms）→ 已寫入 "
            f"{result.get('path')}，live 下次啟動自動採用。")


def load_training_curve(base_dir=None, recent=50) -> dict:
    """訓練曲線資料（純函式，只讀 data/train_eval.jsonl 與
    data/match_log.jsonl；缺檔回空序列，不捏造數值）。

    Step114 C：recent 預設由 12 放寬為 50（取最近 50 筆
    評估，setup_all 驗收「勝率不再恆定 50%」需看更長趨勢；
    50 筆上限避免上千筆舊紀錄一次全進曲線框）。

    回傳 {eval_points, eval_total, eval_bad, match_recent,
    match_total, match_bad, flat_winrate}；eval_points 每筆
    {time, episodes, vs_old, vs_random, games, loss}，
    vs_old/vs_random 為勝率（0-1）或 None，loss 為評估時
    記下的訓練 loss_ema 或 None（Step114 前的舊紀錄無此
    欄位是正常的）；flat_winrate 為 replay_query
    .detect_flat_winrate 對顯示窗格的檢測結果（模組缺席
    時為 None，不影響曲線本身）；match_recent 為最近 20 筆
    已判定對局 {games, wins, losses, winrate}。
    """
    base = _base(base_dir)
    eval_records, eval_bad = _read_jsonl(
        os.path.join(base, TRAIN_EVAL_REL))
    # 線CM255：recent NaN/壞值原 int() 崩潰；回退預設窗格。
    recent_n = _sandbox_ui_int(recent, 50)
    window = eval_records[-max(1, recent_n):]
    points = []
    for rec in window:
        # 線CM255/CS255 合併聯集：vs_old/vs_random 非 dict
        # 原 .get 崩潰；勝率 bool/NaN/Inf/越界/壞字串一律經
        # _eval_winrate 驗證（[0,1] 有限數字，CS 較嚴、涵蓋
        # CM 的有限數字守衛），games 經 _eval_games，loss
        # 經 _sandbox_ui_float 只採信有限數字、壞值明示 None，
        # 不污染趨勢顯示與釘住檢測比對。
        vs_old = rec.get("vs_old")
        vs_old = vs_old if isinstance(vs_old, dict) else {}
        vs_random = rec.get("vs_random")
        points.append({
            "time": rec.get("time"),
            "episodes": rec.get("episodes"),
            "vs_old": _eval_winrate(vs_old),
            "vs_random": _eval_winrate(vs_random),
            "games": _eval_games(vs_old),
            "loss": _sandbox_ui_float(rec.get("loss")),
        })
    # Step114 C：勝率釘住檢測（A 線 replay_query 已有，
    # UI 此前未接）；只對顯示窗格檢測，與曲線顯示一致。
    # 模組缺席時 flat 為 None，曲線照常顯示、不崩潰。
    flat = None
    try:
        from replay_query import detect_flat_winrate
        # 線CM255：以已正規化點檢測，NaN 點不計入釘住判定。
        flat = detect_flat_winrate(
            [{"vs_old": {"winrate": p["vs_old"]}}
             for p in points], key="vs_old")
    except Exception:
        flat = None
    match_records, match_bad = _read_jsonl(
        os.path.join(base, MATCH_LOG_REL))
    decided = [r for r in match_records
               if r.get("result") in ("win", "lose")]
    recent_decided = decided[-20:]
    wins = sum(1 for r in recent_decided if r.get("result") == "win")
    losses = len(recent_decided) - wins
    return {
        "eval_points": points,
        "eval_total": len(eval_records),
        "eval_bad": eval_bad,
        "flat_winrate": flat,
        "match_recent": {
            "games": len(recent_decided), "wins": wins,
            "losses": losses,
            "winrate": (round(wins / len(recent_decided), 4)
                        if recent_decided else None),
        },
        "match_total": len(match_records),
        "match_bad": match_bad,
    }


def format_training_curve(curve: dict) -> str:
    """訓練曲線顯示文字（純函式）：評估勝率趨勢 + 迷你趨勢
    字串 + 最近 20 局對局勝率；無資料時明示。Step114 C：
    加 loss 趨勢（有 loss 欄位的紀錄才顯示，舊紀錄顯示
    「無資料」）與勝率釘住警告（勝率完全平坦／釘住 50%
    時明確寫出警告文字，不只改顏色）。"""
    curve = curve if isinstance(curve, dict) else {}
    # 線CM255：顯示層再正規化（呼叫端直傳 NaN/Inf/字串/
    # bool 原印 nan% 或崩潰，loss NaN 原誤判「持平」）。
    points = [p for p in (curve.get("eval_points") or [])
              if isinstance(p, dict)]
    match_recent = curve.get("match_recent")
    match_recent = (match_recent
                    if isinstance(match_recent, dict) else {})
    lines = []
    if not points:
        lines.append("訓練評估勝率趨勢：尚無 train_eval 紀錄"
                     "（跑訓練後會出現在這裡）")
    else:
        old_rates = [_sandbox_ui_float(p.get("vs_old"))
                     for p in points]
        shown = " → ".join(
            "—" if v is None else f"{v * 100:.1f}%"
            for v in old_rates)
        lines.append(
            f"訓練評估勝率趨勢（新 vs 舊，最近 {len(points)} 筆，"
            f"共 {curve.get('eval_total', len(points))} 筆）：")
        lines.append(f"  {shown}")
        spark = _sparkline(old_rates)
        if spark:
            lines.append(f"  趨勢：{spark}")
        random_rates = [_sandbox_ui_float(p.get("vs_random"))
                        for p in points]
        if any(v is not None for v in random_rates):
            shown_random = " → ".join(
                "—" if v is None else f"{v * 100:.1f}%"
                for v in random_rates)
            lines.append(f"  新 vs 隨機：{shown_random}")
        # Step114 C：勝率釘住警告——flat 檢測來自
        # load_training_curve（A 線 detect_flat_winrate）。
        flat = curve.get("flat_winrate")
        flat = flat if isinstance(flat, dict) else {}
        if flat.get("flat"):
            count = flat.get("points")
            value = _sandbox_ui_float(flat.get("value"))
            value_text = ("—" if value is None
                          else f"{value * 100:.1f}%")
            if flat.get("pinned_at_half"):
                lines.append(
                    "⚠ 警告：評估勝率釘住 50%"
                    f"（共 {count} 筆完全相同），疑似未學到／"
                    "驗證飽和，請檢查訓練。")
            else:
                lines.append(
                    "⚠ 警告：評估勝率完全平坦"
                    f"（釘在 {value_text}，共 {count} 筆），"
                    "疑似未學到，請檢查訓練。")
        # Step114 C：loss 趨勢——只顯示有 loss 欄位的筆數；
        # 舊紀錄全無 loss 時明示「無資料」，不回補、不臆測。
        losses = [v for v in
                  (_sandbox_ui_float(p.get("loss"))
                   for p in points) if v is not None]
        if losses:
            if len(losses) >= 2:
                delta = losses[-1] - losses[0]
                trend = ("下降" if delta < 0 else
                         "上升" if delta > 0 else "持平")
                lines.append(
                    "訓練 loss 趨勢（評估時 loss_ema）："
                    f"{losses[0]:.4f} → {losses[-1]:.4f}"
                    f"（{trend} {abs(delta):.4f}，"
                    f"共 {len(losses)} 筆有 loss）")
            else:
                lines.append(
                    "訓練 loss 趨勢（評估時 loss_ema）："
                    f"{losses[0]:.4f}（僅 1 筆有 loss）")
        else:
            lines.append(
                "訓練 loss 趨勢：無資料"
                "（此批評估紀錄無 loss 欄位，"
                "Step114 前的舊紀錄皆如此）")
    games = _sandbox_ui_int(match_recent.get("games"), 0)
    if games <= 0:
        lines.append("最近 20 局對局勝率：尚無已判定對局紀錄")
    else:
        wr = _sandbox_ui_float(match_recent.get("winrate"))
        wr_text = ("—" if wr is None else f"{wr * 100:.1f}%")
        lines.append(
            f"最近 {games} 局對局勝率：{wr_text}"
            f"（{match_recent.get('wins', 0)} 勝 / "
            f"{match_recent.get('losses', 0)} 敗）")
    return "\n".join(lines)


# ------------------------------------------------------------------
# 線KO255：模型訓練進度驗證（固定 seed 基準評估，UI 第 5 頁）
# 後端在 model_progress.py（可單測）；此處僅 UI 轉接，
# lazy import 避免無卡庫/無 torch 時拖慢 UI 啟動。
MODEL_PROGRESS_GAME_OPTIONS = (50, 100, 200, 400)
MODEL_PROGRESS_DEFAULT_GAMES = 200


def run_model_progress_for_ui(base_dir=None, games=200,
                              progress_callback=None, runner=None,
                              model_path=None, snapshot_path=None):
    """一鍵基準評估轉接：runner 可注入（測試）；失敗明示不捏造。

    線KP255：model_path 指定被評估主體（None=現役）、
    snapshot_path 指定對手快照模型（None=最新備份、""=不比、
    路徑=任一舊模型），原樣傳後端。
    """
    try:
        games = int(games)
    except (TypeError, ValueError):
        games = MODEL_PROGRESS_DEFAULT_GAMES
    if games not in MODEL_PROGRESS_GAME_OPTIONS:
        games = MODEL_PROGRESS_DEFAULT_GAMES
    try:
        if runner is not None:
            kwargs = {}
            if model_path is not None:
                kwargs["model_path"] = model_path
            if snapshot_path is not None:
                kwargs["snapshot_path"] = snapshot_path
            return runner(base_dir=base_dir, games=games,
                          progress_callback=progress_callback,
                          **kwargs)
        from model_progress import run_model_progress
        return run_model_progress(
            base_dir=base_dir, games=games,
            progress_callback=progress_callback,
            model_path=model_path, snapshot_path=snapshot_path)
    except Exception as e:
        return {"ok": False, "error": f"評估執行失敗：{e}"}


def load_model_progress_model_choices(base_dir=None):
    """線KP255：下拉選單模型清單（現役+全部備份，含名稱/
    時間/大小 label）；模組缺席/無模型回 []。"""
    try:
        from model_progress import list_model_choices
        return list_model_choices(base_dir=base_dir)
    except Exception:
        return []


def freeze_model_snapshot_for_ui(base_dir=None, runner=None):
    """凍結目前模型為基準快照轉接；回 {ok, path, error}。"""
    try:
        if runner is not None:
            return runner(base_dir=base_dir)
        from model_progress import freeze_snapshot
        return freeze_snapshot(base_dir=base_dir)
    except Exception as e:
        return {"ok": False, "path": None,
                "error": f"凍結快照失敗：{e}"}


def load_model_progress_history(base_dir=None):
    """歷史紀錄（舊到新）；模組缺席/缺檔回 []。"""
    try:
        from model_progress import load_history
        return load_history(base_dir=base_dir)
    except Exception:
        return []


def format_model_progress(record) -> str:
    try:
        from model_progress import format_progress_record
        return format_progress_record(record)
    except Exception as e:
        return f"模型進度評估結果無法格式化：{e}"


def format_model_progress_history(history) -> str:
    try:
        from model_progress import format_progress_history
        return format_progress_history(history)
    except Exception as e:
        return f"模型進度歷史無法格式化：{e}"


def model_progress_table_rows(record):
    """評估結果表格列（純函式）：每對手一列字串清單，
    欄位 對手/勝-敗-和/勝率/95%CI/和局率/均回合/先攻/後攻。"""
    rows = []
    if not isinstance(record, dict) or not record.get("ok"):
        return rows
    labels = {"random": "隨機", "heuristic": "啟發式貪婪",
              "snapshot": "對手快照模型"}
    snapshot_label = ((record.get("snapshot") or {}).get("label")
                      or "")
    if snapshot_label:
        # 表格欄寬有限：顯示檔名（完整 label 在判讀框）
        name = snapshot_label
        for prefix in ("備份 ", "現役模型（"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        name = name.split("（")[0].split(" · ")[0].strip()
        if name:
            labels["snapshot"] = f"快照：{name}"

    def pct(v):
        return "—" if v is None else f"{v * 100:.1f}%"

    for key in ("random", "heuristic", "snapshot"):
        entry = (record.get("opponents") or {}).get(key)
        if not entry:
            continue
        rows.append([
            labels.get(key, key),
            f"{entry.get('wins')}-{entry.get('losses')}"
            f"-{entry.get('draws')}",
            pct(entry.get("winrate")),
            f"{pct(entry.get('ci_low'))}–{pct(entry.get('ci_high'))}",
            pct(entry.get("draw_rate")),
            str(entry.get("avg_turns")),
            pct((entry.get("first") or {}).get("winrate")),
            pct((entry.get("second") or {}).get("winrate")),
        ])
    return rows


# ------------------------------------------------------------------
# Step112B／Step114 D：回放檢核——篩選 / 統計 / 時間線 / 單局摘要
# Step114 D 收斂（P1-2）：篩選／統計／時間線的聚合改由
# replay_query.py（A 線）為單一來源，本檔只留 UI 呈現層
# （篩選條件翻譯、統計文字排版、時間線逐行格式）。B 線舊
# 內聯實作（replay_matches_filter／filter_replay_summaries／
# 內聯 filter_replays／replay_timeline_events）已刪除。
# 語義選擇（與 A 線有差異處，擇 B 線 UI 行為，見 REPORT_D）：
#   - 智能體篩選：UI 輸入框為子字串搜尋（不分大小寫），A 線
#     agent_name 為精確比對；收斂後仍用子字串（UI 後處理）。
#   - 回合數缺失：B 線經 replay_summary 視為 0；A 線會排除，
#     故翻譯時先把 turns=None 補 0，行為與收斂前一致。
#   - 日期：B 線為 recorded_at 前綴，譯為 A 線區間
#     [date, date+"\uffff"]，與前綴等價。
#   - 統計文字：A 線 summarize_replays 無 A/B 分邊勝負、
#     精選原因計數與日期範圍，此三欄取 replay_summary
#     欄位直讀（非第二套聚合），文字與收斂前一致。
#   - 時間線：A 線事件含快照差分推導（leader_damage 等）與
#     已錄製事件；UI 框沿用 B 線格式（每步一行、目前步 ▶、
#     超 300 行截斷），差分事件不另列行（明細框已有血量變化），
#     已錄製事件以子行顯示。
# 篩選條件 dict：
#   outcome: None | "a_win" | "b_win" | "draw"
#   agent: 子字串（不分大小寫，對 agent_a/b 名與玩家名）
#   min_turns / max_turns: int 或 None
#   date: "YYYY-MM-DD" 前綴（對 recorded_at）或 ""


def _filter_int(value):
    """篩選用整數解析：空/非數字/布林回 None，不報錯。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def normalize_replay_outcome_filter(value):
    """篩選勝負輸入正規化：a_win/b_win/draw 或中文標籤；
    全部/空/未知回 None。"""
    if value is None:
        return None
    mapping = {"a_win": "a_win", "A 勝": "a_win",
               "b_win": "b_win", "B 勝": "b_win",
               "draw": "draw", "和局": "draw"}
    return mapping.get(str(value).strip())


def apply_replay_filter(replays, filters) -> list:
    """回放清單套用篩選（純函式；Step114 D 收斂至 replay_query）。

    UI 篩選 dict 轉譯為 replay_query.filter_replays 的 kwargs
    後委派；空條件回原清單副本。轉譯細節見本節檔頭註解。
    """
    from replay_query import filter_replays as _rq_filter_replays
    replays = list(replays or [])
    filters = filters or {}
    if not filters:
        return replays
    outcome = normalize_replay_outcome_filter(filters.get("outcome"))
    kwargs = {}
    if outcome is not None:
        kwargs["outcome"] = {"a_win": 1, "b_win": -1, "draw": 0}[outcome]
    min_turns = _filter_int(filters.get("min_turns"))
    max_turns = _filter_int(filters.get("max_turns"))
    if min_turns is not None:
        kwargs["min_turns"] = min_turns
    if max_turns is not None:
        kwargs["max_turns"] = max_turns
    date = str(filters.get("date") or "").strip()
    if date:
        kwargs["date_from"] = date
        kwargs["date_to"] = date + "\uffff"
    normalized = []
    for replay in replays:
        if isinstance(replay, dict) and replay.get("turns") is None:
            replay = dict(replay)
            replay["turns"] = 0
        normalized.append(replay)
    kept = _rq_filter_replays(normalized, **kwargs)
    agent = str(filters.get("agent") or "").strip().lower()
    if agent:
        out = []
        for replay in kept:
            meta = (replay or {}).get("meta") or {}
            names = [str(meta[k]) for k in
                     ("agent_a_name", "agent_b_name") if meta.get(k)]
            names.extend(str(n) for n in
                         (replay.get("player_names") or []))
            if any(agent in n.lower() for n in names):
                out.append(replay)
        kept = out
    return kept


def format_replay_stats(replays) -> str:
    """回放清單統計摘要（純函式）：局數/勝負/A 勝率/
    平均回合數/平均步數/精選局數/日期範圍；無資料明示。

    Step114 D 收斂（P1-2）：總局數／和局／平均回合／平均
    步數取 replay_query.summarize_replays 的聚合；A/B 分邊
    勝負、精選原因計數、日期範圍為 A 線未建模的 UI 呈現欄
    位，取 replay_summary 欄位直讀。文字格式與收斂前一致。
    """
    from replay_query import summarize_replays
    from sandbox_replay import replay_summary
    replays = [r for r in list(replays or []) if isinstance(r, dict)]
    if not replays:
        return "回放統計：尚無回放（無資料）"
    agg = summarize_replays(replays)
    a_wins = sum(1 for r in replays
                 if int(r.get("outcome", 0) or 0) == 1)
    b_wins = sum(1 for r in replays
                 if int(r.get("outcome", 0) or 0) == -1)
    draws = int(agg.get("draws") or 0)
    decided = a_wins + b_wins
    winrate = (f"{a_wins / decided * 100:.1f}%"
               if decided else "無資料")
    avg_turns = agg.get("avg_turns")
    avg_turns_text = (f"{avg_turns:.1f}"
                      if avg_turns is not None else "無資料")
    avg_steps = agg.get("avg_steps")
    avg_steps_text = (f"{avg_steps:.1f}"
                      if avg_steps is not None else "無資料")
    summaries = [replay_summary(r) for r in replays]
    featured = sum(1 for s in summaries if s.get("featured_reason"))
    dates = sorted(str(s["recorded_at"])[:10]
                   for s in summaries if s.get("recorded_at"))
    date_text = (f"{dates[0]} ~ {dates[-1]}" if dates
                 else "無資料")
    lines = [
        f"回放統計（共 {len(replays)} 局）：",
        f"  勝負：A 勝 {a_wins}／B 勝 {b_wins}／和局 {draws}"
        f"（A 勝率 {winrate}，已判定 {decided} 局）",
        f"  平均回合數 {avg_turns_text}／平均步數 {avg_steps_text}",
        f"  精選對局 {featured} 局／日期範圍 {date_text}",
    ]
    return "\n".join(lines)


def format_replay_timeline(replay, current_index=-1,
                           max_lines=300) -> str:
    """回放事件時間線顯示文字（純函式）：每步一行
    「第 n/m 步・回合 T・玩家：動作」；目前步前綴 ▶；
    超過 max_lines 截斷並註明省略步數。

    Step114 D 收斂（P1-2）：步驟事件取
    replay_query.replay_event_timeline 的 base 事件（每步
    一則，extra 含 action）；快照差分推導事件不另列行
    （明細框已有血量／場面變化）；格式 v2 已錄製的逐筆
    事件（extra["recorded"]）以子行顯示。無步驟回
    「尚無步驟（無資料）」，與收斂前一致。
    """
    from replay_query import replay_event_timeline
    replay = replay or {}
    steps = replay.get("steps") or []
    total = len(steps)
    if not total:
        return "事件時間線：尚無步驟（無資料）"
    timeline = replay_event_timeline(replay)
    events = timeline.get("events") or []
    base = [e for e in events
            if (e.get("extra") or {}).get("action") is not None]
    recorded = {}
    for e in events:
        if (e.get("extra") or {}).get("recorded"):
            recorded.setdefault(int(e.get("step_index", 0)), []).append(e)
    lines = [f"事件時間線（共 {total} 步）："]
    shown = base[:max(0, int(max_lines))]
    for ev in shown:
        index = int(ev.get("step_index", 0))
        marker = "▶ " if index == current_index else "  "
        illegal = ("（非法，未執行）"
                   if (ev.get("extra") or {}).get("illegal") else "")
        lines.append(
            f"{marker}第 {index + 1}/{total} 步・"
            f"回合 {ev.get('turn')}・{ev.get('actor_name')}："
            f"{ev.get('label') or '（無動作描述）'}{illegal}")
        for rec in recorded.get(index, []):
            lines.append(f"    └ {rec.get('text')}")
    if total > len(shown):
        lines.append(f"  …以下省略 {total - len(shown)} 步")
    return "\n".join(lines)


def export_replay_to_path(replay, path, fmt="json"):
    """匯出單局回放（Step114 D，P1-3）：委派
    replay_query.write_replay_export；回傳 (ok, message)，
    失敗不拋錯、訊息明示原因。"""
    if not isinstance(replay, dict) or not replay:
        return False, "尚無對局可匯出：請先選取或現場推演一局。"
    from replay_query import write_replay_export
    try:
        written = write_replay_export(replay, path, fmt=fmt)
    except Exception as e:
        return False, f"匯出失敗：{e}"
    label = "文字版" if fmt == "text" else "JSON"
    return True, f"已匯出{label}：{written}"


def format_replay_match_summary(replay) -> str:
    """單局回放摘要（純函式）：對陣/勝者/回合/步數/終局血量/
    精選原因/精選分數/錄製時間；缺欄位顯示「無資料」。"""
    if not isinstance(replay, dict) or not replay:
        return "單局摘要：尚無對局（無資料）"
    from sandbox_replay import format_replay_label, replay_summary
    summary = replay_summary(replay)
    lines = [format_replay_label(replay)]
    lines.append(f"勝者：{summary.get('winner_name') or '和局'}")
    lines.append(f"回合數：{summary.get('turns') or '無資料'}"
                 f"／步數：{summary.get('steps') or '無資料'}")
    final = replay.get("final") or {}
    players = final.get("players") or []
    if len(players) == 2:
        names = replay.get("player_names") or ["玩家1", "玩家2"]
        hp_text = "／".join(
            f"{names[i]} {players[i].get('hp')}"
            for i in (0, 1))
        lines.append(f"終局血量：{hp_text}")
    else:
        lines.append("終局血量：無資料")
    reason = summary.get("featured_reason")
    lines.append(f"精選原因：{reason}" if reason
                 else "精選原因：無資料")
    score = summary.get("score")
    lines.append(f"精選分數：{score}" if score is not None
                 else "精選分數：無資料")
    recorded = summary.get("recorded_at")
    lines.append(f"錄製時間：{recorded}" if recorded
                 else "錄製時間：無資料")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PyQt6 UI
# ---------------------------------------------------------------------------

class SandboxPieChart(QWidget):
    """最終 CR>1800 職業分布圓餅圖（Step64）。

    資料來自 ladder_sandbox.cr_class_distribution；QPainter
    缺席或無人達標時只顯示佔位文字，旁邊文字圖例仍完整。
    """

    def __init__(self, parent=None):
        try:
            super().__init__(parent)
        except Exception:
            super().__init__()
        self._distribution = None
        self.setObjectName("pieChart")
        try:
            self.setMinimumHeight(SANDBOX_PIE_MIN_HEIGHT)
            self.setMinimumWidth(320)
        except Exception:
            pass

    def set_distribution(self, distribution):
        self._distribution = distribution
        update = getattr(self, "update", None)
        if callable(update):
            try:
                update()
            except Exception:
                pass
        return distribution

    def distribution(self):
        return self._distribution

    def paintEvent(self, event):  # noqa: N802 - Qt 命名
        if QPainter is None or QColor is None or QRectF is None:
            return
        painter = QPainter(self)
        try:
            render_hint = getattr(QPainter, "RenderHint", None)
            if render_hint is not None:
                painter.setRenderHint(render_hint.Antialiasing)
        except Exception:
            pass
        width = max(1, int(self.width()))
        height = max(1, int(self.height()))
        distribution = self._distribution or {}
        slices = [item for item in distribution.get("slices") or []
                  if int(item.get("count") or 0) > 0]
        total = int(distribution.get("total") or 0)
        threshold = float(distribution.get("threshold")
                          or SANDBOX_CR_PIE_THRESHOLD)
        if not total or not slices:
            painter.setPen(QColor("#636366"))
            painter.drawText(
                QRectF(16, 16, width - 32, height - 32),
                0x84,  # AlignCenter | TextWordWrap
                f"尚無 AI 的 CR 超過 {threshold:.0f}\n"
                "繼續推演後這裡會顯示職業分布圓餅圖")
            return
        diameter = max(80, min(height - 32, width // 2 - 24, 300))
        rect = QRectF(20, (height - diameter) / 2,
                      diameter, diameter)
        start_angle = 90 * 16
        for item in slices:
            span = int(round(float(item.get("share") or 0)
                             * 360 * 16))
            if span <= 0:
                continue
            painter.setBrush(QColor(item.get("color") or "#007aff"))
            if QPen is not None:
                painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawPie(rect, start_angle, -span)
            start_angle -= span
        # 圖例（職業/名數/百分比），與圓餅同色
        legend_x = 36 + diameter
        legend_y = max(24, (height - len(slices) * 30) // 2)
        for item in slices:
            painter.setBrush(QColor(item.get("color") or "#007aff"))
            painter.setPen(QColor(item.get("color") or "#007aff"))
            painter.drawRect(QRectF(legend_x, legend_y, 16, 16))
            painter.setPen(QColor("#1c1c1e"))
            painter.drawText(
                QRectF(legend_x + 24, legend_y - 3,
                       max(80, width - legend_x - 32), 24),
                0x81,  # AlignLeft | AlignVCenter
                f"{item['class_name']} {item['count']} 名"
                f"（{item['percent']:.1f}%）")
            legend_y += 30


REPLAY_DIALOG_DEFAULT_SIZE = (960, 640)  # Step120 預設較小
REPLAY_DIALOG_MIN_SIZE = (640, 480)
# 線AJ254：Nai 要求回放畫面比例固定、無右邊滾輪、步進不跳。
# 彈窗固定 10:7 尺寸（不再記憶/拖拉），戰場不進 QScrollArea，
# 每列固定高度預留（banner/delta/紋章列恆存在），內容多寡
# 不再改變版面幾何。
REPLAY_DIALOG_FIXED_SIZE = (1260, 882)
REPLAY_BOARD_ROW_HEIGHTS = {
    # 線KA255：hand/board/emblem 加高容折行兩至三行。
    # 線KB255：banner(20px字)/action(15px字) 列高須容字級行距
    # +垂直 padding+border，32px 必裁；banner/action 垂直
    # padding 8->4 並加高至 40/36，預算由 title/leader/center
    # 回收（各仍容其字級+留白），總高不變進 1260x882 無滾輪
    "title": 24, "action": 36, "banner": 40, "delta": 40,
    "leader": 40, "hand": 72, "board": 72, "emblem": 40,
    # 線MJ255：center 列共用 boardCenter(13px) 與紅色攻擊
    # 連線 boardAttackLink(16px字+padding8+border6，行距23
    # 合計37)；舊22px 必裁連線文字（Nai 2026-12-16 截圖
    # 中間紅條字被切）。加高至40，預算由列間距4->2、
    # 戰場上下邊距8->4 回收，總高不增（見下常數）。
    "center": 40,
}
# 線MJ255：戰場列間距/上下邊距合計（15列、14個間隔）。
# center 加高18px 由間距(省28)+邊距(省8) 回收有餘。
REPLAY_BOARD_ROW_SPACING = 2
REPLAY_BOARD_VERTICAL_MARGINS = 8
# 線AV254：保存尺寸無上限時，換螢幕/最大化後還原會超出
# 可視區造成捲軸與版面跳動；夾上限（還原時再以螢幕可用
# 區收斂，見 _restored_size）。
REPLAY_DIALOG_MAX_SIZE = (2560, 1600)
REPLAY_DIALOG_SETTINGS_KEY = "replayDialog/size"


def clamp_replay_dialog_size(width, height, available=None,
                             max_width=None, max_height=None):
    """彈窗尺寸夾限（純函式，可單測）：聯集 AV254/BA255。

    下限 REPLAY_DIALOG_MIN_SIZE、上限 REPLAY_DIALOG_MAX_SIZE
    （線AV254：保存尺寸無上限時換螢幕還原會溢出）。
    max_width/max_height 為額外上限，夾限不低於最小尺寸
    （AV254 語意）。available 為螢幕可用區邏輯像素（線BA255：
    Qt 已除以 DPI 縮放，125%/150%/200% 皆同口徑）；可用區
    小於最小尺寸時以可用區為準，不硬撐最小尺寸出界。
    available 缺席/不合法時不套用該夾限。無法解析的尺寸
    先退回預設值再套夾限（BA255 語意）。"""
    try:
        w, h = int(width), int(height)
    except Exception:
        w, h = REPLAY_DIALOG_DEFAULT_SIZE
    w = min(max(REPLAY_DIALOG_MIN_SIZE[0], w),
            REPLAY_DIALOG_MAX_SIZE[0])
    h = min(max(REPLAY_DIALOG_MIN_SIZE[1], h),
            REPLAY_DIALOG_MAX_SIZE[1])
    try:
        if max_width:
            w = min(w, max(REPLAY_DIALOG_MIN_SIZE[0],
                           int(max_width)))
        if max_height:
            h = min(h, max(REPLAY_DIALOG_MIN_SIZE[1],
                           int(max_height)))
    except Exception:
        pass
    try:
        aw, ah = int(available[0]), int(available[1])
    except Exception:
        return (w, h)
    if aw > 0:
        w = min(w, aw)
    if ah > 0:
        h = min(h, ah)
    return (w, h)


def parse_replay_dialog_size(value):
    """QSettings 保存尺寸解析（純函式）：QSize/序列/
    "960x640" 字串/dict 皆可，無法解析回 None。"""
    try:
        if value is None:
            return None
        if hasattr(value, "width") and hasattr(value, "height"):
            return clamp_replay_dialog_size(
                value.width(), value.height())
        if isinstance(value, dict):
            return clamp_replay_dialog_size(
                value.get("width"), value.get("height"))
        if isinstance(value, str):
            parts = re.split(r"[xX,\s]+", value.strip())
            parts = [p for p in parts if p]
            if len(parts) != 2:
                return None
            return clamp_replay_dialog_size(parts[0], parts[1])
        return clamp_replay_dialog_size(value[0], value[1])
    except Exception:
        return None


# 線BA255：各戰場標籤 QSS 垂直 padding+border 合計（px，邏輯
# 像素）。只作最小高下限的加項，字高部分改依實際 fontMetrics
# 行距，DPI/字型替代（微軟正黑體行高較大）時不被固定列高裁切。
REPLAY_LABEL_VERTICAL_PADDING = {
    "leaderBar": 20, "leaderBarActive": 20, "leaderBarHit": 20,
    "leaderBarHeal": 20, "boardAction": 8, "boardBanner": 12,
    "boardEmpty": 36, "boardAttackLink": 14,
    # 線KB255：boardAction padding4+4 無邊框=8；
    # boardBanner padding4+4+border2+2=12
    # 線MJ255：boardAttackLink padding4+4+border3+3=14，
    # 缺登記時 min_height 少算留白、版面壓縮仍裁字
}
_REPLAY_CARD_PADDING = 16  # 卡片類 padding 6+6 / 4+4 + border


def replay_label_min_height(text, line_spacing, object_name=None):
    """戰場標籤最小高（純函式）：顯式行數×行距+垂直留白。

    line_spacing 來自 QLabel.fontMetrics().lineSpacing()，已含
    DPI 縮放與實際字型行高；不合法（<=0/非數）回 0 表示不設
    下限，維持 Qt sizeHint。wordWrap 額外折行仍由 sizeHint/
    heightForWidth 決定，本下限只防版面把列壓到文字以下。"""
    try:
        spacing = int(line_spacing)
    except Exception:
        return 0
    if spacing <= 0:
        return 0
    lines = str(text or "").count("\n") + 1
    name = str(object_name or "")
    padding = REPLAY_LABEL_VERTICAL_PADDING.get(name)
    if padding is None:
        padding = (_REPLAY_CARD_PADDING
                   if name.endswith(("Card", "CardReady",
                                     "CardHighlight", "CardEvolve",
                                     "CardChanged", "CardDrawn",
                                     "emptySlot"))
                   else 0)
    return lines * spacing + padding


class ReplayPlayerDialog(QDialog if QDialog is not None else object):
    """Step119/120 回放額外彈窗：可調大小戰場/手牌/訊息 + 自動播放。

    沿用既有回放資料、replay_board_view 與 animation_frames；
    關閉時停 timer 並把步數/倍速同步回主面板。
    """

    def __init__(self, panel, replay, index=-1, speed=1.0):
        if QDialog is not None:
            super().__init__(panel)
        self.panel = panel
        self.replay = replay
        self.index = int(index)
        from sandbox_replay import normalize_replay_speed
        self.speed = normalize_replay_speed(speed)
        self.playing = False
        self._timer = None
        self._anim_gen = 0  # 線BI255：舊動畫影格取消世代
        try:
            self.setObjectName("replayDialog")
            self.setWindowTitle("對局回放（彈窗）")
            # 線AJ254：固定尺寸/比例，禁用拖拉縮放（Nai 定版
            # 1260x882、無滾輪、步進不跳），不還原保存尺寸。
            # 線BA255：可用螢幕（高 DPI 縮放下邏輯可用區變小）
            # 小於固定尺寸時，固定尺寸先夾進可用區，控制列
            # 不出界被裁；仍為固定尺寸、不可拖拉。
            _avail = self._available_size()
            _fixed = clamp_replay_dialog_size(
                *REPLAY_DIALOG_FIXED_SIZE, available=_avail)
            if _fixed == REPLAY_DIALOG_FIXED_SIZE:
                self.setFixedSize(*REPLAY_DIALOG_FIXED_SIZE)
            else:
                self.setFixedSize(*_fixed)
            self.setSizeGripEnabled(False)
        except Exception:
            pass
        layout = QVBoxLayout()
        try:
            layout.setContentsMargins(12, 12, 12, 12)
            layout.setSpacing(8)
        except Exception:
            pass
        self.board_widget = QWidget()
        self.board_widget.setObjectName("gameBoard")
        self.board_layout = QVBoxLayout()
        try:
            # 線MJ255：間距/邊距回收 center 列加高預算
            self.board_layout.setContentsMargins(
                10, REPLAY_BOARD_VERTICAL_MARGINS // 2, 10,
                REPLAY_BOARD_VERTICAL_MARGINS // 2)
            self.board_layout.setSpacing(REPLAY_BOARD_ROW_SPACING)
        except Exception:
            pass
        self.board_widget.setLayout(self.board_layout)
        # 線AJ254：不使用 QScrollArea（無右邊滾輪）；固定列高
        # 使戰場總高恆定，步進/動畫影格不跳版。
        self.board_scroll = None
        layout.addWidget(self.board_widget, 1)
        self.message_box = QTextEdit()
        try:
            self.message_box.setReadOnly(True)
            self.message_box.setObjectName("replayMessage")
            # 線AJ254：訊息區固定高度，文字多寡不擠壓戰場
            # 線KS255：80px+15px字只容3行，標題/原因折行第4行
            # 被裁；改 104px+14px字（replayMessage QSS）容4行
            self.message_box.setFixedHeight(
                REPLAY_MESSAGE_BOX_HEIGHT)
            self.message_box.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff
                if Qt is not None else 1)
        except Exception:
            pass
        layout.addWidget(self.message_box)
        # 進度：滑桿可拖曳跳步（缺席退回進度條/標籤）
        self.progress_slider = None
        self.progress_bar = None
        total = len((replay or {}).get("steps") or [])
        if QSlider is not None:
            try:
                slider = QSlider(Qt.Orientation.Horizontal) \
                    if Qt is not None else QSlider()
                slider.setRange(-1, max(-1, total - 1))
                slider.valueChanged.connect(self._on_seek)
                self.progress_slider = slider
                layout.addWidget(slider)
            except Exception:
                self.progress_slider = None
        if self.progress_slider is None and QProgressBar is not None:
            try:
                bar = QProgressBar()
                bar.setRange(0, max(1, total))
                self.progress_bar = bar
                layout.addWidget(bar)
            except Exception:
                self.progress_bar = None
        row = QHBoxLayout()
        self.prev_btn = QPushButton("上一步")
        self.prev_btn.clicked.connect(
            lambda checked=False: self.step(-1))
        row.addWidget(self.prev_btn)
        self.play_btn = QPushButton("▶ 播放")
        self.play_btn.clicked.connect(
            lambda checked=False: self.toggle_play())
        row.addWidget(self.play_btn)
        self.next_btn = QPushButton("下一步")
        self.next_btn.clicked.connect(
            lambda checked=False: self.step(1))
        row.addWidget(self.next_btn)
        self.speed_combo = panel._replay_speed_combo_widget()
        # 彈窗下拉改接自己的 handler（不與主面板重複觸發）
        try:
            self.speed_combo.currentIndexChanged.disconnect()
        except Exception:
            pass
        try:
            self.speed_combo.currentIndexChanged.connect(
                self._on_speed_changed)
            from sandbox_replay import REPLAY_SPEEDS
            self.speed_combo.setCurrentIndex(
                list(REPLAY_SPEEDS).index(self.speed))
        except Exception:
            pass
        row.addWidget(self.speed_combo)
        self.position_label = QLabel("尚無回放")
        self.position_label.setObjectName("replayPosition")
        # 線BI255：固定寬度保留，步數文字變化控制列不跳
        try:
            from sandbox_replay import (REPLAY_PLAY_BTN_MIN_WIDTH,
                                        REPLAY_POSITION_MIN_WIDTH)
            self.play_btn.setMinimumWidth(
                REPLAY_PLAY_BTN_MIN_WIDTH)
            self.position_label.setMinimumWidth(
                REPLAY_POSITION_MIN_WIDTH)
            self.prev_btn.setToolTip("上一步（←）")
            self.play_btn.setToolTip("播放/暫停（空白鍵）")
            self.next_btn.setToolTip("下一步（→）")
        except Exception:
            pass
        row.addWidget(self.position_label)
        self.close_btn = QPushButton("關閉")
        self.close_btn.clicked.connect(
            lambda checked=False: self.close())
        row.addWidget(self.close_btn)
        layout.addLayout(row)
        try:
            self.setLayout(layout)
        except Exception:
            pass
        self.show_step()

    # -- Step120 尺寸記憶 ------------------------------------------
    def _settings(self):
        if QSettings is None:
            return None
        try:
            return QSettings("sv_ai_v2", _settings_app_name())
        except Exception:
            return None

    def _available_size(self):
        """所在螢幕可用區邏輯像素 (w, h)；取不到回 None。

        線BA255：availableGeometry 已扣除工作列且為邏輯像素，
        不同解析度/DPI 縮放（100-200%）皆可直接與彈窗尺寸比。"""
        try:
            screen = None
            getter = getattr(self, "screen", None)
            if callable(getter):
                screen = getter()
            if screen is None and QApplication is not None:
                screen = QApplication.primaryScreen()
            if screen is None:
                return None
            geo = screen.availableGeometry()
            w, h = int(geo.width()), int(geo.height())
            return (w, h) if w > 0 and h > 0 else None
        except Exception:
            return None

    def _restored_size(self):
        avail = self._available_size()
        st = self._settings()
        if st is not None:
            try:
                size = parse_replay_dialog_size(
                    st.value(REPLAY_DIALOG_SETTINGS_KEY))
                if size is not None:
                    # 線AV254：多形式解析（QSize/序列/字串/dict）
                    # + 上限夾限；線BA255：再夾進所在螢幕可用區
                    # （_available_size，含 DPI 邏輯像素），不超出
                    # 目前螢幕、避免捲軸與版面跳動。
                    return clamp_replay_dialog_size(
                        size[0], size[1], available=avail)
            except Exception:
                pass
        return clamp_replay_dialog_size(
            *REPLAY_DIALOG_DEFAULT_SIZE, available=avail)

    def _save_size(self):
        st = self._settings()
        if st is None:
            return
        try:
            size = self.size()
            st.setValue(REPLAY_DIALOG_SETTINGS_KEY, size)
            st.sync()
        except Exception:
            pass

    def resizeEvent(self, event=None):
        try:
            super().resizeEvent(event)
        except Exception:
            pass
        self._save_size()

    # -- 播放控制 -------------------------------------------------
    def _total(self):
        return len((self.replay or {}).get("steps") or [])

    def _on_seek(self, value):
        self.stop()
        self.index = max(-1, min(int(value), self._total() - 1))
        self.show_step()

    def _on_speed_changed(self, *_args):
        speed = None
        data = getattr(self.speed_combo, "currentData", None)
        if callable(data):
            try:
                speed = data()
            except Exception:
                speed = None
        if speed is None:
            text = getattr(self.speed_combo, "currentText", None)
            if callable(text):
                try:
                    speed = float(str(text()).rstrip("x"))
                except Exception:
                    speed = None
        return self.set_speed(speed)

    def set_speed(self, speed):
        from sandbox_replay import normalize_replay_speed
        self.speed = normalize_replay_speed(speed)
        # 同步主面板（其 _set_replay_speed 也會回寫本下拉，同值無害）
        try:
            self.panel._replay_speed = self.speed
            combo = getattr(self.panel,
                            "sandbox_replay_speed_combo", None)
            from sandbox_replay import REPLAY_SPEEDS
            if combo is not None:
                combo.setCurrentIndex(
                    list(REPLAY_SPEEDS).index(self.speed))
        except Exception:
            pass
        # 線BI255：播放中改倍速立即以新間隔重啟計時，
        # 不等舊間隔（0.5x 時長達 2.2s）走完
        if self.playing and self._timer is not None:
            try:
                from sandbox_replay import autoplay_interval_ms
                self._timer.start(
                    autoplay_interval_ms(self.speed))
            except Exception:
                pass
        return self.speed

    def step(self, delta):
        self.stop()
        self.index = max(-1, min(self.index + int(delta),
                                 self._total() - 1))
        self.show_step()
        return self.index

    def toggle_play(self):
        if self.playing:
            self.stop()
            return False
        if self.index >= self._total() - 1:
            self.index = -1  # 結局重播
        self.playing = True
        try:
            self.play_btn.setText("⏸ 暫停")
        except Exception:
            pass
        self._advance()
        return True

    def _advance(self):
        if not self.playing:
            return
        nxt = self.index + 1
        if nxt >= self._total():
            self.stop()
            return
        self.index = nxt
        self.show_step()
        if self.index >= self._total() - 1:
            self.stop()
            return
        from sandbox_replay import (animation_frames,
                                    animation_total_ms,
                                    autoplay_interval_ms)
        if QTimer is not None:
            if self._timer is None:
                self._timer = QTimer(self)
                self._timer.setSingleShot(True)
                self._timer.timeout.connect(self._advance)
            self._timer.start(max(
                autoplay_interval_ms(self.speed),
                animation_total_ms(animation_frames(
                    self.replay, self.index), self.speed)
                + 300))

    def stop(self):
        self.playing = False
        # 線BI255：取消未播完動畫影格，舊 singleShot 不得
        # 在暫停/步進/關閉後覆蓋新畫面（畫面跳動根因之一）
        self._anim_gen = self.__dict__.get("_anim_gen", 0) + 1
        try:
            self.panel._replay_anim_frame = None
        except Exception:
            pass
        timer = self._timer
        stop = getattr(timer, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass
        try:
            self.play_btn.setText("▶ 播放")
        except Exception:
            pass

    def show_step(self):
        from sandbox_replay import (animation_frames,
                                    format_replay_step_compact,
                                    replay_board_view,
                                    scaled_animation_ms)
        view = replay_board_view(self.replay, self.index)
        self.panel._render_sandbox_board(
            view, layout=self.board_layout, fixed_rows=True)
        try:
            self.message_box.setPlainText(
                format_replay_step_compact(self.replay, self.index))
        except Exception:
            pass
        total = self._total()
        try:
            from sandbox_replay import replay_control_state
            state = replay_control_state(self.index, total)
            self.position_label.setText(state["position_text"])
            # 線BI255：邊界停用步進鈕（開局無上一步/結局無
            # 下一步），免按了只暫停播放卻無畫面回饋
            self.prev_btn.setEnabled(state["prev_enabled"])
            self.next_btn.setEnabled(state["next_enabled"])
            self.play_btn.setEnabled(state["play_enabled"])
        except Exception:
            pass
        for widget, value in (
                (self.progress_slider, self.index),
                (self.progress_bar, max(0, self.index + 1))):
            if widget is None:
                continue
            try:
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
            except Exception:
                pass
        # 動畫影格（倍速縮放）；無 QTimer 直接定格
        # 線BI255：世代標記，快速步進/暫停後舊影格直接丟棄
        self._anim_gen = self.__dict__.get("_anim_gen", 0) + 1
        gen = self._anim_gen
        frames = animation_frames(self.replay, self.index)
        if frames and QTimer is not None:
            def apply_frame(pos):
                if gen != self._anim_gen:
                    return
                if pos >= len(frames):
                    self.panel._replay_anim_frame = None
                    return
                frame = frames[pos]
                self.panel._replay_anim_frame = (
                    None if frame["phase"] == "settle" else frame)
                self.panel._render_sandbox_board(
                    view, layout=self.board_layout, fixed_rows=True)
                if frame["duration_ms"] > 0:
                    QTimer.singleShot(
                        scaled_animation_ms(frame["duration_ms"],
                                            self.speed),
                        lambda: apply_frame(pos + 1))
            try:
                apply_frame(0)
            except Exception:
                self.panel._replay_anim_frame = None
        return view

    def keyPressEvent(self, event=None):
        """線BI255 快捷鍵：←/→ 步進、空白播放、Home/End
        開局/結局、PgUp/PgDn ±10 步、+/- 倍速。焦點在明細
        文字框/倍速下拉/進度滑桿時歸元件原生行為不劫持；
        播放鈕聚焦時空白鍵由按鈕原生觸發，不會重複切換。"""
        try:
            from sandbox_replay import (next_replay_speed,
                                        replay_shortcut_action)
            key_map = {}
            if Qt is not None:
                key_map = {
                    Qt.Key.Key_Left: "left",
                    Qt.Key.Key_Right: "right",
                    Qt.Key.Key_Space: "space",
                    Qt.Key.Key_Home: "home",
                    Qt.Key.Key_End: "end",
                    Qt.Key.Key_PageUp: "pageup",
                    Qt.Key.Key_PageDown: "pagedown",
                    Qt.Key.Key_Plus: "plus",
                    Qt.Key.Key_Equal: "equal",
                    Qt.Key.Key_Minus: "minus",
                }
            focus = None
            if QApplication is not None:
                focus = QApplication.focusWidget()
            focus_kind = None
            for kind, cls in (("text", QTextEdit),
                              ("text", QLineEdit),
                              ("combo", QComboBox),
                              ("slider", QSlider)):
                if cls is not None and isinstance(focus, cls):
                    focus_kind = kind
                    break
            action = replay_shortcut_action(
                key_map.get(event.key()), focus_kind)
            if action is None:
                return super().keyPressEvent(event)
            event.accept()
            if action == "prev":
                self.step(-1)
            elif action == "next":
                self.step(1)
            elif action == "toggle":
                self.toggle_play()
            elif action == "start":
                self.step(-10 ** 9)
            elif action == "end":
                self.step(10 ** 9)
            elif action == "rewind10":
                self.step(-10)
            elif action == "ffwd10":
                self.step(10)
            elif action in ("speed_up", "speed_down"):
                self.set_speed(next_replay_speed(
                    self.speed,
                    1 if action == "speed_up" else -1))
                # 同步下拉顯示（set_speed 已同步主面板；
                # 本彈窗下拉由主面板回寫路徑涵蓋不到時補上）
                try:
                    from sandbox_replay import REPLAY_SPEEDS
                    self.speed_combo.blockSignals(True)
                    self.speed_combo.setCurrentIndex(
                        list(REPLAY_SPEEDS).index(self.speed))
                    self.speed_combo.blockSignals(False)
                except Exception:
                    pass
        except Exception:
            try:
                return super().keyPressEvent(event)
            except Exception:
                pass

    def closeEvent(self, event=None):
        """關閉停 timer，步數/倍速同步回主面板。"""
        self._save_size()
        self.stop()
        try:
            self.panel._sandbox_replay_index = self.index
            self.panel._replay_speed = self.speed
            self.panel._replay_popup = None
            self.panel._show_sandbox_replay_step()
        except Exception:
            pass
        if event is not None:
            try:
                event.accept()
            except Exception:
                pass


class ControlPanel(QWidget):
    """操作 UI 主視窗。deck_manager 可注入（測試 / main 共用）。"""

    def __init__(self, base_dir=None, deck_manager=None, parent=None,
                 update_checker=None, update_performer=None,
                 auto_check_update=True, live_process=None):
        if not _QT_AVAILABLE:
            raise RuntimeError(f"PyQt6 未安裝，無法開啟操作 UI：{_QT_ERROR}")
        super().__init__(parent)
        self.base_dir = _base(base_dir)
        self._deck_manager = deck_manager
        self._msg_queue = queue.Queue()
        self._evolution_thread = None
        self._variant_evolution_thread = None
        self._evaluate_thread = None
        self._deck_import_thread = None
        self._training_import_thread = None
        self._targeted_thread = None
        self._overnight_thread = None
        self._overnight_stop = False
        self._targeted_stop = False  # Step114：針對性訓練停止旗標
        self._variant_evolution_stop = False  # Step114：變體演進停止旗標
        self._evolution_stop = False  # Step114：全主流演進停止旗標
        self._sandbox_thread = None
        self._sandbox_last_auto_refresh = 0.0
        self._sandbox_showcase_thread = None
        self._sandbox_record_replays = False
        self._sandbox_stop = False
        self._sandbox_speed_prev = None  # Step108B 即時速度上筆樣本
        self._sandbox_last_auto_refresh = 0.0
        self._sandbox_reset_armed = False
        self._bench_thread = None  # Step108B bench 背景執行緒
        self._last_bench_result = None  # Step114 套用 sims 用
        self._setup_all_thread = None  # Step114 重訓全流程
        self._data_refresh_thread = None  # Step114 crawl/compile等
        self._calibrate_thread = None  # Step114 校準
        self._general_train_thread = None  # Step114 一般訓練
        self._reset_model_thread = None  # Step114 模型重置
        self._bench_apply_thread = None  # Step114 套用 sims
        self._setup_all_armed = False  # Step114 兩段式確認
        self._reset_model_armed = False  # Step114 兩段式確認
        self._bench_apply_armed = False  # Step114 兩段式確認
        self._diag_thread = None  # Step114E 感知診斷背景執行緒
        self._match_report_thread = None  # Step114E 勝率報告背景執行緒
        self._check_meta_thread = None  # Step114E 主流檢查背景執行緒
        self._sandbox_replays = []  # Step60 冠軍/精選對局回放
        self._sandbox_replays_all = []  # Step112B 篩選前完整清單
        self._replay_filter = {}  # Step112B 回放篩選條件
        self._sandbox_replay = None
        self._sandbox_replay_index = -1  # -1=開局
        self._populating_replays = False
        # Step80 live 打牌助手子程序（可注入測試假程序）
        self._live_process = live_process or (
            _live_assistant.LiveAssistantProcess(base_dir=self.base_dir)
            if _live_assistant else None)
        self._live_last_state = None
        self._update_thread = None
        self._update_available = False
        self._update_checker = update_checker or (
            _auto_update.check_for_updates if _auto_update else None)
        self._update_performer = update_performer or (
            _auto_update.perform_update if _auto_update else None)
        self._last_training_deck = None  # {name, path, text}
        self._selectable_decks = []  # Step57 資料庫已有牌組
        self._database_rows = []  # Step57 資料庫表格列 -> entry
        self._populating_saved_decks = False
        self.setWindowTitle("sv_ai_v2 操作面板")
        self.resize(*WINDOW_SIZE)
        try:
            self.setMinimumSize(*WINDOW_MIN_SIZE)
        except Exception:
            pass
        self.setStyleSheet(LIGHT_THEME_QSS)

        self.tabs = QTabWidget()
        # Step49C 流程順序：匯入 → 針對性訓練 → 變體演進 → 資料庫 → 進度
        builders = (self._build_import_tab, self._build_training_tab,
                    self._build_evolution_tab, self._build_database_tab,
                    self._build_status_tab, self._build_sandbox_tab,
                    self._build_live_tab)
        for build, label in zip(builders, TAB_LABELS):
            page = build()
            self._wrap_tab_labels(page)
            # 線KF255/MC255：除沙盒（自帶單一整頁捲動區）
            # 外每頁包捲動區，避免雙層捲動；內容高於視窗/
            # DPI縮放時捲動而非壓縮裁切控制項
            if label != "6 天梯沙盒":
                page = self._scrollable_tab(page)
            self.tabs.addTab(page, label)
        layout = QVBoxLayout()
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        header = QFrame() if QFrame is not None else QWidget()
        header.setObjectName("headerFrame")
        header_layout = QVBoxLayout()
        header_layout.setContentsMargins(18, 14, 18, 14)
        title = QLabel("sv_ai_v2 操作面板")
        title.setObjectName("titleLabel")
        header_layout.addWidget(title)
        self.summary_label = QLabel("載入狀態中…")
        self.summary_label.setObjectName("summaryLabel")
        header_layout.addWidget(self.summary_label)
        self.workflow_label = QLabel("")
        self.workflow_label.setObjectName("workflowLabel")
        header_layout.addWidget(self.workflow_label)
        # Step50 自動更新列：狀態文字 + 一鍵更新按鈕（啟動時背景檢查）
        update_row = QHBoxLayout()
        self.update_label = QLabel("更新狀態：檢查中…")
        self.update_label.setObjectName("updateLabel")
        update_row.addWidget(self.update_label)
        self.update_btn = QPushButton("檢查更新")
        self.update_btn.clicked.connect(self._on_update_clicked)
        update_row.addWidget(self.update_btn)
        header_layout.addLayout(update_row)
        # Step80 打牌助手快捷列：最終用途入口，任何分頁可見
        live_row = QHBoxLayout()
        self.live_status_label = QLabel("打牌助手未開啟")
        self.live_status_label.setObjectName("updateLabel")
        live_row.addWidget(self.live_status_label)
        self.live_toggle_btn = self._primary(
            QPushButton("開啟打牌助手（Alt+S/Alt+H）"))
        self.live_toggle_btn.clicked.connect(
            lambda checked=False: self._on_live_toggle())
        live_row.addWidget(self.live_toggle_btn)
        header_layout.addLayout(live_row)
        header.setLayout(header_layout)
        layout.addWidget(header)
        layout.addWidget(self.tabs)
        self.setLayout(layout)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll_queue)
        self._timer.start(200)
        self.refresh_database()
        self.refresh_status()
        self.refresh_sandbox()
        self.refresh_live()
        self.refresh_summary()
        if auto_check_update:
            self.check_updates_async()

    # -- 共用小工具 ---------------------------------------------------
    def _manager(self):
        if self._deck_manager is None:
            self._deck_manager = _make_deck_manager()
        return self._deck_manager


    @staticmethod
    def _result_box(placeholder="結果將顯示在這裡"):
        box = QTextEdit()
        box.setReadOnly(True)
        box.setObjectName("logBox")
        try:
            # 線MG255：文字框 minimum 寬不反推整頁寬
            box.setMinimumWidth(0)
        except Exception:
            pass
        box.setPlaceholderText(placeholder)
        try:
            # 線KS255：依框寬折行（不橫向溢出/不出橫滾輪）
            box.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        except Exception:
            pass
        if QFont is not None:
            try:
                box.setFont(QFont("Consolas", 11))
            except Exception:
                pass
        return box

    @staticmethod
    def _resize_result_box(box, min_height, max_height):
        """依文件實際高度調整框高（線KS255）。

        文件高含折行後視覺行；加 QSS 垂直 padding/border。
        stub/無 document 時只設下限，不崩。"""
        if getattr(box, "_ks_resizing", False):
            return int(min_height)
        height = int(min_height)
        try:
            box._ks_resizing = True
            doc = box.document()
            viewport = box.viewport()
            width = int(viewport.width())
            if width > 0:
                doc.setTextWidth(max(1, width - 24))
            height = fit_result_box_height(
                int(doc.size().height())
                + RESULT_BOX_VERTICAL_PADDING,
                min_height, max_height)
        except Exception:
            pass
        finally:
            try:
                box._ks_resizing = False
            except Exception:
                pass
        try:
            box.setFixedHeight(height)
        except Exception:
            try:
                box.setMinimumHeight(height)
                box.setMaximumHeight(height)
            except Exception:
                pass
        return height

    @classmethod
    def _auto_fit_result_box(cls, box, min_height, max_height):
        """文字框自動適高：內容變/框寬變即重算（線KS255）。

        取代舊 setMaximumHeight(110) 硬上限——那是文字被裁
        一半+右滾輪根因。容得下不出滾輪，超上限才捲動。"""
        try:
            box.setMinimumHeight(int(min_height))
            box.setMaximumHeight(int(max_height))
        except Exception:
            pass
        try:
            if Qt is not None:
                box.setVerticalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                box.setHorizontalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        except Exception:
            pass
        resize = lambda *_a: cls._resize_result_box(
            box, min_height, max_height)
        try:
            box.textChanged.connect(resize)
        except Exception:
            pass
        try:
            box.document().documentLayout() \
                .documentSizeChanged.connect(resize)
        except Exception:
            pass
        resize()
        return box

    @staticmethod
    def _primary(button):
        button.setObjectName("primaryButton")
        return button

    @staticmethod
    def _tab_layout():
        """Step80 版面整理：各分頁統一邊距 16 與間距 12，
        區塊不貼邊、不擠在一起。"""
        layout = QVBoxLayout()
        try:
            layout.setContentsMargins(16, 16, 16, 16)
            layout.setSpacing(12)
        except Exception:
            pass
        return layout

    @staticmethod
    def _scrollable_tab(page):
        """線KF255：頁面包 QScrollArea（widgetResizable），
        內容超出視窗高度時捲動，控制項不被版面壓縮裁切。"""
        if QScrollArea is None:
            return page
        try:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            return scroll
        except Exception:
            return page

    @staticmethod
    def _cap_combo_min_width(widget, min_chars=None):
        """線MG255：下拉 minimum 寬不隨最長項目膨脹。

        QComboBox 預設 AdjustToContentsOnFirstShow，模型/
        回放/牌組名一長，minimumSizeHint 就把整頁撐寬於
        viewport（水平捲軸關閉下右側裁切）。改依
        minimumContentsLength 計 minimum、寬度跟版面
        Expanding 伸展；窄時文字 elide，完整文字靠
        tooltip/下拉清單，不裁整頁。stub 退回原 widget。"""
        if widget is None:
            return widget
        if min_chars is None:
            min_chars = SANDBOX_COMBO_MIN_CONTENTS_LENGTH
        try:
            policy_cls = getattr(type(widget),
                                 "SizeAdjustPolicy", None)
            if policy_cls is None and QComboBox is not None:
                policy_cls = QComboBox.SizeAdjustPolicy
            if policy_cls is not None:
                widget.setSizeAdjustPolicy(
                    policy_cls.
                    AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(int(min_chars))
            widget.setMinimumWidth(0)
        except Exception:
            pass
        try:
            if QSizePolicy is not None:
                widget.setSizePolicy(
                    QSizePolicy.Policy.Expanding,
                    QSizePolicy.Policy.Fixed)
        except Exception:
            pass
        return widget

    @staticmethod
    def _cap_edit_min_width(widget, min_width=64, max_width=180):
        """線MG255：文字輸入 minimum 寬封頂（同上防撐寬）。"""
        try:
            widget.setMinimumWidth(int(min_width))
            widget.setMaximumWidth(int(max_width))
        except Exception:
            pass
        return widget

    def _install_page_wheel_forward(self, widget):
        """線MC255：內層元件滾輪轉交第6頁整頁捲動區。"""
        if widget is None or QObject is None:
            return False
        try:
            filt = getattr(self, "_sandbox_wheel_filter", None)
            if filt is None:
                filt = _PageWheelFilter(
                    lambda: getattr(
                        self, "sandbox_scroll_area", None))
                self._sandbox_wheel_filter = filt
            targets = [widget]
            viewport = getattr(widget, "viewport", None)
            if callable(viewport):
                try:
                    targets.append(viewport())
                except Exception:
                    pass
            for target in targets:
                if target is not None:
                    target.installEventFilter(filt)
            return True
        except Exception:
            return False

    @staticmethod
    def _fit_sandbox_table_height(table, row_count,
                                  max_visible_rows,
                                  min_height):
        """線MC255：表格依列數適高封頂，整頁捲動為主。"""
        height = sandbox_table_height(
            row_count, max_visible_rows, min_height)
        try:
            table.setMinimumHeight(int(min_height))
        except Exception:
            pass
        try:
            table.setMaximumHeight(height)
        except Exception:
            pass
        try:
            table.setFixedHeight(height)
        except Exception:
            pass
        if Qt is not None:
            try:
                table.setVerticalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                table.setHorizontalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            except Exception:
                pass
        return height

    @staticmethod
    def _wrap_tab_labels(page):
        """線KF255：頁內所有 QLabel 開 wordWrap，長說明文字
        折行完整顯示，不溢出右側被切。"""
        if QLabel is None:
            return
        try:
            labels = page.findChildren(QLabel)
        except Exception:
            return
        for label in labels or []:
            try:
                label.setWordWrap(True)
            except Exception:
                pass

    @staticmethod
    def _section_label(text):
        """Step80 區塊標題（粗體小標，區分各功能區塊）。"""
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        return label

    @staticmethod
    def _progress_bar():
        if QProgressBar is None:
            return None
        bar = QProgressBar()
        bar.setRange(0, 0)  # 不確定進度（背景工作無百分比）
        bar.setTextVisible(False)
        bar.hide()
        return bar

    @staticmethod
    def _workers_selector(initial="自動"):
        """worker 數選擇元件：QComboBox（自動/1/2/4/8）；
        缺席（舊 stub/環境）退回 QLineEdit，預設「自動」。
        線AV254：initial 為保存還原的顯示文字。"""
        if QComboBox is not None:
            combo = QComboBox()
            for label, value in WORKER_OPTIONS:
                try:
                    combo.addItem(label, value)
                except Exception:
                    combo.addItem(label)
            labels = [label for label, _v in WORKER_OPTIONS]
            if initial in labels:
                try:
                    combo.setCurrentIndex(labels.index(initial))
                except Exception:
                    pass
            return combo
        edit = QLineEdit()
        edit.setText(initial or "自動")
        edit.setPlaceholderText("worker 數：自動/1/2/4/8")
        return edit

    def _selected_workers(self, widget=None) -> int:
        """讀取 worker 數選擇並正規化（自動 -> -1）。"""
        if widget is None:
            widget = getattr(self, "targeted_workers_widget", None)
        if widget is None:
            return DEFAULT_WORKERS
        current_data = getattr(widget, "currentData", None)
        if callable(current_data):
            data = current_data()
            if data is not None:
                return parse_workers(data)
        current_text = getattr(widget, "currentText", None)
        if callable(current_text) and current_text():
            return parse_workers(current_text())
        return parse_workers(widget.text())

    def _selected_sandbox_workers(self) -> int:
        """沙盒同時打牌 worker 數（Step66，自動 -> -1）。"""
        return self._selected_workers(
            getattr(self, "sandbox_workers_widget", None))

    @staticmethod
    def _sandbox_policy_selector(initial="模型（預設）"):
        """沙盒策略選擇（Step78）：模型（預設）/貪婪。
        線AV254：initial 為保存還原的顯示文字。"""
        if QComboBox is not None:
            combo = QComboBox()
            for label, value in (("模型（預設）", "model"),
                                 ("貪婪", "heuristic")):
                try:
                    combo.addItem(label, value)
                except Exception:
                    combo.addItem(label)
            if initial == "貪婪":
                try:
                    combo.setCurrentIndex(1)
                except Exception:
                    pass
            return combo
        edit = QLineEdit()
        edit.setText(initial or "模型（預設）")
        edit.setPlaceholderText("策略：模型（預設）/貪婪")
        return edit

    def _selected_sandbox_policy(self) -> str:
        widget = getattr(self, "sandbox_policy_widget", None)
        if widget is None:
            return "model"
        current_data = getattr(widget, "currentData", None)
        if callable(current_data):
            data = current_data()
            # 線H26：損壞/未知 data 原原樣傳後端，改白名單
            if data in ("model", "heuristic"):
                return data
        text = ""
        current_text = getattr(widget, "currentText", None)
        if callable(current_text) and current_text():
            text = str(current_text())
        elif hasattr(widget, "text"):
            text = str(widget.text() or "")
        return ("heuristic" if "貪婪" in text
                or text.strip().lower() == "heuristic" else "model")

    @staticmethod
    def _sandbox_mode_selector(initial="一般（主流+變體演化）"):
        """線KQ255 訓練環境選擇：一般（主流+變體演化）/
        主流專用（僅14套主流、無變體/無淘汰、獨立狀態檔）。"""
        if QComboBox is not None:
            combo = QComboBox()
            for label, value in (
                    ("一般（主流+變體演化）", "general"),
                    ("主流專用（僅14套主流）", "meta_only")):
                try:
                    combo.addItem(label, value)
                except Exception:
                    combo.addItem(label)
            if "主流專用" in str(initial or ""):
                try:
                    combo.setCurrentIndex(1)
                except Exception:
                    pass
            return combo
        edit = QLineEdit()
        edit.setText(initial or "一般（主流+變體演化）")
        edit.setPlaceholderText(
            "訓練環境：一般（主流+變體演化）/主流專用（僅14套主流）")
        return edit

    def _selected_sandbox_mode(self) -> str:
        widget = getattr(self, "sandbox_mode_widget", None)
        if widget is None:
            return "general"
        current_data = getattr(widget, "currentData", None)
        if callable(current_data):
            data = current_data()
            if data in ("general", "meta_only"):
                return data
        text = ""
        current_text = getattr(widget, "currentText", None)
        if callable(current_text) and current_text():
            text = str(current_text())
        elif hasattr(widget, "text"):
            text = str(widget.text() or "")
        return ("meta_only" if "主流專用" in text
                or text.strip().lower() == "meta_only"
                else "general")

    @staticmethod
    def _sandbox_copies_selector(initial=None):
        """線MB255 每套副本數下拉（主流專用；每套拉齊
        不偏科）。QComboBox 缺席退文字輸入。"""
        try:
            initial = int(str(initial).strip())
        except (TypeError, ValueError):
            initial = SANDBOX_COPIES_PER_DECK_DEFAULT
        if initial not in SANDBOX_COPIES_PER_DECK_OPTIONS:
            initial = SANDBOX_COPIES_PER_DECK_DEFAULT
        if QComboBox is not None:
            combo = QComboBox()
            for copies in SANDBOX_COPIES_PER_DECK_OPTIONS:
                label = f"每套 {copies} 副本（共 {copies * 14} 名）"
                try:
                    combo.addItem(label, copies)
                except Exception:
                    combo.addItem(label)
            try:
                combo.setCurrentIndex(
                    SANDBOX_COPIES_PER_DECK_OPTIONS.index(initial))
                combo.setToolTip(
                    "主流專用：14套每套相同副本數，各套訓練量"
                    "一致；一般模式用每職業 AI 數量")
            except Exception:
                pass
            return combo
        edit = QLineEdit()
        edit.setText(str(initial))
        edit.setPlaceholderText("每套副本數：1/2/5/10/15/20/25/50")
        return edit

    def _selected_copies_per_deck(self) -> int:
        widget = getattr(self, "sandbox_copies_widget", None)
        if widget is None:
            return SANDBOX_COPIES_PER_DECK_DEFAULT
        current_data = getattr(widget, "currentData", None)
        if callable(current_data):
            data = current_data()
            if data in SANDBOX_COPIES_PER_DECK_OPTIONS:
                return int(data)
        text = ""
        current_text = getattr(widget, "currentText", None)
        if callable(current_text) and current_text():
            text = str(current_text())
        elif hasattr(widget, "text"):
            text = str(widget.text() or "")
        import re as _re
        match = _re.search(r"(\d+)", text)
        if match and int(match.group(1)) in \
                SANDBOX_COPIES_PER_DECK_OPTIONS:
            return int(match.group(1))
        return SANDBOX_COPIES_PER_DECK_DEFAULT

    @staticmethod
    def _sandbox_leaderboard_view_selector():
        """線KU255 排行榜檢視：按套牌彙總/副本明細切換。

        主流專用預設彙總（14 套平均 CR/總勝率，避免同套
        副本洗版前段）；一般模式預設副本明細原榜。
        QComboBox 缺席退文字輸入。
        """
        if QComboBox is not None:
            combo = QComboBox()
            for label, value in (
                    ("按套牌彙總（14 套）", "meta"),
                    ("副本明細（全部 AI）", "detail")):
                try:
                    combo.addItem(label, value)
                except Exception:
                    combo.addItem(label)
            try:
                combo.setMinimumHeight(CONTROL_MIN_TOTAL_HEIGHT)
                combo.setToolTip(
                    "主流專用預設按套牌彙總看 14 套強弱；"
                    "切副本明細看每名 AI，彙總列雙擊展開該套副本")
            except Exception:
                pass
            return combo
        edit = QLineEdit()
        edit.setText("副本明細（全部 AI）")
        edit.setPlaceholderText("排行榜檢視：按套牌彙總/副本明細")
        return edit

    def _selected_leaderboard_view(self) -> str:
        widget = getattr(self, "sandbox_leaderboard_view_widget",
                         None)
        if widget is None:
            return "detail"
        current_data = getattr(widget, "currentData", None)
        if callable(current_data):
            data = current_data()
            if data in ("meta", "detail"):
                return data
        text = ""
        current_text = getattr(widget, "currentText", None)
        if callable(current_text) and current_text():
            text = str(current_text())
        elif hasattr(widget, "text"):
            text = str(widget.text() or "")
        return "meta" if "彙總" in text else "detail"

    def _set_leaderboard_view(self, view):
        widget = getattr(self, "sandbox_leaderboard_view_widget",
                         None)
        if widget is None:
            return
        # 程式設定不觸發手動切換處理（防遞迴刷新/清篩選）
        self._sandbox_view_programmatic = True
        try:
            try:
                widget.setCurrentIndex(0 if view == "meta" else 1)
            except Exception:
                try:
                    widget.setText("按套牌彙總（14 套）"
                                   if view == "meta"
                                   else "副本明細（全部 AI）")
                except Exception:
                    pass
        finally:
            self._sandbox_view_programmatic = False

    @staticmethod
    def _model_progress_games_selector():
        """線KO255：每對手局數下拉（50/100/200/400，預設 200）；
        QComboBox 缺席退回文字輸入。"""
        if QComboBox is not None:
            combo = QComboBox()
            for games in MODEL_PROGRESS_GAME_OPTIONS:
                try:
                    combo.addItem(f"{games} 局", games)
                except Exception:
                    combo.addItem(f"{games} 局")
            try:
                combo.setCurrentIndex(
                    MODEL_PROGRESS_GAME_OPTIONS.index(
                        MODEL_PROGRESS_DEFAULT_GAMES))
            except Exception:
                pass
            return combo
        edit = QLineEdit()
        edit.setText(str(MODEL_PROGRESS_DEFAULT_GAMES))
        edit.setPlaceholderText("每對手局數：50/100/200/400")
        return edit

    def _selected_model_progress_games(self) -> int:
        widget = getattr(self, "model_progress_games_widget", None)
        if widget is None:
            return MODEL_PROGRESS_DEFAULT_GAMES
        current_data = getattr(widget, "currentData", None)
        if callable(current_data):
            data = current_data()
            if data in MODEL_PROGRESS_GAME_OPTIONS:
                return int(data)
        text = ""
        current_text = getattr(widget, "currentText", None)
        if callable(current_text) and current_text():
            text = str(current_text())
        elif hasattr(widget, "text"):
            text = str(widget.text() or "")
        match = re.search(r"\d+", text)
        if match and int(match.group()) in \
                MODEL_PROGRESS_GAME_OPTIONS:
            return int(match.group())
        return MODEL_PROGRESS_DEFAULT_GAMES

    # -- 線KP255：第5頁模型下拉選單（主體/對手快照）----------
    def _model_progress_model_selector(self, kind):
        """模型下拉：現役+model_backups 全部備份（名稱/時間/
        大小）；kind="subject" 預設現役、"snapshot" 預設最新
        備份並多一項「不比快照」。QComboBox 缺席退文字輸入
        （填路徑，空=預設）。列高/寬度防文字裁切。"""
        if QComboBox is None:
            edit = QLineEdit()
            edit.setPlaceholderText(
                "模型路徑（空=現役）" if kind == "subject"
                else "對手模型路徑（空=最新備份）")
            try:
                edit.setMinimumHeight(36)
            except Exception:
                pass
            return edit
        combo = QComboBox()
        try:
            combo.setMinimumHeight(36)
            combo.setMinimumWidth(340)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToContents)
        except Exception:
            pass
        self._fill_model_progress_combo(combo, kind)
        return combo

    def _fill_model_progress_combo(self, combo, kind,
                                   keep_path=None):
        """（重新）填模型下拉並選預設/保留原選；回選中路徑。"""
        choices = load_model_progress_model_choices(self.base_dir)
        if keep_path is None:
            keep_path = self._combo_current_data(combo)
        try:
            combo.clear()
        except Exception:
            pass
        if kind == "snapshot":
            try:
                combo.addItem("不比快照（只比隨機/啟發式）", "")
            except Exception:
                combo.addItem("不比快照（只比隨機/啟發式）")
        if not choices:
            try:
                combo.addItem("尚無模型（現役與備份皆無）", "")
            except Exception:
                combo.addItem("尚無模型（現役與備份皆無）")
        for choice in choices:
            try:
                combo.addItem(choice["label"], choice["path"])
            except Exception:
                combo.addItem(choice["label"])
        # 預設：主體=現役（無現役取第一筆）、對手=最新備份
        # （無備份選「不比快照」）；keep_path 仍在清單則保留。
        paths = [c["path"] for c in choices]
        if keep_path and keep_path in paths:
            target = keep_path
        elif kind == "subject":
            current = [c["path"] for c in choices
                       if c.get("is_current")]
            target = current[0] if current else \
                (paths[0] if paths else "")
        else:
            backups = [c["path"] for c in choices
                       if not c.get("is_current")]
            target = backups[0] if backups else ""
        offset = 1 if kind == "snapshot" else 0
        try:
            if target in paths:
                combo.setCurrentIndex(paths.index(target) + offset)
            else:
                combo.setCurrentIndex(0)
            combo.setToolTip(combo.currentText())
        except Exception:
            pass
        return target

    @staticmethod
    def _combo_current_data(combo):
        current_data = getattr(combo, "currentData", None)
        if callable(current_data):
            try:
                data = current_data()
            except Exception:
                return None
            return data if isinstance(data, str) else None
        return None

    def _refresh_model_progress_model_selectors(self):
        """刷新主體/對手下拉（保留仍存在的原選）。"""
        for attr, kind in (
                ("model_progress_subject_widget", "subject"),
                ("model_progress_snapshot_widget", "snapshot")):
            widget = getattr(self, attr, None)
            if widget is not None and QComboBox is not None \
                    and isinstance(widget, QComboBox):
                self._fill_model_progress_combo(widget, kind)

    def _selected_model_progress_path(self, kind):
        """選中模型路徑：主體回路徑或 None（現役預設/無模型）；
        對手回路徑、""（不比快照）或 None（無下拉時預設最新
        備份）。白名單：路徑須仍在清單內，失效退預設。"""
        attr = ("model_progress_subject_widget"
                if kind == "subject"
                else "model_progress_snapshot_widget")
        widget = getattr(self, attr, None)
        if widget is None:
            return None
        if QComboBox is None or not isinstance(widget, QComboBox):
            text = ""
            if hasattr(widget, "text"):
                try:
                    text = str(widget.text() or "").strip()
                except Exception:
                    text = ""
            if kind == "subject":
                return text or None
            return text or None
        data = self._combo_current_data(widget)
        if data is None:
            return None
        if data == "":
            return None if kind == "subject" else ""
        valid = {c["path"] for c in
                 load_model_progress_model_choices(self.base_dir)}
        if data not in valid:
            return None
        return data

    # -- 線AV254：沙盒參數保存/還原（QSettings）--------------
    @staticmethod
    def _ui_settings():
        if QSettings is None:
            return None
        try:
            return QSettings("sv_ai_v2", _settings_app_name())
        except Exception:
            return None

    def _load_sandbox_params(self) -> dict:
        """讀保存的沙盒參數；無保存/損壞逐欄退預設。"""
        st = self._ui_settings()
        if st is None:
            return dict(SANDBOX_PARAMS_DEFAULTS)
        try:
            raw = {key: st.value(
                SANDBOX_PARAMS_SETTINGS_PREFIX + key)
                for key in SANDBOX_PARAMS_DEFAULTS}
        except Exception:
            return dict(SANDBOX_PARAMS_DEFAULTS)
        return sanitize_sandbox_params(raw)

    def _current_sandbox_params(self) -> dict:
        def _text(widget):
            try:
                return str(widget.text())
            except Exception:
                return ""
        def _selector(widget, default):
            current_text = getattr(widget, "currentText", None)
            if callable(current_text):
                try:
                    if current_text():
                        return str(current_text())
                except Exception:
                    pass
            return _text(widget) or default
        return {
            "hours": _text(getattr(
                self, "sandbox_hours_edit", None)),
            "games_per_agent": _text(getattr(
                self, "sandbox_games_edit", None)),
            "agents_per_class": _text(getattr(
                self, "sandbox_agents_edit", None)),
            "workers": _selector(getattr(
                self, "sandbox_workers_widget", None), "自動"),
            "policy": _selector(getattr(
                self, "sandbox_policy_widget", None),
                "模型（預設）"),
            "sandbox_mode": _selector(getattr(
                self, "sandbox_mode_widget", None),
                "一般（主流+變體演化）"),
            "copies_per_deck": str(
                self._selected_copies_per_deck()
                if hasattr(self, "_selected_copies_per_deck")
                else SANDBOX_COPIES_PER_DECK_DEFAULT),
        }

    def _save_sandbox_params(self, params=None):
        """保存沙盒參數（驗證後寫入；失敗不擋 UI）。"""
        st = self._ui_settings()
        if st is None:
            return False
        clean = sanitize_sandbox_params(
            params if params is not None
            else self._current_sandbox_params())
        try:
            for key, value in clean.items():
                st.setValue(
                    SANDBOX_PARAMS_SETTINGS_PREFIX + key, value)
            st.sync()
            return True
        except Exception:
            return False

    def _confirm_backup_on_close(self):
        """關閉 UI 前確認是否備份目前選定模型（Step318）。

        回 True=可關閉（已備份或選不備份）、False=取消關閉
        （含備份失敗，留在 UI 讓使用者處理）。無模型/無
        對話框環境直接放行，不擋關閉。
        """
        if getattr(self, "_close_backup_confirmed", False):
            return True
        try:
            from model_registry import (
                backup_model_file, current_weights_path)
            src = None
            getter = getattr(
                self, "_selected_sandbox_weights", None)
            if getter is not None:
                src = getter()
            src = src or current_weights_path(self.base_dir)
            if not (src and os.path.isfile(src)
                    and os.path.getsize(src) > 0):
                return True
        except Exception:
            return True
        if QMessageBox is None:
            return True
        try:
            box = QMessageBox(self)
            box.setWindowTitle("關閉前備份模型")
            box.setText(
                "是否備份目前模型？\n"
                f"模型：{os.path.basename(src)}\n"
                "備份只在你確認時複製一份，不再自動累積。")
            backup_btn = box.addButton(
                "備份並關閉",
                QMessageBox.ButtonRole.AcceptRole)
            box.addButton(
                "不備份關閉",
                QMessageBox.ButtonRole.RejectRole)
            cancel_btn = box.addButton(
                "取消", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(cancel_btn)
            box.exec()
            clicked = box.clickedButton()
        except Exception:
            return True
        if clicked is cancel_btn:
            return False
        if clicked is backup_btn:
            try:
                dst = backup_model_file(
                    src, base_dir=self.base_dir)
            except Exception:
                dst = None
            if not dst:
                try:
                    QMessageBox.warning(
                        self, "備份失敗",
                        "模型備份失敗，已取消關閉。")
                except Exception:
                    pass
                return False
        self._close_backup_confirmed = True
        return True

    def closeEvent(self, event=None):
        # 提早停止診斷（2026-12-17）：沙盒是 daemon
        # thread，關 UI 即被殺且無停止 log；執行中關閉
        # 先明示確認，避免誤以為睡眠運行會續跑。
        try:
            _sb_running = self._sandbox_running()
        except Exception:
            _sb_running = False
        if _sb_running:
            try:
                _ans = QMessageBox.question(
                    self, "沙盒執行中",
                    "天梯沙盒正在運行，關閉視窗將立即停止"
                    "沙盒（進度已保存，可重新啟動續跑）。"
                    "確定要關閉嗎？")
                if _ans != QMessageBox.StandardButton.Yes:
                    if event is not None:
                        event.ignore()
                    return
            except Exception:
                pass
        # Step318：關閉前先確認是否備份；取消則不關閉。
        if not self._confirm_backup_on_close():
            if event is not None:
                try:
                    event.ignore()
                except Exception:
                    pass
            return
        # 線AV254：關閉時保存沙盒參數，下次開啟還原
        # （啟動/重設時亦保存，異常關閉不遺失已用設定）。
        try:
            self._save_sandbox_params()
        except Exception:
            pass
        try:
            super().closeEvent(event)
        except Exception:
            pass

    @staticmethod
    def _set_progress(bar, running):
        if bar is None:
            return
        if running:
            bar.show()
        else:
            bar.hide()

    def _active_deck_name(self):
        mgr = self._deck_manager
        name = getattr(mgr, "active_deck_name", None) if mgr else None
        return name or None

    def _active_deck_info(self):
        """(名稱, 張數|None)：manager 未載入時 (None, None)，
        流程指示以未匯入顯示（不臆測磁碟上牌組）。"""
        mgr = self._deck_manager
        if mgr is None:
            return None, None
        ids = getattr(mgr, "active_deck_ids", None)
        count = len(ids) if ids is not None else None
        return self._active_deck_name(), count

    # -- Step50 自動更新 ---------------------------------------------
    def check_updates_async(self):
        """背景檢查更新（git fetch 比對），結果經 queue 回 UI 執行緒。"""
        if self._update_checker is None:
            self.update_label.setText("更新狀態：自動更新模組不可用")
            self.update_btn.setEnabled(False)
            return None
        if self._update_thread is not None and self._update_thread.is_alive():
            return self._update_thread
        self.update_label.setText("更新狀態：檢查中…")
        self.update_btn.setEnabled(False)
        def _work():
            try:
                result = self._update_checker(base_dir=self.base_dir)
            except Exception as exc:
                result = {"ok": False, "status": "error",
                          "message": f"檢查更新失敗：{exc}"}
            self._msg_queue.put(("update_check_done", result))
        self._update_thread = threading.Thread(target=_work, daemon=True)
        self._update_thread.start()
        return self._update_thread

    def _on_update_clicked(self):
        """有新版 -> 一鍵更新；否則重新檢查。"""
        if not self._update_available:
            self.check_updates_async()
            return
        if self._update_performer is None:
            self.update_label.setText("更新狀態：自動更新模組不可用")
            return
        if self._update_thread is not None and self._update_thread.is_alive():
            return
        self.update_label.setText("更新狀態：更新中（git pull）…")
        self.update_btn.setEnabled(False)
        def _work():
            try:
                result = self._update_performer(base_dir=self.base_dir)
            except Exception as exc:
                result = {"ok": False, "updated": False,
                          "restart_required": False, "status": "error",
                          "message": f"更新失敗：{exc}"}
            self._msg_queue.put(("update_done", result))
        self._update_thread = threading.Thread(target=_work, daemon=True)
        self._update_thread.start()

    def _apply_update_check(self, result):
        result = result or {}
        self._update_available = result.get("status") == "update_available"
        if _auto_update is not None:
            text = _auto_update.format_update_status(result)
        else:
            text = f"更新狀態：{result.get('message') or '未知'}"
        self.update_label.setText(text)
        self.update_btn.setText("一鍵更新" if self._update_available
                                else "檢查更新")
        if self._update_available:
            self._primary(self.update_btn)
        else:
            self.update_btn.setObjectName("")
        self.update_btn.setEnabled(True)
        return result

    def _apply_update_done(self, result):
        result = result or {}
        self.update_label.setText(
            f"更新狀態：{result.get('message') or '更新結束'}")
        if result.get("restart_required"):
            self._update_available = False
            self.update_btn.setText("請關閉後重新開啟")
            self.update_btn.setEnabled(False)
        else:
            self._update_available = result.get("status") == "update_available"
            self.update_btn.setText("一鍵更新" if self._update_available
                                    else "檢查更新")
            self.update_btn.setEnabled(True)
        return result

    def refresh_workflow(self):
        """更新頂部流程指示 + 針對性訓練/變體演進分頁的母體提示。"""
        name, count = self._active_deck_info()
        state = workflow_state(name, count)
        if getattr(self, "workflow_label", None) is not None:
            self.workflow_label.setText(state["text"])
        if state["has_active_deck"]:
            parent_text = (f"母體牌組：{name}"
                           f"（{count if count is not None else 40} 張）"
                           "，將以此牌組演進變體")
            targeted_text = (f"使用中牌組：{name}，針對性訓練以它"
                             "為主方，對手輪替全部主流+變體")
        else:
            parent_text = ("尚無使用中牌組：請先在「1 匯入牌組」"
                           "以分享連結/QR 匯入，再回來演進")
            targeted_text = ("尚無使用中牌組：請先在「1 匯入牌組」"
                             "匯入，針對性訓練需要使用中牌組為主方")
        parent_label = getattr(self, "evolution_parent_label", None)
        if parent_label is not None:
            parent_label.setText(parent_text)
        targeted_label = getattr(self, "targeted_active_label", None)
        if targeted_label is not None:
            targeted_label.setText(targeted_text)
        return state

    def refresh_summary(self):
        try:
            db = list_training_database(self.base_dir)
            summary = db["summary"]
        except Exception:
            summary = None
        self.summary_label.setText(format_status_summary(
            training_status(self.base_dir), summary,
            self._active_deck_name()))
        self.refresh_workflow()

    # -- 1 匯入牌組 -----------------------------------------------------
    def _build_import_tab(self):
        tab = QWidget()
        layout = self._tab_layout()
        layout.addWidget(self._section_label("匯入使用中牌組"))
        hint = QLabel("步驟 1：以官方牌組介面匯入使用中牌組"
                      "（分享連結 / QR code），"
                      "之後依序做針對性訓練與變體演進。"
                      "已匯入過的牌組可直接從下方資料庫選取，"
                      "不用反覆匯入；名稱留空會自動以職業_日期命名。")
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)
        # Step57 資料庫已有牌組選取：選取即顯示內容
        saved_hint = QLabel("資料庫已有牌組（選取後自動顯示內容）：")
        saved_hint.setObjectName("hintLabel")
        layout.addWidget(saved_hint)
        saved_row = QHBoxLayout()
        self.saved_deck_selector = self._saved_deck_selector_widget()
        saved_row.addWidget(self.saved_deck_selector)
        self.saved_deck_activate_btn = QPushButton("設為使用中")
        self.saved_deck_activate_btn.clicked.connect(
            self._on_activate_saved_deck)
        saved_row.addWidget(self._primary(self.saved_deck_activate_btn))
        self.saved_deck_refresh_btn = QPushButton("重新整理清單")
        self.saved_deck_refresh_btn.clicked.connect(
            self.refresh_saved_decks)
        saved_row.addWidget(self.saved_deck_refresh_btn)
        self.dedupe_decks_btn = QPushButton("清除重複牌組")
        self.dedupe_decks_btn.clicked.connect(self._on_dedupe_decks)
        saved_row.addWidget(self.dedupe_decks_btn)
        layout.addLayout(saved_row)
        self.import_name_edit = QLineEdit()
        self.import_name_edit.setPlaceholderText(
            "牌組名稱（可留空，自動以職業_日期命名）")
        layout.addWidget(self.import_name_edit)
        share_row = QHBoxLayout()
        self.share_link_edit = QLineEdit()
        self.share_link_edit.setPlaceholderText(
            "牌組連結 https://shadowverse-wb.com/cht/deck/detail/?hash=...（share 連結亦可）")
        share_row.addWidget(self.share_link_edit)
        self.share_link_btn = QPushButton("以分享連結匯入")
        self.share_link_btn.clicked.connect(self._on_import_share_link)
        share_row.addWidget(self._primary(self.share_link_btn))
        layout.addLayout(share_row)
        qr_row = QHBoxLayout()
        self.qr_image_btn = QPushButton("選 QR 圖片匯入")
        self.qr_image_btn.clicked.connect(self._on_import_qr_image)
        qr_row.addWidget(self._primary(self.qr_image_btn))
        self.qr_path_label = QLabel("尚未選擇 QR 圖片")
        self.qr_path_label.setObjectName("hintLabel")
        qr_row.addWidget(self.qr_path_label)
        layout.addLayout(qr_row)
        self.import_result_box = self._result_box("匯入結果將顯示在這裡（成功張數 / 未知卡名 / 警告）")
        layout.addWidget(self.import_result_box)
        tab.setLayout(layout)
        return tab

    # -- Step57 資料庫已有牌組選取 -----------------------------------
    def _saved_deck_selector_widget(self):
        """牌組選取元件：QComboBox 下拉；缺席退回 QLineEdit 輸入名稱。"""
        if QComboBox is not None:
            combo = QComboBox()
            try:
                combo.currentIndexChanged.connect(
                    self._on_saved_deck_selected)
            except Exception:
                pass  # stub/舊環境無此訊號時靠按鈕操作
            return combo
        edit = QLineEdit()
        edit.setPlaceholderText("輸入資料庫已有牌組名稱後按設為使用中")
        return edit

    def _cards_or_none(self, load=False):
        mgr = self._manager_or_none() if load else self._deck_manager
        return getattr(getattr(mgr, "db", None), "cards", None)

    def refresh_saved_decks(self):
        """重新整理資料庫已有牌組清單（不自動顯示/不刪檔）。"""
        try:
            entries = list_selectable_decks(
                self.base_dir, cards=self._cards_or_none())
        except Exception:
            entries = []
        self._selectable_decks = entries
        selector = getattr(self, "saved_deck_selector", None)
        if selector is not None and QComboBox is not None:
            self._populating_saved_decks = True
            try:
                selector.clear()
                if not entries:
                    selector.addItem("（資料庫尚無牌組，請先匯入）", -1)
                for index, entry in enumerate(entries):
                    label = (
                        f"{entry['name']}（"
                        f"{SOURCE_LABELS.get(entry['source'], entry['source'])}"
                        f"・{entry.get('class_name_zh') or '職業未知'}"
                        f"・{entry['count'] if entry['count'] is not None else '?'} 張"
                        + ("・重複" if entry.get("duplicate_of") else "")
                        + "）")
                    try:
                        selector.addItem(label, index)
                    except Exception:
                        selector.addItem(label)
            except Exception:
                pass
            finally:
                self._populating_saved_decks = False
        return entries

    def _selected_saved_deck(self):
        selector = getattr(self, "saved_deck_selector", None)
        entries = getattr(self, "_selectable_decks", []) or []
        if selector is not None and QComboBox is not None:
            index = None
            current_data = getattr(selector, "currentData", None)
            if callable(current_data):
                try:
                    index = current_data()
                except Exception:
                    index = None
            if not isinstance(index, int) or isinstance(index, bool):
                current_index = getattr(selector, "currentIndex", None)
                if callable(current_index):
                    try:
                        index = current_index()
                    except Exception:
                        index = None
            if isinstance(index, int) and 0 <= index < len(entries):
                return entries[index]
            return None
        name = selector.text().strip() if selector is not None else ""
        for entry in entries:
            if entry.get("name") == name:
                return entry
        return None

    def _on_saved_deck_selected(self, *_args):
        """選取後自動顯示牌組內容（填充清單時不觸發）。"""
        if getattr(self, "_populating_saved_decks", False):
            return
        entry = self._selected_saved_deck()
        if entry is None:
            return
        self.import_result_box.setPlainText(format_saved_deck_content(
            entry, cards=self._cards_or_none(load=True)))

    def _on_activate_saved_deck(self):
        entry = self._selected_saved_deck()
        if entry is None:
            self.import_result_box.setPlainText(
                "請先從資料庫清單選取一副牌組（尚無牌組時請先匯入）")
            return
        result = select_saved_deck(
            entry, manager=self._manager_or_none(),
            base_dir=self.base_dir)
        if result.get("ok"):
            text = (f"已設為使用中牌組：{result['name']}，"
                    f"{result['count']} 張（資料庫選取，免重新匯入）")
            if result.get("deck_content_text"):
                text += "\n" + result["deck_content_text"]
            self.import_result_box.setPlainText(text)
            self.refresh_database()
            self.refresh_summary()
        else:
            self.import_result_box.setPlainText(
                f"設為使用中未成功：{result.get('error') or '原因未明'}")
        return result

    def _on_dedupe_decks(self):
        result = deduplicate_saved_decks(
            base_dir=self.base_dir, manager=self._deck_manager)
        self.import_result_box.setPlainText(result["message"])
        self.refresh_database()
        self.refresh_summary()
        return result

    def _auto_dedupe_after_import(self):
        """匯入成功後自動清除同目錄完全相同的重複牌組。"""
        try:
            result = deduplicate_saved_decks(
                    base_dir=self.base_dir, manager=self._deck_manager)
        except Exception:
            return None
        if result.get("removed"):
            self.import_result_box.append(result["message"])
        return result

    # -- Step46/56 分享連結/QR（背景執行緒，抓頁不卡 UI）----------
    def _manager_or_none(self):
        try:
            return self._manager()
        except Exception:
            return None  # 連結解析不需 manager；掃描失敗會明示

    def _set_deck_import_buttons_enabled(self, enabled):
        for btn in (getattr(self, "share_link_btn", None),
                    getattr(self, "qr_image_btn", None)):
            if btn is not None:
                btn.setEnabled(enabled)

    def _start_deck_import(self, work, label):
        if (self._deck_import_thread is not None
                and self._deck_import_thread.is_alive()):
            self.import_result_box.setPlainText(
                "匯入處理中，請等目前這次完成")
            return
        self.import_result_box.setPlainText(f"{label}處理中（背景執行）…")
        self._set_deck_import_buttons_enabled(False)

        def run():
            try:
                result = work()
            except Exception as e:  # 後端應自行回 dict，此為最後防線
                result = {"ok": False, "error": f"匯入失敗：{e}"}
            self._msg_queue.put(("deck_import_done", result))

        self._deck_import_thread = threading.Thread(
            target=run, daemon=True, name="deck-import")
        self._deck_import_thread.start()

    def _on_import_share_link(self):
        link = self.share_link_edit.text().strip()
        name = self.import_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_deck_import(
            lambda: import_share_link(link, manager=manager, name=name),
            "分享連結匯入")

    def _on_import_qr_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 QR 圖片", self.base_dir,
            "圖片檔 (*.png *.jpg *.jpeg *.bmp *.webp);;所有檔案 (*)")
        if not path:
            return
        self.qr_path_label.setText(path)
        name = self.import_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_deck_import(
            lambda: import_qr_image_file(path, manager=manager, name=name),
            "QR 圖片匯入")

    # -- 2 針對性訓練 ---------------------------------------------------
    def _build_training_tab(self):
        tab = QWidget()
        layout = self._tab_layout()
        layout.addWidget(self._section_label("針對性訓練"))
        self.targeted_active_label = QLabel("")
        self.targeted_active_label.setObjectName("hintLabel")
        layout.addWidget(self.targeted_active_label)
        hint = QLabel("訓練池：以分享連結 / QR code "
                      "加入 data/training_decks/（不設為使用中）。")
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)
        self.training_name_edit = QLineEdit()
        self.training_name_edit.setPlaceholderText("訓練牌組名稱（可留空，自動以職業_日期命名）")
        layout.addWidget(self.training_name_edit)
        share_row = QHBoxLayout()
        self.training_share_link_edit = QLineEdit()
        self.training_share_link_edit.setPlaceholderText(
            "牌組連結 https://shadowverse-wb.com/cht/deck/detail/?hash=...（share 連結亦可）")
        share_row.addWidget(self.training_share_link_edit)
        self.training_share_link_btn = QPushButton("以分享連結加入訓練池")
        self.training_share_link_btn.clicked.connect(
            self._on_add_training_share_link)
        share_row.addWidget(self._primary(self.training_share_link_btn))
        layout.addLayout(share_row)
        qr_row = QHBoxLayout()
        self.training_qr_btn = QPushButton("選 QR 圖片加入訓練池")
        self.training_qr_btn.clicked.connect(self._on_add_training_qr)
        qr_row.addWidget(self._primary(self.training_qr_btn))
        self.training_qr_path_label = QLabel("尚未選擇 QR 圖片")
        self.training_qr_path_label.setObjectName("hintLabel")
        qr_row.addWidget(self.training_qr_path_label)
        layout.addLayout(qr_row)
        targeted_hint = QLabel(
            "步驟 2 針對性訓練：使用中牌組為主方，對手輪替全部"
            "主流+變體，顯示進度、各對手勝率（訓練前/後）與"
            "整體精準度變化；平行 worker 數「自動」為自動偵測。"
            + TARGETED_MECHANISM_HINT)
        targeted_hint.setObjectName("hintLabel")
        layout.addWidget(targeted_hint)
        targeted_row = QHBoxLayout()
        episodes_label = QLabel("episodes")
        episodes_label.setObjectName("hintLabel")
        targeted_row.addWidget(episodes_label)
        self.targeted_episodes_edit = QLineEdit()
        self.targeted_episodes_edit.setText("200")
        self.targeted_episodes_edit.setPlaceholderText(
            "針對性訓練 episodes（預設 200）")
        targeted_row.addWidget(self.targeted_episodes_edit)
        workers_label = QLabel("平行 worker 數")
        workers_label.setObjectName("hintLabel")
        targeted_row.addWidget(workers_label)
        self.targeted_workers_widget = self._workers_selector()
        targeted_row.addWidget(self.targeted_workers_widget)
        self.targeted_btn = QPushButton("啟動針對性訓練")
        self.targeted_btn.clicked.connect(self._on_start_targeted)
        targeted_row.addWidget(self._primary(self.targeted_btn))
        self.targeted_stop_btn = QPushButton("停止針對性訓練")
        self.targeted_stop_btn.clicked.connect(self._on_stop_targeted)
        self.targeted_stop_btn.setEnabled(False)
        targeted_row.addWidget(self.targeted_stop_btn)
        layout.addLayout(targeted_row)
        overnight_hint = QLabel(
            "睡眠持續訓練：整夜自動循環「針對性訓練 -> 變體"
            "演進 -> 天梯 CR 更新」，每輪存 checkpoint，中斷"
            "可續跑。啟動前請把 Windows 電源改為「永不睡眠」"
            "（設定 > 系統 > 電源）。")
        overnight_hint.setObjectName("hintLabel")
        layout.addWidget(overnight_hint)
        overnight_row = QHBoxLayout()
        hours_label = QLabel("時長(小時)")
        hours_label.setObjectName("hintLabel")
        overnight_row.addWidget(hours_label)
        self.overnight_hours_edit = QLineEdit()
        self.overnight_hours_edit.setText("8")
        self.overnight_hours_edit.setPlaceholderText(
            "睡眠訓練時長（預設 8 小時）")
        overnight_row.addWidget(self.overnight_hours_edit)
        self.overnight_btn = QPushButton("啟動睡眠持續訓練")
        self.overnight_btn.clicked.connect(
            self._on_start_overnight)
        overnight_row.addWidget(self._primary(self.overnight_btn))
        self.overnight_stop_btn = QPushButton("停止睡眠訓練")
        self.overnight_stop_btn.clicked.connect(
            self._on_stop_overnight)
        self.overnight_stop_btn.setEnabled(False)
        overnight_row.addWidget(self.overnight_stop_btn)
        layout.addLayout(overnight_row)
        self.training_eval_btn = QPushButton(
            "與主流對弈評估（使用中牌組優先）")
        self.training_eval_btn.clicked.connect(self._on_evaluate)
        layout.addWidget(self._primary(self.training_eval_btn))
        eval_hint = QLabel(
            "評估對象：使用中牌組優先；尚無使用中牌組時，改評"
            "本 session 最後一次加入訓練池的牌組。")
        eval_hint.setObjectName("hintLabel")
        layout.addWidget(eval_hint)
        self.training_progress = self._progress_bar()
        if self.training_progress is not None:
            layout.addWidget(self.training_progress)
        self.training_result_box = self._result_box(
            "加入訓練池與對弈評估結果將顯示在這裡")
        layout.addWidget(self.training_result_box)
        # Step114：訓練流程一鍵入口（P0-1/2/3/6/7）
        layout.addWidget(self._section_label("訓練流程一鍵入口"))
        setup_hint = QLabel(
            "重訓全流程（setup_all）：依序執行 git 更新 → 爬蟲 → "
            "重編譯 → build-meta → bench → 重置模型＋訓練 1000 局 "
            "→ 校準。從零重訓，舊權重會備份保留，約 15–40 分鐘，"
            "執行中不要關閉 UI。")
        setup_hint.setObjectName("hintLabel")
        layout.addWidget(setup_hint)
        self.setup_all_btn = QPushButton("重訓全流程（setup_all）")
        self.setup_all_btn.clicked.connect(self._on_run_setup_all)
        layout.addWidget(self._primary(self.setup_all_btn))
        refresh_row = QHBoxLayout()
        self.crawl_btn = QPushButton("爬蟲 crawl")
        self.crawl_btn.clicked.connect(
            lambda checked=False: self._on_run_data_refresh("crawl"))
        refresh_row.addWidget(self.crawl_btn)
        self.compile_btn = QPushButton("重編譯 compile")
        self.compile_btn.clicked.connect(
            lambda checked=False: self._on_run_data_refresh("compile"))
        refresh_row.addWidget(self.compile_btn)
        self.build_meta_btn = QPushButton("更新主流 build-meta")
        self.build_meta_btn.clicked.connect(
            lambda checked=False: self._on_run_data_refresh("build-meta"))
        refresh_row.addWidget(self.build_meta_btn)
        layout.addLayout(refresh_row)
        calibrate_row = QHBoxLayout()
        calibrate_label = QLabel("校準局數")
        calibrate_label.setObjectName("hintLabel")
        calibrate_row.addWidget(calibrate_label)
        self.calibrate_games_edit = QLineEdit()
        self.calibrate_games_edit.setText(
            str(CALIBRATE_DEFAULT_GAMES))
        self.calibrate_games_edit.setPlaceholderText(
            f"校準局數（預設 {CALIBRATE_DEFAULT_GAMES}）")
        calibrate_row.addWidget(self.calibrate_games_edit)
        self.calibrate_btn = QPushButton("執行校準（calibrate）")
        self.calibrate_btn.clicked.connect(self._on_run_calibrate)
        calibrate_row.addWidget(self._primary(self.calibrate_btn))
        layout.addLayout(calibrate_row)
        general_hint = QLabel(
            "一般訓練：非針對性訓練（train_offline_v2，resume 續訓，"
            "episodes 預設 500；與上方「針對性訓練」不同，不綁使用中"
            "牌組）。訓練後權重更新、校準失效，請重跑校準。")
        general_hint.setObjectName("hintLabel")
        layout.addWidget(general_hint)
        general_row = QHBoxLayout()
        general_label = QLabel("episodes")
        general_label.setObjectName("hintLabel")
        general_row.addWidget(general_label)
        self.general_episodes_edit = QLineEdit()
        self.general_episodes_edit.setText(
            str(GENERAL_TRAIN_DEFAULT_EPISODES))
        self.general_episodes_edit.setPlaceholderText(
            f"一般訓練 episodes（預設 "
            f"{GENERAL_TRAIN_DEFAULT_EPISODES}）")
        general_row.addWidget(self.general_episodes_edit)
        self.general_train_btn = QPushButton("啟動一般訓練（非針對性）")
        self.general_train_btn.clicked.connect(
            self._on_start_general_training)
        general_row.addWidget(self._primary(self.general_train_btn))
        layout.addLayout(general_row)
        reset_hint = QLabel(
            "重置模型（權重）：備份舊權重／checkpoint／校準檔後清空"
            "現役位置，下次訓練從零開始；沙盒／天梯 CR 也重置為 "
            "1500。與「重置沙盒」不同：沙盒重置只重置天梯狀態，"
            "不動模型權重。")
        reset_hint.setObjectName("hintLabel")
        layout.addWidget(reset_hint)
        self.reset_model_btn = QPushButton("重置模型（權重）")
        self.reset_model_btn.clicked.connect(self._on_reset_model)
        layout.addWidget(self.reset_model_btn)
        tab.setLayout(layout)
        return tab

    def _set_training_import_buttons_enabled(self, enabled):
        for btn in (getattr(self, "training_share_link_btn", None),
                    getattr(self, "training_qr_btn", None)):
            if btn is not None:
                btn.setEnabled(enabled)

    def _start_training_import(self, work, label):
        if (getattr(self, "_training_import_thread", None) is not None
                and self._training_import_thread.is_alive()):
            self.training_result_box.setPlainText(
                "加入訓練池處理中，請等目前這次完成")
            return
        self.training_result_box.setPlainText(
            f"{label}處理中（背景執行）…")
        self._set_training_import_buttons_enabled(False)
        self._set_progress(getattr(self, "training_progress", None), True)

        def run():
            try:
                result = work()
            except Exception as e:
                result = {"ok": False, "error": f"加入失敗：{e}"}
            self._msg_queue.put(("training_import_done", result))

        self._training_import_thread = threading.Thread(
            target=run, daemon=True, name="training-deck-import")
        self._training_import_thread.start()

    def _on_add_training_share_link(self):
        content = self.training_share_link_edit.text().strip()
        name = self.training_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_training_import(
            lambda: add_training_deck_from_official(
                content, name=name, base_dir=self.base_dir,
                manager=manager),
            "分享連結加入訓練池")

    def _on_add_training_qr(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 QR 圖片", self.base_dir,
            "圖片檔 (*.png *.jpg *.jpeg *.bmp *.webp);;所有檔案 (*)")
        if not path:
            return
        self.training_qr_path_label.setText(path)
        name = self.training_name_edit.text().strip() or None
        manager = self._manager_or_none()
        self._start_training_import(
            lambda: add_training_deck_from_qr(
                path, name=name, base_dir=self.base_dir,
                manager=manager),
            "QR 圖片加入訓練池")

    def _on_evaluate(self):
        # Step114 P0-10：評估對象改為使用中牌組優先（後端
        # evaluate_deck_vs_meta 接受 deck_ids，可直接評估
        # manager 的使用中牌組）；尚無使用中牌組時才退回本
        # session 最後一次加入訓練池的牌組（舊行為保留）。
        deck = self._last_training_deck or {}
        active_name, active_ids = None, []
        mgr = self._deck_manager
        if mgr is not None:
            try:
                active_name, active_ids = _active_deck_from_manager(mgr)
            except Exception:
                active_name, active_ids = None, []
        use_active = len(active_ids or []) == 40
        if not deck and not use_active:
            self.training_result_box.setPlainText(
                "尚無可評估的牌組：請先在「1 匯入牌組」匯入使用中牌組，"
                "或以分享連結/QR 加入訓練池，再進行評估")
            return
        self.training_result_box.setPlainText("評估進行中（背景執行）…")
        self.training_eval_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None), True)

        def work():
            mgr = self._deck_manager
            log_cb = lambda msg: self._msg_queue.put(
                ("eval_log", str(msg)))
            if use_active:
                outcome = evaluate_deck_vs_meta(
                    deck_ids=list(active_ids),
                    name=active_name,
                    base_dir=self.base_dir,
                    db=getattr(mgr, "db", None),
                    log_callback=log_cb)
            else:
                outcome = evaluate_deck_vs_meta(
                    deck_path=deck.get("path"),
                    deck_text=deck.get("text"),
                    name=deck.get("name")
                         or self.training_name_edit.text().strip()
                         or None,
                    base_dir=self.base_dir,
                    db=getattr(mgr, "db", None),
                    log_callback=log_cb)
            self._msg_queue.put(("eval_done", outcome))

        self._evaluate_thread = threading.Thread(
            target=work, daemon=True, name="evaluate-deck")
        self._evaluate_thread.start()


    def _on_start_targeted(self):
        if (getattr(self, "_targeted_thread", None) is not None
                and self._targeted_thread.is_alive()):
            self.training_result_box.setPlainText(
                "針對性訓練進行中，請等目前這次完成")
            return
        try:
            episodes = max(1, int(
                self.targeted_episodes_edit.text().strip() or "200"))
            workers = self._selected_workers()
        except ValueError:
            self.training_result_box.setPlainText(
                "episodes 須為正整數，worker 數須為自動/1/2/4/8")
            return
        self._targeted_stop = False
        self.training_result_box.setPlainText(
            f"針對性訓練進行中（{episodes} episodes，"
            f"worker 數 {format_workers(workers)}；"
            "訓練前評估 -> 訓練 -> 訓練後評估）…")
        self.targeted_btn.setEnabled(False)
        self.targeted_stop_btn.setEnabled(True)
        self._set_progress(getattr(self, "training_progress", None), True)

        def work():
            try:
                manager = self._manager()
            except Exception:
                manager = None
            outcome = start_targeted_training(
                manager=manager, episodes=episodes, workers=workers,
                base_dir=self.base_dir,
                log_callback=lambda msg: self._msg_queue.put(
                    ("targeted_log", str(msg))),
                progress_callback=lambda info: self._msg_queue.put(
                    ("targeted_progress", info)),
                should_stop=lambda: self._targeted_stop)
            self._msg_queue.put(("targeted_done", outcome))

        self._targeted_thread = threading.Thread(
            target=work, daemon=True, name="targeted-training")
        self._targeted_thread.start()

    def _on_stop_targeted(self):
        self._targeted_stop = True
        self.training_result_box.append(
            "已要求停止：將在目前 episode／對手邊界停止"
            "（訓練後評估不執行）…")
        self.targeted_stop_btn.setEnabled(False)

    def _on_start_overnight(self):
        if (getattr(self, "_overnight_thread", None) is not None
                and self._overnight_thread.is_alive()):
            self.training_result_box.setPlainText(
                "睡眠持續訓練進行中，請等它完成或按停止")
            return
        try:
            hours = float(
                self.overnight_hours_edit.text().strip() or "8")
            episodes = max(1, int(
                self.targeted_episodes_edit.text().strip() or "200"))
            workers = self._selected_workers()
            if hours <= 0:
                raise ValueError
        except ValueError:
            self.training_result_box.setPlainText(
                "時長須為正數（小時），episodes 須為正整數")
            return
        self._overnight_stop = False
        self.training_result_box.setPlainText(
            f"睡眠持續訓練啟動（上限 {hours} 小時，每輪 "
            f"{episodes} episodes 針對性訓練 + 變體演進 + "
            "天梯 CR；每輪存 checkpoint）。請確認 Windows "
            "電源已設為永不睡眠，醒來後看下方結果。")
        self.overnight_btn.setEnabled(False)
        self.overnight_stop_btn.setEnabled(True)
        self._set_progress(getattr(self, "training_progress", None), True)

        def work():
            try:
                manager = self._manager()
            except Exception:
                manager = None
            outcome = start_overnight_training(
                manager=manager, hours=hours,
                episodes_per_round=episodes, workers=workers,
                base_dir=self.base_dir,
                log_callback=lambda msg: self._msg_queue.put(
                    ("overnight_log", str(msg))),
                should_stop=lambda: self._overnight_stop)
            self._msg_queue.put(("overnight_done", outcome))

        self._overnight_thread = threading.Thread(
            target=work, daemon=True, name="overnight-training")
        self._overnight_thread.start()

    def _on_stop_overnight(self):
        self._overnight_stop = True
        self.training_result_box.append(
            "已要求停止：將在目前輪次結束後停止"
            "（不中斷訓練存檔）…")
        self.overnight_stop_btn.setEnabled(False)

    # -- 4 訓練資料庫 -----------------------------------------------
    def _build_database_tab(self):
        tab = QWidget()
        layout = self._tab_layout()
        layout.addWidget(self._section_label("訓練資料庫"))
        self.database_summary_label = QLabel("")
        layout.addWidget(self.database_summary_label)
        self.database_table = QTableWidget()
        self.database_table.setColumnCount(5)
        self.database_table.setHorizontalHeaderLabels(
            ["類別", "名稱", "構築/原型", "張數", "路徑"])
        self.database_table.setSortingEnabled(True)
        try:
            self.database_table.setAlternatingRowColors(True)
            self.database_table.setSelectionBehavior(
                self.database_table.SelectionBehavior.SelectRows)
        except Exception:
            pass
        try:  # Step45 列高加大（獨立 try，stub 缺元件不影響其他設定）
            self.database_table.verticalHeader().setDefaultSectionSize(
                TABLE_ROW_HEIGHT)
        except Exception:
            pass
        for col, width in enumerate(TABLE_COLUMN_WIDTHS):
            try:
                self.database_table.setColumnWidth(col, width)
            except Exception:
                pass
        if QHeaderView is not None:
            try:
                header = self.database_table.horizontalHeader()
                header.setStretchLastSection(True)
                header.setSectionResizeMode(
                    1, QHeaderView.ResizeMode.Stretch)
            except Exception:
                pass
        layout.addWidget(self.database_table)
        # Step57 選取列自動顯示內容 + 設為使用中
        try:
            self.database_table.itemSelectionChanged.connect(
                self._on_database_selected)
        except Exception:
            pass
        try:
            self.database_table.cellClicked.connect(
                lambda row, _col: self._on_database_selected(row))
        except Exception:
            pass
        self.database_content_box = self._result_box(
            "選取上方任一牌組，這裡會自動顯示牌組內容")
        layout.addWidget(self.database_content_box)
        db_row = QHBoxLayout()
        self.database_activate_btn = QPushButton("將選取牌組設為使用中")
        self.database_activate_btn.clicked.connect(
            self._on_activate_database_deck)
        db_row.addWidget(self._primary(self.database_activate_btn))
        self.database_refresh_btn = QPushButton("重新整理")
        self.database_refresh_btn.clicked.connect(self.refresh_database)
        db_row.addWidget(self.database_refresh_btn)
        layout.addLayout(db_row)
        tab.setLayout(layout)
        return tab

    def refresh_database(self):
        db = list_training_database(self.base_dir)
        s = db["summary"]
        self.database_summary_label.setText(
            f"主流 {s['meta_count']} 套、變體 {s['variant_count']} 份、"
            f"使用者牌組 {s['user_count']} 套、"
            f"訓練牌組 {s['training_count']} 套，共 {s['total']} 套")
        rows = []
        for e in db["meta"]:
            rows.append(("主流", e["name"],
                         f"{e['archetype']}（變體 {e['variant_count']} 份）",
                         e))
        for e in db["variants"]:
            rows.append(("變體", e["name"], e["archetype"] or "", e))
        for e in db["user_decks"]:
            rows.append(("使用者", e["name"], "", e))
        for e in db["training_decks"]:
            rows.append(("訓練池", e["name"], "", e))
        try:
            self.database_table.setSortingEnabled(False)
        except Exception:
            pass
        if not rows:
            rows = [("—", "尚無牌組資料（請先跑 build-meta / 匯入牌組）",
                     "", {"count": None, "error": "", "path": ""})]
        self._database_rows = [entry for _k, _n, _a, entry in rows]
        self.database_table.setRowCount(len(rows))
        for i, (kind, name, arch, entry) in enumerate(rows):
            count = (str(entry["count"]) if entry["count"] is not None
                     else f"讀取失敗：{entry['error']}")
            for j, value in enumerate(
                    (kind, name, arch, count, entry["path"])):
                self.database_table.setItem(
                    i, j, QTableWidgetItem(str(value)))
        try:
            self.database_table.setSortingEnabled(True)
        except Exception:
            pass
        self.refresh_saved_decks()
        return db

    def _selected_database_entry(self, row=None):
        rows = getattr(self, "_database_rows", []) or []
        # 表格可排序：優先以路徑欄文字對應 entry，避免排序後選錯牌
        if isinstance(row, int) and not isinstance(row, bool):
            try:
                item = self.database_table.item(row, 4)
                path = item.text() if item is not None else None
            except Exception:
                path = None
            if path:
                for candidate in rows:
                    if candidate.get("path") == path:
                        row = rows.index(candidate)
                        break
        if row is None:
            current_row = getattr(self.database_table, "currentRow", None)
            if callable(current_row):
                try:
                    row = current_row()
                except Exception:
                    row = None
        if isinstance(row, int) and 0 <= row < len(rows):
            entry = dict(rows[row])
            # 補 deck_ids/職業（表格 entry 只有基本欄位）
            if entry.get("path") and os.path.isfile(entry["path"]):
                full = _selectable_entry(
                    entry["path"], entry.get("source") or "user",
                    cards=self._cards_or_none())
                entry.update({k: full[k] for k in (
                    "deck_ids", "class_id", "class_name_zh",
                    "fingerprint", "duplicate_of") if k in full})
            return entry
        return None

    def _on_database_selected(self, row=None):
        """資料庫表格選取後自動顯示牌組內容。"""
        if not isinstance(row, int) or isinstance(row, bool):
            row = None
        entry = self._selected_database_entry(row)
        if entry is None or not entry.get("path"):
            return
        self.database_content_box.setPlainText(
            format_saved_deck_content(
                entry, cards=self._cards_or_none(load=True)))

    def _on_activate_database_deck(self):
        entry = self._selected_database_entry()
        if entry is None or not entry.get("path"):
            self.database_content_box.setPlainText(
                "請先選取上方一副牌組")
            return None
        result = select_saved_deck(
            entry, manager=self._manager_or_none(),
            base_dir=self.base_dir)
        if result.get("ok"):
            text = (f"已設為使用中牌組：{result['name']}，"
                    f"{result['count']} 張（資料庫選取，免重新匯入）")
            if result.get("deck_content_text"):
                text += "\n" + result["deck_content_text"]
            self.database_content_box.setPlainText(text)
            self.refresh_database()
            self.refresh_summary()
        else:
            self.database_content_box.setPlainText(
                f"設為使用中未成功：{result.get('error') or '原因未明'}")
        return result

    # -- 5 訓練進度與準確度 -----------------------------------------
    def _build_status_tab(self):
        tab = QWidget()
        layout = self._tab_layout()
        layout.addWidget(self._section_label("訓練進度與準確度"))
        self.status_box = self._result_box("尚無訓練狀態：請先跑 setup_all 訓練與 calibrate")
        layout.addWidget(self.status_box)
        self.winrate_label = QLabel("對局勝率：尚無紀錄")
        self.winrate_label.setObjectName("hintLabel")
        layout.addWidget(self.winrate_label)
        self.winrate_bar = None
        if QProgressBar is not None:
            self.winrate_bar = QProgressBar()
            self.winrate_bar.setRange(0, 100)
            self.winrate_bar.setValue(0)
            layout.addWidget(self.winrate_bar)
        self.status_refresh_btn = QPushButton("重新整理")
        self.status_refresh_btn.clicked.connect(self.refresh_status)
        layout.addWidget(self.status_refresh_btn)
        # 線KO255：模型訓練進度驗證（固定 seed 基準評估）
        layout.addWidget(self._section_label(
            "模型訓練進度驗證（固定基準評估）"))
        progress_hint = QLabel(
            "固定 seed、14 套主流牌組輪替（同配對交換先後手），"
            "被評估模型（預設現役，可選任一舊備份）分別對隨機、"
            "啟發式貪婪、對手快照模型（預設最新備份，可選任一"
            "舊模型或不比）各打所選局數；結果存入歷史並與上次"
            "比對，判讀進步/"
            "停滯/退步。沙盒 CR 對手一直變不可比，請以此基準為準。"
            "評估期間請勿同時跑沙盒/訓練（會搶 CPU/GPU 且模型"
            "可能中途更新）。每對手 200 局約需數分鐘，背景執行"
            "不卡 UI。")
        progress_hint.setObjectName("hintLabel")
        layout.addWidget(progress_hint)
        # 線KP255：被評估模型/對手快照模型下拉（現役+全部備份）
        subject_row = QHBoxLayout()
        subject_row.addWidget(QLabel("被評估模型"))
        self.model_progress_subject_widget = \
            self._model_progress_model_selector("subject")
        subject_row.addWidget(
            self.model_progress_subject_widget, 1)
        layout.addLayout(subject_row)
        snapshot_row = QHBoxLayout()
        snapshot_row.addWidget(QLabel("對手快照模型"))
        self.model_progress_snapshot_widget = \
            self._model_progress_model_selector("snapshot")
        snapshot_row.addWidget(
            self.model_progress_snapshot_widget, 1)
        self.model_progress_refresh_btn = QPushButton(
            "刷新模型清單")
        self.model_progress_refresh_btn.clicked.connect(
            self._refresh_model_progress_model_selectors)
        snapshot_row.addWidget(self.model_progress_refresh_btn)
        layout.addLayout(snapshot_row)
        progress_row = QHBoxLayout()
        progress_row.addWidget(QLabel("每對手局數"))
        self.model_progress_games_widget = \
            self._model_progress_games_selector()
        progress_row.addWidget(self.model_progress_games_widget)
        self.model_progress_btn = QPushButton("一鍵評估模型進度")
        self.model_progress_btn.clicked.connect(
            self._on_run_model_progress)
        progress_row.addWidget(self._primary(self.model_progress_btn))
        self.model_snapshot_btn = QPushButton(
            "凍結目前模型為基準快照")
        self.model_snapshot_btn.clicked.connect(
            self._on_freeze_model_snapshot)
        progress_row.addWidget(self.model_snapshot_btn)
        layout.addLayout(progress_row)
        self.model_progress_status_label = QLabel(
            "尚未評估：按「一鍵評估模型進度」建立首次基準")
        self.model_progress_status_label.setObjectName("hintLabel")
        layout.addWidget(self.model_progress_status_label)
        self.model_progress_table = QTableWidget()
        self.model_progress_table.setColumnCount(8)
        self.model_progress_table.setHorizontalHeaderLabels(
            ["對手", "勝-敗-和", "勝率", "95%CI", "和局率",
             "均回合", "先攻勝率", "後攻勝率"])
        try:
            self.model_progress_table.setSortingEnabled(False)
            self.model_progress_table.setAlternatingRowColors(True)
            self.model_progress_table.verticalHeader(
            ).setDefaultSectionSize(TABLE_ROW_HEIGHT)
            self.model_progress_table.setMinimumHeight(
                TABLE_ROW_HEIGHT * 4 + 40)
            self.model_progress_table.setWordWrap(True)
        except Exception:
            pass
        for col, width in enumerate(
                (230, 110, 90, 170, 90, 90, 110, 110)):
            try:
                self.model_progress_table.setColumnWidth(col, width)
            except Exception:
                pass
        layout.addWidget(self.model_progress_table)
        self.model_progress_box = self._result_box(
            "評估判讀（進步/停滯/退步、進度分、模型指紋、"
            "buffer 樣本）將顯示在這裡")
        try:
            self.model_progress_box.setMinimumHeight(200)
        except Exception:
            pass
        layout.addWidget(self.model_progress_box)
        self.model_progress_history_box = self._result_box(
            "尚無模型進度評估紀錄")
        try:
            self.model_progress_history_box.setMinimumHeight(160)
        except Exception:
            pass
        layout.addWidget(self.model_progress_history_box)
        # Step108B：訓練曲線（評估勝率趨勢 + 最近對局勝率）
        layout.addWidget(self._section_label("訓練曲線（勝率趨勢）"))
        self.training_curve_box = self._result_box(
            "尚無訓練曲線：跑訓練/評估後，勝率趨勢將顯示在這裡")
        layout.addWidget(self.training_curve_box)
        # Step108B：效能量測 bench 入口（合成狀態量測，
        # UI 執行不寫入 ismcts_config.json）
        layout.addWidget(self._section_label("效能量測（bench）"))
        bench_hint = QLabel(
            "量測 Alt+S 分析延遲（中位數/p95）與 stub 訓練速度"
            "（episodes/sec，不含 NN）：合成中盤狀態，背景執行"
            "約數十秒；結果僅供參考、不寫入設定，要套用 sims"
            "建議請按下方「套用建議 sims」（寫入 "
            "ismcts_config.json，live 下次啟動自動採用）。")
        bench_hint.setObjectName("hintLabel")
        layout.addWidget(bench_hint)
        self.bench_btn = QPushButton("執行效能量測（bench）")
        self.bench_btn.clicked.connect(self._on_run_bench)
        layout.addWidget(self._primary(self.bench_btn))
        self.bench_result_box = self._result_box(
            "尚未量測：按「執行效能量測」後，結果將顯示在這裡")
        layout.addWidget(self.bench_result_box)
        # Step114 P0-8：套用 bench 推薦 sims（確認後才寫入）
        self.bench_apply_btn = QPushButton("套用建議 sims")
        self.bench_apply_btn.clicked.connect(
            self._on_apply_bench_sims)
        layout.addWidget(self.bench_apply_btn)
        tab.setLayout(layout)
        return tab

    def refresh_status(self):
        status = training_status(self.base_dir)
        self.status_box.setPlainText(format_training_status(status))
        winrate = (status.get("match_log") or {}).get("winrate")
        if winrate is None:
            self.winrate_label.setText("對局勝率：尚無已判定對局紀錄")
            if self.winrate_bar is not None:
                self.winrate_bar.setValue(0)
        else:
            self.winrate_label.setText(
                f"對局勝率：{winrate * 100:.1f}%")
            if self.winrate_bar is not None:
                self.winrate_bar.setValue(round(winrate * 100))
        # Step108B：訓練曲線與狀態同步刷新
        curve_box = getattr(self, "training_curve_box", None)
        if curve_box is not None:
            curve_box.setPlainText(format_training_curve(
                load_training_curve(self.base_dir)))
        # 線KP255：模型下拉同步刷新（保留原選）
        self._refresh_model_progress_model_selectors()
        # 線KO255：模型進度歷史同步刷新（最新一筆填表格/判讀）
        history_box = getattr(
            self, "model_progress_history_box", None)
        if history_box is not None:
            history = load_model_progress_history(self.base_dir)
            history_box.setPlainText(
                format_model_progress_history(history))
            if history and not getattr(
                    self, "_model_progress_ran", False):
                self._apply_model_progress_result(history[-1])
        return status

    def _apply_model_progress_result(self, record):
        """線KO255：評估結果填表格+判讀框（列高固定不裁切）。"""
        rows = model_progress_table_rows(record)
        table = getattr(self, "model_progress_table", None)
        if table is not None:
            try:
                table.setRowCount(len(rows))
                for i, row in enumerate(rows):
                    table.setRowHeight(i, TABLE_ROW_HEIGHT)
                    for j, value in enumerate(row):
                        table.setItem(
                            i, j, QTableWidgetItem(str(value)))
            except Exception:
                pass
        box = getattr(self, "model_progress_box", None)
        if box is not None:
            box.setPlainText(format_model_progress(record))
        label = getattr(self, "model_progress_status_label", None)
        if label is not None and isinstance(record, dict) \
                and record.get("ok"):
            verdict = (record.get("verdict") or {}).get("verdict")
            verdict_text = {
                "progress": "進步", "stagnant": "停滯",
                "regress": "退步", "baseline": "首次基準",
            }.get(verdict, "無法判定")
            label.setText(
                f"最近評估 {record.get('time')}：判讀{verdict_text}，"
                f"進度分 {(record.get('composite') or 0) * 100:.1f}%"
                f"（每對手 {record.get('games_per_opponent')} 局）")

    def _on_run_model_progress(self):
        """線KO255：背景執行基準評估，進度/結果經 _poll_queue。"""
        if (getattr(self, "_model_progress_thread", None) is not None
                and self._model_progress_thread.is_alive()):
            self.model_progress_status_label.setText(
                "模型進度評估進行中，請等目前這次完成")
            return
        games = self._selected_model_progress_games()
        model_path = self._selected_model_progress_path("subject")
        snapshot_path = self._selected_model_progress_path(
            "snapshot")
        self._model_progress_ran = True
        self.model_progress_btn.setEnabled(False)
        self.model_snapshot_btn.setEnabled(False)
        for _w in (getattr(self, "model_progress_subject_widget",
                           None),
                   getattr(self, "model_progress_snapshot_widget",
                           None),
                   getattr(self, "model_progress_refresh_btn",
                           None)):
            if _w is not None:
                try:
                    _w.setEnabled(False)
                except Exception:
                    pass
        self.model_progress_status_label.setText(
            f"評估進行中：每對手 {games} 局（隨機/啟發式/快照），"
            "背景執行，請勿同時跑沙盒/訓練…")
        self.model_progress_box.setPlainText(
            "評估進行中，結果將顯示在這裡…")

        def work():
            result = run_model_progress_for_ui(
                base_dir=self.base_dir, games=games,
                model_path=model_path,
                snapshot_path=snapshot_path,
                progress_callback=lambda done, total, label:
                self._msg_queue.put(
                    ("model_progress_progress",
                     (done, total, label))))
            self._msg_queue.put(("model_progress_done", result))

        self._model_progress_thread = threading.Thread(
            target=work, daemon=True, name="model-progress")
        self._model_progress_thread.start()

    def _on_freeze_model_snapshot(self):
        """線KO255：凍結目前模型為基準快照（背景執行）。"""
        if (getattr(self, "_model_snapshot_thread", None) is not None
                and self._model_snapshot_thread.is_alive()):
            return
        self.model_snapshot_btn.setEnabled(False)
        self.model_progress_status_label.setText(
            "凍結基準快照中…")

        def work():
            result = freeze_model_snapshot_for_ui(
                base_dir=self.base_dir)
            self._msg_queue.put(("model_snapshot_done", result))

        self._model_snapshot_thread = threading.Thread(
            target=work, daemon=True, name="model-snapshot")
        self._model_snapshot_thread.start()

    def _on_run_bench(self):
        """Step108B：背景執行 bench，結果經 _poll_queue 顯示。"""
        if (getattr(self, "_bench_thread", None) is not None
                and self._bench_thread.is_alive()):
            self.bench_result_box.setPlainText(
                "效能量測進行中，請等目前這次完成")
            return
        self.bench_result_box.setPlainText(
            "效能量測進行中（背景執行，合成狀態量測，"
            "約需數十秒；不寫入設定）…")
        self.bench_btn.setEnabled(False)

        def work():
            result = run_bench_for_ui()
            self._msg_queue.put(("bench_done", result))

        self._bench_thread = threading.Thread(
            target=work, daemon=True, name="bench")
        self._bench_thread.start()

    # -- Step114：訓練流程一鍵入口 handlers（P0-1/2/3/6/7/8） ------
    def _confirm_step(self, title, text, arm_attr, button,
                      armed_text, idle_text):
        """破壞性操作的確認：QMessageBox 可用時彈確認對話框；
        無對話框環境（如測試 stub）改用兩段式按鈕確認（與
        _on_reset_sandbox 的「再按一次確認」同模式）。

        回傳 True=已確認、False=已取消（對話框按否）、
        None=剛進入待確認（兩段式第一按）。
        """
        if QMessageBox is not None:
            try:
                answer = QMessageBox.question(
                    self, title, text,
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)
                return answer == QMessageBox.StandardButton.Yes
            except Exception:
                return False
        if not getattr(self, arm_attr, False):
            setattr(self, arm_attr, True)
            button.setText(armed_text)
            return None
        setattr(self, arm_attr, False)
        button.setText(idle_text)
        return True

    def _ismcts_config_path(self):
        """UI 要寫入的 ismcts_config.json 路徑（base_dir 下）。"""
        return os.path.join(self.base_dir, "data",
                            "ismcts_config.json")

    def _set_data_refresh_buttons_enabled(self, enabled):
        for btn in (getattr(self, "crawl_btn", None),
                    getattr(self, "compile_btn", None),
                    getattr(self, "build_meta_btn", None)):
            if btn is not None:
                btn.setEnabled(enabled)

    def _on_run_setup_all(self):
        """P0-1：重訓全流程（setup_all 等價步驟），背景執行。"""
        if (getattr(self, "_setup_all_thread", None) is not None
                and self._setup_all_thread.is_alive()):
            self.training_result_box.setPlainText(
                "重訓全流程進行中，請等目前這次完成")
            return
        confirmed = self._confirm_step(
            "重訓全流程（setup_all）",
            "將從零重訓：舊權重會備份保留，約需 15–40 分鐘，"
            "執行中不要關閉 UI。確定執行？",
            "_setup_all_armed", self.setup_all_btn,
            "再按一次確認重訓全流程", "重訓全流程（setup_all）")
        if confirmed is False:
            self.training_result_box.setPlainText(
                "已取消：重訓全流程未執行。")
            return
        if confirmed is None:
            self.training_result_box.setPlainText(
                "重訓全流程待確認：將從零重訓，舊權重備份保留，"
                "約 15–40 分鐘；請再按一次按鈕確認。")
            return
        self.training_result_box.setPlainText(
            "重訓全流程執行中（背景執行，約 15–40 分鐘；"
            "執行中不要關閉 UI）…")
        self.setup_all_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None),
                           True)

        def work():
            result = run_setup_all(
                log_callback=lambda msg: self._msg_queue.put(
                    ("setup_all_log", str(msg))))
            self._msg_queue.put(("setup_all_done", result))

        self._setup_all_thread = threading.Thread(
            target=work, daemon=True, name="setup-all")
        self._setup_all_thread.start()

    def _on_run_data_refresh(self, step):
        """P0-2：crawl／compile／build-meta 單步，背景執行。"""
        if (getattr(self, "_data_refresh_thread", None) is not None
                and self._data_refresh_thread.is_alive()):
            self.training_result_box.setPlainText(
                "資料更新進行中，請等目前這次完成")
            return
        label = (_data_refresh_spec(step) or {}).get(
            "label", step)
        self.training_result_box.setPlainText(
            f"{label}執行中（背景執行）…")
        self._set_data_refresh_buttons_enabled(False)
        self._set_progress(getattr(self, "training_progress", None),
                           True)

        def work():
            result = run_data_refresh_step(
                step,
                log_callback=lambda msg: self._msg_queue.put(
                    ("data_refresh_log", str(msg))))
            self._msg_queue.put(("data_refresh_done", result))

        self._data_refresh_thread = threading.Thread(
            target=work, daemon=True, name="data-refresh")
        self._data_refresh_thread.start()

    def _on_run_calibrate(self):
        """P0-3：執行校準 calibrate，背景執行。"""
        if (getattr(self, "_calibrate_thread", None) is not None
                and self._calibrate_thread.is_alive()):
            self.training_result_box.setPlainText(
                "校準進行中，請等目前這次完成")
            return
        try:
            games = max(1, int(
                self.calibrate_games_edit.text().strip()
                or str(CALIBRATE_DEFAULT_GAMES)))
        except ValueError:
            self.training_result_box.setPlainText(
                "校準局數須為正整數")
            return
        self.training_result_box.setPlainText(
            f"校準執行中（{games} 局，背景執行，約數分鐘）…")
        self.calibrate_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None),
                           True)

        def work():
            try:
                manager = self._manager()
            except Exception:
                manager = None
            result = start_calibration(
                manager=manager, games=games,
                base_dir=self.base_dir,
                log_callback=lambda msg: self._msg_queue.put(
                    ("calibrate_log", str(msg))))
            self._msg_queue.put(("calibrate_done", result))

        self._calibrate_thread = threading.Thread(
            target=work, daemon=True, name="calibrate")
        self._calibrate_thread.start()

    def _on_start_general_training(self):
        """P0-6：一般訓練（非針對性），背景執行。"""
        if (getattr(self, "_general_train_thread", None) is not None
                and self._general_train_thread.is_alive()):
            self.training_result_box.setPlainText(
                "一般訓練進行中，請等目前這次完成")
            return
        try:
            episodes = max(1, int(
                self.general_episodes_edit.text().strip()
                or str(GENERAL_TRAIN_DEFAULT_EPISODES)))
            workers = self._selected_workers()
        except ValueError:
            self.training_result_box.setPlainText(
                "episodes 須為正整數，worker 數須為自動/1/2/4/8")
            return
        self.training_result_box.setPlainText(
            f"一般訓練進行中（{episodes} episodes，"
            f"worker 數 {format_workers(workers)}；非針對性，"
            "resume 續訓）…")
        self.general_train_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None),
                           True)

        def work():
            try:
                manager = self._manager()
            except Exception:
                manager = None
            result = start_general_training(
                manager=manager, episodes=episodes,
                workers=workers, base_dir=self.base_dir,
                progress_callback=lambda info: self._msg_queue.put(
                    ("general_train_progress", info)))
            self._msg_queue.put(("general_train_done", result))

        self._general_train_thread = threading.Thread(
            target=work, daemon=True, name="general-training")
        self._general_train_thread.start()

    def _on_reset_model(self):
        """P0-7：重置模型（權重），確認後才執行，背景執行。"""
        if (getattr(self, "_reset_model_thread", None) is not None
                and self._reset_model_thread.is_alive()):
            self.training_result_box.setPlainText(
                "模型重置進行中，請等目前這次完成")
            return
        confirmed = self._confirm_step(
            "重置模型（權重）",
            "將重置模型權重：舊權重／checkpoint／校準檔會先備份"
            "保留（日期後綴），再清空現役位置；沙盒／天梯 CR "
            "也會重置為 1500。注意：這與「重置沙盒」不同——"
            "重置沙盒只重置天梯狀態，不動模型權重。確定執行？",
            "_reset_model_armed", self.reset_model_btn,
            "再按一次確認重置模型（權重）", "重置模型（權重）")
        if confirmed is False:
            self.training_result_box.setPlainText(
                "已取消：模型權重未重置。")
            return
        if confirmed is None:
            self.training_result_box.setPlainText(
                "重置模型待確認：將備份舊權重後清空現役位置，"
                "與「重置沙盒」不同（沙盒重置不動權重）；"
                "請再按一次按鈕確認。")
            return
        self.training_result_box.setPlainText(
            "模型重置執行中（背景執行）…")
        self.reset_model_btn.setEnabled(False)
        self._set_progress(getattr(self, "training_progress", None),
                           True)

        def work():
            result = start_reset_model(base_dir=self.base_dir)
            self._msg_queue.put(("reset_model_done", result))

        self._reset_model_thread = threading.Thread(
            target=work, daemon=True, name="reset-model")
        self._reset_model_thread.start()

    def _on_apply_bench_sims(self):
        """P0-8：套用 bench 推薦 sims，確認後寫入設定。"""
        if (getattr(self, "_bench_apply_thread", None) is not None
                and self._bench_apply_thread.is_alive()):
            self.bench_result_box.append(
                "套用 sims 進行中，請等目前這次完成")
            return
        bench_result = getattr(self, "_last_bench_result", None) or {}
        recommended = bench_result.get("recommended_sims")
        if recommended is None:
            self.bench_result_box.setPlainText(
                "尚無可套用的 sims 建議：請先按"
                "「執行效能量測（bench）」取得推薦值。")
            return
        source = bench_result.get("source") or "—"
        measured = bench_result.get("measured_ms", "—")
        confirmed = self._confirm_step(
            "套用建議 sims",
            f"將把 bench 推薦 sims={recommended} 寫入 "
            f"ismcts_config.json（來源 {source}，p95 "
            f"{measured}ms；live 下次啟動自動採用）。確定套用？",
            "_bench_apply_armed", self.bench_apply_btn,
            f"再按一次確認套用 sims={recommended}",
            "套用建議 sims")
        if confirmed is False:
            self.bench_result_box.append(
                "已取消：sims 設定未改動。")
            return
        if confirmed is None:
            self.bench_result_box.append(
                f"待確認：將寫入 sims={recommended}（來源 "
                f"{source}，p95 {measured}ms），"
                "請再按一次按鈕確認。")
            return
        self.bench_result_box.append(
            f"套用 sims={recommended} 寫入中（背景執行）…")
        self.bench_apply_btn.setEnabled(False)

        def work():
            result = apply_bench_sims(
                bench_result,
                config_path=self._ismcts_config_path())
            self._msg_queue.put(("bench_apply_done", result))

        self._bench_apply_thread = threading.Thread(
            target=work, daemon=True, name="bench-apply")
        self._bench_apply_thread.start()
    # -- 7 打牌助手：診斷與報告（Step114E，P2-3/4/5/6） -----------
    def _on_live_diag(self):
        """Step114E：背景執行感知診斷，結果經 _poll_queue 顯示。"""
        if (getattr(self, "_diag_thread", None) is not None
                and self._diag_thread.is_alive()):
            self.live_diag_box.setPlainText(
                "感知診斷進行中，請等目前這次完成")
            return
        self.live_diag_box.setPlainText(
            "感知診斷進行中（背景執行，請切到遊戲視窗、"
            "1920×1080 無邊框前景；診斷會存裁切圖到 data/）…")
        self.live_diag_btn.setEnabled(False)

        def work():
            self._msg_queue.put(("diag_done", run_diag_capture()))

        self._diag_thread = threading.Thread(
            target=work, daemon=True, name="diag")
        self._diag_thread.start()

    def _on_live_match_report(self):
        """Step114E：背景執行實戰勝率報告，結果經 _poll_queue 顯示。"""
        if (getattr(self, "_match_report_thread", None) is not None
                and self._match_report_thread.is_alive()):
            self.live_diag_box.setPlainText(
                "實戰勝率報告產生中，請等目前這次完成")
            return
        self.live_diag_box.setPlainText(
            "實戰勝率報告產生中（背景執行，讀 data/match_log.jsonl）…")
        self.live_match_report_btn.setEnabled(False)

        def work():
            self._msg_queue.put((
                "match_report_done",
                run_match_report_text(self.base_dir)))

        self._match_report_thread = threading.Thread(
            target=work, daemon=True, name="match-report")
        self._match_report_thread.start()

    def _on_live_check_meta(self):
        """Step114E：背景執行主流構築檢查，結果經 _poll_queue 顯示。"""
        if (getattr(self, "_check_meta_thread", None) is not None
                and self._check_meta_thread.is_alive()):
            self.live_diag_box.setPlainText(
                "主流構築檢查進行中，請等目前這次完成")
            return
        self.live_diag_box.setPlainText(
            "主流構築檢查進行中（背景執行，純本地檢查、不連網）…")
        self.live_check_meta_btn.setEnabled(False)

        def work():
            self._msg_queue.put(("check_meta_done", run_check_meta_text()))

        self._check_meta_thread = threading.Thread(
            target=work, daemon=True, name="check-meta")
        self._check_meta_thread.start()

    def _on_live_audit(self):
        """Step114E：牌效稽核報告檢視（本地讀檔，同步顯示）。"""
        self.live_diag_box.setPlainText(
            format_audit_reports_text(self.base_dir))

    # -- 6 天梯沙盒（Step59，同一 UI 分頁不另開視窗） -------------
    def _build_sandbox_tab(self):
        # 線MC255：整頁單一 QScrollArea 一起往下滑（Nai：
        # 為何不改整個畫面一起捲動）。①~⑥ 全在同一捲動
        # 區，控制列不再固定；輸入框限寬（Step66）保留，
        # 橫向捲動關閉、寬度跟視窗走，按鈕不被擠出右側。
        # 內層表格/文字框/下拉滾輪轉交整頁（見
        # _PageWheelFilter），不巢狀搶捲。
        tab = QWidget()
        content = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(12)
        try:
            layout.setContentsMargins(16, 16, 16, 16)
        except Exception:
            pass
        header = QWidget()
        header.setObjectName("sandboxControlBar")
        self.sandbox_control_bar = header
        self.sandbox_header_widget = header
        header_layout = QVBoxLayout()
        header_layout.setSpacing(8)
        try:
            header_layout.setContentsMargins(12, 10, 12, 10)
        except Exception:
            pass
        # 線MB255 第6頁整合：說明縮短、分區標題、危險區隔
        hint = QLabel(
            "天梯沙盒：AI 依 CR 配對自我對局，樣本回饋訓練。"
            "主流專用＝14套每套相同副本數（各套訓練量一致"
            "不偏科、無變體/無淘汰）；一般＝主流+變體演化淘汰。"
            "啟動前 Windows 電源設「永不睡眠」；CR/勝率為"
            "自我對局相對指標，非實戰。")
        hint.setObjectName("hintLabel")
        try:
            hint.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(hint)
        # 線AV254：還原上次保存的沙盒參數（無保存用預設）
        _saved_params = self._load_sandbox_params()
        def _section(text):
            label = QLabel(text)
            label.setObjectName("sectionLabel")
            try:
                label.setWordWrap(True)
            except Exception:
                pass
            header_layout.addWidget(label)
            return label
        _section("① 訓練設定")
        control_row = QHBoxLayout()
        control_row.setSpacing(8)
        def _compact(widget, width):
            # 輸入框限寬，避免把按鈕擠出畫面（Step66 根因）
            try:
                widget.setMaximumWidth(width)
            except Exception:
                pass
            try:
                widget.setMinimumWidth(min(width, 72))
            except Exception:
                pass
            return widget

        hours_label = QLabel("時長(小時)")
        hours_label.setObjectName("hintLabel")
        control_row.addWidget(hours_label)
        self.sandbox_hours_edit = QLineEdit()
        self.sandbox_hours_edit.setText(_saved_params["hours"])
        self.sandbox_hours_edit.setPlaceholderText("預設 8")
        control_row.addWidget(_compact(self.sandbox_hours_edit, 80))
        games_label = QLabel("每輪每名局數")
        games_label.setObjectName("hintLabel")
        control_row.addWidget(games_label)
        self.sandbox_games_edit = QLineEdit()
        self.sandbox_games_edit.setText(
            _saved_params["games_per_agent"])
        self.sandbox_games_edit.setPlaceholderText("預設 6")
        control_row.addWidget(_compact(self.sandbox_games_edit, 80))
        agents_label = QLabel("每職業 AI（一般）")
        agents_label.setObjectName("hintLabel")
        control_row.addWidget(agents_label)
        self.sandbox_agents_edit = QLineEdit()
        self.sandbox_agents_edit.setText(
            _saved_params["agents_per_class"])
        self.sandbox_agents_edit.setPlaceholderText("1-100")
        control_row.addWidget(_compact(self.sandbox_agents_edit, 80))
        try:
            control_row.addStretch(1)
        except Exception:
            pass
        header_layout.addLayout(control_row)
        # 線MG255：6 組 label+輸入一列 minimum 約1060，
        # 接近/超過 viewport 撐寬整頁；拆兩列各 3 組
        control_row2 = QHBoxLayout()
        control_row2.setSpacing(8)
        workers_label = QLabel("同時打牌 worker 數")
        workers_label.setObjectName("hintLabel")
        control_row2.addWidget(workers_label)
        self.sandbox_workers_widget = self._workers_selector(
            _saved_params["workers"])
        control_row2.addWidget(_compact(
            self._cap_combo_min_width(
                self.sandbox_workers_widget), 120))
        policy_label = QLabel("推演策略")
        policy_label.setObjectName("hintLabel")
        control_row2.addWidget(policy_label)
        self.sandbox_policy_widget = \
            self._sandbox_policy_selector(_saved_params["policy"])
        control_row2.addWidget(_compact(
            self._cap_combo_min_width(
                self.sandbox_policy_widget), 140))
        mode_label = QLabel("訓練環境")
        mode_label.setObjectName("hintLabel")
        control_row2.addWidget(mode_label)
        self.sandbox_mode_widget = \
            self._sandbox_mode_selector(
                _saved_params.get("sandbox_mode"))
        try:
            self.sandbox_mode_widget.setToolTip(
                "一般：主流+變體演化淘汰；主流專用：14套主流"
                "每套相同副本數（如每套10副本共140名）、"
                "無變體/無淘汰、獨立狀態檔")
        except Exception:
            pass
        control_row2.addWidget(_compact(
            self._cap_combo_min_width(
                self.sandbox_mode_widget), 220))
        if hasattr(self.sandbox_mode_widget,
                   "currentIndexChanged"):
            try:
                self.sandbox_mode_widget.currentIndexChanged.connect(
                    lambda _i=0: self.refresh_sandbox())
            except Exception:
                pass
        try:
            control_row2.addStretch(1)
        except Exception:
            pass
        header_layout.addLayout(control_row2)
        copies_row = QHBoxLayout()
        copies_row.setSpacing(8)
        copies_label = QLabel("每套副本數（主流專用）")
        copies_label.setObjectName("hintLabel")
        copies_row.addWidget(copies_label)
        self.sandbox_copies_widget = \
            self._sandbox_copies_selector(
                _saved_params.get("copies_per_deck"))
        copies_row.addWidget(_compact(
            self._cap_combo_min_width(
                self.sandbox_copies_widget), 240))
        copies_hint = QLabel(
            "14套拉齊：選10＝每套10副本共140名；"
            "一般模式改用上方每職業 AI 數量")
        copies_hint.setObjectName("hintLabel")
        try:
            copies_hint.setWordWrap(True)
        except Exception:
            pass
        try:
            copies_row.addStretch(1)
        except Exception:
            pass
        header_layout.addLayout(copies_row)
        # 線MG255：說明移整行折行，不與下拉搶寬貼右緣
        header_layout.addWidget(copies_hint)
        _section("② 訓練模型")
        # Step127：沙盒選要訓練的模型參數（運行中不可切換）
        sandbox_model_row = QHBoxLayout()
        sandbox_model_label = QLabel("訓練模型")
        sandbox_model_label.setObjectName("hintLabel")
        sandbox_model_row.addWidget(sandbox_model_label)
        # 線CL255：改名/刪除/備份內建下拉清單每列，
        # 移除外部舊刪除按鈕與備份名稱列（Nai：不好用）
        self.sandbox_model_combo = \
            _ModelComboBox() if QComboBox else None
        if self.sandbox_model_combo is not None:
            self._cap_combo_min_width(
                self.sandbox_model_combo,
                SANDBOX_MODEL_COMBO_MIN_CONTENTS_LENGTH)
            try:
                sandbox_model_row.addWidget(
                    self.sandbox_model_combo, 1)
            except TypeError:  # 舊 stub layout 不收 stretch
                sandbox_model_row.addWidget(
                    self.sandbox_model_combo)
            self._wire_model_combo(
                self.sandbox_model_combo, "sandbox")
            if hasattr(self.sandbox_model_combo,
                       "currentIndexChanged"):
                self.sandbox_model_combo.currentIndexChanged.connect(
                    lambda _i=0:
                    self._on_sandbox_model_changed())
        # Step343：批量刪除備份（Nai 要求）；只刪主
        # data/model_backups，選定/訓練中模型受保護
        self.sandbox_batch_delete_btn = QPushButton(
            "批量刪除備份") if QPushButton else None
        if self.sandbox_batch_delete_btn is not None:
            self.sandbox_batch_delete_btn.clicked.connect(
                lambda checked=False:
                self._on_batch_delete_backups("sandbox"))
            sandbox_model_row.addWidget(
                self.sandbox_batch_delete_btn)
        self.sandbox_model_hint = QLabel(
            "選定後推演/回饋訓練用此權重，更新寫回此檔；"
            "不再自動備份，關閉 UI 前才確認是否備份。"
            "點下拉清單每列可改名/刪除，底部可備份")
        self.sandbox_model_hint.setObjectName("hintLabel")
        try:
            self.sandbox_model_hint.setWordWrap(True)
        except Exception:
            pass
        header_layout.addLayout(sandbox_model_row)
        # 線MG255：hint 原與下拉同列被擠出右側截斷
        # （截圖「訓練模型：003_20261…檔）」）；移整行折行
        header_layout.addWidget(self.sandbox_model_hint)
        agents_hint = QLabel(
            "一般模式：每職業填20共140名、填100共700名，"
            "調大補新AI、調小保留高CR。主流專用只看每套"
            "副本數。worker「自動」依CPU偵測，啟動時套用。")
        agents_hint.setObjectName("hintLabel")
        try:
            agents_hint.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(agents_hint)
        _section("③ 控制")
        button_row = QHBoxLayout()
        button_row.setSpacing(8)
        self.sandbox_btn = QPushButton("啟動天梯沙盒（睡眠運行）")
        self.sandbox_btn.clicked.connect(
            lambda checked=False: self._on_start_sandbox(max_rounds=None))
        try:
            button_row.addWidget(self._primary(self.sandbox_btn), 2)
        except TypeError:  # 舊 stub layout 不收 stretch
            button_row.addWidget(self._primary(self.sandbox_btn))
        self.sandbox_one_round_btn = QPushButton("先跑一輪")
        self.sandbox_one_round_btn.clicked.connect(
            lambda: self._on_start_sandbox(max_rounds=1))
        button_row.addWidget(self.sandbox_one_round_btn)
        self.sandbox_stop_btn = QPushButton("停止沙盒")
        self.sandbox_stop_btn.clicked.connect(self._on_stop_sandbox)
        self.sandbox_stop_btn.setEnabled(False)
        button_row.addWidget(self.sandbox_stop_btn)
        self.sandbox_reset_params_btn = QPushButton("重設參數")
        self.sandbox_reset_params_btn.clicked.connect(
            self._on_reset_sandbox_params)
        button_row.addWidget(self.sandbox_reset_params_btn)
        header_layout.addLayout(button_row)
        # 線MB255：危險操作獨立一區，與執行按鈕區隔防誤按
        danger_label = QLabel(
            "危險區（會清資料，確認後才按）")
        danger_label.setObjectName("dangerLabel")
        try:
            danger_label.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(danger_label)
        danger_row = QHBoxLayout()
        danger_row.setSpacing(8)
        # 線LY255（Step309）：只清 CR 與舊重設按鈕並排常駐
        # 可見；舊按鈕會刪 buffer/回放/全部變體/兩模式狀態，
        # 只想清分數保留模型時按這顆（見 _on_reset_cr_only）
        self.sandbox_reset_cr_btn = QPushButton(
            "只清CR（保留模型/buffer）")
        self.sandbox_reset_cr_btn.clicked.connect(
            lambda checked=False: self._on_reset_cr_only())
        try:
            self.sandbox_reset_cr_btn.setToolTip(
                "只清目前訓練環境模式的 CR 與個人戰績；保留"
                "模型、訓練 buffer、牌組名單/副本、變體、"
                "回放與另一模式狀態（舊狀態先備份）")
        except Exception:
            pass
        danger_row.addWidget(self.sandbox_reset_cr_btn)
        # Step122：重設 AI 牌組+清變體移到控制列常駐可見
        # （原在排行榜下方捲動區，Nai 截圖看不到）
        self.sandbox_reset_all_btn = QPushButton("重設AI牌組+清變體")
        self.sandbox_reset_all_btn.clicked.connect(
            lambda checked=False: self._on_reset_all_agent_decks())
        try:
            self.sandbox_reset_all_btn.setToolTip(
                "刪除所有AI牌組、全部變體、沙盒訓練 buffer、"
                "回放與兩模式狀態；保留模型備份、高分主流"
                "構築與匯入牌組。只清分數請按「只清CR」")
        except Exception:
            pass
        try:
            self.sandbox_reset_all_btn.setObjectName("dangerButton")
        except Exception:
            pass
        danger_row.addWidget(self.sandbox_reset_all_btn)
        try:
            danger_row.addStretch(1)
        except Exception:
            pass
        header_layout.addLayout(danger_row)
        _section("③-1 平行雙臂（A 對照／B 改動，同起點同時跑）")
        arm_hint = QLabel(
            "B 臂以子程序跑在 data_arm_b/（真克隆：同起點"
            "模型/buffer/步數），A 臂照常啟動；兩臂 worker "
            "各設一半避免超額訂閱。判讀以同段步數對齊，"
            "不以牆鐘；狀態每 5 秒自動刷新。")
        arm_hint.setObjectName("hintLabel")
        try:
            arm_hint.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(arm_hint)
        arm_row = QHBoxLayout()
        arm_row.setSpacing(8)
        arm_label = QLabel("B 臂改動")
        arm_label.setObjectName("hintLabel")
        arm_row.addWidget(arm_label)
        self.arm_knob_combo = QComboBox() if QComboBox else None
        if self.arm_knob_combo is not None:
            try:
                from parallel_arms import KNOB_OPTIONS
                for _key, _label, _env in KNOB_OPTIONS:
                    self.arm_knob_combo.addItem(_label, _key)
            except Exception:
                self.arm_knob_combo.addItem(
                    "無改動（同設定對照，量噪音）", "none")
            # B 臂下拉寬度：標籤最長約 24 字，320px+16字
            # minimum 會截斷（2026-12-19 截圖實測），放寬
            # 至 480px/30字，popup 同寬完整顯示。
            arm_row.addWidget(_compact(
                self._cap_combo_min_width(
                    self.arm_knob_combo, 30),
                480))
        self.arm_create_btn = QPushButton("一鍵建立 B 臂")
        self.arm_create_btn.clicked.connect(
            lambda checked=False: self._on_create_arm_b())
        arm_row.addWidget(self.arm_create_btn)
        self.arm_start_btn = QPushButton("啟動 B 臂")
        self.arm_start_btn.clicked.connect(
            lambda checked=False: self._on_start_arm_b())
        arm_row.addWidget(self.arm_start_btn)
        self.arm_stop_btn = QPushButton("停止 B 臂")
        self.arm_stop_btn.clicked.connect(
            lambda checked=False: self._on_stop_arm_b())
        self.arm_stop_btn.setEnabled(False)
        arm_row.addWidget(self.arm_stop_btn)
        try:
            arm_row.addStretch(1)
        except Exception:
            pass
        header_layout.addLayout(arm_row)
        arm_row2 = QHBoxLayout()
        arm_row2.setSpacing(8)
        snap_label = QLabel("對照評估快照")
        snap_label.setObjectName("hintLabel")
        arm_row2.addWidget(snap_label)
        self.arm_snapshot_combo = QComboBox() if QComboBox else None
        if self.arm_snapshot_combo is not None:
            arm_row2.addWidget(_compact(
                self._cap_combo_min_width(
                    self.arm_snapshot_combo), 320))
            self._refresh_arm_snapshot_combo()
        self.arm_eval_btn = QPushButton(
            "一鍵對照評估（兩臂各 200 局）")
        self.arm_eval_btn.clicked.connect(
            lambda checked=False: self._on_arm_compare_eval())
        arm_row2.addWidget(self.arm_eval_btn)
        # Step350：灰區第三軸 A-vs-B 直接對打（B 主體 vs
        # A 對手 200 局），原只有兩臂各打快照、無直接入口
        self.arm_h2h_btn = QPushButton(
            "A-vs-B 直接對打（200 局）")
        self.arm_h2h_btn.clicked.connect(
            lambda checked=False: self._on_arm_head_to_head())
        arm_row2.addWidget(self.arm_h2h_btn)
        self.arm_refresh_btn = QPushButton("刷新雙臂狀態")
        self.arm_refresh_btn.clicked.connect(
            lambda checked=False: self._refresh_arm_status())
        arm_row2.addWidget(self.arm_refresh_btn)
        try:
            arm_row2.addStretch(1)
        except Exception:
            pass
        header_layout.addLayout(arm_row2)
        self.arm_status_label = QLabel("B 臂尚無（先一鍵建立）")
        self.arm_status_label.setObjectName("hintLabel")
        try:
            self.arm_status_label.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(self.arm_status_label)
        # 對照評估結果專用 label：原 append 進 ⑤-2 推演
        # log box（排行榜下方畫面外）且可被 sandbox_done
        # setPlainText 覆寫，跑完看不到。結果落檔
        # data/parallel_eval_last.txt，開 UI 先載入上次。
        self.arm_eval_label = QLabel("")
        self.arm_eval_label.setObjectName("hintLabel")
        try:
            self.arm_eval_label.setWordWrap(True)
        except Exception:
            pass
        try:
            from parallel_arms import load_compare_eval_result
            _last_eval = load_compare_eval_result(self.base_dir)
            if _last_eval:
                self.arm_eval_label.setText(
                    "上次對照評估：\n" + _last_eval)
        except Exception:
            pass
        header_layout.addWidget(self.arm_eval_label)
        self._arm_b_proc = None
        _section("④ 進度")
        self.sandbox_summary_label = QLabel("尚無天梯沙盒紀錄")
        self.sandbox_summary_label.setObjectName("hintLabel")
        try:
            self.sandbox_summary_label.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(self.sandbox_summary_label)
        # Step108B：沙盒即時推演速度（局/秒，排行榜刷新時更新）
        self.sandbox_speed_label = QLabel("推演速度：—（沙盒未執行）")
        self.sandbox_speed_label.setObjectName("hintLabel")
        try:
            self.sandbox_speed_label.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(self.sandbox_speed_label)
        self.sandbox_stop_label = QLabel("")
        self.sandbox_stop_label.setObjectName("hintLabel")
        try:
            self.sandbox_stop_label.setWordWrap(True)
        except Exception:
            pass
        header_layout.addWidget(self.sandbox_stop_label)
        self.sandbox_progress = self._progress_bar()
        if self.sandbox_progress is not None:
            header_layout.addWidget(self.sandbox_progress)
        header.setLayout(header_layout)
        layout.addWidget(header)  # 線MC255：①~④隨整頁捲動
        leaderboard_row = QHBoxLayout()
        leaderboard_row.setSpacing(8)
        leaderboard_title = QLabel("⑤ 排行榜（全部現役 AI，依 CR 排名）")
        leaderboard_title.setObjectName("sectionLabel")
        try:
            leaderboard_title.setWordWrap(True)
        except Exception:
            pass
        self.sandbox_leaderboard_title = leaderboard_title
        try:
            leaderboard_row.addWidget(leaderboard_title, 1)
        except TypeError:
            leaderboard_row.addWidget(leaderboard_title)
        # Step66：刷新按鈕放排行榜標題旁明顯位置（原在
        # 推演紀錄下方，容易找不到）；推演中另自動刷新
        # 線KU255：檢視切換（主流專用預設按套牌彙總）
        self.sandbox_leaderboard_view_widget = \
            self._sandbox_leaderboard_view_selector()
        if hasattr(self.sandbox_leaderboard_view_widget,
                   "currentIndexChanged"):
            try:
                self.sandbox_leaderboard_view_widget.\
                    currentIndexChanged.connect(
                        lambda _i=0:
                        self._on_leaderboard_view_changed())
            except Exception:
                pass
        leaderboard_row.addWidget(self._cap_combo_min_width(
            self.sandbox_leaderboard_view_widget))
        self.sandbox_refresh_btn = QPushButton("重新整理排行榜")
        self.sandbox_refresh_btn.clicked.connect(
            lambda checked=False: self.refresh_sandbox())
        leaderboard_row.addWidget(
            self._primary(self.sandbox_refresh_btn))
        layout.addLayout(leaderboard_row)
        legend = QLabel(
            '來源顏色：<span style="background:#ffd54d"><b>★使用者匯入</b></span> '
            '<span style="background:#bbdefb">主流代表</span> '
            '<span style="background:#e1bee7">變體</span> '
            '<span style="background:#c8e6c9">生成/填補</span>')
        legend.setObjectName("hintLabel")
        try:
            legend.setWordWrap(True)
        except Exception:
            pass
        layout.addWidget(legend)
        self._build_sandbox_meta_selector(layout)
        self._build_sandbox_import_selector(layout)
        self.sandbox_table = QTableWidget()
        self.sandbox_table.setColumnCount(9)
        self.sandbox_table.setHorizontalHeaderLabels(
            ["名次", "職業", "AI 構築", "來源", "CR", "段位",
             "勝率", "勝-敗-和", "局數"])
        try:
            self.sandbox_table.setSortingEnabled(False)
            self.sandbox_table.setAlternatingRowColors(True)
        except Exception:
            pass
        try:
            self.sandbox_table.verticalHeader().setDefaultSectionSize(
                TABLE_ROW_HEIGHT)
        except Exception:
            pass
        try:
            self.sandbox_table.setMinimumHeight(
                SANDBOX_TABLE_MIN_HEIGHT)
        except Exception:
            pass
        for col, width in enumerate(
                (60, 80, 340, 110, 80, 80, 90, 110, 70)):
            try:
                self.sandbox_table.setColumnWidth(col, width)
            except Exception:
                pass
        try:
            # 線MG255：欄寬總和1020在窄視窗撐寬整頁；
            # AI構築欄 Stretch 跟 viewport 伸縮，其餘欄
            # 固定，表格 minimum 寬不反推整頁
            self.sandbox_table.setMinimumWidth(0)
            if QHeaderView is not None:
                header_view = \
                    self.sandbox_table.horizontalHeader()
                header_view.setSectionResizeMode(
                    2, QHeaderView.ResizeMode.Stretch)
        except Exception:
            pass
        # 線KU255：彙總列雙擊展開該套副本明細
        if hasattr(self.sandbox_table, "cellDoubleClicked"):
            try:
                self.sandbox_table.cellDoubleClicked.connect(
                    lambda row=0, _col=0:
                    self._on_sandbox_table_double_clicked(row))
            except Exception:
                pass
        layout.addWidget(self.sandbox_table)
        user_title = QLabel("⑤-1 ★ 匯入牌組排名（金色）")
        user_title.setObjectName("sectionLabel")
        self.sandbox_user_title = user_title
        layout.addWidget(user_title)
        self.sandbox_user_table = QTableWidget()
        self.sandbox_user_table.setColumnCount(8)
        self.sandbox_user_table.setHorizontalHeaderLabels(
            ["名次", "匯入牌組", "CR", "段位", "勝率",
             "勝-敗-和", "局數", "狀態"])
        try:
            self.sandbox_user_table.setMinimumHeight(
                SANDBOX_USER_TABLE_MIN_HEIGHT)
        except Exception:
            pass
        try:
            self.sandbox_user_table.setMinimumWidth(0)
            if QHeaderView is not None:
                self.sandbox_user_table.horizontalHeader().\
                    setSectionResizeMode(
                        1, QHeaderView.ResizeMode.Stretch)
        except Exception:
            pass
        layout.addWidget(self.sandbox_user_table)
        self.sandbox_user_empty = QLabel(
            "尚無匯入牌組排名資料（勾選匯入牌組並跑一輪後顯示）")
        self.sandbox_user_empty.setObjectName("hintLabel")
        layout.addWidget(self.sandbox_user_empty)
        log_title = QLabel("⑤-2 推演紀錄（淘汰與填補）")
        log_title.setObjectName("sectionLabel")
        layout.addWidget(log_title)
        self.sandbox_log_box = self._result_box(
            "沙盒推演 log、淘汰與填補紀錄將顯示在這裡")
        try:
            self.sandbox_log_box.setMaximumHeight(
                SANDBOX_LOG_MAX_HEIGHT)
        except Exception:
            pass
        layout.addWidget(self.sandbox_log_box)
        btn_row = QHBoxLayout()
        self.sandbox_champions_btn = QPushButton(
            "展示各職業第1名構築")
        self.sandbox_champions_btn.clicked.connect(
            self._on_show_sandbox_champions)
        btn_row.addWidget(self.sandbox_champions_btn)
        self.sandbox_reset_btn = QPushButton("重置沙盒")
        self.sandbox_reset_btn.clicked.connect(self._on_reset_sandbox)
        btn_row.addWidget(self.sandbox_reset_btn)
        layout.addLayout(btn_row)
        # Step64 最終 CR>1800 職業圓餅圖 + 文字圖例
        pie_title = QLabel("⑤-3 最終 CR>1800 職業分布（圓餅圖）")
        pie_title.setObjectName("sectionLabel")
        layout.addWidget(pie_title)
        pie_row = QHBoxLayout()
        self.sandbox_pie_chart = SandboxPieChart()
        pie_row.addWidget(self.sandbox_pie_chart)
        self.sandbox_pie_text_box = self._result_box(
            "CR>1800 職業分布將顯示在這裡")
        try:
            self.sandbox_pie_text_box.setMinimumHeight(
                SANDBOX_PIE_MIN_HEIGHT)
        except Exception:
            pass
        try:
            self.sandbox_pie_text_box.setMinimumWidth(0)
        except Exception:
            pass
        pie_row.addWidget(self.sandbox_pie_text_box)
        layout.addLayout(pie_row)
        # Step64 冠軍構築專用大框（不再塞進 log 被截斷）
        champions_title = QLabel("⑤-4 各職業第 1 名構築")
        champions_title.setObjectName("sectionLabel")
        self.sandbox_champions_title = champions_title
        layout.addWidget(champions_title)
        self.sandbox_champions_box = self._result_box(
            "按「展示各職業第1名構築」後，冠軍構築"
            "將清楚顯示在這裡")
        try:
            self.sandbox_champions_box.setMinimumHeight(
                SANDBOX_CHAMPIONS_MIN_HEIGHT)
        except Exception:
            pass
        layout.addWidget(self.sandbox_champions_box)
        # Step60 對局回放：選冠軍/精選對局逐步播放
        # Step62：展示改仿真實遊戲畫面版面，保留重要訊息
        replay_title = QLabel("⑥ 回放（精選對局／現場推演）")
        replay_title.setObjectName("sectionLabel")
        try:
            replay_title.setWordWrap(True)
        except Exception:
            pass
        layout.addWidget(replay_title)
        replay_hint = QLabel(
            "對局展示：推演中預設不錄製、不一直產生資料；"
            "訓練/推演完按「現場推演一局」即時以排行榜"
            "前兩名打一局展示訓練成果，下方仿遊戲畫面"
            "（對手在上、我方在下）逐步看主戰者血量/PP、"
            "場上從者與手牌（雙方手牌全公開的上帝視角，"
            "模擬對局非實戰）。")
        replay_hint.setObjectName("hintLabel")
        try:
            replay_hint.setWordWrap(True)
        except Exception:
            pass
        layout.addWidget(replay_hint)
        showcase_row = QHBoxLayout()
        self.sandbox_showcase_btn = QPushButton(
            "現場推演一局（展示訓練成果）")
        self.sandbox_showcase_btn.clicked.connect(
            self._on_sandbox_showcase)
        showcase_row.addWidget(
            self._primary(self.sandbox_showcase_btn))
        self._sandbox_record_replays = False
        if QCheckBox is not None:
            self.sandbox_record_checkbox = QCheckBox(
                "推演中記錄精選回放（預設關）")
            try:
                self.sandbox_record_checkbox.setChecked(False)
                self.sandbox_record_checkbox.stateChanged.connect(
                    self._on_sandbox_record_toggled)
            except Exception:
                pass
            showcase_row.addWidget(self.sandbox_record_checkbox)
        else:
            self.sandbox_record_checkbox = QPushButton(
                "推演中記錄精選回放：關（預設）")
            self.sandbox_record_checkbox.clicked.connect(
                self._on_sandbox_record_toggled)
            showcase_row.addWidget(self.sandbox_record_checkbox)
        layout.addLayout(showcase_row)
        # Step160：選取已匯入牌組，隨機配相近段位對手推演回放
        deck_match_row = QHBoxLayout()
        deck_match_label = QLabel("已匯入牌組")
        deck_match_label.setObjectName("hintLabel")
        deck_match_row.addWidget(deck_match_label)
        if QComboBox is not None:
            self.sandbox_deck_selector = QComboBox()
        else:
            self.sandbox_deck_selector = QLineEdit()
            self.sandbox_deck_selector.setPlaceholderText(
                "已匯入牌組名稱")
        self._cap_combo_min_width(self.sandbox_deck_selector)
        try:
            deck_match_row.addWidget(
                self.sandbox_deck_selector, 1)
        except TypeError:
            deck_match_row.addWidget(self.sandbox_deck_selector)
        self.sandbox_deck_refresh_btn = QPushButton("重新整理牌組")
        self.sandbox_deck_refresh_btn.clicked.connect(
            lambda checked=False:
            self._refresh_replay_deck_selector())
        deck_match_row.addWidget(self.sandbox_deck_refresh_btn)
        self.sandbox_deck_match_btn = QPushButton(
            "用此牌組配對相近段位推演")
        self.sandbox_deck_match_btn.clicked.connect(
            lambda checked=False: self._on_sandbox_deck_showcase())
        deck_match_row.addWidget(
            self._primary(self.sandbox_deck_match_btn))
        layout.addLayout(deck_match_row)
        self._replay_deck_entries = []
        self._refresh_replay_deck_selector()
        # Step114 D（P1-7）：現場推演結果專用框；推演紀錄框
        # （淘汰與填補）不再被現場推演結果覆寫。
        self.sandbox_showcase_box = self._result_box(
            "現場推演結果將顯示在這裡")
        # 線KS255：自動適高（舊 max110 裁第5行一半+滾輪）
        self._auto_fit_result_box(
            self.sandbox_showcase_box,
            SHOWCASE_BOX_MIN_HEIGHT, SHOWCASE_BOX_MAX_HEIGHT)
        layout.addWidget(self.sandbox_showcase_box)
        replay_row = QHBoxLayout()
        replay_label = QLabel("精選對局")
        replay_label.setObjectName("hintLabel")
        replay_row.addWidget(replay_label)
        self.sandbox_replay_selector = \
            self._sandbox_replay_selector_widget()
        self._cap_combo_min_width(self.sandbox_replay_selector)
        try:
            replay_row.addWidget(self.sandbox_replay_selector, 1)
        except TypeError:
            replay_row.addWidget(self.sandbox_replay_selector)
        self.sandbox_replay_refresh_btn = QPushButton("重新整理回放")
        self.sandbox_replay_refresh_btn.clicked.connect(
            self.refresh_sandbox_replays)
        replay_row.addWidget(self.sandbox_replay_refresh_btn)
        layout.addLayout(replay_row)
        # Step112B：回放清單篩選（勝負／智能體／回合數／日期）
        filter_row = QHBoxLayout()
        filter_label = QLabel("篩選")
        filter_label.setObjectName("hintLabel")
        filter_row.addWidget(filter_label)
        if QComboBox is not None:
            self.sandbox_replay_filter_outcome = QComboBox()
            for label, data in (("全部", None), ("A 勝", "a_win"),
                                ("B 勝", "b_win"), ("和局", "draw")):
                try:
                    self.sandbox_replay_filter_outcome.addItem(
                        label, data)
                except Exception:
                    self.sandbox_replay_filter_outcome.addItem(label)
            filter_row.addWidget(self._cap_combo_min_width(
                self.sandbox_replay_filter_outcome, 8))
        else:
            self.sandbox_replay_filter_outcome = QLineEdit()
            self.sandbox_replay_filter_outcome.setPlaceholderText(
                "勝負：全部/A 勝/B 勝/和局")
            filter_row.addWidget(self.sandbox_replay_filter_outcome)
        self.sandbox_replay_filter_agent = QLineEdit()
        self.sandbox_replay_filter_agent.setPlaceholderText(
            "智能體／玩家名稱")
        filter_row.addWidget(self._cap_edit_min_width(
            self.sandbox_replay_filter_agent, 64, 240))
        self.sandbox_replay_filter_min_turns = QLineEdit()
        self.sandbox_replay_filter_min_turns.setPlaceholderText("最少回合")
        filter_row.addWidget(self._cap_edit_min_width(
            self.sandbox_replay_filter_min_turns, 64, 140))
        self.sandbox_replay_filter_max_turns = QLineEdit()
        self.sandbox_replay_filter_max_turns.setPlaceholderText("最多回合")
        filter_row.addWidget(self._cap_edit_min_width(
            self.sandbox_replay_filter_max_turns, 64, 140))
        self.sandbox_replay_filter_date = QLineEdit()
        self.sandbox_replay_filter_date.setPlaceholderText(
            "日期 YYYY-MM-DD")
        filter_row.addWidget(self._cap_edit_min_width(
            self.sandbox_replay_filter_date, 64, 160))
        self.sandbox_replay_filter_btn = QPushButton("套用篩選")
        self.sandbox_replay_filter_btn.clicked.connect(
            self._on_apply_replay_filter)
        filter_row.addWidget(self.sandbox_replay_filter_btn)
        self.sandbox_replay_filter_clear_btn = QPushButton("清除篩選")
        self.sandbox_replay_filter_clear_btn.clicked.connect(
            self._on_clear_replay_filter)
        filter_row.addWidget(self.sandbox_replay_filter_clear_btn)
        layout.addLayout(filter_row)
        step_row = QHBoxLayout()
        self.sandbox_replay_start_btn = QPushButton("回到開局")
        self.sandbox_replay_start_btn.clicked.connect(
            lambda: self._on_sandbox_replay_step(-10 ** 9))
        step_row.addWidget(self.sandbox_replay_start_btn)
        self.sandbox_replay_prev_btn = QPushButton("上一步")
        self.sandbox_replay_prev_btn.clicked.connect(
            lambda: self._on_sandbox_replay_step(-1))
        step_row.addWidget(self.sandbox_replay_prev_btn)
        self.sandbox_replay_next_btn = QPushButton("下一步")
        self.sandbox_replay_next_btn.clicked.connect(
            lambda: self._on_sandbox_replay_step(1))
        step_row.addWidget(self._primary(
            self.sandbox_replay_next_btn))
        self.sandbox_replay_end_btn = QPushButton("跳到結局")
        self.sandbox_replay_end_btn.clicked.connect(
            lambda: self._on_sandbox_replay_step(10 ** 9))
        step_row.addWidget(self.sandbox_replay_end_btn)
        # Step112B：快進/快退 10 步 + 跳至指定步數
        self.sandbox_replay_rewind_btn = QPushButton("快退 10 步")
        self.sandbox_replay_rewind_btn.clicked.connect(
            lambda: self._on_sandbox_replay_step(-10))
        step_row.addWidget(self.sandbox_replay_rewind_btn)
        self.sandbox_replay_ffwd_btn = QPushButton("快進 10 步")
        self.sandbox_replay_ffwd_btn.clicked.connect(
            lambda: self._on_sandbox_replay_step(10))
        step_row.addWidget(self.sandbox_replay_ffwd_btn)
        layout.addLayout(step_row)
        # 線MG255：回放控制原 12 個控件一列，minimum 寬
        # 超過 viewport 是整頁被撐寬主因；拆導航/跳步播放
        # 兩列，各 6 個控件，窄寬按鈕不被切出右側
        step_row2 = QHBoxLayout()
        self.sandbox_replay_jump_input = QLineEdit()
        self.sandbox_replay_jump_input.setPlaceholderText("跳至第 N 步")
        step_row2.addWidget(self._cap_edit_min_width(
            self.sandbox_replay_jump_input, 72, 140))
        self.sandbox_replay_jump_btn = QPushButton("跳至該步")
        self.sandbox_replay_jump_btn.clicked.connect(
            self._on_sandbox_replay_jump)
        step_row2.addWidget(self.sandbox_replay_jump_btn)
        # Step76 自動播放（逐步動畫：高亮→血量變化→定格）
        self.sandbox_replay_play_btn = QPushButton("▶ 播放")
        self.sandbox_replay_play_btn.clicked.connect(
            lambda checked=False: self._toggle_replay_autoplay())
        step_row2.addWidget(self.sandbox_replay_play_btn)
        # Step119：倍速（內嵌與彈窗共用）+ 額外大彈窗
        self._replay_speed = 1.0
        self.sandbox_replay_speed_combo = \
            self._replay_speed_combo_widget()
        step_row2.addWidget(self._cap_combo_min_width(
            self.sandbox_replay_speed_combo, 8))
        self.sandbox_replay_popup_btn = QPushButton("彈窗播放")
        self.sandbox_replay_popup_btn.clicked.connect(
            lambda checked=False: self._open_replay_popup())
        step_row2.addWidget(self.sandbox_replay_popup_btn)
        self._replay_popup = None
        self._replay_autoplay = False
        self._replay_anim_frame = None
        self.sandbox_replay_position_label = QLabel("尚無回放")
        self.sandbox_replay_position_label.setObjectName("hintLabel")
        # 線BI255：固定寬度保留，播放/暫停與步數文字變化
        # 時控制列不跳（快捷鍵在彈窗，內嵌不劫持全域鍵盤）
        try:
            from sandbox_replay import (REPLAY_PLAY_BTN_MIN_WIDTH,
                                        REPLAY_POSITION_MIN_WIDTH)
            self.sandbox_replay_play_btn.setMinimumWidth(
                REPLAY_PLAY_BTN_MIN_WIDTH)
            self.sandbox_replay_position_label.setMinimumWidth(
                REPLAY_POSITION_MIN_WIDTH)
            self.sandbox_replay_popup_btn.setToolTip(
                "彈窗播放（彈窗內 ←/→ 步進、空白播放、"
                "+/- 倍速）")
        except Exception:
            pass
        try:
            step_row2.addWidget(
                self.sandbox_replay_position_label, 1)
        except TypeError:
            step_row2.addWidget(
                self.sandbox_replay_position_label)
        layout.addLayout(step_row2)
        # Step114 D（P1-4 跳至指定回合／P1-3 單局匯出）
        turn_row = QHBoxLayout()
        self.sandbox_replay_jump_turn_input = QLineEdit()
        self.sandbox_replay_jump_turn_input.setPlaceholderText(
            "跳至第 N 回合")
        turn_row.addWidget(self._cap_edit_min_width(
            self.sandbox_replay_jump_turn_input, 72, 160))
        self.sandbox_replay_jump_turn_btn = QPushButton("跳至該回合")
        self.sandbox_replay_jump_turn_btn.clicked.connect(
            self._on_sandbox_replay_jump_to_turn)
        turn_row.addWidget(self.sandbox_replay_jump_turn_btn)
        self.sandbox_replay_export_json_btn = QPushButton(
            "匯出本局（JSON）")
        self.sandbox_replay_export_json_btn.clicked.connect(
            lambda checked=False: self._on_export_sandbox_replay(
                "json"))
        turn_row.addWidget(self.sandbox_replay_export_json_btn)
        self.sandbox_replay_export_text_btn = QPushButton(
            "匯出本局（文字）")
        self.sandbox_replay_export_text_btn.clicked.connect(
            lambda checked=False: self._on_export_sandbox_replay(
                "text"))
        turn_row.addWidget(self.sandbox_replay_export_text_btn)
        layout.addLayout(turn_row)
        # Step62 仿遊戲畫面戰場面板（主展示，重要訊息即可）
        self.sandbox_board_widget = QWidget()
        self.sandbox_board_widget.setObjectName("gameBoard")
        try:
            self.sandbox_board_widget.setMinimumWidth(0)
        except Exception:
            pass
        self._sandbox_board_layout = QVBoxLayout()
        self.sandbox_board_widget.setLayout(
            self._sandbox_board_layout)
        self._sandbox_board_view = None
        self._sandbox_board_texts = []
        layout.addWidget(self.sandbox_board_widget)
        self._render_sandbox_board(None)
        # 明細文字框縮小保留（逐步完整資訊，非主展示）
        self.sandbox_replay_box = self._result_box(
            "按「現場推演一局」或選取精選對局後，逐步回放"
            "明細將顯示在這裡")
        self._auto_fit_result_box(
            self.sandbox_replay_box,
            REPLAY_DETAIL_BOX_MIN_HEIGHT,
            REPLAY_DETAIL_BOX_MAX_HEIGHT)
        layout.addWidget(self.sandbox_replay_box)
        # Step112B：單局摘要＋回放統計、事件時間線（檢核用文字呈現）
        summary_title = QLabel("⑥-1 單局摘要與回放統計")
        summary_title.setObjectName("sectionLabel")
        layout.addWidget(summary_title)
        self.sandbox_replay_summary_box = self._result_box(
            "選取對局後，單局摘要與回放統計將顯示在這裡")
        self._auto_fit_result_box(
            self.sandbox_replay_summary_box,
            REPLAY_SUMMARY_BOX_MIN_HEIGHT,
            REPLAY_SUMMARY_BOX_MAX_HEIGHT)
        layout.addWidget(self.sandbox_replay_summary_box)
        timeline_title = QLabel("⑥-2 事件時間線")
        timeline_title.setObjectName("sectionLabel")
        layout.addWidget(timeline_title)
        self.sandbox_replay_timeline_box = self._result_box(
            "選取對局後，事件時間線將顯示在這裡")
        self._auto_fit_result_box(
            self.sandbox_replay_timeline_box,
            REPLAY_TIMELINE_BOX_MIN_HEIGHT,
            REPLAY_TIMELINE_BOX_MAX_HEIGHT)
        layout.addWidget(self.sandbox_replay_timeline_box)
        content.setLayout(layout)
        self.sandbox_page_content = content
        tab_layout = QVBoxLayout()
        tab_layout.setSpacing(0)
        try:
            tab_layout.setContentsMargins(0, 0, 0, 0)
        except Exception:
            pass
        if QScrollArea is not None:
            scroll = QScrollArea()
            try:
                scroll.setObjectName("sandboxPageScroll")
            except Exception:
                pass
            try:
                scroll.setWidgetResizable(True)
                if Qt is not None:
                    scroll.setHorizontalScrollBarPolicy(
                        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                    scroll.setVerticalScrollBarPolicy(
                        Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                scroll.setWidget(content)
            except Exception:
                pass
            self.sandbox_scroll_area = scroll
            tab_layout.addWidget(scroll)
        else:
            self.sandbox_scroll_area = None
            tab_layout.addWidget(content)
        tab.setLayout(tab_layout)
        # 線MC255：頁內所有表格/文字框/下拉滾輪轉交整頁，
        # 滑鼠停在排行榜/回放上滾輪也捲整頁不被內層吃掉
        for cls in (QTableWidget, QTextEdit, QComboBox):
            if cls is None:
                continue
            try:
                children = content.findChildren(cls) or []
            except Exception:
                children = []
            for child in children:
                self._install_page_wheel_forward(child)
        return tab

    def _sandbox_replay_selector_widget(self):
        """回放選取元件：QComboBox 下拉；缺席退回 QLineEdit。"""
        if QComboBox is not None:
            combo = QComboBox()
            try:
                combo.currentIndexChanged.connect(
                    self._on_sandbox_replay_selected)
            except Exception:
                pass  # stub/舊環境無此訊號時靠重新整理按鈕
            return combo
        edit = QLineEdit()
        edit.setPlaceholderText("輸入回放編號後按重新整理回放")
        return edit

    def _on_sandbox_record_toggled(self, *_args):
        """推演中記錄精選回放開關（Step61，預設關）。"""
        checkbox = getattr(self, "sandbox_record_checkbox", None)
        checked = None
        is_checked = getattr(checkbox, "isChecked", None)
        if callable(is_checked):
            try:
                checked = bool(is_checked())
            except Exception:
                checked = None
        if checked is None:
            checked = not bool(getattr(
                self, "_sandbox_record_replays", False))
            set_text = getattr(checkbox, "setText", None)
            if callable(set_text):
                set_text("推演中記錄精選回放："
                         + ("開" if checked else "關（預設）"))
        self._sandbox_record_replays = checked
        return checked

    def _refresh_replay_deck_selector(self):
        """Step160：刷新已匯入牌組下拉（尚無明示先匯入）。"""
        try:
            entries = list_imported_decks_for_replay(
                getattr(self, "base_dir", None))
        except Exception:
            entries = []
        self._replay_deck_entries = entries
        selector = getattr(self, "sandbox_deck_selector", None)
        if selector is not None and QComboBox is not None:
            try:
                selector.clear()
                if not entries:
                    selector.addItem(
                        "（尚無已匯入牌組，請先到匯入牌組分頁匯入）",
                        -1)
                for index, entry in enumerate(entries):
                    label = (
                        f"{entry.get('name')}"
                        f"（{entry.get('class_name_zh') or '職業未知'}"
                        f"，{entry.get('count')} 張）")
                    try:
                        selector.addItem(label, index)
                    except Exception:
                        selector.addItem(label)
                selector.setCurrentIndex(0)
            except Exception:
                pass
        return entries

    def _selected_replay_deck(self):
        """Step160：目前選取的已匯入牌組 entry 或 None。"""
        entries = getattr(self, "_replay_deck_entries", None) or []
        if not entries:
            entries = self._refresh_replay_deck_selector()
        if not entries:
            return None
        selector = getattr(self, "sandbox_deck_selector", None)
        index = 0
        if selector is not None and QComboBox is not None:
            try:
                data = selector.currentData()
                index = int(data) if data is not None else \
                    int(selector.currentIndex())
            except Exception:
                index = 0
        if 0 <= index < len(entries):
            return entries[index]
        return entries[0]

    def _on_sandbox_deck_showcase(self):
        """Step160：選取牌組隨機配相近段位對手推演一局回放。"""
        entry = self._selected_replay_deck()
        if entry is None:
            self.sandbox_replay_box.setPlainText(
                "尚無已匯入牌組：請先到「1 匯入牌組」分頁匯入，"
                "再回來選取配對。")
            return None
        thread = getattr(self, "_sandbox_showcase_thread", None)
        if thread is not None and thread.is_alive():
            self.sandbox_replay_box.setPlainText(
                "現場推演進行中，請稍候…")
            return None
        selected = {
            "name": entry.get("name"),
            "deck_ids": list(entry.get("deck_ids") or []),
            "class_id": entry.get("class_id"),
            "class_name_zh": entry.get("class_name_zh"),
        }
        self.sandbox_deck_match_btn.setEnabled(False)
        self.sandbox_replay_box.setPlainText(
            f"配對推演中：以「{selected['name']}」隨機配"
            "相近段位對手打一局…")
        self._render_sandbox_board(
            None, message="配對推演中：隨機配相近段位對手…")

        def work():
            try:
                outcome = run_sandbox_showcase(
                    manager=self._deck_manager,
                    base_dir=self.base_dir,
                    selected_deck=selected,
                    sandbox_mode=self._selected_sandbox_mode())
            except Exception as e:
                outcome = {"ok": False, "error": str(e),
                           "guidance": "請確認卡池/主流構築完整",
                           "replay": None,
                           "text": f"配對推演未完成：{e}"}
            self._msg_queue.put(("sandbox_showcase_done", outcome))

        self._sandbox_showcase_thread = threading.Thread(
            target=work, daemon=True, name="sandbox-deck-showcase")
        self._sandbox_showcase_thread.start()
        return self._sandbox_showcase_thread

    def _on_sandbox_showcase(self):
        """現場推演一局：即時生成展示，不存檔不改 CR。"""
        thread = getattr(self, "_sandbox_showcase_thread", None)
        if thread is not None and thread.is_alive():
            self.sandbox_replay_box.setPlainText(
                "現場推演進行中，請稍候…")
            return None
        self.sandbox_showcase_btn.setEnabled(False)
        self.sandbox_replay_box.setPlainText(
            "現場推演中：以目前排行榜前兩名即時打一局"
            "展示訓練成果…")
        self._render_sandbox_board(
            None, message="現場推演中：即時打一局展示訓練成果…")

        def work():
            try:
                outcome = run_sandbox_showcase(
                    manager=self._deck_manager,
                    base_dir=self.base_dir,
                    sandbox_mode=self._selected_sandbox_mode())
            except Exception as e:  # 背景失敗明示不崩 UI
                outcome = {"ok": False, "error": str(e),
                           "guidance": "請確認卡池/主流構築完整",
                           "replay": None,
                           "text": f"現場推演未完成：{e}"}
            self._msg_queue.put(("sandbox_showcase_done", outcome))

        self._sandbox_showcase_thread = threading.Thread(
            target=work, daemon=True, name="sandbox-showcase")
        self._sandbox_showcase_thread.start()
        return self._sandbox_showcase_thread

    def _on_sandbox_showcase_done(self, outcome):
        """現場推演完成：載入回放檢視器（記憶體，不存檔）。"""
        btn = getattr(self, "sandbox_showcase_btn", None)
        if btn is not None:
            btn.setEnabled(True)
        deck_btn = getattr(self, "sandbox_deck_match_btn", None)
        if deck_btn is not None:
            deck_btn.setEnabled(True)
        outcome = outcome or {}
        replay = outcome.get("replay")
        if not outcome.get("ok") or not isinstance(replay, dict):
            self.sandbox_replay_box.setPlainText(
                outcome.get("text") or "現場推演未完成")
            self._render_sandbox_board(
                None, message=outcome.get("text")
                or "現場推演未完成")
            return outcome
        replays = [replay] + [
            r for r in (getattr(self, "_sandbox_replays", [])
                        or []) if r.get("id") != replay.get("id")]
        self._sandbox_replays = replays
        selector = getattr(self, "sandbox_replay_selector", None)
        if selector is not None and QComboBox is not None:
            self._populating_replays = True
            try:
                selector.clear()
                for index, item in enumerate(replays):
                    from sandbox_replay import format_replay_label
                    label = format_replay_label(item)
                    try:
                        selector.addItem(label, index)
                    except Exception:
                        selector.addItem(label)
                selector.setCurrentIndex(0)
            except Exception:
                pass
            finally:
                self._populating_replays = False
        self._sandbox_replay = replay
        self._sandbox_replay_index = -1
        showcase_box = getattr(self, "sandbox_showcase_box", None)
        if showcase_box is not None:
            showcase_box.setPlainText(
                outcome.get("text") or "現場推演完成")
        self._show_sandbox_replay_step()
        return outcome

    def refresh_sandbox_replays(self):
        """重新整理精選對局清單並選最新一局顯示開局。

        Step112B：保留完整清單於 _sandbox_replays_all，
        顯示清單 _sandbox_replays 套用目前篩選條件。
        """
        try:
            info = load_sandbox_replays(
                self.base_dir, self._selected_sandbox_mode())
        except Exception as e:
            info = {"exists": False, "replays": [],
                    "text": f"對局回放讀取失敗：{e}"}
        replays = info.get("replays") or []
        self._sandbox_replays_all = replays
        replays = apply_replay_filter(
            replays, getattr(self, "_replay_filter", None) or {})
        self._sandbox_replays = replays
        selector = getattr(self, "sandbox_replay_selector", None)
        if selector is not None and QComboBox is not None:
            self._populating_replays = True
            try:
                selector.clear()
                if not replays:
                    selector.addItem(
                        "（尚無回放，按現場推演一局）", -1)
                for index, replay in enumerate(replays):
                    from sandbox_replay import format_replay_label
                    label = format_replay_label(replay)
                    try:
                        selector.addItem(label, index)
                    except Exception:
                        selector.addItem(label)
                try:
                    selector.setCurrentIndex(0)
                except Exception:
                    pass
            except Exception:
                pass
            finally:
                self._populating_replays = False
        self._sandbox_replay = replays[0] if replays else None
        self._sandbox_replay_index = -1
        self._show_sandbox_replay_step()
        self._update_replay_summary_box()
        return info

    # -- Step112B 回放檢核：篩選 / 跳轉 / 摘要 / 時間線 -----------
    def _read_replay_filter(self) -> dict:
        """讀回放篩選列輸入（純讀 widget；非法數字視為未填）。"""
        outcome = None
        widget = getattr(self, "sandbox_replay_filter_outcome", None)
        if widget is not None:
            current_data = getattr(widget, "currentData", None)
            if callable(current_data):
                try:
                    outcome = current_data()
                except Exception:
                    outcome = None
            if outcome is None:
                text = getattr(widget, "text", None)
                if callable(text):
                    try:
                        outcome = text()
                    except Exception:
                        outcome = None
            outcome = normalize_replay_outcome_filter(outcome)

        def _line(attr):
            w = getattr(self, attr, None)
            text = getattr(w, "text", None)
            if callable(text):
                try:
                    return text()
                except Exception:
                    return ""
            return ""

        return {
            "outcome": outcome,
            "agent": _line("sandbox_replay_filter_agent").strip(),
            "min_turns": _filter_int(
                _line("sandbox_replay_filter_min_turns")),
            "max_turns": _filter_int(
                _line("sandbox_replay_filter_max_turns")),
            "date": _line("sandbox_replay_filter_date").strip(),
        }

    def _on_apply_replay_filter(self):
        """套用篩選：記住條件並重新整理回放清單。"""
        self._replay_filter = self._read_replay_filter()
        return self.refresh_sandbox_replays()

    def _on_clear_replay_filter(self):
        """清除篩選：清空輸入、還原全部回放。"""
        for attr in ("sandbox_replay_filter_agent",
                     "sandbox_replay_filter_min_turns",
                     "sandbox_replay_filter_max_turns",
                     "sandbox_replay_filter_date"):
            widget = getattr(self, attr, None)
            set_text = getattr(widget, "setText", None)
            if callable(set_text):
                try:
                    set_text("")
                except Exception:
                    pass
        combo = getattr(self, "sandbox_replay_filter_outcome", None)
        set_index = getattr(combo, "setCurrentIndex", None)
        if callable(set_index):
            try:
                set_index(0)
            except Exception:
                pass
        else:
            set_text = getattr(combo, "setText", None)
            if callable(set_text):
                try:
                    set_text("")
                except Exception:
                    pass
        self._replay_filter = {}
        return self.refresh_sandbox_replays()

    def _on_sandbox_replay_jump(self):
        """跳至指定步數：輸入框數字 1..N（0=開局），超界夾住。"""
        widget = getattr(self, "sandbox_replay_jump_input", None)
        text = getattr(widget, "text", None)
        raw = ""
        if callable(text):
            try:
                raw = text()
            except Exception:
                raw = ""
        return self._jump_sandbox_replay_to(_filter_int(raw))

    def _replay_for_jump(self):
        """跳轉用目前對局：未選取時取下拉選取者；皆無時在
        明細框明示並回 None（步數／回合兩種跳轉共用）。"""
        replay = getattr(self, "_sandbox_replay", None)
        if replay is None:
            replay = self._selected_sandbox_replay()
            self._sandbox_replay = replay
        if replay is None:
            self.sandbox_replay_box.setPlainText(
                "尚無對局展示：按「現場推演一局」即時展示"
                "訓練成果，或開啟推演中記錄精選回放。")
            self._render_sandbox_board(None)
            return None
        return replay

    def _jump_sandbox_replay_to(self, step_no):
        """跳至第 step_no 步（1-based；0 或 None=開局；超界夾住）。"""
        self._stop_replay_autoplay()
        replay = self._replay_for_jump()
        if replay is None:
            return None
        steps = replay.get("steps") or []
        if step_no is None or int(step_no) <= 0:
            index = -1
        else:
            index = min(int(step_no) - 1, len(steps) - 1)
        self._sandbox_replay_index = index
        return self._show_sandbox_replay_step()

    def _on_sandbox_replay_jump_to_turn(self):
        """跳至指定回合：輸入框數字（回合號），超界夾住並提示。"""
        widget = getattr(self, "sandbox_replay_jump_turn_input", None)
        text = getattr(widget, "text", None)
        raw = ""
        if callable(text):
            try:
                raw = text()
            except Exception:
                raw = ""
        return self._jump_sandbox_replay_to_turn(_filter_int(raw))

    def _jump_sandbox_replay_to_turn(self, turn_no):
        """跳至第 turn_no 回合的第一步（Step114 D，P1-4）。

        委派 replay_query.jump_to_turn：turn<=開局回合回開局；
        超出最後回合回最後一步並在位置列提示已夾住；非數字
        （None）視為開局，與「跳至該步」一致。
        """
        self._stop_replay_autoplay()
        replay = self._replay_for_jump()
        if replay is None:
            return None
        from replay_query import jump_to_turn, replay_turn_map
        index = jump_to_turn(replay, turn_no)
        note = None
        if turn_no is not None:
            mapping = replay_turn_map(replay)
            last_turn = mapping[-1]["turn"] if mapping else None
            if last_turn is not None and int(turn_no) > last_turn:
                note = (f"（第 {turn_no} 回合超出範圍，"
                        f"已跳至最後回合 {last_turn}）")
        self._sandbox_replay_index = index
        result = self._show_sandbox_replay_step()
        if note:
            label = getattr(self, "sandbox_replay_position_label",
                            None)
            if label is not None:
                try:
                    label.setText(label.text() + note)
                except Exception:
                    pass
        return result

    def _on_export_sandbox_replay(self, fmt="json"):
        """匯出本局回放（Step114 D，P1-3）：檔案對話框選存檔
        位置，內容與 replay_query.export 函式一致；成功／
        失敗顯示於明細框；取消對話框則不動作。"""
        replay = getattr(self, "_sandbox_replay", None)
        if replay is None:
            replay = self._selected_sandbox_replay()
            self._sandbox_replay = replay
        box = getattr(self, "sandbox_replay_box", None)
        if replay is None:
            if box is not None:
                box.setPlainText(
                    "尚無對局可匯出：請先選取或現場推演一局。")
            return None
        suffix = "txt" if fmt == "text" else "json"
        default_name = ("replay_"
                        f"{replay.get('id') or 'showcase'}.{suffix}")
        start_dir = os.path.join(self.base_dir, "data", default_name)
        caption = "匯出本局回放"
        file_filter = ("文字 (*.txt);;JSON (*.json)"
                       if fmt == "text"
                       else "JSON (*.json);;文字 (*.txt)")
        try:
            result = QFileDialog.getSaveFileName(
                self, caption, start_dir, file_filter)
        except Exception:
            result = None
        if isinstance(result, tuple):
            chosen = result[0] if result else None
        elif isinstance(result, str):
            chosen = result
        else:
            chosen = None
        if not chosen:
            return None
        _ok, message = export_replay_to_path(replay, chosen, fmt=fmt)
        if box is not None:
            box.setPlainText(message)
        return _ok

    def _update_replay_summary_box(self):
        """單局摘要 + 篩選後回放統計（檢核用文字框）。"""
        box = getattr(self, "sandbox_replay_summary_box", None)
        if box is None:
            return None
        replays = getattr(self, "_sandbox_replays", []) or []
        replay = getattr(self, "_sandbox_replay", None)
        try:
            stats_text = format_replay_stats(replays)
        except Exception:
            stats_text = "回放統計：尚無回放（無資料）"
        parts = [stats_text]
        if replay is not None:
            parts.append("")
            parts.append(format_replay_match_summary(replay))
        box.setPlainText("\n".join(parts))
        return None

    def _update_replay_timeline_box(self):
        """事件時間線文字框（目前步標 ▶）。"""
        box = getattr(self, "sandbox_replay_timeline_box", None)
        if box is None:
            return None
        replay = getattr(self, "_sandbox_replay", None)
        index = int(getattr(self, "_sandbox_replay_index", -1))
        if replay is None:
            box.setPlainText("事件時間線：尚無回放（無資料）")
            return None
        box.setPlainText(format_replay_timeline(replay, index))
        return None

    def _selected_sandbox_replay(self):
        selector = getattr(self, "sandbox_replay_selector", None)
        replays = getattr(self, "_sandbox_replays", []) or []
        if selector is not None and QComboBox is not None:
            index = None
            current_data = getattr(selector, "currentData", None)
            if callable(current_data):
                try:
                    index = current_data()
                except Exception:
                    index = None
            if not isinstance(index, int) or isinstance(index, bool):
                current_index = getattr(selector, "currentIndex", None)
                if callable(current_index):
                    try:
                        index = current_index()
                    except Exception:
                        index = None
            if isinstance(index, int) and 0 <= index < len(replays):
                return replays[index]
            return None
        text = selector.text().strip() if selector is not None else ""
        for replay in replays:
            if replay.get("id") == text:
                return replay
        return replays[0] if replays else None

    def _on_sandbox_replay_selected(self, *_args):
        if getattr(self, "_populating_replays", False):
            return
        replay = self._selected_sandbox_replay()
        if replay is None:
            return
        self._sandbox_replay = replay
        self._sandbox_replay_index = -1
        self._show_sandbox_replay_step()

    def _on_sandbox_replay_step(self, delta):
        """逐步回放：delta -1/+1 上/下一步，極值跳開局/結局。"""
        self._stop_replay_autoplay()
        replay = getattr(self, "_sandbox_replay", None)
        if replay is None:
            replay = self._selected_sandbox_replay()
            self._sandbox_replay = replay
        if replay is None:
            self.sandbox_replay_box.setPlainText(
                "尚無對局展示：按「現場推演一局」即時展示"
                "訓練成果，或開啟推演中記錄精選回放。")
            self._render_sandbox_board(None)
            return None
        steps = replay.get("steps") or []
        index = int(getattr(self, "_sandbox_replay_index", -1))
        index = max(-1, min(index + int(delta), len(steps) - 1))
        self._sandbox_replay_index = index
        return self._show_sandbox_replay_step()

    # -- Step62 仿遊戲畫面戰場面板 ----------------------------------
    @staticmethod
    def _leader_bar_text(player) -> str:
        text = (
            f"{'▶ ' if player.get('active') else ''}"
            f"{player.get('name')}（{player.get('order_label')}）"
            f"　血量 {player.get('hp')}"
            f"　PP {player.get('pp_pips')} "
            f"{player.get('cur_pp')}/{player.get('max_pp')}"
            f"{' ' + player['extra_pp_label'] if player.get('extra_pp_label') else ''}"
            f"　EP {player.get('ep_pips')}"
            f" SEP {player.get('sep_pips')}"
            f"　牌庫 {player.get('deck_count')}"
            f"・墓地 {player.get('graveyard')}"
            f"・手牌 {player.get('hand_count')}")
        if player.get("counters_text"):
            text += f"　{player['counters_text']}"
        return text

    @staticmethod
    def _follower_card_text(follower) -> str:
        hp = follower.get("hp")
        if follower.get("damaged"):
            hp = f"{hp}/{follower.get('max_hp')}"
        # Step162：場上從者明示體質 ⚔攻 ♥血（受傷顯示現血/上限）
        text = (f"{follower.get('short_name')}\n"
                f"⚔{follower.get('atk')} ♥{hp}")
        if follower.get("keywords"):
            text += " " + "・".join(follower["keywords"])
        return text

    @staticmethod
    def _hand_card_text(card) -> str:
        # 線JR255：有爆能分支標門檻（0費・爆能1），不只標基礎費
        # 線LC255：降費/增費標有效費+原費對照（2費（原8費・
        # 降費）），結晶/激奏標替代費；view 已給 cost_label
        # 直接用，舊 view 以欄位推算。長標籤獨立一行、卡名
        # 次行，避免同行擠壓裁切（手牌列高72容三行）。
        _cost = card.get("cost_label")
        if not _cost:
            _printed = card.get("original_cost", card.get("cost"))
            _eff = card.get("effective_cost", _printed)
            try:
                _printed, _eff = int(_printed), int(_eff)
            except (TypeError, ValueError):
                _printed = _eff = card.get("cost")
            if isinstance(_eff, int) and isinstance(_printed, int) \
                    and _eff != _printed:
                _kind = "降費" if _eff < _printed else "增費"
                _cost = f"{_eff}費（原{_printed}費・{_kind}）"
            else:
                _cost = f"{_eff}費"
            _tiers = card.get("enhance_tiers") or []
            if _tiers:
                _cost += "・爆能" + "/".join(str(t) for t in _tiers)
            _alt = card.get("alt_form") or {}
            if isinstance(_alt, dict) and _alt.get("kind") in (
                    "crystallize", "accelerate"):
                _cost += ("・結晶" if _alt["kind"] == "crystallize"
                          else "・激奏") + str(_alt.get("cost"))
        if "（原" in str(_cost):
            text = f"{_cost}\n{card.get('short_name')}"
        else:
            text = f"{_cost} {card.get('short_name')}"
        # Step162：從者手牌必標體質（攻/血）；stats_text 缺席
        # 時以 atk/hp 欄位補（舊 view model 相容）。
        # 線L254：體值只認從者——法術/護符即使舊 view 帶
        # 佔位 stats_text（如 1/1）也不顯示，改標類型；
        # 護符另標倒數。
        is_follower = card.get("type_label") == "從者"
        stats = (card.get("stats_text") or
                 f"{card.get('atk')}/{card.get('hp')}") \
            if is_follower else ""
        if stats and "/" in stats:
            text += f"\n⚔{stats.split('/')[0]} ♥{stats.split('/')[1]}"
        elif card.get("type_label"):
            text += f"\n{card['type_label']}"
            if card.get("countdown") is not None:
                text += f"（倒數 {card['countdown']}）"
        return text

    def _board_label(self, text, object_name, tooltip=None,
                     collect=True, fixed_height=None,
                     no_wrap=False):
        label = QLabel(text)
        label.setObjectName(object_name)
        if fixed_height:
            try:
                label.setFixedHeight(int(fixed_height))
            except Exception:
                pass
        try:
            # 線KT255：信仰/紋章標籤不換行，寬度依內容，
            # 防「信仰：古老天劍‧伊」截斷看不到信仰值
            label.setWordWrap(not no_wrap)
        except Exception:
            pass
        try:
            # 線BA255：最小高依實際字型行距（DPI/字型替代安全），
            # 防固定列高/版面壓縮裁掉卡名第二行或體質行
            _min_h = replay_label_min_height(
                text, label.fontMetrics().lineSpacing(),
                object_name)
            if _min_h > 0:
                label.setMinimumHeight(_min_h)
        except Exception:
            pass  # stub/舊 Qt 無 fontMetrics 時維持 sizeHint
        if tooltip:
            try:
                label.setToolTip(tooltip)
            except Exception:
                pass
        if collect:
            self._sandbox_board_texts.append(text)
        return label

    def _clear_sandbox_board(self, layout=None):
        if layout is None:
            layout = getattr(self, "_sandbox_board_layout", None)
            self._sandbox_board_texts = []
        if layout is None:
            return
        try:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget() if item is not None else None
                if widget is not None:
                    widget.deleteLater()
                elif item is not None and item.layout() is not None:
                    sub = item.layout()
                    while sub.count():
                        sub_item = sub.takeAt(0)
                        sub_widget = (sub_item.widget()
                                      if sub_item is not None
                                      else None)
                        if sub_widget is not None:
                            sub_widget.deleteLater()
        except Exception:
            pass  # stub layout 無 count/takeAt 時略過清除

    def _anim_zone_style(self, zone_name, player_index, index,
                         default):
        """Step76 動畫影格：此格是否為高亮來源/目標/血量變化。"""
        frame = getattr(self, "_replay_anim_frame", None)
        if not frame:
            return default
        # Step160：場面變化/抽牌凸顯（進場/變化亮橘框，
        # 抽到的新手牌亮藍底金框）
        for change in frame.get("changes") or []:
            if (change.get("zone") == zone_name
                    and change.get("player") == player_index
                    and change.get("index") == index
                    and change.get("kind") != "left"):
                if zone_name == "hand":
                    return ("handCardCostChanged"
                            if change.get("kind")
                            == "cost_changed"
                            else "handCardDrawn")
                if zone_name == "amulet":
                    return "amuletCardChanged"
                return "followerCardChanged"
        for delta in frame.get("hp_deltas") or []:
            if (zone_name == "leader"
                    and delta.get("player") == player_index):
                return ("leaderBarHit" if delta.get("kind") == "damage"
                        else "leaderBarHeal")
        highlight = frame.get("highlight") or {}
        if highlight.get("kind") == "play" and zone_name == "hand":
            return default  # 打出的牌已離手，只亮目標
        for role in ("source", "target"):
            spot = highlight.get(role) or {}
            if (spot.get("zone") == zone_name
                    and spot.get("player") == player_index
                    and spot.get("index") == index):
                if highlight.get("kind") in ("evolve",
                                             "super_evolve"):
                    return "followerCardEvolve"
                if highlight.get("kind") == "attack" \
                        and zone_name == "board":
                    return ("followerCardAttacker"
                            if role == "source"
                            else "followerCardTarget")
                return ("handCardHighlight" if zone_name == "hand"
                        else "followerCardHighlight"
                        if zone_name == "board" else "leaderBarHit"
                        if role == "target" else "leaderBarActive")
        return default

    @staticmethod
    def _amulet_text(amulet) -> str:
        """護符顯示文字（Step112B，A 線 view model 欄位）：
        倒數為 None 表示無倒數，不顯示、不捏造。線B254：
        證據護符標剩餘證據數（evidence 為 None 不顯示）。"""
        amulet = amulet or {}
        text = (amulet.get("short_name") or amulet.get("name")
                or "護符")
        # 線L254：倒數/證據/土印攜帶數一併標在場上護符
        # （如神域的物證（證據 3）），不必只看主戰者計數器。
        parts = []
        if amulet.get("countdown") is not None:
            parts.append(f"倒數 {amulet['countdown']}")
        if amulet.get("evidence") is not None:
            parts.append(f"證據 {amulet['evidence']}")
        if amulet.get("earth_sigils") is not None:
            parts.append(f"土印 {amulet['earth_sigils']}")
        if parts:
            text += f"（{'、'.join(parts)}）"
        return text

    @staticmethod
    def _emblem_text(emblem) -> str:
        """紋章顯示文字（Step112B，A 線 view model 欄位）：
        倒數為 None 表示無倒數，不顯示、不捏造。

        線F253：回傳裸名（呼叫端組「紋章：」標籤）；sim
        name 已含單層前綴、舊回放甚至雙層，重複去除，
        否則畫面出現「紋章：紋章：X」。"""
        emblem = emblem or {}
        # 線JZ255：信仰不是紋章，標「信仰：名稱（信仰值 N）」
        if emblem.get("is_faith") or str(
                emblem.get("name") or "").startswith(
                ("信仰：", "紋章：信仰：")):
            text = str(emblem.get("short_name")
                       or emblem.get("name") or "信仰").strip()
            while text.startswith("紋章："):
                text = text[len("紋章："):].strip()
            # 線KA255：剝除既有信仰值尾巴（含舊截斷殘段
            # 「（信仰…」），只組一次，避免重複標示
            text = text.split("（信仰")[0].split("（值")[0].strip()
            if text.startswith("信仰："):
                text = text[len("信仰："):].strip()
            elif text.startswith("信仰"):
                text = text[len("信仰"):].strip("： ")
            if not text:
                text = "信仰"
            text = "信仰：" + text
            if emblem.get("faith_value") is not None:
                text += f"（信仰值 {emblem['faith_value']}）"
            return text
        text = str(emblem.get("short_name")
                   or emblem.get("name") or "紋章").strip()
        while text.startswith("紋章："):
            text = text[len("紋章："):].strip()
        if not text:
            text = "紋章"
        countdown = emblem.get("countdown")
        if countdown is not None:
            text += f"（倒數 {countdown}）"
        return text

    def _add_player_rows(self, player, hand_first, layout=None,
                         fixed_rows=False):
        """一方版面列：主戰者列/手牌列/場面列（順序依上下方）。
        Step119：layout 可傳彈窗版面，共用同一繪製。"""
        collect = layout is None
        if layout is None:
            layout = self._sandbox_board_layout
        leader_text = self._leader_bar_text(player)
        frame = getattr(self, "_replay_anim_frame", None)
        for delta in (frame or {}).get("hp_deltas") or []:
            if delta.get("player") == player.get("index"):
                leader_text += f"　{delta.get('text')}"
        leader = self._board_label(
            leader_text,
            self._anim_zone_style(
                "leader", player.get("index"), None,
                "leaderBarActive" if player.get("active")
                else "leaderBar"), collect=collect,
            fixed_height=(REPLAY_BOARD_ROW_HEIGHTS["leader"]
                          if fixed_rows else None))
        hand_row = QHBoxLayout()
        if player.get("hand"):
            for hand_index, card in enumerate(player["hand"]):
                hand_row.addWidget(self._board_label(
                    self._hand_card_text(card),
                    self._anim_zone_style(
                        "hand", player.get("index"), hand_index,
                        "handCardPlayable" if card.get("playable")
                        else "handCard"),
                    tooltip=card.get("name"), collect=collect))
        else:
            hand_row.addWidget(self._board_label(
                "（無手牌）", "boardDelta", collect=collect))
        try:
            hand_row.addStretch(1)
        except Exception:
            pass
        board_row = QHBoxLayout()
        for board_index, follower in enumerate(
                player.get("board") or []):
            ready = (player.get("active")
                     and follower.get("can_attack"))
            board_row.addWidget(self._board_label(
                self._follower_card_text(follower),
                self._anim_zone_style(
                    "board", player.get("index"), board_index,
                    "followerCardReady" if ready
                    else "followerCard"),
                tooltip=follower.get("name"), collect=collect))
        # Step133 護符與從者共用5格，同列顯示不另佔一列
        for amulet_index, amulet in enumerate(
                player.get("amulets") or []):
            board_row.addWidget(self._board_label(
                "護符：" + self._amulet_text(amulet),
                self._anim_zone_style(
                    "amulet", player.get("index"), amulet_index,
                    "amuletCard"),
                tooltip=amulet.get("name"), collect=collect))
        for _ in range(int(player.get("empty_slots") or 0)):
            board_row.addWidget(self._board_label(
                "・", "emptySlot", collect=collect))
        # Step112B：護符／紋章列（A 線 view model 欄位；舊快照
        # 無此鍵時為空列，不顯示、不補假資料），緊貼場面列。
        extra_row = None
        amulets = player.get("amulets") or []
        emblems = player.get("emblems") or []
        # 線AJ254：固定列高模式紋章列恆存在（無紋章預留空列），
        # 紋章增減不再推擠上下列。
        if emblems or fixed_rows:
            extra_row = QHBoxLayout()
            for emblem in emblems:
                _etext = self._emblem_text(emblem)
                extra_row.addWidget(self._board_label(
                    # 線F253：無名紋章只顯示「紋章」，不組雙標籤
                    _etext if _etext == "紋章" or
                    _etext.startswith("信仰")
                    else "紋章：" + _etext,
                    "emblemCard", tooltip=emblem.get("name"),
                    collect=collect, no_wrap=True))
            if not emblems:
                extra_row.addWidget(self._board_label(
                    "", "boardDelta", collect=collect))
            try:
                extra_row.addStretch(1)
            except Exception:
                pass
        rows = ([leader, hand_row, board_row] if hand_first
                else [board_row, hand_row, leader])
        if extra_row is not None:
            if hand_first:
                rows.append(extra_row)
            else:
                rows.insert(1, extra_row)
        row_heights = ([REPLAY_BOARD_ROW_HEIGHTS["leader"],
                        REPLAY_BOARD_ROW_HEIGHTS["hand"],
                        REPLAY_BOARD_ROW_HEIGHTS["board"]]
                       if hand_first else
                       [REPLAY_BOARD_ROW_HEIGHTS["board"],
                        REPLAY_BOARD_ROW_HEIGHTS["hand"],
                        REPLAY_BOARD_ROW_HEIGHTS["leader"]])
        if extra_row is not None:
            row_heights.insert(
                len(row_heights) if hand_first else 1,
                REPLAY_BOARD_ROW_HEIGHTS["emblem"])
        for row, height in zip(rows, row_heights):
            if isinstance(row, QHBoxLayout):
                if fixed_rows and QWidget is not None:
                    holder = QWidget()
                    try:
                        holder.setFixedHeight(height)
                        holder.setLayout(row)
                    except Exception:
                        pass
                    layout.addWidget(holder)
                else:
                    layout.addLayout(row)
            else:
                layout.addWidget(row)

    def _render_sandbox_board(self, view, message=None,
                              layout=None, fixed_rows=False):
        """繪製仿遊戲畫面：對手在上、我方在下，重要訊息即可。

        view 為 sandbox_replay.replay_board_view() 結果；
        None/empty 時顯示 message 佔位（尚無回放/推演中）。
        """
        collect = layout is None
        if layout is None:
            if getattr(self, "_sandbox_board_layout", None) is None:
                return None
            layout = self._sandbox_board_layout
            self._sandbox_board_view = view
        self._clear_sandbox_board(layout)
        if not view or view.get("empty"):
            layout.addWidget(self._board_label(
                message or "尚無對局展示：按「現場推演一局」"
                           "即時打一局展示訓練成果。",
                "boardEmpty", collect=collect))
            return view
        _fh = (lambda key: REPLAY_BOARD_ROW_HEIGHTS[key]
               if fixed_rows else None)
        layout.addWidget(self._board_label(
            f"{view.get('title')}｜回合 {view.get('turn')}"
            f"｜{view.get('position_text')}", "boardTitle",
            collect=collect, fixed_height=_fh("title")))
        action = str(view.get("action_text") or "")
        if view.get("finished"):
            action += f"｜對局結束，勝者：{view.get('winner_name')}"
        layout.addWidget(self._board_label(
            action, "boardAction", collect=collect,
            fixed_height=_fh("action")))
        frame = getattr(self, "_replay_anim_frame", None)
        # 線AJ254：banner 列恆預留（無 banner 空列），動畫影格
        # 出現/消失不再推擠戰場。
        if frame and frame.get("banner"):
            layout.addWidget(self._board_label(
                frame["banner"], "boardBanner", collect=collect,
                fixed_height=_fh("banner")))
        elif fixed_rows:
            layout.addWidget(self._board_label(
                "", "boardDelta", collect=collect,
                fixed_height=_fh("banner")))
        # Step143：開局留換分列展示（雙方起手/保留/換掉/換入）
        if view.get("mulligan_rows"):
            for _row in view["mulligan_rows"]:
                layout.addWidget(self._board_label(
                    _row, "boardMulligan", collect=collect,
                    fixed_height=_fh("delta")))
            if fixed_rows and len(view["mulligan_rows"]) < 2:
                layout.addWidget(self._board_label(
                    "", "boardDelta", collect=collect,
                    fixed_height=_fh("delta")))
        elif view.get("delta_text") or fixed_rows:
            layout.addWidget(self._board_label(
                view.get("delta_text") or "", "boardDelta",
                collect=collect, fixed_height=_fh("delta")))
            if fixed_rows:
                # 與開局留換 2 列等高預留，步進不跳
                layout.addWidget(self._board_label(
                    "", "boardDelta", collect=collect,
                    fixed_height=_fh("delta")))
        self._add_player_rows(view["top"], hand_first=True,
                              layout=layout, fixed_rows=fixed_rows)
        active_name = ("top" if view["top"].get("active")
                       else "bottom")
        _link = (frame or {}).get("link") or {}
        if _link.get("text"):
            # 線MD255：互攻/打主戰者/指定/融合連接線
            # （戰場中央列，長動畫期間持續顯示查bug）
            layout.addWidget(self._board_label(
                _link["text"], "boardAttackLink",
                collect=collect, fixed_height=_fh("center")))
        else:
            layout.addWidget(self._board_label(
                "▲ 對手行動中 ───── 戰場 ─────"
                if active_name == "top" else
                "───── 戰場 ───── ▼ 我方行動中", "boardCenter",
                collect=collect, fixed_height=_fh("center")))
        self._add_player_rows(view["bottom"], hand_first=False,
                              layout=layout, fixed_rows=fixed_rows)
        return view

    # -- Step119 倍速/彈窗 --------------------------------------
    def _replay_speed_combo_widget(self):
        """倍速下拉（0.5/1/1.5/2/4x）；缺 QComboBox 退回按鈕輪替。"""
        from sandbox_replay import REPLAY_SPEEDS
        if QComboBox is not None:
            combo = QComboBox()
            for speed in REPLAY_SPEEDS:
                label = f"{speed:g}x"
                try:
                    combo.addItem(label, speed)
                except Exception:
                    combo.addItem(label)
            try:
                combo.setCurrentIndex(
                    list(REPLAY_SPEEDS).index(1.0))
                combo.currentIndexChanged.connect(
                    self._on_replay_speed_changed)
            except Exception:
                pass
            return combo
        btn = QPushButton("倍速 1x")
        btn.clicked.connect(
            lambda checked=False: self._cycle_replay_speed())
        return btn

    def _cycle_replay_speed(self):
        from sandbox_replay import REPLAY_SPEEDS
        speeds = list(REPLAY_SPEEDS)
        cur = getattr(self, "_replay_speed", 1.0)
        nxt = speeds[(speeds.index(cur) + 1) % len(speeds)] \
            if cur in speeds else 1.0
        self._set_replay_speed(nxt)
        return nxt

    def _on_replay_speed_changed(self, *_args):
        combo = getattr(self, "sandbox_replay_speed_combo", None)
        speed = None
        data = getattr(combo, "currentData", None)
        if callable(data):
            try:
                speed = data()
            except Exception:
                speed = None
        if speed is None:
            text = getattr(combo, "currentText", None)
            if callable(text):
                try:
                    speed = float(str(text()).rstrip("x"))
                except Exception:
                    speed = None
        return self._set_replay_speed(speed)

    def _set_replay_speed(self, speed):
        """設定倍速並同步內嵌/彈窗下拉；播放中下一個間隔生效。"""
        from sandbox_replay import (REPLAY_SPEEDS,
                                    normalize_replay_speed)
        self._replay_speed = normalize_replay_speed(speed)
        for combo in (getattr(self, "sandbox_replay_speed_combo",
                              None),
                      getattr(getattr(self, "_replay_popup", None),
                              "speed_combo", None)):
            if combo is None:
                continue
            try:
                combo.setCurrentIndex(
                    list(REPLAY_SPEEDS).index(self._replay_speed))
            except Exception:
                try:
                    combo.setText(f"倍速 {self._replay_speed:g}x")
                except Exception:
                    pass
        # 線BI255：播放中改倍速立即以新間隔重啟計時
        if getattr(self, "_replay_autoplay", False):
            timer = self.__dict__.get("_replay_timer")
            if timer is not None:
                try:
                    from sandbox_replay import autoplay_interval_ms
                    timer.start(autoplay_interval_ms(
                        self._replay_speed))
                except Exception:
                    pass
        return self._replay_speed

    def _open_replay_popup(self):
        """開啟額外大彈窗播放目前回放（獨立 QDialog）。"""
        self._stop_replay_autoplay()
        replay = getattr(self, "_sandbox_replay", None)
        if replay is None:
            replay = self._selected_sandbox_replay()
            self._sandbox_replay = replay
        if replay is None:
            box = getattr(self, "sandbox_replay_box", None)
            if box is not None:
                box.setPlainText(
                    "尚無對局展示：先現場推演一局或選取"
                    "精選對局，再開彈窗播放。")
            return None
        if QDialog is None:
            box = getattr(self, "sandbox_replay_box", None)
            if box is not None:
                box.setPlainText("彈窗不可用：目前環境無 QDialog。")
            return None
        popup = getattr(self, "_replay_popup", None)
        if popup is not None:
            try:
                popup.close()
            except Exception:
                pass
        popup = ReplayPlayerDialog(
            self, replay,
            index=int(getattr(self, "_sandbox_replay_index", -1)),
            speed=getattr(self, "_replay_speed", 1.0))
        self._replay_popup = popup
        try:
            popup.show()
            popup.raise_()
        except Exception:
            pass
        return popup

    # -- Step76 回放動畫/自動播放 --------------------------------
    def _stop_replay_autoplay(self):
        self._replay_autoplay = False
        # 線BI255：取消未播完動畫影格（舊 singleShot 覆蓋）
        self._replay_anim_gen = self.__dict__.get(
            "_replay_anim_gen", 0) + 1
        self._replay_anim_frame = None
        timer = self.__dict__.get("_replay_timer")
        stop = getattr(timer, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass
        btn = getattr(self, "sandbox_replay_play_btn", None)
        if btn is not None:
            try:
                btn.setText("▶ 播放")
            except Exception:
                pass

    def _toggle_replay_autoplay(self):
        """播放/暫停：每步先播高亮影格再定格，結局自動停。"""
        if getattr(self, "_replay_autoplay", False):
            self._stop_replay_autoplay()
            return False
        replay = getattr(self, "_sandbox_replay", None)
        if replay is None:
            replay = self._selected_sandbox_replay()
            self._sandbox_replay = replay
        if replay is None:
            return False
        steps = replay.get("steps") or []
        if int(getattr(self, "_sandbox_replay_index", -1)) \
                >= len(steps) - 1:
            self._sandbox_replay_index = -1  # 結局重播
        self._replay_autoplay = True
        btn = getattr(self, "sandbox_replay_play_btn", None)
        if btn is not None:
            try:
                btn.setText("⏸ 暫停")
            except Exception:
                pass
        self._advance_replay_autoplay()
        return True

    def _advance_replay_autoplay(self):
        if not getattr(self, "_replay_autoplay", False):
            return
        replay = getattr(self, "_sandbox_replay", None)
        steps = (replay or {}).get("steps") or []
        index = int(getattr(self, "_sandbox_replay_index", -1)) + 1
        if index >= len(steps):
            self._stop_replay_autoplay()
            return
        self._sandbox_replay_index = index
        self._show_sandbox_replay_step()
        if index >= len(steps) - 1:
            self._stop_replay_autoplay()
            return
        from sandbox_replay import (animation_frames,
                                    animation_total_ms,
                                    autoplay_interval_ms)
        if QTimer is not None:
            timer = self.__dict__.get("_replay_timer")
            if timer is None:
                timer = QTimer(self)
                timer.setSingleShot(True)
                timer.timeout.connect(self._advance_replay_autoplay)
                self._replay_timer = timer
            _speed = getattr(self, "_replay_speed", 1.0)
            timer.start(max(
                autoplay_interval_ms(_speed),
                animation_total_ms(animation_frames(
                    replay, index), _speed) + 300))

    def _play_step_animation(self, replay, index):
        """依序套用影格（highlight→impact→settle）；無 QTimer
        或 stub 環境直接定格，不阻塞逐步檢視。"""
        from sandbox_replay import (animation_frames,
                                    replay_board_view,
                                    scaled_animation_ms)
        frames = animation_frames(replay, index)
        self._replay_anim_frame = None
        # 線BI255：世代標記，快速步進後舊影格丟棄不覆蓋
        self._replay_anim_gen = self.__dict__.get(
            "_replay_anim_gen", 0) + 1
        gen = self._replay_anim_gen
        if not frames or QTimer is None:
            return frames
        view = replay_board_view(replay, index)

        def apply_frame(pos):
            if gen != self.__dict__.get("_replay_anim_gen"):
                return
            if pos >= len(frames):
                self._replay_anim_frame = None
                return
            frame = frames[pos]
            self._replay_anim_frame = (
                None if frame["phase"] == "settle" else frame)
            self._render_sandbox_board(view)
            if frame["duration_ms"] > 0:
                QTimer.singleShot(
                    scaled_animation_ms(
                        frame["duration_ms"],
                        getattr(self, "_replay_speed", 1.0)),
                    lambda: apply_frame(pos + 1))

        try:
            apply_frame(0)
        except Exception:
            self._replay_anim_frame = None
            self._render_sandbox_board(view)
        return frames

    def _show_sandbox_replay_step(self):
        replay = getattr(self, "_sandbox_replay", None)
        box = getattr(self, "sandbox_replay_box", None)
        label = getattr(self, "sandbox_replay_position_label", None)
        if replay is None:
            if box is not None:
                box.setPlainText(
                    "尚無對局展示：推演中預設不錄製；按"
                    "「現場推演一局」即時打一局展示訓練"
                    "成果，再逐步回放。")
            self._render_sandbox_board(None)
            if label is not None:
                label.setText("尚無回放")
            self._update_replay_summary_box()
            self._update_replay_timeline_box()
            return None
        from sandbox_replay import format_replay_step, replay_board_view
        index = int(getattr(self, "_sandbox_replay_index", -1))
        text = format_replay_step(replay, index)
        if box is not None:
            box.setPlainText(text)
        # Step62 主展示：仿遊戲畫面戰場面板；Step76 先播動畫影格
        self._render_sandbox_board(replay_board_view(replay, index))
        self._play_step_animation(replay, index)
        if label is not None:
            total = len(replay.get("steps") or [])
            try:
                from sandbox_replay import replay_control_state
                state = replay_control_state(index, total)
                label.setText(state["position_text"])
                # 線BI255：邊界停用步進鈕，免無回饋點擊
                for name, enabled in (
                        ("sandbox_replay_prev_btn",
                         state["prev_enabled"]),
                        ("sandbox_replay_start_btn",
                         state["prev_enabled"]),
                        ("sandbox_replay_rewind_btn",
                         state["prev_enabled"]),
                        ("sandbox_replay_next_btn",
                         state["next_enabled"]),
                        ("sandbox_replay_end_btn",
                         state["next_enabled"]),
                        ("sandbox_replay_ffwd_btn",
                         state["next_enabled"]),
                        ("sandbox_replay_play_btn",
                         state["play_enabled"])):
                    btn = getattr(self, name, None)
                    if btn is not None:
                        btn.setEnabled(enabled)
            except Exception:
                label.setText("開局" if index < 0
                              else f"第 {index + 1}/{total} 步")
        self._update_replay_summary_box()
        self._update_replay_timeline_box()
        return text

    def refresh_sandbox(self, sync_agents_input=True,
                        include_replays=True,
                        skip_if_unchanged=False):
        """重新整理沙盒排行榜表格（讀既有狀態，不建立新族群）。

        sync_agents_input=False（自動刷新）不覆寫使用者
        正在輸入的每職業 AI 數量；include_replays=False
        跳過回放清單（自動刷新減輕負擔）。Step69：
        skip_if_unchanged（自動刷新）時狀態檔 mtime/大小
        未變就跳過重讀與整表重建（700 列時省 CPU，
        狀態本來就每輪 checkpoint 才更新）；手動刷新
        按鈕不帶此旗標、永遠重讀。
        """
        if not skip_if_unchanged:
            self._refresh_sandbox_model_combo()
        signature = None
        if skip_if_unchanged:
            try:
                from ladder_sandbox import state_path
                stat = os.stat(state_path(
                    self.base_dir,
                    self._selected_sandbox_mode()))
                signature = (stat.st_mtime_ns, stat.st_size)
            except Exception:
                signature = None
            if signature is not None and signature == getattr(
                    self, "_sandbox_state_signature", None) and \
                    getattr(self, "_sandbox_last_info", None):
                return self._sandbox_last_info
        try:
            try:
                info = load_sandbox_leaderboard(
                    self.base_dir, self._selected_sandbox_mode())
            except TypeError:
                # 舊簽名 stub/外掛相容：退回單參數呼叫
                info = load_sandbox_leaderboard(self.base_dir)
        except Exception as e:
            info = {"exists": False, "rows": [],
                    "text": f"沙盒狀態讀取失敗：{e}"}
        # 線H26：狀態檔損壞欄位原 int()/len() 崩潰整頁刷新
        if not isinstance(info, dict):
            info = {"exists": False, "rows": [],
                    "text": "沙盒狀態讀取失敗：格式異常"}
        rows = [r for r in (info.get("rows") or [])
                if isinstance(r, dict)] \
            if isinstance(info.get("rows"), (list, tuple)) else []
        state = info.get("state") \
            if isinstance(info.get("state"), dict) else {}
        agents_per_class = _sandbox_ui_int(
            info.get("agents_per_class"),
            SANDBOX_AGENTS_PER_CLASS_DEFAULT)
        if agents_per_class <= 0:
            agents_per_class = SANDBOX_AGENTS_PER_CLASS_DEFAULT
        agents_edit = getattr(self, "sandbox_agents_edit", None)
        if sync_agents_input and agents_edit is not None:
            try:
                agents_edit.setText(str(agents_per_class))
            except Exception:
                pass
        if info.get("exists"):
            eliminated = state.get("eliminated")
            self.sandbox_summary_label.setText(
                f"模式：{info.get('sandbox_mode_label') or ''}；"
                f"第 {max(0, _sandbox_ui_int(state.get('round')))} 輪，"
                f"累計 {max(0, _sandbox_ui_int(state.get('total_games')))} 局，"
                f"現役 {len(rows)} 名 AI"
                + (f"（每套 {info.get('copies_per_deck')} 副本拉齊），"
                   if info.get("sandbox_mode") == "meta_only"
                   else f"（每職業設定 {agents_per_class} 名），")
                + f"累計淘汰 {len(eliminated) if isinstance(eliminated, (list, tuple)) else 0} 名")
        else:
            self.sandbox_summary_label.setText(
                "尚無天梯沙盒紀錄（模式："
                + str(info.get("sandbox_mode_label") or "")
                + "；啟動後建立族群）")
        # Step64 圓餅圖與文字圖例同步刷新
        pie_chart = getattr(self, "sandbox_pie_chart", None)
        if pie_chart is not None:
            try:
                pie_chart.set_distribution(
                    info.get("cr_distribution"))
            except Exception:
                pass
        pie_text = getattr(self, "sandbox_pie_text_box", None)
        if pie_text is not None:
            pie_text.setPlainText(
                info.get("cr_distribution_text") or "")
        # Step69：700 列填表期間暫停重繪，避免逐格 layout
        try:
            self.sandbox_table.setUpdatesEnabled(False)
        except Exception:
            pass
        # 線KU255：主流專用預設按套牌彙總，一般維持明細；
        # 模式切換時重置預設檢視，手動切換不被自動刷新覆寫
        mode = info.get("sandbox_mode") or \
            self._selected_sandbox_mode()
        if getattr(self, "_sandbox_leaderboard_mode", None) != mode:
            self._sandbox_leaderboard_mode = mode
            self._sandbox_detail_filter = None
            self._set_leaderboard_view(
                "meta" if mode == "meta_only" else "detail")
            # 線KX255：模式切換不殘留舊模式冠軍構築
            cbox = getattr(self, "sandbox_champions_box", None)
            if cbox is not None:
                try:
                    cbox.setPlainText(
                        "按「展示各職業第1名構築」後，"
                        + ("主流專用僅 14 套主流代表構築"
                           if mode == "meta_only"
                           else "冠軍構築")
                        + "將清楚顯示在這裡")
                except Exception:
                    pass
        meta_rows = [r for r in (info.get("meta_rows") or [])
                     if isinstance(r, dict)] \
            if isinstance(info.get("meta_rows"),
                          (list, tuple)) else []
        self._sandbox_meta_rows = meta_rows
        self._sandbox_detail_rows = rows
        view = self._selected_leaderboard_view()
        if mode != "meta_only" or not meta_rows:
            view = "detail"
        title = getattr(self, "sandbox_leaderboard_title", None)
        if title is not None:
            try:
                if view == "meta":
                    title.setText(
                        "⑤ 排行榜（主流專用：按套牌彙總，"
                        "平均 CR 排名；雙擊展開副本）")
                elif getattr(self, "_sandbox_detail_filter", None):
                    title.setText(
                        "⑤ 排行榜（副本明細："
                        + str(self._sandbox_detail_filter)
                        + "；切「副本明細」看全部）")
                else:
                    title.setText(
                        "⑤ 排行榜（全部現役 AI，依 CR 排名）")
            except Exception:
                pass
        try:
            if view == "meta":
                self._fill_sandbox_meta_table(meta_rows)
            else:
                detail = rows
                filt = getattr(self, "_sandbox_detail_filter", None)
                if filt:
                    detail = [r for r in rows
                              if (r.get("archetype") or r.get("name"))
                              == filt]
                self._fill_sandbox_table(detail)
        finally:
            try:
                self.sandbox_table.setUpdatesEnabled(True)
            except Exception:
                pass
        # Step131 匯入排名區塊
        # 線KX255：主流專用不納入匯入牌組，隱藏排名表並
        # 明示；冠軍標題同步明示僅主流代表、無變體
        meta_only = mode == "meta_only"
        utitle = getattr(self, "sandbox_user_title", None)
        if utitle is not None:
            try:
                utitle.setText(
                    "⑤-1 ★ 匯入牌組排名（主流專用不納入匯入牌組）"
                    if meta_only else "⑤-1 ★ 匯入牌組排名（金色）")
            except Exception:
                pass
        ctitle = getattr(self, "sandbox_champions_title", None)
        if ctitle is not None:
            try:
                ctitle.setText(
                    "⑤-4 各職業第 1 名構築（主流專用：僅14套主流，"
                    "無變體）" if meta_only
                    else "⑤-4 各職業第 1 名構築")
            except Exception:
                pass
        utable = getattr(self, "sandbox_user_table", None)
        if utable is not None:
            try:
                utable.setVisible(not meta_only)
            except Exception:
                pass
        if utable is not None:
            urows = [r for r in (info.get("user_rows") or [])
                     if isinstance(r, dict)] \
                if isinstance(info.get("user_rows"),
                              (list, tuple)) else []
            try:
                utable.setRowCount(len(urows))
                self._fit_sandbox_table_height(
                    utable, len(urows),
                    SANDBOX_USER_TABLE_MAX_VISIBLE_ROWS,
                    SANDBOX_USER_TABLE_MIN_HEIGHT)
                for i, r in enumerate(urows):
                    winrate = _sandbox_ui_float(r.get("winrate"))
                    cr = _sandbox_ui_float(r.get("cr"))
                    vals = [r.get("rank") if r.get("rank") is not None
                            else "-",
                            "★" + str(r.get("name") or "-"),
                            f"{cr:.0f}" if cr is not None else "-",
                            r.get("tier") or "-",
                            (f"{winrate:.1%}" if winrate is not None
                             else "-"),
                            f"{_sandbox_ui_int(r.get('wins'))}"
                            f"-{_sandbox_ui_int(r.get('losses'))}"
                            f"-{_sandbox_ui_int(r.get('draws'))}",
                            _sandbox_ui_int(r.get("games")),
                            "現役" if r.get("in_roster") else "未進名單"]
                    for j, v in enumerate(vals):
                        item = QTableWidgetItem(str(v))
                        try:
                            from PyQt6.QtGui import QBrush, QColor
                            item.setBackground(QBrush(QColor("#ffd54d")))
                        except Exception:
                            pass
                        utable.setItem(i, j, item)
                empty = getattr(self, "sandbox_user_empty", None)
                if empty is not None:
                    if meta_only:
                        empty.setText(
                            "主流專用模式僅 14 套主流構築對打，"
                            "匯入牌組不納入訓練與排名。")
                    empty.setVisible(meta_only or not urows)
            except Exception:
                pass
        if signature is not None:
            self._sandbox_state_signature = signature
        self._sandbox_last_info = info
        # Step108B：即時推演速度（只在真的讀到新狀態時更新；
        # skip_if_unchanged 提前返回時不更新、不捏造速率）
        self._update_sandbox_speed(state)
        # Step60：排行榜刷新時同步刷新精選對局回放清單
        if include_replays:
            try:
                self.refresh_sandbox_replays()
            except Exception:
                pass
        return info

    def _update_sandbox_speed(self, state):
        """Step108B：依排行榜刷新時的 total_games 推算即時
        推演速度（局/秒），顯示於 sandbox_speed_label；純
        UI 呈現層，不動沙盒後端與 sim。"""
        label = getattr(self, "sandbox_speed_label", None)
        if label is None:
            return
        thread = getattr(self, "_sandbox_thread", None)
        running = thread is not None and thread.is_alive()
        games = (state or {}).get("total_games") \
            if isinstance(state, dict) else None
        text, prev = sandbox_speed_text(
            getattr(self, "_sandbox_speed_prev", None),
            games, time.time(), running)
        self._sandbox_speed_prev = prev
        label.setText(text)

    def _sandbox_meta_options(self):
        """14套主流 (slug,name)：draft json 名稱 slugify。"""
        import json as _json
        from variant_model import slugify_archetype_name
        from ladder_sandbox import meta_name_zh
        opts = []
        try:
            path = os.path.join(self.base_dir, "meta_decks",
                                "meta_archetypes_draft.json")
            with open(path, encoding="utf-8-sig") as f:
                data = _json.load(f)
            for lst in data.values():
                for arch in lst or []:
                    name = str(arch.get("name") or "")
                    if name:
                        slug = slugify_archetype_name(name)
                        opts.append((slug, meta_name_zh(slug, name)))
        except Exception:
            pass
        return opts

    def _build_sandbox_meta_selector(self, layout):
        """Step129：單一下拉按鈕，點開核取清單，不佔版面。"""
        self.sandbox_meta_checks = {}
        row = QHBoxLayout()
        title = QLabel("選擇主流牌組訓練")
        title.setObjectName("sectionLabel")
        row.addWidget(title)
        self.sandbox_meta_status = QLabel("")
        try:
            self.sandbox_meta_status.setWordWrap(True)
        except Exception:
            pass
        if QCheckBox is None or QMenu is None or QToolButton is None:
            row.addWidget(QLabel("（下拉選單不可用）"))
            row.addWidget(self.sandbox_meta_status)
            layout.addLayout(row)
            return
        from ladder_sandbox import load_selected_meta
        selected = load_selected_meta(self.base_dir)
        opts = self._sandbox_meta_options()
        btn = QToolButton()
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(btn)
        for label, val in (("全選", True), ("全不選", False)):
            act = menu.addAction(label)
            act.triggered.connect(
                lambda _c=False, v=val: self._set_all_meta(v))
        menu.addSeparator()
        for slug, name in opts:
            box = QCheckBox(name)
            box.setChecked(selected is None or slug in selected)
            box.stateChanged.connect(
                lambda _s=0: self._on_meta_selection_changed())
            self.sandbox_meta_checks[slug] = box
            if QWidgetAction is not None:
                wa = QWidgetAction(menu)
                wa.setDefaultWidget(box)
                menu.addAction(wa)
            else:
                act = menu.addAction(name)
                act.setCheckable(True)
                act.setChecked(box.isChecked())
                act.toggled.connect(box.setChecked)
        btn.setMenu(menu)
        self.sandbox_meta_button = btn
        self.sandbox_meta_menu = menu
        row.addWidget(btn)
        row.addWidget(self.sandbox_meta_status)
        layout.addLayout(row)
        self._refresh_meta_button_text()

    def _refresh_meta_button_text(self):
        btn = getattr(self, "sandbox_meta_button", None)
        if btn is None:
            return
        checks = getattr(self, "sandbox_meta_checks", {}) or {}
        n = sum(1 for b in checks.values() if b.isChecked())
        btn.setText(f"已選 {n}/{len(checks)} 套 ▾")

    def _set_all_meta(self, val):
        for box in self.sandbox_meta_checks.values():
            box.setChecked(val)
        self._on_meta_selection_changed()

    def _on_meta_selection_changed(self):
        self._refresh_meta_button_text()
        from ladder_sandbox import save_selected_meta
        slugs = [s for s, b in self.sandbox_meta_checks.items()
                 if b.isChecked()]
        status = getattr(self, "sandbox_meta_status", None)
        if not slugs:
            if status is not None:
                status.setText("至少勾選 1 套（未儲存）")
            return False
        try:
            save_selected_meta(self.base_dir, slugs)
        except Exception as e:
            if status is not None:
                status.setText(f"儲存失敗：{e}")
            return False
        if status is not None:
            status.setText(f"已選 {len(slugs)} 套，下次重生生效")
        return True

    def _build_sandbox_import_selector(self, layout):
        """Step130：匯入牌組獨立區塊+獨立下拉勾選。"""
        self.sandbox_import_checks = {}
        row = QHBoxLayout()
        title = QLabel("匯入牌組（勾選進沙盒訓練）")
        title.setObjectName("sectionLabel")
        row.addWidget(title)
        self.sandbox_import_status = QLabel("")
        try:
            self.sandbox_import_status.setWordWrap(True)
        except Exception:
            pass
        if QCheckBox is None or QMenu is None or QToolButton is None:
            row.addWidget(QLabel("（下拉選單不可用）"))
            layout.addLayout(row)
            return
        from ladder_sandbox import (
            load_selected_user_decks, load_user_decks)
        selected = load_selected_user_decks(self.base_dir)
        decks = load_user_decks(self.base_dir)
        if not decks:
            row.addWidget(QLabel("尚無匯入牌組"))
            row.addWidget(self.sandbox_import_status)
            layout.addLayout(row)
            return
        btn = QToolButton()
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(btn)
        for label, val in (("全選", True), ("全不選", False)):
            act = menu.addAction(label)
            act.triggered.connect(
                lambda _c=False, v=val: self._set_all_import(v))
        menu.addSeparator()
        for deck in decks:
            name = str(deck.get("name") or "")
            label = name + ("（使用中）" if deck.get("is_active") else "")
            box = QCheckBox(label)
            box.setChecked(selected is None or name in selected)
            box.stateChanged.connect(
                lambda _s=0: self._on_import_selection_changed())
            self.sandbox_import_checks[name] = box
            if QWidgetAction is not None:
                wa = QWidgetAction(menu)
                wa.setDefaultWidget(box)
                menu.addAction(wa)
            else:
                act = menu.addAction(label)
                act.setCheckable(True)
                act.setChecked(box.isChecked())
                act.toggled.connect(box.setChecked)
        btn.setMenu(menu)
        self.sandbox_import_button = btn
        self.sandbox_import_menu = menu
        row.addWidget(btn)
        row.addWidget(self.sandbox_import_status)
        layout.addLayout(row)
        self._refresh_import_button_text()

    def _refresh_import_button_text(self):
        btn = getattr(self, "sandbox_import_button", None)
        if btn is None:
            return
        checks = getattr(self, "sandbox_import_checks", {}) or {}
        n = sum(1 for b in checks.values() if b.isChecked())
        btn.setText(f"已選 {n}/{len(checks)} 套匯入 ▾")

    def _set_all_import(self, val):
        for box in self.sandbox_import_checks.values():
            box.setChecked(val)
        self._on_import_selection_changed()

    def _on_import_selection_changed(self):
        self._refresh_import_button_text()
        from ladder_sandbox import save_selected_user_decks
        names = [n for n, b in self.sandbox_import_checks.items()
                 if b.isChecked()]
        status = getattr(self, "sandbox_import_status", None)
        try:
            save_selected_user_decks(self.base_dir, names)
        except Exception as e:
            if status is not None:
                status.setText(f"儲存失敗：{e}")
            return False
        if status is not None:
            status.setText(f"已選 {len(names)} 套，下次重生生效")
        return True

    def _on_leaderboard_view_changed(self):
        """線KU255 檢視切換：手動選明細清除套牌篩選。"""
        if getattr(self, "_sandbox_view_programmatic", False):
            return None
        if self._selected_leaderboard_view() == "detail":
            self._sandbox_detail_filter = None
        return self.refresh_sandbox(sync_agents_input=False,
                                    include_replays=False)

    def _on_sandbox_table_double_clicked(self, row):
        """線KU255 彙總列雙擊：展開該套副本明細。"""
        meta_rows = getattr(self, "_sandbox_meta_rows", None) or []
        if self._selected_leaderboard_view() != "meta":
            return None
        try:
            index = int(row)
        except (TypeError, ValueError):
            return None
        if not 0 <= index < len(meta_rows):
            return None
        self._sandbox_detail_filter = \
            meta_rows[index].get("archetype")
        self._set_leaderboard_view("detail")
        return self.refresh_sandbox(sync_agents_input=False,
                                    include_replays=False)

    def _fill_sandbox_meta_table(self, meta_rows):
        """線KU255 按套牌彙總表：14 套平均 CR/總勝率/局數。

        沿用 9 欄表格換表頭；列高 TABLE_ROW_HEIGHT（42）
        容完整文字，套牌欄寬 340 不裁切。
        """
        meta_rows = [r for r in meta_rows if isinstance(r, dict)] \
            if isinstance(meta_rows, (list, tuple)) else []
        try:
            self.sandbox_table.setHorizontalHeaderLabels(
                ["名次", "職業", "套牌", "副本數", "平均 CR",
                 "最高 CR", "總勝率", "勝-敗-和", "總局數"])
        except Exception:
            pass
        self.sandbox_table.setRowCount(len(meta_rows))
        self._fit_sandbox_table_height(
            self.sandbox_table, len(meta_rows),
            SANDBOX_TABLE_MAX_VISIBLE_ROWS,
            SANDBOX_TABLE_MIN_HEIGHT)
        for i, row in enumerate(meta_rows):
            winrate_value = _sandbox_ui_float(row.get("winrate"))
            avg_cr = _sandbox_ui_float(row.get("avg_cr"))
            best_cr = _sandbox_ui_float(row.get("best_cr"))
            values = (
                row.get("rank"), row.get("class_name"),
                row.get("archetype"),
                _sandbox_ui_int(row.get("copies_count")),
                f"{avg_cr:.0f}" if avg_cr is not None else "-",
                f"{best_cr:.0f}" if best_cr is not None else "-",
                ("n/a" if winrate_value is None
                 else f"{winrate_value * 100:.1f}%"),
                f"{_sandbox_ui_int(row.get('wins'))}"
                f"-{_sandbox_ui_int(row.get('losses'))}"
                f"-{_sandbox_ui_int(row.get('draws'))}",
                _sandbox_ui_int(row.get("games")))
            for j, value in enumerate(values):
                item = QTableWidgetItem(
                    "-" if value is None else str(value))
                try:
                    from ladder_sandbox import origin_color
                    bg, fg, bold = origin_color("representative")
                    if QColor is not None:
                        item.setBackground(QColor(bg))
                        item.setForeground(QColor(fg))
                    if bold and QFont is not None:
                        font = QFont(); font.setBold(True)
                        item.setFont(font)
                except Exception:
                    pass
                self.sandbox_table.setItem(i, j, item)
            try:
                self.sandbox_table.setRowHeight(
                    i, TABLE_ROW_HEIGHT)
            except Exception:
                pass

    def _fill_sandbox_table(self, rows):
        # 線H26：損壞列原 float()/格式崩潰、NaN 顯示 nan%
        rows = [r for r in rows if isinstance(r, dict)] \
            if isinstance(rows, (list, tuple)) else []
        try:
            self.sandbox_table.setHorizontalHeaderLabels(
                ["名次", "職業", "AI 構築", "來源", "CR",
                 "段位", "勝率", "勝-敗-和", "局數"])
        except Exception:
            pass
        self.sandbox_table.setRowCount(len(rows))
        self._fit_sandbox_table_height(
            self.sandbox_table, len(rows),
            SANDBOX_TABLE_MAX_VISIBLE_ROWS,
            SANDBOX_TABLE_MIN_HEIGHT)
        for i, row in enumerate(rows):
            winrate_value = _sandbox_ui_float(row.get("winrate"))
            cr_value = _sandbox_ui_float(row.get("cr"))
            winrate = ("n/a" if winrate_value is None
                       else f"{winrate_value * 100:.1f}%")
            values = tuple(
                "-" if v is None else v for v in (
                    row.get("rank"), row.get("class_name"),
                    row.get("name"), row.get("origin_label"),
                    f"{cr_value:.0f}" if cr_value is not None else "-",
                    row.get("tier"), winrate,
                    f"{_sandbox_ui_int(row.get('wins'))}"
                    f"-{_sandbox_ui_int(row.get('losses'))}"
                    f"-{_sandbox_ui_int(row.get('draws'))}",
                    _sandbox_ui_int(row.get("games"))))
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                try:
                    from ladder_sandbox import origin_color
                    bg, fg, bold = origin_color(row.get("origin"))
                    if QColor is not None:
                        item.setBackground(QColor(bg))
                        item.setForeground(QColor(fg))
                    if bold and QFont is not None:
                        font = QFont(); font.setBold(True)
                        item.setFont(font)
                except Exception:
                    pass
                self.sandbox_table.setItem(i, j, item)

    def _maybe_auto_refresh_sandbox(self, now=None, force=False):
        """推演中自動刷新排行榜（Step66，每 5 秒；log 到達
        時 force 但至少間隔 1 秒）。未推演不刷新。"""
        thread = getattr(self, "_sandbox_thread", None)
        if thread is None or not thread.is_alive():
            return False
        # 線H26：NaN now 原每呼叫都刷新且污染 last
        now = time.time() if now is None else _sandbox_ui_float(now)
        if now is None:
            return False
        last = _sandbox_ui_float(getattr(
            self, "_sandbox_last_auto_refresh", 0.0), 0.0)
        interval = 1.0 if force else SANDBOX_AUTO_REFRESH_SEC
        if now - last < interval:
            return False
        self._sandbox_last_auto_refresh = now
        self.refresh_sandbox(sync_agents_input=False,
                             include_replays=False,
                             skip_if_unchanged=True)
        return True

    def _on_sandbox_progress(self, info):
        """Step114 C：沙盒逐輪推播回報處理（主執行緒）。

        收到 run_sandbox 每輪結束的 progress_callback 即
        立即刷新排行榜與速度標籤（推播為主）；5 秒輪詢
        （_maybe_auto_refresh_sandbox）保留為備援——回報
        失效／漏報時輪詢仍會更新，不刪輪詢。推播已刷新後
        重置輪詢計時，避免緊接著重複刷新。info 缺欄位時
        不崩潰，仍照常刷新（以狀態檔為準）。
        """
        info = info or {}
        # 線LZ255：輪內即時進度（狀態檔尚未更新，不刷新
        # 排行榜，只更新速度列顯示本輪已完成/進行中局數，
        # 原首批打完前恆顯示0局/速度0看似沒在跑）
        if info.get("phase") == "in_progress":
            try:
                label = getattr(
                    self, "sandbox_speed_label", None)
                if label is not None:
                    label.setText(
                        f"推演中：第 {info.get('round', 0)} 輪 "
                        f"已完成 {info.get('round_games_done', 0)}"
                        f"/{info.get('round_games_total', 0)} 局"
                        f"（進行中 {info.get('active_games', 0)} 局，"
                        f"決策 {info.get('decisions', 0)}）")
            except Exception:
                pass
            return info
        try:
            self.refresh_sandbox(sync_agents_input=False,
                                 include_replays=False)
        except Exception:
            pass
        try:
            self._sandbox_last_auto_refresh = time.time()
        except Exception:
            pass
        return info

    def _on_show_sandbox_champions(self):
        """展示各職業第 1 名構築（卡名清單/勝率/CR）。

        線KX255：依目前訓練環境讀對應狀態檔（原固定讀
        一般狀態，主流專用下仍顯示變體構築，Nai 截圖）。
        """
        from ladder_sandbox import (format_class_champions,
                                    load_state,
                                    sandbox_mode_label)
        mode = self._selected_sandbox_mode()
        state = load_state(self.base_dir, mode)
        box = getattr(self, "sandbox_champions_box",
                      self.sandbox_log_box)
        if state is None or not state.get("agents"):
            box.setPlainText(
                f"尚無{sandbox_mode_label(mode)}天梯沙盒紀錄："
                "先啟動沙盒推演，結束後即可展示"
                "各職業第1名構築。")
            return None
        mgr = self._deck_manager
        text = format_class_champions(
            state, db=getattr(mgr, "db", None),
            sandbox_mode=mode)
        box.setPlainText(text)
        return text

    def _on_start_sandbox(self, max_rounds=None):
        # Step68: Qt clicked(bool) 曾把 False 傳入 max_rounds，
        # 後端 max(1,int(False))=1 導致睡眠運行只跑一輪就停。
        if isinstance(max_rounds, bool):
            max_rounds = None
        if (getattr(self, "_sandbox_thread", None) is not None
                and self._sandbox_thread.is_alive()):
            self.sandbox_log_box.append(
                "天梯沙盒進行中，請等它完成或按停止")
            return
        # 共同底座 guard（2026-12-20 16:53 小修）：manifest
        # 有 common_env（老師退場段）時，A 啟動核對 UI env，
        # 缺失/不一致明示拒絕——段內重開 UI 沒帶 env 不得
        # 靜默讓 A 單邊失效。無 manifest/舊段不擋。
        try:
            from parallel_arms import (check_common_env,
                                       load_manifest)
            _guard = check_common_env(
                load_manifest(self.base_dir))
        except Exception as _e:
            _guard = {"ok": False,
                      "message": f"共同底座 guard 檢查失敗：{_e}"}
        if not _guard.get("ok"):
            self.sandbox_log_box.append(_guard["message"])
            return
        try:
            hours = float(
                self.sandbox_hours_edit.text().strip() or "8")
            games = int(
                self.sandbox_games_edit.text().strip() or "6")
            # 線H26：nan/inf 時長原顯示啟動後才後端錯誤；
            # 負/零局數原靜默改 1 局，與錯誤訊息矛盾
            if not math.isfinite(hours) or hours <= 0:
                raise ValueError("時長須為正數（小時）")
            if games < 1:
                raise ValueError("每輪局數須為正整數")
            from ladder_sandbox import parse_agents_per_class
            agents_per_class = parse_agents_per_class(
                self.sandbox_agents_edit.text().strip()
                if getattr(self, "sandbox_agents_edit", None)
                is not None else None)
            workers = self._selected_sandbox_workers()
            policy_mode = self._selected_sandbox_policy()
            sandbox_mode = self._selected_sandbox_mode()
            copies_per_deck = self._selected_copies_per_deck()
            weights_path = self._selected_sandbox_weights()
        except ValueError as e:
            self.sandbox_log_box.setPlainText(
                f"參數錯誤：{e}；時長須為正數（小時），"
                "每輪局數須為正整數，每職業 AI 數量須為 "
                "1-100 的整數，同時打牌 worker 數須為"
                "自動/1/2/4/8")
            return
        # 線AV254：參數驗證通過即保存，下次開啟還原
        self._save_sandbox_params()
        self._sandbox_stop = False
        self._sandbox_reset_armed = False
        self.sandbox_reset_btn.setText("重置沙盒")
        scope = ("先跑一輪" if max_rounds == 1
                 else f"上限 {hours} 小時")
        self.sandbox_log_box.setPlainText(
            f"天梯沙盒啟動（模式："
            f"{'主流專用（僅14套主流）' if sandbox_mode == 'meta_only' else '一般（主流+變體演化）'}，"
            f"{scope}，每輪每名 {games} 局；"
            + (f"每套 {copies_per_deck} 副本"
               f"（共 {copies_per_deck * 14} 名）"
               if sandbox_mode == "meta_only" else
               f"每職業 {agents_per_class} 名 AI"
               f"（共 {agents_per_class * 7} 名）")
            + "、同時打牌 "
            f"worker {format_workers(workers)}、策略 "
            f"{'共用模型' if policy_mode == 'model' else '貪婪'}、"
            "CR 配對、"
            + ("無淘汰/無變體生成，樣本照入 buffer）。"
               if sandbox_mode == "meta_only"
               else "CR<1500 淘汰填補）。")
            + "每輪結束即時刷新排行榜（每 5 秒輪詢為備援）。"
            "請確認 Windows 電源已設為永不睡眠。"
            # 線KE255：貪婪策略不產生訓練樣本、模型不會變強，
            # 啟動即明示，避免長跑後才發現白跑。
            + ("警告：貪婪策略不產生訓練樣本，模型不會變強；"
               "要訓練請改選「模型（預設）」。"
               if policy_mode != "model" else ""))
        self.sandbox_btn.setEnabled(False)
        if getattr(self, 'sandbox_mode_widget', None) is not None:
            try:
                self.sandbox_mode_widget.setEnabled(False)
            except Exception:
                pass
        if getattr(self, 'sandbox_model_combo', None) is not None:
            self.sandbox_model_combo.setEnabled(False)
        if getattr(self, 'sandbox_copies_widget', None) is not None:
            try:
                self.sandbox_copies_widget.setEnabled(False)
            except Exception:
                pass
        self.sandbox_one_round_btn.setEnabled(False)
        self.sandbox_stop_btn.setEnabled(True)
        self._set_progress(
            getattr(self, "sandbox_progress", None), True)

        def work():
            try:
                outcome = start_ladder_sandbox(
                    manager=self._deck_manager, hours=hours,
                    max_rounds=max_rounds, games_per_agent=games,
                base_dir=self.base_dir,
                log_callback=lambda msg: self._msg_queue.put(
                        ("sandbox_log", str(msg))),
                    # Step114 C：逐輪推播回報（每輪結束一次），
                    # 收到即刷新排行榜；5 秒輪詢保留為備援。
                    progress_callback=lambda info: (
                        self._msg_queue.put(
                            ("sandbox_progress", info))),
                    should_stop=lambda: self._sandbox_stop,
                    agents_per_class=agents_per_class,
                    workers=workers, policy_mode=policy_mode,
                    weights_path=weights_path,
                    sandbox_mode=sandbox_mode,
                    copies_per_deck=copies_per_deck,
                    record_replays=bool(getattr(
                        self, "_sandbox_record_replays", False)))
            except Exception as e:
                # Step67：背景執行緒例外不可靜默死亡，必須回報
                # UI 顯示停止原因並恢復按鈕
                # 提早停止診斷：traceback 落 log 檔供查根因。
                try:
                    import traceback as _tb
                    from ladder_sandbox import _append_log
                    _append_log(
                        self.base_dir,
                        "[天梯沙盒] 背景執行緒例外 traceback:\n"
                        + _tb.format_exc())
                except Exception:
                    pass
                outcome = {
                    "ok": False,
                    "stop_reason": f"未預期錯誤停止：{type(e).__name__}: {e}",
                    "error": f"{type(e).__name__}: {e}",
                    "guidance": "進度已保存，重新按啟動可續跑；"
                                "若反覆發生請截圖此訊息",
                    "rounds_run": 0, "games_run": 0,
                    "eliminated_total": 0, "refilled_total": 0,
                    "elapsed_hours": 0.0, "state": None,
                    "champions": []}
            self._msg_queue.put(("sandbox_done", outcome))

        self._sandbox_thread = threading.Thread(
            target=work, daemon=True, name="ladder-sandbox")
        self._sandbox_thread.start()

    def _on_stop_sandbox(self):
        if not self._sandbox_running():
            # 線H26：未執行原誤報「已要求停止」並設停止旗標
            self.sandbox_log_box.append("沙盒未執行，無需停止")
            return
        self._sandbox_stop = True
        self.sandbox_log_box.append(
            "已要求停止：將在目前決策批次結束後停止"
            "（未完成局不計，半輪不淘汰，進度保存可續跑）…")
        self.sandbox_stop_btn.setEnabled(False)

    # -- 平行雙臂（③-1）--------------------------------------
    def _arm_knob_key(self):
        combo = getattr(self, "arm_knob_combo", None)
        if combo is not None and callable(
                getattr(combo, "currentData", None)):
            data = combo.currentData()
            if data:
                return str(data)
        return "search_coverage_x2"

    def _refresh_arm_snapshot_combo(self):
        combo = getattr(self, "arm_snapshot_combo", None)
        if combo is None:
            return
        try:
            combo.clear()
            from model_progress import list_model_choices
            choices = list_model_choices(self.base_dir)
            # Step350：預設選雙臂起始 checkpoint（判讀錨，
            # manifest model_name，如 021）；無 manifest 才
            # 退舊 006 慣例。006 已被批量刪除，硬編碼預設
            # 會默默落到 choices[0] 非錨模型。
            anchor_name = None
            try:
                from parallel_arms import load_manifest
                anchor_name = (load_manifest(self.base_dir)
                               or {}).get("model_name")
            except Exception:
                anchor_name = None
            default_idx = 0
            for i, choice in enumerate(choices):
                combo.addItem(choice.get("label") or choice["path"],
                              choice["path"])
                name = os.path.basename(choice["path"])
                if anchor_name and name == anchor_name:
                    default_idx = i
                elif not anchor_name and "006" in name:
                    default_idx = i
            if choices:
                combo.setCurrentIndex(default_idx)
        except Exception:
            pass

    def _refresh_arm_status(self):
        label = getattr(self, "arm_status_label", None)
        if label is None:
            return
        try:
            from parallel_arms import (arm_a_dir, arm_b_dir,
                                       arm_status, format_arm_status,
                                       load_manifest)
            text = format_arm_status(
                arm_status(arm_a_dir(self.base_dir)),
                arm_status(arm_b_dir(self.base_dir)),
                load_manifest(self.base_dir))
            proc = getattr(self, "_arm_b_proc", None)
            if proc is not None and proc.poll() is None:
                text += f"\nB 臂子程序執行中（pid {proc.pid}）"
            label.setText(text)
        except Exception as e:
            label.setText(f"雙臂狀態讀取失敗：{e}")

    def _maybe_refresh_arm_status(self, now=None):
        """雙臂狀態自動刷新（Step337）：原僅建立/啟動/評估/
        手動按鈕才刷新，長跑中步數標籤恆顯示啟動時舊值，
        誤判訓練沒更新。_poll_queue 每 200ms 呼叫、此處
        節流 5 秒；僅任一臂執行中才讀檔（arm_status 讀
        train_state/buffer metadata/log 尾巴）。"""
        label = getattr(self, "arm_status_label", None)
        if label is None:
            return False
        thread = getattr(self, "_sandbox_thread", None)
        proc = getattr(self, "_arm_b_proc", None)
        running = bool(
            (thread is not None and thread.is_alive())
            or (proc is not None and proc.poll() is None))
        if not running:
            return False
        now = time.time() if now is None else now
        last = getattr(self, "_arm_status_last_refresh", 0.0)
        try:
            last = float(last)
        except (TypeError, ValueError):
            last = 0.0
        if now - last < SANDBOX_AUTO_REFRESH_SEC:
            return False
        self._arm_status_last_refresh = now
        self._refresh_arm_status()
        return True

    def _on_create_arm_b(self):
        try:
            from parallel_arms import create_arm_b
            weights = None
            getter = getattr(self, "_selected_sandbox_weights", None)
            if callable(getter):
                weights = getter()
            result = create_arm_b(
                base_dir=self.base_dir,
                knob_key=self._arm_knob_key(),
                weights_path=weights)
            self.sandbox_log_box.append(result["message"])
        except Exception as e:
            self.sandbox_log_box.append(f"建立 B 臂失敗：{e}")
        self._refresh_arm_status()
        self._refresh_arm_snapshot_combo()

    def _on_start_arm_b(self):
        proc = getattr(self, "_arm_b_proc", None)
        if proc is not None and proc.poll() is None:
            self.sandbox_log_box.append("B 臂已在執行中")
            return
        try:
            from parallel_arms import (arm_b_dir,
                                       build_arm_b_command,
                                       load_manifest)
            if load_manifest(self.base_dir) is None:
                self.sandbox_log_box.append(
                    "B 臂尚未建立，先按「一鍵建立 B 臂」")
                return
            hours = float(
                self.sandbox_hours_edit.text().strip() or "8")
            games = int(
                self.sandbox_games_edit.text().strip() or "6")
            agents = int(
                self.sandbox_agents_edit.text().strip() or "10")
            cmd, env = build_arm_b_command(
                base_dir=self.base_dir, hours=hours, games=games,
                agents=agents,
                workers=self._selected_sandbox_workers(),
                policy=self._selected_sandbox_policy(),
                sandbox_mode=self._selected_sandbox_mode(),
                copies_per_deck=self._selected_copies_per_deck())
            log_path = os.path.join(
                arm_b_dir(self.base_dir), "arm_b_stdout.log")
            log_file = open(log_path, "a", encoding="utf-8")
            self._arm_b_proc = subprocess.Popen(
                cmd, cwd=self.base_dir, env=env,
                stdout=log_file, stderr=subprocess.STDOUT)
            self._arm_b_log_file = log_file
            self.arm_stop_btn.setEnabled(True)
            self.sandbox_log_box.append(
                f"B 臂已啟動（pid {self._arm_b_proc.pid}），"
                "log 見 data_arm_b/arm_b_stdout.log；"
                "A 臂照常按啟動，worker 兩臂各設一半")
        except Exception as e:
            self.sandbox_log_box.append(f"啟動 B 臂失敗：{e}")
        self._refresh_arm_status()

    def _on_stop_arm_b(self):
        proc = getattr(self, "_arm_b_proc", None)
        if proc is None or proc.poll() is not None:
            self.sandbox_log_box.append("B 臂未執行，無需停止")
            return
        proc.terminate()
        self.arm_stop_btn.setEnabled(False)
        self.sandbox_log_box.append(
            "已要求停止 B 臂子程序（A 臂不受影響）")

    def _on_arm_compare_eval(self):
        # Step359 互斥守衛：評估在 UI 程序改全域 env 切
        # 劑量，A 沙盒同程序動態讀 env，運行中評估會
        # 污染 A 劑量——先停 A 沙盒再評估（B 子程序
        # 不受 UI env 影響）。
        if (getattr(self, "_sandbox_thread", None) is not None
                and self._sandbox_thread.is_alive()):
            self.sandbox_log_box.append(
                "A 臂沙盒運行中：先停 A 沙盒再評估，"
                "避免評估切 env 污染 A 劑量")
            return
        if (getattr(self, "_arm_eval_thread", None) is not None
                and self._arm_eval_thread.is_alive()):
            self.sandbox_log_box.append("對照評估進行中")
            return
        snapshot = None
        combo = getattr(self, "arm_snapshot_combo", None)
        if combo is not None and callable(
                getattr(combo, "currentData", None)):
            snapshot = combo.currentData()
        # 2026-12-21 鏡像錨教訓：起始備份同時是 A 臂
        # 訓練原地覆寫的主體檔，下拉預選它當錨等於拿
        # 現役 A 當凍結錨，600 局跑完才跳警告。開跑前
        # 先攔（同檔/同 fingerprint），理由直接寫進
        # log 與結果標籤，不啟動評估執行緒。
        try:
            from parallel_arms import (
                arm_b_dir, compare_eval_anchor_block_reason,
                load_manifest)
            _manifest = load_manifest(self.base_dir)
            _getter = getattr(
                self, "_selected_sandbox_weights", None)
            _a_weights = _getter() if callable(_getter) else None
            if not _a_weights:
                from shared_model import weights_path_for
                _a_weights = weights_path_for(
                    base_dir=self.base_dir)
            _b_name = (_manifest or {}).get("model_name")
            _b_weights = os.path.join(
                arm_b_dir(self.base_dir), "model_backups",
                _b_name) if _b_name else os.path.join(
                    arm_b_dir(self.base_dir),
                    "sv_eval_model_v2.pt")
            _block = compare_eval_anchor_block_reason(
                _a_weights, _b_weights, snapshot)
        except Exception:
            _block = None
        if _block:
            self.sandbox_log_box.append(_block)
            _lbl = getattr(self, "arm_eval_label", None)
            if _lbl is not None:
                _lbl.setText(_block)
            return
        self.arm_eval_btn.setEnabled(False)
        if getattr(self, "arm_h2h_btn", None) is not None:
            self.arm_h2h_btn.setEnabled(False)
        self.sandbox_log_box.append(
            "平行雙臂對照評估中：兩臂各對同一快照 200 局…")
        _lbl = getattr(self, "arm_eval_label", None)
        if _lbl is not None:
            _lbl.setText("對照評估進行中：A 臂準備中…")

        def work():
            try:
                from model_progress import run_model_progress
                from parallel_arms import (arm_a_dir, arm_b_dir,
                                           arm_status,
                                           format_compare_eval,
                                           load_manifest,
                                           save_compare_eval_outcomes)
                manifest = load_manifest(self.base_dir)
                a_weights = None
                getter = getattr(
                    self, "_selected_sandbox_weights", None)
                if callable(getter):
                    a_weights = getter()
                b_dir = arm_b_dir(self.base_dir)
                b_name = (manifest or {}).get("model_name")
                b_weights = os.path.join(
                    b_dir, "model_backups", b_name) if b_name \
                    else os.path.join(b_dir, "sv_eval_model_v2.pt")
                def _progress(arm):
                    def cb(done, total, label):
                        if total and (done == total
                                      or done % 10 == 0):
                            self._msg_queue.put((
                                "parallel_eval_progress",
                                f"對照評估進行中：{arm} 臂 "
                                f"vs {label}，{done}/{total} 局"
                                f"（{done * 100 // total}%）…"))
                    return cb
                # Step342：職業身分併主線，兩臂評估預設開
                # identity encode；B 臂回退旋鈕 manifest 明示
                # 0 才關。dropout 評估關（兩臂皆 0）。
                _b_env = (manifest or {}).get("env") or {}
                _saved = {k: os.environ.get(k) for k in
                          ("SV_CLASS_IDENTITY",
                           "SV_CLASS_DROPOUT",
                           "SV_CARD_ID", "SV_CARD_ID_MASKED",
                           "SV_EVAL_HEURISTIC_PERTURBED",
                           "SV_EVAL_HEURISTIC_SD")}
                b_masked_rec = None
                try:
                    os.environ["SV_CLASS_IDENTITY"] = "1"
                    os.environ["SV_CLASS_DROPOUT"] = "0"
                    # Step357：A 臂 card_id 全遮、B 臂依
                    # manifest（card_id 臂=1）；快照錨舊權重
                    # 投影 zero-init，ID 開關不影響錨函數。
                    os.environ["SV_CARD_ID"] = "0"
                    os.environ.pop("SV_CARD_ID_MASKED", None)
                    # 老師退場臂擾動考官：manifest 明示才開，
                    # 兩臂同考官（A/B 評估全程同設）。
                    if _b_env.get(
                            "SV_EVAL_HEURISTIC_PERTURBED") == "1":
                        os.environ[
                            "SV_EVAL_HEURISTIC_PERTURBED"] = "1"
                        # sd 只讀 manifest（16:53 小修）：
                        # ambient sd（重開 UI 殘留/遺失）不
                        # 得改考官；舊 manifest 無 sd 明示
                        # 清掉走預設 0.3。
                        if _b_env.get("SV_EVAL_HEURISTIC_SD"):
                            os.environ["SV_EVAL_HEURISTIC_SD"] \
                                = str(_b_env[
                                    "SV_EVAL_HEURISTIC_SD"])
                        else:
                            os.environ.pop(
                                "SV_EVAL_HEURISTIC_SD", None)
                    else:
                        os.environ.pop(
                            "SV_EVAL_HEURISTIC_PERTURBED", None)
                        os.environ.pop(
                            "SV_EVAL_HEURISTIC_SD", None)
                    a_rec = run_model_progress(
                        base_dir=self.base_dir, games=200,
                        model_path=a_weights,
                        snapshot_path=snapshot, save=False,
                        collect_outcomes=True,
                        progress_callback=_progress("A"))
                    os.environ["SV_CLASS_IDENTITY"] = str(
                        _b_env.get("SV_CLASS_IDENTITY", "1"))
                    os.environ["SV_CARD_ID"] = str(
                        _b_env.get("SV_CARD_ID", "0"))
                    b_rec = run_model_progress(
                        base_dir=self.base_dir, games=200,
                        model_path=b_weights,
                        snapshot_path=snapshot, save=False,
                        collect_outcomes=True,
                        progress_callback=_progress("B"))
                    if _b_env.get("SV_CARD_ID") == "1":
                        # B-masked 切片：遮 ID 再打一輪
                        os.environ["SV_CARD_ID_MASKED"] = "1"
                        b_masked_rec = run_model_progress(
                            base_dir=self.base_dir, games=200,
                            model_path=b_weights,
                            snapshot_path=snapshot, save=False,
                            collect_outcomes=True,
                            progress_callback=_progress(
                                "B-masked"))
                finally:
                    for _k, _v in _saved.items():
                        if _v is None:
                            os.environ.pop(_k, None)
                        else:
                            os.environ[_k] = _v
                for rec, data_dir in (
                        (a_rec, arm_a_dir(self.base_dir)),
                        (b_rec, b_dir)):
                    if isinstance(rec, dict):
                        rec["train_total_steps"] = arm_status(
                            data_dir).get("total_steps")
                text = format_compare_eval(
                    a_rec, b_rec, manifest,
                    b_masked_record=b_masked_rec)
                # Step346：逐局 outcome 落檔（配對鍵/seed/
                # 先後攻），失敗明示不吞、不影響勝率顯示
                try:
                    _path, _rows = save_compare_eval_outcomes(
                        self.base_dir, a_rec, b_rec, manifest,
                        b_masked_record=b_masked_rec)
                    if _rows:
                        text += (f"\n逐局 outcome 已落檔："
                                 f"data/parallel_eval_outcomes"
                                 f".jsonl（{_rows} 列）")
                    else:
                        text += ("\n逐局 outcome 無資料，"
                                 "未落檔（評估未完成？）")
                except Exception as _e:
                    text += f"\n逐局 outcome 落檔失敗：{_e}"
            except Exception as e:
                text = f"對照評估失敗：{type(e).__name__}: {e}"
            self._msg_queue.put(("parallel_eval_done", text))

        self._arm_eval_thread = threading.Thread(
            target=work, daemon=True, name="parallel-arm-eval")
        self._arm_eval_thread.start()

    def _on_arm_head_to_head(self):
        """Step350：A-vs-B 直接對打（灰區第三軸，停機時跑）。"""
        # Step359 互斥守衛：評估在 UI 程序改全域 env 切
        # 劑量，A 沙盒同程序動態讀 env，運行中評估會
        # 污染 A 劑量——先停 A 沙盒再評估（B 子程序
        # 不受 UI env 影響）。
        if (getattr(self, "_sandbox_thread", None) is not None
                and self._sandbox_thread.is_alive()):
            self.sandbox_log_box.append(
                "A 臂沙盒運行中：先停 A 沙盒再評估，"
                "避免評估切 env 污染 A 劑量")
            return
        if (getattr(self, "_arm_eval_thread", None) is not None
                and self._arm_eval_thread.is_alive()):
            self.sandbox_log_box.append("對照評估進行中")
            return
        self.arm_eval_btn.setEnabled(False)
        if getattr(self, "arm_h2h_btn", None) is not None:
            self.arm_h2h_btn.setEnabled(False)
        self.sandbox_log_box.append(
            "A-vs-B 直接對打中：B 主體 vs A 對手 200 局…")
        _lbl = getattr(self, "arm_eval_label", None)
        if _lbl is not None:
            _lbl.setText("A-vs-B 直接對打進行中…")

        def work():
            try:
                from parallel_arms import run_head_to_head
                a_weights = None
                getter = getattr(
                    self, "_selected_sandbox_weights", None)
                if callable(getter):
                    a_weights = getter()

                def _progress(done, total, label):
                    if total and (done == total
                                  or done % 10 == 0):
                        self._msg_queue.put((
                            "parallel_eval_progress",
                            f"A-vs-B 直接對打進行中："
                            f"{done}/{total} 局"
                            f"（{done * 100 // total}%）…"))

                result = run_head_to_head(
                    base_dir=self.base_dir, games=200,
                    a_weights=a_weights,
                    progress_callback=_progress)
                text = result.get("text") if result.get("ok") \
                    else ("A-vs-B 直接對打未執行："
                          f"{result.get('error')}")
            except Exception as e:
                text = (f"A-vs-B 直接對打失敗："
                        f"{type(e).__name__}: {e}")
            self._msg_queue.put(("parallel_h2h_done", text))

        self._arm_eval_thread = threading.Thread(
            target=work, daemon=True, name="parallel-arm-h2h")
        self._arm_eval_thread.start()

    def _on_reset_sandbox_params(self):
        """Step116：沙盒參數重設（先備份、再重設）。

        先把目前五個參數（時長、每輪每名局數、每職業 AI
        數量、worker 數、推演策略）以原始字串存成
        data/sandbox_params_backup_<YYYYMMDD_HHMMSS>.json，
        再把各欄位重設回預設值（8／6／10／自動／模型）。
        現值非法（非數字等）時仍備份原文、重設不報錯。
        只改欄位，不動執行中的沙盒任務（進行中也可按；
        執行中任務已在啟動時讀走參數，不受影響），
        重設後在摘要列顯示備份檔路徑。
        """
        def _edit_text(widget):
            try:
                return str(widget.text())
            except Exception:
                return ""

        def _selector_text(widget, default):
            current_text = getattr(widget, "currentText", None)
            if callable(current_text):
                try:
                    text = current_text()
                    if text:
                        return str(text)
                except Exception:
                    pass
            try:
                return str(widget.text())
            except Exception:
                return default

        def _reset_selector(widget, default_text):
            set_index = getattr(widget, "setCurrentIndex", None)
            if callable(set_index):
                try:
                    set_index(0)
                    return
                except Exception:
                    pass
            try:
                widget.setText(default_text)
            except Exception:
                pass

        hours = _edit_text(getattr(self, "sandbox_hours_edit", None))
        games = _edit_text(getattr(self, "sandbox_games_edit", None))
        agents = _edit_text(getattr(self, "sandbox_agents_edit", None))
        workers_text = _selector_text(
            getattr(self, "sandbox_workers_widget", None), "自動")
        policy_text = _selector_text(
            getattr(self, "sandbox_policy_widget", None), "模型（預設）")
        try:
            workers_value = self._selected_sandbox_workers()
        except Exception:
            workers_value = None
        try:
            policy_value = self._selected_sandbox_policy()
        except Exception:
            policy_value = None
        payload = sandbox_params_backup_payload(
            hours, games, agents, workers_text, policy_text,
            copies_per_deck=self._selected_copies_per_deck(),
            workers_value=workers_value, policy_value=policy_value)
        backup_path = ""
        try:
            data_dir = os.path.join(self.base_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            backup_path = os.path.join(
                data_dir,
                sandbox_params_backup_filename(payload["timestamp"]))
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            backup_path = f"（備份寫入失敗：{e}，仍執行重設）"
        defaults = SANDBOX_PARAMS_DEFAULTS
        try:
            self.sandbox_hours_edit.setText(defaults["hours"])
        except Exception:
            pass
        try:
            self.sandbox_games_edit.setText(defaults["games_per_agent"])
        except Exception:
            pass
        try:
            self.sandbox_agents_edit.setText(
                defaults["agents_per_class"])
        except Exception:
            pass
        _reset_selector(getattr(self, "sandbox_workers_widget", None),
                        defaults["workers"])
        _reset_selector(getattr(self, "sandbox_policy_widget", None),
                        defaults["policy"])
        _reset_selector(getattr(self, "sandbox_mode_widget", None),
                        defaults["sandbox_mode"])
        _copies_w = getattr(self, "sandbox_copies_widget", None)
        if _copies_w is not None:
            try:
                _copies_w.setCurrentIndex(
                    SANDBOX_COPIES_PER_DECK_OPTIONS.index(
                        SANDBOX_COPIES_PER_DECK_DEFAULT))
            except Exception:
                try:
                    _copies_w.setText(
                        defaults["copies_per_deck"])
                except Exception:
                    pass
        # 線AV254：重設亦保存，否則下次開啟又還原舊參數
        self._save_sandbox_params(defaults)
        message = (f"沙盒參數已重設為預設值（時長 {defaults['hours']} "
                   f"小時、每輪每名 {defaults['games_per_agent']} 局、"
                   f"每職業 {defaults['agents_per_class']} 名、"
                   f"每套 {defaults['copies_per_deck']} 副本、"
                   f"worker {defaults['workers']}、策略 "
                   f"{defaults['policy']}），舊參數已備份：{backup_path}")
        try:
            self.sandbox_summary_label.setText(message)
        except Exception:
            pass
        try:
            self.sandbox_log_box.append(message)
        except Exception:
            pass
        return backup_path

    def _on_reset_sandbox(self):
        if (getattr(self, "_sandbox_thread", None) is not None
                and self._sandbox_thread.is_alive()):
            self.sandbox_log_box.append(
                "沙盒進行中，請先停止再重置")
            return
        if not getattr(self, "_sandbox_reset_armed", False):
            self._sandbox_reset_armed = True
            self.sandbox_reset_btn.setText(
                "再按一次確認重置（舊狀態封存不刪除）")
            return
        self._sandbox_reset_armed = False
        self.sandbox_reset_btn.setText("重置沙盒")
        # 線LY255：原未傳 sandbox_mode，meta_only 下會封存到
        # 一般模式狀態檔（錯模式）；傳目前選定模式
        result = reset_ladder_sandbox(
            base_dir=self.base_dir,
            sandbox_mode=self._selected_sandbox_mode())
        self.sandbox_log_box.setPlainText(result["message"])
        self.refresh_sandbox()

    def _on_reset_cr_only(self):
        """線LY255（Step309）：只清目前模式 CR，保留模型。

        與「重設AI牌組+清變體」（刪 buffer/回放/全部變體/
        兩模式狀態）不同：只把目前訓練環境模式狀態檔內
        全體 CR 回 1500、個人戰績與淘汰紀錄歸零，模型/
        buffer/牌組名單副本/變體/回放/另一模式/累計輪數
        局數皆保留，舊狀態先備份（ladder_sandbox.
        reset_cr_only）。確認對話框（無對話框環境兩段式
        按鈕）；沙盒運行中拒絕。
        """
        if (getattr(self, "_sandbox_thread", None) is not None
                and self._sandbox_thread.is_alive()):
            self.sandbox_log_box.append(
                "沙盒進行中，請先停止再清 CR")
            return None
        mode = self._selected_sandbox_mode()
        # 兩段式確認期間模式被改：取消武裝，避免清錯模式
        if getattr(self, "_sandbox_reset_cr_armed", False) \
                and getattr(self, "_sandbox_reset_cr_armed_mode",
                            mode) != mode:
            self._sandbox_reset_cr_armed = False
            self.sandbox_reset_cr_btn.setText(
                "只清CR（保留模型/buffer）")
            self.sandbox_log_box.append(
                "訓練環境模式已變更，已取消清 CR 確認，"
                "請重新按「只清CR（保留模型/buffer）」")
            return None
        self._sandbox_reset_cr_armed_mode = mode
        from ladder_sandbox import sandbox_mode_label
        confirmed = self._confirm_step(
            "只清CR（保留模型/buffer）",
            f"只清目前模式（{sandbox_mode_label(mode)}）的 "
            "CR 與個人戰績：全體 CR 回 1500、勝敗和/局數/"
            "先攻與對職業戰績、淘汰紀錄歸零，舊狀態先備份。\n"
            "保留：模型、訓練 buffer、牌組名單/副本、變體、"
            "回放、另一模式狀態、累計輪數/局數。\n"
            "確定執行？",
            "_sandbox_reset_cr_armed",
            self.sandbox_reset_cr_btn,
            "再按一次確認只清CR（保留模型/buffer）",
            "只清CR（保留模型/buffer）")
        if confirmed is not True:
            return None
        from ladder_sandbox import reset_cr_only
        result = reset_cr_only(base_dir=self.base_dir,
                               sandbox_mode=mode)
        self.sandbox_log_box.setPlainText(result["message"])
        self._sandbox_state_signature = None
        self._sandbox_last_info = None
        self.refresh_sandbox()
        return result

    def _on_reset_all_agent_decks(self):
        """Step118：先備份模型（時間命名）再清 AI 牌與變體。

        保留主流構築、匯入牌組、模型備份；刪除清單見
        ladder_sandbox.RESET_DELETED。確認對話框（無對話框
        環境兩段式按鈕）。
        """
        if (getattr(self, "_sandbox_thread", None) is not None
                and self._sandbox_thread.is_alive()):
            self.sandbox_log_box.append("沙盒進行中，請先停止再重設")
            return None
        confirmed = self._confirm_step(
            "重設AI牌組+清變體",
            "將刪除：所有 AI 名單/CR/拿的牌、全部變體牌表與"
            "變體條目、沙盒回放與訓練 buffer。\n"
            "保留：模型參數備份（先以時間命名備份）、檔案庫"
            "高分主流構築、你匯入的牌組、現役模型。\n"
            "重啟訓練時依主流重新產生變體（僅輪替合法卡）。"
            "確定執行？",
            "_sandbox_reset_all_armed",
            self.sandbox_reset_all_btn,
            "再按一次確認重設AI牌組+清變體",
            "重設AI牌組+清變體")
        if confirmed is not True:
            return None
        from ladder_sandbox import reset_all_agent_decks
        result = reset_all_agent_decks(base_dir=self.base_dir)
        self.sandbox_log_box.setPlainText(result["message"])
        self._sandbox_state_signature = None
        self._sandbox_last_info = None
        self.refresh_sandbox()
        self.refresh_database()
        self.refresh_summary()
        return result


    # -- 3 變體演進 -----------------------------------------------------
    def _build_evolution_tab(self):
        tab = QWidget()
        layout = self._tab_layout()
        layout.addWidget(self._section_label("變體演進"))
        hint = QLabel(
            "步驟 3 變體演進：電腦以你的牌組為母體，自動嘗試"
            "「換掉 1-3 張牌」的組合並與主流模擬對打評分，"
            "留高分者下一代繼續換牌。結果會逐卡列出移除/"
            "加入哪些牌，你可自行決定要不要照著改。")
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)
        self.evolution_parent_label = QLabel("")
        self.evolution_parent_label.setObjectName("hintLabel")
        layout.addWidget(self.evolution_parent_label)
        param_row = QHBoxLayout()
        generations_label = QLabel("世代")
        generations_label.setObjectName("hintLabel")
        param_row.addWidget(generations_label)
        self.evolution_generations_edit = QLineEdit()
        self.evolution_generations_edit.setText(
            str(DEFAULT_EVOLUTION_GENERATIONS))
        self.evolution_generations_edit.setPlaceholderText(
            f"世代（預設 {DEFAULT_EVOLUTION_GENERATIONS}）")
        param_row.addWidget(self.evolution_generations_edit)
        population_label = QLabel("族群")
        population_label.setObjectName("hintLabel")
        param_row.addWidget(population_label)
        self.evolution_population_edit = QLineEdit()
        self.evolution_population_edit.setText(
            str(DEFAULT_EVOLUTION_POPULATION))
        self.evolution_population_edit.setPlaceholderText(
            f"族群（預設 {DEFAULT_EVOLUTION_POPULATION}）")
        param_row.addWidget(self.evolution_population_edit)
        self.variant_evolution_btn = QPushButton("以使用中牌組演進變體")
        self.variant_evolution_btn.clicked.connect(
            self._on_start_variant_evolution)
        param_row.addWidget(self._primary(self.variant_evolution_btn))
        self.variant_evolution_stop_btn = QPushButton("停止變體演進")
        self.variant_evolution_stop_btn.clicked.connect(
            self._on_stop_variant_evolution)
        self.variant_evolution_stop_btn.setEnabled(False)
        param_row.addWidget(self.variant_evolution_stop_btn)
        layout.addLayout(param_row)
        secondary_hint = QLabel(
            "次要選項：全主流演進（evolution.run_evolution，"
            "以全部主流構築為母體，與匯入牌組無關）。")
        secondary_hint.setObjectName("hintLabel")
        layout.addWidget(secondary_hint)
        evolution_row = QHBoxLayout()
        self.evolution_btn = QPushButton("啟動全主流演進（次要）")
        self.evolution_btn.clicked.connect(self._on_start_evolution)
        evolution_row.addWidget(self.evolution_btn)
        self.evolution_stop_btn = QPushButton("停止全主流演進")
        self.evolution_stop_btn.clicked.connect(self._on_stop_evolution)
        self.evolution_stop_btn.setEnabled(False)
        evolution_row.addWidget(self.evolution_stop_btn)
        layout.addLayout(evolution_row)
        self.evolution_progress = self._progress_bar()
        if self.evolution_progress is not None:
            layout.addWidget(self.evolution_progress)
        self.evolution_log_box = self._result_box("演進結果將顯示在這裡（世代勝率 / 換牌明細：移除與加入哪些牌）")
        layout.addWidget(self.evolution_log_box)
        tab.setLayout(layout)
        return tab

    def _on_start_variant_evolution(self):
        if (getattr(self, "_variant_evolution_thread", None) is not None
                and self._variant_evolution_thread.is_alive()):
            self._append_evolution_log("變體演進已在執行中，請等它完成")
            return
        # manager 已載入且確定無使用中牌組時直接明示，不啟背景工作
        if self._deck_manager is not None:
            name, count = self._active_deck_info()
            if not workflow_state(name, count)["has_active_deck"]:
                self._append_evolution_log(
                    "尚無使用中牌組：請先在「1 匯入牌組」以分享"
                    "連結/QR 匯入，再回來演進變體")
                return
        try:
            generations = max(1, int(
                self.evolution_generations_edit.text().strip()
                or str(DEFAULT_EVOLUTION_GENERATIONS)))
            population = max(2, int(
                self.evolution_population_edit.text().strip()
                or str(DEFAULT_EVOLUTION_POPULATION)))
        except ValueError:
            self._append_evolution_log("世代/族群參數須為正整數")
            return
        self._variant_evolution_stop = False
        self.variant_evolution_btn.setEnabled(False)
        self.variant_evolution_stop_btn.setEnabled(True)
        self._set_progress(getattr(self, "evolution_progress", None), True)
        self._append_evolution_log(
            f"啟動變體演進（背景執行，{generations} 世代、"
            f"族群 {population}）…")

        def work():
            outcome = start_variant_evolution(
                manager=self._deck_manager,
                generations=generations, population=population,
                base_dir=self.base_dir,
                log_callback=lambda msg: self._msg_queue.put(
                    ("variant_evo_log", str(msg))),
                should_stop=lambda: self._variant_evolution_stop)
            self._msg_queue.put(("variant_evo_done", outcome))

        self._variant_evolution_thread = threading.Thread(
            target=work, daemon=True, name="variant-evolution")
        self._variant_evolution_thread.start()

    def _on_stop_variant_evolution(self):
        self._variant_evolution_stop = True
        self._append_evolution_log(
            "已要求停止：將在目前世代邊界停止…")
        self.variant_evolution_stop_btn.setEnabled(False)

    def _on_start_evolution(self):
        if (self._evolution_thread is not None
                and self._evolution_thread.is_alive()):
            self._append_evolution_log("全主流演進已在執行中，請等它完成")
            return
        self._evolution_stop = False
        self.evolution_btn.setEnabled(False)
        self.evolution_stop_btn.setEnabled(True)
        self._set_progress(getattr(self, "evolution_progress", None), True)
        self._append_evolution_log("啟動全主流演進（背景執行）…")

        def work():
            outcome = start_evolution(
                log_callback=lambda msg: self._msg_queue.put(
                    ("evo_log", str(msg))),
                base_dir=self.base_dir,
                should_stop=lambda: self._evolution_stop)
            self._msg_queue.put(("evo_done", outcome))

        self._evolution_thread = threading.Thread(
            target=work, daemon=True, name="evolution")
        self._evolution_thread.start()

    def _on_stop_evolution(self):
        self._evolution_stop = True
        self._append_evolution_log(
            "已要求停止：將在目前世代邊界停止…")
        self.evolution_stop_btn.setEnabled(False)

    def _append_evolution_log(self, message):
        self.evolution_log_box.append(str(message))

    # -- 背景訊息輪詢（QTimer，主執行緒更新 UI） ----------------------

    # -- 7 打牌助手（Step80，最終用途 live overlay） --------------
    def _build_live_tab(self):
        tab = QWidget()
        layout = self._tab_layout()
        layout.addWidget(self._section_label("實戰打牌助手（最終用途）"))
        hint = QLabel(
            "模型訓練的最終用途：實戰打牌助手。開啟後切回遊戲"
            "（1920×1080 無邊框視窗、保持遊戲前景），"
            "Alt+S 顯示建議步驟與預估勝率，Alt+H 展開/收合"
            "記牌器（剩餘牌庫/對手推斷/換牌建議）。")
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        model_row = QHBoxLayout()
        model_label = QLabel("模型參數")
        model_label.setObjectName("hintLabel")
        model_row.addWidget(model_label)
        # 線CL255：改名/刪除/備份內建下拉清單每列，
        # 移除外部舊刪除按鈕與備份名稱列（Nai：不好用）
        self.live_model_combo = \
            _ModelComboBox() if QComboBox else None
        if self.live_model_combo is not None:
            model_row.addWidget(self.live_model_combo)
            self._wire_model_combo(self.live_model_combo, "live")
        self.live_model_hint = QLabel(
            "點下拉清單每列可改名/刪除，底部可備份")
        self.live_model_hint.setObjectName("hintLabel")
        model_row.addWidget(self.live_model_hint)
        layout.addLayout(model_row)
        row = QHBoxLayout()
        self.live_start_btn = self._primary(
            QPushButton("開啟打牌助手"))
        self.live_start_btn.clicked.connect(
            lambda checked=False: self._on_live_start())
        row.addWidget(self.live_start_btn)
        self.live_stop_btn = QPushButton("停止打牌助手")
        self.live_stop_btn.clicked.connect(
            lambda checked=False: self._on_live_stop())
        self.live_stop_btn.setEnabled(False)
        row.addWidget(self.live_stop_btn)
        self.live_refresh_btn = QPushButton("重新檢查就緒狀態")
        self.live_refresh_btn.clicked.connect(
            lambda checked=False: self.refresh_live())
        row.addWidget(self.live_refresh_btn)
        layout.addLayout(row)
        self.live_tab_status_label = QLabel("打牌助手未開啟")
        self.live_tab_status_label.setObjectName("hintLabel")
        layout.addWidget(self.live_tab_status_label)
        self.live_readiness_box = self._result_box(
            "就緒檢查將顯示在這裡")
        layout.addWidget(self.live_readiness_box)
        if _live_assistant is not None:
            help_text = "\n".join(_live_assistant.HOTKEY_HELP)
        else:
            help_text = "live_assistant 模組不可用"
        self.live_help_label = QLabel(help_text)
        self.live_help_label.setObjectName("hintLabel")
        self.live_help_label.setWordWrap(True)
        layout.addWidget(self.live_help_label)
        # Step114E：診斷與報告（P2-3/4/5/6；P2-1/P2-2 需 IPC 先不做）
        layout.addWidget(self._section_label("診斷與報告（不需打指令）"))
        diag_hint = QLabel(
            "感知診斷需開啟遊戲視窗（1920×1080 無邊框、前景），"
            "其餘三項為本地讀檔／檢查；診斷、勝率報告與主流檢查"
            "在背景執行，不卡 UI。")
        diag_hint.setObjectName("hintLabel")
        diag_hint.setWordWrap(True)
        layout.addWidget(diag_hint)
        diag_row = QHBoxLayout()
        self.live_diag_btn = QPushButton("感知診斷")
        self.live_diag_btn.clicked.connect(
            lambda checked=False: self._on_live_diag())
        diag_row.addWidget(self.live_diag_btn)
        self.live_match_report_btn = QPushButton("實戰勝率報告")
        self.live_match_report_btn.clicked.connect(
            lambda checked=False: self._on_live_match_report())
        diag_row.addWidget(self.live_match_report_btn)
        self.live_check_meta_btn = QPushButton("主流構築檢查")
        self.live_check_meta_btn.clicked.connect(
            lambda checked=False: self._on_live_check_meta())
        diag_row.addWidget(self.live_check_meta_btn)
        self.live_audit_btn = QPushButton("牌效稽核報告")
        self.live_audit_btn.clicked.connect(
            lambda checked=False: self._on_live_audit())
        diag_row.addWidget(self.live_audit_btn)
        layout.addLayout(diag_row)
        self.live_diag_box = self._result_box("診斷／報告結果將顯示在這裡")
        layout.addWidget(self.live_diag_box)
        tab.setLayout(layout)
        return tab

    def _live_status(self):
        if self._live_process is None:
            return {"state": "stopped", "pid": None,
                    "uptime_sec": None, "exit_code": None,
                    "stop_requested": False}
        return self._live_process.status()

    def _refresh_live_model_combo(self):
        """Step118：列現役+時間備份模型；無備份明示尚無。"""
        combo = getattr(self, "live_model_combo", None)
        if combo is None:
            return []
        try:
            from model_registry import list_model_options
            options = list_model_options(self.base_dir)
        except Exception:
            options = []
        current = combo.currentData() if hasattr(
            combo, "currentData") else None
        combo.clear()
        for opt in options:
            combo.addItem(opt["label"], opt["path"])
        if current:
            for i, opt in enumerate(options):
                if opt["path"] == current:
                    combo.setCurrentIndex(i)
                    break
        hint = getattr(self, "live_model_hint", None)
        if hint is not None:
            hint.setText("" if options else
                         "尚無模型參數（現役與備份皆無）")
        self._update_live_model_delete_enabled()
        return options

    # -- 線CL255：模型下拉清單內建改名/刪除/備份 -------------
    def _wire_model_combo(self, combo, kind):
        if combo is not None and hasattr(
                combo, "set_model_menu_handlers"):
            combo.set_model_menu_handlers(
                rows_provider=lambda: self._model_rows(),
                on_select=lambda path:
                    self._on_model_row_select(kind, path),
                on_rename=lambda path:
                    self._on_rename_model(kind, path),
                on_delete=lambda path:
                    self._on_delete_model(kind, path),
                on_backup=lambda:
                    self._on_backup_model(kind))

    def _model_hint(self, kind):
        return getattr(self, "sandbox_model_hint", None) \
            if kind == "sandbox" else \
            getattr(self, "live_model_hint", None)

    def _set_model_hint(self, kind, text):
        hint = self._model_hint(kind)
        if hint is not None:
            hint.setText(text)

    def _protected_model_paths(self):
        """運行中權重：沙盒選定（沙盒運行時）/助手使用中。"""
        protected = []
        if self._sandbox_running():
            protected.append(self._selected_sandbox_weights())
        if self._live_status().get("state") == "running":
            protected.append(
                getattr(self, "_live_running_weights", None))
        return [x for x in protected if x]

    def _model_rows(self):
        try:
            from model_registry import (
                build_model_rows, list_model_options)
            return build_model_rows(
                list_model_options(self.base_dir), self.base_dir,
                protected_paths=self._protected_model_paths())
        except Exception:
            return []

    @staticmethod
    def _set_combo_path(combo, path):
        if combo is None or not path:
            return False
        try:
            for i in range(combo.count()):
                data = combo.itemData(i)
                if data and os.path.realpath(data) == \
                        os.path.realpath(path):
                    combo.setCurrentIndex(i)
                    return True
        except Exception:
            pass
        return False

    def _refresh_both_model_combos(self, kind):
        # 來源頁先刷新（既有測試/行為順序），另一頁同步
        if kind == "sandbox":
            self._refresh_sandbox_model_combo()
            self._refresh_live_model_combo()
        else:
            self._refresh_live_model_combo()
            self._refresh_sandbox_model_combo()

    def _on_model_row_select(self, kind, path):
        combo = getattr(self, "sandbox_model_combo", None) \
            if kind == "sandbox" else \
            getattr(self, "live_model_combo", None)
        if combo is None or not path:
            return {"ok": False, "error": "未選取"}
        if not self._set_combo_path(combo, path):
            # 清單開啟後檔案已被改名/刪除：刷新後明示
            self._refresh_both_model_combos(kind)
            self._set_model_hint(kind, "模型清單已更新，請重新選擇")
            return {"ok": False, "error": "清單已更新"}
        return {"ok": True, "path": path}

    def _ask_model_name(self, title, label, initial=""):
        """彈命名輸入；回 (text, ok)。無對話框環境明示。"""
        if QInputDialog is None:
            return "", False
        try:
            text, ok = QInputDialog.getText(
                self, title, label, text=initial)
            return str(text or ""), bool(ok)
        except Exception:
            return "", False

    def _on_rename_model(self, kind, path, new_name=None):
        """清單每列「改名」：原地改名，不必先選取該列。"""
        if not path:
            self._set_model_hint(kind, "未選取模型，無法改名")
            return {"ok": False, "error": "未選取"}
        if new_name is None:
            stem = os.path.basename(path)
            if stem.lower().endswith(".pt"):
                stem = stem[:-3]
            new_name, ok = self._ask_model_name(
                "改名模型", "新名稱（.pt 自動保留）", stem)
            if not ok:
                self._set_model_hint(kind, "已取消改名")
                return {"ok": False, "cancelled": True}
        try:
            from model_registry import rename_model_backup
            result = rename_model_backup(
                path, new_name, self.base_dir,
                protected_paths=self._protected_model_paths())
        except Exception as e:
            result = {"ok": False, "error": str(e)}
        if result.get("ok"):
            # 兩下拉同步；原本選著舊路徑者跟隨新路徑
            live_sel = self._selected_live_weights()
            self._refresh_both_model_combos(kind)
            if live_sel and os.path.realpath(live_sel) == \
                    os.path.realpath(path):
                self._set_combo_path(
                    getattr(self, "live_model_combo", None),
                    result["path"])
            self._set_model_hint(
                kind, f"已改名為 {result.get('name', '')}")
        else:
            self._set_model_hint(
                kind, result.get("error", "改名失敗"))
        return result

    def _on_delete_model(self, kind, path):
        """清單每列「刪除」：不必先選取；保護沿用既有。

        現役/運行中不可刪（registry + protected 雙重把關），
        確認對話框顯示檔名/大小/時間；刪後兩下拉同步，
        選取回退現役（沙盒 selected 由 _after_model_deleted
        改回現役，助手下拉刷新後選第一列=現役）。
        """
        if not path:
            self._set_model_hint(kind, "未選取模型，無法刪除")
            return {"ok": False, "error": "未選取"}
        protected = self._protected_model_paths()
        if any(os.path.realpath(path) == os.path.realpath(x)
               for x in protected):
            msg = "使用中（運行中）模型不可刪除"
            self._set_model_hint(kind, msg)
            return {"ok": False, "error": msg}
        try:
            from model_registry import (delete_model_backup,
                                        describe_model_file,
                                        is_deletable_backup)
            if not is_deletable_backup(path, self.base_dir):
                msg = "只能刪除備份模型，現役不可刪"
                self._set_model_hint(kind, msg)
                return {"ok": False, "error": msg}
            info = describe_model_file(path)
        except Exception as e:
            msg = f"無法讀取模型資訊：{e}"
            self._set_model_hint(kind, msg)
            return {"ok": False, "error": msg}
        # 外部刪除按鈕已移除；兩段式 fallback 用暫時按鈕承載
        # armed 文字（真實 Qt 走 QMessageBox 確認對話框）
        btn = getattr(self, f"{kind}_model_delete_btn", None)
        if btn is None and QPushButton is not None:
            try:
                btn = QPushButton("刪除")
            except Exception:
                btn = None
        confirmed = self._confirm_step(
            "刪除模型參數",
            f"確定刪除？此操作不可復原。\n檔名：{info['name']}\n"
            f"大小：{info['size_mb']} MB（{info['size_bytes']} bytes）\n"
            f"時間：{info['mtime']}",
            f"_{kind}_model_delete_armed", btn,
            "再按一次確認刪除", "刪除")
        if confirmed is None:
            self._set_model_hint(
                kind, f"待確認刪除 {info['name']}，再按一次確認")
            return {"ok": False, "pending": True}
        if not confirmed:
            self._set_model_hint(kind, "已取消刪除")
            return {"ok": False, "cancelled": True}
        result = delete_model_backup(
            path, self.base_dir, protected_paths=protected)
        if result.get("ok"):
            self._after_model_deleted(path)
        self._refresh_both_model_combos(kind)
        self._set_model_hint(
            kind,
            f"已刪除 {result.get('name', '')}"
            if result.get("ok")
            else result.get("error", "刪除失敗"))
        return result

    # -- Step343：批量刪除備份 --------------------------------
    def _batch_delete_protection(self):
        """批量刪除保護 (paths, reasons)：選定/訓練中＋
        評估快照錨＋各評估下拉選定（Step350）。

        006 教訓：對照評估快照下拉選定的錨不在原保護清單，
        批量刪除全選/保留最新5 會直接刪掉判讀錨。現保護：
        manifest 起始 checkpoint（snapshot_anchor_paths）、
        對照評估快照下拉、模型進度主體/對手下拉選定者，
        reason 明示於對話框且不可勾選。
        """
        paths = list(self._protected_model_paths())
        reasons = {}
        for getter in (self._selected_sandbox_weights,
                       self._selected_live_weights):
            try:
                path = getter()
            except Exception:
                path = None
            if path:
                paths.append(path)
        try:
            from parallel_arms import snapshot_anchor_paths
            for path in snapshot_anchor_paths(self.base_dir):
                reasons[path] = "雙臂起始錨"
        except Exception:
            pass
        combo = getattr(self, "arm_snapshot_combo", None)
        if combo is not None:
            path = self._combo_current_data(combo)
            if path:
                reasons.setdefault(path, "對照評估快照")
        for kind, reason in (("subject", "評估主體"),
                             ("snapshot", "評估快照")):
            try:
                path = self._selected_model_progress_path(kind)
            except Exception:
                path = None
            if path:
                reasons.setdefault(path, reason)
        paths.extend(reasons)
        return paths, reasons

    def _batch_delete_protected_paths(self):
        return self._batch_delete_protection()[0]

    def _on_batch_delete_backups(self, kind="sandbox"):
        """批量刪除 data/model_backups 備份（勾選對話框）。

        使用中（選定/訓練中）列灰掉不可勾；全選/全不選/
        保留最新 5 份快捷；刪除前確認明示數量與總大小、
        不可復原；刪後刷新兩下拉＋對照快照清單，失敗
        逐筆明示不假成功。data_arm_b 備份不在範圍。
        """
        if QDialog is None or QCheckBox is None \
                or QScrollArea is None:
            self._set_model_hint(
                kind, "批量刪除備份對話框不可用（缺 Qt 元件）")
            return {"ok": False, "error": "對話框不可用"}
        try:
            from model_registry import (
                delete_model_backups_batch, list_backup_entries,
                select_batch_delete_paths,
                summarize_batch_delete)
            protected, protected_reasons = \
                self._batch_delete_protection()
            entries = list_backup_entries(
                self.base_dir, protected_paths=protected,
                protected_reasons=protected_reasons)
        except Exception as e:
            self._set_model_hint(kind, f"讀取備份清單失敗：{e}")
            return {"ok": False, "error": str(e)}
        dialog = QDialog(self)
        dialog.setWindowTitle("批量刪除備份")
        try:
            dialog.resize(640, 560)
            dialog.setMinimumWidth(520)
        except Exception:
            pass
        layout = QVBoxLayout()
        hint = QLabel(
            "勾選要刪除的備份（data/model_backups）；"
            "使用中/評估快照錨不可勾選。刪除不可復原。")
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        checks = []  # [(QCheckBox, entry)]
        summary_label = QLabel("")
        summary_label.setObjectName("hintLabel")
        summary_label.setWordWrap(True)
        delete_btn = QPushButton("刪除已勾選")
        try:
            delete_btn.setObjectName("dangerButton")
        except Exception:
            pass

        def _selected_paths():
            return [e["path"] for cb, e in checks
                    if cb.isChecked()]

        def _refresh_summary():
            summary = summarize_batch_delete(
                entries, _selected_paths())
            summary_label.setText(
                f"已勾選 {summary['count']} 份，"
                f"共 {summary['size_label']}")
            delete_btn.setEnabled(summary["count"] > 0)
            return summary

        def _apply_shortcut(mode):
            picked = select_batch_delete_paths(
                entries, mode, keep_latest=5)
            for cb, e in checks:
                cb.setChecked(e["path"] in picked)
            _refresh_summary()

        shortcut_row = QHBoxLayout()
        for text, mode in (("全選", "all"),
                           ("全不選", "none"),
                           ("保留最新 5 份", "keep_latest")):
            btn = QPushButton(text)
            btn.setEnabled(bool(entries))
            btn.clicked.connect(
                lambda checked=False, m=mode:
                _apply_shortcut(m))
            shortcut_row.addWidget(btn)
        layout.addLayout(shortcut_row)
        scroll = QScrollArea()
        try:
            scroll.setWidgetResizable(True)
        except Exception:
            pass
        list_widget = QWidget()
        list_layout = QVBoxLayout()
        if not entries:
            empty = QLabel("尚無備份（model_backups 內沒有備份檔）")
            empty.setObjectName("hintLabel")
            empty.setWordWrap(True)
            list_layout.addWidget(empty)
        for entry in entries:
            row = QHBoxLayout()
            cb = QCheckBox()
            cb.setEnabled(bool(entry["can_delete"]))
            cb.stateChanged.connect(
                lambda _state=0: _refresh_summary())
            row.addWidget(cb)
            text = (f"{entry['name']}"
                    f"（{entry['mtime']} · "
                    f"{entry['size_label']}）")
            if entry["in_use"]:
                text += f"【{entry.get('reason') or '使用中'}】"
            label = QLabel(text)
            label.setWordWrap(True)
            try:
                row.addWidget(label, 1)
            except TypeError:
                row.addWidget(label)
            list_layout.addLayout(row)
            checks.append((cb, entry))
        try:
            list_layout.addStretch(1)
        except Exception:
            pass
        list_widget.setLayout(list_layout)
        scroll.setWidget(list_widget)
        layout.addWidget(scroll)
        layout.addWidget(summary_label)
        button_row = QHBoxLayout()
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        button_row.addWidget(cancel_btn)
        button_row.addWidget(delete_btn)
        layout.addLayout(button_row)
        dialog.setLayout(layout)
        _refresh_summary()

        def _confirm_and_delete():
            summary = _refresh_summary()
            if summary["count"] <= 0:
                return
            names = "\n".join(
                f"・{n}" for n in summary["names"][:20])
            if summary["count"] > 20:
                names += f"\n…等共 {summary['count']} 份"
            confirmed = self._confirm_step(
                "批量刪除備份",
                f"確定刪除 {summary['count']} 份備份，"
                f"共 {summary['size_label']}？"
                f"此操作不可復原。\n{names}",
                "_batch_delete_armed", delete_btn,
                "再按一次確認刪除", "刪除已勾選")
            if confirmed is None:
                summary_label.setText(
                    f"待確認刪除 {summary['count']} 份，"
                    "再按一次確認")
                return
            if not confirmed:
                summary_label.setText("已取消刪除")
                return
            result = delete_model_backups_batch(
                _selected_paths(), self.base_dir,
                protected_paths=protected)
            for item in result["deleted"]:
                self._after_model_deleted(item["path"])
            dialog.accept()
            self._refresh_both_model_combos(kind)
            self._refresh_arm_snapshot_combo()
            msg = (f"已刪除 {len(result['deleted'])} 份備份，"
                   f"釋放 {result['freed_label']}")
            if result["failed"]:
                failed = "；".join(
                    f"{f['name']}（{f['error']}）"
                    for f in result["failed"])
                msg += (f"；失敗 {len(result['failed'])} 份："
                        f"{failed}")
            self._set_model_hint(kind, msg)
            self._batch_delete_last_result = result

        delete_btn.clicked.connect(
            lambda checked=False: _confirm_and_delete())
        self._batch_delete_last_result = None
        try:
            dialog.exec()
        except Exception:
            try:
                dialog.show()
            except Exception:
                pass
        return self._batch_delete_last_result or {
            "ok": False, "cancelled": True}

    def _on_backup_model(self, kind, name=None):
        """清單底部「＋備份目前模型」：彈命名，空=自動時間。

        沙盒頁備份選定模型、助手頁備份現役（沿用既有語意）。
        """
        if name is None:
            name, ok = self._ask_model_name(
                "備份模型", "備份名稱（空=自動時間命名）", "")
            if not ok:
                self._set_model_hint(kind, "已取消備份")
                return {"ok": False, "cancelled": True}
        try:
            from model_registry import (
                backup_current_model, backup_model_file,
                current_weights_path)
            if kind == "sandbox":
                src = self._selected_sandbox_weights() or \
                    current_weights_path(self.base_dir)
                dst = backup_model_file(
                    src, base_dir=self.base_dir, custom_name=name)
            else:
                dst = backup_current_model(
                    self.base_dir, custom_name=name)
        except Exception as e:
            self._set_model_hint(kind, f"備份失敗：{e}")
            return {"ok": False, "error": str(e)}
        if not dst:
            self._set_model_hint(kind, "尚無模型可備份")
            return {"ok": False, "error": "尚無模型"}
        self._refresh_both_model_combos(kind)
        self._set_model_hint(
            kind, f"已備份 {os.path.basename(dst)}")
        return {"ok": True, "path": dst}

    # 既有入口保留（舊測試/外部呼叫相容）：預設作用於選定列
    def _on_delete_live_model(self, path=None):
        return self._on_delete_model(
            "live", path or self._selected_live_weights())

    def _on_delete_sandbox_model(self, path=None):
        return self._on_delete_model(
            "sandbox", path or self._selected_sandbox_weights())

    def _on_backup_live_model(self, name=None):
        if name is None:
            edit = getattr(self, "live_model_name_edit", None)
            name = edit.text() if edit is not None else None
        return self._on_backup_model("live", name)

    def _on_backup_sandbox_model(self, name=None):
        if name is None:
            edit = getattr(self, "sandbox_model_name_edit", None)
            name = edit.text() if edit is not None else None
        return self._on_backup_model("sandbox", name)

    def _sandbox_running(self):
        t = getattr(self, "_sandbox_thread", None)
        return bool(t is not None and t.is_alive())

    def _after_model_deleted(self, path):
        """Step128：刪的是沙盒選定模型時改回現役。"""
        try:
            from model_registry import (
                SANDBOX_SELECTED_REL, current_weights_path,
                save_sandbox_selected_model)
            # 刪後檔案不存在，load 會回退現役比對不到；
            # 讀原始記錄，指向被刪檔時改回現役（防同名新
            # 備份日後讓舊選取復活）
            selected = None
            try:
                with open(os.path.join(
                        self.base_dir, SANDBOX_SELECTED_REL),
                        encoding="utf-8") as f:
                    stored = json.load(f).get("weights_path")
                if stored:
                    selected = stored if os.path.isabs(stored) \
                        else os.path.join(self.base_dir, stored)
            except Exception:
                selected = None
            if selected and os.path.realpath(selected) == \
                    os.path.realpath(path):
                save_sandbox_selected_model(
                    current_weights_path(self.base_dir),
                    self.base_dir)
        except Exception:
            pass

    def _update_live_model_delete_enabled(self):
        # 外部按鈕已移除（CL255）；保留供舊呼叫，btn 缺席即略過
        btn = getattr(self, "live_model_delete_btn", None)
        if btn is None:
            return
        path = self._selected_live_weights()
        ok = bool(path) and any(
            os.path.realpath(r["path"]) == os.path.realpath(path)
            and r["can_delete"] for r in self._model_rows())
        btn.setEnabled(ok)

    def _update_sandbox_model_delete_enabled(self):
        btn = getattr(self, "sandbox_model_delete_btn", None)
        if btn is None:
            return
        path = self._selected_sandbox_weights()
        ok = bool(path) and any(
            os.path.realpath(r["path"]) == os.path.realpath(path)
            and r["can_delete"] for r in self._model_rows())
        btn.setEnabled(ok)


    def _refresh_sandbox_model_combo(self):
        combo = getattr(self, "sandbox_model_combo", None)
        if combo is None:
            return []
        try:
            from model_registry import (
                list_model_options,
                load_sandbox_selected_model)
            options = list_model_options(self.base_dir)
            selected = load_sandbox_selected_model(self.base_dir)
        except Exception:
            options, selected = [], None
        # 線H26：clear/addItem 拋錯原 signals 永久封鎖
        if hasattr(combo, "blockSignals"):
            combo.blockSignals(True)
        try:
            combo.clear()
            valid = [o for o in options if isinstance(o, dict)
                     and o.get("label") and o.get("path")] \
                if isinstance(options, (list, tuple)) else []
            for opt in valid:
                combo.addItem(opt["label"], opt["path"])
            for i, opt in enumerate(valid):
                if selected and os.path.realpath(
                        opt["path"]) == os.path.realpath(selected):
                    combo.setCurrentIndex(i)
                    break
            options = valid
        finally:
            if hasattr(combo, "blockSignals"):
                combo.blockSignals(False)
        try:
            # 線MG255：窄寬 elide 時完整模型名看 tooltip
            combo.setToolTip(combo.currentText())
        except Exception:
            pass
        running = bool(
            getattr(self, "_sandbox_thread", None) is not None
            and self._sandbox_thread.is_alive())
        combo.setEnabled(not running)
        self._update_sandbox_model_delete_enabled()
        return options

    def _selected_sandbox_weights(self):
        combo = getattr(self, "sandbox_model_combo", None)
        if combo is not None and hasattr(combo, "currentData"):
            path = combo.currentData()
            if path:
                return path
        try:
            from model_registry import \
                load_sandbox_selected_model
            return load_sandbox_selected_model(self.base_dir)
        except Exception:
            return None

    def _on_sandbox_model_changed(self):
        running = bool(
            getattr(self, "_sandbox_thread", None) is not None
            and self._sandbox_thread.is_alive())
        if running:
            self.sandbox_model_hint.setText(
                "沙盒運行中不可切換模型")
            self._refresh_sandbox_model_combo()
            return {"ok": False, "error": "運行中不可切換"}
        path = self._selected_sandbox_weights()
        if not path:
            return {"ok": False, "error": "未選取"}
        try:
            from model_registry import \
                save_sandbox_selected_model
            save_sandbox_selected_model(path, self.base_dir)
        except Exception as e:
            self.sandbox_model_hint.setText(f"儲存失敗：{e}")
            return {"ok": False, "error": str(e)}
        self.sandbox_model_hint.setText(
            f"訓練模型：{os.path.basename(path)}"
            "（更新寫回此檔）")
        return {"ok": True, "path": path}

    def _selected_live_weights(self):
        combo = getattr(self, "live_model_combo", None)
        if combo is None or not hasattr(combo, "currentData"):
            return None
        return combo.currentData() or None

    def refresh_live(self):
        """刷新打牌助手狀態列/按鈕/就緒檢查（頂部與分頁同步）。"""
        status = self._live_status()
        running = status.get("state") == "running"
        self._refresh_live_model_combo()
        if _live_assistant is not None:
            text = _live_assistant.format_live_status(status)
        else:
            text = "打牌助手模組不可用"
        for attr in ("live_status_label", "live_tab_status_label"):
            label = getattr(self, attr, None)
            if label is not None:
                label.setText(text)
        toggle = getattr(self, "live_toggle_btn", None)
        if toggle is not None:
            toggle.setText("停止打牌助手" if running
                           else "開啟打牌助手（Alt+S/Alt+H）")
        start_btn = getattr(self, "live_start_btn", None)
        if start_btn is not None:
            start_btn.setEnabled(not running)
        stop_btn = getattr(self, "live_stop_btn", None)
        if stop_btn is not None:
            stop_btn.setEnabled(running)
        box = getattr(self, "live_readiness_box", None)
        if box is not None and _live_assistant is not None:
            name, count = self._active_deck_info()
            readiness = _live_assistant.live_readiness(
                self.base_dir, active_deck_name=name,
                active_deck_count=count,
                weights_path=self._selected_live_weights())
            box.setPlainText(
                _live_assistant.format_live_readiness(readiness))
        self._live_last_state = status.get("state")
        return status

    def _on_live_start(self):
        if self._live_process is None:
            self.live_status_label.setText("打牌助手模組不可用")
            return None
        name, count = self._active_deck_info()
        weights_path = self._selected_live_weights()
        readiness = _live_assistant.live_readiness(
            self.base_dir, active_deck_name=name,
            active_deck_count=count, weights_path=weights_path)
        if not readiness["ready"]:
            # 缺必要檔案明示不開啟，不讓子程序起來才崩
            self.refresh_live()
            self.live_status_label.setText(
                "未就緒，缺少：" + "、".join(
                    readiness["missing_required"])
                + "（見「7 打牌助手」就緒檢查）")
            return {"ok": False, "message": "未就緒"}
        result = self._live_process.start(
            weights_path=weights_path)
        if result.get("ok", True):
            self._live_running_weights = weights_path
        self.refresh_live()
        if result.get("message"):
            self.live_status_label.setText(result["message"])
        return result

    def _on_live_stop(self):
        if self._live_process is None:
            return None
        result = self._live_process.stop()
        self._live_running_weights = None
        self.refresh_live()
        if result.get("message"):
            self.live_status_label.setText(result["message"])
        return result

    def _on_live_toggle(self):
        if self._live_status().get("state") == "running":
            return self._on_live_stop()
        return self._on_live_start()

    def _maybe_refresh_live(self):
        """timer 輪詢：狀態變化（自行結束）或運行中更新運行時間。"""
        if self._live_process is None:
            return
        status = self._live_status()
        if (status.get("state") != self._live_last_state
                or status.get("state") == "running"):
            self.refresh_live()

    def _poll_queue(self):
        self._maybe_refresh_live()
        self._maybe_auto_refresh_sandbox()
        self._maybe_refresh_arm_status()
        while True:
            try:
                kind, payload = self._msg_queue.get_nowait()
            except queue.Empty:
                return
            if kind == "update_check_done":
                self._apply_update_check(payload)
            elif kind == "update_done":
                self._apply_update_done(payload)
            elif kind in ("evo_log", "variant_evo_log"):
                self._append_evolution_log(payload)
            elif kind == "variant_evo_done":
                self._append_evolution_log(
                    format_variant_evolution_result(payload))
                self.variant_evolution_btn.setEnabled(True)
                self.variant_evolution_stop_btn.setEnabled(False)
                self._set_progress(
                    getattr(self, "evolution_progress", None), False)
                if payload.get("ok"):
                    self.refresh_database()
                    self.refresh_status()
                    self.refresh_summary()
            elif kind == "evo_done":
                self._append_evolution_log(
                    payload.get("message") or "自我演進結束")
                if payload.get("ok") and payload.get("result") is not None:
                    text = str(payload["result"])
                    if len(text) > 2000:
                        text = text[:2000] + "…（截斷）"
                    self._append_evolution_log(f"結果：{text}")
                self.evolution_btn.setEnabled(True)
                self.evolution_stop_btn.setEnabled(False)
                self._set_progress(
                    getattr(self, "evolution_progress", None), False)
                self.refresh_database()
                self.refresh_status()
            elif kind == "deck_import_done":
                self.import_result_box.setPlainText(
                    format_deck_import_result(payload))
                self._set_deck_import_buttons_enabled(True)
                if payload.get("ok"):
                    self._auto_dedupe_after_import()
                    self.refresh_database()
                    self.refresh_summary()
            elif kind == "training_import_done":
                self.training_result_box.setPlainText(
                    format_training_deck_result(payload))
                self._set_training_import_buttons_enabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                if payload.get("ok"):
                    self._last_training_deck = {
                        "name": payload.get("name"),
                        "path": payload.get("path"),
                        "text": "\n".join(
                            payload.get("deck_ids") or [])}
                    dedupe = deduplicate_saved_decks(
                        base_dir=self.base_dir,
                        manager=self._deck_manager)
                    if dedupe.get("removed"):
                        self.training_result_box.append(
                            dedupe["message"])
                    self.refresh_database()
                    self.refresh_summary()
            elif kind == "targeted_log":
                self.training_result_box.append(payload)
            elif kind == "targeted_progress":
                stats = (payload or {}).get("targeted_stats") or {}
                wr = stats.get("winrate")
                wr_text = ("n/a" if wr is None
                           else f"{wr * 100:.1f}%")
                eps = extract_episodes_per_sec(payload)
                try:
                    eps_text = (f"，{float(eps):.2f} episodes/sec"
                                if eps is not None else "")
                except (TypeError, ValueError):
                    eps_text = f"，{eps} episodes/sec"
                self.training_result_box.append(
                    f"針對性訓練進度 {payload.get('episode')}/"
                    f"{payload.get('episodes')} episodes，"
                    f"訓練中主方勝率 {wr_text}{eps_text}")
            elif kind == "targeted_done":
                self.training_result_box.setPlainText(
                    format_targeted_result(payload))
                self.targeted_btn.setEnabled(True)
                self.targeted_stop_btn.setEnabled(False)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                if payload.get("ok"):
                    self.refresh_database()
                    self.refresh_status()
                    self.refresh_summary()
            elif kind == "overnight_log":
                self.training_result_box.append(payload)
            elif kind == "overnight_done":
                from overnight_training import (
                    format_overnight_summary)
                self.training_result_box.setPlainText(
                    format_overnight_summary(payload))
                self.overnight_btn.setEnabled(True)
                self.overnight_stop_btn.setEnabled(False)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                self.refresh_database()
                self.refresh_status()
                self.refresh_summary()
            elif kind == "sandbox_log":
                self.sandbox_log_box.append(payload)
                self._maybe_auto_refresh_sandbox(force=True)
            elif kind == "sandbox_progress":
                # Step114 C：逐輪推播回報，收到即刷新排行榜
                #（5 秒輪詢保留為備援，見 _on_sandbox_progress）。
                self._on_sandbox_progress(payload)
            elif kind == "sandbox_showcase_done":
                self._on_sandbox_showcase_done(payload)
            elif kind == "sandbox_done":
                from ladder_sandbox import (
                    format_class_champions, format_sandbox_summary)
                self.sandbox_log_box.setPlainText(
                    format_sandbox_summary(payload))
                self._sandbox_stop_reason_text = (
                    "沙盒已停止："
                    + str((payload or {}).get("stop_reason")
                          or (payload or {}).get("error")
                          or "完成")
                    + "（進度已保存，可重新啟動續跑）")
                champions_box = getattr(
                    self, "sandbox_champions_box", None)
                if champions_box is not None:
                    champions_box.setPlainText(
                        format_class_champions(
                            (payload or {}).get("state"),
                            champions=(payload or {}).get(
                                "champions"),
                            sandbox_mode=(payload or {}).get(
                                "sandbox_mode")))
                self.sandbox_btn.setEnabled(True)
                if getattr(self, 'sandbox_mode_widget', None) is not None:
                    try:
                        self.sandbox_mode_widget.setEnabled(True)
                    except Exception:
                        pass
                if getattr(self, 'sandbox_copies_widget',
                           None) is not None:
                    try:
                        self.sandbox_copies_widget.setEnabled(True)
                    except Exception:
                        pass
                if getattr(self, 'sandbox_model_combo', None) is not None:
                    self.sandbox_model_combo.setEnabled(True)
                self.sandbox_one_round_btn.setEnabled(True)
                self.sandbox_stop_btn.setEnabled(False)
                self._set_progress(
                    getattr(self, "sandbox_progress", None), False)
                self.refresh_sandbox()
                # Step68: refresh 會覆寫 summary，停止原因改放
                # 專用 label 並在 refresh 後才寫，必顯示不被蓋掉
                stop_label = getattr(
                    self, "sandbox_stop_label", None)
                if stop_label is not None:
                    stop_label.setText(
                        getattr(self, "_sandbox_stop_reason_text", ""))
                # Step108B：結束後顯示本段平均速度（覆寫
                # refresh_sandbox 寫的「沙盒未執行」）
                speed_label = getattr(
                    self, "sandbox_speed_label", None)
                final_speed = format_sandbox_final_speed(payload)
                if speed_label is not None and final_speed is not None:
                    speed_label.setText(final_speed)
            elif kind == "bench_done":
                # Step108B：bench 結果呈現，恢復按鈕
                # Step114：留存結果供「套用建議 sims」使用
                self._last_bench_result = payload
                self.bench_result_box.setPlainText(
                    format_bench_result(payload))
                self.bench_btn.setEnabled(True)
            elif kind == "model_progress_progress":
                # 線KO255：基準評估逐局進度（節流顯示整數百分比）
                done, total, label = payload
                if total and (done == total or done % 10 == 0):
                    self.model_progress_status_label.setText(
                        f"評估進行中：vs {label}，"
                        f"{done}/{total} 局"
                        f"（{done * 100 // total}%）…")
            elif kind == "parallel_eval_progress":
                _eval_label = getattr(
                    self, "arm_eval_label", None)
                if _eval_label is not None:
                    _eval_label.setText(str(payload))
            elif kind == "parallel_eval_done":
                self.sandbox_log_box.append(str(payload))
                _eval_label = getattr(
                    self, "arm_eval_label", None)
                if _eval_label is not None:
                    _eval_label.setText(str(payload))
                try:
                    from parallel_arms import (
                        save_compare_eval_result)
                    save_compare_eval_result(
                        self.base_dir, str(payload))
                except Exception:
                    pass
                if getattr(self, "arm_eval_btn", None) is not None:
                    self.arm_eval_btn.setEnabled(True)
                if getattr(self, "arm_h2h_btn", None) is not None:
                    self.arm_h2h_btn.setEnabled(True)
                self._refresh_arm_status()
            elif kind == "parallel_h2h_done":
                # Step350：直接對打結果不覆寫對照評估結果檔
                # （run_head_to_head 自行落 parallel_h2h_last）
                self.sandbox_log_box.append(str(payload))
                _eval_label = getattr(
                    self, "arm_eval_label", None)
                if _eval_label is not None:
                    _eval_label.setText(str(payload))
                if getattr(self, "arm_eval_btn", None) is not None:
                    self.arm_eval_btn.setEnabled(True)
                if getattr(self, "arm_h2h_btn", None) is not None:
                    self.arm_h2h_btn.setEnabled(True)
                self._refresh_arm_status()
            elif kind == "model_progress_done":
                self._apply_model_progress_result(payload)
                self.model_progress_btn.setEnabled(True)
                self.model_snapshot_btn.setEnabled(True)
                for _w in (
                        getattr(self,
                                "model_progress_subject_widget",
                                None),
                        getattr(self,
                                "model_progress_snapshot_widget",
                                None),
                        getattr(self,
                                "model_progress_refresh_btn",
                                None)):
                    if _w is not None:
                        try:
                            _w.setEnabled(True)
                        except Exception:
                            pass
                self._refresh_model_progress_model_selectors()
                if not (isinstance(payload, dict)
                        and payload.get("ok")):
                    self.model_progress_status_label.setText(
                        "評估未執行："
                        + str((payload or {}).get("error")
                              or "原因未明"))
                history = load_model_progress_history(self.base_dir)
                self.model_progress_history_box.setPlainText(
                    format_model_progress_history(history))
            elif kind == "model_snapshot_done":
                self.model_snapshot_btn.setEnabled(True)
                # 線KP255：新快照入清單並選為對手
                _snap_widget = getattr(
                    self, "model_progress_snapshot_widget", None)
                if _snap_widget is not None and QComboBox \
                        is not None and isinstance(
                            _snap_widget, QComboBox):
                    self._fill_model_progress_combo(
                        _snap_widget, "snapshot",
                        keep_path=(payload or {}).get("path")
                        if isinstance(payload, dict) else None)
                if isinstance(payload, dict) and payload.get("ok"):
                    self.model_progress_status_label.setText(
                        "已凍結基準快照："
                        + os.path.basename(payload.get("path") or "")
                        + "；已選為對手快照模型，之後評估將比對此快照")
                else:
                    self.model_progress_status_label.setText(
                        "凍結快照未成功："
                        + str((payload or {}).get("error")
                              or "原因未明"))
            elif kind == "bench_apply_done":
                # Step114 P0-8：套用 sims 結果，恢復按鈕
                self.bench_result_box.append(
                    format_apply_bench_sims_result(payload))
                self.bench_apply_btn.setEnabled(True)
                if payload.get("ok"):
                    self.refresh_status()
            elif kind == "setup_all_log":
                # Step114 P0-1：重訓全流程逐步驟進度
                self.training_result_box.append(payload)
            elif kind == "setup_all_done":
                self.training_result_box.setPlainText(
                    format_setup_all_result(payload))
                self.setup_all_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                self.refresh_status()
                self.refresh_summary()
            elif kind == "data_refresh_log":
                # Step114 P0-2：單步資料更新進度
                self.training_result_box.append(payload)
            elif kind == "data_refresh_done":
                self.training_result_box.setPlainText(
                    format_data_refresh_result(payload))
                self._set_data_refresh_buttons_enabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                if payload.get("ok"):
                    self.refresh_status()
                    self.refresh_summary()
            elif kind == "calibrate_log":
                # Step114 P0-3：校準逐行進度
                self.training_result_box.append(payload)
            elif kind == "calibrate_done":
                self.training_result_box.setPlainText(
                    format_calibration_result(payload))
                self.calibrate_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                self.refresh_status()
                self.refresh_summary()
            elif kind == "general_train_progress":
                # Step114 P0-6：一般訓練進度（沿用 targeted 進度格式）
                loss = (payload or {}).get("loss")
                try:
                    loss_text = (f"，loss {float(loss):.4f}"
                                 if loss is not None else "")
                except (TypeError, ValueError):
                    loss_text = f"，loss {loss}"
                self.training_result_box.append(
                    f"一般訓練進度 {payload.get('episode')}/"
                    f"{payload.get('episodes')} episodes{loss_text}")
            elif kind == "general_train_done":
                self.training_result_box.setPlainText(
                    format_general_training_result(payload))
                self.general_train_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                if payload.get("ok"):
                    self.refresh_status()
                    self.refresh_summary()
            elif kind == "reset_model_done":
                # Step114 P0-7：模型重置結果
                text = payload.get("message")
                if not text:
                    text = (f"模型重置未完成："
                            f"{payload.get('error') or '原因未明'}")
                self.training_result_box.setPlainText(text)
                self.reset_model_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)
                self.refresh_status()
                self.refresh_summary()
            elif kind in ("diag_done", "match_report_done",
                          "check_meta_done"):
                # Step114E：診斷與報告結果呈現，恢復對應按鈕
                box = getattr(self, "live_diag_box", None)
                if box is not None:
                    box.setPlainText(
                        payload or "（診斷／報告無輸出）")
                btn_attr = {
                    "diag_done": "live_diag_btn",
                    "match_report_done": "live_match_report_btn",
                    "check_meta_done": "live_check_meta_btn",
                }.get(kind)
                btn = (getattr(self, btn_attr, None)
                       if btn_attr else None)
                if btn is not None:
                    btn.setEnabled(True)
            elif kind == "eval_log":
                self.training_result_box.append(payload)
            elif kind == "eval_done":
                self.training_result_box.setPlainText(
                    format_evaluation_result(payload))
                self.training_eval_btn.setEnabled(True)
                self._set_progress(
                    getattr(self, "training_progress", None), False)


def run_control_panel(argv=None, base_dir=None, deck_manager=None) -> int:
    """開啟操作 UI 並跑 Qt 主迴圈；回傳 exit code（main --mode ui）。"""
    if not _QT_AVAILABLE:
        print(f"[UI] PyQt6 未安裝，無法開啟操作面板：{_QT_ERROR}")
        print("[UI] 請先執行 pip install -r requirements.txt")
        return 1
    app = QApplication.instance() or QApplication(
        list(argv) if argv is not None else sys.argv)
    window = ControlPanel(base_dir=base_dir, deck_manager=deck_manager)
    window.show()
    return app.exec()


# main.py 接線別名
launch_control_panel = run_control_panel
main = run_control_panel

if __name__ == "__main__":
    raise SystemExit(run_control_panel())
