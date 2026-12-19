# -*- mode: python ; coding: utf-8 -*-
"""Step 17/31：PyInstaller 打包規格（onedir、console，一鍵產出）。

未實機驗證：本規格在 Linux 開發環境撰寫，尚未在 Windows
實際打包/執行。已知限制見 PACKAGING.md。打包入口為
build_exe.bat（檢查/自動安裝 PyInstaller 後呼叫本規格）。

設計要點：
- onedir（EXE exclude_binaries=True + COLLECT，非 onefile）：
  啟動快、data/ 可寫在 exe 旁（config.base_dir() 在 frozen
  時回傳 exe 目錄）。產出 dist/sv_ai_v2/sv_ai_v2.exe + _internal/。
- console=True：保留 log 輸出與 Ctrl+C 停止方式。
- datas 只含唯讀資源（meta_decks/examples/README/PACKAGING）；
  PyInstaller 6 會把 datas 放進 _internal/，程式以
  config.resource_path() 先找 exe 旁（build_exe.bat 另複製
  一份到 dist 根目錄供使用者查看/覆蓋）、再退回 _internal。
  data/（cards.json、權重、牌組、對局紀錄）不打包，由
  build_exe.bat 建立空目錄或複製既有 data，首次執行亦會
  自動建立（startup_check.ensure_data_dirs）。
- hiddenimports 依實際 import 盤點（Step 31）：本專案模組
  （多為函式內延遲 import，靜態分析易漏）+ 第三方延遲載入。
  Step 112 新增 replay_query（Step 115 補入，見 test_step31）。
  本專案未使用 tkinter / easyocr（OCR 為 rapidocr-onnxruntime，
  UI 為 PyQt6），故 tkinter 列入 excludes、不列 easyocr。
- collect_all：rapidocr_onnxruntime（ONNX 模型檔）、playwright
  （driver 執行檔，crawl/build-meta 連網需要；Chromium 本體
  仍在使用者目錄，見 PACKAGING.md）、dxcam/keyboard 以
  collect_submodules 補齊。套件缺失時 collect 失敗不中斷，
  交由 Analysis 對直接 import 報錯，避免規格本身先崩。
- Step 32 G8（防禦性）：onnxruntime 另以 collect_dynamic_libs
  補 DLL（hooks-contrib 通常已帶，未實機驗證前低成本保險；
  不 collect_all 以免體積/重複），缺套件不中斷打包。
  最終以 Windows 實機 OCR 載入驗證為準。
"""
import os

from PyInstaller.utils.hooks import (collect_all,
                                     collect_dynamic_libs,
                                     collect_submodules)

block_cipher = None
HERE = os.path.dirname(os.path.abspath(SPEC))

datas = [
    (os.path.join(HERE, "meta_decks"), "meta_decks"),
    (os.path.join(HERE, "examples"), "examples"),
    (os.path.join(HERE, "README.md"), "."),
    (os.path.join(HERE, "PACKAGING.md"), "."),
    (os.path.join(HERE, "card_vocab.json"), "."),  # Step357
]
binaries = []

hiddenimports = [
    # 本專案模組（main 為入口，其餘多為延遲 import）
    "bench", "build_meta", "calibration", "check_meta",
    "auto_update", "class_icon", "control_panel", "deck_import", "evolution", "targeted_training", "league_training", "reward_system", "anti_overfit", "ladder_cr", "overnight_training", "ladder_sandbox", "sandbox_replay", "replay_query", "shared_model", "effect_overrides", "live_assistant", "model_registry", "manual_authoring", "card_text_verify", "recognition_audit",
    "compile_effects_llm", "card_vocab",  # Step357
    "config", "curriculum", "explain", "io_utils", "ismcts_config",
    "launcher", "match_log", "match_report", "reset_model_state",
    "data_validation",  # Step74 爬蟲資料驗證報告
    # Step49A：平行訓練（spawn worker 以模組名 import）
    "parallel_training", "multiprocessing",
    "module_1_database", "module_2_simulator",
    "module_3_belief_tracker", "module_4_brain",
    "module_5_perception", "module_6_overlay",
    "module_7_calibrator", "mulligan", "startup_check",
    "token_stats", "tracker_panel", "train_eval", "variant_model",
    # 第三方（依實際 import；torch/PyQt6/opencv 為推論與 UI 必需）
    "torch", "torch.nn", "torch.nn.functional",
    "numpy", "cv2", "PIL", "PIL.Image", "imagehash",
    "PyQt6.QtCore", "PyQt6.QtGui", "PyQt6.QtWidgets",
    "dxcam", "keyboard", "rapidocr_onnxruntime", "onnxruntime",
    "httpx", "playwright", "playwright.sync_api",
    "pydantic", "google.genai", "google.genai.types", "openai",
]

for _pkg in ("rapidocr_onnxruntime", "playwright"):
    try:
        _datas, _binaries, _hidden = collect_all(_pkg)
        datas += _datas
        binaries += _binaries
        hiddenimports += _hidden
    except Exception:
        pass
for _pkg in ("dxcam", "keyboard"):
    try:
        hiddenimports += collect_submodules(_pkg)
    except Exception:
        pass
# Step 32 G8：onnxruntime DLL 防禦性收集（缺套件不中斷）
try:
    binaries += collect_dynamic_libs("onnxruntime")
except Exception:
    pass
hiddenimports = sorted(set(hiddenimports))

a = Analysis(
    [os.path.join(HERE, "main.py")],
    pathex=[HERE],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 未使用的重型/互動套件（torch 為推論必需，不排除）
        "tkinter", "matplotlib", "IPython", "jupyter",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,  # onedir：二進位由 COLLECT 收集
    name="sv_ai_v2",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="sv_ai_v2",
)
