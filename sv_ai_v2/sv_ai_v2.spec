# -*- mode: python ; coding: utf-8 -*-
"""Step 17：PyInstaller 打包規格（onedir、console）。

未實機驗證：本規格在 Linux 開發環境撰寫，尚未在 Windows
實際打包/執行。已知限制見 PACKAGING.md。

設計要點：
- onedir（非 onefile）：啟動快、data/ 可寫在 exe 旁
  （config.base_dir() 在 frozen 時回傳 exe 目錄）。
- console=True：保留 log 輸出與 Ctrl+C 停止方式。
- datas 只含唯讀資源（meta_decks/examples/README）；
  data/（cards.json、權重、牌組、對局紀錄）不打包，
  由 build_exe.bat 建立空目錄或複製既有 data。
- hiddenimports：動態 import 的模組（build_meta/match_log/
  mulligan/bench/class_icon/startup_check）與第三方延遲載入
  （dxcam/rapidocr/keyboard）明確列出，避免 frozen 後缺模組。
"""
import os

block_cipher = None
HERE = os.path.dirname(os.path.abspath(SPEC))

datas = [
    (os.path.join(HERE, "meta_decks"), "meta_decks"),
    (os.path.join(HERE, "examples"), "examples"),
    (os.path.join(HERE, "README.md"), "."),
]

hiddenimports = [
    # 本專案動態 import
    "bench", "build_meta", "class_icon", "launcher", "match_log",
    "mulligan", "startup_check", "tracker_panel",
    "module_1_database", "module_2_simulator",
    "module_3_belief_tracker", "module_4_brain",
    "module_5_perception", "module_6_overlay",
    "module_7_calibrator", "compile_effects_llm", "config",
    "token_stats",
    # 第三方延遲/動態載入
    "dxcam", "keyboard", "rapidocr_onnxruntime",
    "imagehash", "PIL", "cv2", "httpx",
    "playwright", "playwright.sync_api",
]

a = Analysis(
    [os.path.join(HERE, "main.py")],
    pathex=[HERE],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 訓練/爬蟲以外的重型可選依賴不排除 torch（推論必需）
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
    exclude_binaries=True,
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
