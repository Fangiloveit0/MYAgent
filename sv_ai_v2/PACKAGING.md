# sv_ai_v2 打包說明（PyInstaller，Step 17/31）

> **未實機驗證**：`sv_ai_v2.spec` 與 `build_exe.bat` 在 Linux
> 開發環境撰寫，尚未在 Windows 實際打包與執行。首次打包若
> 失敗，請把主控台錯誤訊息截圖回報，再依錯誤修訂規格。

## 一鍵打包

1. 確認已安裝 Python 3.11（勾選加入 PATH），遊戲環境不變
   （1920×1080、無邊框視窗模式）。
2. 在 `sv_ai_v2\` 目錄雙擊 `build_exe.bat`，或在 PowerShell 執行：

   ```powershell
   cd C:\Users\cccn1\MYAgent\sv_ai_v2
   .\build_exe.bat
   ```

   腳本依序（全程中文提示，失敗停在該步並提示截圖回報）：

   1. 檢查執行依賴（torch/PyQt6/opencv/rapidocr/dxcam/
      keyboard/playwright/httpx 等），未齊全才自動安裝
      （`pip install -r requirements.txt`）；
   2. 檢查 PyInstaller（`python -m PyInstaller --version`），
      未安裝才自動安裝（`pip install -r requirements-build.txt`）
      並複檢；
   3. `python -m PyInstaller --noconfirm --clean sv_ai_v2.spec`
      （onedir：`EXE(exclude_binaries=True)` + `COLLECT`，
      console 保留 log 與 Ctrl+C），並確認 exe 已產出；
   4. 把唯讀資源 `meta_decks\`、`examples\`、`README.md`、
      `PACKAGING.md` 複製到 exe 旁；
   5. 建立 `dist\sv_ai_v2\data\decks\` 與 `class_icons\`，
      既有 `data\` 自動複製沿用（不覆蓋較新檔）；無既有
      資料時印出首次準備四步指令（見下）。
3. 產出在 `dist\sv_ai_v2\`（onedir 資料夾，含 exe 與
   `_internal\` 函式庫；完成時腳本印出 exe 完整路徑）：

   ```powershell
   dist\sv_ai_v2\sv_ai_v2.exe --mode live
   dist\sv_ai_v2\sv_ai_v2.exe --mode bench
   ```

   停止 live：切回主控台視窗按 **Ctrl+C**（與原始碼版相同）。
   搬移/散佈時**整包複製 `dist\sv_ai_v2\` 資料夾**，
   不要只複製 exe。

## 打包內容（sv_ai_v2.spec）

- 入口 `main.py`，`console=True`、`upx=False`。
- `datas`：`meta_decks/`、`examples/`、`README.md`、
  `PACKAGING.md`（PyInstaller 6 放進 `_internal/`；
  程式以 `config.resource_path()` 先找 exe 旁、再退回
  `_internal`，故 build_exe.bat 另複製一份到 exe 旁供
  查看/手動覆蓋更新主流構築）。
- `hiddenimports` 依實際 import 盤點：本專案全部模組
  （多為函式內延遲 import）+ torch、PyQt6、cv2、numpy、
  PIL、imagehash、dxcam、keyboard、rapidocr_onnxruntime、
  onnxruntime、httpx、playwright.sync_api、pydantic、
  google.genai、openai。本專案**未使用 tkinter / easyocr**
  （UI 為 PyQt6、OCR 為 rapidocr），tkinter 列入 excludes。
- `collect_all` 補齊 rapidocr_onnxruntime（ONNX 模型檔）與
  playwright（driver 執行檔）；dxcam/keyboard 以
  `collect_submodules` 補齊。套件缺失時 collect 不中斷，
  由 Analysis 對直接 import 報錯。
- `data/`（cards.json、權重、牌組、對局紀錄）**不打包**，
  見下節。

## 資料目錄與首次執行引導

- 打包版 `data\` 位於 exe 旁（`dist\sv_ai_v2\data\`），
  `config.base_dir()` 在 frozen 執行時回傳 exe 目錄，卡片庫、
  權重、牌組、對局紀錄（`match_log.jsonl`）都寫在該處。
- 首次執行（任何 `--mode`）自動建立 `data\`、`data\decks\`、
  `data\class_icons\`（`startup_check.ensure_data_dirs`）；
  目錄唯讀等建立失敗只印中文提示（移到可寫目錄），不崩潰。
- live 啟動自我檢查偵測缺 cards.json / meta_archetypes.json /
  使用中牌組時，依序印出尚需執行的首次準備指令，exe 版與
  原始碼版前綴自動切換；全缺時為完整四步：

  ```powershell
  sv_ai_v2.exe --mode crawl
  sv_ai_v2.exe --mode compile --provider local
  sv_ai_v2.exe --mode build-meta
  sv_ai_v2.exe --mode import-deck --file meta_decks\06_midrange_abysscraft.txt
  ```

  （原始碼版把 `sv_ai_v2.exe` 換成 `python main.py`；
  import-deck 請換成你自己的牌表。`--mode compile` 為
  Step 31 新增，與 `compile_effects_llm.py` 等價，使 exe
  也能完成效果編譯。）未完成前降級啟動（種子卡池、推估
  牌庫等），不會崩潰；完成後重啟 live 即可。
- `build_exe.bat` 會把既有 `data\` 複製進 dist（不覆蓋較新檔），
  因此打包前已 crawl/train 的資料可直接沿用。
- 更新主流構築（`meta_decks\`）後需重新打包，或手動覆蓋
  dist 內 exe 旁同名目錄（程式優先讀 exe 旁版本）。

## 已知限制（待實機確認）

- **未簽章**：exe 未做程式碼簽章，Windows SmartScreen 可能
  跳出「未知的發行者」警告，需手動點「仍要執行」；散佈給
  他人前應評估簽章成本，本專案目前未決定發布方式。
- **體積大**：含 torch/PyQt6/opencv，dist 預估數百 MB 至
  1GB 以上，屬正常現象；UPX 壓縮已關閉（避免防毒誤判與
  啟動變慢）。
- **Playwright Chromium 不隨包**：spec 以 collect_all 帶入
  playwright driver，但 crawl/build-meta 連網需要的
  Chromium 本體仍在使用者目錄
  （`%USERPROFILE%\AppData\Local\ms-playwright`），需先在
  該機器執行 `python -m playwright install chromium`；
  無 Python 環境要跑 crawl 需另外處理瀏覽器散佈，
  僅 live/bench/train/compile 不受影響。
- **防毒誤判**：PyInstaller 產出偶被防毒軟體攔截，若 exe
  無法啟動，先確認是否被隔離，再回報。
- **路徑含中文/空格**：dist 放在中文路徑下偶有第三方套件
  載入問題，建議放在純英文路徑（如 `C:\sv_ai_v2\`）；
  也不要放在 Program Files 等唯讀位置（data/ 無法寫入）。
- 打包版與原始碼版的 `data\` 互不相通（不同目錄），訓練
  權重更新後若要同步，需手動複製 `data\*.pt`。
