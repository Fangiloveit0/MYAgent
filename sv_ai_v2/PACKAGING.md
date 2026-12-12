# sv_ai_v2 打包說明（PyInstaller）

> **未實機驗證**：`sv_ai_v2.spec` 與 `build_exe.bat` 在 Linux
> 開發環境撰寫，尚未在 Windows 實際打包與執行。首次打包若
> 失敗，請把主控台錯誤訊息截圖回報，再依錯誤修訂規格。

## 打包步驟

1. 確認已安裝 Python 3.11（勾選加入 PATH），遊戲環境不變
   （1920×1080、無邊框視窗模式）。
2. 在 `sv_ai_v2\` 目錄雙擊 `build_exe.bat`，或在 PowerShell 執行：

   ```powershell
   cd C:\Users\cccn1\MYAgent\sv_ai_v2
   .\build_exe.bat
   ```

   腳本依序：安裝 `requirements.txt` → 安裝 PyInstaller
   （`requirements-build.txt`）→ `python -m PyInstaller
   --noconfirm --clean sv_ai_v2.spec` → 準備 `data\` 目錄。
3. 產出在 `dist\sv_ai_v2\`（onedir）：

   ```powershell
   dist\sv_ai_v2\sv_ai_v2.exe --mode live
   dist\sv_ai_v2\sv_ai_v2.exe --mode bench
   ```

   停止 live：切回主控台視窗按 **Ctrl+C**（與原始碼版相同）。

## 資料目錄行為

- 打包版 `data\` 位於 exe 旁（`dist\sv_ai_v2\data\`），
  `config.base_dir()` 在 frozen 執行時回傳 exe 目錄，卡片庫、
  權重、牌組、對局紀錄（`match_log.jsonl`）都寫在該處。
- `build_exe.bat` 會把既有 `data\` 複製進 dist（不覆蓋較新檔），
  因此打包前已 crawl/train 的資料可直接沿用。
- 無既有資料時，打包版首次使用前需依序執行
  `--mode crawl`、`--mode build-meta`、`--mode import-deck`、
  `--mode train`（指令與原始碼版相同，改以 exe 執行）。
- `meta_decks\` 與 `examples\` 為唯讀資源，隨 spec 打包進
  dist；更新主流構築後需重新打包，或手動覆蓋 dist 內同名目錄。

## 已知限制（待實機確認）

- **未簽章**：exe 未做程式碼簽章，Windows SmartScreen 可能
  跳出「未知的發行者」警告，需手動點「仍要執行」；散佈給
  他人前應評估簽章成本，本專案目前未決定發布方式。
- **體積大**：含 torch/PyQt6/opencv，dist 預估數百 MB 至
  1GB 以上，屬正常現象；UPX 壓縮已關閉（避免防毒誤判與
  啟動變慢）。
- **Playwright Chromium 不隨包**：crawl/build-meta 連網功能
  需要 `python -m playwright install chromium` 下載的瀏覽器，
  打包版若要在無 Python 環境執行 crawl，需另外處理瀏覽器
  散佈；僅 live/bench/train 不受影響。
- **防毒誤判**：PyInstaller 產出偶被防毒軟體攔截，若 exe
  無法啟動，先確認是否被隔離，再回報。
- **路徑含中文/空格**：dist 放在中文路徑下偶有第三方套件
  載入問題，建議放在純英文路徑（如 `C:\sv_ai_v2\`）。
- 打包版與原始碼版的 `data\` 互不相通（不同目錄），訓練
  權重更新後若要同步，需手動複製 `data\*.pt`。
