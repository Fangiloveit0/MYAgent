# sv_ai_v2 — 《闇影詩章：凌越世界》即時戰術輔助與模擬引擎

零入侵、純視覺感知的 Windows 戰術輔助系統：螢幕擷取 + OCR/pHash 感知盤面，
以貝葉斯對手構築推斷 + determinized parallel ISMCTS（8 trees）推演建議動作，
透過 PyQt6 滑鼠穿透覆蓋層呈現。目標環境為 1920×1080 無邊框視窗模式。

## 結構

所有原始碼位於 `sv_ai_v2/`：

| 檔案 | 職責 |
| --- | --- |
| `config.py` | 全局常數與座標契約（ACTION_SIZE=160、GLOBAL_DIM=18、ROI_MAP） |
| `module_1_database.py` | 卡片資料庫、官網爬蟲、pHash、16 維特徵編碼 |
| `compile_effects_llm.py` | LLM 結構化規則編譯器（effects_v2） |
| `module_2_simulator.py` | 無 UI 規則模擬器（160 維動作遮罩與狀態轉移） |
| `module_3_belief_tracker.py` | 我方牌庫管理與對手貝葉斯構築推斷 |
| `module_4_brain.py` | DeepSets 網路（SVAlphaNetV2）與 ISMCTS 推演 |
| `module_5_perception.py` | 螢幕感知與對局狀態機 |
| `module_6_overlay.py` | PyQt6 滑鼠穿透覆蓋層 |
| `module_7_calibrator.py` | ROI 座標體檢與實戰卡圖指紋錄製 |
| `main.py` | 雙執行緒主控入口 |

## 執行方式（Windows）

```powershell
cd sv_ai_v2
pip install -r requirements.txt
python main.py --mode crawl   # 建立全卡池 data/cards.json（或 train/live 時自動產生種子卡池）
python main.py --mode train   # 離線自我對弈訓練
python main.py --mode live    # 實戰覆蓋層，Alt+S 分析當前回合
python module_7_calibrator.py --mode check    # ROI 對位檢查，輸出 data/roi_debug_preview.png
python module_7_calibrator.py --mode record   # 實戰卡圖指紋錄製（Alt+C）
```

`data/cards.json`、`data/meta_archetypes.json` 與模型權重為自動生成產物，
不納入版控（見 `.gitignore`）。API 金鑰僅透過環境變數讀取
（`GEMINI_API_KEY` / `OPENAI_API_KEY`），請勿寫入程式碼或提交至儲存庫。

## 打包成 exe

在 `sv_ai_v2/` 目錄雙擊 `build_exe.bat` 一鍵打包（PyInstaller onedir）；
打包版執行檔為 `dist\sv_ai_v2\sv_ai_v2.exe`，首次執行前依序完成
`--mode crawl` → `--mode compile --provider local` → `--mode build-meta` →
`--mode import-deck` 四步建立資料：

```powershell
dist\sv_ai_v2\sv_ai_v2.exe --mode live     # 啟動即時輔助（Ctrl+C 停止）
```

詳細說明、已知限制（未簽章、體積、Playwright Chromium 不隨包等）見
`sv_ai_v2/PACKAGING.md`；`sv_ai_v2/README.md` 另有完整的打包章節。
