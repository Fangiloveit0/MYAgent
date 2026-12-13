# sv_ai_v2 — 《闇影詩章：凌越世界》即時戰術輔助

零入侵、純視覺感知的即時戰術輔助與模擬引擎：擷取遊戲畫面辨識手牌/場面/資源，
以貝葉斯對手構築推斷 + 8 樹平行 ISMCTS 推演建議，透過滑鼠穿透 overlay 顯示。
不讀取遊戲記憶體、不注入、不自動操作。

## 環境需求

- Windows 10/11、Python 3.11、Git
- 遊戲設定：**1920×1080、無邊框視窗模式**（ROI 座標依此校準）

## 安裝

```powershell
git clone https://github.com/Fangiloveit0/MYAgent.git
cd MYAgent\sv_ai_v2
pip install -r requirements.txt
python -m playwright install chromium
```

首次資料準備（依序執行）：

```powershell
python main.py --mode crawl --max-pages 60  # 抓取官網完整卡片資料庫（不足一頁自動停）
python main.py --mode compile --provider local  # 效果編譯（更新後重跑；亦可 python compile_effects_llm.py --provider local）
python main.py --mode build-meta   # 13 套主流構築 card_id 對應
python main.py --mode import-deck --file meta_decks\06_midrange_abysscraft.txt
python main.py --mode train --episodes 500
```

## 一鍵啟動（雙擊即可）

| 檔案 | 用途 |
|---|---|
| `start_ui.bat` | 操作面板（啟動前自動檢查並 pull 更新） |
| `start_live.bat` | 啟動即時輔助（live，啟動前自動 pull 更新） |
| `start_train.bat` | 離線訓練（可輸入局數，預設 500，自動續訓） |
| `update.bat` | git pull + 重新爬蟲 + build-meta + 最新 6 彈效果編譯 |
| `setup_all.bat` | 一鍵全流程：更新 → 重新爬蟲 → 重編譯最新 6 彈 → build-meta → bench → 備份舊模型並重置沙盒 CR → train 1000 從零訓練 → calibrate（見下） |
| `build_exe.bat` | 一鍵打包 exe（PyInstaller onedir，見下方打包章節） |

### setup_all.bat 一鍵全流程（Step 33）

雙擊 `setup_all.bat` 依序執行七步，逐步印 `[1/7]`～`[7/7]` 進度：
`git checkout main` + `git pull` → `python main.py --mode crawl --max-pages 60`
→ `python compile_effects_llm.py --provider local --force`（預設只編最新 6 彈，產出 `data/needs_llm_report.txt` 與 `data/effects_audit_report.txt`）
→ `python main.py --mode build-meta` → `python main.py --mode bench`
→ `python reset_model_state.py`（Step73 模型參數重設：舊權重、checkpoint、
`.prev`/`.candidate` 與舊 `calibration.json` 改名加日期時間後綴備份保留、
現役位置清空；沙盒回饋 buffer 同步日期備份封存（舊樣本不混入新訓練）；
沙盒狀態先備份再保留名單/牌組、只把全體 CR 重置為 1500
並歸零戰績，模型天梯 CR 同步備份重置）
→ `python main.py --mode train --episodes 1000 --workers -1`（Step83 平行訓練加速，從零訓練，不加 `--resume`；
只拿掉 `--resume` 仍會載入舊權重檔，故必須先重設移走現役權重）
→ `python main.py --mode calibrate`。預估約 15–40 分鐘（依 CPU，
train 約 10 分鐘起、calibrate 數分鐘至十餘分鐘），期間 CPU 占用高、
遊戲與 live 可能變慢。按 Ctrl+C 可中斷；注意每次重跑整個 `setup_all.bat`
都會再次備份並重設模型、沙盒 CR 歸零重來（備份保留可手動還原），
只想補跑 calibrate 時請單獨跑該步，不要重跑全流程。

失敗策略：git 更新、重新爬蟲、效果編譯、build-meta、模型重設、train 失敗為致命停點，
停在該步不跑後續（避免用舊程式碼/舊效果浪費長訓練、或校準到舊權重），
視窗會印中文錯誤並提示截圖回報；bench 失敗只警告續行（僅延遲量測，
且排在 train 前尚無權重時本來就可能失敗）；calibrate 失敗警告但整體
標示「未完全成功」（權重仍可用、勝率維持未校準，事後可單獨重跑
calibrate 不必重訓）。結束碼：0 全成功、1 致命停點、2 跑完但有警告。
若 git pull 因本機未提交改動失敗，請勿自行刪除檔案，截圖錯誤回報後
再處理。若 pull 恰好更新了 `setup_all.bat` 本身，建議該次跑完後再
重新雙擊一次，確保以新版腳本完整執行。

## 模式指令表

| 指令 | 說明 |
|---|---|
| `python main.py --mode live` | 即時輔助 overlay（啟動時自我檢查資料是否就緒） |
| `python main.py --mode diag` | 手牌辨識診斷，存 `data/hand_crop_*.png` 與職業徽章裁切 |
| `python main.py --mode train --episodes N [--resume] [--lr X] [--eval-games N] [--no-curriculum] [--curriculum-split 0.6] [--user-deck-weight 3]` | 離線自我對弈訓練（課程：前 60% 均勻配對、後 40% 使用者牌組 x3 加權；結束自動評估新 vs 舊/隨機，30 局 <45% 加跑至 120 局、<43% 判退步保留舊權重） |
| `python main.py --mode crawl [--detail] [--max-pages N]` | 官網卡片資料庫爬取 |
| `python main.py --mode compile [--provider local\|gemini\|openai] [--force] [--latest-packs 6\|--all-packs]` | 卡片效果編譯（預設只編最新 6 彈，舊彈標 skipped_old_pack 保留身材/關鍵字；與 `compile_effects_llm.py` 等價；打包版 exe 用此模式） |
| `python compile_effects_llm.py --provider local` | 卡片效果規則式編譯 |
| `python main.py --mode import-deck --file <牌表.txt>` | 文字牌表匯入（中/日文卡名，格式見 `examples/deck_example.txt`） |
| `python main.py --mode build-meta [--offline]` | 主流構築日文卡名→card_id 對應；合併 `meta_decks/variants/<slug>/*.txt` 變體牌表並計算 inclusion 頻率（無變體時以啟發式彈性位推估，記牌器標示「變體推估」） |
| `python main.py --mode check-meta` | 主流構築與 variant 變體牌表新鮮度/完整性檢查（純本地） |
| `python main.py --mode bench [--bench-iters N] [--sims N]` | ISMCTS 延遲量測（合成狀態）；推薦 sims 寫入 `data/ismcts_config.json` |
| `python main.py --mode match-report` | 對局紀錄統計（勝率/對手構築分布/辨識信心） |
| `python main.py --mode calibrate [--games 90] [--sample-every 10] [--seed N]` | 勝率校準：自我對局蒐集 value/勝負擬合 Platt/isotonic，存 `data/calibration.json`（需先 train 有權重；樣本 n<200 或 <20 局拒絕擬合）；live 勝率改顯示校準值並標示「校準·自我對局X局」，重訓更換權重後校準自動失效需重跑 |
| `python main.py --mode live [--sims N]` | sims 手動覆寫（預設讀 ismcts_config 並依實測微調，目標 Alt+S < 1 秒） |
| `python main.py --mode sandbox [--hours 8] [--sandbox-agents 10] [--sandbox-policy model\|heuristic] [--sandbox-batch-size N]` | 天梯沙盒：預設以與針對性訓練相同模型批次推演（同一 AI，CUDA 整批上 GPU；無權重降級貪婪並明示），對局樣本存入回饋 buffer |
| `python main.py --mode train --targeted [--no-sandbox-feedback]` | 針對性訓練：沙盒高 CR 構築加入對手池、回饋樣本混入梯度更新，訓練後沙盒 CR 向 1500 壓縮以新模型重新定位（--no-sandbox-feedback 停用閉環） |
| `python main.py --mode manual-effects --manual-cmd queue\|template\|check\|submit\|progress\|verify-all [--manual-target <卡名/工作表>]` | 牌效逐張人工編寫（Step81）：卡文自然語言理解後人工填寫覆寫，工具只排佇列/給範本/驗證讀回，不自動生成牌效；流程見 `MANUAL_EFFECTS.md` |
| `python main.py --mode verify-cards [--verify-sample N] [--verify-detail-sample N] [--verify-save-official]` | 卡文比對驗證（Step82）：重抓官網中/日文原文與 `data/cards.json` 逐卡逐欄比對（卡名/身材/skill_text/進化文），驗證標籤清理不丟關鍵字/【】標記/數字，中日交叉核對；報告 `data/card_text_verify_report.txt`，`--verify-save-official` 存原文快照供人工編寫引用 |
| `python main.py --mode recognition-audit [--audit-manifest <標註JSON>] [--audit-min-accuracy 0.95]` | 實戰辨識準確度評測（Step82）：以標註真實對局截圖走 live 相同辨識路徑，量測手牌/雙方場上逐格準確率、張數判定、未辨識率、混淆對與 Wilson 信賴區間；報告 `data/recognition_audit_report.txt`，樣本不足明示不宣稱已確認 |

## 快捷鍵（live 模式）

- **Alt+S**：分析當前局面，顯示建議步驟、預估勝率與每步理由（解場/斬殺/鋪場等標籤 + 勝率變化）
- **Alt+H**：記牌器側邊欄收合/展開（我方剩餘牌庫、對手構築推斷）
- **換牌建議**：開局換牌階段自動顯示保留/換掉建議（規則式，依使用中牌組費用曲線；階段未確認時不顯示）
- **對局紀錄**：每局自動寫入 `data/match_log.jsonl`（結果/對手推斷/辨識信心統計，不含截圖）
- 停止 live：UI「7 打牌助手」或頂部按鈕按停止（Step80）；
  以 bat/指令啟動時切到 PowerShell/啟動視窗按 **Ctrl+C**
- **UI 開啟（Step80）**：操作面板頂部「開啟打牌助手」或
  「7 打牌助手」分頁一鍵開啟/停止，含就緒檢查（權重/卡池/
  主流/校準/使用中牌組）與運行狀態，不必再雙擊 start_live.bat

## Overlay 視覺設定（Step 21）

編輯 `data/overlay_config.json`（不存在時用預設值，損壞/超範圍自動容錯 clamp），
重啟 live 生效：

```json
{"panel_opacity": 0.8, "font_size": 10, "panel_width_ratio": 0.2, "status_compact": true}
```

- `panel_opacity`：面板/狀態列不透明度 0.30–1.00（調低可透視後方畫面）
- `font_size`：面板基準字體 8–16pt（行距、卡名截斷字數自動連動）
- `panel_width_ratio`：記牌器面板寬度佔畫面比例 0.12–0.30
- `status_compact`：狀態列精簡（預設開，只顯示對局/Turn/對手 top1 信心；
  設 `false` 顯示牌組/勝率/耗時等完整資訊）

建議標籤會自動避開下方手牌區與場上中央（上移/靠側），不需設定。

## 打包成 exe（PyInstaller，Step 31）

雙擊 `build_exe.bat` 一鍵打包（或在 `sv_ai_v2\` 目錄執行
`.\build_exe.bat`）：腳本會先檢查執行依賴與 PyInstaller，
未安裝時自動 `pip install`，再依 `sv_ai_v2.spec` 產出
onedir 資料夾，並把 `meta_decks\`、`examples\` 與說明文件
複製到 exe 旁、準備 `data\` 目錄（既有資料自動複製沿用）。

```powershell
dist\sv_ai_v2\sv_ai_v2.exe --mode live     # 啟動即時輔助（Ctrl+C 停止）
dist\sv_ai_v2\sv_ai_v2.exe --mode bench    # 延遲量測
```

- 產出在 `dist\sv_ai_v2\`：**整包資料夾一起複製/搬移**，
  不要只複製 exe（`_internal\` 內含 torch/PyQt6 等函式庫）。
- 打包版 `data\` 在 exe 旁（`dist\sv_ai_v2\data\`），與
  原始碼版互不相通；首次執行會自動建立 `data\decks\`、
  `data\class_icons\`，缺資料時主控台依序印出引導指令：
  `--mode crawl` → `--mode compile --provider local` →
  `--mode build-meta` → `--mode import-deck --file <牌表>`，
  依序執行後重啟 live 即可（未完成前降級運作、不崩潰）。
- 詳細說明、已知限制（未簽章、體積、Playwright Chromium
  不隨包等）見 `PACKAGING.md`。打包規格尚未在 Windows
  實機驗證，首次打包失敗請截圖主控台錯誤回報。

## 常見問題

- **辨識不到手牌/拍到桌面**：擷取類指令（live/diag）必須讓**遊戲保持最前景**。
  用 `Start-Sleep 5; python main.py --mode diag` 按 Enter 後立刻 Alt+Tab 切回遊戲。
- **框位偏移**：確認遊戲為 1920×1080 無邊框視窗；其他解析度/全螢幕未校準。
- **記牌器顯示「推估」**：尚未匯入自己的牌組，執行 import-deck 後即顯示真實剩餘。
- **對手推斷不準**：執行 `update.bat` 或 build-meta 更新主流構築資料。同一 archetype 有多種變體構築，belief 以 inclusion 機率（核心卡高、彈性位低）推斷而非把代表構築當確定牌表；記牌器標示「變體推估·彈性約X張」與期望剩餘。把其他變體構築放入 `meta_decks/variants/<slug>/`（見該目錄 README）後重跑 build-meta，可升級為 empirical 變體頻率。
- **對手職業顯示 unknown**：職業徽章需模板——跑 diag 後把
  `data/opp_class_icon_crop.png` 確認職業，改名放入
  `data/class_icons/<class_id>.png`（1精靈 2皇家 3巫師 4龍族 5夜魔 6主教 7超越者）。
- **更新流程**：不用再手打 `cd` + `git pull`。雙擊 `start_ui.bat` /
  `start_live.bat` 啟動前會自動 `git pull --ff-only`（失敗只警告、
  不阻擋啟動）；操作面板頂部也會顯示更新狀態，有新版按「一鍵更新」
  後關閉重開即可。需要連 build-meta 與效果編譯一起更新時雙擊
  `update.bat`。不想自動更新可設環境變數 `SV_AI_NO_AUTO_UPDATE=1`。
- **訓練中斷**：`python main.py --mode train --episodes 500 --resume` 自 checkpoint 續訓。
- **訓練後勝率退步**：舊權重備份在 `data/sv_eval_model_v2.pt.prev.pt` 並自動還原為正式權重，
  新權重存 `.candidate.pt`；評估紀錄在 `data/train_eval.jsonl`。
- **Alt+S 太慢**：跑 `python main.py --mode bench` 讓程式依實測推薦 sims，
  或手動 `python main.py --mode live --sims 12`。
