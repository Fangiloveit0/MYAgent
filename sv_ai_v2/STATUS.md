# sv_ai_v2 狀態總覽（Step 49）
## 功能
感知（血量/PP/EP/SEP/墓地/場上動態格子）、手牌卡名OCR辨識+費用消歧、場上攻防消歧、記牌器Alt+H、ISMCTS建議Alt+S（含理由標籤）、13套主流構築belief推斷、換牌畫面多訊號偵測+8格辨識+卡位標記建議（Step27）、對局紀錄、訓練續訓+評估退步還原、bench自適應sims、一鍵bat、PyInstaller打包exe+首次執行引導（Step31，未實機驗證）、overlay視覺設定（Step21）。
## effects（Step22 P2 擴充）
effects_v2 附加欄位向後相容（舊 cards.json 可讀、sim 預設行為不變）：action target（隨機/全體/雙方，rng determinized）、新 trigger（回合開始/敵方回合/策動/被攻擊/擊殺/我方死亡）、證據/連携/融合計數器與通用門檻、召喚 HP/token 身分/陣營、加入手牌/檢索/複製/返回/放逐/變身/奪取、choose-one 第一選項、變量數值、費用修正、常駐限制（不能被指定/免傷/不能攻擊/雙重攻擊）。
合成語料 119 例盤點：exact 95 + approx 21 + needs_llm 3，覆蓋率 97.5%（Step21 為 39.5%），靜默誤解析 0。近似與未覆蓋清單見 STEP22_REPORT.md。重編譯後 needs_llm 比例應大幅下降；approx 語意為文件化近似，非完整規則。
## Step23
訓練配對加入 Nai 證據連携皇家（與13套輪替、評估含該牌組）；sims預設48/目標500ms（bench實測44ms@sims20保守提高）；--mode match-report 對局統計；Gemini審查採納第一批修正（rng逐sim重播種、幽靈反擊/drain、PP鎖定、未知條件False、rally_this_turn、證據對稱、untargetable、set_cost順序）。待實機：bench新推薦、train含使用者牌組、match-report輸出、live計數器累積（延後設計）。
## Step24（單人 BOSS 戰實機修正，詳見 STEP24_REPORT.md）
對局偵測：血量合理值放寬至≤30、牌庫張數OCR訊號加權、PP 0/0 開局以血量+手牌+牌庫認定、強訊號第1 tick即時進入、選單多訊號門檻保留；換牌判定接受25/25。職業：opp/my_class_icon ROI校準至圖示中心(1295,95)/(330,910)、徽章結果同步belief、無模板時依曝光卡職業推斷（多數/最新同票、衝突標不確定）收斂構築，記牌器顯示職業與來源。Alt+S：legal mask未知target_mode不誤擋/護符滿場擋下、快照PP OCR失敗回退last-known、encode血量/牌庫比值夾[0,1]、root value改visit加權Q、勝率顯示<1%/>99%與未校準標記、有合法出牌時結束回合防呆（除非Q差≥0.15且票數過半並附理由）。特殊模式：血量>20或牌庫OCR>40標示單人/特殊模式，記牌器明示「牌庫顯示45，記牌以40張牌組計，不誤扣」。
## 已實機驗證
ROI校準、OCR數值、手牌辨識、crawl 993張、compile 993張、build-meta 8套40/40（13套待重跑）、train 500ep、overlay/記牌器顯示、Nai皇家牌表匯入。
## Step25
live計數器FSM累積（證據回合基線對稱/連携場上差分對帳/融合素材累計，快照寫入ISMCTS，狀態列明示推估）；act_cost扣PP與價值閘門、cost_reduce duration三軌、choose-one局面評分選最佳、tutor曲線評分；Gemini審查Step24採納修正（防呆擴大至攻擊/進化/額外PP、特殊模式latch、uncertain優勢制、勝率未校準門檻一致）；補齊step24底本缺失的Step23 simulator修正與test_step23未執行問題。538項測試全過。詳見STEP25_REPORT.md。
## Step27（換牌實機校準，詳見 STEP27_REPORT.md）
根因：舊決定鈕ROI在中央下方（實機右側x1650-1850/y430-650）、舊偵測要求血量/手牌資訊列且被決定鈕藍色觸發is_my_turn否決、手牌槽位與KEEP/CHANGE格位不對齊，建議從未顯示。新校準：CHANGE y180-480/KEEP y580-970各4格（x340-550/610-820/880-1090/1150-1360）、決定鈕、行動順序面板x1590-1890/y820-960、標題/中央提示寬帶。多訊號計分（標題各2/提示2/決定文字2/藍色比例1/行動順序1，≥5認定；結束回合文字使藍色不計分防對局誤判），先攻/後攻OCR投票餵FSM；8格卡名橫幅OCR（KEEP先於CHANGE）+影像統計空位偵測；張數與先後手預期（4/5）不符、有卡未辨識或無牌組時扣留建議並於狀態列明示（截圖後攻僅可見4張，第5張位置待確認不臆測）。建議補後攻曲線足留一張5費、證據引擎（gain_evidence）保留；overlay每卡綠/紅框+理由標籤、面板移左欄、換牌時不畫記牌器；diag印分數/訊號/藍色比例/8格統計並存data/mulligan_*.png裁切。620項測試全過。
## Step26
board/hand特徵通道全利用（舊權重語意改變需重訓）、TOKEN_STAT_MAP靜態+動態卡池表、filter_cost mask與duration雙軌、訓練課程（後段使用者牌組x3）、評估門檻30局45%→120局43%、Gemini審查Step25採納7項。608項測試全過。詳見STEP26_REPORT.md。
## Step28
緊急更正：先/後攻起手皆4張（後攻補償Bonus PP），expected恆4、is_second僅行動順序面板判定（移除張數推斷）、後攻策略理由改Bonus PP；simulator/訓練稽核無後攻5張假設。換牌容錯：滿4完整建議（後攻不扣留）、張數異常/低信心給部分建議+不確定標示。Gemini審查Step26-27採納4+自查3。訓練速度stub量測4.17→6.47 eps/s（+55%，無torch不含NN）、進度列episodes/sec、--sims接train。679項測試全過。詳見STEP28_REPORT.md。
## Step29
補回 test_step26d.py（step27/28 缺失）並修復 8 項回歸：choose 計數遮蔽、計數器 format 依上限 clamp、bool 非數值訊號排除、證據信心來源分級、佔位 board id 不重複計連携、explicit counter override 同步（module_5_perception.py 逐段移植 step26 行為，未覆蓋 step27/28 新功能）。Gemini 審查 Step28（無高嚴重度）採納 4 條：手牌特徵快取指紋補齊、--sims 明示 None 檢查且下限 1、換牌 advice is_second 未知回 None、lookup_token 正規化鍵直查；1 條查證不採納。啟動器：install_shortcut.bat 在桌面建即時輔助/更新/訓練三捷徑（WorkingDirectory=腳本目錄）；main.py 啟動自動 chdir 至腳本目錄（launcher.py，frozen 時 exe 目錄），從任意目錄執行皆可，import-deck 相對路徑先回原 cwd 解析。721 項 unittest + step19 腳本全過。詳見 STEP29_REPORT.md。
## Step30
實機截圖修正：記牌器未辨識/牌組外手牌扣總數並標推估、手牌品質判定、品質差靜止重觀測、auto_match門檻；護符場上辨識放寬、token職業證據、對手未辨識格警告；Alt+S快照以背景已辨識手牌補齊；計數器狀態列精簡。全部測試全過。詳見STEP30_REPORT.md。
## Step31
打包完善：PyInstaller onedir spec（datas/hiddenimports 依實際 import 盤點、collect_all rapidocr/playwright、data 不打包）、build_exe.bat 一鍵流程（依賴/PyInstaller 未安裝才自動 pip install、資源複製到 exe 旁、首次四步提示）、首次執行引導（ensure_data_dirs 自動建 data/decks/class_icons、exe/python 指令前綴切換、crawl→compile→build-meta→import-deck 依缺漏列步驟）、main 新增 --mode compile（打包版 exe 內可完成編譯）、config.resource_path 統一資源路徑。詳見 STEP31_PACKAGING_REPORT.md 與 PACKAGING.md（未實機驗證）。
Gemini 審查 Step29-30 採納修正（詳見 GEMINI_STEP29_30_REVIEW.md、STEP31_REPORT.md）：#1 記牌器 unknown_deduction 只計手牌未辨識佔位，已知 id 衍生卡在 hand/seen 不再誤扣剩餘總數；#3 choose_planned_action 直接排除 untrusted 選最佳，未辨識手牌不再蓋掉合法攻擊/已知手牌變結束回合（全 untrusted 才 158 並標辨識不足）；#2+自發現A opp_unidentified_count 與 _token_exposed 初始化並跨局歸零（token 職業證據第二局恢復）；#5 resolve_user_path docstring 明載僅供輸入檔案；#6 Step30 壓縮單行觸及處展開；#7 test_step30 改直接呼叫 format_counter_state；自發現B 計數器 docstring 更新為精簡格式。#4 auto_match 門檻僅文件化不放寬：已知限制——兩套同職業高重疊構築手牌命中差常 <2，auto_match 可能永遠不切換（刻意取捨，防對局中誤切；不切沿用手動 active deck），高重疊牌組請手動切換，門檻放寬待實機誤辨識率/重疊度資料再議。776 項 unittest + step19 腳本全過（41 檔逐檔）。核心契約未變。
## Step32
勝率校準：calibration.py Platt/isotonic(PAVA) 純Python離線擬合、5-fold CV Brier選模型（game_id分組防洩漏）、存data/calibration.json（權重sha256綁定，換權重失效）；main --mode calibrate 自我對局蒐集value/勝負配對（門檻n≥200、勝敗各≥30、≥20局，未過不寫檔、無權重拒絕）；brain僅顯示層套校準（搜尋不變）、mtime熱重載，overlay顯示「校準 n=...」，無校準維持未校準標示。分布落差誠實標示（貪婪自我對局 vs ISMCTS root平均）。
Gemini審查Step31採納修正（GEMINI_STEP31_REVIEW.md）：build_exe.bat重打包備份/合併dist data不刪累積資料、startup_check抽檢compiled_v2未編譯引導compile、compile參數clamp與全失敗回False、chromium.launch友善失敗、spec collect_dynamic_libs(onnxruntime)、build_meta draft缺失不traceback。836項unittest+step19腳本全過（43檔）。詳見STEP32_REPORT.md。
## Step33
一鍵全流程 setup_all.bat：更新(git checkout main+pull)→重編譯(--force)→build-meta→bench→train 1000 --resume→calibrate，逐步[1/6]-[6/6]進度與errorlevel停點（git/編譯/build-meta/train致命停、bench警告續行、calibrate警告標未完全成功；結束碼0/1/2；開頭查git/python、提示耗時約15-40分鐘與Ctrl+C/續訓；git pull更新setup_all.bat本身時建議跑完再雙擊一次）。
Gemini審查Step32未取得：503重試後429免費額度用盡（約20小時後重置），0條意見、未冒充；待額度重置補審（GEMINI_STEP32_REVIEW.md）。本地自查S1-S8已實作：校準標示改「校準·自我對局X局」、isotonic Laplace平滑、weights sha蒐集前計算且無digest不存檔、crawl回bool+main非零exit、min_samples下限200一致、None game_id CV分fold、無權重(隨機模型)不套校準、Platt參數驗證夾值。853項unittest+step19腳本全過（45檔）。詳見STEP33_REPORT.md。
## Step34
效果編譯預設只做最新6彈：batch預設latest_packs=6（compile_effects_llm.py與main --mode compile皆然，--latest-packs N/--all-packs覆寫）。篩選推定：card_set_id數值越大越新取最大6彈（與is_include_rotation完全矛盾時以rotation為準並明示method）；缺card_set_id者以card_id前綴對照學習（一致率>=95%）→rotation→unknown照常編譯不假裝舊彈；全無card_set_id以rotation篩、連rotation都沒有全部編譯明示未篩選。衍生物被最新彈卡連結者一併編譯、token身材表仍全卡池；舊彈標skipped_old_pack（保留身材/費用/關鍵字、effects清空、needs_llm=False，重新入選自動重編清標記），coverage只計最新6彈。
needs_llm逐卡清單只列最新6彈：compile後寫data/needs_llm_report.txt（卡名/id/卡包/未解析段落，無段落附原文，寫入失敗僅警告），與compile共用latest_card_set_ids、舊彈與卡包不明不列、表頭明示範圍；卡表全無card_set_id時列全部並明示。判定頂層needs_llm→effects_v2→規則式重算，無文字殘留旗標不列。
語料/規則擴充：合成語料119→201例，同語料step33 needs_llm 45/靜默6/過度35→Step34 needs_llm 16(全gap)/靜默0/過度0，覆蓋率185/201=92.0%（含刻意gap不與舊97.5%直比）；新action gain_ep/gain_sep（sim上限2）、複合未知子句守衛標needs_llm。887項unittest+step19腳本全過（47檔逐檔）。詳見STEP34_REPORT.md、STEP34A_REPORT.md。未推送、未呼叫Gemini。
## 待實機驗證
Step34：本機compile核對編譯範圍（selected card_set_id是否確為最新6彈、method、unknown/推定張數）與data/needs_llm_report.txt；card_set_id編碼若與假設不同回報調整。
Step33：雙擊setup_all.bat全流程（各停點/警告/結束碼）、live校準標示局數；Gemini補審Step32。
Step32：calibrate 60局耗時/Brier、live校準顯示與刪檔/換權重退回、exe calibrate、重打包保留dist data。
Step31 打包：Windows 雙擊 build_exe.bat 實際打包、dist 整包搬移後 exe --mode live/bench/compile、無 data 首次四步、SmartScreen/防毒、Playwright Chromium 既有安裝下 crawl/build-meta；Step31 修正：衍生多對局記牌器剩餘總數、未辨識手牌時 Alt+S 仍建議攻擊/已知手牌、新局換牌階段對手未辨識數不殘留。
Step25 計數器推估準確度/特殊模式latch/防呆擴大建議；
Step24 單人模式即時進入/特殊模式標示/主教曝光收斂/Alt+S防呆與勝率顯示、職業圖示與牌庫數字diag裁切（ROI推估待確認）；Step20 對局偵測（選單等待/進對局切換/剩餘牌庫扣手牌/對手推斷 prior）、Step21 overlay 版面、Step22 重編譯後 live 建議品質、live完整對局截圖、bench含forward耗時、換牌diag裁切與分數/藍色比例/空位門檻、live換牌標記截圖、先攻換牌、職業徽章模板、場上辨識門檻、13套build-meta、打包exe。
## 後續路線
實機回報修正 → 以真實 cards.json skill_text 重跑 effects 盤點（盛行率加權）→ 長期訓練累積 → 打包發布決策。

## Step35
本地自查Step33-34修正10類（Gemini額度用盡）：校準權重載入失敗中止/weights_path透傳/min_samples下限200一致/樣本守衛/explain負局數；needs_llm清單以select_compile_scope為準、process_single_card fallback不丟效果、EP/SEP中文句式解析；crawl未裝playwright不覆寫卡池、中斷回False、setup_all python stub驗證、update.bat checkout檢查+compile --force。新增 --mode check-meta（check_meta.py純本地）：13套構築蒐集日期>30天警告/>60天強烈警告、40張完整性、meta_archetypes deck_ids核對與build-meta建議。49檔測試全過。詳見STEP35_REPORT.md。

## Step36
程序架構全面盤點（ARCHITECTURE_REVIEW.md：架構圖/瓶頸/技術債/後續P1P2）+高優先優化：io_utils原子JSON寫入與備份回退（cards/meta/cache/overlay/ismcts/calibration/牌組，compile先驗證才備份、損壞回退明示不crash）；FastRNG SplitMix64單int狀態取代env MT RNG（clone 3.8µs vs 舊狀態複製alone 13.9µs，隨機序列改變、determinized語意不變、不需重訓）；encode fingerprint去sorted；belief fallback懶建零全池掃描；感知tick手牌張數傳入省3 OCR、快照mask只算一次（舊117次）、換牌空位跳過辨識；overlay未變不重繪；main執行緒守護。50檔940項unittest+step19全過。詳見STEP36_REPORT.md。未推送、未呼叫Gemini。

## Step37
實機 setup_all 修正：MCTS path 視角反轉（end-turn Q 為對手視角）修為 mover 視角，根治落後偏好結束回合與新vs隨機0%（現有權重已污染，須從零重訓勿--resume）；train_eval 新增 a_actions/a_end_turns/a_illegal 診斷。calibrate 預設60→90局（60局175點<200被拒）。六支 bat 改純ASCII英文提示（UTF-8中文+chcp位移錯位根因）、.gitattributes鎖CRLF、捷徑名以code point組中文不變。全部53檔測試全過。詳見STEP37_REPORT.md。

## Step38
主流構築變體支援：新增 variant_model.py（inclusion 機率三層來源 empirical 多 variant 頻率/explicit flex_cards 策展/heuristic 彈性位推估 3張0.94/2張0.80/1張0.58，estimated 明示）；belief 似然改 log 空間變體模型（表外同職業 tech 卡 0.017 輕罰不強烈排除、表外其他職業重罰、曝光超過代表表張數仍可能），後驗不再過度收斂；ISMCTS 隱藏池抽 variant 構築（empirical 抽真實變體、否則依 inclusion 抽樣+構築內多帶補齊，fallback 懶建保留）；記牌器/狀態列標示變體不確定性與期望剩餘、彈性位 inclusion%。build-meta 合併 meta_decks/variants/<slug>/*.txt（13 套 variant_dir 已明示、variants/README 說明格式）並寫 variant_model 摘要+inclusion_estimate；check-meta 檢查 variant 牌表；訓練輪替載入 variant 構築。尚無真實 variant 牌表蒐集，13 套目前皆啟發式推估（彈性約5-6張），待蒐集變體後重跑 build-meta 升級 empirical。54 檔 992 項 unittest + step19 腳本全過（新增 test_step38 26 項）。詳見 STEP38_REPORT.md。未推送、未呼叫 Gemini。

## Step39
上網蒐集主流構築變體：27份完整40張文字牌表存入meta_decks/variants/<slug>/（12/13套；組合精靈3、節奏精靈3、證據皇家1、海賊皇家3、塞菲巫師2、土印巫師2、咒術巫師2、跳費龍2、臉龍0缺漏、中速夜魔3、兔子主教3、融合超越者1、AF超越者2），來源GameWith/Game8/shadowversewbwiki/nyantan/elpisoul並註明URL與頁面更新日，全部加總驗證40張。缺漏原因：調整後構築多僅圖片牌表（Dexel等）無文字清單、臉龍Game8文字表僅37張不完整，未臆造補牌。多份為11/26調整前版本；環境初期/子型差異大者5份權重0.5。重跑build-meta後12套升級empirical inclusion，臉龍維持啟發式推估。詳見STEP39_REPORT.md。未推送、未呼叫Gemini（額度用盡）。

## Step40
補蒐集變體：證據皇家新增 GameWith 調整後型（2026-12-11更新，40張，與代表差5張），累計28份variant（12/13套）。臉龍/融合查證更正：代表構築本身即 GameWith 調整後完整版（臉龍2026-12-12、融合2026-12-11更新），與代表相同不重複存variant（避免雙重計數）；臉龍其他來源仍不完整（Game8 37張/Dexel圖片），維持啟發式推估；融合維持1份調整前variant。Gemini額度已重置可呼叫（非429），但其認定2026/第10彈不存在、拒給URL與牌表，僅通用渠道關鍵字，無可用線索。詳見STEP40_REPORT.md。未推送。

## Step41
演算法優化（AlphaZero對照）：Dirichlet根噪聲僅訓練(alpha0.3/eps0.25)、溫度退火前30步tau1衰減至0.1(pi目標不變)、FPU reduction0.2(未訪問Q=父Q-0.2，Step37 mover視角換算，訓練+live啟用)、梯度裁剪1.0、每episode多次更新auto(traj每16步1次上限8)、PUCT_C常數化、batch tensor明示float32。Gemini審查5條採納1不採納4附理由。清理多餘資料58檔：根目錄歷史報告29份(程式/測試零引用，摘要保留於本檔各段)、__pycache__、needs_llm生成物、過時META_REPORT；28模組全有引用無可刪、md5零重複。55檔1012項unittest+step19全過。詳見STEP41_REPORT.md。未推送。待實機：從零重訓參數列/episodes-sec/vs隨機、live FPU搜尋行為。

## Step42
清理多餘資料：本機舊 step1-step40、baseline、根目錄歷史報告/paths/校準預覽圖/舊 meta_decks/user_decks 全刪（約80.6MB，根目錄只留 PROJECT_BRIEF+step41+step42）；step42 刪 __pycache__、needs_llm 生成物、STEP41_REPORT、effects_inventory 生成結果/歷史報告（保留 corpus.json+inventory.py，測試引用 corpus）。28模組全有引用、md5零重複、無未引用模組可刪。.gitignore 補 data/*.txt、class_icons、*.log/*.tmp、dist/build、STEP*_REPORT/GEMINI review/archive。55檔1012項unittest+step19全過，核心契約未變。詳見STEP42_REPORT.md。未推送。

## Step43
操作UI（control_panel.py PyQt6五分頁、--mode ui/start_ui.bat）：匯入使用牌組、新增訓練牌組（data/training_decks/，brain load_training_decks加入train輪替）與主流對弈綜合勝率、訓練資料庫清單（13主流+28變體+使用者/訓練）、訓練進度與準確度（權重/calibration綁定/match_log/train_eval）、自我演進。evolution.py演化算法：母體13+28、突變/交叉/合法性修復、貪婪自我對局評估、菁英保留，勝率>=0.5最佳變體寫variants/<slug>/evolved_*.txt不覆蓋（明示演化產物、相對勝率非實戰），build-meta合併後進belief/訓練閉環。Gemini審查429額度用盡待補審。57檔測試全過（43a 19+43b 23）。詳見STEP43_REPORT.md。

## Step44
操作UI優化（僅control_panel.py，功能不變）：深色主題QSS（#1e2128底/#2f6fed主色、分頁選中藍底、主按鈕primaryButton、表格交替列色、logBox等寬字體）；頂部標題列+狀態摘要（使用中牌組/權重/校準四態/主流變體訓練池規模，format_status_summary純函式，未載入明示不捏造，匯入/加入訓練池後自動刷新）；資料庫表格欄寬常數+可排序（填表暫停防錯位）+整列選取+空狀態提示列；對弈評估/自我演進不確定進度條、狀態頁對局勝率determinate進度條；各分頁空狀態placeholder具體化；視窗1100x760/最小900x600。進階Qt元件獨立try import降級（舊stub相容）。58檔1063項test method全過（新增test_step44 9項）。詳見STEP44_REPORT.md。未推送。待實機：start_ui.bat深色渲染/摘要/排序/進度條截圖。

## Step45
操作UI淺色iOS風主題（僅control_panel.py，功能不變）：LIGHT_THEME_QSS取代深色（DARK_THEME_QSS/THEME_QSS保留相容別名），底#f2f2f7/卡片白/主色iOS藍#007aff/文字#1c1c1e/分隔#e5e5ea；圓角按鈕/輸入/表格12px、標題卡/面板16px、次要按鈕無邊框淺灰；分頁改圓角膠囊（無邊框、選中藍底白字）；字體放大基準14→15px（BASE_FONT_SIZE）、標題24px、摘要/log 14px；視窗1180x820/最小960x640、邊距間距加大、表格欄寬加大+列高TABLE_ROW_HEIGHT=38。59檔1071項test method全過（新增test_step45 8項、test_step44同步淺色期望）。詳見STEP45_REPORT.md。未推送。待實機：start_ui.bat淺色渲染/字體/膠囊分頁截圖。

## Step46
牌組代碼/分享連結/QR匯入（新deck_import.py+control_panel匯入分頁）：parse_deck_hash驗證{format}.{class}.{40個4字元token}（class1-7、token數/長度，format語意與token→card_id解碼未驗證不臆造）、parse_share_url驗證shadowverse-wb.com/web/Deck/share?hash=、classify_qr_content分類（share_url/url/hash/4碼/未知）、decode_qr_image以opencv QRCodeDetector（既有依賴）優先+pyzbar選用備援、缺席友善提示。UI新增代碼輸入+分享連結貼上+QR選檔（背景執行緒）：4碼/QR解出4碼明示WB API未驗證並引導Deck Portal取得分享連結/文字牌表；hash/分享連結顯示format/class/40張並嘗試既有card_id頁面掃描備援（推廣至share端點，恰好40個可組牌id才匯入，失敗明示+引導，不匯入錯牌）；其他官網URL走既有import_from_text、非官網不抓取。spec hiddenimports補deck_import。60檔1107項全過（新增test_step46 36項）。詳見STEP46_REPORT.md。未推送。待實機：真實QR圖片解碼、分享頁掃描是否含40個card_id、UI渲染。

## Step47
QR匯入修正：根因cv2.imread在Windows不支援中文路徑（Nai實機OneDrive圖片路徑讀圖失敗誤報格式問題）。deck_import改np.fromfile+cv2.imdecode讀圖（舊版無imdecode備援imread）、錯誤區分path/format、_qr_variants多尺度預處理重試（原圖/灰階/2x/3x/0.5x/自適應二值/Otsu）、pyzbar先讀bytes開圖。61檔測試全過（新增test_step47 5項）。詳見STEP47_REPORT.md。未推送。待實機：同一中文路徑截圖重試QR匯入。

## Step48
簡化匯入功能：UI 匯入與訓練分頁移除文字牌表貼上/選檔入口，只保留官方牌組代碼/分享連結/QR（訓練分頁改官方入口加入訓練池、不設使用中，deck_import resolve_import_input 新增 import_active=False ids-only 模式與 deck_ids 回傳）；後端文字解析保留供內部使用、UI 不暴露；引導文字不再指向文字牌表。追加針對性訓練 targeted training：新 targeted_training.py（對手攤平全部主流代表+變體、訓練前/後各對手 2 局評估、整體綜合勝率精準度與各對手勝率變化比較、紀錄 data/targeted_training.jsonl）；brain train_offline_v2(targeted=True) 主方固定使用中牌組、對手逐一輪替（每位先/後攻各一局）、progress_callback 與 _targeted_stats；UI 訓練分頁可啟動（episodes 預設200、背景執行緒、進度/結果顯示）；CLI --mode train --targeted。綜合勝率為貪婪自我對局相對指標非實戰。62檔1128項test method全過（新增test_step48 14項）。詳見STEP48_REPORT.md。未推送。待實機：官方入口匯入/加入訓練池、針對性訓練進度與勝率變化顯示。

## Step49
UI流程重整+平行訓練：分頁改「1匯入牌組→2針對性訓練→3變體演進→4訓練資料庫→5訓練進度與準確度」，頂部流程指示依使用中牌組標示目前步驟（未匯入明示先匯入）；變體演進以匯入牌組為母體（evolution.run_evolution_from_deck：原牌組菁英保留、突變1-3張/同slug交叉、對主流池同評估種子配對比較、勝率>=原牌組或>=0.5且與既有不同才存variants/<slug>/evolved_*.txt，slug相似度<0.5/並列存user_evolved不亂歸類，永不覆蓋、檔頭明示母體/世代/勝率/相對指標），原全主流演進保留次要選項。平行訓練：新parallel_training.py，train_offline_v2(workers=) 0/1單程序原路徑、>1指定、-1自動偵測（clamp(cpu-1,1,8)）；multiprocessing spawn worker只蒐集trajectory（state/pi/target格式與單程序一致）、主程序集中更新，每輪共用state_dict CPU快照（陳舊上限一輪）、worker torch執行緒限1、Windows spawn/freeze_support防護；無真實torch/probe/pool失敗明示降級單程序不假裝平行；targeted訓練經run_targeted_training(workers=)轉傳、結果含episodes_per_sec/parallel_info；CLI --mode train --workers -1/4（compile預設6不變）；UI針對性訓練可選worker數（自動/1/2/4/8）並顯示episodes/sec（有量測才顯示）。65檔1184項test method全過（新增49a 24+49b 14+49c 18）。詳見STEP49_REPORT.md。未推送。待實機：Windows真實torch平行加速比（完成列episodes/sec對照單程序0.456）、UI流程截圖、匯入牌組演進一輪產出與build-meta合併。

## Step50
自動更新（免手打 cd+git pull）：新 auto_update.py（find_repo_root 往上找 .git、check_for_updates git fetch 後 rev-list 比對 HEAD...origin/main、perform_update 只做 pull --ff-only；非 main 分支/工作區髒/分岔/無 git/無 repo 一律明示拒絕不動工作區，不 merge/rebase/reset/stash；SV_AI_NO_AUTO_UPDATE=1 停用；runner 可注入單測）。UI 頂部新增更新狀態列+按鈕：啟動背景檢查顯示已是最新版/有新版落後 N commit，有新版按鈕變「一鍵更新」，更新成功提示關閉重開。start_ui.bat/start_live.bat 啟動前自動 git pull --ff-only（.git 存在且 git 可用才跑，失敗只 [WARNING] 不阻擋，純 ASCII/CRLF 維持）。spec hiddenimports 補 auto_update。66檔1195項test method全過（新增test_step50 11項）。詳見STEP50_REPORT.md。未推送。待實機：雙擊 start_ui.bat 看自動 pull 與頂部更新狀態、一鍵更新後重開。

## Step51
牌組連結匯入實測修正：deck_import 支援 Nai 真實連結 /<lang>/deck/detail/?hash=（cht/en/ja，is_detail 標示，classify 歸 share_url，QR/貼上同路徑）；掃描備援候選來源依序原連結→/web/Deck/share→/web/Deck/detail→/web/Deck/deckDetail（API 候選未驗證，恰好 40 個卡池 id 才採用），card_id 掃描擴充 cardId/card_id=/data-card-id=；UI placeholder 改 detail 範例。token 解碼研究：4 字元 base64url 整數、早期卡近似 card_id-2663050 但第9-10彈不符，推測伺服器對照表，未臆造解碼表；detail 頁 JS 渲染、API 未查證。67 檔 1202 項全過（新增 test_step51 7 項）。詳見 STEP51_REPORT.md。未推送。待實機：貼 Nai detail 連結匯入看是否掃到 40 張，失敗回傳訊息再改渲染抓取/API 查證。

## Step52
牌組連結瀏覽器渲染抓取：Nai 實機 detail 連結解析正確（format1/class2/40張）但靜態掃描 0 個 card_id（JS 渲染）。deck_import 靜態掃描不等於40時改 Playwright 渲染 detail/share 頁：網路攔截 /web/ JSON 封包（extract_deck_ids_from_payload：dict card_id+張數展開、純 id 清單、{id:count}，deck_enabled_num 不當張數）+ 渲染後 DOM（extract_deck_ids_from_dom：card_id 掃描、卡圖 hash 對照次數/×N徽章、卡名×N徽章同名以職業消歧不猜）；候選經卡池過濾恰好40才匯入，結果 source=static/network/dom，UI 成功顯示來源。playwright/Chromium 缺席友善明示修復指令，SV_AI_NO_BROWSER_RENDER=1 可停用，renderer 可注入單測。68檔1219項全過（新增test_step52 17項，Playwright stub）。詳見STEP52_REPORT.md。未推送。待實機：重貼 Nai detail 連結看渲染匯入是否成功（來源標示），失敗回傳訊息再調整擷取策略。

## Step53
匯入牌組內容顯示驗證（Nai 問匯入是否正確）：control_panel 新增 deck_content_rows/format_deck_content（同卡合併張數、依費用排序、中文卡名優先、卡池查無 id 明示不捏造）、parse_reference_deck_text、compare_deck_with_reference/format_reference_comparison（參考牌表 examples/nai_deck.txt 證據連携皇家日文卡名以卡池 name/card_name/name_ja 正規化對照逐卡比對；完全相同/逐卡差異明示，卡名對不到（未 build-meta）或同名多版本無法消歧時 comparable=False 不判定相同或不同）。匯入三入口（代碼/連結/QR）、import_active_deck、訓練池官方/QR 加入成功後皆附 40 張清單與比對結果顯示；顯示失敗不推翻匯入。69檔1231項全過（新增test_step53 12項）。詳見STEP53_REPORT.md。未推送。待實機：重貼 detail 連結匯入，截圖確認清單與比對結果。

## Step54
針對性訓練對手同步變強+league快照池（Nai問反方是否同時變強）：原本即self-play共用模型逐episode/逐輪更新、雙方樣本都訓練，反方同步變強；補league防只跟現在的自己打造成策略循環/遺忘。新league_training.py（純邏輯LeaguePool：初始權重錨點永遠保留+最近快照上限8、Bresenham低差異分配比例精確且50%時每位對手先/後攻兩局恰一最新一歷史、快照間隔預設episodes/8）。train_offline_v2(opponent_league=True預設,league_size=8,league_current_ratio=0.5,league_snapshot_every=None，僅targeted)：約半數對局對手最新權重雙方樣本都訓練、半數輪替歷史快照且只訓練主方樣本（凍結對手pi為舊策略不學回）；單程序獨立對手模型載入快照、平行worker同理（assignment主程序決定隨任務傳遞、fallback不重抽、歷史局才傳快照）；統計_targeted_stats["league"]分源局數/勝負/樣本與model._league_info、jsonl紀錄。UI針對性訓練分頁明示機制（TARGETED_MECHANISM_HINT）、結果顯示最新/歷史局數與「評估雙方皆最新、勝率相對指標持平不代表沒進步」；CLI --no-opponent-league可停用（仍self-play同步變強）；spec hiddenimports補league_training。70檔1249項test method全過（新增test_step54 18項、test_step28c同步evaluator期望）。詳見STEP54_REPORT.md。未推送。待實機：訓練log對手機制/快照新增列、結果分源局數、episodes/sec變化。

## Step55
正反方勝利獎勵機制+防過擬合（Nai要求建立正反方獎勵、保證不能過擬合）：新reward_system.py零和對稱獎勵（勝+1/敗-1/和0+血量差shaping±0.10+場面shaping±0.05+回合效率±0.05越早分勝負幅度越大，總shaping上限±0.20，value target clamp[-1,1]，正反方raw/target互為相反數，勝局最差>和局最好>敗局最好不翻轉勝負）；模擬器終局對稱化（同歸於盡/回合上限未分勝負=和局winner=-1，舊版同歸於盡判player0勝/超時判player1勝）；MCTS終局葉值、單程序/平行worker訓練target統一value_target（舊版和局誤判敗-1）；獎勵統計（正/反方各分量平均、零和檢查、平均終局回合）進targeted_stats/model._reward_stats/jsonl/UI結果。防過擬合新anti_overfit.py：AdamW weight_decay參數化預設1e-4、ResBlock dropout預設0.10（獨立屬性不改state_dict鍵名舊權重可載入，僅梯度更新train mode開啟、蒐集/MCTS/live eval關閉）、驗證集早停（targeted保留約20%對手本輪不訓練且保留集依累計episodes輪替，每val_every集目前vs訓練前凍結模型保留集貪婪驗證val_games局，勝率低於最佳>min_delta 0.02連續patience 3次停並還原最佳快照；一般訓練同牌組鏡像驗證；validation_fn可注入，無真實torch明示未執行）、對手多樣性entropy有效對手數、過擬合指標（泛化差距/驗證回落/風險分級經驗門檻）。UI針對性訓練分頁明示獎勵+防過擬合機制，結果顯示獎勵統計與過擬合指標；CLI --weight-decay/--dropout/--no-early-stopping；spec hiddenimports補reward_system/anti_overfit。誠實標示：機制降低並偵測過擬合、早停攔截，不假裝絕對保證；驗證20局噪聲以min_delta/patience容忍。71檔1268項test method全過（新增test_step55 19項、test_step49a同步target公式與超時和局期望）。詳見STEP55_REPORT.md。未推送。待實機：訓練log獎勵/防過擬合/驗證列、結果獎勵統計與過擬合指標、早停是否誤觸發、episodes/sec含驗證成本變化。

## Step56
移除4碼牌組代碼入口（Nai實機要求刪掉該功能）：control_panel「1匯入牌組」移除code_hint/deck_code_edit/deck_code_btn/_on_import_deck_code，「2針對性訓練」移除training_code_edit/training_code_btn/_on_add_training_code，兩分頁只保留分享連結+QR；移除後端包裝import_deck_code，按鈕啟用清單同步；所有使用者引導文字改「分享連結/QR」（含targeted_training/module_4_brain無牌組引導）。deck_import後端4碼分類（parse_deck_code/classify/DECK_CODE_GUIDANCE）保留僅供QR解出/誤貼4碼誠實引導至Deck Portal取分享連結/QR，不提供代碼匯入、不打未查證API。72檔1275項test method全過（新增test_step56 8項，同步43a/44/46/48/49c/53期望，46由36→35項）。詳見STEP56_REPORT.md。未推送。待實機：start_ui.bat確認兩分頁無4碼輸入列、detail連結匯入仍成功。

## Step57
牌組資料庫選取+自動去重+自動命名（Nai要求免反覆匯入）：control_panel新增list_selectable_decks（使用者data/decks+訓練池data/training_decks，含deck_ids/職業推斷/指紋/重複標示）、format_saved_deck_content（選取即顯示費用排序卡名清單，文字牌表顯示原文）、select_saved_deck（設為使用中免重匯入，已存只切換不重寫、訓練池複製保存原檔保留、同名不同內容改唯一名稱不覆寫、張數不完整拒絕）。UI「1匯入牌組」新增資料庫已有牌組下拉選取器（選取自動顯示內容、設為使用中/重新整理清單/清除重複牌組按鈕），「4訓練資料庫」選取列自動顯示內容（路徑欄對應防排序選錯）+將選取牌組設為使用中。自動刪除重複：deduplicate_saved_decks同目錄內card_id多重集指紋完全相同才刪、每群保留一份（使用中優先其次最舊），主流/變體與跨目錄相同不刪、空/損壞檔不當重複、dry_run報告、同步manager.saved_decks；匯入/加入訓練池成功後自動執行並報告，另有手動按鈕。自動命名：auto_deck_name職業_日期（如皇家_20261212，同名_2/_3不覆寫，職業未知牌組_日期不亂猜）；分享連結/QR未命名以hash職業命名（deck_import._finish_import，取代imported_xxxx/shared_deck）、訓練池未命名同理不覆寫、文字匯入未命名依非中立卡多數職業推斷（PlayerDeckManager._auto_deck_name）；有填名稱維持原名。73檔1294項test method全過（新增test_step57 19項）。詳見STEP57_REPORT.md。未推送。待實機：下拉選取既有牌組顯示內容與設為使用中、清除重複只留一份、留空名稱匯入自動皇家_日期命名。
## Step58
變體演進呈現改善：deck_diff_detail 含費用/原張數->變體張數/費用曲線、卡名中文優先，format_deck_diff 逐卡明示移除/加入哪些牌，evolution log 與回傳 diff_text、UI 結果顯示換牌明細；演進分頁改白話說明（換 1-3 張牌組合對打評分）。睡眠持續訓練 overnight_training.py：整夜循環針對性訓練->變體演進->天梯 CR，每輪 checkpoint data/overnight_state.json + log，時長上限（預設 8 小時）/最大輪數/停止按鈕/連續 3 輪失敗停/單輪失敗不崩/中斷續跑；UI 訓練分頁啟動/停止 + 永不睡眠提示，CLI --mode train --overnight --hours。沿用 Step55 早停與權重守門。天梯 CR ladder_cr.py：模型與對手構築各有 CR（初始 1000），段位青銅<800/白銀/黃金1000/白金1200/鑽石1400/大師1600/宗師1800+，Elo 期望零和增減分、K 定位期 40/一般 24/大師 16，配對權重 CR 接近高斯+多樣性下限 15%；targeted 訓練依 CR 配對排序、訓練後評估記入 data/ladder_cr.json、結果顯示 CR 變化與段位。誠實標示 CR/勝率為自我對局相對指標、程式無法阻止 Windows 睡眠。1311 項 unittest + step19 腳本全過（74 檔）。核心契約未變。詳見 STEP58_REPORT.md。
## Step59
天梯沙盒（Nai要求模擬真實天梯、睡覺運行看哪些變體最強）：新ladder_sandbox.py，每職業10名AI共70名（主流代表+既有變體優先入選，不足者同職業強者交叉/突變1-3張生成新變體補滿，明示origin/母體不冒充人工表；現環境41套既有+29生成），逐局依CR接近配對（同原型/重賽懲罰、鏡像允許、先攻平衡），Elo零和增減分（ladder_cr），貪婪策略雙方同策略比構築。淘汰：CR<1000且打滿30局才刪、每輪每職業最多3名（防零和半數<1000單輪刪半族群，其餘下輪繼續面臨淘汰），淘汰封存紀錄不刪原始牌表；淘汰後自動填補新AI維持每職業10名（未上場既有變體優先、已淘汰構築冷卻不回鍋，其次強者交叉/突變演進產出，新AI CR1000重新定位、指紋不重複）。整夜run_sandbox時長上限預設8小時/最大輪數、每輪checkpoint data/ladder_sandbox.json+log、中斷續跑、停止半輪不淘汰、reset封存舊狀態不刪除。排行榜（全體CR/各職業前3/勝率榜須滿30局/淘汰紀錄）與推演結束各職業第1名構築展示（卡名清單費用排序中文優先、勝率、CR、母體）。UI同一control_panel新增「6天梯沙盒」分頁（不另開視窗：排行榜表格70列、啟動睡眠運行/先跑一輪/停止、淘汰填補log、重新整理/展示各職業第1名/重置兩段確認，永不睡眠與擇一啟動提示）；CLI --mode sandbox --hours/--sandbox-rounds/--sandbox-games/--sandbox-reset；spec hiddenimports補ladder_sandbox。誠實標示CR/勝率自我對局相對指標非實戰、生成變體明示、無真實卡池以合成驗證。75檔1327項test method全過（新增test_step59 16項，同步43a/44/45/49c分頁期望5->6）。核心契約未變。詳見STEP59_REPORT.md。未推送。待實機：先跑一輪量測210局耗時與排行榜、睡前永不睡眠整夜運行後截圖各職業第1名與淘汰填補紀錄。
## Step60
沙盒對局回放（Nai選加）：新sandbox_replay.py（snapshot_env雙方全公開快照手牌/場面/血量/PP/EP/SEP/牌庫墓地/計數器、describe_replay_action明示卡名目標、record_game與_play_one_game同種子同policy錄製不改勝負非法動作標示、score_replay精選評分冠軍參與/全體第1/CR/爆冷/接近/局長、data/sandbox_replays.json原子寫入上限30局id去重損壞回空封存不刪除、format_replay_step開局/逐步/變化/結局）。ladder_sandbox整合：run_round任一方為職業目前第1名對局錄製、每輪保留前5局存檔（半輪停止照存）、注入play_fn回傳(outcome,replay)收集只回outcome不捏造、record_replays可停用；run_sandbox累計replays_recorded摘要明示、reset封存回放。UI同一「6天梯沙盒」分頁新增精選對局下拉/重新整理/回到開局/上一步/下一步/跳到結局/位置標籤/回放顯示框，選局顯示開局逐步看手牌場面血量PP變化，尚無回放明示；spec hiddenimports補sandbox_replay。誠實標示上帝視角模擬非實戰、只錄冠軍精選非每局。76檔1339項test method全過（新增test_step60 12項）。核心契約未變。詳見STEP60_REPORT.md。未推送。待實機：先跑一輪確認下拉冠軍對局與逐步回放顯示、整夜後保留30局截圖。
## Step61
現場推演展示（Nai要求回放不要訓練中一直產生資料，改訓練完UI現場推演一局展示成果）：ladder_sandbox run_round/run_sandbox record_replays預設True改False，整夜推演預設不錄製不寫data/sandbox_replays.json；可開關UI勾選框「推演中記錄精選回放（預設關）」（QCheckBox缺席退回按鈕）與CLI --sandbox-record-replays，開啟維持Step60每輪前5局上限30局。新run_showcase_game/format_showcase_summary：排行榜第1名對次高名（優先不同職業）即時打一局回傳逐步回放，不改CR/勝負/名單、預設不存檔（save=True才存），無沙盒狀態以主流池臨時挑選不寫狀態檔，主流池不足明示失敗。UI沙盒分頁新增「現場推演一局（展示訓練成果）」按鈕背景執行緒生成、載入回放檢視器記憶體播放（摘要雙方構築/CR/結果），後端包裝run_sandbox_showcase；文案同步預設不錄製。誠實標示同策略自我對局上帝視角非實戰、單局噪音大。77檔1347項test method全過（新增test_step61 8項，同步test_step60錄製改顯式開啟）。核心契約未變。詳見STEP61_REPORT.md。未推送。待實機：勾選預設關、整夜不再新增回放、按現場推演一局逐步播放截圖。
## Step62
回放仿遊戲畫面展示（Nai要求仿真實遊戲畫面、保留重要訊息即可）：sandbox_replay新增replay_board_view純函式view model（標題/回合/步數、動作橫幅+變化、雙方主戰者血量/PP圓點/EP·SEP菱形/牌庫墓地手牌數/計數器、場上從者卡片攻防/關鍵字/受傷hp-max/可攻擊/空格補滿5格、手牌列費用卡名/攻血或類型/可打出亮框/長名截斷、結局勝者；top對手在上bottom我方在下）。UI同一「6天梯沙盒」分頁新增深色戰場面板sandbox_board_widget（QSS gameBoard/leaderBarActive金框/followerCardReady綠框/handCardPlayable藍框/emptySlot），逐步回放重繪，尚無回放/推演中/失敗佔位，舊文字明細框縮小保留。誠實標示上帝視角模擬非實戰、無卡圖動畫簡化展示。追加資料保留上限：盤點data/寫入確認訓練只更新參數與牌組資訊（權重/checkpoint單檔覆寫、league/早停快照記憶體上限8/1、沙盒/睡眠/CR狀態覆寫且history上限100/100/200、eliminated300、回放30局、cards/meta覆寫+單一.bak、設定/校準/診斷覆寫、牌組匯入才新增且Step57去重、diag PNG固定名覆寫）；原無界累積者全加上限：io_utils.append_text_capped輪替（match_log最近1000行/2MB、train_eval 500行/1MB、targeted_training 200行/2MB、overnight/sandbox log 2000行/1MB）、prune_archives封存.bak-時間戳只留最新3份（沙盒狀態/回放）、evolution每slug evolved_*.txt只留最新10份（人工變體與剛寫入不刪）、ladder_cr對手條目上限200（舊條目依局數淘汰）。log輪替後統計只涵蓋最近紀錄為刻意取捨。78檔1358項test method全過（新增test_step62 11項）。核心契約未變。詳見STEP62_REPORT.md。未推送。待實機：現場推演一局仿遊戲畫面截圖、整夜後data/大小有界確認。
## Step63
起始 CR 改 1500（Nai 要求）：ladder_cr/ladder_sandbox INITIAL_CR 1000->1500，沙盒淘汰門檻 ELIMINATION_CR 同步 1000->1500（維持跌破起始分且打滿30局才淘汰、每輪每職業最多3名保護不變），段位整體上移500（青銅<1300/白銀1300/黃金1500/白金1700/鑽石1900/大師2100/宗師2300+，起始仍黃金；大師K門檻2100、CR上限3500）。舊狀態遷移：ladder_cr.json/ladder_sandbox.json 新增 cr_scale_version=2，舊版載入時模型/對手/AI/淘汰/歷史 CR 整體+500只遷移一次，避免新門檻下誤判低段或整批誤刪，相對排名不變。UI/CLI 文案同步 CR<1500。79檔1363項test method全過（新增test_step63 5項，同步58/59期望）。核心契約未變。詳見STEP63_REPORT.md。未推送。待實機：新AI起始1500、既有狀態+500遷移與淘汰文案截圖。
## Step64
沙盒展示改善（Nai實機截圖排行榜被擠到只看2列、冠軍塞log截斷）：「6天梯沙盒」整頁QScrollArea可捲動、排行榜表格最小高440px全列現役AI、log限高170px、冠軍構築專用大框最小高320px推演結束自動填入（每職業一段標題/成績/母體/差異/構築依費用分組卡名×張數）。最終CR>1800職業圓餅圖：cr_class_distribution嚴格>1800每職業含0名佔比/顏色/最高CR、無人達標明示不捏造，UI QPainter圓餅+圖例、摘要附文字圖例。每職業AI數量可調整1-30預設10（UI輸入/CLI --sandbox-agents，調大補新AI、調小保留高CR其餘封存不刪牌表可再入選）。變體差異記錄：以主流代表為基準baseline+deck_diff（多帶/少帶），存檔基準只存一份agent只存差異+指紋載入還原驗指紋，候選/填補/生成指紋去重、現役重複清除保留CR最高，推演無相同牌組。80檔1381項test method全過（新增test_step64 18項）。核心契約未變。詳見STEP64_REPORT.md。未推送。待實機：整頁捲動/排行榜多列/冠軍框/圓餅圖/改AI數量截圖。
## Step65
CR段位改名（Nai定義）：青銅<1300/白銀1300/黃金1500保留，Epic>=1650、Ultimate>=1750、Legend>=1850，CR>=1850且全體牌組CR前5%為Beyond（舊白金/鑽石/大師/宗師移除；K高段門檻改Legend1850）。Beyond相對判定：beyond_cutoff名額ceil(總數*5%)（70名取前4）、門檻max(1850,第4名CR)、同分並列一併列入；tier_of(cr,all_crs)無全體資料最高Legend不假裝判定，next_tier Legend未達Beyond回距門檻分數或(Beyond,None)。顯示接線：沙盒排行榜/職業篩選（仍全體判定不灌水）/冠軍構築、天梯摘要/對手榜/record_matches、針對性訓練配對皆傳全體CR（沙盒=全部現役AI、天梯=模型+全部對手）；文案LADDER_HINT/SANDBOX_HINT/UI提示同步。81檔1390項test method全過（新增test_step65 9項，同步58/63期望）。核心契約未變。詳見STEP65_REPORT.md。未推送。待實機：排行榜段位欄Epic/Ultimate/Legend/Beyond顯示截圖。
## Step66
沙盒按鈕可見性修正（Nai實機截圖啟動/先跑一輪/停止不見）：根因Step64整頁捲動+控制列輸入框無寬度上限撐滿把按鈕擠出畫面右側。改上方固定控制列（sandboxControlBar，說明/時長/局數/每職業AI數量/同時打牌worker/啟動/先跑一輪/停止/摘要/進度，輸入框限寬80-120px）+下方捲動區（排行榜以下）。同時打牌worker選擇自動/1/2/4/8（預設自動保留1核上限8）：ladder_sandbox spawn分批平行打局、種子先固定結果依賽程順序套用CR與單程序等價，注入play_fn/policy/evaluator或spawn失敗明示降級單程序不假裝平行，CLI --sandbox-workers；順修每職業AI數量解析後未傳入後端bug。每職業AI上限30->40（Nai填40，共280名，UI/CLI/後端1-40）。排行榜刷新按鈕移標題旁主按鈕；推演中自動刷新排行榜（QTimer每5秒、log到達強制間隔>=1秒，不覆寫輸入中AI數量/不刷回放；狀態每輪checkpoint才更新）。段位CR<1650顯示「-」（不顯示青銅/白銀/黃金，Epic1650/Ultimate1750/Legend1850/Beyond不變，ladder_cr.TIERS統一）。82檔約1399項全過（新增test_step66 9項，同步58/63/64/65期望）。核心契約未變。詳見STEP66_REPORT.md。未推送。待實機：按鈕固定可見/worker選擇/填40啟動/刷新位置與自動刷新/段位「-」截圖、worker自動vs1耗時對照。
## Step67
沙盒自動停止修正（Nai按啟動睡眠沙盒沒多久自己停）：根因run_sandbox單輪run_round例外未捕捉穿透UI背景執行緒work()（亦無try/except）靜默死亡、sandbox_done永不送出按鈕卡停用，且配對失敗直接break整夜推演。修正：每輪deepcopy快照，例外/配對失敗還原狀態（半輪CR/局數不重複）+log明示錯誤+退避5-60秒自動重試持續到時長上限/最大輪數/使用者停止，退避可中斷、成功重置連續錯誤、errors_recovered統計與摘要顯示、每輪開始log已運行時數；control_panel背景執行緒包try/except送sandbox_done明示未預期錯誤停止原因並恢復按鈕，done handler summary label顯示「沙盒已停止：原因（進度已保存可續跑）」。83檔全過（新增test_step67 3項）。核心契約未變。詳見STEP67_REPORT.md。未推送。待實機：整夜運行不再自己停、錯誤自動重試log、停止原因顯示截圖。
## Step68
沙盒又停真根因修正（Nai第67輪又停、按鈕恢復可按無停止原因）：Qt QPushButton.clicked(bool) 直接連 _on_start_sandbox(max_rounds=None)，點擊傳入 False 成 max_rounds=False，後端 max(1,int(False))=1，睡眠運行只跑一輪即「達到最大輪數 1」停止（Step67錯誤重試非此因）。修正：按鈕改 lambda checked=False 明確 max_rounds=None、_on_start_sandbox 與 run_sandbox 皆 bool 防護視為未指定（依時長運行到上限/使用者停止）；排行榜刷新按鈕同理防 clicked bool 誤傳 sync_agents_input。停止原因必顯示：新增專用 sandbox_stop_label，done handler 先 refresh_sandbox 再寫停止原因（舊版寫 summary label 後立刻被 refresh 覆寫成輪次摘要，故看不到原因）。84檔全過（新增test_step68 2項：max_rounds=False連跑多輪至使用者停止、UI接線與停止原因順序）。核心契約未變。詳見STEP68_REPORT.md。未推送。待實機：啟動睡眠沙盒確認連續多輪不一輪停、停止後原因常駐顯示截圖。
