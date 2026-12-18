# sv_ai_v2 狀態總覽
Step70 以前歷史已瘦身移除（原文在 git 歷史與各 step 目錄）；以下保留 Step70 起與現行待辦相關段落。

## Step70
規則修正（Nai截圖）：先攻開局5張/牌庫35（換牌雙方4張後先攻抽回合牌，後攻4張自己回合抽至5）；好奇的探鼠「其他原始消費1卡片2張以上」條件編譯為threshold metric（身分排除自身、印刷費用計數），空場1/1、2張其他1費才3/2。最新6彈重爬重編：crawl預設60頁（舊30頁漏993張卡池尾端）、API未完整回False不假成功、setup_all改七步（更新→crawl→compile最新6彈→build-meta→bench→train→calibrate）/update.bat同步crawl、compile新增data/effects_audit_report.txt逐彈覆蓋稽核。effects強化：未知條件/激奏/結晶/消失安全抑制不誤觸、其他從者target、多指定、攻防過濾、障壁/光紋/不能被攻擊/不會被能力破壞、牌組拉怪summon_from_deck（徒姬實例）、進化action、亡者召還（墓地身分）、破壞護符（計數近似）、移除關鍵字、爆能強化補扣差額、信仰原子消耗、奧義/解放奧義、協作、進場/法術/抽牌/受傷trigger、連擊含本卡；合成語料222例needs_llm 8（同201例由16降至4）、靜默誤解析0。CR分段壓縮：最高2400，1650起贏分倍率0.90→0.35、輸分1.10→1.65分段（分越高贏加越少輸扣越多，高段通縮防膨脹；既有分不回溯、僅截斷>2400，cr_scale_version=3）。86檔1435項測試全過。核心契約未變。詳見STEP70_REPORT.md。未推送。待實機：setup_all七步crawl/compile回傳effects_audit+needs_llm報告、探鼠/先攻手牌回放確認、沙盒CR高段加減分。

## Step71
賽菲巫入場計數+模擬開局留換（Nai截圖入神的實驗體）：根因編譯器丟棄「本場其他同名進場5張以上」條件致+3/+3無條件誤觸、sim無進場歷史、進入戰場時誤歸fanfare（召喚不觸發）、具名token模板丟棄effects_v2。修正：新trigger self_entered（打出/召喚皆觸發，探鼠同步）、同名歷史編譯threshold metric=my_other_same_name_entered_count+condition_card_name、sim entered_name_counts每方累計（離場仍計/對手不混/clone深複製）與統一進場登記（打出/召喚token/拉怪/亡召/複製，變身奪取不登記，metric扣自身得其他張數）、token靜態表新增實驗體2費2/2突進+歷史分支且動態卡池表/召喚模板/生成卡保留effects_v2。第1-5張2/2、第6張起5/5突進驗證。開局留換原本沒做（先攻直接抽5）：改雙方各抽4→依live同一套曲線策略留換（mulligan_replace_indices，後攻Bonus PP可留5費）→先攻抽第5張，換掉牌抽替代後才洗回不立刻抽回、mulligan_replaced記錄換掉張數。87檔1447項測試全過（新增test_step71 12項，同步test_step70 trigger期望）。核心契約未變。詳見STEP71_REPORT.md。未推送。待實機：重跑crawl+compile寫入新條件、回放第6張實驗體5/5與開局留換手牌；live快照無進場歷史可能低估任務進度、留換改變起手分布建議重訓。

## Step72
牌效全部重做盤點（Nai要求）：三路並行（編譯器/模擬器/語料）整合。合成語料222->332例對抗性句式，盤點發現靜默誤解析23/過度標記4，修復後靜默0/過度0；正確解析279（exact210+approx69）、正確標記needs_llm 53、未標記覆蓋84.0%（對抗性配比非實卡率，真實覆蓋待本機crawl+compile稽核）。編譯器：條件污染切段/否則反轉、敵我誤映射、隨機變指定、未知觸發unsupported抑制、選擇模式拆分、授予常駐改偽關鍵字帶target、新action silence/swap_hands/gain_rally/cost_increase_hand。模擬器：沉默/交換手牌/倒數護符/紋章/替代形態抑制，修重複進化/潛伏/免傷誤擋破壞/trigger漏觸發/墓地身分/多指定/choose clone污染等；48 action/21 trigger/17 condition皆有執行或抑制路徑。剩餘缺口皆標needs_llm不臆測（紋章獲得/激奏結晶形態/封印/額外回合/具名token身材未知/選2項近似等）。90檔1522項測試全過（新增72a39/72b29/72c7）。核心契約未變。詳見STEP72_REPORT.md。未推送。待實機：setup_all重爬重編回傳effects_audit+needs_llm、舊權重受污染須重訓不resume。

## Step73
模型參數重設（Nai確認做）：舊權重在錯誤規則/牌效下訓練已污染，且只拿掉--resume仍會warm start載入現役權重檔，故setup_all第6步訓練前新增reset_model_state.py：舊權重/checkpoint/.prev/.candidate/calibration改名加日期時間後綴備份保留（如sv_eval_model_v2.bak-20261213-075341.pt，碰撞加序號不覆寫）、現役清空，train 1000從零訓練不resume；沙盒ladder_sandbox.json先日期備份再保留名單/牌組/基準差異/每職業AI數量、全體CR重置1500戰績輪數淘汰歷史歸零（存檔重讀驗證），模型天梯ladder_cr.json同步備份重置1500；缺檔不捏造、沙盒損壞整檔封存移出現役下次重建；重設失敗setup_all致命停點不帶污染續跑。setup_all開頭警告每次重跑全流程都會再次備份重設（補跑calibrate勿重跑全流程），bat維持純ASCII/CRLF，README/spec hiddenimports同步。91檔1532項測試全過（新增test_step73 10項，同步33/37c期望）。核心契約未變。詳見STEP73_REPORT.md。未推送。待實機：setup_all第6步[Reset]備份清單與從零訓練log、沙盒全體CR1500名單保留截圖。

## Step74
Gemini審查牌效重做（Nai質疑未問Gemini）：實際呼叫gemini-flash-latest審Step70-72（原文GEMINI_STEP74_REVIEW.md）+本地對抗探測（編譯器115語料外句式/模擬器48action·21trigger）逐項驗證。採納：partial execution抑制（branch partial標記，含代價action/不完整choose整段不執行）、護符實體佔場格（合法動作/召喚/拉怪全改_board_full，紋章不佔格土印計數近似保留）、奧義進手戳記差分計數（神抽不滿充能，無戳記退回全域近似）；summon_from_deck場格截斷已滿足不改、CR壓縮數學核對守分82.5%對低270分期望恰平衡不改Nai設計、沉默無光環系統不適用。探測新發現Step72語料外靜默誤解析大批（，否則/反之全執行、選擇模式、分隔全執行、雙條件遺失、以下metric缺、空手錯邊、未知觸發誤歸fanfare、替代形態無數字、X錯邊、捨棄filter收益免費、隨機目標誤self等）逐項修正或unsupported抑制+防禦驗證器，不再宣稱實卡靜默0。爬蟲資料驗證：新data_validation.py（欄位/值域/重複/缺漏對照/連結懸空/卡包最新6彈/rotation矛盾/標籤殘留，compile後寫data/data_validation_report.txt）；欄位錯位深查確認探鼠身材extract正確（common1/1 evo3/2，主因Step70條件丟棄）但parse_raw_card合併evo文污染raw_text/keywords已修（raw_text只本體文）、缺漏預設掩蓋（cost1/class0/Card_id/bool字串）改嚴格解析+missing_fields明示、clean_skill_text標籤/entity順序修正。模擬器審計高嚴重修正：幽靈戰鬥中止、attacked_this_turn防攻擊刷新、destroy_amulet self拆自身、護符/紋章trigger廣播+is_emblem編譯來源、暫時沉默還原、seed決定性、策動只扣一次、斬殺不回血。95檔1634項測試全過（新增74a27/74b27/74c14/74d34，同步test_step5/71）。核心契約未變。詳見STEP74_REPORT.md。未推送。待實機：setup_all回傳data_validation+effects_audit+needs_llm三報告核對真實卡池、重訓後沙盒分布。

## Step75
進化/超進化效果專門核對（Nai問有無確實核對）：三路審計（編譯器90組卡文探測/模擬器實跑/Gemini gemini-flash-latest實際呼叫原文GEMINI_STEP75_REVIEW.md）+官方規則查證（雙方2EP+2SEP非舊版後攻3EP、先攻T5/T7後攻T4/T6、+2/+2與+3/+3固定、耗點進化每回合合計1次、超進化連動進化時、控制者回合免傷不被能力破壞、效果進化不觸發；Gemini舊版混淆項不採納附理由）。修正模擬器：每回合進化上限（evolved_this_turn全鏈，原單回合可傾瀉2EP+2SEP）、已進化不可超進化（原疊加+5/+5）、超進化同時觸發evolve+super_evolve（原進化效果遺失）+legacy sevo_face fallback、無敵衍生判定_is_invincible（原只超進化當回合/不免破壞/感知雙方誤免）、追擊1傷綁超進化身分涵蓋能力破壞與後續回合、hp<=0/cannot_evolve防呆。修正編譯器：evo_skill_text關鍵字/旗標不再丟棄（evo_keywords/evo_*，sim進化套用）、evo非fanfare分支evolved_only閘門+本體分支取代、target_mode不被進化段污染、徒姬「全部的其他從者卡+2/+2」buff誤歸自身修正、關鍵字洩漏常駐剝除、choose_group偏移、LLM路徑分段餵本體/進化文+prompt補evolve規則、超進化狀態條件分流（自身/場上/歷史）、coverage計evo-only。96檔1651項+step19全過（新增test_step75 17項，同步26a/72b把bug寫成預期的斷言）。核心契約未變。詳見STEP75_REPORT.md。未推送。待實機：重爬重編寫入evo欄位、回放單回合一次進化/超進化連動、重訓不resume（分布已變）。

## Step76
清理屎山+回放動畫（Nai要求）：盤點確認45模組全有引用、md5零重複、無未引用公開函式；刪除歷史報告STEP42-75/GEMINI review（摘要在本檔、原文留step75目錄與git歷史）、effects_inventory生成物results.json/REPORT.md（inventory.py可重跑，.gitignore新增）、data/*.txt生成報告、__pycache__（6.5MB->3.8MB，291->202檔）；死碼刪除ladder_sandbox._unique_name、module_1_database._label_value、build_meta/module_5未用import。保留全部測試、corpus.json、meta_decks/variants、examples。回放動畫：sandbox_replay.animation_frames純函式影格（highlight行動來源/目標金框→impact血量變化紅/綠+▼/▲徽章→settle，進化/超進化紫框+✦橫幅，450ms/格），UI QSS高亮樣式+▶播放/⏸暫停自動播放（1100ms/步、結局自動停/重播、手動步進暫停），逐步檢視同步播影格；打出牌已離手只亮目標、攻擊者陣亡後位置為近似。97檔測試全過（新增test_step76 6項）。核心契約未變。詳見STEP76_REPORT.md。未推送。待實機：沙盒回放播放動畫截圖/錄影確認高亮與橫幅。

## Step77
build-meta evolved變體30張修正（Nai setup_all[4/7]失敗中斷：13套代表構築40/40，僅Clue Swordcraft/evolved_g3 deck_ids共30張）：根因evolution寫evolved變體時cht卡池缺name_ja退用中文name，build-meta只索引日文名（+快取/日文API），中文名對不到遺失張數（純漢字與日文同名者才對到剩30），且variant非40張列problems致build-meta失敗、setup_all致命停點。修正：build_name_index索引全部name_keys欄位、build-meta以name_ja+name+card_name雙語索引（既有中文名evolved檔重跑對應40納入不需刪檔，跨語言同名碰撞pick_card_id消歧標ambiguous）；evolution每行尾註#card_id、parse_variant_deck_text解析（同名再版不同id分計）、_map_deck_entries優先內嵌id對應不受語言影響（id不在卡池退卡名對應），check_meta張數與module_3文字匯入同步相容尾註；新prune_bad_variants容錯略過對應不完整變體（非40/未知id/超上限整份不寫入、log明示警告、回傳dropped_variants、重算variant profile），不中斷setup_all，代表構築壞掉仍validate致命把關。98檔測試全過（新增test_step77 11項含端到端重現30張變體不中斷）。核心契約未變。詳見STEP77_REPORT.md。未推送。待實機：重跑setup_all確認[4/7]通過續跑bench/reset/train/calibrate、回傳build-meta段輸出。

## Step78
沙盒與針對性訓練共用同一 AI（Nai要求相輔相成）：新 shared_model.py，沙盒預設 policy_mode=model 載入與訓練/live 相同 data/sv_eval_model_v2.pt，以 policy logits 合法遮罩 argmax 打局；多局 lockstep 批次推論（workers 映射併發 8/16/32/64、--sandbox-batch-size 覆寫 1-128，CUDA 整批上 GPU），整夜只載入一次、權重指紋變更自動重載。無權重/無真實 torch/載入失敗明示降級一步前瞻貪婪，不用隨機模型污染 CR；UI 策略選擇器模型（預設）/貪婪、CLI --sandbox-policy。回饋閉環：模型對局 (state,pi,value target) 每輪抽樣上限 4096 存 data/sandbox_training_buffer.npz（總上限 32768、schema 驗證、原子寫入、記憶體中途抽樣封頂），train_offline_v2 載入並以 25% 比例混入梯度 batch；沙盒每職業冠軍優先高 CR 構築（預設 14 套、去重）加入針對性訓練評估與訓練對手輪替；訓練完成 sync_sandbox_after_training 依權重指紋把沙盒 CR 向 1500 壓縮保留 50% 偏差重新定位（指紋相同不重複壓縮），之後沙盒以新權重推演。現場推演展示同步預設模型策略。reset_model_state 封存 buffer 並清 shared_model 指紋，spec hiddenimports 補 shared_model。誠實標示：pi 為模型自身分布、value 為實際勝負，buffer 主要強化 value/分布，policy 進步仍靠 MCTS 自我對局；本機無 torch 以注入 evaluator 驗證批次，GPU 速度待實機。99檔1679項 test method 全過（新增 test_step78 11項）。核心契約未變。詳見 STEP78_REPORT.md。未推送。待實機：setup_all 訓練後啟動沙盒確認共用模型 log（裝置/指紋/批次）、每輪耗時與 buffer 樣本、針對性訓練 log 沙盒對手/樣本混入與 CR 同步。
## Step79
牌效人工覆寫層（Nai：規則式 compile 會漏，核心卡逐張人工編寫）：新 effect_overrides.py + effect_overrides.json（與程式同目錄進版控），compile 時人工覆寫優先於自動/LLM 解析（process_single_card 全路徑含無卡文、batch 對已編譯/舊彈卡補套不需 --force、coverage/audit 計人工張數與核心覆蓋）。比對 card_id/name/name_ja/card_name（NFKC），mode replace 整份取代/merge 頂層覆蓋，人工簡寫自動補 branch/action 預設；每筆必填 source（卡面/查證來源），schema 逐欄驗證（未知欄位/trigger/condition/action/target/keyword/value_source 列舉錯誤 compile 明示報錯，不靜默退回自動解析掩蓋人工錯誤）。種子 3 筆皆 Nai 截圖卡面查證：好奇的探鼠、死境的弒滅者·徒姬（含日文名）、入神的實驗體。主流 13 套核心卡盤點 169 種（core_card_names/override_coverage，經卡池中日名對照），未覆寫者仍自動解析待逐張補齊——誠實標示本機無真實 cards.json/卡文，未臆測其餘核心卡牌效。spec hiddenimports 補 effect_overrides。100檔1689項 test method 全過（新增 test_step79 10項含覆寫優先/merge/寫錯報錯/補套/核心盤點/探鼠 sim 行為）。核心契約未變。詳見 STEP79_REPORT.md。未推送。待實機：重跑 compile 看人工覆寫筆數與核心覆蓋 log、回傳 effects_audit 核對；後續依 needs_llm/核心未覆寫清單逐張補人工覆寫。

## Step80
UI 打牌助手開關（Nai：記得新增打牌助手開啟按鍵，模型最終用途是 live 實戰輔助）：新 live_assistant.py（live_readiness 就緒檢查權重/卡池/主流構築必要、校準/使用中牌組警告、format_live_readiness 逐項✓/✗/△+缺失引導；LiveAssistantProcess 子程序管理 start/stop/status，popen 可注入、已運行不重複開啟、terminate 逾時 kill、自行結束顯示 exit code；live_command frozen exe 直接 --mode live）。UI 新增「7 打牌助手」分頁（開啟/停止/重新檢查就緒、狀態、就緒清單、Alt+S/Alt+H 說明）+ 頂部快捷列（狀態+開啟/停止切換按鈕，任何分頁可見）；未就緒明示缺項不開啟子程序；QTimer 輪詢狀態變化與運行時間同步頂部/分頁。版面整理：_tab_layout 各分頁統一邊距16/間距12、_section_label 區塊標題區分功能區塊（沙盒固定控制列沿用 Step66）。UI 功能盤點 UI_FEATURE_INVENTORY：diag/calibrate/牌效稽核檢視（高）、bench/match-report/check-meta/crawl-compile 一鍵（中）、環境警報/捷徑打包入口（低），皆為後端已有 CLI 但 UI 無入口或未實作，明示不假裝。spec hiddenimports 補 live_assistant。101檔1698項 test method 全過（新增 test_step80 9項，同步 43a/44/45/49c/59 分頁期望）。核心契約未變。詳見 STEP80_REPORT.md。未推送。待實機：UI 頂部/第7分頁開啟打牌助手，確認 overlay 出現、Alt+S 建議、Alt+H 記牌器、停止後 overlay 消失截圖。
## Step81
牌效逐張人工編寫流程（Nai：爬下來的卡文要用自然語言理解逐張轉成程式碼，不能直接用腳本自動生成）：新 manual_authoring.py + MANUAL_EFFECTS.md，工具刻意不解析卡文、不預填牌效，只做佇列/範本/驗證/提交。queue 依優先序排待編寫（P0主流核心+needs_llm、P1核心、P2最新6彈needs_llm、P3最新6彈有卡文、P4衍生物；已覆寫/白板/舊彈非核心排除，核心以meta_decks日文名對照、最新彈以compile latest_card_set_ids共用篩選）；template 產空白工作表 manual_work/<card_id>.json（卡文原文+空effects+checklist，已存在不覆寫）；check 驗證 reading_notes理解筆記/source/author/checklist八項全勾/schema列舉（validate_override_effects）/空effects須明示vanilla，並做卡文交叉核對警告（effects數字/關鍵字在卡文找不到依據、卡文入場曲/謝幕曲/進化時等觸發詞與關鍵字疑似漏寫、進化文無對應分支；只提示不自動修正）+describe_effects中文讀回摘要逐句對照；submit 通過才原子寫入 effect_overrides.json（保留說明欄、含reading_notes/author/日期、同卡重複拒絕）；progress 核心覆蓋（169種）與佇列剩餘、verify-all 既有覆寫全量schema+重複鍵驗證。CLI：python manual_authoring.py queue/template/check/submit/progress/verify-all 或 main.py --mode manual-effects --manual-cmd ...（打包版入口，spec hiddenimports補manual_authoring，manual_work/進.gitignore不版控，README模式表與effect_overrides.json說明同步）。102檔測試全過（新增test_step81 16項：佇列優先序/排除、範本空白不自動生成、未填check失敗、交叉警告、submit寫入/重複拒絕/未完成拒絕、CLI全流程）。核心契約未變。詳見STEP81_REPORT.md。未推送。待實機：setup_all爬蟲compile後跑queue看佇列、逐張template->check->submit->compile，核心覆蓋率逐步提升；累積一批人工覆寫後重訓不resume。
## Step82
卡文比對驗證（Nai：須比對 cards.json 與官網中/日文描述文本確認無誤才能正確描述牌效）：新 card_text_verify.py，重抓官網 cht/ja 原文（Playwright 語言 context + 定版 /web/CardList/cardList，保留未清理 <color> 標籤原文），與本機 cards.json 逐卡逐欄比對（中/日卡名、費用/攻防/進化攻防、類型/職業/卡包、衍生物/輪替、skill_text/evo_skill_text）；標籤清理驗證（本機文字須等於 clean_skill_text(官網原文)，<color> 關鍵字/【】標記/數字多重集不遺失，標籤/entity 殘留判錯、未知標籤警告、僅排版差異降警告）；中日交叉核對（卡文存在性/數字/標記數不一致警告人工複核）與語言健全性（ja 假名佔比/cht 假名佔比，locale 失效抓錯語言判錯不宣稱通過）；全量存在性（官網有本機缺=爬蟲漏抓判錯、本機有官網無警告），抽樣決定性（seed 雜湊序、可疑卡 missing_fields/field_conflicts 強制納入，抽樣不宣稱全量）；抓取不完整（分頁失敗/達頁數上限仍滿頁）全量模式判失敗不用部分資料假裝通過；--detail-sample 詳情頁第二來源抽查（parse_card_detail_html，cht 精確比對/ja 存在性）；--save-official 存 data/official_cht.json/official_ja.json 原文快照（人工編寫引用、--offline-cht/ja 離線重跑）；報告 data/card_text_verify_report.txt，CLI python card_text_verify.py 或 main.py --mode verify-cards [--verify-sample N] [--verify-detail-sample N] [--verify-save-official]，spec hiddenimports 補 card_text_verify。追加：舊牌效覆寫清除與人工結果覆蓋（manual_authoring clear-overrides 封存 effect_overrides.bak-<日期時間>.json 後清空 overrides，submit 同卡新人工結果直接覆蓋舊筆並清除重複舊筆、template 允許修訂重編，main --manual-cmd 同步；種子 3 筆未擅自清除，Nai 執行 clear-overrides 才清）；實戰辨識準確度評測（新 recognition_audit.py，標註真實對局截圖 manifest 走 live 相同 ScreenPerception 路徑量測手牌/雙方場上逐格準確率、張數判定、未辨識率、混淆對、信心別準確率、Wilson 95% CI，樣本 <20 張截圖或 <100 張卡明示統計力不足，main.py --mode recognition-audit [--audit-manifest] [--audit-min-accuracy]，報告 data/recognition_audit_report.txt，spec/README 同步）。103 檔測試全過（新增 test_step82 27 項，同步 test_step81 submit 覆蓋期望）。核心契約未變。詳見 STEP82_REPORT.md。未推送。待實機：Nai 本機跑 verify-cards --verify-save-official --verify-detail-sample 10 回傳 card_text_verify_report.txt 核對真實卡池（本機無真實 cards.json，工具以合成 fixture 驗證，未宣稱實卡已比對通過）；準備 >=20 張真實對局截圖標註 manifest 跑 recognition-audit 回傳準確度報告；牌效重做前先 clear-overrides 再逐張 submit、重跑 compile。
## Step83
訓練驗證恆50%修正+訓練加速（Nai setup_all一般訓練ep125-625驗證恆50.0%、0.163ep/s）：根因三層——(1)架構真bug：DeepSets置換不變池化後Linear(hidden,160)，157/160動作是slot索引但logits對slot置換不變，pi在slot維度原理不可學、模型分不出打哪張牌；(2)驗證量測飽和：鏡像+先後手各半+裸貪婪argmax，初期current/initial功能等價飽和成全和局/座位全勝精確鎖死50%（五連恰50%巧合機率約0.017%），舊log只印百分比無勝敗和拆分不可分辨；(3)EarlyStopper平手重置bad_count永遠不早停、最佳凍結ep125。修正：slot-aware policy head（SetEncoder.encode_items逐項embedding，出牌117手牌x目標13配對、進化/超進化逐格、攻擊30攻擊者x目標6、misc3，輸出仍160契約不變；舊權重部分載入trunk/value+policy新初始化明示須重訓不可直接live）；驗證配對同seed換座、溫度採樣tau0.7取代貪婪、局數20->40、log印勝敗和/先後手/終局回合/血量差、退化守衛（和局率>=80%或座位勝率>=90%不餵早停不更新最佳）、plateau_count停滯警告；訓練診斷loss/梯度範數/pi結束回合質量/pi熵/更新數/lr。加速：main train/overnight/targeted預設workers=-1自動平行（--workers 0單程序）、setup_all/start_train加--workers -1；樣本池組batch非速度瓶頸但25000陳舊（平均年齡約192ep）縮至8000、auto更新升至每8步1次上限16。104檔測試全過（新增test_step83 14項，同步33/37c/73/28c/41期望）。詳見STEP83_REPORT.md。未推送。待實機：重跑訓練確認平行速度、驗證拆分不再恆50%、loss遞減；退化警告截圖回傳；牌效人工編寫後仍須正確牌效重訓。

## Step84
crawl/verify 語言 context 修正（Nai verify-cards 官網回日文、本機中文，cht locale 失效；證據顯示部分卡文回日文、推估約131項非全池，根因未實機證明，推測語言 cookie/context 未建立就直接打 API）：module_1_database 新增共用語言 helper（locale/Accept-Language 對照、假名佔比判定 assess_language_texts：cht 假名>20% 判日文誤抓、ja 假名<5% 判非日文、樣本太少不誤殺；new_language_context 全域 Accept-Language header、establish_language_context 等頁面自身 CardList 回應驗證語言、錯語言重載重試、第一頁 payload 直接用作 offset=0）。crawl 攔截封包語言閘門丟棄錯語言不毒化卡池、逐頁驗證錯語言重建 context 重打本頁、語言確證錯誤中止且保留既有卡片庫不覆寫；verify fetch_official/fetch_detail_pages 同步（錯語言中止不產生誤判報告/快照、詳情頁重試後仍錯略過該張）；build-meta fetch_api_names 同步（語言確證錯誤回空不冒充目標語言卡名）。追加全插件瘦身：盤點 md5 重複0/未引用模組0/死函式0，清除 __pycache__、歷史 STEP76-83 報告、data 生成報告、空目錄，STATUS 77KB->25KB（只留 Step70 起）、corpus/draft JSON 壓縮格式，6.7MB->4.1MB、284->220 檔；.gitignore 補 data/*.npz 與備份檔型避免再累積。105 檔測試全過（新增 test_step84 10 項，fake Playwright 驗證建立/重載/重建重試/中止）。核心契約未變。詳見 STEP84_REPORT.md。未推送。待實機：更新後重跑 verify-cards --verify-save-official --verify-detail-sample 10 回傳 card_text_verify_report.txt；若仍日文誤抓回傳 log 語言 context 建立/重建/中止訊息，不要拿錯誤報告編牌效。

## Step85
逐頁重建語言（Nai 實機 Step84 後：verify-cards offset=0 頁面自身回應中文正確 41 張語言已驗證，offset=30 直接請求帶 Referer/Accept-Language、重建 context 重試 3 次仍回日文假名佔比 66.3%，比對中止）：證據顯示直接請求不帶頁面自身 XHR 的語言狀態（機制未實機證明），重建 context 再直接請求無效。module_1_database 新增 fetch_card_list_page 共用逐頁抓取：(1) 開對應 ?page=N 列表頁（card_list_page_url 保留 class/cost 篩選）攔截頁面自身 CardList 回應，驗證回應 URL offset 與目標相符（card_list_response_offset）且語言正確才採用，語言錯誤重載該頁一次；(2) 頁面自身回應 offset 不符/拿不到時退回在該語言頁面內 fetch() 同源請求；(3) 最後才 page.request 直接請求。三路皆逐頁驗語言、錯語言不採用、失敗明示各路錯誤，合法空頁回 0 張停止翻頁。crawl fetch_api_page、verify fetch_official、build-meta fetch_api_names 三處統一改走此 helper（log 標示來源 page_own/in_page_fetch/direct），刪除呼叫端各自直接請求與未用 import。106 檔測試全過（新增 test_step85 9 項 fake Playwright 重現實機情境：頁面自身中文/直接日文時直接請求不被呼叫、offset 不符退頁內 fetch、頁面自身日文重載後中文、三路皆日文 fail-closed、空頁、verify 端到端 offset=30 page_own 完整 31 張；同步 test_step84 goto 備頁與接線期望）。核心契約未變。詳見 STEP85_REPORT.md。未推送。待實機：更新後重跑 verify-cards --verify-save-official --verify-detail-sample 10，確認每頁 log 來源 page_own 且語言已驗證、回傳 card_text_verify_report.txt；若來源退到 in_page_fetch/direct 或仍失敗，回傳完整 log 不要拿錯誤報告編牌效。

## Step86
人工編寫牌效（官網原文到手）：Nai 回傳 official_cht.json/official_ja.json（verify-cards 錯誤0、警告1174），主流13套169個牌組卡名對照日文原文得162種不重複card_id，逐張自然語言理解人工編寫（分6批、禁止腳本生成、未看自動解析），每筆含reading_notes/source，寫入effect_overrides.json共162筆360分支，取代原種子3筆（探鼠/徒姬/實驗體依官網重編、保留·/‧別名）。衍生物身材以官網同名卡補69處。誠實標示：101/162含schema無法表達段落（紋章獲得、分配傷害、trait/名稱過濾、剛召喚/生成卡target、手牌中觸發、倒數、融合/策動時觸發、上回合攻擊歷史、X變量來源等），以partial/unsupported抑制不寫成無條件並標needs_llm，待schema/sim擴充後逐張補完；其餘61種完全表達。107檔測試全過（新增test_step86 4項）。核心契約未變。詳見STEP86_REPORT.md。未推送。待實機：compile確認人工覆寫162筆套用、effects_audit核心覆蓋；之後正確牌效重訓不resume。

## Step87
擴充schema/sim補完101種partial（+武皇三重攻擊/光紋共102種逐張人工補，禁止腳本生成）：schema新增trigger（手牌中魔力增幅/土之秘術/護符策動/證據策動/回合結束、融合時、被捨棄、交戰、友軍進化、爆能使用、護符/證據策動、融合/護符融合、卡片消失、主戰者回復、友軍攻擊、攻防增加）、action（gain_emblem含紋章分支定義/倒數、remove_emblems、banish_amulet、adjust_countdown、distribute_damage分配總量貪婪最優、swap_atk_hp、add_to_deck、buff_hand_follower、gain_keyword_hand、copy_opp_deck_to_hand、gain_combo、halve_opp_max_hp、banish_deck_cards、destroy_same_name_opp、set_leader_max_hp、buff_deck_followers、gain_graveyard）、target（entered_follower/just_summoned/just_added_hand/chosen_other_*/highest_atk_opp/all_opp_followers_and_leader）、filter（名稱/特徵trait/關鍵字/進化狀態/排除自身/排除特徵/融合）、branch欄位（unevolved_only/once_per_turn/sequence_index依序/event_filter_*）、頂層（countdown/attack_count/ignore_ward/fusion_target/light_rune）、value_source/metric（spellboost_count/self_atk/self_cost/artifact_kinds_entered/prev_turn_attacked_leader/evidence_acted_this_turn等）。sim實作對應執行：紋章登記/倒數到期謝幕曲、護符倒數調整、分配傷害先擊殺、手牌實例減費/攻防互換、融合打出自動消耗素材、策動事件、歷史攻擊主戰者、創造物種類、依序/每回合一次、三重攻擊+無視守護、神域物證護符衍生物召喚。紋章內容不在官網卡文，21種紋章+2信仰能力查證GameWith/Game8/shadowverse.gg/ccgmaster交叉核對寫入emblem_branches（同名紋章重複獲得疊加與否來源未明文，待實機確認）。附帶修正WB type映射：官網983張實證1從者/2護符/3倒數護符/4法術（舊映射2法術且缺4，全部法術變unknown、護符誤作法術），module_1_database/data_validation/test_step5同步。162種核心覆寫現無partial/unsupported/needs_llm。108檔測試全過（新增test_step87 10項）。核心契約未變。詳見STEP87_REPORT.md。未推送。待實機：重跑crawl+compile（type修正後卡池類型改變）確認人工覆寫162筆、之後正確牌效從零重訓不resume。

## Step118
CR分差+沙盒重設+模型選擇（Nai要求，瘦身單人）：CR基礎±15，分差每40分調整1分封頂10（低分贏最多+25、高分贏最少+5、輸方反向同額零和，和局0），再套Step70分段壓縮與2400上限，cr_scale_version=4不遷移既有分數（+500遷移僅v<3）。沙盒新增「重設所有AI的牌並清空變體」按鈕（確認對話框）：先時間命名備份模型至data/model_backups/sv_eval_model_v2_YYYYMMDD_HHMMSS.pt（不覆寫，失敗中止），staging搬移刪沙盒狀態/全部variants牌表/meta variants條目/回放/buffer，失敗還原不半清；保留主流構築、匯入牌組、訓練牌組、現役與備份模型。regenerate_variants_from_meta重啟依代表主流交叉/突變重生變體（忽略殘留variants，rotation_only fail-closed同名最新版）。打牌助手分頁新增模型參數下拉（現役+時間備份+舊.bak，無則明示尚無），選定經live_assistant --weights 傳main/TacticalBrainV2。新增model_registry.py、test_step118 12項（待本機驗證，同步test_step58舊Elo斷言），py_compile全過。核心契約未變。未推送。setup_all重訓仍PAUSED。

## Step119
回放自動播放倍速+額外彈窗（Nai要求原版太小，瘦身單人）：倍速0.5/1/1.5/2/4x（sandbox_replay REPLAY_SPEEDS/normalize_replay_speed/autoplay_interval_ms/scaled_animation_ms，1x每步1100ms、動畫影格同步縮放，內嵌與彈窗下拉互相同步，播放中改速下一個間隔生效）。沙盒回放列新增「彈窗大視窗」按鈕，開啟獨立ReplayPlayerDialog（QDialog，1280x860、最小960x640，放大戰場/手牌/訊息字體），含播放/暫停/上一步/下一步/倍速/進度滑桿拖曳跳步（缺席退進度條）/步數標籤/關閉；共用replay_board_view+animation_frames與主面板戰場繪製（layout參數，不複製版面），關閉停timer並同步步數/倍速回主面板。無回放/QDialog缺席明示不假開。新增test_step119 8項（待本機驗證），py_compile全過。核心契約未變。未推送。setup_all重訓仍PAUSED。

## Step120
回放彈窗可調大小（Nai:不用那麼大）：預設960x640、最小640x480、size grip拖拉縮放、QSettings記住上次尺寸、戰場進QScrollArea隨視窗縮放不溢出、按鈕改名彈窗播放。新增test_step120 5項、同步test_step119尺寸斷言。待本機驗證。未推送。

## Step121
刪除舊模型參數（Nai要求）：打牌助手模型下拉旁「刪除舊模型」按鈕，僅刪data/model_backups/時間命名備份（sv_eval_model_v2_YYYYMMDD_HHMMSS[_n].pt），現役/助手運行中選定/路徑穿越/錯誤檔名一律拒絕，確認對話框顯示檔名大小時間，刪後刷新下拉，失敗明示。model_registry新增is_deletable_backup/describe_model_file/delete_model_backup。新增test_step121 7項待本機驗證，py_compile全過。未推送。

## Step122
沙盒重設按鈕常駐可見（Nai截圖看不到）：「重設AI牌組+清變體」由排行榜下方捲動區移到沙盒控制列（啟動/先跑一輪/停止/重設參數同排），加tooltip；確認對話框明示保留模型備份/高分主流/匯入牌組、刪除AI牌組與全部變體、重啟依主流重生僅輪替卡；接線仍呼叫ladder_sandbox.reset_all_agent_decks。新增test_step122 3項、同步test_step118按鈕文字，py_compile全過，待本機驗證。未推送。

## Step123
重設AI牌組+清變體失效修正（Nai實機：按後跑一輪CR/輪數/變體28份全沒變）：根因model_registry.backup_current_model與ladder_sandbox.reset_all_agent_decks的time.strftime(fmt, time.localtime(now) if now else None)在now=None（實機路徑）傳None給strftime必炸TypeError，備份失敗中止、什麼都沒刪；舊測試傳固定now未抓到且從未實跑。修為time.localtime(now)（None合法）；重設寫入歸零狀態（第0輪/累計0/淘汰0/名單空保留每職業名額，下次啟動依主流重生CR全1500）並自驗殘留，失敗還原不假成功；UI重設後清快取並refresh_summary更新頂部變體計數。實跑test_step123 3項+118 12項+121 7項+122 3項全過（118兩舊斷言同步）。待實機：更新後按重設應見歸零訊息、變體0份，再跑一輪第1輪。

## Step124
護符主教新增第14套主流（Nai問主流是否缺護符資料）：查證既有13套牌表本身含護符（8套共34張，對official_ja統計type2/3），管線未排除（type映射2/3=amulet、build_meta deck_ids、變體池deck_pool_ids、sim護符佔格/倒數/策動皆正常），缺的是護符主教構築。新增Amulet Havencraft（GameWith監獄ビショップ https://gamewith.jp/shadowverse-wb/580404 ，頁面更新2026-12-08、2026-12-13蒐集，40張：從者16/法術2/護符22=type2護符13+type3倒數9，逐張對官網核名全輪替合法）：meta_decks/14_amulet_havencraft.txt+draft class6（prior兔子0.6/護符0.4估計分拆，合計1.0），build-meta/沙盒代表名單自動納入。16種卡13種已有人工覆寫，缺3種（海蝕三叉戟/崇奉的怯懦者/神紋猶拉緹奧）依官網中日原文逐張人工補寫，覆寫395->398筆、核心卡名169->183。實跑test_step124 6項+同步12/16/19/35b/38/43a/86/87/102_b/103_a1/103_b/103_d/123全過。待實機：build-meta確認14套40/40、沙盒主教名單含護符主教代表。

## Step125
匯入牌組進沙盒（Nai問）：沙盒名單建立/重生/填補納入 data/decks 已匯入與使用中牌組，origin=使用者匯入，使用中（最新存檔）優先、每職業名額內至少保留使用中；40張/輪替合法/指紋去重檢查，不合格警告跳過；重設清變體保留匯入牌組且重跑仍進名單；淘汰後可回名單、縮減名額優先保留。UI沙盒說明註明。實跑 test_step125 5項OK，116/118/122/123/124 OK（59/64既有環境錯誤與step124相同）。待實機：更新後重設+跑一輪，排行榜見匯入牌組（來源使用者匯入）。

## Step126
沙盒排行榜來源配色（匯入金底粗體★/主流藍/變體紫/生成填補綠+圖例，冠軍區★標記）與主流勾選訓練（14套核取+全選/全不選，至少1套，data/sandbox_selected_meta.json持久化；名單建立/重生/填補只用勾選主流，匯入不受影響，取消勾選agent重生移除）。實跑test_step126 3項+125/124 OK。未推送，待實機點驗。

## Step127
模型自訂命名+沙盒選訓練模型（Nai要求）：助手頁備份名稱欄+備份模型按鈕，自訂名檔名為名稱_YYYYMMDD_HHMMSS.pt（時間後綴防覆寫、同秒加序號），空名自動時間命名，路徑/非法字元拒絕，刪除功能相容自訂命名備份。沙盒分頁訓練模型下拉（現役+備份，data/sandbox_selected_model.json持久化，運行中不可切換/下拉鎖定）；run_sandbox/run_round以選定權重推演、回饋樣本metadata帶weights_path，針對性回饋訓練與train_offline_v2新增weights_path參數使更新寫回選定檔（checkpoint/.prev/評估同步）；選中備份檔訓練前自動備份一份「原名_訓練前_時間.pt」防覆蓋，備份失敗中止。實跑test_step127 3項+118/121/125/126 OK。待實機：自訂命名備份、沙盒選備份模型跑一輪確認log訓練模型路徑與訓練前備份產生。

## Step128
沙盒頁刪除模型參數（Nai要求）：訓練模型下拉旁新增「刪除模型」按鈕，只能刪 data/model_backups/ 備份（含自訂命名），現役/沙盒運行中/助手運行中選定模型不可刪（按鈕啟用狀態同步），確認對話框顯示檔名/大小/時間，刪後沙盒與助手兩處下拉同步刷新，刪的是沙盒選定模型則選定改回現役；助手頁刪除同步保護沙盒運行中選定並刷新沙盒下拉。實跑 test_step128 3項 OK，回歸 test_step121/127 OK。核心契約未變。詳見 STEP128_REPORT.md。未推送。待實機：沙盒選備份按刪除模型確認消失且選定回現役。

## Step129
沙盒主流選擇改下拉選單（Nai截圖一排核取方塊太擠）：單一 QToolButton 顯示「已選 X/14 套 ▾」，點開 QMenu 核取清單（QWidgetAction+QCheckBox，勾選不關選單），含全選/全不選，至少1套與 data/sandbox_selected_meta.json 持久化不變，移除一排核取方塊。實跑 test_step129 2項、test_step126 3項 OK。未推送。待實機點開下拉勾選確認。

## Step130
主流下拉中文名（META_NAME_ZH 14套，slug不變）；沙盒訓練模型列加備份名稱欄+備份模型按鈕自訂命名備份選定模型；匯入牌組獨立區塊+獨立下拉勾選（data/sandbox_selected_user_decks.json，無設定全選、空清單全不選），ensure_roster/regenerate只納入勾選匯入。針對性訓練未動。實跑test_step130 3項+125/126/127/129回歸OK。未推送。

## Step131
匯入牌組排名區塊（名次/CR/段位/勝率/勝敗和/局數，金色）+匯入必進沙盒約束：同指紋變體/主流佔位轉匯入身分保留戰績、滿員擠掉最低CR變體、淘汰保護匯入。test_step131 4項實跑OK，回歸125/126/130 OK。待實機確認金色排名列。

## Step132
和局/拖時間懲罰：模擬回合上限25→40，超限依血量裁定（高者勝、同血和）；訓練獎勵和局雙方各-0.3（非零和防拖和，仍高於敗局低於勝局不翻轉），回合效率權重0.05→0.10以20回合遞減（越早贏越多、和局拖越久額外扣至-0.05）；沙盒CR和局雙方各扣5（套分段壓縮）。實跑test_step132 4項+test_step55 19項+test_step118 12項OK。未推送。

## Step133
被動策略根因：沙盒只存回饋樣本不更新權重（跑7小時參數不變）+結束回合logit偏置/機率分散argmax空過+pi自我蒸餾強化空過。修：沙盒每輪train_on_sandbox_buffer梯度更新20步log指紋/loss/參數變化；有可打/可攻遮罩結束回合、pi結束質量封頂0.05；進攻shaping血0.15場0.10、空過扣0.05；護符與從者共用5格回放同列。實跑test133 5項OK（偏置模型第5回合打10張分勝負）。Gemini flash諮詢採納懶惰均衡/機率分散分析（pro額度429）。待實機更新後重訓看log參數更新與回放節奏。

## Step134
採納Gemini hydrogen建議（已驗證）：沙盒訓練lr 1e-3→3e-4（AdamW+梯度裁切1.0沿用）、buffer新樣本累積達512才訓練（cumulative_added追蹤，截斷不誤判）、replay ratio=1.0（steps≈新樣本/128封頂64）；空過遮罩/pi封頂熱身退火（訓練步數<=2000全額、10000解除，pi封頂0.05→0.50，空過懲罰0.05保留，步數持久化data/sandbox_train_state.json）；shaping權重衰減（血差/場面5萬步降至20%，potential_shaping F=γΦ'-Φ）；log監控entropy/費用利用率/平均結束回合/有牌空過率/guard/訓練步數（對規則AI勝率無現成對照局明示不捏造）。實跑test_step134 4項OK（累積10/512未訓練、shaping 0.175→0.035），回歸55/132/133 OK。未推送。

## Step135
Gemini hydrogen三次諮詢（架構/獎勵課程/驗證停止）採納實作：沙盒訓練loss改AWR階段一（advantage標準化權重clip exp(A/0.5)<=20、action=argmax pi、entropy0.015→0.005、Huber value，log印AWR-ESS/valueEV，NaN中止不寫權重）取代pi自我蒸餾；探索採樣課程率P1 0.15/P2 0.10/P3 0.05 T=0.5（guard遮罩不空過、回放局貪婪）；PFSP權重（匯入保底15%/主流35%/餘50%高CR低勝率）用於訓練樣本保留加權抽樣不動CR賽程；空過懲罰0.02且僅T>=4滿PP、shaping衰減至10%、和局-0.3維持、效率0.10維持（Nai提速要求）；training_health警戒門檻log、validation_match_plan固定140局計畫。延後：GAE/buffer新欄位、自動回滾刪checkpoint、驗證集自動執行（理由見STEP135_REPORT）。實跑test_step135 5項OK，回歸55/132/133/134/78 OK（59四錯誤同基準）。未推送，待實機看AWR-ESS/EV與警戒log。

## Step136
亡者召還/證據/召喚真理修正（Nai 截圖指正）：(1) 亡者召還改用已被破壞從者專用池 destroyed_followers（戰鬥/效果破壞/葬送入池，捨棄/融合/燒牌/放逐不入），取原始費用<=N 最高費用層隨機召喚同名複本，不移除被破壞紀錄、不扣墓地，無合格者不發動（移除 N/N 通用「亡者召還」佔位）。(2) 證據改為場上證據護符實體攜帶數：開局/回合不再累積（evidence_count 開局 [0,0]），新證據護符進場使舊者消失並合計（滿場騰格可打出），策動抽1消耗1、歸零破壞（非消失），gain_evidence 無護符不產生幽靈證據，banish_amulet 依 filter 精確消失；新增 banished trigger，理想鄉‧尼坎赫亞消失回復改 banished（移除該筆[近似]），洛克塔的審問/極惡犯的羈押筆記同步；感知層廢止回合基線，證據只依觀測進場/消耗/消失/明確觀測推估。(3) 召喚真理修正為 2 費法術召喚泥塵巨像 2/2（token 表補泥塵巨像 1費2/2、生成卡身分、反應失控補 filter spell/2；舊版誤生成 1 費 1/1 從者），神域的物證生成卡補 1 費證據護符身分（tribes 21+策動分支）。實跑：新增 test_step136 19項 OK；回歸 step70/72b/87/102_c/103_a2（91項含136）OK，step21/22/23/25a/26d/28c/30/72a/72c 及證據相關 25 檔 OK（step3 reward_shaping、step62、step49c 失敗與 HEAD 基準相同，非本次引入）。核心契約未變。舊權重受舊規則污染結論不變，setup_all 重訓仍 PAUSED；待實機更新後看回放不再出現亡者召還佔位/召喚真理1/1/無護符證據累積。

## Step137
土之印護符實體化（Nai 指示自行找官方/FB/YouTube 效果發動影片核對同類機制；官方土之印說明與證據同型）：舊版 earth_sigils 純計數、不佔格、destroy_amulet 可扣除。修：土之印護符進場佔一格、數量1、舊土之印護符消失合計（滿場騰格可打出）；土之印+N 無護符時召喚大地之魔片使其數量為N（滿場不產生幽靈計數）；土之秘術消耗歸零破壞進墓地；土之印護符不能被能力破壞、不能被對手能力指定放逐；my_amulet_count 改計護符實體張數（非攜帶數合計）；感知 MAX_EARTH_SIGILS 5→99。實跑 test_step137 7項+test_step136 19項 OK；回歸 step25b/28c/72a/102_c OK（step26d/step1 本環境 rapidocr stub import 錯誤、step111_e turn_cap 失敗與 HEAD 基準相同；[近似] 計數期望值同步 Step136 後 68）。核心契約未變，setup_all 仍 PAUSED。

## Step138
回放開局換牌明細（Nai 指正回放看不到抽4張留換）：模擬器本身 Step71 已有開局留換（雙方各抽4張、依 mulligan 策略保留/換掉、替代牌抽後才洗回、先攻再抽回合牌至5張），但 env 只記換掉張數、回放 initial 快照在留換後才拍，故回放看不到過程。修：env 新增 mulligan_detail（雙方原起手/保留/換掉/換入卡名，clone 同步），sandbox_replay 快照帶明細，開局頁文字與版面 action/delta 顯示「開局換牌（雙方各抽 4 張留換）」及雙方保留/換掉/換入；舊回放無明細明示「尚無換牌明細（舊回放）」。實跑 test_step138 3項+137/136 共29項 OK，回歸 step71/112_a/114_d/119/76/78 共112項 OK。核心契約未變。

## Step139
證據相關卡逐卡稽核（Nai 追問）：先前 Step136 只改語意受影響的覆寫筆，未逐張全確認。本步列出 effect_overrides 含「證據/物證」的 110xxxxx 共35張，逐卡以種子證據3執行全部 trigger 驗不變量（每方證據護符實體<=1、計數與攜帶數同步、無實體計數0），35張全過。稽核另修2處：(1) 召喚複本無 effects_v2——token_stats 補純真的報童（謝幕曲召喚神域的物證）、好奇的探鼠（進場條件+2/+1）、心契的犬伴身材/疾馳（入場曲召喚不觸發，不帶 fanfare）；(2) my_board_original_cost_N_count 只掃從者，官方「戰場上的卡片」含護符，1費證據護符須計入（優雅的照護者/探鼠條件），exact 與 ge 兩 metric 皆補護符實體。實跑 test_step139 3項（含35卡 subTest）+138/137/136 共32項 OK，回歸 step102_c/72a/71/25b/28c/87 共104項 OK。已知仍近似：獸言偵探召喚犬伴/探鼠、安穩/淘氣/諾萊芬召喚報童的非證據段（進化/條件增益）維持原[近似]標記，未宣稱全卡面無近似。

## Step140
[近似] 批次修復（Nai 指示繼續修）：(1) 新增 all_other_board_original_cost_N_count（全場含敵方/護符），妙筆精怪改用；(2) 新增 my_hand_neutral_count，無我的看守 X 改中立手牌數；(3) deck_no_duplicates metric 早已存在但覆寫未用，補寫淬鍊保鑣（無重複指定4傷+回4）、鑄鐵親信（無重複疾馳）、白燐斂（無重複全體破壞、互斥分支）、屈辱的流放（無重複抽2，指定捨棄仍近似）。[近似] 68→63。實跑 test_step140 3項 OK；step111_e turn_cap 失敗為 HEAD 既有。

## Step141
手牌觸發擴充：新增 hand_ally_evolved / hand_ally_super_evolved / hand_card_played（進化/超進化動作、效果自動進化、自己使用卡片後分派；剛使用的卡已離手不自我觸發），compile schema 同步。覆寫補寫奔躍工兵（超進化時消費變1）、深淵研究家‧薇茜（超進化時消費-3）、香風的轉變‧希硯（使用卡片時消費-1）。[近似] 63→60。實跑 test_step141 2項 OK。

## Step142
魔力增幅稽核（Nai 追問）：覆寫層增幅相關17張、hand_spellboost/門檻分支6筆逐項核對；機制實跑（打出法術→門檻卡計數+減費、觸發卡 cost_reduce、抽到的卡不吃增幅）正確。修2 bug：(1) 全手牌無差別累積 spellboost_count，改只作用擁有增幅機制/觸發的手牌；(2) _reset_cost_mods 未清 spellboost_count，回手/洗回重抽誤帶門檻與減費，補清除。界線：完整卡池 cards.json 不在 repo，編譯路徑的增幅卡無法在此逐張實跑，未宣稱全卡確認。實跑 test_step142+103_a2+87+28c 共44項 OK。

## Step143
回放留換展示做完整（Nai 指示）：mulligan_detail 明細改帶費用（「2費·卡名」）；_mulligan_lines 分列雙方（先攻/後攻）起手4張、✓保留、✗換掉＋換入；replay_board_view 新增 mulligan_rows 結構化列，control_panel 開局頁逐列展示（boardMulligan），舊回放仍明示尚無明細。實跑 test_step138 4項 OK、control_panel py_compile OK（UI 實機待 Nai 本機確認）。

## Step144/145
機制批次稽核：(144) 死靈術消耗墓地影子計數但不刪墓地卡身分（舊版刪最舊身分，亡招/複製參照錯誤）；葬送補謝幕曲觸發（召喚後破壞）。連擊含本卡經查證正確不改。(145) 新增 drawn_this_turn 狀態/metric 與 avarice（貪婪：本回合抽2+）條件，compile schema 同步。實跑 test_step144/145 OK。

## Step146
信仰隨機分配修正：天晶的深淵 faith_random_split 由 stars-and-bars 組合均勻改官方 Q&A 每點獨立均勻分配至三項。

## Step147
融合機制稽核：融合素材不成為影子（官方影子規則：放逐/變身/融合不計墓地），兩條融合路徑（fuse action、出牌自動融合）移除 graveyard+1，身分保留供參照。

## Step148
檢索關鍵字過濾修正：_card_filter_ok 此前忽略 filter_keyword，tutor 檢索「擁有【必殺】的復仇者從者」會抓到無必殺卡（屈辱的流放/束刃的罪人‧卡托司瑞德 2 筆覆寫註記已同步）。修：手牌/牌堆卡 filter 檢查本體常駐關鍵字（card.keywords+effects_v2.keywords，與 Follower 初始化一致），進化專屬 evo_keywords 不計（牌堆中未進化），last_words 沿用謝幕曲分支判定。實跑 test_step148 3項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step149
進化/超進化解禁 metric＋具名倒數護符召喚鏈稽核：新增 evolve_unlocked（先攻T5/後攻T4）/super_evolve_unlocked（先攻T7/後攻T6）metric（sim _metric＋compile ValueSource），沖田總司入場曲由 turn>=6 近似（先攻T6提早一回合誤觸進化）改 super_evolve_unlocked>=1。稽核發現戰慄的海賊旗（倒數7/法術減倒數/謝幕曲2傷）與新約黑/白之章（倒數1謝幕曲互召鏈）早已由 Step111 AMULET_SUMMON_MAP 建模但覆寫筆記未同步，實跑驗證召喚/法術 tick/歸零破壞/逆行 -5 調整/黑白鏈後清除 7 筆過時 [近似]；另補黑/白之章官方 3 費（原召喚預設 1 費誤計原始消費條件，AMULET_SUMMON_MAP 新增 cost 欄）。[近似] 60→52。實跑 test_step149 6項 OK，回歸 step148/144/142/141/140/139/137/136/87/75 共75項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step150
手牌增益指定張數修正＋過時 [近似] 清除：buff_hand_follower 此前忽略 target_count，運載翼龍進化時「指定手牌 1 張從者 +2/+2」變全手牌從者一併增益；改 target_count>0 時只增益 N 張（啟發式選攻血合計最高、次高印刷費用，同 buff_hand_follower_single），無 target_count 維持全體。實跑驗證 Step111E 已補 token_stats 的腐臭的殭屍（3費2/2）/無心虐殺者‧菲亞（2費1/1必殺）召喚複本費用正確、Step137 後 my_amulet_count 計護符實體張數（月影指環條件正確），清除 4 筆過時 [近似]（52→48），同步 test_step111_e 計數期望（原 60 已過時）。實跑 test_step150 7項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step151
嫣花獻禮手牌進化減費補寫＋過時 [近似] 清除 10 筆（48→38）：10612310 嫣花獻禮（5費法術，於手牌中自己從者進化時消費-1、抽2）此前缺手牌進化觸發只寫抽2，Step141 已有 hand_ally_evolved，本步補分支（官方原文大輪への献上核對）。實跑驗證後清除過時標記：召喚複本 token effects（純真的報童謝幕曲召喚物證/好奇的探鼠進場條件+2/+1/擊針看守謝幕曲回復2，Step139/111E token_stats 已補，涉及淘氣/安穩/諾萊芬/鳥獸的陳述/心契的犬伴/彈哭的轉變 6 筆；獸言偵探探鼠段同步，犬伴進化效果仍近似保留）、my_board_original_cost_ge6_count 計護符實體（Step139，刻骨之約/艾路拉戴 2 筆）、信仰隨機分配每點獨立均勻（Step146，天晶的深淵 1 筆）。實跑 test_step151 5項 OK，回歸 step150/141/139/149/148/87 共36項 OK（step111_e turn_cap 失敗為既有，approx 計數同步 38）。核心契約未變，setup_all 仍 PAUSED。未知：超進化是否觸發「進化したとき」監視型效果（ally_evolved/hand_ally_evolved 目前超進化不分派）證據不足未改，待實機/官方 Q&A 確認。

## Step152
手牌中「自己從者進場時」觸發落地：新增 trigger hand_ally_entered，_fire_entered_triggers 末分派手牌分支（進場者卡資料作 context，event_filter_name/cost_min 過濾；打出/召喚/拉牌/復活/複製統一進場登記皆觸發，敵方進場不觸發）；cost_reduce_self 支援 duration=until_end_of_turn 走 temp 軌到期。補寫 10634120 古老天晶‧卡邇基登斯拉（手牌中天晶的魔手進場消費-1 永久累積）與 10673310 惡劣的天斧（手牌中原始消費5以上從者進場消費-1 至回合結束），解除 2 筆 [近似]（38→36，同步 step111_e/150/151 計數）。實跑 test_step152 4項 OK（名稱/費用過濾、敵方不觸發、召喚路徑、temp 到期），回歸 step151/150/149/148/141/140/139/87/86 共47項 OK（step111_e turn_cap 失敗為既有）。核心契約未變，setup_all 仍 PAUSED。

## Step153
just_summoned_all 跨分支召喚授予＋過時 [近似] 清除 3 筆（36→33）：陶醉的研究者爆能強化8「召喚的實驗體獲得守護」此前 gain_keyword target=just_summoned 只命中爆能段額外召喚的第3張，基礎段2張未獲得守護。新增 target just_summoned_all＝本次 execute_compiled_branches 結算內全部進場者（_record_follower_entered 登記、巢狀結算 save/restore 不互染、clone 清空），compile TargetType 同步；just_summoned 維持最近一次召喚批次（劍王逐段 bane/drain 不互染，合成測試驗證）。實跑驗證後清除過時標記：佇天《倒吊人》‧羅弗拉德 just_added_hand 跨 evolve→super_evolve 保留（6張複製卡各-1）、優雅的照護者 my_board_original_cost_1_count 自 Step139 計護符實體。實跑 test_step153 6項 OK，回歸 step152/151/150/149/148/141/139/87/86 共50項 OK（step99_b/91/72b/70/111_e 共7項失敗與 HEAD 基準相同，非本次引入；本環境無 pydantic，verify-all schema 驗證無法跑，TargetType 列舉已同步）。核心契約未變，setup_all 仍 PAUSED。

## Step154
傷害上限機制＋倒數隨機單體：新增 effects_v2.damage_cap_threshold/damage_cap_value 常駐欄位（compile schema＋覆寫 validator 白名單同步），Follower.damage_cap 於 sim _damage_follower 統一攔截（巨化熊 10711110 受到4點以上轉變為3點、每次皆然、戰鬥/能力傷害皆然；障壁先歸零、免傷/無敵先攔截、沉默清除、暫時沉默到期還原 tuple、clone 跟隨）；token_stats 補巨化熊複本（6/6 突進/守護/傷害上限，費用未知 cost=None 不臆測，此前召喚複本無關鍵字）。adjust_countdown 明文 target_count＝隨機指定 N 張護符（裁神的弒滅者‧羅德歐進化隨機1張月影指環倒數+1，此前全部同名一併+1；無 target_count 維持全部，既有覆寫行為不變，紋章不入隨機池）。解除 2 筆 [近似]（33→31，同步 step111_e/150/151/153 計數）。實跑 test_step154 7項 OK，回歸 step153/152/151/150/149/148/141/140/139/137/136/87/86 共86項 OK（step111_e turn_cap 失敗為既有）。核心契約未變，setup_all 仍 PAUSED。

## Step155
指定「卡片」（含護符）目標三筆＋無目標整套不發動：(1) 渴命的破壞者 10653110 入場曲加 condition threshold my_other_board>=1（boards 只含從者、排除自身），無其他己方從者可指定時整套不發動（此前仍進化＋召喚蝙蝠）。(2) 古老天書‧莉安托絲 10664120 消滅3張其他卡片由 chosen_any_follower 改 chosen_any_card（target_mode any_card），sim _resolve_targets 多指定補足改跨雙方（_fill_count：敵方價值遞減、我方最弱優先、不重複；啟發式無索引路徑亦補足名額，此前只回傳1張）。(3) 奏絕的獨唱 90074310 指定自己戰場卡片由 chosen_my_follower 改 chosen_my_card（target_mode my_card），明確合併實體索引可破壞自己護符、隨機4傷照常（Q&A）。解除 3 筆 [近似]（31→28，同步 step111_e/150/151/153/154 計數）。實跑 test_step155 5項 OK，回歸 step136/137/139/140/141/142/144 共40項 OK、step148-154/102_c/87/86 共52項 OK（step70 destroy_amulet_and_audit 1項失敗與 HEAD 基準相同，非本次引入）。核心契約未變，setup_all 仍 PAUSED。

## Step156
同一隨機目標＋離場消失＋召喚複本 token effects：(1) 新增 action 欄位 same_target_as_previous（compile schema＋validator 白名單同步），同分支後續 action 沿用前一隨機選取目標（仍在場者），長居守墓人 11052110「隨機死者從者+2/+2與突進」改同一張（此前兩次獨立抽選可能落在不同從者）。(2) 新增頂層 vanish_on_leave（schema＋validator 同步，Follower 旗標、沉默清除/暫時沉默還原、clone 跟隨）：怨靈 90051130 被破壞/返回手牌改為消失（不進墓地、不入亡者召還池、不觸發謝幕曲與 ally_follower_destroyed，改發雙方消失觸發）；token_stats 怨靈補 effects_v2（vanish_on_leave＋回合結束消失），被召喚複本亦然。(3) token_stats 補複本 effects：魅力飛怪（謝幕曲土之印+2、超進化土之秘術2再召喚）、迷人的傑作（謝幕曲土之秘術2打臉3、超進化再召喚）、解析的創造物（self_entered 抽1）、心契的犬伴（進化條件召喚探鼠）；費用未知者 cost=None 不臆測，召喚不觸發入場曲故不帶 fanfare。解除 7 筆 [近似]（28→21，同步 step111_e/150/151/153/154/155 計數）。實跑 test_step156 7項 OK（同目標 20 seed、怨靈破壞/回手/沉默/token、複本謝幕曲/進場/進化）；回歸 step136-155 共82項 OK；全量 discover 2645項 11 fail/6 error 與 HEAD 基準逐項相同（step3/49a/54/62/70/72b/91/99_b/111_e/112_b 既有），非本次引入。核心契約未變，setup_all 仍 PAUSED。未知：變身離場是否觸發 vanish_on_leave 未查證，未改 transform 路徑；無果的證詞/束刃的罪人紋章定義網路查無，未臆測。

## Step157
攻防比較 metric＋召喚複本 token effects：新增 self_atk_minus_hp（sim _metric＋compile ValueSource），表裏偵探‧諾萊芬 11024110 入場曲改攻<防（<0）複製體必殺/自身吸血、攻>防（>0）複製體守護/自身疾馳、攻=防皆不觸發，取代 self_atk<7/>=7 近似（多次攻防互換後誤判、攻=防高攻誤觸）。token_stats 補天命子彈‧峇妮＆峇儂複本（4/4突進、進化加亡命者的槍擊，費用未知 cost=None，召喚不觸發入場曲故不帶 fanfare）與狂樂的襲擊者複本（1/2疾馳、攻擊時上回合曾打臉則+1/+0，cost=None）。[近似] 21→18。test_step157 6項 OK；全量 2651 項失敗17（11 FAIL+6 ERROR）與 Step156 基準相同、皆非本批觸及範圍。核心契約未變。蛻變的波流 10853310 超進化解禁段原文查無，未臆測。

## Step158
蛻變的波流 10853310 超進化解禁抽牌減費：查證日文原文「超進化可能ターンならそれらのコスト-1」，それら指抽到的2張（舊筆記誤讀為返回牌堆者減費且條件未寫）。sim draw 動作（自己抽牌）登記 _last_added_hand（對手/雙方抽牌不登記），覆寫加第二 fanfare 分支 condition super_evolve_unlocked>=1（先攻T7/後攻T6）+ cost_reduce_hand target=just_added_hand 只減剛抽到的2張；cost_reduce_hand just_added 比對改身分（dict 相等誤傷同名同費既有手牌）。[近似] 維持18（返回指定仍費用最高啟發式）。test_step158 6項 OK（先攻T6/T7、後攻T5/T6、身分比對、敵抽不登記）；全量 discover 失敗17（11 FAIL+6 ERROR）與 Step157 基準相同。核心契約未變，setup_all 仍 PAUSED。

## Step159
謳歌青春三張皆進化＋天書的深淵自複製＋未知護符破壞分派：(1) 謳歌青春 10752310 日文「それらは進化する」三張皆進化，舊覆寫 evolve target=just_summoned 只指最後召喚批次、實跑僅骷髏士兵進化，改 just_summoned_all。(2) 天書的深淵 90064320 生成複本舊版 branches=[] 無效果；add_to_hand/add_to_deck token_name 與執行卡同名時複製本體 effects_v2/target_mode/類型，複本打出可再破壞＋再生成。(3) 翼天的轉變 10964120 進化破壞全部自己護符：無身分護符（amulet_count 超出實體數）舊版不被破壞、不分派 ally_amulet_destroyed，改逐張破壞進墓地計數並依序分派（土之印免疫能力破壞不變、self 自毀只拆自身實體）；神聖獵鷹疾走查證與 token_stats 一致，僅更正筆記 rush 誤記。[近似] 18→15（同步 step111_e/150/151/153/154/155/156/157 計數）。test_step159 6項 OK；回歸 step86/87/136/137/139/148-158 共105項 OK；全量 discover 2663項失敗16（10 FAIL+6 ERROR，皆 Step158 基準既有模組，72b 兩項已於基準 worktree 複跑確認同樣失敗），非本次引入。核心契約未變，setup_all 仍 PAUSED。

## Step160
回放選取已匯入牌組配相近段位＋場面/抽牌凸顯動畫（Nai 指示）：(1) 回放區新增已匯入牌組下拉（data/decks/ 使用者匯入 40 張，尚無明示先匯入）＋「用此牌組配對相近段位推演」；run_showcase_game(selected_deck=) 以選取牌組指紋查沙盒 CR（有紀錄用其 CR、無紀錄明示段位未知以全體中位 CR），similar_cr_candidates 窗寬 ±100 起、候選不足逐步放寬、排除同指紋，隨機挑相近段位對手推演一局供回放（不改 CR/名單，match 資訊入摘要與回放 meta）。(2) sandbox_replay.board_changes 純函式比對前後快照：從者/護符進場・離場・攻防關鍵字/倒數變化、手牌新增（牌庫減少量內=抽牌、其餘=效果加入手牌，不誤標）；animation_frames 新增 change（場面變化橫幅＋進場/變化格橘框凸顯）與 draw（抽牌橫幅＋新手牌藍底金框）影格，無變化維持既有影格序列；control_panel 新增 followerCardChanged/amuletCardChanged/handCardDrawn QSS 與 _anim_zone_style 套用（護符列改帶索引）。test_step160 9項 OK；回歸 step76/61/138/119/114_d 共61項 OK（step62 2項失敗與 Step159 基準相同）。核心契約未變，setup_all 仍 PAUSED。UI 實機視覺待 Nai 本機一鍵更新確認。

## Step162
回放卡牌標體質（Nai 指示）：場上從者與手牌從者卡面明示 ⚔攻 ♥血（受傷顯示現血/上限），開局留換明細從者帶體質。修兩處根因：sim 生成卡 type 為字串（follower/amulet/spell）時快照 _int 歸 0、手牌不標體質，新增 _card_type_id 正規化；_TYPE_LABELS 舊版 {2:法術,3:護符} 與官方 1從者/2護符/3倒數護符/4法術不符（護符誤標法術、法術無標），已更正。view model 新增 stats_text。test_step162 3項 OK，回歸 step138/160/76/61 OK；step62 卡面文字斷言同步新格式。核心契約未變，setup_all 仍 PAUSED。

## Step161
指定捨棄 vs 隨機捨棄區分：覆寫層 discard_hand 卡文皆「指定捨棄」（玩家選擇，佇天全部捨棄除外），舊 sim 無 filter 時 rng 隨機選牌、誤捨關鍵低費卡，有 filter 才捨費用最高者。新增 action 欄位 random_choice（compile schema＋validator 白名單同步），編譯器僅卡文明示「隨機捨棄」（含敵方/雙方隨機）才標記；sim 指定捨棄以玩家選擇啟發式捨費用最高（最卡手）者、同費用 rng，random_choice 才 rng 選牌。同步 5 筆 [近似] 筆記（隨機→啟發式），[近似] 維持 15（啟發式仍非玩家自選）。test_step161 5項 OK（20 seed 指定皆捨最高費、隨機 rng 分散、編譯標記、果斷的龍人覆寫實跑）；回歸 step72a/86/87/136/144/148/159 共89項 OK（step72b 3項失敗與舊 worktree 基準相同，非本次引入）。核心契約未變，setup_all 仍 PAUSED。

## Step163
牌堆中回合結束瞬念召喚（間斷的輪迴‧澤勒爾 10904110）：舊 sim 無牌堆內觸發，『於牌堆中發動：自己回合結束時，已使用原始消費含 1～8 全部則瞬念召喚自身』整段未寫入。新增 trigger deck_end_of_turn（compile TriggerType 同步；action 158 只掃結束回合者自己牌堆快照，結算中洗回者本回合不觸發）＋ action summon_self_from_deck（ActionType 同步；身分比對移除牌堆真卡、同名複本各自召喚、場滿留牌堆、召喚不觸發入場曲觸發進場類能力）；覆寫補分支 condition used_costs_cover_1_to_8（used_costs 只記出牌印刷費用，同 10903210）。[近似] 15→14（同步 9 檔計數測試）。test_step163 6項 OK（條件齊/缺費/敵回合不觸發/場滿/雙複本/覆寫實跑），回歸 step86/87/136/141/148/150/151/153-157/159-162 OK。核心契約未變，setup_all 仍 PAUSED。

## Step164
複製新實例狀態稽核：copy_follower 舊版 clone() 連 attacks_used/attacked_this_turn 一併繼承（雙重攻擊疾馳原體攻擊 2 次後複製，複製體只剩 1 次攻擊），且複製體攻擊權只看卡面 keywords，授予突進/疾馳（temp_keywords/temp_keywords_opp_end）與進化形態 evo_keywords 不跟隨、常駐授予疾馳亦遺失。修：複製時重置 attacks_used/attacked_this_turn，攻擊權判定納入 temp 授予與已進化者 evo_keywords，原體本回合進場仍可打臉推定常駐疾馳；env clone（MCTS）完整複製不動。另更正 90073110 過時筆記（Step111D 已修 Ω 10 費預判，殘留為自動融合無不融合選項），[近似] 維持 14。test_step164 6項 OK（修正前 4 項失敗），回歸 step71/72a/99_a/156/159/161/163 共109項 OK；全量 discover 失敗17（11 FAIL+6 ERROR，step3/49a/54/62/72b/91/99_b/111_e/112_b）與 HEAD 基準相同（72b/91/99_b/111_e 已 stash 複跑確認）。核心契約未變，setup_all 仍 PAUSED。

## Step165
回手手牌滿去向稽核：bounce_follower 手牌已滿（9 張）時舊版把卡塞進 graveyard+graveyard_cards，污染死靈術影子計數與 copy_from_destroyed 已破壞池（回手不是破壞），且與其他加入手牌路徑（add_to_hand/copy/tutor 滿手直接不加入）不一致。官方手牌上限規則：返回手牌時手牌已滿者消失。修：滿手回手改消失，不進墓地/身分池，依 banish 路徑登記 _last_vanished_opp_follower 並分派 ally/opp_card_vanished（與 Step156 vanish_on_leave 同路徑合併判定）；全體回手部分有格時先回手填滿、其餘消失。test_step165 4項 OK（修正前3項失敗），回歸 step22/72a/86/87/136/137/139/144/148-159/161-164 共200項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step166
暫時授予關鍵字到期誤清常駐授予稽核：remove_temp_effects innate 判定原只看卡面 keywords，常駐授予（效果授予/進化形態 evo_keywords）後再獲同關鍵字「本回合」授予，回合結束到期一併清掉常駐者（守護/雙重攻擊/不能攻擊等，授予順序互換亦然）；「本回合」與「到敵方回合結束」同關鍵字並存時先本回合授予者到期亦誤清。修：Follower.perm_keywords 登記常駐授予（apply_keyword 無 duration，含 _apply_evo_form），到期 innate 含此清單；本回合到期時同關鍵字另有 opp_end 授予不清。明確移除/沉默/障壁消耗/潛行解除（lose_ambush）同步清登記，暫時沉默快照還原，clone 跟隨。test_step166 11項 OK（修正前探測5情境皆誤清）；全量 discover 2707項失敗17（11 FAIL+6 ERROR，step3/49a/54/62/72b/91/99_b/111_e/112_b）與 Step165 基準相同，非本次引入。核心契約未變，setup_all PAUSED，Nai 無需操作。

## Step167
已破壞池複製/召喚稽核：copy_from_destroyed/summon_from_destroyed 卡文皆「已被破壞的從者/護符卡」（雅卡/吉爾克/天書/坎蒂瑪/監獄），舊 _graveyard_pool 誤用 graveyard_cards 墓地身分池，捨棄/融合素材/燒牌/已使用法術皆可被複製或召喚（實跑探測：被捨棄者被複製入手）；Step136 只修亡者召還 destroyed_followers，本路徑未跟上且護符無已破壞池。修：新增 destroyed_cards（從者+護符，clone/_ensure_state 同步），只由真破壞漏斗登記（戰鬥/效果破壞清理、葬送、_destroy_amulet_entity 含證據/土之印消耗、destroy_amulet 動作、adjust_countdown 歸零、回合開始倒數歸零），放逐/消失/回手/捨棄不入池；_graveyard_pool 改讀此池。同步 test_step99_a/99_e setup 至已破壞池。test_step167 6項 OK（修正前捨棄複製 bug 重現），回歸 99a/99e/102a/136/137/144/163-165 共129項 OK；全量 discover 失敗17（11 FAIL+6 ERROR）與 Step166 基準相同。核心契約未變，setup_all PAUSED，Nai 無需操作。

## Step168
暫時沉默到期還原漏欄位稽核：silence(until_end_of_turn) 清除 ignore_ward/light_rune 並把 attack_count 歸 1，但 temp_silence_state 快照未存此三欄，到期還原後 ignore_ward/light_rune 永久遺失、double/triple_attack 旗標還原但 attack_count 仍 1（次回合實際只能攻擊 1 次）。修：快照補三欄，還原 attack_count 取快照與現值較大者（沉默期間新授予不被覆寫）；__init__ 沉默路徑補清 vanish_on_leave 與 silence() 一致。test_step168 7項 OK（修正前探測重現遺失），回歸 step156/166/167 共31項 OK；全量 discover 失敗17（11 FAIL+6 ERROR）與 Step167 基準相同。核心契約未變，setup_all PAUSED，Nai 無需操作。

## Step169
主戰者回復觸發漏分派稽核：「當自己的主戰者回復生命值時」（10961110 條規成員、10963110 立誓幹部、焦灰紋章）舊版只有 heal target=my_leader 與信仰分配分派 leader_healed，heal opp_leader/both_leaders、戰鬥吸血（打臉/打從者）、舊版 effects heal 回復了生命卻不觸發監視者。修：統一 _heal_leader(side, amount) 漏斗（上限截斷、實際回復>0 才分派該方 leader_healed、回傳實際回復量），上述路徑全改走此漏斗；滿血不觸發、障壁擋下吸血 dealt=0 不回復不觸發。gain_max_hp（上限與現值同增）是否屬「回復」未查證，維持原行為未改。test_step169 8項 OK（修正前5項失敗）；全量 discover 失敗17（11 FAIL+6 ERROR）與 Step168 基準相同，非本次引入。核心契約未變，setup_all PAUSED，Nai 無需操作。

## Step170
地害之兔手牌消失非破壞區分（Nai 指正）：兔子進場隨機使 1 張消費最低手牌「消失」，非破壞、非捨棄。稽核：banish_hand 本身正確（只移除手牌，不進墓地/已破壞池、不觸發 discarded/last_words，實跑驗證），但 token_stats 無地害之兔，被召喚的兔子（荒廢的繁殖/地害矯正者/地害三惡/無果的證詞）是無效果佔位——不消失手牌、不進化、無謝幕曲打臉2。補 token 條目（1/1，self_entered banish_hand+evolve_follower、last_words dmg_face 2，費用未知 cost=None）。回放 board_changes 新增手牌離開區分：墓地未增且牌庫未增＝「手牌消失（非破壞）」、墓地增＝進墓地、牌庫增＝洗回，打出的牌不誤標；change 影格橫幅顯示。test_step170 6項 OK；回歸 step160/162/139/156/167/76 OK（step91 融合墓地斷言失敗為 Step147 後既有，基準同樣失敗）。核心契約未變，setup_all 仍 PAUSED。

## Step171
亡者召還同名卡完整入場（Nai 指正：招出來的同名卡要入場，不能僅僅是身材出現在戰場）：稽核確認 reanimate 本就走 _record_follower_entered（self_entered/ally/opp entered/連携/手牌進場觸發、印刷身材與常駐關鍵字還原、進化/buff 不繼承；入場曲 fanfare 召喚不觸發為官方規則），實跑全流程驗證。新增 env._entered_log 進場紀錄（via 標示來源：亡者召還/已破壞池召喚/一般進場，clone 不繼承），回放每步 entered/events 記錄「入場：卡名（亡者召還）」，明細與動畫 change 橫幅同步標示。test_step171 3項 OK，回歸 step170/136/160 OK。核心契約未變，setup_all 仍 PAUSED。

## Step172
複製自己召喚滿場溢出消失（Nai 問表裡偵探：場上已有 4 張＋偵探滿場，複製體直接消失、先入場保留後入場消失）：依官方用語集「場に出す」生成卡超出上限不進場、墓地不增。舊版複製滿場只是 break（結果同為不上場，但無消失紀錄，且 just_summoned 未清、後續授予可能誤作用於舊召喚體）。修：copy_follower 先清 _last_summoned、滿場逐張 _note_overflow_vanish 記錄（不觸發進場/謝幕曲、不計連携、不入墓地/已破壞池）；summon_follower/reanimate 溢出同記。回放每步 vanished/events 與明細/動畫橫幅標示「滿場消失：卡名（複製召喚，後入場）」。test_step172 3項 OK（滿場複製消失+自身吸血照常、有空位複製入場守護/自身疾馳、回放標示），回歸 step157/160/164/170/171 OK。核心契約未變，setup_all 仍 PAUSED。

## Step173
所有拉怪路徑滿場消失稽核（Nai：很多牌會拉怪，好好修消失機制）：依官方「場に出す」分兩類——生成卡超出上限不進場直接消失（召喚 token/複製/亡者召還 Step172 已記，本批補已破壞池複本從者+護符、召喚護符、同名召喚、消失者召喚，逐張記錄不因第一張溢出漏記其餘，不進墓地/不計連携/先入場保留）；牌堆/手牌拉怪超出上限不移動留在原區域（summon_from_deck/抽牌拉怪/瞬念召喚，實跑驗證部分填滿後後者留牌堆），just_summoned 改累加並先清。奪取滿場不移動、紋章領袖區上限 5 既有。test_step173 7項 OK，回歸 step99a/99e/136/171/172 OK。核心契約未變，setup_all 仍 PAUSED。

## Step174
滿場不能拍站場卡（Nai：場上 5 張完全不能拍會站場的卡，必須先空出空間）：legal mask 原只擋字串類型 follower/amulet，官方數字類型 1/2/3（從者/護符/倒數護符）可繞過滿場限制打出後本體消失。新增 _normalized_card_type（數字/字串/中文正規化），mask 滿場守衛與 step 出牌分流共用；法術/紋章不佔格可打，證據/土之印護符合併舊者騰格為既有例外，空出一格恢復可打。test_step174 4項 OK（各類型形式滿場 mask 無動作且 step 拒絕、法術可打、空位恢復、數字法術進墓地），回歸 step71/136/137/173 OK。核心契約未變，setup_all 仍 PAUSED。

## Step175
亡者召還資格明文化（Nai 指正：招出來的同名卡片要入過場，不能僅僅是爆牌）：實跑探測確認燒牌/捨棄/融合素材/放逐/回手本就不入已破壞池、亡者召還拉不到；但資格此前只靠入池路徑隱含保證，讀取端無把關，狀態匯入或未來路徑混入未入場墓地身分即會誤拉。修：入池標記 _entered_field（_cleanup_dead_followers 戰鬥/效果破壞、葬送召喚後破壞、_note_destroyed_card 護符破壞/倒數歸零），reanimate 與 _graveyard_pool（copy/summon_from_destroyed）讀取端只參照有標記者，招出/複製複本清除標記重新進場；葬送素材登記同名進場歷史（召喚到戰場後破壞屬入過場；進場監視觸發分派與否未查證、維持不分派）。同步 test_step136/70/99_a/99_e 種池補入場標記。test_step175 7項 OK（燒牌/捨棄/融合/放逐/回手不具資格、戰死者具資格、無標記池紀錄不拉、葬送具資格、複製把關）；全量 discover 2758項失敗18（12 FAIL+6 ERROR）與 Step174 main 基準相同（step114_d 已於 main 複跑確認既有失敗）。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step176
同時召喚 2 張以上站場卡卡場消失稽核（Nai 問有無修乾淨）：實跑多重召喚——空位不足依序填滿、其餘逐張消失（單動作召喚 3 衍生物、多動作從者+護符、複製/同名/已破壞池皆然，連携只計入場者）。補兩洞：多重亡者召還溢出只記第一張（改逐張記錄）；summon_from_deck 張數忽略 secondary_value（徒姬 value=0/sec=2 只拉 1 張，改 sec 優先，空位不足後者留牌堆不消失）。test_step176 5項 OK，回歸 step172/173/175 OK。核心契約未變，setup_all 仍 PAUSED。

## Step177
牌庫拉從者效果發動確認（Nai 問）：拉出者走完整進場（self_entered/ally entered/連携/常駐關鍵字，突進可打從者不可打臉），入場曲 fanfare 不觸發（召喚非打出，官方規則），實跑驗證。抓到數字類型（type=1）牌堆卡被拉怪池與 _card_filter_ok 排除、會拉錯卡；類型正規化同步至 filter/拉怪池/抽牌拉怪。test_step177 2項 OK（字串/數字類型），回歸 step70/148/176 OK。核心契約未變，setup_all 仍 PAUSED。

## Step178
牌庫拉怪扣牌堆張數確認（Nai 問）：summon_from_deck 自牌堆 pop 真卡（拉 1 少 1、拉 2 少 2，實跑 10→9→7），非複製；回放 deck_count 為牌堆實際長度。補 test_step177 牌堆張數斷言。核心契約未變，setup_all 仍 PAUSED。

## Step179
分配傷害右到左（Nai 指正）：distribute_damage 舊版貪婪挑低血擊殺，改由敵方場上由右到左依序分配、每隻最多分配到其目前體質，餘量往左；障壁/免傷/傷害上限減少實際傷害但分配額照耗；含主戰者目標從者分完餘量打臉。同步 test_step87 舊貪婪斷言。test_step179 4項 OK，回歸 step87/154 OK。核心契約未變，setup_all 仍 PAUSED。

## Step180
分配傷害右到左視角修正（Nai：右到左指從自己視角看對手）：boards 清單為進場順序，對手場面在自己視角左右鏡像，最右＝最早進場者，分配改依清單順序（Step179 reversed 為對手視角，方向反了）。test_step179/87 斷言同步。核心契約未變，setup_all 仍 PAUSED。

## Step181
分配傷害障壁只分 1 點（Nai 指正）：有障壁的敵方從者分配上限 1 點（障壁擋下），餘量往左分配其他從者，非全耗在障壁上。test_step179 障壁斷言同步。核心契約未變，setup_all 仍 PAUSED。

## Step182
just_added_hand 登記稽核（「加入手牌的卡片獲得/消費-」身分登記）：舊版多條加入手牌路徑登記不完整，後續 gain_keyword_hand/cost_reduce_hand target=just_added_hand 會誤作用或漏作用——add_to_hand 多張只登記最後一張、墓地回收不登記、滿手加入失敗不清舊登記（組裝失敗 11071310 滿手時授予誤落舊卡，覆寫筆記原載此角落）、tutor 檢索入手不登記、copy_to_hand/copy_from_destroyed 複製失敗不清、transform_hand_card 多張只登記最後一張且失敗不清、bounce 回自己手牌不登記、draw_until/雙方抽牌不登記、cost_reduce_hand 以 dict 複本替換手牌後登記身分失效致第二次 just_added 漏掉同一批卡。修：所有加入手牌路徑登記實際加入者全數、加入失敗清空（回敵方手牌/滿手消失亦清自己登記），減費替換同步更新登記身分；跨進化→超進化保留登記（羅弗拉德 Step153）不變。同步組裝失敗筆記角落說明。test_step182 11項 OK（修正前探測 5 情境皆重現）；全量 discover 2769項失敗18與 Step175 基準相同，合併 Step176-181 後回歸另跑。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step183
「本回合」計數器跨敵方回合外洩稽核：combo_count/rally_this_turn/drawn_this_turn（貪婪）/amulet_acted_this_turn/evidence_acted_this_turn 原只在結束回合者回合結束時清自己，敵方回合中發生的抽牌/連携/策動累積到自己下一回合（實跑：敵方回合抽2＋回合抽1，貪婪在只抽1張的新回合誤判成立）。修：回合切換時（回合結束觸發之後、下一回合抽牌之前）雙方一併歸零，結束觸發仍讀到本回合數值、回合抽牌計入新回合；感知層 rally_this_turn 同步雙方歸零。另先攻開局第5張為回合抽牌計入 drawn_this_turn（後攻走 _draw_cards 本就計入、留換替代牌不計）。test_step183 4項 OK（修正前探測重現外洩）；回歸 step144/182/71/87 共40項、step25a 32項 OK。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step184
進化/超進化觸發區分（Nai 確認）：【進化時】括號須使用進化點，普通進化與超進化皆算（超進化同時觸發【進化時】+【超進化時】）；無括號「進化時」監視包含自動進化（兔子）與超進化。修：超進化（點數與效果自動）補分派 hand_ally_evolved（此前只分派 hand_ally_super_evolved，嫣花獻禮類手牌進化減費超進化不觸發）；自動進化不觸發括號分支維持。兔子無手牌可消失照樣進化實跑驗證。test_step184 3項 OK，回歸 step141/151/170 OK。核心契約未變，setup_all 仍 PAUSED。

## Step185
並行批次碰撞修復：自動批次 Step184（PR #173，once_per_turn 每從者實例獨立、僅自己回合）與手動 Step184（PR #174，進化觸發區分）同號並行，後合併的快照推送覆蓋了前者的 module_2_simulator 修改、test_step184.py 與 STATUS 紀要。本步還原 once_per_turn 修正（測試改名 test_step184_once 5項），與進化觸發 3項合計 8項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step186
【超進化時】嚴格性確認（Nai：一定要用超進化點）：super_evolve 括號分支僅點數超進化動作分派，效果自動超進化只觸發無括號監視（ally_evolved/hand_ally_evolved/hand_ally_super_evolved）。補 test_step184 自動超進化斷言，4項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step187
gain_max_hp 屬回復（Nai 確認）：上限與現值同增觸發 leader_healed 監視；回復前已滿血時回復量強制 0、不觸發（現值仍隨上限增）。一般回復上限截斷（19 血回 2 只回 1）原本正確，補斷言。test_step169 11項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step188
變身身分確認（Nai：變身就是變成指定同名卡，效果照同名卡觸發）：怨靈（離場消失）被變身後舊消失特性不保留，變身本身不算消失/破壞（不進墓地），之後破壞照新卡結算進墓地。現行 transform_follower 整體換新實例本就如此，補 test_step188 鎖住，含 step156 回歸共 8項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step189
「離場消失」定義修正（Nai：離場是指怨靈血量歸 0 時就消失）：vanish_on_leave 只在 hp<=0 清理時消失（不進墓地/已破壞池、不觸發謝幕曲）；返回手牌不再消失、照常回手（滿手消失規則不變）。test_step156 回手斷言同步，含 step188/165 共 12項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step190
數字類型正規化覆蓋稽核：官方類型數字 1從者/2護符/3倒數護符/4法術，Step174/177 修滿場守衛與拉怪池後，仍多處只認字串類型——手牌計數 metric（my_hand_spell/follower/amulet_count 恆0）、葬送條件與素材、融合素材計數、buff_hand_follower(_single)、buff_deck_followers、已破壞護符複本召喚（被當從者）、墓地回收 filter_type、融合護符素材判定、護符卡素材判定、選牌評分從者判定，及 module_1 場上候選排除法術、module_5 證據護符推估、compile 土之印判定。全部改走 _normalized_card_type（或數字集合）。test_step190 6項 OK（修正前5項失敗）；回歸 step25b/144/167/174/177 共38項 OK；全量 discover 2799項失敗18（12 FAIL+6 ERROR）與基準相同。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step191
消失結算順序（Nai：怨靈撞 2/1，2/1 先被破壞、怨靈才消失；原 Step190 與自動批次同號衝突改號）：_cleanup_dead_followers 改一般破壞（墓地/謝幕曲/ally_follower_destroyed）先結算、消失後結算；戰鬥跨方以 _defer_vanish 延後消失至雙方破壞結算完再 flush。test_step190_vanish 驗證消失時防禦者已進墓地，含 step156/188/190 共 15項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step192
燒牌定版（Nai：破壞就是進墓地，亡者召還規則老樣子）：手牌滿燒牌計墓地與墓地身分、不觸發 card_drawn；未入過場不入已破壞池、亡者召還拉不到。現行行為本就如此，註解去除未確定標記，補 test_step192，含 step175/136 共 27項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step193
大批（Nai 指示減少核准頻率，3-5 機制一 PR）：(1) 燒牌更正（Nai：不是進墓地，是進已被破壞區；亡招只拉入場過者）：燒牌登記 destroyed_cards/destroyed_followers 無 _entered_field，不計墓地/影子，亡者召還與已破壞複製皆不具資格（pending-batch 併入）。(2) 回復截斷不得反扣：Bonus PP 使 cur_pp=max+1 時進化回復 PP 舊版 min 截斷反扣回 max，改已超上限維持不變；從者/主戰者回復、EP/SEP 回復同修。(3) remove_keyword 疾馳：非本回合進場者移除疾馳仍可打臉（與 silence 同例，原一律 can_face=False）。(4) chosen_any_follower 多指定後續名額補潛行/光紋/無法指定封鎖與必指優先（原只擋 untargetable）。test_step193 8項 OK，含 step192/175/136/167 共41項 OK；全量 discover 2811項失敗18（12 FAIL+6 ERROR）與基準相同（回復修正後實跑，燒牌/疾馳/指定併入後相關回歸 OK）。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step194-196
墓地/已破壞區/燒牌區分區定版（Nai 指正）：(194) 墓地只算友方已被破壞的從者卡數量，護符破壞/捨棄/紋章到期/法術使用不計（葬送、gain_graveyard 保留）。(195) 護符破壞進已被破壞區、不進墓地身分。(196) 燒牌進獨立燒牌區 burned_cards，不進墓地也不進已被破壞區，亡招/已破壞複製拉不到。多餘佔位代碼已清。test_step194 新增，step192/175/111_a/136/137/149 斷言同步，共 59項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step197
多線稽核彙整（線A/B/C 本地並行、單一 PR 合併）：(A) 爆能強化：入場曲重發不重付爆能（_enhance_tier 記錄原段）、爆能段數打出時決定不因基礎段回 PP 補發，test_line_a_enhance 4項 OK。(B) 守護/威懾/潛行：偽關鍵字 keywords 寫法被忽略修正、暫時 ignore_ward/light_rune 到期補齊，test_line_b_ward 7項 OK。(C) 倒數護符：adjust_countdown 多張調整崩潰守衛，test_line_c_countdown 4項 OK。核心契約未變，setup_all 仍 PAUSED。

## Step198
稽核大批（與 Step194-197 並行、墓地部分已由 PR #188 先合併，本步只留其餘 3 機制）：(1) 證據/土之印判定補官方數字類型 2/3（Step190 正規化漏此二處，數字類型證據護符原不合併、證據數恆0）。(2) 手牌增益/授予關鍵字回手殘留：首次增益記錄原攻防與關鍵字（_buff_base，牌庫增益 _deck_buff_base 抽牌不還原），回手/洗回/複製/進已破壞池還原，不可無限疊加。(3) 已攻擊後先授予疾馳再授予雙重/三重攻擊，恢復攻擊權同步恢復打臉權（授予順序相依修正）。另同步 step22/72b/99_a/102_a/159/174 墓地舊斷言（PR #188 未涵蓋處）。test_step198 3項 OK。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step199
大批（pending 分配傷害併入＋三線稽核）：(1) 分配傷害定版補齊（Nai）：傷害上限者分配額照體質（巨化熊5/5分配5實傷3餘1往左）、僅從者總體質不足餘量全給最左邊；免傷/超進化無敵比照障壁只分1點，餘額往左/打主戰者（原整額浪費）。(2) 全體/分配傷害同時結算：follower_damaged 延後至全部傷害與死亡清理後分派，先受傷者 buff/障壁不救後續目標。(3) 非傷害路徑 hp<=0 清理：負值 heal、swap_atk_hp 換出 0 血立即破壞，不留殭屍從者佔格/守護。(4) 關鍵字生命週期：卡面常駐失去（潛行解除/移除/障壁消耗）記錄 lost_keywords，暫時再授予到期正常清除；暫時沉默還原的本回合關鍵字同回合到期；apply_keyword permanent 常駐登記；進化形態旗標改走 apply_keyword（雙重攻擊拉 attack_count、同名暫時授予到期不誤清）；複製常駐授予疾馳/突進恢復攻擊權。(5) 區域動作：copy_to_hand 指定落空不複製執行卡；discard_hand 雙邊/敵方計數歸零不累積；env clone 手牌/牌堆卡 dict 逐張淺複製，搜尋分支手牌增益不污染本體。test_step199 14項（修正前全失敗）＋step179 分配補2項 OK；全量 discover 2849項失敗49與 origin/main 基準逐項相同（本環境既有）。核心契約未變，setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step200-202
大批彙整：(200) 束刃的罪人/無果的證詞紋章補完（Nai 官方截圖）：束刃進化抽必殺復仇者、牌堆無重複得紋章（每回合首次使用從者使其進化）；無果模式一得倒數2紋章（回合開始回1血+神域的物證）。[近似] 14->12，test_step200 2項 OK。(201) 瑟霏融合付費段：2PP 融合扣2召喚實驗體、1PP 不召喚不扣；光紋指定（敵不可指定、己可）與指定捨棄僅自己手牌測試鎖住，test_step201 4項 OK。(202) 策動主動動作編碼（Nai 採用）：ACTION_SIZE 160->165，動作160-164 主動策動，移除回合開始自動策動近似；舊權重 policy head 不相容不可 resume（重訓 PAUSED 從零）。[近似] 其餘12筆逐筆稽核：指定手牌無動作槽本質不變，犧牲選牌啟發式改進（有效費用/打不出/同名重複優先、身材保護），test_approx_batch 4項、test_engage_action 6項 OK。setup_all 仍 PAUSED。

## Step203
大批（三線稽核；原 Step200 與並行 Step200-202/PR #191 撞號改號，瑟霏融合已由 Step201 合併不重複）：(1) 融合複合對象「創造物‧護符卡」補數字類型正規化（Step190 漏處，數字 type=2 素材原融不進）。(2) 必殺屬能力破壞，抗能力破壞者雙向皆不被必殺破壞（只吃戰鬥傷害）。(3) 已攻擊後失去雙重/三重攻擊或被沉默，攻擊權同步收回。(4) tutor distinct_name 實作（抽2種不抽同名）。(5) 手牌觸發 set_cost_self 不再改寫印刷費用，改 _set_cost 覆寫，used_costs 記原始消費、回手還原。(6) Step202 策動 acted_this_turn 漏 Follower __slots__/init/clone，回合切換崩潰（step28c bench 實跑重現）補齊；step28c 契約斷言同步 ACTION_SIZE=165。test_step203 14項 OK；相關回歸100項 OK（skipped1）。setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step204-205
大批彙整（四線並行）：(204) 移除葬送機制（Nai 指正本作無此效果，舊作誤植）：sim/compile/manual 全刪 burial_rite，監視照牌面描述。(205) 延後清單7項：爆能×費用修正以剩餘PP判定總付爆能值、增幅門檻不自動減費、戰鬥傷害同時交換、tutor抽出算抽牌（滿手燒牌/計數/觸發）、捨棄全部快照、增益疊加還原原始身材、同名生成複製身分欄位。test_line_a2/b2/c2/d2 共15項 OK。setup_all 仍 PAUSED。

## Step206
融合自選動作獨立編碼（Nai 採用）：ACTION_SIZE 165->246，融合槽165-245（融合卡手牌索引x素材索引），與策動兩套邏輯不混用；玩家自選融或不融/素材/張數，打出自動融合移除；瑟霏2PP扣費召喚、1PP融合照常不召喚。test_fusion_action 5項 OK。舊權重不相容，setup_all 仍 PAUSED。

## Step207
大批（三線稽核；原 Step204 與並行 Step204-205/PR #193、Step206 融合動作/PR #194 撞號改號，戰鬥同時交換已由 Step205 修不重複）：(1) 墓地回收 filter/token_name 已知身分涵蓋墓地且無符合者不憑空生成假卡、不扣墓地（影子計數超過已知從者身分時回收從者仍生成近似）。(2) 先沉默後超進化，超進化系統特性（自己回合免傷/不被能力破壞/追擊）仍生效；先超進化後沉默才失去（super_traits_active 旗標區分順序）。(3) 融合卡回手/洗回/複製 fused_count/cost_sum/kinds 歸零，無素材重打不免素材觸發融合條件；手牌拉怪保留手牌融合狀態。(4) 紋章/護符 once_per_turn 與依序分支以穩定實例鍵（_instance_uid）取代 id(card)，env clone 後搜尋分支不重複觸發。變身攻擊權繼承官方依據未查證，未翻 Step72B 定版，待 Nai 確認。test_step207 13項 OK（修正前7項失敗）；相關回歸82項 OK；全量 discover 失敗96與 origin/main 基準95差1項為 step22 墓地回收情境，已修並實跑通過（其餘逐項相同，本環境既有）。setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。

## Step208
四線稽核彙整：奧義計數=回合數+在手期間進化次數、連擊計數使用當下+1、信仰夾0..10、倒數破壞土之印同步印數。test_line_a3/b3/c3/d3 共17項 OK。setup_all 仍 PAUSED。

## Step209
大批（四線稽核）：(1) 效果進化不進化結算中離場/死亡者、指定/隨機目標池排除已進化/不能進化者。(2) 回合開始/結束同時誘發，結算前離場的從者/護符/紋章不幽靈觸發。(3) 紋章到期不進墓地身分池（原可被墓地回收回收入手）。(4) 策動條件未滿足不進合法 mask（原 step 空轉）。(5) 單張手牌減費 secondary_value=1 只改 1 張（原全手牌）。(6) 暫時減攻 clamp 後記實際差額，到期不多還。(7) 複製體不繼承 once_per_turn 已用/策動已用。(8) 變身解除舊 cannot_attack/沉默封鎖。test_step209 9項 OK（修正前全失敗）；相關回歸139項失敗3與基準相同（step72b既有）。核心契約未變（ACTION_SIZE=246），setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。待確認未翻案：抽牌與回合開始效果順序、壯麗大神隼官方費用、沉默後耗點進化形態關鍵字。

## Step210
Nai確認+四線：信仰不足不給獎勵、奪取計連携、奧義在手進化計數/土印合併確認；疾馳突進授予到期攻擊權、沉默變身稽核、牌庫抽乾停止後續結算（回合幽靈觸發已由Step209合併）。test_step210+line_a4/b4/c4 共19項 OK。setup_all 仍 PAUSED。

## Step211
大批（四線稽核+pending變身併入）：(1) 無果證詞紋章 trigger 誤寫 turn_start 改 start_of_turn（原回合開始永不發動、test_step200 手動直呼掩蓋）。(2) once_per_turn/式神累計重置與紋章護符快照、pending減費生效移至回合抽牌前（回合抽牌屬新回合、抽牌觸發新獲得紋章本回合不觸發不遞減）。(3) 複製已失去疾馳/突進者不復活攻擊權；雙重攻擊 strike 授予疾馳第二下可打臉。(4) 變身攻擊權推翻 Step72B（WB術語表，pending-batch）：不繼承攻擊/策動狀態、變身後召喚失調，疾馳/突進依新形態例外；必殺能力傷害不破壞鎖定測試。(5) 爆能段預選後不以結算中PP/費用重驗、差額以打出時有效費用計；cost_reduce_self 手牌觸發 duration 三軌（next_turn pending、未知保守本回合）。(6) card_drawn 入口快照（離場不幽靈、新紋章不接收同次抽牌）；牌庫抽乾後後續分支信仰不扣；tutor distinct 含燒牌名；無卡洗回不洗牌庫。test_step211 13項 OK；相關回歸55項 OK；全量 discover 失敗95與既有基準相同（step22/72b等舊期望）。核心契約未變（ACTION_SIZE=246），setup_all 仍 PAUSED，Nai 無需操作（本機一鍵更新即可）。待確認未翻案：duration 軌完整性（buff/沉默 until_next_turn_end 等）、倒數同時遞減、回合結束順序、吸血能力傷害。

## Step212
吸血/必殺能力傷害（Nai：回復=攻擊力、打臉回血、必殺僅從者間）、兔子謝幕攻擊方先發、敵方結束召喚下回合可打臉；四線：死亡守護不擋、沉默期間授予保留、護符回手/消失分支、複製召還身分清理。test_step212+line_a5/b5/c5/d5 共19項 OK。setup_all 仍 PAUSED。

## Step213
手牌消失不觸發消失監視者（Nai）；四線：進化點數稽核、ramp依value、死亡從者不被指定、場上監視幽靈觸發。test_step213+line_a6/b6/c6/d6 共19項 OK。setup_all 仍 PAUSED。

## Step214-215
policy head補策動/融合輸出246；特徵擴充（Nai核准契約變更）：GLOBAL_DIM 18→32（證據/信仰/連携/融合/護符/紋章等）、ITEM_DIM 16→24（護符實體入board、手牌奧義/融合狀態），BUFFER_SCHEMA 2，舊權重/buffer全廢須從零重訓；三線：紋章法術增幅、從者策動不誤發護符監視、融合不融自身。test_step214/215+line_a7/b7/c7 共14項 OK。setup_all 仍 PAUSED。

## Step216
八線稽核：土印不被對手回手、信仰雙重消耗、奪取完整進場、奧義打出凍結、影子不扣負、紋章上限去重、倒數實體化、[近似]12→11。line_a8-h8 共28項 OK。setup_all 仍 PAUSED。

## Step217-218
解放不與奧義同發、本回合連携只計入場（Nai）；八線：攻擊預算、增益到期軌、手牌身分、tutor洗牌、連鎖捨棄、模式選擇、隨機含不可指定、clone深複製。test_step217+line_a9-h9 共34項 OK。setup_all 仍 PAUSED。

## Step219
八線：連擊敵方作用、生命上限夾限、破壞全部護符、召喚登記、手牌生成獨立、未知條件不誤發、metric死亡守衛、legal mask指定推導。line_a10-h10 共34項 OK。setup_all 仍 PAUSED。

## Step220-221
連擊靜態減費含本卡（Nai，緋岸橙醉手牌結束觸發不含）；模型四線：buffer新形狀驗證、搜尋納入策動/融合、AWR健康警戒、舊權重拒載。test_step220+model_a-d 共13項 OK。setup_all 仍 PAUSED，Nai指示開始訓練準備。

## Step222
模型八線：探索/截斷樣本、lr/NaN防護、評估配對、buffer驗證/指紋、平行完整性、Alt+S預算、PFSP NaN、reset封存舊狀態。33項 OK。setup_all PAUSED。

## Step223
流水線八線彙整（牌效+模型）：隨機護符、必指、metric、分配吸血必殺、value0、敵破壞監視、入場幽靈、增益duration、治療/傷害compile、召喚0、消失統一、資源side、死靈術、buffer抽樣、進化監視、奧義、AWR正規化、突進打臉、沉默、回合快照、PP side、choose、爆能、紋章、策動成本、增幅逐次。106項 OK。

## Step224
流水線彙整：手牌快照、連擊threshold、compile召喚/檢索/破壞/費用/消失/條件/關鍵字/觸發、奪取、關鍵字攻擊權、獎勵防護、增益compile、障壁、倒數、MCTS防護、推論防護。81項 OK。D18/E16衝突留pending。

## Step225
同時結算/抽牌邊界（cron 四線稽核，與 Step223/224 去重後四項）：戰鬥吸血回復移至同時交換+bane 後、清理前（leader_healed buff 不救活同歸於盡攻擊者）；同時破壞先全數登記墓地/已破壞池再依序謝幕曲（死靈術門檻讀同批死者）；draw_until 逐張判定手牌；巢狀抽牌觸發致死/抽乾後停止後續抽牌。test_step225 4項 OK（修正前全失敗）；line 全量 307 項失敗2與基準相同、step211 bane 1失敗既有。核心契約未變（246/32/24），setup_all 仍 PAUSED，Nai 無需操作。

## Step226
流水線彙整：評估、進化compile、策動合法、攻擊次數、治療compile、沙盒蒐集、傷害compile、連擊compile、融合compile、buffer、增益compile、期間解析。61項 OK。衝突線留pending。

## Step227
流水線彙整：策動compile、土之印compile、吸血、死靈術compile、信仰compile、爆能compile、訓練守衛。28項 OK。衝突線留pending。

## Step228
流水線彙整：沉默期間、疾馳突進、捨棄compile。13項 OK。

## Step229
流水線彙整：獎勵、紋章compile、沉默compile、召喚compile。21項 OK。

## Step230
流水線彙整：抽牌compile、守護、變身compile、複製compile。24項 OK。

## Step231
流水線彙整：自我對局、破壞compile。12項 OK。

## Step232
流水線彙整：奪取compile、障壁。9項 OK。

## Step233
流水線彙整：增益compile、費用compile、評估。16項 OK。

## Step234
流水線彙整：觸發compile、條件compile。9項 OK。

## Step235
流水線彙整：即時建議、選擇compile、進化compile。18項 OK。

## Step236
流水線彙整：傷害compile、沙盒、光紋。21項 OK。

## Step237
流水線彙整：召喚compile、訓練更新、MCTS。15項 OK。

## Step238
流水線彙整：破壞compile、威壓、增益compile。17項 OK。

## Step239
流水線彙整：傷害compile、檢索compile、謝幕曲。17項 OK。

## Step240
流水線彙整：buffer、條件compile。8項 OK。

## Step241
流水線彙整：獎勵、潛行、費用compile、抽牌compile、入場曲、觸發compile。28項 OK。

## Step242
一鍵沙盒驗證 start_sandbox_check.bat：更新、備份舊權重、重設沙盒狀態、跑一輪、存 log。Nai 定版不修手牌指定 [近似]，機制面定版。

## Step243
流水線收尾彙整：守護、進化、召喚compile、傷害compile、自我對局、評估。29項 OK。流水線停刷句式，待本機沙盒 log。

## Step244
實機 log 修復：main.py 強制 stdout/stderr UTF-8，cp950 主控台印沙盒摘要不再 UnicodeEncodeError 崩潰。2項 OK。實機確認：舊權重拒載、沙盒一輪 210 局跑完、降級貪婪（無可用權重，待 setup_all 從零訓練）。

## Step245
流水線彙整：AWR動作歸因、獎勵、條件compile、必殺吸血、增益compile、setup_all守衛。32項 OK。Nai 已開 setup_all 從零訓練。

## Step246
實機 setup_all 修復：validator 補 counts_as_draw 欄位（覆寫已用漏列擋 compile）。流水線彙整 UI/MCTS/破壞/觸發/訓練更新/召喚/抽牌/傷害/進化。54項 OK。

## Step247
流水線彙整：增益/自我對局/破壞/評估/條件/費用/獎勵/觸發/MCTS/進化/抽牌/訓練更新/buffer。72項 OK。

## Step248
修復 Step247 平行批次合併遺失：c32/d33/d34/e30/g34 compile 修正與另一批聯集還原，g30 去重正規化。test_line_* 全量934項失敗2（a3/c_countdown 既有基準）。

## Step249
訓練速度：MAX_WORKERS 8->16、模型批次併發預設 64->128、UI worker 選項加 12/16。相關測試與乾淨 main 基準相同（既有失敗1+error8）。

## Step250
四線稽核彙整（cron）：compile費用倍率/PP主體/攻擊對象/友方觸發/手牌費用最低、leader_damaged與回合結束標記消失幽靈守衛、敵方信仰/連擊metric、shared_model守衛（對手池/健康值域/AWR溢位/動作形狀/buffer歸因）。新測試22項。核心契約未變（246/32/24）。

## Step251
流水線彙整（cron，base Step249 十線）：compile 破壞後置數量（g36）、疾馳突進條件 metric（e32）、入場曲雙觸發標頭/信仰無值形（h30，敵方信仰聯集 C36 opp_faith_count 取代 unsupported）、費用界詞變體/PP 陣營（g35，聯集 A36 的PP+N）、必殺吸血條件主語（e31）、隨機前置進化（h29）、模型評估壞 rng 守衛（f30）、獎勵超大整數飽和（f31）、env clone 熱路徑優化（d35，a36perf 同改 clone 未重套）、encode 熱路徑優化（c33）。新測試53項 OK；test_line_* 全量1009項失敗2（a3/c_countdown 既有基準）。核心契約未變（246/32/24）。

## Step252
八線彙整（base Step251）：b34 legal_mask 熱路徑（融合預篩、策動單次掃描、靜態快取鍵改 branches 跨 clone、費用快速路徑；與 c33 聯集保留 spellboost 驗證，交錯量測 mask 約-44%）、c35 觸發分派預過濾（board 無匹配約-75%）、e33 守護五輪（本回合中/下回合開始期間、牌庫授予不誤歸 self、手牌全體、ignore_ward 變體、關鍵字過濾回手/消失/進化；與 h29 聯集）、f32 訓練更新六輪（np.bool_/字串數字嚴格型別、計數上限、checkpoint episode 驗證）、f33 沙盒三輪（worker 上限16對齊 Step249、outcome 壞值不雙敗/自打拒絕、賽程/配對/格式守衛）、g37 compile 費用八輪（中文數字/介於與和之間/最多最少最高最低為/手牌職業關鍵字特徵限定減費；與 g35 低於高於/小於等於/不少於/~-/裸數字費聯集）、h31 謝幕曲三輪（失去/移除謝幕曲 compile+sim 擋分派重新授予恢復、謝幕曲發動監視抑制、被破壞標記變體；雙標頭已由 h30 承載不重複）、h32 compile 觸發七輪（友方主語監視、手牌中友方 hand trigger、護符/證據策動主語變體、每個自己/敵方回合、下一個回合抑制）。a37 與 b34、C34/D36perf 與 c35 重疊未重套。新測試+相關 69 項 OK，test_line_* 全量 1061 項失敗 2（a3/c_countdown 既有基準）。核心契約 246/32/24 未動。

## Step253
八線彙整（Nai 截圖指正：天劍的深淵/亡命者的槍擊等生成法術變1費1/1從者進場）：根因具名生成卡身分遺失落入預設佔位。通用機制：override 條目新增 identity{type,cost}、find_override_by_name 名稱索引，_generated_card 套 identity+覆寫 effects，明示 filter_type 者法術/護符攻血歸零並套 effects，未知者標 generated_identity_unknown 不臆測。七張深淵法術（天槍1/天劍0爆能1打3/天晶6/天刀2/天眼1抽2/天書1/天斧0）與亡命者的槍擊等12種生成法術補身分/費用，天劍/天眼補本體條目（覆寫398→400筆）；compile 具名入手引號變體/通用N費類型生成/fill 改套覆寫後；回放紋章雙重前綴顯示修正。E線 GENERATED_CARD_MAP 與 A/B 線特例表未重套（通用 identity 取代）。新測試 a/b/c/d/f/g253+h33 共34項 OK，test_line_* 全量1095項失敗2（a3/c_countdown 既有基準）。核心契約246/32/24未動。未知：loot等6種生成法術無本體條目效果分支仍空、亡命者的槍擊費用未知、天劍爆能分段傷害近似，續開8線處理。

## Step254
八線常駐彙整（Nai：生成法術身分、回放證據數、超進化保護、回放固定比例）：loot等6種生成法術補本體（覆寫400→406筆/distinct402）、生成從者身材、聽取遺言法術、未來/過往之核護符、創造物tribes、召喚護符身分/倒數/策動分支、隨機池身分費用、generated_cost保留印刷費用、爆能改為單段化（enhance_below，天劍基礎1傷/爆能3傷）、compile add_to_deck/指定授予關鍵字/指定棄牌/X變量/choose_pick任選N項/left_field離場觸發/hand trigger三監視、超進化保護稽核（官方：每個自己回合傷害歸零不被能力破壞，sim原已正確，修immune_turn編碼/沉默順序）、一般進化守衛、屏障0攻戰鬥消耗、主戰者屏障狀態、暫時奪取歸還、變身護符/牌堆複本、同時破壞分段結算、進場監視快照、必指目標對齊mask、分配傷害自方/雙方、連携敵方metric、土印/證據生成召喚、墓地未計數身分回收、滿手燒牌計貪婪、爆能總付預覽、滿場合併拉怪、亡者召還死者特徵、增幅X型累積、沙盒bye輪替、AWR封頂/buffer dtype、apply_leaf softmax加速。回放：證據/土印攜帶數標場上護符、手牌法術不顯示體值、變化行護符紋章證據、彈窗固定1260x882無滾輪固定列高（Nai要求）、沙盒參數保存。E254爆能借槽選基礎段與W254奧義跨觸發抑制未整合（待Nai核准契約語意/定版）。新測試test_line_*254共279項OK。核心契約246/32/24未動。

## Step255
八線常駐彙整（base Step254 b86cd18，19線 ba-bt255+bu255+aw254回放感知）：回放 DPI夾限/快捷鍵/策動融合高亮/計數器變化行（固定1260x882無滾輪不回退）、權重載入拒載（bb為主，bk轉存僅存檔正規化）、MCTS deadline部分結果、感知護符登記/對手PP手牌/faith紋章進化追蹤、clone/encode熱點、compile雙變量/敵我使用監視（opp_spell/opp_card/card_played全建模）/動態減費/value_divisor每N個減費、token tribes查證二輪、bench分位判定、optimizer拒載、主戰者屏障顯示/感知/授予both_leaders。新測試 test_line_b*255 共121項+aw254 7項 OK，test_line_* 全量1502項失敗2（a3/c_countdown既有基準）。核心契約246/32/24未動。E254/W254仍待Nai核准未整合。

## Step256
八線常駐彙整（base Step255 b4aae9a，25線 bs-bz/ca-cv255，cl base b86cd18）：模型下拉每列內建刪除+改名（Nai要求，cl，cq排序/ct備份相容、改名寫回mtime）、trait tribes獵境者19/弒滅者20/魯米那斯3查證、token tribes/費用官方補完（骷髏0費殭屍3費死者）、copy-on-draw clone（bv，牌堆共享離堆複製）+墓地池稽核、bench異常守衛、回放舊快照相容/損壞搶救.corrupt保全、JSON/JSONL BOM與嚴格語意（cv嚴格勝cs寬容，數字字串不採信）、設定檔BOM全域utf-8-sig、敵方使用護符/從者監視cf與bj/bu聯集單分派無雙觸發、雙方/任何玩家使用監視抑制、半數/減半守衛、倒數護符屬使用護符監視。新測試 test_line_b[s-z]255 45項+c*255 127項 OK，test_line_* 全量1663項失敗2（a3/c_countdown既有基準；be/bn舊預期已同步bv/cp語意）。核心契約246/32/24未動。E254/W254仍待Nai核准未整合。

## Step266
和局懲罰加重（Nai 2026-12-15 定版）：DRAW_REWARD -0.3→-0.8（敗局 -1），沙盒/一般/針對性訓練與 MCTS 終局值皆走 reward_system 單一來源；和局樣本入訓練（Step265 KG255）。歷史 Step132/135 條目之 -0.3 為當時記錄，已由本條取代。

## Step268
和局懲罰再加重（Nai 2026-12-15 定版，KJ255）：DRAW_REWARD -0.8→-1.0 等同敗局，回合上限 60 維持（KI255）；和局 target 含拖延扣分 clamp [-1,1]，統計以 breakdown result 欄位區分和局/敗局（同值不誤計）。沙盒/一般/針對性/MCTS 三路單一來源不變。Step266 之 -0.8 由本條取代。

## Step269
自動 bug 發現（Nai 2026-12-15 要求，不靠看回放，KL255）：新增 invariant_audit.py 對局不變量稽核器——大量隨機/啟發式對局每步快照比對，硬異常（場上>5/手牌>9/血<=0未離場/PP負/回合超限/mask與step不一致/攻擊超次/非可重複策動重複/同實體重複在場）與可疑（無反擊傷害/戰鬥傷害不足/連擊連携墓地牌庫手牌PP異常增減/同動作連續重複），異常帶 seed+局+步+動作+前後狀態可重現，硬異常退出碼1供守門。真卡庫走 --decks meta（14套主流），無卡庫 synthetic（牌表名單+真override效果+合成數值明示）。實跑 synthetic 隨機2000局（seed255，攻擊34011/出牌28804/策動4203/融合1811，打出卡種208）硬異常0可疑0；啟發式500局硬異常0。測試 test_line_kl255 6項 OK（含月兔妖型無反擊/超次攻擊抓取驗證）。核心契約246/32/24未動。

## Step271
稽核可疑判讀（線KM255）：Nai 本機真卡庫2000局硬異常0、和局0、可疑1366，逐類判讀全屬稽核誤報/門檻，無真 sim bug 證據——combo_delta292=gain_combo效果（弓兵指揮者等出牌+2/進化+1合法）、pp_spent664=融合165-245 hand_fusion付費段合法扣PP（原排除漏融合）、leader_hp_swing49=後期OTK、no_counter80=clash/strike交戰觸發先殺防禦者不反擊（賽蕾絲交戰4傷殺1/1實跑驗證）、cards_created105/deck_gain58=生成洗回合法量、combat_mismatch105=交戰觸發降攻回血/buff max_hp抵銷、pp_gain11=restore_pp回復至3、bane_not_kill1=抗能力破壞者必殺不破（Step203）、same_repeat1=出牌/融合同槽位位移後新卡。修 invariant_audit 排除條件與門檻（快照加 triggers/cannot_be_destroyed/hand_names，攻擊檢查計交換時攻力與buff抵銷，repeat只追蹤攻擊/策動同實體），真異常偵測保留（無clash無反擊、combo不增、攻擊扣PP、早期血量巨變、必殺未破普通從者、同實體連攻仍抓）。新測試 test_line_km255 14項 OK，synthetic 500局硬異常0可疑0，test_line_* 全量1900項失敗2（a3/c_countdown既有基準）。核心契約246/32/24未動。待 Nai 本機真卡庫重跑確認可疑大幅下降。

## Step272
稽核殘留判讀（線KN255）：Nai 真卡庫重跑2000局硬異常0、和局0、可疑58全 cards_created_many，動作122/123超進化牌庫+手牌淨增恰10。根因非 sim bug：步履《愚者》‧琳庫露（10534110）官方超進化效果增加10張同名到牌堆（override 官網原文逐張核對、既有 test_line_d2 驗證 add_to_deck 10；外部攻略亦載「デッキに10枚入れ込んだリンクル」），稽核門檻6未扣除合法加牌。修 invariant_audit：快照帶進化/超進化/監視分支合法加牌量（add_to_deck/add_to_hand/複製入手，draw/tutor淨增0不計），淨增與牌庫增門檻扣除，detail 帶進化者名；超量、一般進化誤用超進化分支、其他從者超進化淨增10仍抓。新測試 test_line_kn255 4項 OK（含真 sim 超進化牌庫+10零異常），synthetic 500局硬異常0可疑0，test_line_* 全量1904項失敗2（a3/c_countdown既有基準）。核心契約246/32/24未動。待 Nai 本機真卡庫重跑預期可疑0。

## Step273
模型訓練進度驗證（Nai 2026-12-15 要求改 UI 第5功能，線KO255）：新增 model_progress.py 固定 seed（20261215）基準評估——14 套主流確定性輪替配對（同配對交換先後手）、模型 vs 隨機/啟發式貪婪/凍結舊快照（model_backups 最新備份，無則明示跳過、可一鍵凍結目前模型為基準快照）、每對手局數 50/100/200/400 預設 200、指標勝-敗-和/勝率/Wilson 95%CI/和局率/均回合/先後攻勝率、結果 append data/model_progress_history.jsonl（含模型指紋時間/buffer 樣本/train 步數）與上次比對判讀進步/停滯/退步/首次基準（指紋相同判停滯、vs 快照 CI 完全離開 50% 優先、綜合分差門檻 ±3pp）。UI 第5頁新增評估區塊（一鍵評估背景執行+逐局進度、結果表格列高 42 不裁切、判讀框、歷史曲線框）。後端 policy 可注入，無 torch 以假模型驗證：新測試 test_line_ko255 15項 OK、synthetic 14套每對手50局（假模型=啟發式）150局23秒 vs隨機92%/vs啟發式46%、既有 UI 測試 step44/108_b2/114_c 42項 OK、test_line_* 全量1919項失敗2（a3/c_countdown既有基準）。核心契約246/32/24未動。待 Nai 本機真模型實跑首次基準（評估時勿同時跑沙盒）。

## Step274
第5頁模型下拉選單（Nai 2026-12-15 追問，線KP255）：模型進度驗證新增「被評估模型」與「對手快照模型」雙下拉，列出現役+model_backups 全部備份（名稱/時間/大小，來源 model_registry.list_model_options 含舊 .bak 慣例），預設現役 vs 最新備份；可選任一舊模型作主體或對手、對手可選「不比快照」、刷新模型清單按鈕（refresh_status/評估完成/凍結快照後自動刷新保留原選，凍結後自動選新快照為對手）。後端 model_progress 新增 list_model_choices，run_model_progress 支援 model_path/snapshot_path（None=預設、""=不比快照、指定缺檔明示失敗不默默換模型；預設對手排除主體本身防鏡像，鏡像對打明示註記）；紀錄/判讀框/表格列顯示主體與快照名稱。下拉最小高36/寬340+tooltip 防裁切，評估中停用選單。新測試 test_line_kp255 11項 OK（含指定主體/對手、預設現役vs最新備份、不比快照、缺檔明示、清單排序label），ko255 15項回歸 OK，test_line_* 全量1930項失敗2（a3/c_countdown既有基準；step114_c/108_b2 stub錯誤乾淨base同樣17/8項非本線引入）。核心契約246/32/24未動。

## Step275
主流牌組專用訓練環境（Nai 2026-12-15 要求試只有主流牌組訓練是否較強，線KQ255）：沙盒新增模式切換——一般（主流+變體演化淘汰，原行為）/主流專用（僅14套主流代表對打，無變體生成/無淘汰/不納入匯入牌組與主流勾選子集，名額設定不適用；樣本照入 buffer、CR/勝率照常統計）。兩模式獨立狀態檔（data/ladder_sandbox.json / data/ladder_sandbox_meta_only.json）互不污染，可各自續跑；污染名單進主流專用自動修剪非代表（封存紀錄）。UI 第6頁「訓練環境」下拉（保存還原、切換刷新對應排行榜、運行中鎖定），啟動/每輪/結束 log 明示模式。兩種模型強弱用第5頁固定 seed 評估比對（被評估/對手下拉選模型）。新測試 test_line_kq255 7項 OK。核心契約246/32/24未動。

## Step276
主流專用每套多副本（Nai 2026-12-15 截圖問14名太少，線KR255）：主流專用名額沿用每職業 AI 數量，平均分給該職業主流套牌作副本（每職業20名、每職業2套 -> 每套10副本、共140名，每輪局數與一般模式同量級）；牌組內容相同，id/名稱（原名、原名#2...）/CR/戰績各自獨立，無變體生成/無淘汰不變。舊14名狀態自動擴充副本且保留既有 CR/戰績，調小名額超額副本封存（roster_resize）、非代表仍修剪（meta_only_prune）；deduplicate_agents 對主流專用豁免（多副本刻意同指紋，存讀檔不誤刪，一般模式去重不變）。UI 第6頁提示/tooltip 明示副本換算（20名共140名）。新測試 test_line_kr255 6項 OK，kq255 斷言同步新名額語意。核心契約246/32/24未動。
## Step277
回放文字裁切再修＋主流專用現場推演配對（Nai 2026-12-15 截圖，線KS255）：現場推演結果框/回放明細/摘要/時間線框舊 setMaximumHeight(110/220) 硬上限，14px字+padding只容約4行，結果文5視覺行第5行裁一半+右滾輪；改依文件實際高度自動適高（_auto_fit_result_box，容得下不出滾輪、超上限才捲動、橫滾輪關、依框寬折行），下限容6行。回放彈窗訊息框固定80px+15px字只容3行，改104px+replayMessage QSS 14px容4行，固定1260x882無滾輪不回退。主流專用模式現場推演原未傳模式、讀一般狀態挑匯入牌組vs變體；改 run_showcase_game/run_sandbox_showcase 傳 sandbox_mode，meta_only 讀主流專用狀態檔且雙方只選14套主流代表（origin=representative，匯入/變體混入亦排除，選取匯入牌組配對時對手只選代表），一般模式維持原行為；摘要明示模式。新測試 test_line_ks255 9項 OK（適高/彈窗訊息/主流配對污染狀態/一般模式不變/UI傳模式），test_line_* 全量見 patch 回報。核心契約246/32/24未動。此環境無PyQt6，Qt實際渲染待Nai實機確認。
## Step278
幽冥中尉謝幕曲未觸發（Nai 2026-12-15 回放61-64步，線KT255）：62步幽冥中尉1/1戰鬥死亡未召喚、64步亡命者槍擊打死陽與月3/6+幽冥中尉墓地7->9召喚2/1連携+1正常。根因：謝幕曲召喚體失去謝幕曲（card_data分支剝除）死亡入已破壞池後，亡者召還拉回仍無謝幕曲（1/1）；區域變更應還原印刷能力。修 _restore_printed_identity：入池（已破壞/墓地身分）/亡者召還/已破壞池召喚/同名召喚還原覆寫本體effects/keywords+手牌增益身材還原；同型天陽使徒/庫倫特司/腐臭殭屍/幽冥中尉四卡循環全驗。61步左天命子彈1血攻夷蘇丹未死=障壁消耗、右側綠框=可攻擊提示非攻擊者，誤判；63步進化+2/+2加亡命者槍擊正常。附帶回放補障壁/沉默/不能被攻擊/抗能力破壞/必須指定/無視守護/光紋/不能進化標籤，信仰/紋章標籤不換行防信仰值截斷，彈窗底部訊息改精簡版（精選原因/動作/入場/變化）+112px不裁切。新測試 test_line_kt255 4項 OK，test_line_* 全量1956失敗2既有。核心契約246/32/24未動。此環境無PyQt6，Qt渲染待Nai實機確認；含此bug樣本的舊buffer是否隔離待Nai決定。

## Step279
主流專用排行榜按套牌彙總（Nai 2026-12-15 截圖前6名全 Midrange Abysscraft 副本「有點偏科」，線KU255）：後端 meta_deck_standings 依套牌彙總代表副本（平均/最高/最低 CR、副本數、總勝-敗-和/局數/總勝率，平均 CR 排序，副本明細附 copies，非代表不計）；UI 第6頁排行榜加檢視下拉（按套牌彙總/副本明細），主流專用預設彙總 14 套、一般模式維持原副本明細榜，模式切換重置預設檢視、手動切換不被自動刷新覆寫（程式設定守衛防遞迴），彙總列雙擊展開該套副本明細、切回明細看全部；彙總表沿用 9 欄換表頭、列高 42 文字不裁切。新測試 test_line_ku255 5項 OK。核心契約246/32/24未動。此環境無PyQt6，Qt渲染待Nai實機確認。
## Step280
弱勢牌組偏科分析（Nai 2026-12-15 主流專用截圖，線KV255）：Midrange Abyss勝率76%居首、Amulet Havencraft副本25-31%墊底、Spellboost Runecraft CR953。逐張核對兩弱套override全有覆寫、無needs_llm（陽光耳飾[近似]手牌指定啟發式定版），倒數/策動/謝幕曲/魔力增幅計數減費分支齊全，無漏編證據；牌組梯隊本身差（Abyss S Tier prior1.0、Spellboost B Tier prior0.22、Amulet護符22張慢速控制），且場上護符編碼列僅費用/倒數無身分特徵、board shaping護符僅計1，模型學護符時機與增幅留牌先天弱，屬模型/編碼問題非牌效bug。真bug：稽核synthetic卡名精確比對漏配「・/＆/&」差異，Spellboost 17/40、Abyss 23/40張變空效果（Amulet 0/40），synthetic統計失真；修load_synthetic_decks正規化比對，兩弱套空效果歸零。synthetic heuristic輪賽（合成數值非強度證據）Amulet 88.5%/Spellboost 30.8%/Abyss 34.6%，與真卡庫排序相反，證明synthetic不可判強弱。建議：主流專用續訓觀察、弱套加權採樣或針對性訓練、護符身分特徵需Nai核准改編碼（契約相關）。新測試 test_line_kv255 2項 OK。核心契約246/32/24未動。

## Step281
長線規劃強化（Nai 2026-12-15 授權，線KW255）：1)弱套加權採樣：指定護符主教/咒術巫師或勝率<40%且>=30局，預設2x夾[1,8]，設定檔data/sandbox_weak_deck_weight.json，逐方歸屬，log明示分布；修正PFSP壓低弱套樣本。2)護符身分編碼不擴維度：board護符列閒置21-23編身分雜湊/謝幕預覽類別/策動可用度，ITEM24/GLOBAL32/ACTION246不變；舊buffer該三維為0、模型可續訓漸進適應（語意新增，建議隔離舊buffer）。新測試kw255a12+kw255b4 OK，全量1979失敗2既有，稽核500局硬異常0可疑0。

## Step282
主流專用第1名構築顯示模式感知（Nai 2026-12-15 截圖，線KX255）：主流專用下「各職業第1名構築」仍顯示新變體3405，根因冠軍按鈕固定讀一般狀態檔。修：按鈕依訓練環境讀對應狀態、class_champions/format_class_champions 傳 sandbox_mode 且 meta_only 只挑14套主流代表（狀態污染/傳入污染冠軍亦過濾，標題明示無變體、不顯示母體/差異）；load_sandbox_leaderboard 冠軍依模式、匯入排名主流專用不顯示（UI隱藏表並明示不納入）；回放清單主流專用過濾含新變體舊回放；模式切換清冠軍框不殘留；結束摘要狀態檔路徑依模式。一般模式維持原行為。新測試 test_line_kx255 5項 OK。核心契約246/32/24未動。此環境無PyQt6，Qt渲染待Nai實機確認。
## Step283
監控警戒判讀（Nai 2026-12-15 截圖主流專用警戒，線KY255）：費用利用0.23-0.39/有牌空過0.31-0.39/平均17.9-20.9回合。synthetic14套364局基線實測啟發式0.59/0.051/6.0回合/滿PP空過0.012、隨機0.64/0.015/7.5，原門檻0.75/0.05/12連啟發式都過不了屬不可能門檻；校準一般0.50/0.10/14、主流專用0.45/0.12/16，Nai模型值校準後仍全警戒=真拖延（guard於10000步退火至0、37008步完全解除後學成保留）。修：guard保留下限GUARD_MIN=0.25（空過須3.75 logit邊際勝最佳有意義動作，強保留意圖仍可）、新增full_pp_pass_rate真閒置指標（T>=4滿PP空過，警戒>0.03）、training_health分模式門檻且ladder傳mode。新測試test_line_ky255 6項OK。核心契約246/32/24未動。

## Step284
吸血觸發時機（Nai 2026-12-15 截圖131-132步，線KZ255）：腐臭殭屍3/2攻表裡偵探5/6吸血，防禦方主戰者血14誤回復至18。官方術語表 Drain doesn't take effect when defending，吸血僅主動攻擊方造成傷害時回復；sim原線E20防禦反擊亦回復，推翻移除。攻擊方打從者/打主戰者吸血不變，能力傷害吸血Step212（Nai定版回復=攻擊力）不動，必殺防禦反擊不動。掃描全部吸血回復點僅此一處防禦觸發。新測試 test_line_kz255 4項（截圖重現/攻從者/攻主戰者/雙方吸血僅攻方），e20斷言同步。核心契約246/32/24未動。
143步怨靈2/1守護必殺判讀合法非bug：怨靈官方90051130為1/1疾馳，洛克塔入場僅召喚並給必殺，扭轉厄運紋章（回合結束墓地+2）與夷蘇丹紋章（回合結束破壞）皆不加攻；但死亡統籌人‧馬可米蘭在場時自己死者從者進場+1/+0突進守護並給敵主戰者1傷，故2/1守護必殺正確。無馬可米蘭時怨靈1/1必殺無守護，兩情境測試鎖定。

## Step285
信仰值未增加判讀（Nai 2026-12-15 截圖149-150步，線LA255）：天劍信仰值6，149策動神域物證抽牌證據1->0、150打出安穩的收藏家6費PP9->3召喚純真報童x2連攜31->34，信仰未增。官方天劍信仰（GameWith Yidmetra, Eld Sword/shadowverse.gg 10624120）：信仰值由0開始，自己以爆能強化使用卡片時+1；證據策動/連攜/召喚皆非爆能，不增加正確。掃四信仰（天槍進化/天劍爆能/天晶魔手進場/天書護符破壞）基本路徑皆正常；真漏觸發：爆能費已於出牌預覽總付，但enhance_played原只在爆能分支實際執行時分派，分支因融合素材不足/evolved_only/sequence未輪到被跳過時信仰與爆能監視紋章漏觸發，修為fanfare結算末補分派一次（重發入場曲不重複）。Nai定版一張爆能卡只+1（截圖32-33步純真報童爆能4信仰2->4為bug）：_dispatch_enhance_played以回合/連擊標記卡實例，同卡入場曲重發/複製體共用card_data不重複分派、不同卡各自+1、不依爆能金額/段數。新測試test_line_la255 9項 OK。核心契約246/32/24未動。
## Step286
淵底上校回合結束消失判讀合法非bug（Nai 2026-12-15 截圖167-168步，線LB255）：淵底上校10952110守護、謝幕曲隨機破壞1敵從者+回復主戰者2，無自毀/倒數；夷蘇丹忒VS茉爾契坎妲超進化紋章自己回合結束若場上有謝幕曲卡，隨機破壞自己1張謝幕曲卡與隨機敵方1張。場上僅淵底有謝幕曲（葛洛達特無）故必被破壞，謝幕曲回復血11->13、敵場空隨機破壞落空、扭轉厄運紋章墓地+2加淵底入墓+1合計27->30，截圖全對上。實跑重現+無謝幕曲不破壞+敵場有卡一併破壞，新測試test_line_lb255 3項OK。核心契約246/32/24未動。

## Step287
降費標示（Nai 2026-12-15 截圖167步，線LC255）：葛洛達特VS杰德標8費但PP4→2只付2，降費未標。快照手牌加original_cost/effective_cost/alt_form（cost保留印刷費相容），有效費以env._effective_cost以持有者狀態評估（含靜態動態減費，暫切active還原），動作/手牌/文字版標「2費（原8費・降費）」、增費對稱標示、舊快照不捏造。爆能門檻/總付照舊附加不衝突；結晶/激奏手牌標替代費、實際以替代形態打出標「2費・結晶（原6費）」不冒充本體，PP足本體不標替代。view playable改以有效費/替代費判定；動畫費用變化以有效費比對；UI手牌長標籤獨立一行卡名次行防裁切。新測試test_line_lc255 9項 OK。核心契約246/32/24未動，Qt渲染待Nai實機確認。
## Step288
進攻性獎勵（Nai 2026-12-15 明示「模型要有進攻性獎勵，不然互拖時間」，線LD255）：reward_system 新增逐動作 credit aggression_snapshot/aggression_breakdown/aggression_reward，夾 [-0.10,+0.15]。正：主戰者傷害 +0.012/點（上限0.08）、斬殺/場攻達斬殺線 +0.04、打進敵血<=5 +0.015、主動攻擊 +0.01、場攻差變化 ±0.004/點（上限±0.04）、用掉PP比例 +0.02。負：有牌空過 -(0.025+0.035*未用PP比)（第4回合前減半）、第11回合起結束回合拖延扣至-0.02；既有滿PP空過 PASS_PENALTY 0.02 保留。斬殺接近只在該動作造成傷害或場攻增加時給防刷分。value_target 新增 aggression 參數，勝局最差仍>0.6、敗局最好<=-0.6、和局-1基礎不變，總量不壓過勝負±1。三路一致：沙盒 shared_model（traj帶進攻值、非法招以空過計、metrics avg_aggression/face_damage_per_game、ladder監控log明示）、一般 module_4 單程序蒐集、針對性 parallel worker（targeted_training.py 本體未動，Step130範圍確認）。獎勵統計/摘要/機制提示含進攻分量。synthetic對比實測（14套各200局）：啟發式 avg_aggression +0.0237/決策、主戰者傷害28.2/局、空過率0.066、均5.9回合；隨機 +0.0219/27.4/0.015/7.1；消極80%空過 -0.0454/22.7/0.794/34.8回合，分離度約0.07/決策（合成數值，僅驗獎勵方向非強度）。新測試 test_line_ld255 9項OK，b28源碼斷言同步traj形狀；test_line_*全量2017項失敗2（a3/c_countdown既有基準）；step134一項失敗乾淨base對照同樣失敗非本線引入。稽核器synthetic500局硬異常0可疑0和局0。核心契約246/32/24未動。舊buffer樣本target無進攻分量，建議隔離舊buffer讓新獎勵乾淨入訓，模型不需重訓。
## Step289
算斬殺＋跨回合斬殺規劃（Nai 2026-12-15 明示模型要有算斬殺能力，線LE255）：新模組 lethal.py——lethal_estimate 解析上限（場攻×剩餘攻擊次數＋疾馳手牌＋直傷法術/入場曲＋進化/超進化增傷＋策動直傷，PP/格數約束，守護須先解 DP、無視守護穿透、突進解守護、必殺解守護）；find_lethal_line clone 實際 step 有界 DFS 證明本回合斬殺線（估計閘門 slack4 才搜尋）。推演貪婪 policy 與 Alt+S plan_turn_safe 有斬殺線優先首招並跳過搜尋、標示斬殺線步數；沙盒訓練 pi 一熱教首招，把握 +0.10/錯過 -0.15（value_target lethal_adjust 夾 ±0.15，pi 為主訊號），監控 lethal_opportunities/taken/missed。編碼不擴契約：board 從者列閒置維16=斬殺比、17=斬殺距離（我方當下估計、敵方 assume_turn 場攻威脅，空場無列承載為已知限制），舊 buffer 該二維為0可續訓。跨回合：two_turn_lethal_plan 手牌分配本回合/下回合（7費打7攻、8費再打8型；鋪場下回合攻擊、留牌下回合疾馳/直傷、PP+1、進化增傷兩回合一次、守護未解下回合粗扣），需求=敵血+對手預估回復——已知牌型逐卡回復值×剩餘張數（構築-已見）PP約束子集＋抽到機率＋場上吸血，未知牌型職業先驗（主教4/夢魘3/龍族2/其餘1，非官方粗估）；assess_two_turn_action 推進+0.05/錯過窗口-0.08，沙盒每回合只獎懲一次，Alt+S/推演選推進動作並標示兩回合規劃數字。新測試 test_line_le255 16項 OK。核心契約246/32/24未動。
## Step290
長線規劃/對手建模獎勵（Nai 2026-12-16 明示，線LF255）：新 opponent_model.py 以公開資訊（場面/血量/PP/EP、手牌與牌庫僅張數、墓地身分、已進場計數、自己手牌）+對手牌型先驗（整副構築組成）超幾何推估清場/單解/回復/直傷關鍵卡在手且下回合付得起機率（扣已公開見過張數、費用曲線到點才計），永不讀對手手牌/牌庫身分（測試鎖定換身分Φ不變），先驗未知機率歸零不捏造。戰略勢能Φ∈[-1,1]分量：清場風險（全壓小怪被清比例，分散站場降險）、單解風險、壓制逼解（場攻逼血且對手答案付不起/被逼交進化點加分）、斬殺窗口（對手預估打臉逼近血量扣分，守護/手牌回復緩解）、保留解牌（威脅到點有答案加分無答案扣分）、回復折損壓制。訓練獎勵取動作前後Φ差分夾±0.08（potential-based，同回合望遠鏡相加），沙盒/一般/針對性三路一致入 value_target strategic_bonus，總量不翻勝負（勝局最差0.57>敗局最好-0.57，和局-1不變）；沙盒監控新增 opp_model_bonus_avg。單解量級<3小ping不計先驗避免機率恆近1。synthetic14套先驗分類與30局隨機Φ分布實跑（平均-0.11、獎勵平均約0、單步絕對上限0.058）。新測試 test_line_lf255 11項 OK，b28來源斷言同步traj新欄位。核心契約246/32/24未動。注意與進攻獎勵/斬殺線整合時獎勵總量須再核不翻勝負。

## Step291
預測怎麼贏（Nai 2026-12-16 明示不只兩回合斬殺、重點預測怎麼才會贏，線LG255）：新增 win_planning.py——勝負關鍵因素（血差/場面攻血/手牌/牌庫/PP/EP/SEP/斬殺距離計對手預估回復/守護牆/對手下回合斬殺威脅，純公開資訊不偷看手牌）、啟發式勝率 logistic（rollout 地平線估值，標 heuristic 非校準）、融合勝率（模型 value 可套 calibration 校準+rollout 勝率+啟發式，加權明示來源）、校準報告（Brier/log loss/分箱）、蒙地卡羅 rollout 與 plan_win_path 候選動作排名（可選深度 shallow2回合/standard4/deep8、次數、時間預算 ms，明示完成數/耗時/逾時截斷，共同種子可重現，路徑摘要斬殺競速/場面壓制/資源戰/防守求生）。快速 rollout policy（斬殺打臉>最高費出牌>策動>進化>攻擊，+15% 探索）實測 synthetic 中盤 12-17ms/sim，啟發式一步前瞻 73ms/sim 太慢不作預設；standard 32 sims 約 405-538ms 在 800ms 預算內。Alt+S TacticalBrain.plan_win_path/plan_turn_safe(rollout_preset=) 可選啟用（預設不跑不增耗時），融合勝率與路徑摘要附首步。訓練輔助目標：shared_model 沙盒訓練加小權重（0.25）BCE 直接預測最終勝負（標籤由 target 正負推得，和局標0，buffer schema/架構/契約 246/32/24 不變，舊權重續訓），info 回 outcome_aux_loss/win_pred_brier。啟發式勝率 synthetic 24 局校準 Brier 0.0789（合成數值僅方向驗證）。新測試 test_line_lg255 12項 OK，稽核 synthetic 500局硬異常0可疑0。

## Step292
空過率降不下根因+論文+優秀設計融入（Nai 2026-12-16 截圖主流專用空過0.297-0.314/滿PP空過0.10-0.12/費用利用0.345-0.369/平均18.6-19.1回合/進攻獎勵-0.002~-0.004/guard0.25/37200步，線LH255）。根因四件：1)guard下限0.25只擋end logit未勝最佳有意義動作3.75者，空過率仍0.30表示end邊際已>3.75、entropy0.42已塌向結束回合，guard實際不觸發；2)罰分量級太小：滿PP空過合計約-0.08（PASS_PENALTY0.02+進攻-0.06），target clamp[-1,1]在勝負飽和時不可見，AWR batch標準化後權重比僅約1.17；3)AWR（Peng et al.2019 arXiv:1910.00177）為正權重加權BC，勝局空過被強化、敗局空過權重趨近0但永不反向壓低，雙方互拖時贏家空過照樣入訓；4)空過定義含合法保留（法術留解/不貿易），但滿PP空過0.11遠高啟發式基線0.012、費用利用0.35遠低啟發式0.59，真閒置為主。論文對照：Huang&Ontanon2022 invalid action masking（arXiv:2006.14171，masking優於罰分、罰分在動作空間大時失敗）；Ng,Harada&Russell1999 potential-based shaping不改最優策略（非potential罰分會改策略且量級難調）；DouZero ICML2021 action encoding+Deep Monte Carlo；PerfectDou PTIE完美資訊蒸餾critic；AlphaStar Nature2019 entity Transformer+pointer+模仿預訓+league+KL錨；ByteRL Hearthstone CoG2023 OSFP歷史對手混合+gamma1；MuZero Nature2020學模型規劃（本專案已有真sim，學模型收益低）；Welleck et al.2020 unlikelihood直接壓低負例機率；DeepSets Zaheer et al.2017置換不變但無跨實體關係。設計融入評估（成本/收益）：entity Transformer跨集合注意力（中成本/高收益，已實作adapter）、pointer action scoring（已有slot打分，維持）、auxiliary heads（已有勝負BCE/斬殺編碼，維持）、opponent modeling（已有LF255 Φ，維持）、search integration（已有lethal/win_planning rollout，維持）、curriculum（已有探索/guard退火，維持）、league PFSP（已有弱套加權/快照池，維持）、reward decomposition（已有進攻/斬殺/戰略分量，維持）、PTIE完美資訊critic（高成本/中收益，未做：需buffer存對手手牌特徵改schema）、OSFP歷史混合（中成本/中收益，未做：沙盒共用模型無歷史池）、模仿預訓heuristic BC（中成本/高收益候選，未做：需heuristic樣本管線，建議下一步）、MuZero學模型（高成本/低收益，不做）。實作三件不擴契約：1)真閒置條件masking——T>=4且（打臉攻擊合法，或滿PP未用且有攻擊/可鋪從者護符）時guard強制1遮罩結束回合、training_pi封頂0.05，法術留解/僅進化策動融合不擋，沙盒收集與貪婪推演接線，監控idle_pass_state_rate；2)AWR空過樣本降權0.25+有攻空過unlikelihood係數0.25（info回pass_unlikelihood/pass_sample_rate）；3)EntityAttentionAdapter——手牌9+我場5+敵場5共19token單層4head dim64跨集合自注意力+type embedding，輸出投影zero-init恆等殘差約19k參數，舊權重缺adapter鍵明示允許載入（函數不變漸進學），契約246/32/24與buffer schema不變。synthetic對比（14套140局、空過偏好logits end+5極端模型，僅驗機制非強度）：舊guard空過率0.994/滿PP0.916/費用利用0/平均37回合，新idle masking空過0.292/滿PP0.003/費用利用0.345/平均8.9回合；啟發式基線70局空過0.065/滿PP0.018/費用0.538/平均5.8回合。新測試test_line_lh255 11項OK。此環境無torch，adapter真前向與舊權重實載待Nai本機驗證；舊buffer空過樣本仍在，建議隔離buffer讓新行為乾淨入訓，模型不需重訓。

## Step293
論文機制再引入（Nai 2026-12-16 明示再看論文別愣著，線LI255）。評估排序：1)heuristic DAgger輔助（高收益/低中成本，不重開BC暖啟動，現模型已18萬次訓練、純BC有covariate shift，Ross,Gordon&Bagnell2011 DAgger在學習者到訪狀態查教師）；2)OSFP歷史對手PFSP混合（ByteRL Xi et al.2023 OSFP/AlphaStar PFSP，中成本，需沙盒多模型分組推論，未做）；3)auxiliary（已有勝負BCE/斬殺編碼，維持）；4)KL錨（AlphaStar/RL-DiL-piKL，錨BC或最佳checkpoint才有意義、錨現空過模型會鎖死，僅做小劑量trust-region版）；5)action encoding adapter（DouZero ICML2021，中成本，映射可重算性待驗，未做）；6)PTIE完美資訊critic（PerfectDou NeurIPS2022，最高上限但buffer schema2凍結為硬blocker，且AWR非線性權重下完美advantage會推向偷看才知好的動作，須完美critic蒸餾回不完美value再入AWR，未做待核准sidecar/線上版）；entropy bonus已有退火、單獨加可能攤平斬殺不加。實作兩件不擴契約/schema：1)DAgger教師糾正——沙盒收集時模型自己到達空過狀態（T>=4且有攻擊合法或可打從者/護符，僅法術留解不查）以beta=0.50退火至0.20下限（5萬步）查詢一步前瞻heuristic教師，教師非空過才糾正執行動作與樣本act、pi混教師一熱0.5；回放局不糾正（展示原行為）、斬殺線優先；監控teacher_queries/corrections/rate，ladder log明示。2)KL trust-region錨——每輪沙盒訓練凍結輪初權重副本，合法支撐KL(anchor||current)係數0.01防單輪64步漂移，info回kl_anchor_loss/coef，錨建立失敗明示coef0。synthetic實跑（14套28局、end logit+10極端空過模型、total_steps40000，僅驗機制）：教師開空過率0.297/費用利用0.274/教師查詢40糾正39/耗時4.5s，教師關0.317/0.256/3.9s，糾正樣本約4%且吞吐成本約+15%。另修entity adapter繞過池化：原池化重編碼原始矩陣，adapter只進slot head、trunk/value/misc結束回合看不到跨實體關係；改SetEncoder.pool_items池化adapter後向量，zero-init恆等舊函數不變。新測試test_line_li255 8項OK。稽核synthetic500局硬異常0可疑0和局0。核心契約246/32/24與buffer schema2未動，舊模型續訓不需重訓；此環境無torch，KL錨真前向待Nai本機驗證。

## Step294
增幅巫逐張稽核（Nai 2026-12-16 問增幅巫卡是不是有bug、勝率38.1%墊底，線LJ255）：官方CardList cht/ja原文對照+實跑14種牌表與指定內魔力增幅15張（14種+暴風重印）。結論牌效無bug：大遊戲倒數5同費觸發-1/謝幕抽2、理想鄉證據1策動抽1證據-1/消失回血2、琳庫露紋章同名進場敵上限-2/超進化加10張、智慧抽1、暴風X=2+增幅、解謎召喚物證/策動後隨機3傷、相承三模式啟發式擇優（已知近似非模型自選）、和睦回2+全手增幅（法術本身+效果共2次正確）、審問物證+紋章三段3傷/回2/EP+1移除、琪可魔彈x2/進化馬納歷亞法術-1/超進化紋章打臉1（超進化同時觸發進化分支官方Step75）、鋼鐵抽2/X>=5回血2/PP回2為原文獨立句無條件、歡悅增幅-1費入場抽2敵抽1、恩愛X10蒼奏之四/X20宏大的回歸生成身分正確、鴉良增幅-1費入場10傷進化變身壯麗大神隼4/4疾馳。增幅計數/減費下限0/法術才增幅（從者護符策動不增）/生成法術增幅皆正確；指定內其餘增幅卡（閃光/狂焰compile解析/操符師/俳句/魔法書/自然恩惠/災厄/造鑰/霏凜）實跑正常。真弱點僅編碼：手牌增幅維sb/10於10飽和，恩愛10/20門檻模型分不出，改sb/20同維度（契約246/32/24未動，舊buffer建議隔離、模型續訓）。墊底主因仍牌組B Tier+長horizon，非牌效漏編。新測試test_line_lj255 4項OK、c33期望同步；全量2088失敗2既有基準；稽核synthetic500硬異常0可疑0和局0。

## Step295
護符bug稽核（Nai 2026-12-16 明示順便修護符bug，線LK255）：護符主教牌表16種逐張對官方CardList cht原文（實抓16/16）+實跑牌效全正確（倒數/策動/謝幕曲/結晶/天書信仰/破壞觸發）；指定內護符通用機制（倒數遞減/歸零破壞、策動次數重置、消失vs破壞、滿場5格、領袖區上限5含信仰）實跑正確。真bug兩組已修：1)白銀巴哈姆特模式選擇_evaluate_state不計護符/紋章，模式2/3恆同分取模式1，修護符/紋章/信仰值計值（信仰不計紋章值，官方Q&A模式3信仰不消失）；2)結晶/激奏替代形態身分洩漏——回手仍1費倒數護符可無限重打、已破壞池/複製/召喚/洗回皆洩漏替代身分，修_restore_alt_form於回手/入池/墓地/複製/印刷還原時還原原從者卡。未知未改：海蝕策動無敵從者可否發動、結晶used_costs記2非5、監獄謝幕曲與瞬念召喚順序（瞬念不在牌表）。新測試lk255 16+lk255b 18項OK；全量失敗2既有基準；稽核synthetic500硬異常0可疑0和局0。契約246/32/24未動。

## Step296
後攻+PP顯示（Nai 2026-12-16 截圖回放後攻PP1/6、+PP沒寫出來，線LL255）：根因快照snapshot_env未存extra_pp_used、view/UI主戰者列無BPP標示。修：快照後攻存extra_pp_used兩段（T<=5/T>=6，先攻None不誤標、舊env/舊快照無資料不捏造）、sandbox_replay.extra_pp_label產生「+PP可用（剩N）/+PP已用（後段剩1）/+PP已用」、文字版_snapshot_lines與view extra_pp_label、control_panel主戰者列PP分數後顯示、變化行BPP使用明示。新測試test_line_ll255 5項OK。Qt實際渲染待Nai實機確認不裁切。契約246/32/24未動。
## Step297
被斬殺機率評估（Nai 2026-12-16 明示除算斬殺還要評估自己被斬殺機率；截圖57-58步敵場5/6超進化+5/4+1/1+5/1總攻16、我血10只換一隻結束回合PP剩2下回合被斬，線LM255）：opponent_model 新增 opponent_lethal_probability——公開場攻實例/策動/進化超進化增傷/紋章與回合起訖觸發/謝幕（撞守護必死確定、其餘期望0.3）為確定傷害，手牌直傷/疾馳/突進解守護/入場曲/爆能變體/進化分支以牌型先驗（單副或belief後驗加權混合）扣已公開見過張數，對未見池（手牌+牌庫僅張數）多元超幾何分布，逐組成在PP（含後攻額外PP段）/場上格數/守護吸收約束下求最大打臉；永不讀對手手牌/牌庫身分（測試鎖定換身分機率不變），先驗未知只計公開下界明示。兩回合累計 probability_two_turns/expected_damage_two_turns：場攻/策動/紋章各兩回合、抽牌兩張、鋪場從者再下回合攻擊、進化增傷只計一次、謝幕期望，給期望值與斬殺機率不只場攻。獎勵：threat_assessment lethal_risk改真機率+期望邊際（機率飽和1時解一隻/鋪守護/回復仍有梯度），高被斬機率時保留解牌加分折減（解場不被懲罰），missed_defense——已輪到對手、剩餘PP可打防守牌或有未用攻擊者可換怪卻留場攻>=血量/高機率結束回合，Φ另扣0.20×風險，戰略獎勵夾±0.08不翻勝負。手牌回復未打出不算防禦（對手先攻）。Alt+S plan_turn_safe以belief後驗前5構築混合先驗標示被斬機率（規劃前->後，含兩回合累計），last_opp_lethal；win_planning關鍵因素/路徑摘要含被斬機率；推演貪婪policy被斬機率>=0.7且有動作降機率>=0.2或期望傷害>=3時優先防守；沙盒監控opp_lethal_prob_avg與ladder log明示。效能：相關牌型>枚舉閘門改DP標量近似、子集求解貪婪模式，最壞合成12型手9約1ms/次。新測試test_line_lm255 19項OK，lf255舊測試前提同步（額外PP/手牌回復不算防禦）。契約246/32/24未動。
## Step298
融合規則定版+資源獎懲（Nai 2026-12-16 截圖回合1 Sephie痴迷才女同回合融合3張手牌只剩自己，線LN255）。Nai定版：一張卡一回合只能融合一次、融合只能自己回合。sim修：卡標記_fused_turn=(turn,active)識別玩家回合，_fusion_legal同時擋非自己回合與同卡同回合第二次（masking與step/_do_fusion雙擋，skip_validation旁路step亦拒絕回False不消耗素材）；效果fuse action_type同受限制（非自己回合/已融過不消耗素材，一次效果融多張屬同一次照常，先標記再結算擋hand_fusion巢狀再融）；同名不同實例各自一次、下一自己回合可再融。掃override融合卡10種（才女/瑟霏/破滅怪臂/極惡羈押/朗班契/未來核/過往核/進攻創造物/堡壘創造物/破滅α）：可融者第一次成功第二次legal=False，核類unusable本不可作融合目標。h8舊測試同回合融β+γ變Ω與定版衝突，改同回合第二次被擋、下一回合融γ變身。連融根因：融合免費、痴迷才女hand_fusion無即時分支（僅fused>=1超進化吸血未來收益）、meaningful_actions原含融合使guard遮罩結束回合逼模型以融合代替空過、手牌資源無價格。修三件：1)meaningful排除融合（僅融合可動可結束回合，策動維持meaningful，pass_sample_flags同步）；2)reward_system fusion_assessment逐融合計素材價值（費用/身材/效果，變身留手核折減）/即時收益（召喚/抽牌/傷害/變身，瑟霏付費段PP不足不發收益歸零）/門檻解鎖折現/手牌耗盡（融後剩<=1重扣）/前期低收益，adjust夾[-0.12,+0.06]入value_target fusion_adjust，沙盒/一般/針對性三路traj一致，監控fusion_actions/wasteful_fusions_masked/fusion_adjust_avg與ladder log明示；3)無即時收益且adjust<=-0.055浪費融合masking（沙盒收集pi/動作與貪婪推演，斬殺線覆蓋優先保留關鍵融合，便宜素材融瑟霏召喚不遮）。新測試test_line_ln255 9項OK（同卡第二次masking/step拒絕、下一回合可融、非自己回合擋、同名實例、效果fuse、才女/瑟霏評估、masking、clamp），model_b meaningful期望同步，b28 traj斷言同步。契約246/32/24未擴，舊buffer含連融樣本建議隔離、模型可續訓。
## Step299
依對手牌算多回合傷害曲線（Nai 2026-12-16 明示「不只要兩回合，要根據對手的牌去算」，線LO255）：opponent_model opponent_lethal_probability 擴充 curve 逐對手回合（offset/opp_turn/PP/手牌張數/累計斬殺機率/累計期望傷害/該回合期望增量/確定與最大累計傷害），horizon 依牌型節奏自適應（至少4、延伸至超進化到點/關鍵卡費用曲線到點/護符倒數到期/增幅融合門檻估計到點、封頂6，可指定1-8）；probability_horizon/expected_damage_horizon/lethal_window_offset 新欄位，probability（下回合）/probability_two_turns 相容保留。每回合含 PP 成長與後攻額外 PP 兩段各一次、pp_lock 只扣首個未來回合、抽牌、場攻逐回合再攻（本回合突進次回合可打臉）、策動逐回合（已策動首回合不可用）、紋章/回合起訖重複、進化超進化到點、鋪場/疾馳依最早可打回合計攻擊次數、手牌組成以牌型先驗扣已見張數多元超幾何（永不讀對手手牌/牌庫身分）。牌型節奏：增幅減費與增幅門檻直傷依先驗法術占比估增幅率、融合門檻依公開 fusion_count+先驗融合卡占比估累計、融合召喚 setup 攻擊、手牌護符倒數到期謝幕依打出回合計。獎勵：threat_assessment lethal_risk 改多回合折扣曲線風險（權重1/0.78/0.60/0.46...），提前解場/回復/守護降低整條曲線得獎勵；missed_defense 觸發含多回合累計>=0.85，保留解牌折減含 horizon 機率；戰略獎勵夾±0.08不翻勝負。確定斬殺期望以手牌潛在機率加權近似防枚舉拖垮沙盒。Alt+S 標示多回合曲線 T+1..T+N 機率與該回合期望傷；win_planning 關鍵因素/勝率/路徑摘要含 horizon 機率與斬殺窗口；推演貪婪防守觸發含 horizon>=0.9 且 drop 計 horizon 降幅；沙盒監控 opp_lethal_curve_avg 與 ladder log「多回合被斬」明示。新測試 test_line_lo255 11項OK。契約246/32/24未擴。曲線為對手不被干擾上限估計（我方未來回合解場/回復未建模，折扣反映不確定性），Qt/Alt+S 標示不裁切待實機確認。
## Step300
AlphaGo/AlphaZero設計評估+混合式搜尋蒸餾（Nai 2026-12-16 問是否全部改AlphaGo訓練與設計，線LP255）。論文：AlphaGo Nature2016 SL policy+RL policy+value+rollout MCTS；AlphaZero Nature2018單網路policy/value、PUCT（Q+cP√N/(1+N)）、Dirichlet根噪聲、溫度採樣、visit分布蒸餾+勝負MSE、800 sims/步；MuZero Nature2020學latent dynamics（本專案已有真sim，學模型收益低且原版不適不完美資訊/隨機）。結論不全改：SV不完美資訊（對手手牌未知）、隨機抽牌/效果、246動作含目標槽、回合內多動作、沙盒700AI吞吐需求，每決策800 sims成本約現行數百倍且完美資訊假設不成立；現有已含AlphaZero多數零件（ISMCTS PUCT/Dirichlet/溫度/FPU於一般訓練與Alt+S、policy/value雙頭、entity adapter、DAgger、KL錨、league/弱套加權）。缺口是沙盒長跑只用模型先驗+AWR，搜尋改進未進樣本。實作混合式：新alphazero_search.py決定化PUCT（對手未見池=牌型先驗扣公開墓地/場上已見，永不讀對手手牌身分；2樹x24 sims、Dirichlet根噪聲、FPU0.2、和局-1對稱回傳），沙盒collect抽樣0.5%狀態（T>=3、meaningful>=3、非斬殺線、非回放、每輪上限128次）搜尋，visit分布經idle/浪費融合mask後混入pi 0.5並執行搜尋動作（前30步依分布採樣、之後argmax），搜尋套用時跳過DAgger教師，監控search_distill_queries/applied/changed/failed/sims/ms與ladder log明示。synthetic實跑（28局、空過偏好logits）：搜尋關10.94s，預設開11.68s（抽樣未觸發）；強制率5%上限32實測套用14次改招12次、搜尋耗時1173.7ms（約84ms/次，合成CPU零evaluator，僅成本方向非強度）。新測試test_line_lp255 4項OK。契約246/32/24與buffer schema2未動，舊模型續訓；真模型搜尋成本待Nai本機監控search_distill_ms。

## Step301
可刪稽核（線LR255，Nai問有沒有可刪不重要東西）：57模組全有引用、未用import 0、不可達碼0、md5重複檔0、追蹤pyc/bak/tmp/log/npz/pt 0。僅刪2確定死函數：compile_effects_llm._kw_filter_kwargs（巢狀定義零呼叫）、module_6_overlay.set_tracker_visible（零呼叫，toggle_tracker為實際路徑）。不刪清單：631測試檔（231 step+385 line，含既有失敗基準，刪了失去回歸守衛）、effects_inventory/corpus.json（測試引用）、8個.bat（本機入口）、STATUS.md 154KB（歷史摘要）、pending patch 335份6.8MB與worktree 311個（本機外，含未核准E254/W254與已merge線備份，刪前需Nai確認，建議已merge線patch/worktree整批清）。契約246/32/24未動。 另修 main 殘留衝突標記 ladder_sandbox.py（Step300 整合漏刪 ## Step302
打牌模型設計參考（Nai 2026-12-16 明示多看論文擴大查證附出處，線LQ255）。文獻對照：DouZero（Zha et al. ICML2021, arXiv:2106.06135）Deep Monte Carlo+動作卡牌矩陣編碼不靠固定動作ID；PerfectDou（Yang et al. NeurIPS2022, arXiv:2203.16406）PTIE特權critic訓練看全域資訊、actor推論不看，最高上限但需privileged sidecar改buffer schema凍結未做待核准；Suphx（Li et al. 2020, arXiv:2003.13590）oracle guiding逐漸dropout隱藏特徵+global reward prediction+pMCPA，oracle餵actor轉換期易崩不如PTIE乾淨、GRP為多局總獎勵分配單局已有potential shaping對應；ByteRL Hearthstone（Xi et al. CoG2023, arXiv:2303.05197）OSFP歷史策略混合逼近Nash+V-trace/UPGO+gamma1+hero隔離，後續Haluska&Schmid ALA2024（arXiv:2404.16689）實證其策略可被best response剋制、只看self-play勝率不夠；早期Hearthstone agent（Swiechowski et al. CIG2018 arXiv:1808.04794 MCTS+監督value/policy引導；Choe CoG2019 DAG狀態抽象+sparse sampling處理隨機分支，現有ISMCTS已涵蓋大半、DAG transposition待補）；Libratus（Brown&Sandholm Science2018）MCCFR blueprint+nested subgame solving+self-improvement、Pluribus（Science2019）blueprint+depth-limited search多continuation strategies、ReBeL（Brown et al. NeurIPS2020 arXiv:2007.13544）public belief state+CFR-D，完整PBS對SV私有手牌組合不可行、現有決定化PUCT蒸餾已涵蓋；Bridge NooK（NukkAI 2022，DataCraft報告）符號約束+機率推斷+對手策略模仿+AlphaMu變體搜尋（Cazenave&Ventos MCS2020/CoG2021，處理PIMC strategy fusion/non-locality），可抄likelihood-weighted determinization待補；MTG candidate-scoring/pointer+card embedding（XMage RL等）動作評分綁實際卡牌目標；Shadowverse官方AI無論文細節公開不據此抄。實作最高收益兩件不擴契約：1)DouZero/MTG action-encoding殘差頭——新action_features.py把246動作映射(來源實體,目標實體,動作類型)描述子，特徵79維（type one-hot+來源/目標item24+目標kind+互動16：費用-PP/PP利用比/攻-目標血/打臉斬殺/交換擊殺存活旗標等）由既有GLOBAL32/ITEM24重算，module_4_brain ActionFeatureAdapter（79->48->1約3.9k參數）zero-init輸出層殘差加回logits，舊權重缺action_adapter鍵明示允許載入初始函數不變，槽位置換不變性測試鎖定；2)ByteRL OSFP歷史對手混合——快照池data/osfp_pool/上限8張、每>=512訓練步且指紋不同存一張，沙盒35%對局一方用歷史模型（分組batch推論維持吞吐、回放局不分配），歷史方決策不入buffer只訓當前模型面對歷史對手、搜尋蒸餾/DAgger只作用當前方，監控osfp_games/pool_size與ladder log明示，池空明示全當前互打不假裝，注入evaluator測試口徑不載歷史模型。3)loss對齊包——沙盒policy log-softmax改合法支撐遮罩（pi>0∪{act}）與推論argmax一致、補pi蒸餾CE係數0.15（搜尋/教師/斬殺改進分布不再只剩換act，零新參數）；load_checkpoint補zero-init adapter缺鍵。另修兩處既有bug：main ladder_sandbox.py殘留Step300衝突標記致SyntaxError沙盒import即死；shared_model traj欄位聯集遺失fusion_adjust（_last[11:]丟index10，融合獎懲從未入target）。新測試test_line_lq255 8項OK。契約246/32/24與buffer schema2未動，舊模型續訓；此環境無torch，adapter真前向與舊權重實載待Nai本機驗證。下一步候選：PTIE特權critic（待核准sidecar）、public-history encoder、likelihood-weighted determinization、DAG transposition。

## Step303
效能優化稽核（Nai 2026-12-16 明示看有沒有可以優化的東西，線LS255）：profile 沙盒收集/訓練/推演熱點，最大熱點為 opponent_model threat_assessment（沙盒每決策算兩次 Φ）：_max_face_damage 原 <=12 選項全子集枚舉 4096 子集×進化指派×_face_after_wards，synthetic 真 override 慢狀態單次 threat 實測 5.53s、沙盒 4 局 >60s 未完。改 exact branch-and-bound（同組互斥遞迴+上界剪枝，選項預轉 tuple、遞迴增量 direct/buff、無守護葉公式、進化候選同型去重）+_face_after_wards 跨呼叫快取（鍵正規化、容量 8192），結果與舊枚舉逐值相同（隨機 400 案例對照舊實作 0 不符、慢狀態 phi 不變），單次 threat 5.53s->0.13-0.25s（約 20-40 倍，含/不含 cProfile）。其餘確定收益：meaningful_actions 向量化（flatnonzero 取代逐格 numpy 純量索引）且沙盒迴圈每決策只算一次共用；buffer _validate_arrays 免全陣列 astype(float32) 複製（65536 筆 539ms->約 360ms/次，pi 列和 float32 累加精度不變）；_play_cost_preview 爆能段門檻以 id(branches) 快取、mask 逐手牌 preview 只算一次供 _alt_form 共用；lethal branch 直傷/增益掃描以 id(branches)+triggers 快取（encode lethal_estimate cumtime 約 -15%）。micro 基準（synthetic 中盤）：mask 約 89us、clone 約 98us、encode 約 182us、meaningful 約 9us（已多輪優化、無確定大收益不硬改）。新測試 test_line_ls255 5項OK（含隨機等價對照）。契約246/32/24與buffer schema2未動，語意不變、舊模型/buffer續用；真模型 batch 推論成本待 Nai 本機監控。另修 main ladder_sandbox 整合殘留衝突標記（======= 行致沙盒 import 即 SyntaxError、監控 log 行遺失），還原監控行含多回合被斬/搜尋蒸餾/OSFP/融合欄位。

## Step304
likelihood-weighted determinization（Nai 2026-12-16 明示繼續/多看論文/直接改提升模型表現，線LT255）：alphazero_search 新增 determinization_weights/weighted_pool_order/fill_hidden_pool，決定化切對手手牌/牌庫由均勻 shuffle 改公開證據似然加權（Efraimidis-Spirakis 無放回）：費用<=對手 max_pp 早可打未打似然隨可打回合遞減、同名已公開打出再降，費用>max_pp 打不出必然保留似然遞增，權重夾[0.25,4.0]防過度自信，費用未知/max_pp<=0 退回均勻1.0不捏造；證據只讀公開欄位（max_pp/墓地/場上），永不讀對手手牌/牌庫身分。alphazero PUCT 與 ISMCTS（module_4 _DeterminizedTree）共用同一入口。另修既有洩漏：先驗/pool 不足時舊版以對手實際手牌+牌庫身分補齊，改池內 bootstrap/unknown_hand 佔位（費用 max_pp+2 公開下界）補齊保張數。新測試 test_line_lt255 9項OK（含換身分權重/決定化逐值不變、先驗全缺不洩漏、加權統計、決定化手牌費用偏高整合）；test_line_* 全量 2192 項僅既有基準 a3/c_countdown 2 失敗、無新回歸；稽核器 synthetic 500 局硬異常0/可疑0/和局0。契約246/32/24與buffer schema未動、零新參數、舊模型續訓；此環境無 torch，ISMCTS 真前向與真模型搜尋成本待 Nai 本機驗證。DAG transposition 評估未同批做：節點現以動作路徑為鍵，轉置需全狀態雜湊（含牌庫序/rng 未來）每節點 clone+hash 成本與值平均語意變更風險高，列下一步候選；known_hand_tokens 在 belief pool 前置但樹內仍可能切入牌庫，同列下一步。
## Step305
DAG transposition 評估+evaluator 快取（Nai 2026-12-16 明示繼續/多看論文/看有沒有可以優化的東西，線LU255、未上 main，等核准）：結論不做全狀態 DAG，量測證據（synthetic 中盤、非真卡庫）：全狀態 key 須涵蓋 env 全部 __slots__（雙方手牌/牌庫序含決定化、場上實體全欄位、紋章/信仰、PP/EP/SEP、回合/連擊等計數、墓地/已破壞池、歷史計數、rng 未來），通用 freeze 每節點 1.15-2.36ms，比 encode 約 0.19ms/clone 約 0.06-0.10ms 貴一個數量級；轉置命中生產設定 24 sims x 2 樹 0/48、128 sims 0/256、512 sims 僅 2/1024——key 含 rng（不含則決定化隨機未來不同、共用節點值平均不健全）與場上順序時不同路徑幾乎永不全等，成本遠高於收益，硬做是負優化。改做安全等價版：alphazero_search evaluator 結果快取，key=encode_structured_state 輸出精確 bytes（shape/dtype/bytes 逐位元，-0.0/NaN 差異只 miss 不誤命中），evaluator 是編碼狀態純函式（make_torch_evaluator 只吃編碼 tuple）故同 key 必同 logits/value、逐值等價；encode 忽略欄位（對手手牌身分/牌庫序/rng/墓地身分）不同但編碼相同時命中安全，合法遮罩與 Dirichlet 根噪聲仍逐節點照常計算/抽取，pi/value/rng 消耗與無快取逐值相同（測試鎖定，含 evaluator 重用輸出緩衝時存 copy 防覆寫）。快取跨決定化樹共用（跨樹根編碼恆重複）、僅存活單次 search_policy 呼叫（權重更新不跨呼叫污染）、容量上限 4096 條、info 明示 eval_cache_hits/misses、eval_cache=False 可關閉 A/B。量測（synthetic 8 種子中盤）：編碼層重複葉展開 24.5-25.5%（24/128 sims），實作後 evaluator 呼叫 384->304（-20.8%，hits 80），key 建構約 2.1us；wall 零延遲假 evaluator 267->246ms、1ms 假前向 660->575ms（真 NN 前向成本此環境無 torch 未知，待本機 search_distill_ms 對照，收益隨前向成本放大）。新測試 test_line_lu255 7項OK（key 對編碼欄位敏感/對未編碼欄位不變、攻擊順序轉置同 key、快取開關 pi/value 逐值等價+呼叫數下降、緩衝重用、容量上限、合法性）；test_line_* 全量 2199 項僅既有基準 a3/c_countdown 2 失敗、無新回歸。契約246/32/24與buffer schema未動、零新參數、舊模型續訓。下一步候選維持：PTIE特權critic（待核准sidecar）、public-history encoder、known_hand_tokens 樹內切牌庫。

## Step306
整合完整性守門（Nai 2026-12-16 明示繼續/看有沒有可以優化的東西，線LV255、未上 main，等核准）：背景是 ladder_sandbox.py 曾兩次帶 merge 衝突標記進 main、SyntaxError 等啟動沙盒才爆。base bb9d2b4 稽核實測：全 repo 763 追蹤檔零衝突標記、694 個 .py ast 語法全過、關鍵入口模組 import smoke 全過（此環境無 torch、main.py 需真 PyQt6 未驗 import，僅 ast）。新測試 test_line_lv255 8項：全追蹤文字檔掃行首衝突標記（開/閉/diff3 base；等號分隔線僅同檔有開/閉標記時才算，避免誤報 Markdown setext 標題與字串分隔線，.py 裸等號線由語法檢查抓；8 字元以上裝飾線不誤報）、全 .py ast 解析一次列所有壞檔、14 個入口模組（ladder_sandbox/module_2_simulator/alphazero_search/invariant_audit/sandbox_replay/shared_model/lethal/win_planning/config/startup_check/launcher/control_panel/targeted_training/league_training）子行程 import smoke（stub cv2/httpx/imagehash/keyboard/PyQt6/pydantic）。守門有效性實測：注入衝突標記檔後標記與語法兩項皆紅、移除後綠。test_line_* 全量 2207 項（2199+8）僅既有基準 a3/c_countdown 2 失敗、無新回歸；invariant_audit synthetic 500 局硬異常0/可疑0。契約246/32/24與buffer schema未動、零牌效/規則改動、零新參數。往後 merge 殘留標記會在跑 test_line_lv255 時就紅，不必等啟動沙盒。

## Step307
停止沙盒無效修復（Nai 2026-12-16 截圖主流專用第265輪累計112844局按停止都不停止、速度0，線LW255）：根因模型模式一批 model_batch*2=128 局 lockstep，play_model_games_batched 未接 should_stop，整批打完（每決策含 threat 評估）才在局間看停止旗標；spawn 貪婪 pool.map 同型整批等待；停止後仍跑本輪參數更新。修：shared_model play_model_games_batched 新增 should_stop 逐 lockstep 決策檢查（批首+逐局），停止時未完成局 results 留 None 不計、已完成局與其訓練樣本照回，回傳 stopped/completed_games/abandoned_games；ladder run_round 傳入旗標、部分結果只套用已完成局 CR/局數保存進度、log 明示未完成局數，停止時樣本照存 buffer 但跳過參數更新快速結束；spawn pool 改 apply_async 輪詢（0.05s），停止即 terminate、已完成局照計；UI 停止文案改「目前決策批次結束後停止（未完成局不計）」。新測試 test_line_lw255 4項OK（批中停止快速回傳部分結果、立即停止零局、未停止全完成、ladder 接線）；test_line_* 全量 2211 項僅既有基準 a3/c_countdown 2 失敗；稽核器 synthetic 500 局硬異常0/可疑0/和局0。契約246/32/24未動、舊模型續訓；Qt 實機停止響應待 Nai pull 後確認。本機暫時處置：舊版按停止須等整批128局打完（可達數分鐘以上），急停可直接關閉 UI 程序，進度以每輪 checkpoint 為準、半輪未存局數遺失但模型/buffer 不壞。
## Step308
低CR配對多樣性（Nai 2026-12-16 發現有些牌組1200分以下、擔心全是同一套打同一套，線LX255）：實測舊配對（線性CR差+同原型罰30+立即重賽60、CR高者先選、候選視窗48）14套x10副本套牌均分1050..1750時鏡像約9-12%、平均CR差約18、低CR(<1200)對手只來自最弱約5套；單套墊底1050 vs 其餘1450+時該套30/30全鏡像——弱套樣本無跨套牌訊號，確有問題。論文：AlphaStar league/PFSP（Vinyals et al. Nature2019）以勝率權重選對手保學習訊號、避免只打必勝必敗；ByteRL OSFP（Xi et al. CoG2023 arXiv:2303.05197）歷史策略混合保多樣性；純Elo分層（Pommerman population self-play arXiv:2407.00662）只保挑戰一致、不保套牌多樣。修 ladder_sandbox pair_agents/schedule_round：CR差改軟上限140*(1-exp(-diff/90))（近分仍優先、遠分不無限貴）、同原型懲罰30->160（鏡像只在無選擇時）、本輪同套牌matchup重複罰12/次封頂3、候選視窗加尾端跨層抽樣16、每3子輪1次diverse配對（隨機順序選人+跨CR候選抽樣+CR成本5折）。修後實測同場景：鏡像約1%、平均CR差約55（非全隨機）、低CR對手套牌種類10-12套；單套墊底鏡像局<半數、對手11-13套；700名gauss150平均CR差約11（step69門檻60內）。新測試test_line_lx255 4項OK；test_line_*全量2215項僅既有基準a3/c_countdown 2失敗；稽核器synthetic500局硬異常0可疑0和局0。契約246/32/24未動、舊模型/buffer續用；CR分數本身不變、僅配對分布改，排行榜CR跨版本可比性略降（對手組成變多樣，Elo更新已計分差）。
## Step309
只清CR保留模型/buffer（Nai選「清CR分數，模型保留」，線LY255）：舊「重設AI牌組+清變體」（reset_all_agent_decks）實際刪除沙盒訓練buffer（data/sandbox_training_buffer.npz）、回放、全部變體牌表與meta variants條目、兩模式狀態檔與log，超出只清分數授權，不可拿來清CR。新ladder_sandbox.reset_cr_only(base_dir,sandbox_mode)：只改指定模式狀態檔（meta_only=META_ONLY_STATE_REL、general=STATE_REL），全體CR回1500、games/wins/losses/draws/first_games/first_wins/vs_class歸零（淘汰保護min_games重新起算）、eliminated清空；保留名單/牌組/副本/baselines/agents_per_class/next_agent_seq/shared_model與round/total_games/history（累計是模型實際訓練量，清掉誤導排行榜與速度推算；無邏輯依賴total_games等於現役個人局數總和，淘汰/填補後本就不等）。絕不動模型檔/buffer/回放/變體/另一模式；狀態不存在明示無需重置不建檔、損壞明示未動不覆寫；寫前複製備份<狀態檔>.bak-cr-<時間戳>（不用archive_state搬移封存，複製保留原檔至原子寫入成功，備份失敗中止不寫），save_state tmp+replace原子寫入後重讀驗證，失敗以備份還原不半清。UI沙盒控制列「重設AI牌組+清變體」旁新增「只清CR（保留模型/buffer）」按鈕，確認對話框/兩段式確認文案明示只清目前模式CR與個人戰績、保留模型/buffer/牌組/變體/回放，運行中拒絕，模式傳_selected_sandbox_mode()；並修_on_reset_sandbox（重置沙盒）原未傳sandbox_mode、meta_only下封存錯模式狀態檔，改傳目前模式。新測試test_line_ly255 10項OK（兩模式隔離、假buffer/模型/變體/回放/另一模式位元組不變、備份內容等原檔、缺檔/損壞/備份失敗/寫入失敗不半清、UI兩段式確認/運行拒絕/重置沙盒封存正確模式）；test_line_*全量2225項僅既有基準a3/c_countdown 2失敗；稽核器synthetic500局硬異常0可疑0和局0。契約246/32/24與buffer schema未動。待實機：Qt按鈕文字不裁切與確認對話框、停沙盒後按只清CR見全體1500且buffer/模型未動。

## Step310
沙盒跑了沒局數修復（Nai 2026-12-16 截圖主流專用第0輪累計0局、速度0、140AI、已停止半輪保存，線LZ255）：根因非停止誤觸、非OSFP/搜尋蒸餾主因，而是吞吐+進度不可見。主流專用140名每輪420局，模型批次128併發、首批256局；每決策 threat_assessment 算兩次（Φ前/後），opponent_lethal_probability 多回合曲線6回合各做多元超幾何枚舉（閘門4000向量×_max_face_damage），synthetic實測 threat平均48ms、佔批次時間97%、約3.5秒/局，首批十餘分鐘；進度只逐輪回報（report_round_progress），批次內完成局不回UI，故長時間顯示0局/速度0，使用者停止後半輪以0局保存。修三件：1)枚舉閘門4000->128向量（小規模仍精確、大規模走既有DP標量近似truncated明示）；2)Φ快取同方連續決策重用上一動作後threat（狀態未變逐值等價）；3)批次內即時進度 play_model_games_batched progress_callback（節流約2秒/每8局+最終回報）經ladder彙總本輪已完成/總局/進行中/決策數推播UI速度列（in_progress不刷新排行榜）。synthetic16局實測11.41s（閘門）->8.58s（+Φ快取），約0.54秒/局（原約3.5秒/局，約6.5倍；此環境1.5CPU合成數值，真卡庫/真模型待本機）。新測試test_line_lz255 3項OK；契約246/32/24未動、舊模型續訓。待實機：pull後啟動見速度列即時顯示本輪進度、首輪局數正常累計。

## Step311
沙盒再加速（Nai 2026-12-16 截圖主流專用第1輪16/420局、worker4問不能再快一點，線MA255）：profile synthetic真override 32局batch32（worker4映射）零evaluator：base 20.57s（0.64秒/局），threat_assessment佔80%（2083次、曲線逐horizon枚舉），_max_face_damage 119735次呼叫約74%完全相同輸入重跑branch-and-bound，斬殺DFS約7%，搜尋蒸餾抽樣0.5%本量測0次、OSFP無歷史evaluator時0成本（真機成本待search_distill_ms/osfp log對照）。等價優化：_max_face_damage跨呼叫精確快取（鍵涵蓋全部被讀欄位、容量32768滿清空）、_face_after_wards鍵去排序、移除永不命中的visited去重、math.comb快取、profile快取鍵改卡物件id序列、prior context（profile/seen/增幅融合節奏率）逐horizon與threat共用只算一次、_branch_direct_buff/classify_card快取（含atk/keywords/effects id失效鍵）、branch-and-bound greedy可行子集初始下界、斬殺DFS只迭代合法動作免246格numpy純量索引。明示近似一項：枚舉閘門128->32向量（中規模改走既有DP標量近似、truncated旗標照常），同種子1635樣本與128閘門對照僅2筆target差異最大0.00034、動作全同。實測同量測9.47s（閘門32）/DFS優化後8.93s，約2.3倍（1.5CPU synthetic零evaluator；真機GPU forward為每決策常數成本，整體倍數較低待本機速度列對照；worker調大只放大batch併發、CPU threat逐決策串行不因此變快）。等價版（閘門128）與base同種子動作全同、target僅1筆差0.00017（舊face快取排序鍵順序混同）。新測試test_line_ma255 6項OK（隨機150案例快取vs未快取逐值、容量上限、classify/branch失效、threat重複一致曲線單調、閘門鎖定）；契約246/32/24未動、舊模型/buffer續用；test_line_*全量2234項僅既有基準a3/c_countdown 2失敗、無新回歸；稽核器synthetic 500局硬異常0可疑0和局0。
## Step312
每套相同副本數+第6頁整合（Nai 2026-12-16 截圖偏科嚴重、問改每套牌數量一樣並整理6天梯沙盒，線MB255）：根因主流專用原以每職業名額平均分給該職業套牌，單套職業（夢魘）拿滿20副本、3套職業（巫師）每套約7副本，配對每名局數相同下各套訓練樣本量差近3倍。改 copies_per_deck 每套拉齊：下拉選項1/2/5/10/15/20/25/50、預設10x14套=140名（與舊20名/職業同量級），ladder parse/derive（舊狀態無欄位由每職業名額/2推估、ensure時超額封存保留高CR/不足補齊）、ensure/resize/create/run_round/eliminate/run_sandbox 全鏈傳遞（run_round內部以狀態副本數為準不被每職業參數拉回），排行榜彙總副本數一致、配對每套局數一致（弱套加權為刻意額外加權不拉齊）；一般模式維持每職業AI數量。UI第6頁整合：說明縮短、分區①訓練設定（模式/每套副本下拉/每職業/時長局數worker策略）②訓練模型③控制（啟動/先跑一輪/停止/重設參數，危險區只清CR/重設AI牌組+清變體獨立一列紅字區隔防誤按）④進度⑤排行榜（含匯入排名/推演紀錄/圓餅/冠軍子區）⑥回放（含摘要/時間線子區），標題編號與間距一致、說明/圖例/標題wordWrap不裁切，參數保存/重設備份含copies_per_deck，啟動log與摘要主流專用顯示每套副本拉齊，運行中鎖定下拉。新測試test_line_mb255 6項OK（不均套數拉齊140、舊偏科狀態遷移保留高CR、resize、配對每套局數一致、下拉分區危險區、參數正規化）；kr/ly舊文案斷言同步。契約246/32/24未動、舊模型/buffer續用；Qt分區不裁切待Nai實機確認。
## Step313
第6頁整頁捲動（Nai 2026-12-16 截圖分區後問為何不改整個畫面一起往下滑動，線MC255）：原①~④控制列固定在捲動區外、排行榜以下才捲，且滑鼠停在排行榜/回放文字框上滾輪被內層吃掉整頁不動。改單一 QScrollArea 整頁捲動：①訓練設定②訓練模型③控制（含危險區）④進度⑤排行榜⑥回放全在同一捲動區一起往下滑，橫向捲動關閉、widgetResizable 寬跟視窗、輸入框限寬保留按鈕不擠出右側；外層分頁不再包第二層（雙層捲動）。巢狀衝突：頁內所有 QTableWidget/QTextEdit/QComboBox 安裝 _PageWheelFilter，滾輪一律轉交整頁捲軸（觸控板 pixelDelta 優先、滑鼠一格捲60px），內層超出封頂高度仍可拖自身捲軸。高度合理：排行榜依列數適高（表頭46+列高42，彙總14套全高634不需內捲、明細封頂15列676、空表最小440），匯入排名封頂8列；回放/紀錄文字框維持自動適高上限、滾輪轉交整頁。文字 wordWrap 不裁切維持。新測試 test_line_mc255 4項OK（適高彙總/封頂/空表/壞輸入、滾輪方向與觸控板、單一捲動結構、適高套用）；Qt stub 建面板既有破損（model combo signal，與本線無關）未假裝驗過，整頁捲動/滾輪轉交/不裁切待 Nai 實機確認。契約246/32/24未動、舊模型/buffer續用。

## Step314
回放長動畫（線MD255，Nai明示原本太快查bug不便）：抽牌/降費/攻擊互換破壞/消失獨立長影格（900-1400ms，倍速可調），關鍵動作出牌/進化超進化/策動/融合/爆能/謝幕/回復/傷害皆有橫幅動畫；互攻與打主戰者戰場中央連接線（攻擊者⚔━━▶目標）+來源紅/目標框；自動播放間隔取動畫總時長不截斷。契約246/32/24未動，Qt渲染待實機。

## Step315
漏打臉全面進攻加強（Nai 2026-12-16 截圖25-26步T5場上1/2+3/5守護進化、對手空場血18、PP0結束回合沒攻擊主戰者，並強調攻擊性欠缺全面加強不只此例，線ME255）：查攻擊合法性mask打臉槽127+i*6正確、沙盒idle masking原T>=4打臉已遮結束，但開局T<4不遮、一般/平行ISMCTS pi採樣、train_eval貪婪/採樣、Alt+S Q證明、搜尋樹展開、rollout探索皆可漏打臉結束，DAgger beta抽樣才糾正，進攻獎勵打臉0.012/點且PP花完空過只扣0.025。全面修：1)打臉合法不分回合遮罩結束回合——shared idle_pass/teacher_query、module_4 ISMCTS展開+choose_planned永不Q證明結束+蒐集pi遮罩、parallel pi遮罩、alphazero展開、train_eval貪婪/採樣、win_planning探索；2)打臉教師——DAgger漏打臉必糾正不抽beta且改教最大攻擊打臉、evolution啟發式教師有打臉永不結束且打臉+0.35/攻加分；3)進攻獎勵全面上調——打臉0.02/點封頂0.10、攻擊+0.02、斬殺+0.06、低血+0.025、場壓0.006/點封頂0.05、有牌空過-(0.04+0.05*未用PP比)、PASS_PENALTY 0.04、新增漏打臉扣-(0.05+0.015*可打臉總攻封頂0.10，不受PP花完/開局減半影響，snapshot face_atk計守護阻擋/無視守護）。截圖局面打臉4傷credit+0.10 vs結束-0.10。舊模型可續訓不需重訓，舊buffer含漏打臉樣本建議隔離。新測試test_line_me255 7項OK；ld/lh/li舊預期同步；test_line_*全量2257項僅既有基準a3/c_countdown 2失敗；稽核器synthetic500局硬異常0可疑0和局0。契約246/32/24未動。

## Step316
大遊戲世界倒數自身計入（Nai 2026-12-16 截圖19-22步倒數2、打出原1費降費0馬納歷亞魔彈後倒數未降，線MF255）：官方日文「自分が他のカードをプレイしたとき、場にそれ以外の元のコストXのカードがあるなら、これのカウントを-1する。Xはプレイしたカードの元のコストである」——「それ以外」指被打出卡以外，大遊戲世界自身1費在場即計入。舊sim field_other_same_cost_as_context 排除執行中卡（Step101/111D殘留判斷），打出原1費卡永不靠自身觸發。修：僅排除被打出卡本身（從者/護符自計），執行中卡計入；原費用計（降費至0仍X=1）。新測試test_line_mf255 4項（截圖局面倒數2->1、1費從者、1費護符、2費無同費不降）；step111_d舊預期同步。契約246/32/24未動、舊模型/buffer續用。

## Step317
啟發式教師全面蒸餾（Nai 2026-12-16 第5頁評估模型vs啟發式貪婪僅31.0%（62-138-0/200局）、明示直接用啟發式訓練並核准推送，線MG255）：原DAgger（Step293）只糾正空過狀態太窄，模型多數決策錯誤學不到。改：一般決策（非結束回合、meaningful>=2）以teacher_distill_rate 0.20退火至0.05下限（10萬步）抽樣查一步前瞻啟發式教師，不一致執行教師動作、一致也強化，pi混入TEACHER_PI_MIX 0.50->0.75；空過糾正（beta0.50->0.20、漏打臉必糾正教最大攻擊）維持，斬殺線/搜尋蒸餾優先、回放局與歷史對手方不查教師。監控新增teacher_general_queries/teacher_disagreements/teacher_distill_rate。疊代路徑：模型追平啟發式後，下一代老師=模型+搜尋（ExIt）再蒸餾回模型。契約246/32/24與buffer schema2未動、舊模型續訓；吞吐成本未實測（教師每查clone合法動作），待Nai本機監控速度列與teacher監控。
## Step318
備份改關閉前確認（Nai 2026-12-16 截圖備份清單一直累積、明示自動備份會一直複製、改關閉 UI 前確認是否存取備份）：根因 prepare_sandbox_training_weights 每次沙盒/針對性訓練啟動、選定備份檔時自動複製一份「*_訓練前_時間」備份，啟動幾次就多幾份。改：prepare 不再複製（pre_backup 恆 None 相容舊呼叫端），訓練照常寫回選定檔；ControlPanel.closeEvent 關閉前彈確認（備份並關閉/不備份關閉/取消，預設取消防誤關），選備份才複製一份選定模型（無選定用現役），備份失敗取消關閉並警告，無模型/無對話框直接放行；沙盒模型提示文案同步。手動「＋備份目前模型」與重置備份不動。契約246/32/24未動、舊模型續訓；Qt 對話框渲染待 Nai 實機確認。

## Step319
老師自動退場（Nai 2026-12-16 問老師融合會不會限制模型表現、核准推送）：Step317 一般蒸餾抽查率退火下限0.05、pi混固定0.75，模型追上啟發式後仍永久被拉回，弱老師封頂。改以本輪一般抽查教師vs模型argmax分歧率量測追趕：分歧>=40%全權（現況對老師勝率31%行為不變）、<=10%退場至0、其間線性降權，同步縮放抽查率與pi混；查詢<50證據不足不退場；一致時pi混減半防自我確認；空過/打臉規則糾正不縮放，斬殺線/搜尋蒸餾優先序不變。監控新增teacher_general_disagreements。契約246/32/24與buffer schema2未動、舊模型續訓；分歧門檻為設計值，實際分歧率待沙盒metrics。

## Step320
第6頁右側裁切修復（Nai 2026-12-16 截圖主動發現、核准推送）：寬列拆兩列、下拉寬度封頂（完整模型名放tooltip）、說明文字整行折行、排行榜構築欄伸縮，內容不再撐寬超viewport。test_line_mg255 6項OK；Qt實際渲染待實機確認。契約246/32/24未動。

## Step321
第一波啟用（Nai 2026-12-16 核准 Gumbel completed-Q＋PSRO-lite）：Gumbel improved policy pi'=softmax(log prior+sigma(completed Q))（c_visit=50、c_scale=0.1、未訪問以 v_mix 計）接線啟用於一般/針對性訓練單程序+平行蒐集與沙盒搜尋蒸餾（alphazero_search 每樹 completed-Q 跨樹等權平均，取代 visit 聚合）；live Alt+S votes 聚合不變。純函式移至 alphazero_search（無 torch 依賴）module_4_brain re-export。PSRO-lite：LeaguePool weighted=True 啟用，_ingest_result 對 league 局（非截斷）record_result 回報主方勝/敗/和，加權 (1-平滑勝率)^2+5% 保底 deficit 低差異抽樣取代均勻輪替。契約246/32/24與buffer schema2未動、舊模型續訓；效果待凍結錨點 A/B（SPRT）驗證，未宣稱已變強。

## Step322
後攻 +PP 漏用修復（Nai 2026-12-16 核准推送）：評估先攻65%/後攻38%，查配對無偏，真缺口為 +PP 能啟用差1費從者/護符時 meaningful 排除157、模型可直接結束且不觸發 idle/老師/空過監控。修 extra_pp_enables_play 判定（不強制提早用 +PP、法術留解不算），idle/teacher 查核與結束遮罩涵蓋，新增 first/second_decisions、extra_pp_actions、extra_pp_end_unused 監控。契約246/32/24未動、舊模型續訓；實際漏按次數待沙盒監控。

## Step323
回放中央紅條裁切修復（Nai 2026-12-16 截圖、核准推送）：紅條是攻擊連線 boardAttackLink（16px字），共用 center 列高22px 必裁。center 22->40、連線 padding 6->4（需37px）、REPLAY_LABEL_VERTICAL_PADDING 補 boardAttackLink=14；預算由戰場列間距4->2、上下邊距8->4 回收，戰場總高704<=修復前722，固定1260x882不變。test_line_mj255 2項+aj/kb/ka/jz/md255 相關測試OK；Qt實際渲染待實機。契約246/32/24未動。

## Step324
浪費進化修復（Nai 2026-12-16 回放截圖攻擊完才超進化、核准推送）：根因 EP/SEP 無資源價格、老師一步前瞻只計身材，攻完超進化恆正分被蒸餾；meaningful 不含進化，模型攻完不結束就進化。修：已攻擊完、無進化效果/形態關鍵字/監視、非守護者遮罩進化/超進化（訓練+推演+老師同口徑，新增 wasteful_evolutions_masked 監控）；老師純身材進化扣 EP 2.2/SEP 3.2 成本，有效果/給突進/守護不扣；未攻擊、召喚回合進化給突進者不遮。契約246/32/24未動、舊模型續訓；遮罩計數與進化時機待沙盒觀察。

## Step325
進化收益評估融合斬殺線（Nai 2026-12-16 截圖恩愛的大地5/5攻擊完才超進化、明示加評估進化收益融合進算斬殺線，線MH255）：根因進化不算meaningful、無收益獎懲，啟發式教師一步前瞻只看到身材+3/+3變大還會教浪費進化，斬殺估計進化增傷只計+2/+3×剩餘攻擊、漏進化時直傷/增益與本回合進場者突進解守護。修：lethal.evolution_assessment clone實際結算收益（即時直傷+增攻×剩餘打臉=face_gain斬殺口徑、突進trade_gain、效果解場/抽牌/回復/守護、與最佳進化目標opportunity_loss、closes_lethal），adjust夾[-0.10,+0.06]併入訓練lethal_adjust不改buffer schema；wasteful_evolution_actions廉價預篩攻擊完/不能攻且無效果分支無守護防守者，沙盒批次與推演貪婪masking（有效果分支不硬遮交獎勵判讀）；啟發式教師浪費進化-3.0、face_gain加分，蒸餾不再教攻擊完進化；lethal_estimate進化候選擴及全場未進化者並納入evolve/super_evolve直傷增益（超進化兩段疊加、sevo_face legacy不重複計）。監控新增evolution_actions/wasteful/masked/adjust_avg/face_gain_avg。契約246/32/24未動、舊模型續訓；實際浪費進化次數待沙盒監控。

## Step326
大方向改版（Nai 2026-12-16 同意：保留 sim 與模型、刪手寫獎勵、搜尋當老師）：三條訓練路徑（沙盒/一般/平行）value target 改 outcome-only（勝+1/敗-1/和-1），shaping/效率/進攻/斬殺/戰略/融合不再入 target，保留作 masking/診斷/監控；搜尋蒸餾抽樣 0.5%->2%、上限128->256、pi混0.50->0.75 為主老師，一般啟發式蒸餾 20%->5% 且下限0 可完全退場（空過/打臉規則糾正保留）。契約246/32/24與buffer schema2未動；舊 buffer 含手寫獎勵 target，啟用後應隔離；搜尋成本上升待實機 metrics，未宣稱變強。

## Step327
鋼鐵的小憩牌效更正（Nai 2026-12-16 核准推送）：增幅巫複稽核發現 PP 回復同在增幅 X>=5 條件內，非 Step101 認定的無條件獨立句（GameWith 攻略明言增幅5次才淨1費）。修 effect_overrides 該分支 condition spellboost>=5，test_line_lj255 同步期望（X<5 不回血不回PP、X>=5 回血2+回PP2）。契約246/32/24未動；修後增幅巫略弱屬正確牌效。

## Step328
留牌合法化（Nai 2026-12-16 核准推送）：meaningful 傳入 hand_types 時法術出牌不算 meaningful，guard/training_pi 不再逼提前丟 payoff 法術；從者/護符舖場、攻擊（含打臉）、策動維持，滿 PP 真閒置（攻擊/可舖從者護符）與 idle 遮罩不變。蒐集與貪婪推演路徑傳入手牌型別；buffer pass_sample_flags 以 hand 編碼型別碼排除法術留牌，AWR 不再降權正確留牌。型別未知維持舊語意。契約246/32/24未動；效果待 A/B，未宣稱變強。

## Step329
live 後攻接線修復（Nai 2026-12-17 核准推送，第一層正確性複查 Batch A）：sim 寫死 seat1=後攻、live 快照恆定我方 seat0，我方後攻時搜尋根節點 +PP 永不合法、對手反拿 +PP、g_vec[11] 與訓練相反、進化/超進化解禁門檻（後攻 T4/T6）誤擋。修：env 加 first_player（預設0，訓練/沙盒語意逐字不變）解耦先攻座位，+PP 合法、g_vec[11]、turn 相位、進化/超進化門檻四處改依 first_player；live 快照依 fsm.is_first_player 寫入，未知保守維持舊行為並標低信心。extra_pp_used 無感知來源維持未知標記，待感知補源。test_layer1_first_player 11項OK。契約246/32/24未動、buffer不需隔離；fsm.is_first_player 實機準確率待驗。

## Step330
第二波 wave2a 弱套搜尋抽樣（Nai 2026-12-17 核准推送）：Step328 整晚 A/B 未突破（對啟發式32.5%、後攻27%），AWR argmax 錨使非 argmax 留牌/payoff 發現通道在搜尋蒸餾。沿用既有 weak_a/weak_b 判定（curriculum 指定護符/增幅，或勝率<40%且>=30局），弱套狀態搜尋蒸餾抽樣 2%->6%（3x），強套解預算中性降低（弱預算份額上限85%、強套下限基礎率25%），總上限256不變、期望搜尋成本約不變（實際看 search_distill_ms）。監控新增 weak/strong queries/applied/ms、逐 slug 搜尋標籤數、weak_share_est 與實際率。test_wave2a_weak_search_sampling 4項OK。契約246/32/24與buffer schema2未動、buffer不需隔離；效果待判讀逐套搜尋標籤數與弱套近期勝率，未宣稱變強。wave2b value混root未含本批，待分段核准。

## Step331
沙盒提早停止修復（Nai 2026-12-17 核准推送）：Nai 回報沙盒未跑滿8小時即停（整晚buffer+31932但訓練步數僅+128，疑似未跑滿）。查證時長邏輯正確，四缺口可致沒跑滿：牆鐘 time.time 睡眠期間照走、醒來即達deadline；沙盒 daemon thread 關UI即被殺無停止log；單輪確定性錯誤無限重試到deadline且只log錯誤類型無traceback；deadline只在輪間檢查。修：預設 monotonic 時鐘、deadline輪內生效（半輪保存、stop_kind區分使用者/時長）、連續失敗20次上限明示停止、traceback落 data/ladder_sandbox_log.txt、結束log補已運行/累計局數/失敗重試次數、closeEvent沙盒執行中警告確認。test_sandbox_early_stop 4項OK。契約246/32/24未動、buffer不需隔離；真根因待log尾巴定案（睡眠/關UI/重試燒夜），Qt對話框待實機。

## Step332
效果類別語意特徵＋搜尋蒸餾監控補印（Nai 2026-12-17 核准推送）：wave2a 跑一段後 200 局評估對啟發式32.0%、後攻26%，與基準32.5%/27%無異，弱套加抽標籤未兌現，分支觸發輸入身分。效果類別：新檔 effect_features.py 純函式，hand 通道9-15改全分支類別量級（牌差/打臉/解場/回復/資源/增益/召喚，跨分支max、分支內sum），通道15由sevo_face改召喚量級、超進化打臉併入通道10，無branches卡退回legacy；14語意位（conditional/spellboost/fusion/enhance/last_words/evolve_effect/strike/turn_trigger/summon/emblem/cost_change/resource/hand_engine/watch）每通道打包2位步距1/32；board從者列閒置18/19同批放同一組位各半、沉默歸零；爆能旗標舊trigger=enhance恆零改認condition_type=enhance，vec18融合擴素材payoff觸發，vec21加amulet_act；g_vec軟飽和（turn/combo/土印/墓地_soft_tail，<=scale與舊線性逐字相同、尾巴壓至上限1.25）；兩處快取指紋補branches。量化（474張覆寫卡）：全零78.9%->2.7%、簽名67->411種、最大組246->6張。監控補印：搜尋蒸餾段必印失敗/空分布/by_slug前4名與弱佔比/弱強率，blend改序防半套用，cap256為每block口徑註明。test_effect_category_features 8項、test_wave2a_weak_search_sampling 擴充監控測試OK。契約246/32/24未動、零新參數、權重形狀相容續訓；效果類別屬輸入語意改版，啟用須停沙盒pull後隔離舊buffer（監控補印本身不用隔離）。沙盒吞吐與真模型續訓待實機，未宣稱變強。

## Step333
chance 修復（Nai 2026-12-17 核准推送，不等 Step332 判讀點）：搜尋每 sim 對 chance RNG 重播種＋自己牌庫在 determinized 世界洗牌。舊版 base_sim.rng 永不推進、每 sim clone 同一 chance 序列，且自己牌庫保留 env 真實序，老師標籤偷看抽牌/隨機結果。修法：_derive_chance_rng 衍生獨立種子流（與對手 pool 重排/likelihood weighting/Dirichlet 分離），樹建立時洗自己剩餘牌庫（組成不變、手牌不動），request_leaf 每 sim seed() 重播種。契約246/32/24未動、零新參數、BUFFER_SCHEMA未動；屬標籤語意改版，啟用須隔離舊buffer。test_chance_reseed 8項OK。已知近似：看頂/排列牌庫效果的已知順序會被洗掉。真模型/吞吐待實機，未宣稱變強。

## Step334
wave2b value 混 root（Nai 2026-12-17 核准推送，隔離 buffer 啟動）：搜尋蒸餾樣本的 root search value 以 alpha=0.25 混入 value target（target=0.75·outcome+0.25·root），其餘樣本維持 outcome-only，降 outcome 標籤方差（MuZero bootstrap 形狀）。mix_value_target 純函式：root 缺失/壞值回 outcome、root 夾[-1,1]、alpha 夾[0,0.5] 保 target 正負號不翻轉。root value 以 traj index 對照存 game root_values，不動 traj tuple 欄位；監控新增 value_mix_applied/root_abs_avg/shift_avg。契約246/32/24未動、零新參數、BUFFER_SCHEMA未動、舊 buffer 格式可續用；屬 target 語意改版，啟用須隔離舊 buffer 乾淨 A/B。誠實限制：受影響樣本僅搜尋抽樣量級（約2-6%）、全域有效劑量約0.5-1.5%，A/B 無感不能推論 bootstrap 無效；root value 來自決定化樹有 determinization 偏差。test_wave2b_value_mix_root 5項OK。真模型/吞吐待實機，未宣稱變強。

## Step335（本地 patch，待 Nai 核准推送）
平行雙臂訓練做進 UI（Nai 2026-12-17 核准）：第6頁③-1雙臂區，改動下拉（dropout0/replay2/AWR beta/打包/無改動對照）、一鍵建立B臂（複製選定模型與沙盒狀態至data_arm_b/、buffer從空、步數歸零、已存在拒覆蓋、A臂只讀）、B臂子程序啟動/停止（main.py --mode sandbox帶SV_DATA_DIR/SV_ARM/旋鈕環境變數，不走自動pull）、雙臂步數/buffer/弱標籤並排（步數對齊）、一鍵對照評估（兩臂各對同一快照200局並排總勝率/先後攻/CI）。底層：config SV_DATA_DIR隔離（data_rel絕對路徑join，既有呼叫端不改）、cards/meta唯讀退回A臂、QSettings依SV_ARM區分、旋鈕SV_DROPOUT/SV_REPLAY_RATIO（步數封頂同比例放大）/SV_AWR_BETA環境變數化預設不變、CLI新增--sandbox-mode/--sandbox-copies/--sandbox-weights。契約246/32/24未動、零新參數。test_parallel_arms 7項OK。Qt渲染/雙臂實機吞吐待實機，未宣稱變強。

## Step336
雙臂退火混雜修復（Nai 2026-12-17 核准推送，停 B 臂重建真克隆）：Step335 建立 B 臂時 total_steps 歸零＋buffer 從空，使 guard/探索率/教師糾正/蒸餾率/entropy/shaping 全回熱身期設定，與 A 臂成熟期混雜、非單變量 A/B。修法：B 臂真克隆——train_state 原樣複製含 total_steps（退火時鐘同起點）、buffer 一併複製同起點，兩臂只差旋鈕；同段步數判讀兩臂皆扣 manifest a_start_steps。舊 data_arm_b 須刪除重建，該段資料混雜作廢。契約246/32/24未動、零新參數。test_parallel_arms 7項OK。Qt/實機吞吐待實機，未宣稱變強。

## Step337
老師標籤去偏包＋雙臂顯示修復＋dropout 預設 0（Nai 2026-12-17 核准推送，啟用隔離兩臂 buffer）：(1) chance 補漏——alphazero_search 蒸餾老師比照 Step333 洗自己牌庫＋每 sim 重播種，原偷看抽牌序且隨機效果全樹同一序列。(2) clean-prior——Gumbel completed-Q 目標與 prior fallback 用乾淨 prior，Dirichlet 噪聲只進 PUCT 探索不進標籤。(3) v_mix——v_hat 用網路 root value（Danihelka App. D），不用 visit 加權 Q（系統性樂觀灌高未訪問動作、稀釋好手）。(4) 雙臂狀態 5 秒自動刷新、對照評估進度顯示（A/B 臂逐局百分比）、結果專用 label＋落檔 data/parallel_eval_last.txt（原 append 進 ⑤-2 log box 畫面外且可被覆寫）。(5) dropout 預設 0.10→0 併主線（雙臂 +512 步 A 33.0%／B 33.5%，B-A +0.5pp inconclusive 無傷害），SV_DROPOUT 可回退；旋鈕首選改 replay2（判讀以累計樣本對齊、不可用步數）。標籤語意改版，啟用須隔離兩臂 buffer。契約 246/32/24 未動、零新參數。相關測試 46 項 OK。Qt 渲染待實機，未宣稱變強。
雙臂狀態自動刷新細節：Step335/336 雙臂步數標籤僅建立/啟動/評估/手動按鈕才刷新，長跑中恆顯示啟動時舊值（Nai 18:15 啟動、19:40 第55輪標籤仍同段A0/B0），誤判訓練沒更新；訓練端每輪結束 append buffer（上限8192）後 train_on_sandbox_buffer burst 64步並 save_train_state 落檔，檔案本身正常。修法：_poll_queue 節流5秒自動刷新（任一臂執行中才讀檔），③-1提示文字同步更正真克隆。契約246/32/24未動、零新參數、buffer不需隔離。test_parallel_arms 8項OK。Qt渲染待實機，未宣稱變強。

## Step338
replay2 併主線＋AWR beta 臂＋搜尋蒸餾 IndexError 修復（Nai 2026-12-18 核准，啟用隔離兩臂 buffer）：replay2 雙臂整晚判讀（同段 A1088/B2176 累計樣本對齊）A 啟發式 32.0%（先攻41%/後攻23%）快照 49.0%，B 33.5%（40%/27%）快照 48.5%，B-A +1.5pp/-0.5pp inconclusive 無傷害，比照 dropout0 低風險併主線，SANDBOX_REPLAY_RATIO 預設 1→2（SV_REPLAY_RATIO=1 回退，planned 步數與封頂同比例 64→128）。旋鈕首選改 AWR beta 0.5→1.0（beta 0.5 awr_ess 約 0.29-0.52 太陡），replay 改回退對照 2→1；beta 臂兩臂同 ratio，判讀同段步數對齊。IndexError 修復：chance 重播種（Step337）後子節點在不同隨機未來重訪，展開時合法槽位動作指向空槽使 sim.step 內部 IndexError（實機監控 A2/B12），原整棵搜尋失敗標籤全丟；alphazero_search _run_tree 改 catch step 例外與非法動作同路徑記 -0.5 低值不崩樹。契約 246/32/24 未動、零新參數。Qt/實機待確認，未宣稱變強。

## Step339
平行樹 IndexError 修復（Nai 2026-12-18 核准推送）：Step338 只修 alphazero_search 蒸餾老師，live 搜尋 module_4_brain._DeterminizedTree.request_leaf 同形未修——chance 重播種後子節點在不同隨機未來重訪，展開時合法槽位動作指向空槽，sim.step IndexError 或回 False 原崩整棵樹。改 catch 例外與非法動作同路徑記 -0.5 低值、丟棄該 sim、sims_done 照計，不崩樹。契約 246/32/24 未動、零新參數、buffer 不需隔離（live 路徑）。test_step339_parallel_tree 1 項＋chance_reseed 8 項 OK。未宣稱變強。

## Step340
職業身分 GLOBAL 32→47（Nai 2026-12-18 核准動契約，beta 雙臂判讀 inconclusive 後下一臂）：global 32-38 自己職業 one-hot（class_id 1-7）、39-46 對手職業 one-hot（1-7＋unknown）。兩臂同 47 維模型，A 臂新欄全零（SV_CLASS_IDENTITY 未設）、B 臂旋鈕首選職業身分（SV_CLASS_IDENTITY=1、SV_CLASS_DROPOUT=0.2 每局遮對手 unknown），同 checkpoint 單變量對照；stem 新欄 zero-init、舊權重 (256,224) 墊零載入函數不變（+3840 參數），不用從零重訓。職業由牌組多數非中立 class_id 推斷，live 快照自己由剩餘牌庫＋手牌推斷、對手只認圖示/belief 確認值未知走 unknown 不臆測；對照評估依 manifest 切換 B 臂 identity encode、dropout 評估關。BUFFER_SCHEMA 2→3，舊 buffer 自動拒載，啟用兩臂 buffer 同步隔離重建。判讀同段 +512 步配對差與 discordant m、後攻併看。test_step340_class_identity 7 項 OK（torch 項本環境 skip）。Qt/真前向/實機待確認，未宣稱變強。

## Step341
死碼清理（Nai 2026-12-18 要求）：Batch B shaping 死代碼＋unused imports。刪 reward_system 舊 value_target/potential_shaping、module_4_brain shaped_return，三路 traj 簡化為 (state, pi, player, action)，移除每步算了又丟的 shaping/pen/agg/lethal/phi/prior/bonus/fusion 死欄位（target Step326 起 outcome-only，訓練語意不變）；診斷 reward_breakdown/episode_rewards 與 phi/threat 監控保留。刪 module_4_brain 未用 Gumbel import，加 AST 未用 import 守門測試。全域 grep 同步清理引用死函式的舊測試（f14/f25/kh255/kj255/le255/ln255/model_c/step3/step49a 等改 outcome-only 語意）。KL anchor 未刪（與 AWR baseline 耦合，待量測）。契約 246/47/24 未動、零新參數、buffer 不需隔離。112 項測試 OK（1 skip 無 torch）；test_step55/test_step49a 既有失敗與基底相同非回歸。未宣稱變強。

## Step342
職業身分併主線＋標籤品質第一刀 pi mix 旋鈕（Nai 2026-12-18 核准）：職業身分雙臂判讀同段各 1408 步、每對手 200 局，A 對照啟發式 38.0%（先攻 43%/後攻 33%）/快照 51.5%，B 職業身分啟發式 46.0%（47%/**45%**）/快照 50.5%，B-A 啟發式 +8.0pp（後攻 +12pp）/快照 -1.0pp，兩軸不同向未達乾淨門檻，Nai 拍板併主線。config 預設改 identity 啟用（SV_CLASS_IDENTITY=0 回退）、class dropout 預設 0.2 訓練遮 unknown；評估明示 dropout=0（model_progress 包裝＋對照評估兩臂 identity 開、B 回退旋鈕才關），live 快照 class_masked=False 不受影響；新欄為零的舊權重 identity 開著函數不變、墊零載入不變。平行雙臂旋鈕 pi mix 升首選、職業身分改回退對照（1→0）。pi mix：SEARCH_DISTILL_MIX 改 SV_SEARCH_PI_MIX 環境變數（預設 0.75 不變、壞值回退、夾 [0,1]），B 臂設 1.0 標籤=pi' 刪雙重 prior 錨定、劑量約放大 1.75 倍（KL 保留率估計 57%→100%）；監控新增 search_distill_mix 欄與 log mix= 驗劑量；僅沙盒蒸餾標籤，live 不經此常數。契約 246/47/24 未動、零新參數、不改針對性代碼；標籤語意改版，啟用兩臂 buffer 同步隔離，起始 checkpoint 用 B 臂身分訓過權重。Qt/實機待確認，未宣稱變強（快照軸未證明）。

## Step343
批量刪除備份（Nai 2026-12-18 要求）：沙盒頁訓練模型下拉旁新增「批量刪除備份」按鈕，開啟勾選對話框列 data/model_backups 全部備份（檔名/時間/大小、新到舊、可捲動、文字折行）；全選/全不選/保留最新 5 份快捷，底部即時顯示已勾選數量與總大小；目前選定/訓練中模型灰掉標「使用中」不可勾（沙盒選定＋助手選定＋運行中三重保護，刪除逐檔再走 delete_model_backup 把關）；刪除前確認明示數量/總大小/檔名/不可復原；刪後刷新兩模型下拉與對照快照清單，失敗逐筆明示不假成功；空清單明示尚無備份。清單/勾選/彙總/刪除抽 model_registry 純函式（list_backup_entries/select_batch_delete_paths/summarize_batch_delete/delete_model_backups_batch）。範圍只含主 data/model_backups，舊慣例 data/*.bak-* 與 data_arm_b 備份不動。不改訓練語意、buffer 不隔離、契約 246/47/24 未動、零新參數。測試新 9 項＋回歸 21 項 OK；Qt 對話框渲染待實機。pi mix 雙臂運行中勿中斷，下次停機 pull 後生效。

## Step344
B 臂 stdout unbuffered（Nai 2026-12-18 核准推送）：build_arm_b_command 強制 env PYTHONUNBUFFERED=1（置於旋鈕迴圈後，旋鈕與繼承環境不得覆寫）。根因：B 子程序 stdout 導向 arm_b_stdout.log 檔案時 Python 預設 block buffering，log 長時間 0 bytes、監控只能看 ladder_sandbox_log.txt（pi mix 劑量查證時實際踩到）。用 env 而非指令 -u：env 傳給 spawn worker 子程序、frozen exe 不因未知參數報錯。不改訓練語意、buffer 不隔離、契約 246/47/24 未動、零新參數。pi mix 雙臂運行中勿中斷，下次停機 pull 後生效（新啟 B 臂才適用）。

## Step345
搜尋覆蓋率 ×2 旋鈕（Nai 2026-12-18 18:57 核准推送，預設 mult=1.0 不啟用，pi mix 判讀後接、pi mix 翻負則擱置）：SEARCH_DISTILL_RATE 改 SEARCH_DISTILL_BASE_RATE(0.02)×SV_SEARCH_DISTILL_MULT（預設 1.0 行為不變、壞值回退、夾 [0.25,4]），B 臂旋鈕「搜尋覆蓋率 ×2」設 2.0 使基礎率 2%→4%。search_distill_rates 對 base 齊次（弱 3 倍、弱預算份額封頂 85%、強下限基礎率 25% 皆比例），弱/強率同步翻倍（弱 6%→12%、強下限 0.5%→1%）、弱:強比例不變；MAX 維持 256（實測 queries 53-75/block，翻倍估 106-150 不撞上限，判讀併看 queries 是否常態=256）。監控新增 search_distill_mult/search_distill_rate 欄與 log mult=/基率= 驗劑量；僅沙盒蒸餾抽樣，live 不經此常數。契約 246/47/24 未動、零新參數、不改針對性代碼；標籤覆蓋語意改版，啟用兩臂 buffer 同步隔離，起始 checkpoint 依 pi mix 判讀（B 贏用 B 權重且 mix 1.0 兩臂一致、A 贏用 A 權重 mix 維持 0.75）。Qt/實機待確認，未宣稱變強。

## Step346
雙臂對照評估 discordant m＋逐局 outcome 落檔（Nai 2026-12-18 18:57 核准與 Step345 同批推送，停機先 pull 重開 UI 再評估使本次判讀有 m）：實查對照評估本為配對設計（兩臂同 BENCH_SEED/200局/同快照/同牌組順序，pairing 與 game_seed 只由局號決定），缺的只是逐局 outcome 未保留。model_progress 新增 collect_outcomes（預設關、行為不變；歷史檔剝除逐局免膨脹），對照評估兩臂啟用並 append 落檔 data/parallel_eval_outcomes.jsonl（一局一列：臂別/對手/pair_key/game_seed/雙方牌組/先後攻/勝負和/回合，eval_id 區分批次）。parallel_arms 新增 discordant_stats/format_discordant_lines：逐對手顯示配對差 B−A pp＋95%CI（逐局分差標準誤）與 discordant m=b+c（b=A勝B敗、c=A敗B勝、z=(c−b)/√m、含和局不一致局數）；逐局缺失/局數不一/配對鍵不一致明示無法計算，不以總勝率反推。bench 配對平衡 patch 仍擱置未核准、本步未啟用（200局仍只涵蓋 100/182 有序對，m 只在已打配對內有效）。契約 246/47/24 未動、零新參數、不改訓練語意、buffer 不隔離。Qt 渲染待實機（label 既有 wordWrap）。未宣稱變強。

## Step347
pi mix 1.0 併主線＋threat 診斷抽樣速度第一名（Nai 2026-12-18 21:38 定版照成效最高來）：pi mix 雙臂判讀同段各 1408 步、總步數 63120、每對手 200 局、快照 006，A 啟發式 43.0%（先攻 46%／後攻 40%）、快照 54.0%（60%／48%）；B pi mix 啟發式 47.5%（51%／44%）、快照 52.5%（57%／48%）；B−A 啟發式 +4.5pp／快照 −1.5pp，與 128 步偷看 +3.5／−1.5 同向複現，兩軸不同向屬灰區（評估在 Step346 pull 前跑、無 discordant m），Nai 拍板併。SEARCH_DISTILL_MIX 預設 0.75→1.0（標籤＝pi'、拆雙重 prior 錨定，兩臂一致），平行雙臂下拉覆蓋率 ×2 升首選、pi mix 改回退對照（B 臂設 0.75），metrics/log 印 mix 不變。速度：蒐集每決策算 threat_assessment（多回合被斬曲線）但 Step326 起 phi 不入 target、純 metrics 平均，改系統性抽樣 1/16 決策算診斷（DIAG_THREAT_SAMPLE_EVERY=16，不抽 RNG、不改 pi/action/樣本/標籤，訓練語意零變更、不需雙臂驗證，回退改回 1）；metrics 新增 diag_threat_n，估蒐集吞吐 +40%～+130%（估計，上線以 log 局/s 對照舊 1.78 局/s 驗證，增幅 <10% 改查 encode 指紋）。Step348 死碼／Step349 burst tensor 後續未推。接覆蓋率 ×2 雙臂：B 臂權重為起始 checkpoint、兩臂 buffer 同步隔離、mix 1.0 兩臂一致，判讀看配對差＋discordant m＋弱套切片。契約 246/47/24 未動、零新參數。Qt/實機待確認，未宣稱變強。
