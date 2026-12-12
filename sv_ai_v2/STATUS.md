# sv_ai_v2 狀態總覽（Step 26）
## 功能
感知（血量/PP/EP/SEP/墓地/場上動態格子）、手牌卡名OCR辨識+費用消歧、場上攻防消歧、記牌器Alt+H、ISMCTS建議Alt+S（含理由標籤）、13套主流構築belief推斷、換牌建議、對局紀錄、訓練續訓+評估退步還原、bench自適應sims、一鍵bat、打包準備、overlay視覺設定（Step21）。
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
## Step26
board特徵通道補齊（費用/潛行/威壓/進化序數/限制碼/受傷/免傷，hand打包）——輸入分布改變，舊權重需重訓；TOKEN_STAT_MAP靜態3種+動態卡池表，具名token查表填身材、未知維持needs_llm；filter_cost exact/min/max legal mask真正過濾；cost_reduce duration完整化（對手回合到期/until_next_turn_end/區域變更清除）；訓練課程（前60%均勻、後40%使用者牌組x3）與評估門檻校準（30局45%→120局43%，攔截率大幅提升）；Gemini審查Step25採納7項。608項測試全過。詳見STEP26_REPORT.md。
## 待實機驗證
Step26 重編譯TOKEN涵蓋/重訓後建議品質/課程輸出與評估耗時；
Step25 計數器推估準確度/特殊模式latch/防呆擴大建議；
Step24 單人模式即時進入/特殊模式標示/主教曝光收斂/Alt+S防呆與勝率顯示、職業圖示與牌庫數字diag裁切（ROI推估待確認）；Step20 對局偵測（選單等待/進對局切換/剩餘牌庫扣手牌/對手推斷 prior）、Step21 overlay 版面、Step22 重編譯後 live 建議品質、live完整對局截圖、bench含forward耗時、mulligan ROI、職業徽章模板、場上辨識門檻、13套build-meta、打包exe。
## 後續路線
實機回報修正 → 以真實 cards.json skill_text 重跑 effects 盤點（盛行率加權）→ 長期訓練累積 → 打包發布決策。
