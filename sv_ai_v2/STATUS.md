# sv_ai_v2 狀態總覽（Step 23）
## 功能
感知（血量/PP/EP/SEP/墓地/場上動態格子）、手牌卡名OCR辨識+費用消歧、場上攻防消歧、記牌器Alt+H、ISMCTS建議Alt+S（含理由標籤）、13套主流構築belief推斷、換牌建議、對局紀錄、訓練續訓+評估退步還原、bench自適應sims、一鍵bat、打包準備、overlay視覺設定（Step21）。
## effects（Step22 P2 擴充）
effects_v2 附加欄位向後相容（舊 cards.json 可讀、sim 預設行為不變）：action target（隨機/全體/雙方，rng determinized）、新 trigger（回合開始/敵方回合/策動/被攻擊/擊殺/我方死亡）、證據/連携/融合計數器與通用門檻、召喚 HP/token 身分/陣營、加入手牌/檢索/複製/返回/放逐/變身/奪取、choose-one 第一選項、變量數值、費用修正、常駐限制（不能被指定/免傷/不能攻擊/雙重攻擊）。
合成語料 119 例盤點：exact 95 + approx 21 + needs_llm 3，覆蓋率 97.5%（Step21 為 39.5%），靜默誤解析 0。近似與未覆蓋清單見 STEP22_REPORT.md。重編譯後 needs_llm 比例應大幅下降；approx 語意為文件化近似，非完整規則。
## 已實機驗證
ROI校準、OCR數值、手牌辨識、crawl 993張、compile 993張、build-meta 8套40/40（13套待重跑）、train 500ep、overlay/記牌器顯示、Nai皇家牌表匯入。
## 待實機驗證
Step20 對局偵測（選單等待/進對局切換/剩餘牌庫扣手牌/對手推斷 prior）、Step21 overlay 版面、Step22 重編譯後 live 建議品質、live完整對局截圖、bench含forward耗時、mulligan ROI、職業徽章模板、場上辨識門檻、13套build-meta、打包exe。
## 後續路線
實機回報修正 → 以真實 cards.json skill_text 重跑 effects 盤點（盛行率加權）→ 長期訓練累積 → 打包發布決策。

## Step23
訓練配對加入 Nai 證據連携皇家（與13套輪替、評估含該牌組）；sims預設48/目標500ms（bench實測44ms@sims20保守提高）；--mode match-report 對局統計；Gemini審查採納第一批修正（rng逐sim重播種、幽靈反擊/drain、PP鎖定、未知條件False、rally_this_turn、證據對稱、untargetable、set_cost順序）。待實機：bench新推薦、train含使用者牌組、match-report輸出、live計數器累積（延後設計）。
