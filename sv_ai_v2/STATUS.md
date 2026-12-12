# sv_ai_v2 狀態總覽（Step 19）
## 功能
感知（血量/PP/EP/SEP/墓地/場上動態格子）、手牌卡名OCR辨識+費用消歧、場上攻防消歧、記牌器Alt+H、ISMCTS建議Alt+S（含理由標籤）、13套主流構築belief推斷、換牌建議、對局紀錄、訓練續訓+評估退步還原、bench自適應sims、一鍵bat、打包準備。
## 已實機驗證
ROI校準、OCR數值、手牌辨識、crawl 993張、compile 993張、build-meta 8套40/40（13套待重跑）、import中速夜魔、train 500ep、overlay/記牌器顯示。
## 待實機驗證
live完整對局截圖、bench含forward耗時、mulligan ROI、職業徽章模板、場上辨識門檻、13套build-meta、Nai皇家牌表匯入、打包exe、Gemini Step17-18審查（503待補）。
## 後續路線
實機回報修正 → 長期訓練累積 → effects needs_llm批次補齊（需評估額度）→ 打包發布決策。
