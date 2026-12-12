# 現環境主流構築蒐集報告（2026-12-12）

## 環境概況

- 現行卡包為第 10 彈 **Deicide in Nacreheim**（2026-10-28 起）；2026-11-26 有一次能力調整（6 張卡上方修正），環境分為調整前／後半，引用牌表時須注意日期。
- ShufflePhase 賽事 top archetypes：Clue Swordcraft、Combo Forestcraft、Midrange Abysscraft、Rabbit Havencraft、Spellboost Runecraft。職業評級（2026-11-13）：主教 > 巫師 > 超越者 > 皇家 ≈ 精靈 > 夜魔 > 龍族。
- SV Match Log（2026-12-05～12-12 集計）遭遇率：Ramp Dragon 17.9%、Midrange Abyss 11.6%、Earth Rite Rune 9.6%、Sephie／實驗體 Rune 9.2%、Rabbit Haven 8.4%；勝率：Rabbit Haven 63.6%、Face Dragon 61.0%、Fusion Portal 57.7%、Tempo Forest 57.5%、Spellboost Rune 57.5%。
- Wiki／GameWith 暫定 Tier 1（11/26 調整後）：Combo Forest、Midrange Abyss；上位候補：Sephie／實驗體 Rune、Tempo Forest、Rabbit Haven、Ramp Dragon。WGP 2026 Day 1（2026-12-10）決賽 8 人全帶精靈，巫師 6 人、夜魔 1 人、主教 1 人。
- Game8 Tier 表（2026-11-04 擷取）Tier 1：Tempo Forest、海賊 Sword、Midrange Abyss、Earth Rite Rune；Tier 2：Fusion Portal、Rabbit Haven、Ramp Dragon、Face Dragon、Combo Forest；Tier 3：Spellboost（リンクル）Rune、AF Portal、Sephie（實驗體）Rune、Clue Sword、連携 Sword。

## 蒐集結果：8 套完整 40 張牌表（7 職業全覆蓋，巫師 2 套）

全部卡名為**日文**（來源站語言），每套合計張數已程式驗證為 40。

| # | Archetype | 職業 (class_id) | 檔案 | 來源 | 可信度 |
|---|-----------|----------------|------|------|--------|
| 1 | Combo Forestcraft | 精靈 (1) | `01_combo_forestcraft.txt` | https://gamewith.jp/shadowverse-wb/559139 | 中：搜尋摘要擷取、合計 40 已驗證；頁面更新日未確認 |
| 2 | Clue Swordcraft | 皇家 (2) | `02_clue_swordcraft.txt` | https://game8.jp/shadowverse-beyond/838129 | 中低：2026-11-07 更新，為 11/26 調整前版本；搜尋摘要擷取 |
| 3 | Sephie Runecraft | 巫師 (3) | `03_sephie_runecraft.txt` | https://gamewith.jp/shadowverse-wb/573926 | 中高：2026-12-10 更新；搜尋摘要擷取、合計 40 已驗證 |
| 4 | Earth Rite Runecraft | 巫師 (3) | `04_earth_rite_runecraft.txt` | https://gamewith.jp/shadowverse-wb/503024 | 高：2026-12-12 更新、A Tier；原頁完整擷取 |
| 5 | Ramp Dragoncraft | 龍族 (4) | `05_ramp_dragoncraft.txt` | https://gamewith.jp/shadowverse-wb/503022 | 高：2026-12-12 更新、S Tier；原頁完整擷取 |
| 6 | Midrange Abysscraft | 夜魔 (5) | `06_midrange_abysscraft.txt` | https://gamewith.jp/shadowverse-wb/503027 | 高：2026-12-12 更新、S Tier、隨從 38／法術 2；原頁完整擷取 |
| 7 | Rabbit Havencraft | 主教 (6) | `07_rabbit_havencraft.txt` | https://gamewith.jp/shadowverse-wb/585590 | 中：搜尋摘要擷取、合計 40 已驗證；頁面更新日未確認 |
| 8 | Fusion Portalcraft | 超越者 (7) | `08_fusion_portalcraft.txt` | https://gamewith.jp/shadowverse-wb/585592 | 中：搜尋摘要擷取、合計 40 已驗證；頁面更新日未確認 |

補充查證紀錄：

- Ramp Dragon 的 Game8 頁（https://game8.jp/shadowverse-beyond/698541 ，2026-11-04 更新）牌表僅列 13 種、合計 **37 張**，不完整，未採用；改用 GameWith 2026-12-12 版。
- GameWith 夜魔其他頁多為舊環境（進化ミッドレンジ標註第 6 彈以前、無課金版）或アンリミ版，均未混用；採用的是ローテーション版ミッドレンジナイトメア。
- ShufflePhase 夜魔核心卡（2026-10-29～11-04，51 套）：Highwire Feline、Gremory Doom Dispeller、Raz Demon on the Drums、Macmillan Reaper of Ceremonies、Netherworld Lieutenant、Hark to the Night Song、Adahime Anathema of Death、Garodeth vs. Zeth、Istyndet vs. Mitilykket、Lilith Enchanting Succubus、Nocturne Postmortem Detective、Void Colonel 等，與本次 GameWith 夜魔牌表方向一致（グレモリー、ラズ、幽冥の中尉、マクミラン、徒姫、ガロダート、イステンデッド、ノクターン、リリム皆在列），可作交叉驗證。

## 產出檔案

目錄：`~/workspace/projects/sv_ai_v2/meta_decks/`

- `01_*.txt` ～ `08_*.txt`：每套文字牌表，格式與 Step 11 `import-deck` 相容（`牌組名稱: xxx`、`卡名 x數量`、`#` 註解，檔頭註明來源與語言）。
- `meta_archetypes_draft.json`：belief tracker 格式草稿。結構為 dict，key 為 class_id 字串（"1"–"7"），value 為 list，每項含 `name`、`prior`、`deck_ids`，另附 `deck_cards`（日文卡名＋張數＋`card_id: null`＋狀態「待對應 card_id」）、`source_url`、`source_note` 等欄位（`sanitize_archetypes` 以 `{**arch}` 保留額外欄位，不會破壞格式）。
- `META_REPORT.md`：本報告。

prior 設定依據：belief 的 prior 是同職業內相對權重。巫師兩套依 SV Match Log 遭遇率 Earth Rite 9.6% vs Sephie 9.2% 設為 0.51／0.49；其餘職業各僅一套，prior 設 1.0。

## 缺漏與待處理事項

1. **card_id 尚未對應（最關鍵）**：本機無真實 `cards.json`（真實資料庫在 Nai 的 Windows 本機，993 張），8 套牌表的 `deck_ids` 目前為空陣列、`deck_cards[].card_id` 為 null。若直接把 draft 改名為 `data/meta_archetypes.json` 使用，`sanitize_archetypes` 會因無合法卡把全部構築移除、belief 退回 fallback。下一步需在 Nai 本機以卡名對應 card_id（或開發對應工具）後填入 `deck_ids`（每張卡重複張數次）。
2. **日文卡名無法直接 import-deck**：Step 11 匯入以繁中卡名精確比對（`normalize_card_name` 正規化後比對），日文名不會命中。文字牌表目前僅供查閱／對應，匯入前須換成繁中名或 card_id。
3. **部分來源未逐頁複核**：Combo Forest、Clue Sword、Sephie Rune、Rabbit Haven、Fusion Portal 五套經搜尋摘要擷取（合計 40 張已驗證），頁面更新日除 Sephie（12-10）、Clue（11-07）外未確認；對應 card_id 時建議順手開原頁核對一遍，特別是 Clue Sword 為 11/26 調整前版本，可能已有新構築（海賊 Sword 為 Game8 Tier 1，可考慮補蒐）。
4. **未蒐集的主流構築**：Tempo Forest、Spellboost Rune、Face Dragon、海賊 Sword、AF Portal 等僅記錄於環境概況，未取得完整牌表；如需擴充 belief 覆蓋（尤其精靈、皇家、龍族的第二構築），可再補。
5. **交付方式未定**：`data/` 被 .gitignore 排除，`meta_archetypes.json` 無法經 GitHub 送到 Nai 本機，需另行決定交付方式（例如把對應完成的 JSON 直接貼給 Nai 存檔，或調整 .gitignore 白名單）。
6. class_id 映射（1 精靈、2 皇家、3 巫師、4 龍族、5 夜魔、6 主教、7 超越者）中 2–7 為依舊 clan 順序推斷、尚未逐一實機驗證（既有技術債），填入 deck_ids 前應先確認。
