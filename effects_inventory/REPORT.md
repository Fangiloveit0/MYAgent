# Step70 effects needs_llm 盤點（最新6彈句式強化後）

- 語料：合成中文技能文字 222 例（`corpus.json`，模仿 WB 卡面句式，非真實卡表；類別件數為設計配比，不代表實卡盛行率）
- 編譯器：`../sv_ai_v2/compile_effects_llm.py` 的 `compile_with_local_heuristic`（Step70 擴充）
- 對照：Step34A 語料 201 例 needs_llm 16；Step70 同 201 例 needs_llm 4（原 gap01-12 已支援），擴充至 221 例後 needs_llm 8（全為 gap）、靜默 0、過度標記 0
- 分類：exact（完整解析）164、approx（文件化近似）30、needs_llm 8；approx 不計入 exact，覆蓋率含 approx 須連同此行解讀
- **覆蓋率（未標 needs_llm）：214/222 = 96.4%**；needs_llm 8 例（3.6%）
- 結果分類：正確解析 214、正確標記 8、**靜默誤解析（應標未標）0**、過度標記 0
- needs_llm 中仍抽出部分 actions 者 5 例（sim 會執行這些部分效果，需留意 choose/條件類的「全執行」風險），完全無 actions 者 3 例

## 依 schema 可表達程度

| schema | 例數 | needs_llm | 覆蓋率 |
|---|---|---|---|
| expressible（完整可表達） | 164 | 0 | 100.0% |
| approx（文件化近似） | 50 | 0 | 100.0% |
| gap（無法表達） | 8 | 8 | 0.0% |

解讀：approx 為已支援但語意經文件化近似（計數器/第一選項/佔位身材等，見 STEP70_REPORT 近似清單）；gap 被標記是正確行為，真正的問題是其中未被標記的靜默誤解析。

## 未覆蓋句式類型排行（needs_llm 件數）

| 類型 | 例數 | needs_llm | 未覆蓋率 | 其中靜默誤解析 |
|---|---|---|---|---|
| Step70新機制 | 21 | 4 | 19.0% | 0 |
| 召喚衍生物 | 9 | 2 | 22.2% | 0 |
| X點依數量變化 | 9 | 1 | 11.1% | 0 |
| 守衛/gap | 13 | 1 | 7.7% | 0 |
| WB機制(策動/證據/融合/連携) | 9 | 0 | 0.0% | 0 |
| 其他常駐/限制 | 12 | 0 | 0.0% | 0 |
| 加入手牌/檢索 | 10 | 0 | 0.0% | 0 |
| 回合開始/結束 | 5 | 0 | 0.0% | 0 |
| 回復 | 8 | 0 | 0.0% | 0 |
| 增益/減益 | 16 | 0 | 0.0% | 0 |
| 抽牌 | 5 | 0 | 0.0% | 0 |
| 指定/全體/直傷 | 10 | 0 | 0.0% | 0 |
| 指定破壞 | 9 | 0 | 0.0% | 0 |
| 攻擊時 | 6 | 0 | 0.0% | 0 |
| 既有機制條件 | 8 | 0 | 0.0% | 0 |
| 條件分支 | 11 | 0 | 0.0% | 0 |
| 給予關鍵字 | 9 | 0 | 0.0% | 0 |
| 複合效果 | 5 | 0 | 0.0% | 0 |
| 複製 | 4 | 0 | 0.0% | 0 |
| 謝幕曲 | 5 | 0 | 0.0% | 0 |
| 費用增減/PP | 14 | 0 | 0.0% | 0 |
| 返回手牌/放逐/變身 | 11 | 0 | 0.0% | 0 |
| 進化/超進化 | 5 | 0 | 0.0% | 0 |
| 選擇模式 | 3 | 0 | 0.0% | 0 |
| 隨機傷害 | 5 | 0 | 0.0% | 0 |

## 靜默誤解析清單（0 例，最危險：sim 會照錯誤語意執行）


## 過度標記清單（0 例）

- 無

## 分布

- action_types：{'draw': 53, 'dmg_face': 18, 'dmg_follower': 16, 'heal': 13, 'gain_keyword': 13, 'destroy_opp_follower': 12, 'summon_follower': 12, 'buff_self': 8, 'buff_follower': 8, 'add_to_hand': 8, 'buff_all_ally': 7, 'destroy_follower': 6, 'dmg_all_opp': 5, 'bounce_follower': 5, 'cost_reduce_hand': 4, 'cost_reduce_self': 4, 'tutor': 4, 'transform_follower': 4, 'restore_pp': 3, 'copy_to_hand': 3, 'draw_until': 2, 'buff_ally': 2, 'ramp': 2, 'copy_follower': 2, 'banish_follower': 2, 'add_earth_sigil': 2, 'discard_hand': 2, 'shuffle_hand_to_deck': 2, 'steal_follower': 2, 'set_cost_self': 1, 'reduce_opp_pp': 1, 'fuse': 1, 'spellboost_hand': 1, 'gain_max_hp': 1, 'gain_ep': 1, 'gain_sep': 1, 'destroy_amulet': 1, 'remove_keyword': 1, 'evolve_follower': 1, 'super_evolve_follower': 1, 'reanimate': 1, 'summon_from_deck': 1}
- triggers：{'fanfare': 185, 'last_words': 7, 'act': 5, 'strike': 3, 'super_evolve': 3, 'end_of_turn': 2, 'opp_end_of_turn': 2, 'evolve': 2, 'ally_follower_entered': 2, 'start_of_turn': 1, 'attacked': 1, 'strike_destroy': 1, 'ally_follower_destroyed': 1, 'follower_damaged': 1, 'spell_played': 1}
- conditions：{'none': 186, 'threshold': 13, 'rally': 2, 'combo': 2, 'skybound': 2, 'unsupported': 2, 'evidence': 1, 'rally_this_turn': 1, 'earth_rite': 1, 'burial_rite': 1, 'necromancy': 1, 'overflow': 1, 'spellboost': 1, 'super_evolved_state': 1, 'faith': 1, 'enhance': 1}
- _COMPLEX_MARKERS 命中：{'相同攻擊力與生命值': 1, '等同於被破壞': 1, '交換手牌': 1, '倒數': 1, '紋章': 1}

## Step70 結論與剩餘缺口

- Step70 新增：其他原始消費條件、其他從者 target、多指定、攻防過濾、障壁/光紋、不能被攻擊/不會被能力破壞、進化/超進化 action、亡者召還、破壞護符、移除關鍵字、信仰/奧義/爆能強化/協作條件、進場/使用法術/抽牌/受傷 trigger；未知條件與激奏/結晶/消失/紋章安全抑制（unsupported），不無條件誤觸。
- 仍標 needs_llm（不臆測）：具名衍生物身材未知、召喚等同被破壞身材、抽等同被破壞費用、交換手牌、激奏/結晶替代形態、紋章/倒數、牌堆無重複等未知條件——需形態選擇編碼或 LLM 補編譯。真實最新 6 彈覆蓋率以 Nai 本機重新 crawl 後 compile 的 effects_audit_report.txt 為準。
