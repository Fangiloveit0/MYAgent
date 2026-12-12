# Step72C effects needs_llm 盤點（合成語料 332 例）

- 語料：合成中文技能文字 332 例（`corpus.json`，模仿 WB 卡面句式，非真實卡表；類別件數為設計配比，不代表實卡盛行率）
- 編譯器：`../sv_ai_v2/compile_effects_llm.py` 的 `compile_with_local_heuristic`
- 對照：Step70 語料 222 例 needs_llm 8、靜默 0、過度標記 0；Step72C 新增 110 例對抗性句式（src=step72c）後之統計如下，靜默/過度標記為本輪新發現，待編譯器修正（本輪不改編譯器）
- 分類：exact（完整解析）210、approx（文件化近似）69、needs_llm 53；approx 不計入 exact，覆蓋率含 approx 須連同此行解讀
- **覆蓋率（未標 needs_llm）：279/332 = 84.0%**；needs_llm 53 例（16.0%）
- 結果分類：正確解析 279、正確標記 53、**靜默誤解析（應標未標）0**、過度標記 0
- needs_llm 中仍抽出部分 actions 者 33 例（sim 會執行這些部分效果，需留意 choose/條件類的「全執行」風險），完全無 actions 者 20 例

## 依 schema 可表達程度

| schema | 例數 | needs_llm | 覆蓋率 |
|---|---|---|---|
| exact（完整可表達） | 210 | 0 | 100.0% |
| approx（文件化近似） | 69 | 0 | 100.0% |
| gap（無法表達，應標 needs_llm） | 53 | 53 | 0.0% |

解讀：approx 為已支援但語意經文件化近似且主效果保留（計數器/choose 啟發式/佔位身材等）；gap 被標記是正確行為，真正的問題是其中未被標記的靜默誤解析（整段遺失/錯邊/錯觸發/錯 metric）。

## 未覆蓋句式類型排行（needs_llm 件數）

| 類型 | 例數 | needs_llm | 未覆蓋率 | 其中靜默誤解析 |
|---|---|---|---|---|
| 未知觸發 | 10 | 10 | 100.0% | 0 |
| 替代形態 | 8 | 6 | 75.0% | 0 |
| 對抗性雜項 | 10 | 6 | 60.0% | 0 |
| 交換手牌/手牌干擾 | 6 | 5 | 83.3% | 0 |
| 紋章/倒數 | 6 | 5 | 83.3% | 0 |
| 具名token | 8 | 4 | 50.0% | 0 |
| 條件丟棄 | 10 | 4 | 40.0% | 0 |
| Step70新機制 | 21 | 4 | 19.0% | 0 |
| X點依數量變化 | 21 | 4 | 19.0% | 0 |
| 沉默/失去能力 | 6 | 2 | 33.3% | 0 |
| 召喚衍生物 | 9 | 2 | 22.2% | 0 |
| 選擇模式 | 9 | 1 | 11.1% | 0 |
| WB機制(策動/證據/融合/連携) | 27 | 0 | 0.0% | 0 |
| 其他常駐/限制 | 12 | 0 | 0.0% | 0 |
| 加入手牌/檢索 | 10 | 0 | 0.0% | 0 |
| 回合開始/結束 | 5 | 0 | 0.0% | 0 |
| 回復 | 8 | 0 | 0.0% | 0 |
| 增益/減益 | 16 | 0 | 0.0% | 0 |
| 多段複合 | 10 | 0 | 0.0% | 0 |
| 守衛/gap | 13 | 0 | 0.0% | 0 |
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
| 隨機傷害 | 5 | 0 | 0.0% | 0 |

## 靜默誤解析清單（0 例，最危險：sim 會照錯誤語意執行）


## 過度標記清單（0 例）

- 無

## 分布

- action_types：{'draw': 95, 'dmg_face': 32, 'summon_follower': 29, 'dmg_follower': 21, 'destroy_opp_follower': 21, 'heal': 19, 'gain_keyword': 18, 'discard_hand': 12, 'buff_self': 10, 'add_to_hand': 10, 'destroy_follower': 9, 'buff_follower': 9, 'buff_all_ally': 8, 'dmg_all_opp': 6, 'bounce_follower': 6, 'transform_follower': 5, 'destroy_amulet': 5, 'cost_reduce_hand': 4, 'cost_reduce_self': 4, 'tutor': 4, 'buff_ally': 3, 'restore_pp': 3, 'copy_to_hand': 3, 'remove_keyword': 3, 'silence': 3, 'draw_until': 2, 'ramp': 2, 'copy_follower': 2, 'banish_follower': 2, 'fuse': 2, 'add_earth_sigil': 2, 'shuffle_hand_to_deck': 2, 'steal_follower': 2, 'swap_hands': 2, 'reanimate': 2, 'set_cost_self': 1, 'reduce_opp_pp': 1, 'spellboost_hand': 1, 'gain_max_hp': 1, 'gain_ep': 1, 'gain_sep': 1, 'evolve_follower': 1, 'super_evolve_follower': 1, 'summon_from_deck': 1}
- triggers：{'fanfare': 264, 'last_words': 15, 'act': 8, 'unsupported': 8, 'strike': 4, 'super_evolve': 4, 'end_of_turn': 3, 'opp_end_of_turn': 3, 'start_of_turn': 2, 'attacked': 2, 'evolve': 2, 'spell_played': 2, 'ally_follower_entered': 2, 'strike_destroy': 1, 'ally_follower_destroyed': 1, 'follower_damaged': 1, 'self_entered': 1, 'card_drawn': 1}
- conditions：{'none': 261, 'threshold': 21, 'unsupported': 9, 'rally': 5, 'evidence': 4, 'skybound': 4, 'combo': 3, 'enhance': 3, 'earth_rite': 2, 'burial_rite': 2, 'necromancy': 2, 'overflow': 2, 'faith': 2, 'rally_this_turn': 1, 'spellboost': 1, 'super_evolved_state': 1, 'fusion': 1}
- _COMPLEX_MARKERS 命中：{'倒數': 6, '紋章': 3, '相同攻擊力與生命值': 1, '等同於被破壞': 1, '免疫': 1, '攻擊力變為': 1, '額外回合': 1, '手牌上限+': 1, '取而代之': 1}

## Step72C 結論與剩餘缺口

- 本輪僅擴大語料與盤點，不改編譯器；靜默誤解析與過度標記清單如上，供主代理排修正優先序（靜默優先：未知觸發誤歸fanfare、條件/捨棄/融合段遺失、敵我 metric 誤映射、choose-2/else/雙門檻合併）。
- 仍正確標 needs_llm（不臆測）：激奏/結晶替代形態、紋章/倒數、沉默、交換手牌、具名 token 身材未知、X 依未支援數量來源等——需 schema 擴充或 LLM 補編譯。真實最新 6 彈覆蓋率以 Nai 本機重新 crawl 後 compile 的 effects_audit_report.txt 為準；合成語料類別配比不代表實卡盛行率。
