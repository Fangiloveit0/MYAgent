# 牌效逐張人工編寫流程（Step81）

Nai 定版原則：**爬下來的卡文要用自然語言理解逐張轉成程式碼，
不能直接用腳本自動生成牌效。** 規則式 compile 會漏、會誤解析
（探鼠條件丟棄、徒姬拉怪變佔位、實驗體歷史計數遺失皆為實證），
所以主流核心卡與最新 6 彈卡片的牌效，以人工覆寫
（`effect_overrides.json`，Step79）為準，自動解析只當參考與
未編寫卡的暫時填充。

工具 `manual_authoring.py` 只做四件事：排佇列、給空白工作表、
驗證與交叉核對警告、提交。**它不解析卡文、不預填任何牌效。**

## 流程

於 `sv_ai_v2` 目錄執行（打包版改用
`python main.py --mode manual-effects --manual-cmd <指令>`）：

```text
1. 看佇列 python manual_authoring.py queue --limit 20
2. 產工作表 python manual_authoring.py template <卡名或card_id>
-> manual_work/<card_id>.json（已存在不覆寫）
3. 人工編寫 編輯工作表（見下方填寫規範）
4. 驗證 python manual_authoring.py check manual_work/<card_id>.json
-> 讀回摘要與卡文逐句對照；錯誤必修，警告逐項複核
5. 提交 python manual_authoring.py submit manual_work/<card_id>.json
-> 寫入 effect_overrides.json（Step82：同卡已有舊覆寫時
   新的人工編寫結果直接覆蓋舊筆，重複舊筆一併清除）
6. 生效 python main.py --mode compile --provider local
-> 人工覆寫優先於自動解析；看 effects_audit 覆蓋率
7. 進度 python manual_authoring.py progress
python manual_authoring.py verify-all
```

重做全部牌效前先清除舊覆寫（Step82）：

```text
python manual_authoring.py clear-overrides
-> 舊檔封存為 effect_overrides.bak-<日期時間>.json（可還原），
   overrides 清空；之後逐張 submit 新結果、重跑 compile 生效。
   清除後未編寫卡暫退回自動解析，不要在清除後直接訓練。
```

優先序：主流核心卡且自動解析未完成（P0）> 主流核心卡（P1）>
最新 6 彈未解析（P2）> 最新 6 彈有卡文（P3）> 衍生物（P4）。
舊彈非核心卡不進佇列（Nai 定版只編最新 6 彈）。

## 工作表填寫規範

1. **先讀卡文**：`card.skill_text` 與 `card.evo_skill_text`
逐字讀完。進化文是進化後形態的效果，不要與本體混寫。
2. **寫理解筆記**：`reading_notes` 用自己的話逐段寫：
何時觸發、什麼條件、作用於誰、數字多少、有無代價/上限。
寫不出來代表還沒讀懂，先查證（官網卡面/截圖）再寫。
3. **轉成 effects**：依理解筆記逐段填 `branches`
（trigger + condition + actions）與常駐 `keywords` /
`evo_keywords`。禁止複製自動解析結果充數；自動解析與
理解不一致時以卡文為準，並在筆記註明差異。
4. **註明來源**：`source` 填卡面查證方式（如「官網卡面
2026-12-13 查證」「Nai 截圖卡面」），`author` 填編寫者，
有第二人複核填 `reviewed_by`。
5. **逐項勾 checklist**：觸發/條件/目標/數字/關鍵字/進化文
逐面向核對後才勾。`readback_compared` 須在跑過 `check`、
把讀回摘要與卡文逐句對照後才勾。
6. 白板卡（有文字但無效果，如純敘述）將 `vanilla` 設
`true` 並在筆記說明；卡文含標記時工具會警告複核。

## effects 欄位速查

列舉值以 `compile_effects_llm.py` 的 Literal 為準，寫錯
`check` 會明示報錯。常用對照：

- `target_mode`：`none` / `opp_follower`（打出指定敵從者）/
`my_follower`。隨機/全體填 `none`，目標寫在 action。
- `keywords` / `evo_keywords`：`storm`疾馳、`rush`突進、
`ward`守護、`bane`必殺、`drain`吸血、`ambush`潛伏、
`intimidate`威壓、`barrier`障壁。進化後才有的填
`evo_keywords`，不要填本體 `keywords`。
- branch `trigger`：`fanfare`入場曲/法術使用、`self_entered`
此卡進場（打出/召喚皆觸發，與入場曲不同）、`evolve`進化時、
`super_evolve`超進化時（同時觸發 evolve 分支，勿複製）、
`last_words`謝幕曲、`banished`此卡在戰場消失時（非破壞離場，如理想鄉‧尼坎赫亞；策動耗盡證據歸零為破壞不觸發）、`strike`攻擊時、`act`策動（費用填
`act_cost`）、`start_of_turn`/`end_of_turn` 回合開始/結束、
`ally_follower_entered` 我方其他從者進場等。進化文的
非進化觸發分支加 `evolved_only: true`。
- branch `condition_type`：`none`、`combo`連擊、`earth_rite`
土之秘術、`burial_rite`葬送、`necromancy`死靈術、
`overflow`覺醒、`evidence`證據（場上證據護符攜帶數>=門檻，Step136；消耗以 gain_evidence 負值表達，歸零破壞該護符）、`rally`連携、`fusion`融合、
`enhance`爆能強化、`faith`信仰、`skybound`奧義、
`threshold`通用門檻（填 `condition_metric` +
`condition_op` + `condition_threshold`；常用 metric：
`my_hp`、`opp_hp`、`my_board`、`my_hand`、`my_graveyard`、
`my_other_board_original_cost_1_count`、
`my_other_same_name_entered_count`（另填
`condition_card_name`））。表達不了的條件填 `unsupported`
讓 sim 不發動，並在筆記註明——**不要為了能寫而寫錯**。
- action `action_type`（節錄）：`draw`抽牌、`dmg_face`打臉、
`dmg_follower`/`dmg_all_opp`傷害、`heal`回復、`ramp`跳費、
`buff_self`/`buff_ally`/`buff_all_ally`/`buff_follower`
增益（value=攻擊、secondary_value=生命）、
`destroy_opp_follower`/`destroy_follower`破壞、
`summon_follower`召喚衍生物、`summon_from_deck`牌組拉怪
（filter_cost_max/filter_class_id/distinct_name）、
`gain_keyword`授予關鍵字、`add_to_hand`生成入
手、`tutor`檢索、`reanimate`亡者召還（value=原始費用上限，從已被破壞從者取最高費用層遞補召喚同名複本，不動墓地）、`silence`沉默、
`evolve_follower`/`super_evolve_follower`效果進化。
- action `target`：`self`、`chosen_opp_follower`指定、
`random_opp_follower`隨機（個數 `target_count`）、
`all_opp_followers`/`all_my_followers`/
`all_other_my_followers`全體、`opp_leader`/`my_leader`。
「隨機」與「指定」不可混寫——這是自動解析最常錯的地方。

## 範例（好奇的探鼠，Step70 卡面查證）

卡文要點：1 費 1/1 突進；進場時若場上其他原始消費 1 的
卡片 2 張以上，+2/+1（進化 3/2 是身材，不是本體效果）。

理解筆記寫法：「常駐突進。觸發=此卡進場（召喚亦觸發，
故 self_entered 非 fanfare）。條件=其他原始消費1卡>=2
（排除自身、印刷費用）。效果=自身+2/+1。」

對應 effects（已在 effect_overrides.json 種子中）：

```json
{
"target_mode": "none",
"keywords": ["rush"],
"branches": [{
"trigger": "self_entered",
"condition_type": "threshold",
"condition_metric": "my_other_board_original_cost_1_count",
"condition_op": ">=",
"condition_threshold": 2,
"actions": [{"action_type": "buff_self", "target": "self",
"value": 2, "secondary_value": 1}]
}]
}
```

## 注意

- `check` 的警告是交叉核對（數字/關鍵字/觸發詞在卡文中
找不到依據、疑似漏寫分支），逐項人工複核後可在筆記
註明理由；工具不會自動修正。
- 提交後工作表保留在 `manual_work/`（不進版控）供追溯；
正式紀錄是 `effect_overrides.json` 內的 entry（含
reading_notes/author/日期）。
- 修訂既有覆寫：直接編輯 `effect_overrides.json` 對應
entry，更新 `source` 說明修訂依據，跑 `verify-all`
與 compile 確認。
- 牌效改動會改變訓練分布：累積一批人工覆寫後須重訓，
不要 resume 舊權重（Step73 重設流程）。
