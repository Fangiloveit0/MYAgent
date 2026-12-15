import os
import re
import json
import time
import shutil
import argparse
from typing import Literal
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel, Field
from config import CARDS_DB_PATH
from token_stats import (
    build_token_stat_map, is_amulet_token, lookup_token)
from io_utils import atomic_write_json, read_json_with_backup
from effect_overrides import (  # Step79 人工覆寫層
    load_overrides, find_override, apply_override,
    override_coverage)

# Step72：句式 regex 已逾 re 預設快取上限（512），每次編譯
# 全量重編 pattern（實測單卡 0.15s）。提高上限避免 cache thrash。
try:
    re._MAXCACHE = max(re._MAXCACHE, 4096)
except Exception:
    pass

TriggerType = Literal[
    "fanfare",       # 入場曲 / 使用法術時
    "evolve",        # 進化時
    "super_evolve",  # 超進化時
    "last_words",    # 謝幕曲
    "strike",        # 攻擊時
    "end_of_turn",   # 自己回合結束時
    # --- Step 22 新增（附加值，舊 cards.json 不含亦可讀）---
    "start_of_turn",     # 自己回合開始時
    "opp_end_of_turn",   # 敵方回合結束時
    "opp_start_of_turn", # 敵方回合開始時
    "act",               # 策動（護符主動能力；sim 近似見 module_2）
    "attacked",          # 被攻擊時
    "strike_destroy",    # 攻擊並破壞敵方從者時
    "ally_follower_destroyed",  # 自己的從者被破壞時
    # --- Step70 新增 ---
    "self_entered",             # 這張卡片進入戰場時（打出/召喚皆觸發）
    "ally_follower_entered",    # 自己的其他從者進入戰場時
    "opp_follower_entered",     # 敵方從者進入戰場時
    "spell_played",             # 自己使用法術時
    "card_played",              # 自己使用卡片時
    "opp_card_played",          # 線BJ255/CF255 敵方使用卡片時（event_filter_type 區分護符/從者/倒數護符；召喚不算使用）
    "hand_opp_card_played",     # 線CF255 手牌中：敵方使用卡片時
    "card_drawn",               # 自己抽牌時
    "follower_damaged",         # 此從者受到傷害時
    "leader_damaged",           # 自己的主戰者受到傷害時
    "unsupported",              # 未知觸發：sim 不執行，避免誤歸入場
    # --- Step87 新增 ---
    "hand_spellboost",   # 手牌中：自己發動魔力增幅時
    "hand_earth_rite",   # 手牌中：自己發動土之秘術時
    "hand_amulet_act",   # 手牌中：自己進行護符策動時
    "hand_evidence_act", # 手牌中：自己進行證據護符策動時
    "hand_end_of_turn",  # 手牌中：自己回合結束時
    "hand_start_of_turn",  # 線AT254 手牌中：自己回合開始時
    "hand_spell_played",   # 線AT254 手牌中：自己使用法術時
    "hand_discarded",      # 線AT254 手牌中：自己捨棄手牌時（監視其他卡）
    "hand_drawn",          # 線JQ255 手牌中：抽到此卡時（10522110）
    "hand_fusion",       # 與此卡進行融合時（手牌中）
    "hand_ally_evolved",       # Step141 手牌中：自己從者進化時
    "hand_ally_super_evolved", # Step141 手牌中：自己從者超進化時
    "hand_card_played",        # Step141 手牌中：自己使用卡片時
    "opp_spell_played",        # 線BG255 敵方使用法術時（場上）
    "opp_card_played",         # 線BG255 敵方使用卡片時（場上）
    "hand_opp_spell_played",   # 線BG255 手牌中：敵方使用法術時
    "hand_opp_card_played",    # 線BG255 手牌中：敵方使用卡片時
    "hand_opp_start_of_turn",  # 線BG255 手牌中：敵方回合開始時
    "hand_opp_end_of_turn",    # 線BG255 手牌中：敵方回合結束時
    "hand_ally_entered",       # Step152 手牌中：自己從者進場時（event_filter_* 過濾進場者）
    # --- Step99B 新增 ---
    # hand_fusion 是「目標角色」觸發（打出融合卡時，在被打出的
    # 目標卡上執行；素材卡自身的 hand_fusion 不發動——素材若
    # 沿用 hand_fusion，瑟霏等卡被當素材時會誤觸目標效果）。
    # 素材角色融合時另用 hand_fused_as_material（90071210/20
    # 未來/過往之核：被當素材消耗時變身，留在手牌）。
    "hand_fused_as_material",  # 手牌中：此卡被當作融合素材消耗時
    "discarded",         # 此卡被捨棄時
    "clash",             # 交戰時（與從者戰鬥，攻擊/被攻擊皆）
    "ally_evolved",      # 自己的從者進化時（常駐/紋章/信仰）
    "ally_super_evolved",  # 線E12 自己的從者超進化時
    "opp_evolved",       # 線E12 敵方從者進化時
    "opp_super_evolved",  # 線E12 敵方從者超進化時
    "enhance_played",    # 自己以爆能強化使用卡片時
    "amulet_act",        # 場上：自己進行護符策動時
    "evidence_act",      # 場上：自己進行證據護符策動時
    "fusion_performed",  # 自己進行融合時（場上/紋章）
    "amulet_fusion",     # 自己將護符卡進行融合時
    "ally_card_vanished",# 自己卡片在戰場消失時（非破壞離場）
    "ally_amulet_destroyed", # 自己的護符卡被破壞時（Step99 D2）
    "opp_follower_destroyed", # 敵方從者被破壞時（線B12）
    "opp_amulet_destroyed",   # 敵方護符被破壞時（線B12）
    "opp_card_vanished", # 敵方從者卡在戰場上消失時（Step99 D2）
    "sequential_end_of_turn", # 依序發動（sequence_index）
    "leader_healed",     # 自己主戰者回復生命時
    "ally_attack",       # 自己的從者攻擊時（紋章）
    "self_buffed",       # 此卡攻/血因+增加時
    # --- Step136 新增 ---
    "banished",          # 此卡在戰場消失時（非破壞離場，如理想鄉‧尼坎赫亞；策動耗盡證據歸零為破壞，不觸發）
    "left_field",        # 線AK254 此卡離場時（破壞/消失/回手等移動；官方用語集：變身不算離場）
    "deck_end_of_turn",  # Step163 牌堆中：自己回合結束時（10904110 間斷的輪迴‧澤勒爾瞬念召喚）
]

ConditionType = Literal[
    "none",                 # 無條件直接觸發
    "combo",                # 精靈：連擊（本回合已使用卡片數 >= threshold）
    "earth_rite",           # 巫師：土之秘術（消耗場上土之印 >= threshold）
    "necromancy",           # 夢魘：死靈術（消耗墓地 >= threshold）
    "overflow",             # 龍族：覺醒狀態（PP最大值 >= 7）
    "super_evolved_state",  # 通用：處於超進化狀態分支
    "spellboost",           # 巫師：魔力增幅次數 >= threshold
    # --- Step 22 新增 ---
    "evidence",   # 證據：場上證據護符攜帶數 >= threshold（Step136；非回合累積計數器）
    "rally",      # 連携：累計進場從者數 >= threshold
    "fusion",     # 融合：fusion_count >= threshold（近似，見 sim）
    "threshold",  # 通用門檻：condition_metric 以 condition_op 比較 threshold
    # --- Step70 新增 ---
    "enhance",    # 爆能強化：threshold=爆能費用，sim 扣差額 PP
    "enhance_below",  # 線F254：爆能「改為」型互斥基礎段（未付到
    # threshold 段才發；爆能段寫全量單段，禁基礎+delta 分段傷害）
    "faith",      # 信仰：消耗 faith_count >= threshold
    "skybound",   # 奧義/解放奧義：回合+進化次數 >= threshold
    "rally_this_turn", "avarice",  # Step145 貪婪  # 本回合已進行連携（Step72 補 Literal，原遺漏）
    "unsupported",  # 未知/替代費用條件：sim 不發動，避免無條件誤觸
    # --- Step99A 新增 ---
    "target_is_my_amulet",  # Step99A：本 trigger 內先前破壞動作
    # 指定的目標是自己的護符卡（讀 _last_target_is_my_amulet
    # 旗標；破壞分支須排在本分支之前，見 module_2 說明）
    # --- Step99 D1 新增 ---
    "strike_vs_follower",  # 攻擊時：本次攻擊目標為從者（非主戰者；10704110）
    "strike_vs_leader",  # 線A36 攻擊時：本次攻擊目標為主戰者（非從者）
    # --- Step99E 新增 ---
    "used_costs_cover_1_to_8",  # 本局自己已使用的卡片原始消費
    # 包含 1～8 的全部數值（10903210 崩亂的監獄‧阿茲弗特
    # 回合結束自毀條件；sim 以 used_costs 集合判定，
    # threshold 無意義，慣例填 1；metric
    # used_costs_covered_count + threshold 8 + op "==" 為
    # 等價寫法，惟正規寫法用本條件）。
]

# Step 22：action 層目標語意。"" 為舊資料預設，sim 依 action_type
# 與出牌 t_idx 推斷（行為與 Step 21 完全相同）。random_* 用 sim 的
# rng 抽選（determinized：clone 複製 rng 狀態，同一搜尋分支結果一致）；
# chosen_* 為出牌時指定，非 fanfare 觸發無指定時 sim 以最佳目標近似。
TargetType = Literal[
    "", "self", "attacker",
    "chosen_opp_follower", "chosen_my_follower", "chosen_any_follower",
    # --- Step102A 新增：戰場卡片指定（含護符）---
    # 戰場實體（從者＋護符）每方上限 5，與既有出牌指定槽位數
    # （敵方 t=2..6、我方 t=8..12）一致，故以「合併實體索引」
    # 編碼，不動 ACTION_SIZE=160。見 module_2_simulator
    # _board_entities / _resolve_targets chosen_*_card。
    "chosen_any_card", "chosen_opp_card", "chosen_my_card",
    "random_opp_follower", "random_my_follower", "random_follower",
    "all_opp_followers", "all_my_followers", "all_followers",
    "leftmost_my_followers",  # 線JO255 由左數來N張（target_count）
    "chosen_opp_follower_or_leader",  # 線JO255 t_idx=1主戰者
    "all_other_my_followers", "all_other_followers",
    "opp_leader", "my_leader", "both_leaders", "both_players",
    "lowest_hp_leaders",  # 線JP255 生命值最低的全部主戰者
    # --- Step87 新增 ---
    "entered_follower",      # 剛進場者（ally entered 的 context）
    "just_summoned",         # 本分支剛召喚者（複數取全部剛召喚）
    "just_summoned_all",     # Step153 本次結算全部進場者（跨分支）
    "just_added_hand",       # 本分支剛加入手牌者
    "chosen_other_my_follower", "chosen_other_any_follower",
    "random_other_follower_or_leader",  # 線JQ255 隨機其他從者或任一主戰者
    "random_other_my_follower", "random_other_any_follower",
    "highest_atk_opp_follower", "lowest_hp_opp_follower",
    "all_opp_followers_and_leader", "all_followers_and_leaders",
    "all_my_followers_and_leader",  # 線AH254 自方分配含主戰者
    # --- Step103A2 新增：手牌指定（單張）---
    # 手牌指定無 ACTION_SIZE 槽位（t_idx 只編戰場目標），故
    # sim 以啟發式選取最佳手牌（見 module_2_simulator
    # buff_hand_follower_single / spellboost_hand_single），
    # target 僅標示選擇語意與 validator 准入，不經
    # _resolve_targets（手牌 dict 非戰場 Follower）。
    "chosen_my_hand_follower",  # 指定自己手牌中 1 張從者卡
    "chosen_my_hand_spellboost",  # 指定自己手牌中 1 張擁有
    # 【魔力增幅時】的卡片
]

# Step 22：變量數值來源（value_source 非空時，執行值 = 來源計數 * value，
# value 預設倍率 1）。"" 為常數數值（舊行為）。
ValueSource = Literal[
    "", "my_board_count", "opp_board_count", "all_board_count",
    "my_hand_count", "opp_hand_count", "my_graveyard", "opp_graveyard",
    "earth_sigils", "combo_count", "evidence_count", "rally_count",
    "hp_missing", "turn", "faith_count", "skybound_count",
    "opp_faith_count", "opp_combo_count",  # 線C36 敵方信仰/連擊
    "opp_rally_count",  # 線X254 敵方連携
    "my_amulet_count", "opp_amulet_count", "max_pp",  # Step72
    # --- Step111 新增：手牌護符數（10761120 官方「手牌護符數」，
    # 與 my_amulet_count 戰場護符＋土之印區分）、牌堆無重複
    # （10971110 Highlander 條件；亦可作 condition_metric）---
    "my_hand_amulet_count", "deck_no_duplicates", "my_ward",
    "last_drawn_cost",  # 線JP255
    "my_hand_neutral_count",  # Step140
    "evolve_unlocked", "super_evolve_unlocked",  # Step149
    # --- Step87 新增 ---
    "spellboost_count", "self_atk", "self_hp", "self_cost",
    "self_atk_minus_hp",  # Step157 攻防比較
    "artifact_kinds_entered", "prev_turn_attacked_leader",
    "my_evolved_board_count", "my_board_cost_ge5_count",
    "evidence_acted_this_turn", "amulet_acted_this_turn",
    "last_discarded_count", "opp_hp_missing", "combo_plus_one",
    "my_board_original_cost_ge5_count",
    # --- Step99A 新增：本回合被破壞的式神從者原始攻/血合計
    # （90034120 式神‧貴人進場 +X/+Y；sim 在從者破壞路徑
    # _cleanup_dead_followers 累計，回合開始歸零）---
    "destroyed_shikigami_atk_sum_turn",
    "destroyed_shikigami_hp_sum_turn",
    # --- Step99B 新增 ---
    "self_fusion_cost_sum", "fused_count", "self_fusion_kind_count",
    # --- Step99 D1 新增 ---
    "board_count_diff",  # 敵方戰場從者數 − 己方戰場從者數，下限 0（10811110）
    "hp_lead",  # 己方主戰者生命 − 敵方主戰者生命，可為負（10851130）
    "last_shuffled_count",  # 最近一次 shuffle_hand_to_deck 洗回張數（10932120）
    # --- Step99E 新增 ---
    "used_costs_covered_count",  # 本局已使用的卡片原始費用中
    "hand_same_cost_max_count", "last_drawn_cost",  # 線JQ255
    "hand_top3_original_cost_diff",  # 線JS2b 自己-敵方手牌原始消費前3合計差
    "last_discarded_spell_count", "last_banished_deck_count",
    "my_other_same_name_entered_count",  # 線JU255Ab 10844110 +X/+X
    # 1～8 已覆蓋的數值個數（10903210；_metric 由 used_costs
    # 集合計數；threshold 條件可用此 metric + threshold 8
    # + op "==" 表達，惟正規寫法為專用條件
    # used_costs_cover_1_to_8，見 ConditionType）。
]

ActionType = Literal[
    "draw",                 # 抽取 value 張卡片（target=both_players 雙方各抽）
    "dmg_face",             # 對敵方主戰者造成 value 點傷害（target 可改我方/雙方）
    "dmg_follower",         # 對指定敵方從者造成 value 點傷害（target 可隨機/全體）
    "dmg_all_opp",          # 對敵方全體從者造成 value 點傷害
    "heal",                 # 回復我方主戰者 value 點生命（target 可從者）
    "ramp",                 # 我方 PP 最大值 +value
    "buff_self",            # 自身獲得 +value / +secondary_value
    "buff_ally",            # 指定我方從者獲得 +value / +secondary_value
    "buff_all_ally",        # 我方全體從者獲得 +value / +secondary_value
    "destroy_opp_follower", # 直接破壞指定敵方從者
    "summon_follower",      # 召喚 secondary_value 個 ATK=value 的衍生物
                            # （Step22: hp_value 為 HP，0=同 ATK 舊行為；
                            #   token_name 身分、side 陣營 my/opp）
    "gain_keyword",         # 獲得關鍵字 (填入 keyword 欄位，target 可全體)
    "add_earth_sigil",      # 場上增加 value 個土之印計數
    "spellboost_hand",      # 手牌魔力增幅 +value 次
    # --- Step 22 新增 ---
    "destroy_follower",     # 破壞 target 從者（全體/隨機/我方/自身）
    "buff_follower",        # target 從者 +value/+secondary（負值=減益）
    "add_to_hand",          # 生成/回收 value 張卡加入手牌（source/token_name 近似）
    "tutor",                # 從牌庫檢索符合 filter 的卡加入手牌
    "copy_follower",        # 複製 target 從者召喚到我方場上
    "summon_last_vanished", # Step99 D2：召喚最後消失的敵方從者複製體到我方場上（11064120）
    "copy_to_hand",         # 將此卡（或 target 從者原卡）複製加入手牌
    "bounce_follower",      # target 從者返回持有者手牌
    "banish_follower",      # 放逐 target 從者（不進墓地、不觸發謝幕曲）
    "transform_follower",   # target 從者變身為 value/hp_value token
    "restore_pp",           # 回復當回合 PP value 點（不超過最大值）
    "reduce_opp_pp",        # 敵方 PP 最大值 -value（時機近似：立即生效）
    "cost_reduce_hand",     # 手牌中符合 filter 的卡費用 -value
    "cost_reduce_self",     # 此卡費用 -value（靜態，_effective_cost 讀取）
    "set_cost_self",        # 此卡費用變為 value（靜態，可帶 condition）
    "set_cost_hand",        # 線G28：手牌中符合 filter 的卡費用變為 value
    "draw_until",           # 抽牌直到手牌有 value 張
    "discard_hand",         # 捨棄 value 張手牌（rng 隨機近似玩家選擇）
    "banish_hand",          # Step91：手牌消失 value 張（消費最低者優先，同費用隨機；不進墓地、不觸發捨棄）
    "shuffle_hand_to_deck", # value 張手牌洗回牌庫（rng 隨機近似）
    "steal_follower",       # 奪取 target 敵方從者操控權
    "gain_max_hp",          # 我方主戰者生命上限 +value 並回復 value
    "gain_evidence",        # 場上證據護符攜帶數 +value（負值消耗，歸零破壞該護符）
    "fuse",                 # 融合近似：消耗手牌 value 張從者，fusion_count+value
    # --- Step34A 新增（附加值，舊 cards.json 不含亦可讀）---
    "gain_ep",              # 進化點 EP +value（sim 上限 2，見 module_2）
    "gain_sep",             # 超進化點 SEP +value（sim 上限 2）
    # --- Step70 新增 ---
    "evolve_follower",      # 使 target 從者進化（+2/+2，不耗 EP）
    "super_evolve_follower",  # 使 target 從者超進化（+3/+3，不耗 SEP）
    "reanimate",            # 亡者召還：value=原始費用上限，secondary=次數（已被破壞從者最高費用層遞補，同名複本）
    "destroy_amulet",       # 破壞護符（target 決定陣營/全體/隨機）
    "remove_keyword",       # 移除 target 的 keyword
    "gain_faith",           # 信仰值 +value
    "summon_from_deck",     # 從牌組/手牌隨機召喚符合 filter 的從者
    # --- Step72 新增（sim 執行由 Step72 子任務B 處理）---
    "silence",              # 使 target 從者失去所有能力（保留攻防/關鍵字外能力全失）
    "swap_hands",           # 與敵方交換手牌（雙方手牌互換）
    "gain_rally",           # 連携數 +value（計數器近似）
    "cost_increase_hand",   # target 陣營手牌費用 +value（filter_type 過濾）
    # --- Step87 新增 ---
    "gain_emblem",          # 獲得紋章（emblem_branches/countdown 定義）
    "remove_emblems",       # 使紋章消失（side 決定陣營，空=全部）
    "banish_amulet",        # 使護符消失（不觸發謝幕曲，side/all）
    "adjust_countdown",     # 倒數 +/-value（self/同名/全部護符或紋章）
    "distribute_damage",    # 分配 value 總量傷害（貪婪最優分配近似）
    "swap_atk_hp",          # 攻防互換（self 場上或手牌中此卡）
    "add_to_deck",          # 增加 value 張具名卡到牌堆
    "buff_hand_follower",   # 手牌中從者 +value/+secondary（filter 過濾）
    "gain_keyword_hand",    # 手牌中卡獲得 keyword（filter 過濾）
    "copy_opp_deck_to_hand",# 隨機複製敵牌堆 value 張不同卡入手
    "gain_combo",           # 連擊數 +value
    "halve_opp_max_hp",     # 敵主戰者生命最大值減半
    "banish_deck_cards",    # 牌堆符合 filter 者消失
    "destroy_same_name_opp",# 破壞敵方與指定者同名全部
    "set_leader_max_hp",    # 主戰者生命最大值變為 value（side）
    "buff_deck_followers",  # 牌堆全部從者 +value/+secondary
    "gain_graveyard",       # 墓地 +value
    # --- Step99A 新增（已破壞池機制，皆不移除墓地真卡）---
    "copy_from_destroyed",  # 從自己已破壞池隨機複製符合 filter
    # 的卡 1 張（value 張）加入手牌；破壞池為空不發動。
    # 與 add_to_hand source=graveyard 不同：不移除真卡、
    # 不扣墓地計數（10803110、10871130）。
    "summon_from_destroyed",  # 從自己已破壞池隨機召喚符合
    # filter 的卡到戰場；value=種類數、distinct_name=不同名
    # 各 1 張；filter_type=amulet 時登記為護符實體（含倒數/
    # 謝幕曲）；filter_last_words 只取有謝幕曲者。
    # （10663210、10664110、10903210）
    # --- Step99B 新增 ---
    "faith_random_split",   # 天晶的深淵（90034330）：將當前信仰值
                            # 隨機拆為 X+Y+Z（合計=faith_count）：
                            # 剛召喚者 +X/+X、回復主戰者 Y、敵主戰者受 Z 傷
    "transform_self_in_hand",  # 手牌/出牌前變身：原地改寫執行中
                            # 卡片 dict 為 token_name 形態（hand_fusion /
                            # hand_fused_as_material 分支用；場上從者
                            # 變身仍用 transform_follower）
    # --- Step99C 新增（隨機相關機制）---
    "gain_random_keywords",  # 由 keyword_pool 無放回隨機抽 value 個授予
    "trigger_fanfare",      # 再次發動入場曲（10604110 分支(4)遞迴觸發）
    # --- Step99 D1 新增 ---
    "mark_vanish",  # 使 target 從者獲得無法攻擊，並於其持有者回合
                    # 結束時消失（不觸發謝幕曲；10704110）
    # --- Step99E 新增 ---
    "transform_hand_card",  # 手牌變身：指定（近似見 sim）自己手牌
    # 1 張，原地改寫為敵方牌堆隨機 1 張卡的複製（不移除敵方
    # 牌堆真卡；10602210 蒙受侵略的世界，策動）。
    "transform_same_name_hand_deck",  # 線JT255B：自己手牌+牌堆中
                            # 全部 filter_name 同名卡變身為 token_name
                            # （10741310 厭倦的睥睨→焦龍的午睡，identity
                            # 承載新形態身分/效果；執行中卡本身除外）
    "copy_opp_hand_to_hand",  # 隨機複製敵方手牌 value 張不同名卡
    # 加入自己手牌（不移除敵方手牌真卡；10912120 溫泉度假村
    # 的獼猴）。與 copy_opp_deck_to_hand 對稱，來源是敵方
    # 手牌——source 欄位語意皆以執行方為準（"hand" 在
    # summon_from_deck 指自己手牌），無「敵方手牌」值，
    # 故另立 action，不硬套 source。
    "draw_then_summon_drawn",  # 抽 1 張；若為精靈從者卡則召喚到
    # 戰場（不觸發入場曲，觸發進場類能力，與 summon_from_deck
    # 同例），否則留手牌（11014120 播撒生命的異種；發動 2 次
    # 時同一分支內寫 2 次，見 Step 100 草稿）。
    "grant_last_words",  # 使 target 從者獲得謝幕曲（10953310 驅趕
    # 死神）：在目標從者上附加 last_words 分支，召喚 1 張與
    # 目標同名的卡片到戰場（value=次數，預設 1；實作見
    # summon_same_name 與 Follower.granted_branches）。
    "summon_same_name",  # 召喚 1 張與 context 從者（授予謝幕曲時
    # 死亡的目標從者）同名的卡片複本到戰場。僅供 granted
    # last_words 分支內部使用（sim 執行時以 context_follower
    # 傳遞身分）；覆寫檔不直接寫此 action。
    # --- Step103A2 新增：單張手牌指定 ---
    "buff_hand_follower_single",  # 指定 1 張自己手牌中的從者卡
    # +value/+secondary_value（啟發式選取最佳目標，見 sim；
    # 與 buff_hand_follower 全體版區分，10853110）。
    "summon_self_from_deck",  # Step163 將執行中卡片本身由自己牌堆瞬念召喚到戰場（不觸發入場曲；不在牌堆/場滿 no-op，10904110）
    "copy_leftmost_hand",   # 線JS2b：複製自己手牌由左數來 value 張各1張入手（快照後加入，手牌上限截斷）
    "spellboost_hand_single",  # 指定 1 張自己手牌中擁有
    # 【魔力增幅時】的卡片，使其發動 value 次魔力增幅：
    # 該卡 spellboost_count +value，並其 hand_spellboost
    # 分支觸發 value 次（與 spellboost_hand 全體版區分，
    # 10931120）。
]


class AtomicAction(BaseModel):
    action_type: ActionType
    value: int = Field(default=0, description="主要數值：傷害量、抽牌數、回復量、跳費數或攻擊力增益")
    secondary_value: int = Field(default=0, description="次要數值：生命值增益或召喚從者數量")
    keyword: str = Field(default="", description="關鍵字名稱：storm, rush, ward, bane, drain, ambush, intimidate, barrier, light_rune, double_attack（Step91 可授予）、triple_attack（Step103 A1 可授予）、cannot_attack（Step103 A1/D 可授予）")
    # --- Step 22 附加欄位（皆有預設，舊 cards.json 缺欄位仍可讀）---
    target: TargetType = Field(default="", description="目標語意；空=依 action_type 與出牌指定推斷（舊行為）")
    target_count: int = Field(default=1, description="隨機目標個數")
    hp_value: int = Field(default=0, description="召喚/變身 HP；0=同 value（舊行為）")
    token_name: str = Field(default="", description="衍生物/生成卡身分名稱（近似身材見 sim）")
    side: Literal["", "my", "opp"] = Field(default="", description="召喚陣營；空=my（舊行為）")
    value_source: ValueSource = Field(default="", description="變量數值來源；空=常數")
    secondary_source: ValueSource = Field(default="", description="secondary 變量來源（如 +X/+X）")
    source: Literal["", "deck", "graveyard", "generated", "copy_self", "hand", "hand_copy", "deck_copy", "opp_deck_copy"] = Field(
        default="", description="加入手牌來源")
    filter_type: Literal["", "follower", "spell", "amulet"] = Field(
        default="", description="檢索/費用修正/加入手牌的類型過濾")
    filter_cost: int = Field(default=-1, description="費用等於此值過濾；-1=不過濾")
    filter_cost_max: int = Field(default=-1, description="費用至多此值過濾；-1=不過濾")
    # --- Step25B 附加欄位 ---
    filter_cost_min: int = Field(default=-1, description="費用至少此值過濾（檢索/指定目標）；-1=不過濾")
    # --- Step70 攻防過濾 ---
    filter_atk_min: int = Field(default=-1, description="攻擊力至少此值；-1=不過濾")
    filter_atk_max: int = Field(default=-1, description="攻擊力至多此值；-1=不過濾")
    filter_hp_min: int = Field(default=-1, description="生命值至少此值；-1=不過濾")
    filter_hp_max: int = Field(default=-1, description="生命值至多此值；-1=不過濾")
    filter_class_id: int = Field(default=-1, description="職業過濾（0中立1精靈2皇家3巫師4龍族5夜魔6主教7超越者）；-1=不過濾")
    distinct_name: bool = Field(default=False, description="召喚/檢索須不同名稱")
    # --- Step26B 附加欄位 ---
    # --- Step87 附加欄位 ---
    filter_name: str = Field(default="", description="名稱過濾（子字串/全名）")
    filter_trait: str = Field(default="", description="特徵過濾（創造物/巨像/士兵/死者/證據/夜魔等）")
    filter_exclude_trait: str = Field(default="", description="排除特徵（非獵境者等）")
    filter_keyword: str = Field(default="", description="關鍵字過濾（ward 等）")
    filter_evolved: int = Field(default=-1, description="進化狀態過濾 -1不過濾 0進化前 1已進化")
    filter_other: bool = Field(default=False, description="排除自身")
    filter_fusion: bool = Field(default=False, description="只取擁有融合的卡")
    # --- Step99A 附加欄位 ---
    filter_last_words: bool = Field(
        default=False, description="只取擁有謝幕曲的卡"
        "（summon_from_destroyed 10663210/10664110："
        "effects_v2 branches 含 trigger=last_words 者）")
    base_value: int = Field(default=0, description="value_source 基礎值：執行值=base+來源*value")
    secondary_base_value: int = Field(default=0, description="secondary_source 基礎值（線AU254 +X/+X 偏移）")
    value_divisor: int = Field(default=1, description="線BT255：執行值=base+floor(來源/value_divisor)*value（每2個計數減費）")
    generated_cost: int = Field(default=-1, description="生成卡費用覆寫；-1=原費用")
    bonus_atk: int = Field(default=0, description="剛召喚/剛入手者額外攻擊力")
    bonus_hp: int = Field(default=0, description="剛召喚/剛入手者額外生命值")
    remove_last_words: bool = Field(default=False, description="生成/召喚者失去謝幕曲")
    emblem_branches: list = Field(default_factory=list, description="gain_emblem 紋章分支定義")
    emblem_countdown: int = Field(default=-1, description="紋章倒數；-1=無倒數")
    target_count_source: ValueSource = Field(default="", description="target_count 變量來源")
    duration: Literal["", "until_end_of_turn", "next_turn",
                      "until_next_turn_end", "permanent",
                      "until_end_of_opponent_turn",
                      "until_opp_end_of_turn"] = Field(
        default="", description="持續時間；空/permanent=永久（舊行為）、"
        "until_end_of_turn=本回合（任一玩家回合結束到期）、"
        "next_turn=下個自己的回合、"
        "until_next_turn_end=直到下個自己的回合結束（費用修正）、"
        "until_end_of_opponent_turn/until_opp_end_of_turn="
        "到敵方回合結束為止（費用修正專用新軌，見 module_2；"
        "Step103 A1 起關鍵字授予亦可用，如 10821120 夏莉，"
        "見 module_2 temp_keywords_opp_end）")
    # --- Step99C 附加欄位 ---
    keyword_pool: list = Field(
        default_factory=list,
        description="gain_random_keywords 候選關鍵字池"
                    "（validator 檢查每項皆在 _KEYWORDS 內）")
    filter_damaged: bool = Field(
        default=False,
        description="只取已受到傷害的從者（當前 hp < max_hp）")
    # --- Step156 同一隨機目標 ---
    same_target_as_previous: bool = Field(
        default=False,
        description="沿用同分支前一 action 的隨機選取目標"
                    "（「使1張隨機X獲得A與B」同一張時，"
                    "第二個 action 填 true）")
    # --- Step161 隨機捨棄 vs 指定捨棄 ---
    pick_lowest_cost: bool = Field(
        default=False,
        description="線A36 手牌費用修正取費用最低者（secondary_value"
                    " 張數上限內；預設取最高，玩家選擇近似）")
    random_choice: bool = Field(
        default=False,
        description="捨棄為隨機（「隨機捨棄N張手牌」填 true，"
                    "sim 以 rng 選牌；指定捨棄填 false，sim 以"
                    "玩家選擇啟發式捨費用最高者）")
    token_names: list = Field(default_factory=list, description="線JQ255 summon 隨機擇一具名")
    emblem_suppress_fanfare_enhance: bool = Field(default=False, description="線JQ255 紋章抑制入場曲/爆能（10554110）")
    destroy_emblem: bool = Field(default=False, description="線JQ255 remove_emblems 以破壞移除觸發謝幕曲")
    filter_cost_in: list = Field(default_factory=list, description="線JQ255 費用集合過濾（banish_deck_cards）")
    counts_as_draw: bool = Field(default=False, description="tutor 抽出算抽牌")


class ConditionalBranch(BaseModel):
    trigger: TriggerType = Field(description="發動時機，法術與護符入場效果統一填 fanfare")
    condition_type: ConditionType = Field(default="none", description="發動所需的前置機制條件")
    condition_threshold: int = Field(default=0, description="條件門檻數值，例如連擊2填2、土之秘術1填1、覺醒填7")
    actions: list[AtomicAction] = Field(default_factory=list, description="條件滿足時依序執行的原子動作列表")
    # --- Step 22 附加欄位 ---
    condition_metric: str = Field(default="", description="threshold 條件的量測名（my_hp/my_board/my_hand/my_graveyard/earth_sigils/opp_ward 等）")
    condition_op: Literal[">=", "<=", ">", "<", "==", "in"] = Field(default=">=", description="threshold 比較運算子")
    condition_values: list[int] = Field(default_factory=list, description="線JQ255 condition_op=in 數值集合")
    condition_card_name: str = Field(default="", description="同名歷史條件的卡名；metric=my_other_same_name_entered_count 時填引號內卡名，空=此卡自身名稱")
    choose_group: int = Field(default=0, description="choose-one 群組 id；0=非選擇，>0 同群組由 sim 依局面價值選最佳 branch（Step25B）")
    choose_pick: int = Field(default=1, description="線AY254：同 choose_group 每次挑選個數（任選2/3項）；<=1 選一，>=候選數全取")
    # --- Step25B 策動附加欄位（預設 0/False=舊行為：免費、一次性）---
    act_cost: int = Field(default=0, description="策動費用（PP）；trigger=act 時 sim 觸發前檢查並扣除，PP 不足不觸發")
    act_repeatable: bool = Field(default=False, description="可重複策動；sim 於回合開始依局面價值重複觸發（近似，見 module_2）")
    partial: bool = Field(default=False, description="Step74：段落僅部分解析（needs_llm）；sim 抑制高風險 partial branch")
    # --- Step87 附加欄位 ---
    unevolved_only: bool = Field(default=False, description="僅進化前生效")
    once_per_turn: bool = Field(default=False, description="每個自己的回合僅限1次（敵方回合不發動亦不消耗，持有者回合開始重置；線CN255）")
    event_filter_name: str = Field(default="", description="事件對象名稱過濾")
    event_filter_trait: str = Field(default="", description="事件對象特徵過濾")
    event_filter_cost_min: int = Field(default=-1, description="事件對象費用下限")
    event_filter_cost_max: int = Field(default=-1, description="事件對象費用上限")
    event_filter_class_id: int = Field(default=-1, description="事件對象職業")
    # --- Step103D 新增 ---
    event_filter_type: str = Field(default="", description="事件對象類型過濾（follower/spell/amulet/countdown_amulet；11004110 紋章僅從者卡使用時觸發，sim 以 _card_filter_ok 比對 context_card 的 type）")
    event_other: bool = Field(default=False, description="事件對象須為其他卡")
    event_self: bool = Field(default=False, description="線JT255B：事件對象須為自身（當這張卡片進化時=ally_evolved+event_self，10724110）")
    event_own_turn: bool = Field(default=False, description="僅自己回合觸發")
    # --- Step103B 附加欄位（10864110 躍進的姊妹紋章）---
    event_filter_super_evolved: bool = Field(
        default=False,
        description="事件攻擊者須為已超進化（僅 ally_attack／"
                    "strike 觸發有效：ally_attack 取 context_follower、"
                    "strike 取 self_follower；其餘觸發視為不滿足）")
    event_target_is_follower: bool = Field(
        default=False,
        description="本次攻擊目標須為從者（僅 ally_attack 觸發有效，"
                    "讀 step() 攻擊流程所設 _last_attack_vs_follower；"
                    "其餘觸發視為不滿足）")
    sequence_index: int = Field(default=0, description="依序發動序號（1起）")
    # --- Step99C 附加欄位（隨機挑選，與 choose_group 擇優選一區分）---
    random_group: int = Field(
        default=0,
        description="隨機挑選群組 id；0=非隨機，>0 同群組為候選池，"
                    "執行時 sim 以 rng 無放回隨機挑 random_pick 個執行")
    random_pick: int = Field(
        default=0,
        description="random_group 每次執行的挑選個數；<=0 視為 1，"
                    ">= 候選數時全取（同組各分支應填相同值，取最大值）")
    random_unactivated: bool = Field(default=False, description="線JQ255 隨機未發動能力（10574110）")


class CardCompiledSchema(BaseModel):
    target_mode: Literal["none", "opp_follower", "my_follower",
                         # Step102A：戰場卡片指定（含護符）。出牌
                         # 指定槽位沿用既有 5 格/方（合併實體索引），
                         # 不動 ACTION_SIZE；super_evolve 等非出牌
                         # 觸發無目標槽位，sim 以啟發式決定目標。
                         "any_card", "opp_card", "my_card"] = Field(
        default="none",
        description="打出此卡時是否需要手動指定單一目標；全體傷害或隨機目標填 none"
    )
    keywords: list[Literal["storm", "rush", "ward", "bane", "drain", "ambush", "intimidate", "barrier", "light_rune"]] = Field(
        default_factory=list,
        description="卡片自帶的常駐關鍵字"
    )
    is_earth_sigil: bool = Field(default=False, description="此卡片本身是否具有「土之印」屬性")
    is_emblem: bool = Field(default=False, description="Step74：此卡片本身是否為紋章（主戰者常駐，不佔格）")
    branches: list[ConditionalBranch] = Field(default_factory=list, description="所有效果與超進化/連擊/土印分支")
    # --- Step 22 常駐限制旗標（預設 False=舊行為）---
    untargetable: bool = Field(default=False, description="不能被指定為能力目標（mask 排除，隨機/全體不受影響）")
    immune_damage: bool = Field(default=False, description="不會受到傷害（近似：能力與戰鬥傷害皆免）")
    cannot_attack: bool = Field(default=False, description="不能攻擊")
    double_attack: bool = Field(default=False, description="每回合可攻擊兩次（近似）")
    # --- Step70 常駐旗標 ---
    cannot_be_attacked: bool = Field(default=False, description="不能被攻擊")
    cannot_be_destroyed_by_effects: bool = Field(
        default=False, description="不會被能力破壞（戰鬥/必殺仍可破壞）")
    must_be_targeted: bool = Field(
        default=False, description="敵方能力只能選擇此從者")
    # --- Step75 進化形態（evo_skill_text）---
    evo_keywords: list = Field(
        default_factory=list,
        description="進化後形態常駐關鍵字（進化/超進化時套用）")
    cannot_evolve: bool = Field(
        default=False, description="不能進化（耗點進化/超進化皆不可）")
    # --- Step87 常駐欄位 ---
    countdown: int = Field(default=-1, description="倒數護符/紋章倒數；-1=無")
    attack_count: int = Field(default=1, description="每回合可攻擊次數")
    ignore_ward: bool = Field(default=False, description="可無視守護攻擊")
    fusion_target: str = Field(default="", description="融合對象（卡片/護符卡/特徵）")
    light_rune: bool = Field(default=False, description="光紋（常駐標記）")
    # --- Step99B 常駐旗標 ---
    # --- Step154 傷害上限常駐（巨化熊 10711110）---
    damage_cap_threshold: int = Field(
        default=0, description="受到此值以上傷害時轉變；0=無")
    damage_cap_value: int = Field(
        default=0, description="傷害上限轉變後的點數")
    # --- Step156 離場消失常駐（90051130 怨靈）---
    vanish_on_leave: bool = Field(
        default=False,
        description="離開戰場時消失：破壞/返回手牌改為消失"
                    "（不進墓地、不觸發謝幕曲）")
    unusable: bool = Field(
        default=False,
        description="無法使用（90071210/20 未來/過往之核）："
                    "sim 出牌流程拒絕打出，legal mask 不列出")


SYSTEM_PROMPT = """你是一個《闇影詩章：凌越世界（Shadowverse: Worlds Beyond）》卡牌規則編譯器。
請將輸入的繁體中文卡片能力原文，精準轉譯為符合 JSON Schema 的結構化效果樹。

編譯規則：
1. 拆分主幹與分支：若卡片同時有「入場曲 抽1張牌」與「超進化時 給予敵方主戰者3點傷害」，請拆分為兩筆 ConditionalBranch（一筆 trigger=fanfare，一筆 trigger=super_evolve）。
2. 連擊（Combo）：若原文出現「連擊_X」或「若本回合中已使用的卡片為X張以上」，設定 condition_type="combo", condition_threshold=X。
3. 土之秘術：若原文出現「土之秘術_X」或「消耗X個土之印」，設定 condition_type="earth_rite", condition_threshold=X。
5. 超進化分支：
   - 若為「超進化時 ...」，設定 trigger="super_evolve", condition_type="none"。
   - 若為「入場曲 ...；若自己已超進化，則額外...」，前者為 condition_type="none"，後者為 trigger="fanfare", condition_type="super_evolved_state"。
   - 「進化時 ...」設定 trigger="evolve"（超進化時兩者皆觸發，由模擬器處理，勿自行複製分支）。
   - 輸入若分「本體文/進化文」兩段：進化文的常駐關鍵字填 evo_keywords（勿填 keywords），進化文的謝幕曲/攻擊時等非進化觸發分支加 evolved_only=true。
6. 目標模式判定：只有明確寫「給予1個敵方從者...」或「破壞1個敵方從者」時 target_mode 才填 "opp_follower"；寫「給予1個自己的從者...」填 "my_follower"；寫「隨機1個」或「全體」一律填 "none"。Step102A：寫「指定1張戰場上的卡片」（從者或護符皆可）填 "any_card"；寫「指定1張敵方戰場上的卡片」填 "opp_card"；寫「指定1張自己戰場上的卡片」填 "my_card"；對應 action.target 用 chosen_any_card / chosen_opp_card / chosen_my_card（破壞/放逐動作依目標實體類型分派，從者走從者路徑、護符走護符路徑）。注意：target_mode 只描述「出牌時」的指定；超進化時等非出牌觸發的指定不在此填（sim 以啟發式決定目標）。
7. 無能力白板卡請回傳空的 keywords 與 branches 陣列。
8. Step22 目標語意：隨機/全體/雙方目標填 action.target（如 random_opp_follower、
   all_followers、both_leaders），隨機個數填 target_count；指定單體填 chosen_*。
9. 策動 trigger="act"，策動費用填 branch.act_cost（PP），卡面寫可重複/
   多次策動時 act_repeatable=true；回合開始 trigger="start_of_turn"；
   證據/連携/融合填 condition_type=evidence/rally/fusion 與門檻；
   生命/場面/手牌/墓地門檻填 condition_type="threshold" +
   condition_metric + condition_op；「自己戰場上其他原始消費為N
   的卡片張數為M以上」填 condition_metric=
   "my_other_board_original_cost_N_count"、threshold=M；
   「本次對戰中自己已進入戰場的其他『X』張數為M以上」填
   condition_metric="my_other_same_name_entered_count"、
   condition_card_name="X"、threshold=M；「當這張卡片進入
   戰場時」trigger="self_entered"（非入場曲，召喚亦觸發）。
10. 召喚 HP 填 hp_value、衍生物名填 token_name、敵方場上召喚 side="opp"；
    加入手牌/檢索/複製/返回/放逐/變身用對應 action_type，檢索與指定/
    隨機/全體目標的費用範圍皆填 filter_cost（等於）/filter_cost_max
    （以下）/filter_cost_min（以上），範圍同時填 min+max；
    choose-one 拆成多個 branch 並給相同 choose_group（>0，sim 依局面選最佳）；
    X 依數量變化填 value_source（value 為倍率）；減費填 cost_reduce_*，
    回復/獲得進化點填 gain_ep、超進化點填 gain_sep；
    本回合填 duration="until_end_of_turn"、下個自己的回合填
    duration="next_turn"、直到下個自己的回合結束填
    duration="until_next_turn_end"、永久填 duration="permanent"（或留空）。
11. Step70：障壁 keyword="barrier"（「護盾」非 WB 關鍵字，勿映射）、光紋 untargetable=true；
    其他自己的從者全體 target="all_other_my_followers"；
    多指定目標 target_count=N；攻擊力/生命值過濾填 filter_atk_* /
    filter_hp_*；使從者進化/超進化用 evolve_follower /
    super_evolve_follower；亡者召還_N 用 reanimate value=N；
    破壞護符 destroy_amulet、移除關鍵字 remove_keyword；
    從牌組隨機召喚用 summon_from_deck（filter_cost_max/min、
    filter_class_id、distinct_name）；
    爆能強化_N condition_type="enhance" threshold=N；
    信仰_N condition_type="faith"、奧義 threshold=10、
    解放奧義 threshold=15（condition_type="skybound"）；
    激奏/結晶替代費用與未知條件 condition_type="unsupported"，
    未知觸發 trigger="unsupported"，不得無條件執行。
12. Step72：使從者失去所有能力/沉默用 silence（target 依指定/隨機/全體/自身）；
    交換雙方手牌用 swap_hands；連携數+N 用 gain_rally；
    手牌費用+N 用 cost_increase_hand（target=opp_leader/my_leader）；
    任一從者指定 target="chosen_any_follower"；其他所有從者
    target="all_other_followers"；紋章/倒數/封印/不能使用卡片
    無對應 action，不得臆測（規則式標 needs_llm）。
13. Step99A 已破壞池機制（墓地身分在 sim 的 graveyard_cards）：
    「將1張與本次對戰中自己已被破壞的從者卡同名的卡片增加到
    手牌」用 copy_from_destroyed（filter_type="follower"，
    創造物加 filter_trait="創造物"；複製、不移除墓地真卡）；
    「隨機召喚1張與已被破壞的卡同名的卡片到戰場」用
    summon_from_destroyed（value=種類數、distinct_name=true
    時不同名各1張；護符加 filter_type="amulet"；「原始消費2
    以下且擁有謝幕曲」加 filter_cost_max=2、
    filter_last_words=true；同樣不移除墓地真卡）。
    「指定1張戰場上的其他卡片。將其破壞。如果指定的是自己的
    護符卡，則……」拆兩分支：破壞用 destroy_follower
    target="chosen_any_follower"（動作編碼只能指定從者，護符
    目標無法指定，見限制）；獎勵分支 condition_type=
    "target_is_my_amulet"，須排在破壞分支之後（sim 以旗標傳遞，
    從者被破壞時不發動，保守低估）。
    「本回合中自己已被破壞的式神從者原始攻擊力/生命值合計」
    用 buff_self + value_source=
    "destroyed_shikigami_atk_sum_turn"、secondary_source=
    "destroyed_shikigami_hp_sum_turn"（value 與 secondary_value
    皆填 1 作倍率，trigger="self_entered"）。"""


def compile_with_gemini(card_payload: str, model_name: str) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client()
    resp = client.models.generate_content(
        model=model_name,
        contents=card_payload,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=CardCompiledSchema,
            temperature=0.0,
        ),
    )
    return json.loads(resp.text)


def compile_with_openai(card_payload: str, model_name: str) -> dict:
    from openai import OpenAI
    client = OpenAI()
    resp = client.beta.chat.completions.parse(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": card_payload},
        ],
        response_format=CardCompiledSchema,
        temperature=0.0,
    )
    return resp.choices[0].message.parsed.model_dump()


# --- 規則式效果編譯（Step 6）---
# 無 LLM 金鑰時的 fallback：解析中文 skill_text 常見模式產出
# effects_v2。無法可靠解析的段落標記 needs_llm（附 unparsed
# 段落），供之後 LLM 編譯只處理這些卡並統計覆蓋率。契約
# target_mode / keywords / branches 結構不變，needs_llm 與
# unparsed_segments 為附加 metadata，模擬器忽略。

# 線A35：官方職業名「皇家護衛」原只認「皇家」，殘字「護衛」
# 被檢索形誤作特徵 filter_trait；長名須在「皇家」之前。
_CLASS_ZH = {"中立": 0, "精靈": 1, "皇家護衛": 2, "皇家": 2, "巫師": 3,
             "龍族": 4, "夜魔": 5, "夢魘": 5, "闇影": 5,
             "主教": 6, "超越者": 7}

_KEYWORD_ZH = {"疾馳": "storm", "突進": "rush", "守護": "ward",
               "必殺": "bane", "吸血": "drain", "潛伏": "ambush",
               "潛行": "ambush", "威壓": "intimidate",
               "威懾": "intimidate", "障壁": "barrier",
               "屏障": "barrier",  # 線AL254 別名
               # 線E24：光紋原不在通用表——自授予/全體/多指定/
               # 隨機/手牌授予、失去、filter_keyword、召喚 token
               # 關鍵字、檢索限定全漏解析且洩漏為自身常駐，
               # 僅單指定授予靠特例；入表後走通用句式。
               "光紋": "light_rune",
               "雙重攻擊": "double_attack",
               "三重攻擊": "triple_attack"}

# 觸發標記 → trigger（長標記優先，避免「超進化時」被「進化時」吃掉；
# Step22 新增回合開始/敵方回合/策動/被攻擊/擊殺/我方死亡觸發）
_TRIGGER_MARKERS = [
    # 線C31：任何/任一/每位/所有/雙方玩家監視原被子字串誤歸
    # 自身/自己觸發（任何從者攻擊->strike、任一從者進化->
    # evolve、每位玩家抽牌->card_drawn，needs_llm 仍執行）；
    # sim 無全體監視分派，安全抑制。我方回合開始/結束原靠
    # 裸「回合開始時」命中、主語殘渣誤標 needs_llm。我方/敵方
    # 卡片消失變體原 unsupported（sim ally/opp_card_vanished
    # 已有分派，自己的/敵方的版已映射，僅我方/裸敵方漏）。
    # 手牌中護符消失/我方被破壞監視原誤歸場上 trigger 在場
    # 上誤發（C28 漏護符消失與我方主語），抑制。自己/我方
    # 發動魔力增幅原誤歸 fanfare 打出即發，比照土之秘術
    # hand_earth_rite 映射 hand_spellboost；敵方版抑制。
    # 句首裸「魔力增幅時/融合時」由 _split_segments 正規化
    # 為 token 標記（避免切碎「擁有魔力增幅時的卡片」限定句）。
    ("\x00SBTRIG\x00", "hand_spellboost"),
    ("\x00FUTRIG\x00", "unsupported"),
    # 線H31：謝幕曲發動監視原被「謝幕曲」標記切段誤歸自身
    # 謝幕曲（needs_llm=False）；sim 無謝幕曲發動監視分派，
    # 安全抑制（同入場曲發動時監視）。這張卡片/此卡片/
    # 這張從者被破壞=自身謝幕曲（原 unsupported 漏發）；
    # 其他自己的/其他敵方從者被破壞監視原 unsupported
    # （自己的其他/敵方其他已映射，僅語序變體漏）。
    ("自己的從者謝幕曲發動時", "unsupported"),
    ("我方從者謝幕曲發動時", "unsupported"),
    ("敵方從者謝幕曲發動時", "unsupported"),
    ("自己的謝幕曲發動時", "unsupported"),
    ("謝幕曲發動時", "unsupported"),
    ("這張卡片被破壞時", "last_words"),
    ("此卡片被破壞時", "last_words"),
    ("這張從者被破壞時", "last_words"),
    ("其他自己的從者被破壞時", "ally_follower_destroyed"),
    ("其他我方從者被破壞時", "ally_follower_destroyed"),
    ("其他敵方從者被破壞時", "opp_follower_destroyed"),
    *[(_s + _e, "unsupported")
      for _s in ("任何玩家", "任一玩家", "每位玩家", "每名玩家",
                 "所有玩家", "雙方玩家", "每個玩家",
                 "任何玩家的", "任一玩家的", "每位玩家的",
                 "每名玩家的", "所有玩家的", "雙方玩家的",
                 "任何從者", "任一從者", "任何主戰者",
                 "任一主戰者", "任何卡片", "任一卡片",
                 "任何護符", "任一護符")
      for _e in ("攻擊時", "超進化時", "進化時", "被破壞時",
                 "消失時", "進入戰場時", "進場時", "使用法術時",
                 "使用卡片時", "使用護符時", "使用護符卡時",
                 "使用倒數護符時", "使用倒數護符卡時", "抽牌時",
                 "抽取卡片時", "回合開始時", "回合結束時",
                 "受到傷害時", "回復生命時", "被攻擊時",
                 "交戰時")],
    # 線H32：友方主語監視原多誤 unsupported 漏發或殘渣誤標
    # needs_llm（友方從者被破壞/消失/進場、主戰者受傷回復、
    # 使用/抽牌）；手牌中友方監視原誤歸場上 trigger 在場上
    # 誤發（進化->ally_evolved、使用->card_played、回合結束
    # ->end_of_turn）；自己的/我方/友方護符・證據策動時原
    # unsupported、自己的證據護符策動時甚至誤歸 fanfare
    # 打出即發且不標 needs_llm；友方發動土之秘術/魔力增幅
    # 同誤歸 fanfare。sim 已有對應分派，照自己/我方版映射。
    # 每個自己的/敵方的回合原殘渣誤標 needs_llm；下一個
    # 回合原誤歸每回合 trigger 重複執行，抑制（同下個）。
    *[("手牌中" + _p + _w + _c, _t)
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _c, _t in (
          ("友方其他從者超進化時", "hand_ally_super_evolved"),
          ("友方從者超進化時", "hand_ally_super_evolved"),
          ("友方其他從者進化時", "hand_ally_evolved"),
          ("友方從者進化時", "hand_ally_evolved"),
          ("友方其他從者進入戰場時", "hand_ally_entered"),
          ("友方從者進入戰場時", "hand_ally_entered"),
          ("友方其他從者進場時", "hand_ally_entered"),
          ("友方從者進場時", "hand_ally_entered"),
          ("友方從者入場時", "hand_ally_entered"),
          ("友方從者登場時", "hand_ally_entered"),
          ("友方使用卡片時", "hand_card_played"),
          ("友方捨棄手牌時", "hand_discarded"),
          ("友方捨棄卡片時", "hand_discarded"),
          ("友方使用法術時", "hand_spell_played"),
          ("友方的回合結束時", "hand_end_of_turn"),
          ("友方回合結束時", "hand_end_of_turn"),
          ("友方的回合開始時", "hand_start_of_turn"),
          ("友方回合開始時", "hand_start_of_turn"),
          ("友方進行證據護符策動時", "hand_evidence_act"),
          ("友方證據護符策動時", "hand_evidence_act"),
          ("友方策動證據護符時", "hand_evidence_act"),
          ("友方進行護符策動時", "hand_amulet_act"),
          ("友方護符策動時", "hand_amulet_act"),
          ("友方策動護符時", "hand_amulet_act"),
          ("自己的證據護符策動時", "hand_evidence_act"),
          ("我方證據護符策動時", "hand_evidence_act"),
          ("自己的護符策動時", "hand_amulet_act"),
          ("我方護符策動時", "hand_amulet_act"),
          ("友方發動土之秘術時", "hand_earth_rite"),
          ("友方發動魔力增幅時", "hand_spellboost"),
          ("友方其他從者被破壞時", "unsupported"),
          ("友方從者被破壞時", "unsupported"),
          ("友方從者消失時", "unsupported"),
          ("友方其他從者攻擊時", "unsupported"),
          ("友方從者攻擊時", "unsupported"),
          ("友方抽牌時", "unsupported"),
          ("友方主戰者受到傷害時", "unsupported"),
          ("友方主戰者回復生命時", "unsupported"),
      )],
    ("友方其他從者被破壞時", "ally_follower_destroyed"),
    ("友方的從者被破壞時", "ally_follower_destroyed"),
    ("友方從者被破壞時", "ally_follower_destroyed"),
    ("友方其他護符被破壞時", "ally_amulet_destroyed"),
    ("友方的護符被破壞時", "ally_amulet_destroyed"),
    ("友方護符被破壞時", "ally_amulet_destroyed"),
    ("友方其他從者消失時", "ally_card_vanished"),
    ("友方其他護符消失時", "ally_card_vanished"),
    ("友方其他卡片消失時", "ally_card_vanished"),
    ("友方從者消失時", "ally_card_vanished"),
    ("友方護符消失時", "ally_card_vanished"),
    ("友方卡片消失時", "ally_card_vanished"),
    ("友方其他從者進入戰場時", "ally_follower_entered"),
    ("友方從者進入戰場時", "ally_follower_entered"),
    ("友方其他從者進場時", "ally_follower_entered"),
    ("友方從者進場時", "ally_follower_entered"),
    ("友方從者入場時", "ally_follower_entered"),
    ("友方從者登場時", "ally_follower_entered"),
    ("友方主戰者受到傷害時", "leader_damaged"),
    ("友方主戰者回復生命時", "leader_healed"),
    ("友方使用法術時", "spell_played"),
    ("友方使用卡片時", "card_played"),
    ("友方抽取卡片時", "card_drawn"),
    ("友方抽牌時", "card_drawn"),
    ("友方進行融合時", "fusion_performed"),
    ("自己的證據護符策動時", "evidence_act"),
    ("我方證據護符策動時", "evidence_act"),
    ("友方進行證據護符策動時", "evidence_act"),
    ("友方證據護符策動時", "evidence_act"),
    ("友方策動證據護符時", "evidence_act"),
    ("敵方證據護符策動時", "unsupported"),
    ("自己的護符策動時", "amulet_act"),
    ("我方護符策動時", "amulet_act"),
    ("友方進行護符策動時", "amulet_act"),
    ("友方護符策動時", "amulet_act"),
    ("友方策動護符時", "amulet_act"),
    ("敵方的護符策動時", "unsupported"),
    ("敵方護符策動時", "unsupported"),
    ("友方發動土之秘術時", "hand_earth_rite"),
    ("友方發動魔力增幅時", "hand_spellboost"),
    *[(_s + _e, _pre + _b)
      for _s, _pre in (("每個自己的", ""), ("每個我方的", ""),
                       ("每個友方的", ""), ("每個敵方的", "opp_"))
      for _e, _b in (("回合開始時", "start_of_turn"),
                     ("回合結束時", "end_of_turn"))],
    *[(_s + _e, "unsupported")
      for _s in ("下一個自己的", "下一個敵方的", "下一個我方的",
                 "下一個友方的", "自己的下一個", "敵方的下一個",
                 "下一個")
      for _e in ("回合開始時", "回合結束時")],
    ("我方的回合開始時", "start_of_turn"),
    ("我方回合開始時", "start_of_turn"),
    ("我方的回合結束時", "end_of_turn"),
    ("我方回合結束時", "end_of_turn"),
    *[(_s + _e, "ally_card_vanished")
      for _s in ("我方其他從者", "我方從者", "我方其他護符",
                 "我方護符", "我方其他卡片", "我方卡片")
      for _e in ("在戰場上消失時", "消失時")],
    ("敵方卡片在戰場上消失時", "opp_card_vanished"),
    ("敵方卡片消失時", "opp_card_vanished"),
    *[("手牌中" + _p + _w + _c, "unsupported")
      for _p in ("，", "、", "：", ":", "")
      for _w in ("當", "每當", "")
      for _c in ("自己的護符消失時", "敵方的護符消失時",
                 "敵方護符消失時", "我方從者被破壞時",
                 "我方護符被破壞時", "我方從者消失時",
                 "我方護符消失時", "我方卡片消失時")],
    *[("手牌中" + _p + _w + _c, _t)
      for _p in ("，", "、", "：", ":", "")
      for _w in ("當", "每當", "")
      for _c, _t in (
          ("自己發動魔力增幅時", "hand_spellboost"),
          ("我方發動魔力增幅時", "hand_spellboost"),
          ("敵方發動魔力增幅時", "unsupported"),
      )],
    ("當自己發動魔力增幅時", "hand_spellboost"),
    ("自己發動魔力增幅時", "hand_spellboost"),
    ("當我方發動魔力增幅時", "hand_spellboost"),
    ("我方發動魔力增幅時", "hand_spellboost"),
    ("敵方發動魔力增幅時", "unsupported"),
    # 線C28：雙方監視原被子字串誤歸自身/自己觸發（雙方從者
    # 攻擊->strike、雙方從者進化->evolve、雙方回合開始->
    # start_of_turn，needs_llm 仍執行）；sim 無雙方監視分派，
    # 安全抑制（同線D23 雙方抽牌）。我方從者被攻擊/交戰/受傷
    # 原誤歸自身 attacked/clash/follower_damaged（自己的版已
    # unsupported，僅我方版漏）；sim 無 ally 版分派，抑制。
    # 手牌中場上監視（被破壞/消失/攻擊/抽牌/主戰者受傷回復）
    # 原誤歸場上 trigger 在場上誤發；sim 無對應 hand trigger
    # 者抑制。我方土之秘術原誤歸 fanfare 且不標 needs_llm，
    # 比照自己版 hand_earth_rite。下個回合開始/結束原誤歸
    # 每回合 start/end_of_turn，抑制。
    *[(_s + _e, "unsupported")
      for _s in ("雙方", "雙方的")
      for _e in ("從者攻擊時", "從者超進化時", "從者進化時",
                 "使用法術時", "使用卡片時", "使用護符時",
                 "使用護符卡時", "使用倒數護符時",
                 "使用倒數護符卡時", "主戰者受到傷害時",
                 "主戰者回復生命時", "回合開始時", "回合結束時")],
    *[(_s + _e, "unsupported")
      for _s in ("自己的其他從者", "自己的從者", "我方其他從者",
                 "我方從者", "敵方的其他從者", "敵方其他從者",
                 "敵方的從者", "敵方從者", "其他自己的從者")
      for _e in ("被攻擊時", "交戰時", "受到傷害時")],
    *[("手牌中" + _p + _w + _c, "unsupported")
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _c in ("自己的其他從者被破壞時", "自己的從者被破壞時",
                 "自己的護符被破壞時", "敵方的從者被破壞時",
                 "敵方從者被破壞時", "敵方的護符被破壞時",
                 "敵方護符被破壞時", "自己的從者消失時",
                 "自己的卡片消失時", "自己的從者攻擊時",
                 "我方從者攻擊時", "自己抽牌時", "自己抽取卡片時",
                 "自己的主戰者受到傷害時",
                 "自己的主戰者回復生命時",
                 "敵方的從者超進化時", "敵方從者超進化時",
                 "敵方的從者進化時", "敵方從者進化時",
                 "敵方的從者攻擊時", "敵方從者攻擊時",
                 "敵方的從者進入戰場時", "敵方從者進入戰場時",
                 "敵方的從者進場時", "敵方從者進場時")],
    ("手牌中：當我方發動土之秘術時", "hand_earth_rite"),
    ("手牌中：我方發動土之秘術時", "hand_earth_rite"),
    ("手牌中，當我方發動土之秘術時", "hand_earth_rite"),
    ("手牌中我方發動土之秘術時", "hand_earth_rite"),
    ("當我方發動土之秘術時", "hand_earth_rite"),
    ("我方發動土之秘術時", "hand_earth_rite"),
    *[(_s + _e, "unsupported")
      for _s in ("下個自己的", "下個敵方的", "自己的下個",
                 "敵方的下個", "下個")
      for _e in ("回合開始時", "回合結束時")],
    # 線D28：證據/護符策動監視原無標記誤歸 fanfare（打出即
    # 發、敵方版亦然）；我方手牌變體原誤歸場上觸發；我方
    # 從者攻擊原被「攻擊時」子字串誤歸自身 strike。長標記
    # 置頂優先於子字串；sim 已有對應 trigger 分派。
    *[("手牌中" + _p + _w + _c, _t)
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _c, _t in (
          ("自己進行證據護符策動時", "hand_evidence_act"),
          ("自己策動證據護符時", "hand_evidence_act"),
          ("自己進行護符策動時", "hand_amulet_act"),
          ("自己策動護符時", "hand_amulet_act"),
          ("敵方進行證據護符策動時", "unsupported"),
          ("敵方策動證據護符時", "unsupported"),
          ("敵方進行護符策動時", "unsupported"),
          ("敵方策動護符時", "unsupported"),
          ("我方其他從者超進化時", "hand_ally_super_evolved"),
          ("我方從者超進化時", "hand_ally_super_evolved"),
          ("我方其他從者進化時", "hand_ally_evolved"),
          ("我方從者進化時", "hand_ally_evolved"),
          ("我方其他從者進入戰場時", "hand_ally_entered"),
          ("我方從者進入戰場時", "hand_ally_entered"),
          ("我方其他從者進場時", "hand_ally_entered"),
          ("我方從者進場時", "hand_ally_entered"),
          ("我方使用卡片時", "hand_card_played"),
          ("我方捨棄手牌時", "hand_discarded"),
          ("我方捨棄卡片時", "hand_discarded"),
          ("我方使用法術時", "hand_spell_played"),
          ("我方的回合結束時", "hand_end_of_turn"),
          ("我方回合結束時", "hand_end_of_turn"),
          ("我方的回合開始時", "hand_start_of_turn"),
          ("我方回合開始時", "hand_start_of_turn"),
      )],
    ("手牌中證據策動時", "hand_evidence_act"),
    ("自己進行證據護符策動時", "evidence_act"),
    ("自己策動證據護符時", "evidence_act"),
    ("敵方進行證據護符策動時", "unsupported"),
    ("敵方策動證據護符時", "unsupported"),
    ("自己策動護符時", "amulet_act"),
    ("敵方策動護符時", "unsupported"),
    # 線D28：我方/其他攻擊與進場（其他由 event_other 承載，
    # 見 _split_segments）；敵方攻擊監視未建模安全抑制。
    ("自己的其他從者攻擊時", "ally_attack"),
    ("我方其他從者攻擊時", "ally_attack"),
    ("我方從者攻擊時", "ally_attack"),
    # 線A36：友方主語原誤歸自身 strike/evolve 執行
    ("友方其他從者攻擊時", "ally_attack"),
    ("友方從者攻擊時", "ally_attack"),
    ("敵方的其他從者攻擊時", "unsupported"),
    ("敵方其他從者攻擊時", "unsupported"),
    ("敵方的從者攻擊時", "unsupported"),
    ("我方其他從者進入戰場時", "ally_follower_entered"),
    ("我方從者進入戰場時", "ally_follower_entered"),
    ("我方其他從者進場時", "ally_follower_entered"),
    ("我方從者進場時", "ally_follower_entered"),
    ("其他從者進入戰場時", "ally_follower_entered"),
    ("其他從者進場時", "ally_follower_entered"),
    ("敵方其他從者進入戰場時", "opp_follower_entered"),
    ("敵方其他從者進場時", "opp_follower_entered"),
    # 線D28：我方主語變體原靠子字串命中但殘渣誤標 needs_llm
    ("我方主戰者回復生命時", "leader_healed"),
    ("我方主戰者受到傷害時", "leader_damaged"),
    ("我方使用法術時", "spell_played"),
    ("我方使用卡片時", "card_played"),
    ("我方抽取卡片時", "card_drawn"),
    ("我方抽牌時", "card_drawn"),
    ("我方進行融合時", "fusion_performed"),
    # 線D28：自身進場變體原 unsupported/fanfare（召喚進場
    # 漏發或打出誤發）；消失變體原 unsupported（sim 已有
    # banished/ally/opp_card_vanished 分派）。
    ("此卡進入戰場時", "self_entered"),
    ("這張卡進入戰場時", "self_entered"),
    ("此從者進場時", "self_entered"),
    ("此卡進場時", "self_entered"),
    ("這張卡進場時", "self_entered"),
    ("自己的其他卡片在戰場上消失時", "ally_card_vanished"),
    ("自己的其他卡片消失時", "ally_card_vanished"),
    ("自己的卡片消失時", "ally_card_vanished"),
    ("自己的從者卡消失時", "ally_card_vanished"),
    ("自己的從者消失時", "ally_card_vanished"),
    ("自己的護符消失時", "ally_card_vanished"),
    ("敵方的其他卡片消失時", "opp_card_vanished"),
    ("敵方其他卡片消失時", "opp_card_vanished"),
    ("敵方的卡片消失時", "opp_card_vanished"),
    ("敵方從者卡消失時", "opp_card_vanished"),
    ("敵方從者消失時", "opp_card_vanished"),
    ("敵方護符消失時", "opp_card_vanished"),
    ("此從者消失時", "banished"),
    ("這張卡片消失時", "banished"),
    ("此護符消失時", "banished"),
    ("這張卡被捨棄時", "discarded"),
    # 線G25：手牌觸發標點/當/其他變體（原「手牌中，當自己的
    # 從者進化時」誤歸場上 ally_evolved、手牌中：回合結束誤歸
    # end_of_turn、手牌中，回合開始誤歸 start_of_turn，皆在
    # 場上誤發）；sim 無對應 hand trigger 者安全抑制。
    *[("手牌中" + _p + _w + _c, _t)
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _c, _t in (
          ("自己的其他從者超進化時", "hand_ally_super_evolved"),
          ("自己的從者超進化時", "hand_ally_super_evolved"),
          ("自己的其他從者進化時", "hand_ally_evolved"),
          ("自己的從者進化時", "hand_ally_evolved"),
          ("自己的其他從者進入戰場時", "hand_ally_entered"),
          ("自己的從者進入戰場時", "hand_ally_entered"),
          ("自己的其他從者進場時", "hand_ally_entered"),
          ("自己的從者進場時", "hand_ally_entered"),
          # 線H24：入場時/登場時同義（原手牌監視誤歸 fanfare
          # 打出即發、且不標 needs_llm）
          ("自己的其他從者入場時", "hand_ally_entered"),
          ("自己的從者入場時", "hand_ally_entered"),
          ("自己的其他從者登場時", "hand_ally_entered"),
          ("自己的從者登場時", "hand_ally_entered"),
          ("自己使用卡片時", "hand_card_played"),
          ("自己捨棄手牌時", "hand_discarded"),
          ("自己捨棄卡片時", "hand_discarded"),
          ("敵方捨棄手牌時", "unsupported"),
          ("敵方捨棄卡片時", "unsupported"),
          ("自己使用法術時", "hand_spell_played"),
          ("自己進行護符策動時", "hand_amulet_act"),
          ("自己進行融合時", "unsupported"),
          ("自己的回合結束時", "hand_end_of_turn"),
          ("自己回合結束時", "hand_end_of_turn"),
          ("自己的回合開始時", "hand_start_of_turn"),
          ("自己回合開始時", "hand_start_of_turn"),
          # 線BG255：手牌敵方回合/法術/卡片監視原抑制漏發，
          # sim 已分派 hand_opp_*（線AT254 hand_start_of_turn
          # 與之聯集保留）
          ("敵方的回合結束時", "hand_opp_end_of_turn"),
          ("敵方回合結束時", "hand_opp_end_of_turn"),
          ("敵方的回合開始時", "hand_opp_start_of_turn"),
          ("敵方回合開始時", "hand_opp_start_of_turn"),
          ("敵方使用法術時", "hand_opp_spell_played"),
          ("對手使用法術時", "hand_opp_spell_played"),
          ("敵方使用卡片時", "hand_opp_card_played"),
          ("對手使用卡片時", "hand_opp_card_played"),
          # 線H28：手牌中敵方進化監視原誤歸場上 opp_evolved
          ("敵方的其他從者超進化時", "unsupported"),
          ("敵方其他從者超進化時", "unsupported"),
          ("敵方的從者超進化時", "unsupported"),
          ("敵方從者超進化時", "unsupported"),
          ("敵方的其他從者進化時", "unsupported"),
          ("敵方其他從者進化時", "unsupported"),
          ("敵方的從者進化時", "unsupported"),
          ("敵方從者進化時", "unsupported"),
      )],
    # 線G25：其他/卡字尾/敵方的變體（原誤 unsupported 安全但
    # 漏發；sim trigger 已有）。其他=監視者自身不在事件內，
    # 與既有其他進化/進場同映射。
    # 線H23：我方變體原誤 unsupported；此護符/此卡被破壞
    # =自身謝幕曲（原被「護符被破壞時」unsupported 子字串吞）
    ("我方其他從者被破壞時", "ally_follower_destroyed"),
    ("我方從者卡被破壞時", "ally_follower_destroyed"),
    ("我方從者被破壞時", "ally_follower_destroyed"),
    ("我方其他護符被破壞時", "ally_amulet_destroyed"),
    ("我方護符卡被破壞時", "ally_amulet_destroyed"),
    ("我方護符被破壞時", "ally_amulet_destroyed"),
    ("此護符被破壞時", "last_words"),
    ("這張護符被破壞時", "last_words"),
    ("此卡被破壞時", "last_words"),
    ("自己的其他從者被破壞時", "ally_follower_destroyed"),
    ("敵方的其他從者被破壞時", "opp_follower_destroyed"),
    ("敵方其他從者被破壞時", "opp_follower_destroyed"),
    ("自己的其他護符被破壞時", "ally_amulet_destroyed"),
    ("敵方的其他護符被破壞時", "opp_amulet_destroyed"),
    ("自己的從者卡被破壞時", "ally_follower_destroyed"),
    ("敵方的從者卡被破壞時", "opp_follower_destroyed"),
    ("敵方從者卡被破壞時", "opp_follower_destroyed"),
    ("敵方的護符卡被破壞時", "opp_amulet_destroyed"),
    ("敵方護符卡被破壞時", "opp_amulet_destroyed"),
    ("自己的其他卡片在戰場上消失時", "ally_card_vanished"),
    ("敵方的其他卡片在戰場上消失時", "opp_card_vanished"),
    ("敵方的卡片在戰場上消失時", "opp_card_vanished"),
    ("敵方的其他從者進入戰場時", "opp_follower_entered"),
    ("敵方的從者進入戰場時", "opp_follower_entered"),
    ("敵方的其他從者進場時", "opp_follower_entered"),
    ("敵方的從者進場時", "opp_follower_entered"),
    # 線H24：入場時/登場時為進場時同義（原全誤 unsupported；
    # sim ally/opp_follower_entered 已有分派）
    *[(_p + _s + _v, _t)
      for _v in ("入場時", "登場時")
      for _p in ("當", "每當", "")
      for _s, _t in (
          ("自己的其他從者", "ally_follower_entered"),
          ("自己的從者", "ally_follower_entered"),
          ("我方其他從者", "ally_follower_entered"),
          ("我方從者", "ally_follower_entered"),
          ("敵方的其他從者", "opp_follower_entered"),
          ("敵方其他從者", "opp_follower_entered"),
          ("敵方的從者", "opp_follower_entered"),
          ("敵方從者", "opp_follower_entered"),
      )],
    # 線B16：sim 已有 trigger 的句式補標記（原誤 unsupported
    # 或誤歸場上回合觸發）；長標記置頂優先於子字串。
    ("手牌中，自己的回合結束時", "hand_end_of_turn"),
    ("手牌中、自己的回合結束時", "hand_end_of_turn"),
    ("手牌中自己的回合結束時", "hand_end_of_turn"),
    ("手牌中自己回合結束時", "hand_end_of_turn"),
    ("手牌中自己的從者超進化時", "hand_ally_super_evolved"),
    ("手牌中自己的從者進化時", "hand_ally_evolved"),
    ("手牌中自己使用卡片時", "hand_card_played"),
    # 線BU255：手牌中自己使用護符/從者（卡）時原誤歸 fanfare
    # 打出即發；hand_card_played + event_filter_type 區分
    *[("手牌中" + _p + _w + "自己使用" + _k + "時",
       "hand_card_played")
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _k in ("護符卡", "護符", "從者卡", "從者")],
    # 線C18：手牌土之秘術監視（原誤歸 fanfare 打出即發）
    ("手牌中：當自己發動土之秘術時", "hand_earth_rite"),
    ("手牌中：自己發動土之秘術時", "hand_earth_rite"),
    ("手牌中，當自己發動土之秘術時", "hand_earth_rite"),
    ("手牌中自己發動土之秘術時", "hand_earth_rite"),
    ("當自己發動土之秘術時", "hand_earth_rite"),
    ("自己發動土之秘術時", "hand_earth_rite"),
    ("敵方發動土之秘術時", "unsupported"),
    # 線AT254：hand_start_of_turn 已建模（sim 回合開始分派，
    # 快照為抽牌前手牌，抽到的牌本回合不觸發）
    ("手牌中自己的回合開始時", "hand_start_of_turn"),
    ("手牌中自己回合開始時", "hand_start_of_turn"),
    ("手牌中自己使用法術時", "hand_spell_played"),
    ("敵方主戰者回復生命時", "unsupported"),
    ("當自己的主戰者回復生命時", "leader_healed"),
    ("自己的主戰者回復生命時", "leader_healed"),
    ("主戰者回復生命時", "leader_healed"),
    ("當自己的卡片在戰場上消失時", "ally_card_vanished"),
    ("自己的卡片在戰場上消失時", "ally_card_vanished"),
    ("當自己的從者卡在戰場上消失時", "ally_card_vanished"),
    ("自己的從者卡在戰場上消失時", "ally_card_vanished"),
    ("當此卡在戰場上消失時", "banished"),
    ("此卡在戰場上消失時", "banished"),
    ("當自己的從者攻擊時", "ally_attack"),
    # 線G18：爆能監視（sim enhance_played 已有，原無標記被
    # 「使用卡片時」子字串切碎誤 unsupported）；敵方版未建模抑制
    ("當自己以爆能強化使用卡片時", "enhance_played"),
    ("自己以爆能強化使用卡片時", "enhance_played"),
    ("當自己以爆能強化打出卡片時", "enhance_played"),
    ("自己以爆能強化打出卡片時", "enhance_played"),
    ("以爆能強化使用卡片時", "enhance_played"),
    ("敵方以爆能強化使用卡片時", "unsupported"),
    ("敵方以爆能強化打出卡片時", "unsupported"),
    ("當自己進行護符策動時", "amulet_act"),  # 線JO255
    ("自己進行護符策動時", "amulet_act"),
    # 線A20：融合觸發句式（原缺標記，【融合】標頭卡誤歸
    # fanfare 打出即發、無標頭則整段遺失/unsupported）。
    # 長標記優先於「自己進行融合時」子字串。
    ("當自己將護符卡進行融合時", "amulet_fusion"),
    ("自己將護符卡進行融合時", "amulet_fusion"),
    ("當自己將護符卡融合時", "amulet_fusion"),
    ("自己將護符卡融合時", "amulet_fusion"),
    ("當與此卡進行融合時", "hand_fusion"),
    ("與此卡進行融合時", "hand_fusion"),
    ("當與此卡融合時", "hand_fusion"),
    ("與此卡融合時", "hand_fusion"),
    ("與這張卡片進行融合時", "hand_fusion"),
    ("與這張卡片融合時", "hand_fusion"),
    ("此卡被當作融合素材消耗時", "hand_fused_as_material"),
    ("被當作融合素材消耗時", "hand_fused_as_material"),
    ("此卡被當作融合素材時", "hand_fused_as_material"),
    ("被當作融合素材時", "hand_fused_as_material"),
    ("敵方將護符卡進行融合時", "unsupported"),
    ("敵方將護符卡融合時", "unsupported"),
    ("敵方進行融合時", "unsupported"),
    ("自己進行融合時", "fusion_performed"),
    ("進行融合時", "unsupported"),
    ("此卡被捨棄時", "discarded"),
    ("這張卡片被捨棄時", "discarded"),
    ("此從者交戰時", "clash"),
    ("交戰時", "clash"),
    # 線BU255：自己使用護符/從者（卡）時監視原 unsupported
    # （護符）或無標記（從者/法術卡）；sim card_played 分派
    # 已支援 event_filter_type（11004110 紋章前例），照此建模
    *[(_w + _s + "使用" + _k + "時", "card_played")
      for _w in ("當", "每當", "")
      for _s in ("自己", "我方", "友方")
      for _k in ("護符卡", "護符", "從者卡", "從者")],
    *[(_w + _s + "使用法術卡時", "spell_played")
      for _w in ("當", "每當", "")
      for _s in ("自己", "我方", "友方")],
    ("自己使用法術時", "spell_played"),
    ("自己使用卡片時", "card_played"),
    # 線CF255：敵方使用護符/從者監視原一律 unsupported
    # 漏發，手牌版「手牌中，當敵方使用從者卡時」甚至誤歸
    # fanfare 打出即發且不標 needs_llm。sim 新增
    # opp_card_played／hand_opp_card_played 分派（出牌時
    # 快照對方場上/護符/紋章/手牌），類型以
    # event_filter_type 承載（_split_segments EVTYPE token；
    # 護符含倒數護符、明示倒數者才限 countdown_amulet）。
    # 敵方使用法術/卡片（無類型限定）不在本線範圍，維持
    # unsupported 抑制；雙方/任何玩家版同維持抑制。
    *[("手牌中" + _p + _w + _s + _o, "hand_opp_card_played")
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _s in ("敵方", "對手")
      for _o in ("使用倒數護符卡時", "使用倒數護符時",
                 "使用護符卡時", "使用護符時",
                 "使用從者卡時", "使用從者時")],
    *[(_w + _s + _o, "opp_card_played")
      for _w in ("當", "每當", "")
      for _s in ("敵方", "對手")
      for _o in ("使用倒數護符卡時", "使用倒數護符時",
                 "使用護符卡時", "使用護符時",
                 "使用從者卡時", "使用從者時")],
    # Step74：未知/錯邊觸發安全抑制（長標記優先於子字串，
    # 原誤歸 fanfare 或 trigger 錯邊僅標記仍執行）
    ("每個玩家的回合結束時", "unsupported"),
    ("每個玩家的回合開始時", "unsupported"),
    ("每個玩家回合結束時", "unsupported"),
    ("每個玩家回合開始時", "unsupported"),
    ("自己的其他從者超進化時", "ally_super_evolved"),
    ("自己的其他從者進化時", "ally_evolved"),
    ("自己的從者超進化時", "ally_super_evolved"),
    ("自己的從者進化時", "ally_evolved"),
    ("敵方從者超進化時", "opp_super_evolved"),
    ("敵方從者進化時", "opp_evolved"),
    # 線H22：「敵方的從者進化時」原缺標記誤歸 unsupported
    # （sim 已有 opp_evolved 分派）；我方/敵方其他同補
    ("敵方的從者超進化時", "opp_super_evolved"),
    ("敵方的從者進化時", "opp_evolved"),
    ("敵方其他從者超進化時", "opp_super_evolved"),
    ("敵方其他從者進化時", "opp_evolved"),
    ("我方從者超進化時", "ally_super_evolved"),
    ("我方從者進化時", "ally_evolved"),
    ("友方其他從者超進化時", "ally_super_evolved"),
    ("友方其他從者進化時", "ally_evolved"),
    ("友方從者超進化時", "ally_super_evolved"),
    ("友方從者進化時", "ally_evolved"),
    ("其他從者超進化時", "ally_super_evolved"),
    ("其他從者進化時", "ally_evolved"),
    ("敵方主戰者受到傷害時", "unsupported"),
    ("敵方從者被破壞時", "opp_follower_destroyed"),
    ("敵方的從者被破壞時", "opp_follower_destroyed"),
    ("自己的護符被破壞時", "ally_amulet_destroyed"),
    ("敵方護符被破壞時", "opp_amulet_destroyed"),
    ("敵方的護符被破壞時", "opp_amulet_destroyed"),
    ("護符被破壞時", "unsupported"),
    # 線BJ255/CF255/BZ255/BU255 聯集（Step256 合併）：
    # 敵方使用護符/從者監視 opp_card_played（CF 句式在上，
    # BJ 補 1張/一張、敵方的變體）；自己/我方/友方/無主語
    # 使用護符（含倒數，明示倒數限 countdown_amulet）/從者
    # card_played、法術卡 spell_played（BZ/BU）；手牌版
    # hand_card_played（BZ 補我方/友方/倒數，BU 自己版在上）。
    # BZ 原敵方 unsupported、CF 原自己/無主語 unsupported
    # 已被對方線建模，勿再登（dict 後者覆寫前者）；敵方
    # 句式置於無主語子字串之前，避免錯邊/雙觸發。
    *[(_p + _s + "使用" + _n + _t + "時", "opp_card_played")
      for _p in ("每當", "當", "")
      for _s in ("敵方", "敵方的")
      for _n in ("1張", "一張", "")
      for _t in ("倒數護符卡", "倒數護符", "護符卡", "護符",
                 "從者卡", "從者")],
    *[("手牌中" + _p + _w + "敵方的使用" + _k + "時",
       "hand_opp_card_played")
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _k in ("倒數護符卡", "倒數護符", "護符卡", "護符",
                 "從者卡", "從者")],
    ("敵方使用法術卡時", "unsupported"),
    # 雙方/任何玩家使用監視未建模，抑制勿誤歸自己（長鍵優先）
    *[(_p + _s + "使用" + _k + "時", "unsupported")
      for _p in ("當", "每當", "")
      for _s in ("雙方", "任何玩家", "任一玩家", "每位玩家")
      for _k in ("倒數護符卡", "倒數護符", "護符卡", "護符",
                 "從者卡", "從者", "法術卡", "卡片")],
    *[(_p + _s + "使用" + _k + "時", "card_played")
      for _p in ("當", "每當", "")
      for _s in ("自己", "我方", "友方", "")
      for _k in ("倒數護符卡", "倒數護符", "護符卡", "護符")],
    ("使用從者卡時", "card_played"),
    ("使用從者時", "card_played"),
    ("使用法術卡時", "spell_played"),
    *[("手牌中" + _p + _w + _s + "使用" + _k + "時",
       "hand_card_played")
      for _p in ("，", "、", "：", ":", " ", "")
      for _w in ("當", "每當", "")
      for _s in ("自己", "我方", "友方")
      for _k in ("倒數護符卡", "倒數護符", "護符卡", "護符")],
    ("自己捨棄手牌時", "unsupported"),
    ("敵方捨棄手牌時", "unsupported"),
    ("捨棄手牌時", "unsupported"),
    ("此從者攻擊後", "unsupported"),
    ("這張卡片攻擊後", "unsupported"),
    ("對戰開始時", "unsupported"),
    ("遊戲開始時", "unsupported"),
    ("敵方抽取卡片時", "unsupported"),
    ("敵方抽牌時", "unsupported"),
    # 線D23：自己抽取卡片時原被主語殘渣守衛誤判 unsupported；
    # 雙方抽牌監視未建模，原誤歸自己 card_drawn
    ("每當自己抽取卡片時", "card_drawn"),
    ("當自己抽取卡片時", "card_drawn"),
    ("自己抽取卡片時", "card_drawn"),
    ("每當自己抽牌時", "card_drawn"),
    ("雙方抽取卡片時", "unsupported"),
    ("雙方抽牌時", "unsupported"),
    # Step74：進化後=進化觸發賦予（非主動進化自身）
    ("此從者超進化後", "super_evolve"),
    ("這張卡片超進化後", "super_evolve"),
    ("自身超進化後", "super_evolve"),
    ("此從者進化後", "evolve"),
    ("這張卡片進化後", "evolve"),
    ("自身進化後", "evolve"),
    # Step34A：被破壞=謝幕曲（原誤歸 fanfare）、攻擊對象限定
    # 近似 strike、對手同義詞（compile 入口另正規化對手->敵方）
    ("攻擊並破壞敵方從者時", "strike_destroy"),
    ("此從者被破壞時", "last_words"),
    ("這張卡被破壞時", "last_words"),
    ("自身被破壞時", "last_words"),
    # 線AK254：離場時≠謝幕曲（原誤歸 last_words，消失/回手
    # 不發、破壞才發）；官方「場を離れる」含破壞/消滅/移動，
    # 變身不算。
    ("此從者離場時", "left_field"),
    ("這張卡片離場時", "left_field"),
    ("此卡離場時", "left_field"),
    ("離場時", "left_field"),
    ("攻擊敵方主戰者時", "strike"),
    ("攻擊敵方從者時", "strike"),
    ("攻擊主戰者時", "strike"),
    ("攻擊從者時", "strike"),
    ("自己的從者被破壞時", "ally_follower_destroyed"),
    # Step99 D2：護符被破壞 / 敵方從者消失觸發（10964120 / 11064120）
    ("當自己的護符卡被破壞時", "ally_amulet_destroyed"),
    ("自己的護符卡被破壞時", "ally_amulet_destroyed"),
    ("當敵方的從者卡在戰場上消失時", "opp_card_vanished"),
    ("敵方的從者卡在戰場上消失時", "opp_card_vanished"),
    # Step70：進場/使用/抽牌/受傷觸發（長標記優先於進場時）
    # Step70 職業限定進場觸發（徒姬：其他夜魔從者進場給突進）
    *[("當自己的其他" + c + "從者進入戰場時",
       "ally_follower_entered") for c in _CLASS_ZH],
    *[("自己的其他" + c + "從者進入戰場時",
       "ally_follower_entered") for c in _CLASS_ZH],
    *[("當自己的" + c + "從者進入戰場時",
       "ally_follower_entered") for c in _CLASS_ZH],
    # 線H24：職業限定進場/入場/登場同義（原誤 unsupported）
    *[(_p + "自己的" + _o + c + "從者" + _v,
       "ally_follower_entered")
      for _v in ("進場時", "入場時", "登場時")
      for _p in ("當", "")
      for _o in ("其他", "")
      for c in _CLASS_ZH],
    ("當自己的其他從者進入戰場時", "ally_follower_entered"),
    ("當自己的從者進入戰場時", "ally_follower_entered"),
    ("當敵方從者進入戰場時", "opp_follower_entered"),
    ("當自己使用法術時", "spell_played"),
    ("當自己使用卡片時", "card_played"),
    ("自己的其他從者進入戰場時", "ally_follower_entered"),
    ("自己的從者進入戰場時", "ally_follower_entered"),
    ("自己的其他從者進場時", "ally_follower_entered"),
    ("自己的從者進場時", "ally_follower_entered"),
    ("敵方從者進入戰場時", "opp_follower_entered"),
    ("敵方從者進場時", "opp_follower_entered"),
    ("自己的主戰者受到傷害時", "leader_damaged"),
    ("主戰者受到傷害時", "leader_damaged"),
    ("此從者受到傷害時", "follower_damaged"),
    ("這張卡片受到傷害時", "follower_damaged"),
    ("受到傷害時", "follower_damaged"),
    # Step72：敵方/我方從者觸發未建模 -> unsupported 安全抑制，
    # 不得被「使用法術時/攻擊時」子字串誤歸自己觸發
    # 線BG255：場上敵方使用監視 sim 已分派（原抑制漏發）
    ("敵方使用法術時", "opp_spell_played"),
    ("對手使用法術時", "opp_spell_played"),
    ("敵方使用卡片時", "opp_card_played"),
    ("對手使用卡片時", "opp_card_played"),
    ("自己的從者攻擊時", "ally_attack"),  # 線B16 sim 已有 ally_attack
    ("敵方從者攻擊時", "unsupported"),
    ("當此從者攻擊時", "strike"), ("此從者攻擊時", "strike"),
    ("這張卡片攻擊時", "strike"), ("自身攻擊時", "strike"),
    ("當自己抽牌時", "card_drawn"), ("自己抽牌時", "card_drawn"),
    ("每個回合結束時", "unsupported"),
    ("每個回合開始時", "unsupported"),
    ("使用法術時", "spell_played"),
    ("使用卡片時", "card_played"),
    ("抽牌時", "card_drawn"), ("抽取卡片時", "card_drawn"),
    # 未建模觸發安全抑制（不誤歸入場曲）
    ("當此卡消失時", "unsupported"), ("此卡消失時", "unsupported"),
    ("消失時", "unsupported"), ("護符進場時", "unsupported"),
    ("護符進入戰場時", "unsupported"),
    # 線H24：護符/無主體從者入場・登場未建模，抑制不誤歸
    # 裸入場時 fanfare（ally/opp/self 長標記在前優先）
    ("護符入場時", "unsupported"), ("護符登場時", "unsupported"),
    ("從者入場時", "unsupported"), ("從者登場時", "unsupported"),
    ("回復生命時", "unsupported"), ("進化點回復時", "unsupported"),
    ("從者進入戰場時", "unsupported"), ("從者進場時", "unsupported"),
    ("敵方的回合結束時", "opp_end_of_turn"),
    ("敵方的回合開始時", "opp_start_of_turn"),
    ("當這張卡片進入戰場時", "self_entered"),
    ("這張卡片進入戰場時", "self_entered"),
    ("當此從者進入戰場時", "self_entered"),
    ("此從者進入戰場時", "self_entered"),
    # 線H24：自身進場/入場/登場同義（原誤 unsupported；
    # 同進入戰場時，召喚亦觸發 self_entered，非 fanfare）
    *[(_p + _s + _v, "self_entered")
      for _v in ("進場時", "入場時", "登場時")
      for _p in ("當", "")
      for _s in ("此從者", "這張卡片", "這張卡", "自身")],
    ("敵方回合結束時", "opp_end_of_turn"),
    ("敵方回合開始時", "opp_start_of_turn"),
    ("自己回合結束時", "end_of_turn"),
    ("自己的回合結束時", "end_of_turn"),
    ("自己回合開始時", "start_of_turn"),
    ("自己的回合開始時", "start_of_turn"),
    ("超進化時", "super_evolve"), ("進化時", "evolve"),
    ("入場曲", "fanfare"), ("謝幕曲", "last_words"),
    ("被攻擊時", "attacked"), ("攻擊時", "strike"),
    ("回合結束時", "end_of_turn"), ("回合開始時", "start_of_turn"),
    ("策動：", "act"), ("策動:", "act"),
    ("進場時", "fanfare"), ("登場時", "fanfare"),
    ("入場時", "fanfare"),  # 線H24：裸入場時同進場/登場
]

# 規則式仍無法可靠處理的複雜語意（出現即標 needs_llm，不臆測）。
# Step22 已支援者（隨機/全體/策動/證據/融合/連携/加入手牌/複製/返回/
# 放逐/變身/choose-one/變量/減費等）已自此清單移除，改由句式解析；
# 解析不到動作的段落仍由 residue 檢查標記。
_COMPLEX_MARKERS = [
    "攻擊力變為", "生命值變為", "手牌上限+", "手牌上限增加",
    "額外回合", "免疫",
    "相同攻擊力與生命值", "等同於被破壞", "交換場上",
    "費用變為0以外", "變為費用", "複製對手", "奪取手牌",
    # Step34A：複合句中未知子句不得被已知動作掩蓋（靜默誤解析）
    # Step70 已支援不會被能力破壞/不能被攻擊/移除關鍵字，移出守衛；
    # 「護盾」非 WB 關鍵字（障壁才是），出現標記不自動映射。
    "不能進化", "無法進化", "不能超進化", "無法超進化",
    "護盾", "紋章", "倒數",  # Step72 失去所有能力->silence
    "改為全部發動", "取而代之",
]

# Step34A：regex 型複雜語意守衛（破壞護符、攻擊力/生命值過濾、
# 關鍵字移除/失去）。命中即 needs_llm，不臆測；已知動作仍保留
# 供 sim 部分執行（與既有 partial 行為一致，報告明示）。
# Step70：破壞護符/攻防過濾/移除關鍵字已支援，移出守衛；
# 沉默（失去所有能力）與授予謝幕曲仍未建模，保留守衛。
_COMPLEX_PATTERNS = [
    # Step72：失去所有能力已由 silence 支援，移出守衛；
    # 移除謝幕曲/授予謝幕曲仍未建模。
    r"移除其【?謝幕曲|失去所有關鍵字",
    r"給予[^。；;]{0,16}【謝幕曲】",
    # Step72：未建模機制不得被同段已知動作掩蓋（靜默誤解析）
    r"不能使用(?:法術|卡片|從者|護符)|封印|攻擊力與生命值交換",
    r"交換[^。；;]{0,20}操控權|交換攻擊力",
    r"下1張[^。；;]{0,16}費用變為|下一次使用[^。；;]{0,12}費用",
    r"每(?:捨棄|破壞|召喚|使用)1張|每(?:捨棄|破壞|召喚)1個",
    r"其費用變為|返回手牌[^。；;]{0,12}費用變為",
]

# Step34A：schema 無對應 trigger 的觸發句式。出現即標
# needs_llm，避免誤歸 fanfare 靜默執行（動作仍保留為 partial）。
# Step70：上述觸發多已建模或改 trigger=unsupported 安全抑制；
# 此清單僅留未切段的殘餘句式守衛。
_UNSUPPORTED_TRIGGERS = ["從者進場時"]

# 線H27：自體不能/無法進化（句首/標點後裸述或此從者主體）。
# 原子字串判定使「使敵方從者全體不能進化」誤標自身
# cannot_evolve；授予他人/光環無承載，留 marker 標 needs_llm。
_CANNOT_EVO_SELF = (r"(?:^|[。；;，,、\s】])"
                    r"(?:此從者|這張卡片?|自身)?(?:不能|無法)進化")


def _act(action_type, value=0, secondary=0, keyword="", **extra):
    """組 action dict；Step22 附加欄位僅在非預設時寫入，
    使舊句式輸出與 Step21 完全相同（向後相容）。"""
    d = {"action_type": action_type, "value": int(value),
         "secondary_value": int(secondary), "keyword": keyword}
    for k, v in extra.items():
        # 線JX255：target_count=None 原被保留（None 不在
        # ("",0,1,-1) 內），sim int(None) 崩潰（孤高的鍛鍊
        # 實跑重現）。None 一律視為未指定不寫入。
        if v is None:
            continue
        if v not in ("", 0, 1 if k == "target_count" else None, -1):
            d[k] = v
        elif k in ("base_value", "secondary_base_value") and v != 0:
            d[k] = v  # 線AU254：偏移 -1 原被預設值丟棄
        elif k in ("filter_cost", "filter_cost_max", "filter_cost_min",
                   "filter_atk_min", "filter_atk_max",
                   "filter_hp_min", "filter_hp_max",
                   # 線D30：filter_evolved=0（未進化）原被 _act
                   # 當預設值丟棄，過濾靜默遺失
                   "filter_class_id", "filter_evolved") and v >= 0:
            d[k] = v
    return d


def _cost_duration_of(segment: str) -> str:
    """費用修正的持續時間（Step25B/26B）。

    只認與「費用」鄰近的期間詞，避免「本回合中已使用2張，
    手牌費用-1」（連擊條件）誤判為本回合限定。無期間詞回 ""
    （永久，舊行為）。Step26B 新增：直到下個自己的回合結束
    （until_next_turn_end，本回合+下回合皆可用）、敵方回合
    結束為止（可用窗口同本回合，歸 until_end_of_turn）、
    這個回合/下一個自己的回合等變體。
    """
    seg = segment
    if re.search(r"(?:直到|至)(?:下個自己的回合|自己的下個回合"
                 r"|下一個自己的回合|自己的下一個回合)結束", seg) or \
            re.search(r"(?:下個自己的回合|自己的下個回合)結束前"
                      r"[^。；;]{0,16}費用", seg):
        return "until_next_turn_end"
    if re.search(r"(?:下個自己的回合中|自己的下個回合中|下一次自己的回合中"
                 r"|下一個自己的回合中|自己的下一個回合中"
                 r"|下個回合中|下回合中)[^。；;]{0,16}費用", seg) or \
            re.search(r"費用[^。；;]{0,12}(?:下個自己的回合|自己的下個回合"
                      r"|下一個自己的回合)", seg):
        return "next_turn"
    if re.search(r"(?:本回合中|本回合內|這個回合中|此回合中"
                 r"|直到(?:自己|敵方|對手)?回合結束為止|回合結束為止"
                 r"|本回合結束前|敵方回合結束前)[^。；;]{0,16}費用", seg) or \
            re.search(r"費用(?:減少|-|變為)[^。；;]{0,10}"
                      r"(?:直到(?:自己|敵方|對手)?回合結束|本回合)", seg):
        return "until_end_of_turn"
    if re.search(r"永久[^。；;]{0,12}費用|費用[^。；;]{0,10}永久", seg):
        return "permanent"
    return ""


def _filter_cost_kwargs(text: str) -> dict:
    """費用過濾句式 → filter_cost/min/max kwargs（Step26B）。

    認「費用為N以下/以上」「費用N以下/以上」「費用為N至M」
    「費用為N的/費用N的」（等於）。無句式回 {}（不過濾，
    舊形狀不變）。供指定/隨機/全體目標、檢索、減費共用。
    """
    # 線D17：原始消費/原始費用同為費用過濾（原 tutor 等
    # 句式靜默丟棄過濾、needs_llm 亦不標）
    # 線G28：消費（裸）同費用過濾；等於/恰好為/不高於/
    # 不低於/至多/至少/介於A至B/在N以下原靜默丟棄過濾
    # （檢索誤抽全費用且不標 needs_llm）。
    _CP = r"(?:原始消費|原始費用|費用|消費)"
    # 線G37：中文數字（費用三以下/二至四）原靜默丟棄過濾，
    # 檢索誤抽全費用且不標 needs_llm；數字組統一 _NUM/_n。
    _CN = r"(\d+|[一二兩三四五六七八九十])"
    # 線G33：費用N點以上M點以下原只取一邊、N點變體原
    # 靜默丟棄過濾（檢索誤抽全費用且不標 needs_llm）
    if m := re.search(_CP + r"(?:為)?" + _CN + r"(?:點)?以上" + _CN + r"(?:點)?以下", text) or \
            re.search(_CP + r"(?:為)?" + _CN + r"(?:點)?以下" + _CN + r"(?:點)?以上", text):
        lo, hi = sorted((_n(m.group(1)), _n(m.group(2))))
        return {"filter_cost_min": lo, "filter_cost_max": hi}
    # 線G37：介於A與/和B之間、在A至B之間、A到B點之間原
    # 靜默丟棄過濾（檢索形類型亦遺失）。
    if m := re.search(_CP + r"(?:介於|在|為)?" + _CN + r"(?:點)?\s*"
                      r"(?:至|到|與|和|~|～|-)\s*" + _CN
                      + r"(?:點)?(?:之間)?", text):
        # Step28A 自查：反序範圍（5至3）正規化，避免 min>max
        # 使所有目標被 mask 全擋。
        lo, hi = sorted((_n(m.group(1)), _n(m.group(2))))
        return {"filter_cost_min": lo, "filter_cost_max": hi}
    # 線G24：未滿/不滿/小於（<N）、超過/大於（>N）、
    # N或以下/或以上原靜默丟棄過濾（檢索誤抽全費用）。
    # 線G35/G37：低於/高於/小於等於/大於等於/不少於/最多/
    # 最少/最高為/最低為、中文數字原靜默丟棄過濾
    if m := re.search(_CP + r"(?:為)?(?:小於等於)" + _CN + r"(?:點)?", text):
        return {"filter_cost_max": _n(m.group(1))}
    if m := re.search(_CP + r"(?:為)?(?:大於等於)" + _CN + r"(?:點)?", text):
        return {"filter_cost_min": _n(m.group(1))}
    if m := re.search(_CP + r"(?:為)?(?:未滿|不滿|小於|低於)" + _CN + r"(?:點)?", text):
        return {"filter_cost_max": _n(m.group(1)) - 1}
    if m := re.search(_CP + r"(?:為)?(?:超過|大於|高於)" + _CN + r"(?:點)?", text):
        return {"filter_cost_min": _n(m.group(1)) + 1}
    if m := re.search(_CP + r"(?:為)?(?:不高於|不超過|至多|最多|最高為)"
                      + _CN + r"(?:點)?", text):
        return {"filter_cost_max": _n(m.group(1))}
    if m := re.search(_CP + r"(?:為)?(?:不低於|不少於|至少|最少|最低為)"
                      + _CN + r"(?:點)?", text):
        return {"filter_cost_min": _n(m.group(1))}
    # 線C32：費用N或更低/或更高原靜默丟棄過濾
    if m := re.search(_CP + r"(?:為)?" + _CN + r"(?:點)?或(更低|更高)", text):
        return ({"filter_cost_max": _n(m.group(1))}
                if m.group(2) == "更低"
                else {"filter_cost_min": _n(m.group(1))})
    # 線G37：費用為N點以下/或以下原 lookahead 漏「點」，
    # 誤判 filter_cost=N（等於）而非上限。以下/以上分支
    # 須先於等於分支，且等於 lookahead 含點。
    if m := re.search(_CP + r"(?:為|在)?" + _CN
                      + r"(?:點)?(?:或)?(以下|以上)", text):
        key = "filter_cost_max" if m.group(2) == "以下" \
            else "filter_cost_min"
        return {key: _n(m.group(1))}
    if m := re.search(_CP + r"(?:等於|恰好為?|為)" + _CN + r"(?:點)?"
                      r"(?!(?:點)?(?:或)?(?:以下|以上|更低|更高|未滿|不滿|超過|至|到))", text):
        return {"filter_cost": _n(m.group(1))}
    if m := re.search(_CP + r"(?:為)?" + _CN + r"(?:點)?(未滿|不滿|超過)", text):
        return ({"filter_cost_max": _n(m.group(1)) - 1}
                if m.group(2) != "超過"
                else {"filter_cost_min": _n(m.group(1)) + 1})
    if m := re.search(_CP + r"(?:為)?" + _CN + r"(?:點)?的", text):
        return {"filter_cost": _n(m.group(1))}
    # 線G37：裸中文數字費（三費以下/三費的）原丟過濾。
    if m := re.search(r"([一二兩三四五六七八九十])費(以下|以上)", text):
        key = "filter_cost_max" if m.group(2) == "以下" \
            else "filter_cost_min"
        return {key: _n(m.group(1))}
    if m := re.search(r"([一二兩三四五六七八九十])費的", text):
        return {"filter_cost": _n(m.group(1))}
    # 線G35：裸「N費/N費以下/N費以上」原丟過濾
    if m := re.search(r"(?<!\d)(\d+)費(以下|以上)", text):
        key = "filter_cost_max" if m.group(2) == "以下" \
            else "filter_cost_min"
        return {key: int(m.group(1))}
    if m := re.search(r"(?<!\d)(\d+)費的", text):
        return {"filter_cost": int(m.group(1))}
    return {}


_CLASS_PAT = "(?:" + "|".join(_CLASS_ZH) + ")"


def _class_filter_kwargs(text: str) -> dict:
    """職業詞 → filter_class_id（夜魔=5 等）。"""
    for zh, cid in _CLASS_ZH.items():
        if zh in text:
            return {"filter_class_id": cid}
    return {}


def _filter_stat_kwargs(text: str) -> dict:
    """攻擊力/生命值過濾 → filter_atk_*/filter_hp_*（Step70）。

    認「攻擊力N以下/以上」「生命值為N以下/以上/等於N」；
    以當前攻防判定（sim），原始攻防句式不在此列。
    """
    out = {}
    for label, prefix in (("攻擊力", "filter_atk"), ("生命值", "filter_hp")):
        if m := re.search(label + r"(?:為)?(\d+)(?:點)?(以下|以上)", text):
            key = prefix + ("_max" if m.group(2) == "以下" else "_min")
            out[key] = int(m.group(1))
        elif m := re.search(label + r"(?:為|等於)(\d+)(?:點)?的", text):
            out[prefix + "_min"] = int(m.group(1))
            out[prefix + "_max"] = int(m.group(1))
    return out


def _tutor_qualifier_kwargs(text: str) -> dict:
    """檢索限定詞 kwargs（線B15）：不同名稱/具有【】/攻防限定
    原被檢索句式靜默丟棄（filter_type 亦遺失）。sim 已支援
    distinct_name/filter_keyword/filter_atk_*/filter_hp_*。"""
    out = {}
    # 線A33：「不同的」原被當特徵（filter_trait=不同的）或
    # 檢索形整段遺失；語意同不同名稱。
    if "不同名稱" in text or "不同的" in text:
        out["distinct_name"] = True
    # 線A29：特徵限定（具有「士兵」特徵的）原靜默丟棄、
    # 檢索誤取任意從者；sim _card_filter_ok 已支援
    # filter_trait。融合/謝幕曲限定同理（filter_fusion /
    # filter_keyword=last_words 既有 sim 判定）。
    m = re.search(r"(?:具有|擁有)「([^」]+)」特徵的"
                  r"|(?:具有|擁有)([^】的「]+)特徵的", text)
    if m:
        out["filter_trait"] = (m.group(1) or m.group(2)).strip()
    if re.search(r"(?:具有|擁有)【?融合】?的", text):
        out["filter_fusion"] = True
    m = re.search(r"(?:具有|擁有)【?([^】的]+)】?的", text)
    if m:
        kw = _KEYWORD_ZH.get(m.group(1).strip(), "")
        if m.group(1).strip() in ("謝幕曲", "\x00LW\x00"):
            kw = "last_words"
        # 線A35：具有【策動】原 filter 遺失誤取任意護符；
        # 比照謝幕曲以分支 trigger 判定（sim 同步）。
        if m.group(1).strip() == "策動":
            kw = "act"
        if kw:
            out["filter_keyword"] = kw
    # 線A33：裸關鍵字前綴（守護從者卡/疾馳從者卡）原誤作
    # 特徵 filter_trait 或檢索形遺失；關鍵字緊接從者/卡才認，
    # 防特徵名含關鍵字子串誤判。
    if "filter_keyword" not in out:
        for zh, kw in _KEYWORD_ZH.items():
            if re.search(re.escape(zh) + r"(?:從者|卡)", text):
                out["filter_keyword"] = kw
                break
    out.update(_filter_stat_kwargs(text))
    return out


_ZH_NUM = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_NUM = r"(\d+|[一二兩三四五六七八九十])"

def _n(v):
    return int(v) if str(v).isdigit() else _ZH_NUM.get(v, 0)

# 變量數值來源中文 → value_source（Step22）
_VALUE_SOURCES = [
    # Step72：敵方來源必須先於我方裸片語（場上從者數量/手牌張數
    # 會吃掉敵方前綴，靜默誤映射 my_*）
    (r"敵方場上從者數量|敵方從者數量", "opp_board_count"),
    (r"所有從者數量|場上所有從者數量", "all_board_count"),
    (r"自己的場上從者數量|自己場上從者數量|(?<!敵方)場上從者數量|自己的從者數量", "my_board_count"),
    (r"敵方手牌(?:張數|數量)", "opp_hand_count"),
    (r"自己(?:的)?手牌(?:張數|數量)|(?<!敵方)手牌張數", "my_hand_count"),
    (r"敵方墓地(?:卡片)?數量", "opp_graveyard"),
    (r"(?:自己(?:的)?)?墓地(?:卡片)?數量|墓地的卡片數量", "my_graveyard"),
    (r"土之印數量|土之印的數量", "earth_sigils"),
    # 線C36：敵方連擊/信仰先行，防子字串誤讀自己計數
    (r"敵方連擊數|敵方本回合已使用(?:的)?卡片(?:張數|數量|數)",
     "opp_combo_count"),
    (r"(?<!敵方)連擊數|(?<!敵方)本回合已使用(?:的)?卡片(?:張數|數量|數)",
     "combo_count"),
    # Step74：敵方護符須先於我方裸片語（場上護符數量會吃掉
    # 敵方前綴誤映射 my_amulet_count）；PP最大值同理加守衛
    (r"敵方場上護符(?:的)?數量|敵方的護符數量|敵方護符數量",
     "opp_amulet_count"),
    (r"(?:自己(?:的)?)?(?<!敵方)場上護符(?:的)?數量|自己的護符數量",
     "my_amulet_count"),
    (r"(?:自己的)?(?<!敵方)PP最大值", "max_pp"),
    # Step34A
    (r"證據數量|證據數", "evidence_count"),
    # 線JP255：X定義新來源（守護數/全場從者數/抽取卡消費）
    (r"擁有守護的從者卡張數|守護從者(?:卡)?張數", "my_ward"),
    (r"戰場上的從者卡張數|戰場上從者(?:卡)?張數", "all_board_count"),
    (r"所抽取之卡片的消費值|抽取之卡片的消費值", "last_drawn_cost"),
    # 線C36：敵方信仰值有 opp metric（原 needs_llm）
    (r"敵方信仰值", "opp_faith_count"),
    (r"(?<!敵方)信仰值", "faith_count"),
    (r"敵方連携數量|敵方連携數", "opp_rally_count"),  # 線X254
    (r"(?<!敵方)連携數量|(?<!敵方)連携數", "rally_count"),
    (r"回合數|目前回合", "turn"),
    (r"缺少的生命|已損失的生命", "hp_missing"),
    # 線C13：等同於此從者/自身攻擊力（原 needs_llm，sim 有
    # self_atk 來源）；須帶此/自身前綴，裸「攻擊力」可能指
    # 指定目標不臆測。
    (r"(?:此從者|自身|這張卡片?)的?攻擊力", "self_atk"),
    (r"(?:此從者|自身|這張卡片?)的?生命值", "self_hp"),
    (r"(?:此從者|自身|這張卡片?)的?費用", "self_cost"),
]


def _value_source_of(text):
    if "被破壞" in text or "捨棄" in text:
        return ""  # 本回合被破壞/捨棄數量無計數器，不臆測
    # Step74：敵方 PP 最大值無 value_source、合計/倍數/加減
    # 運算無欄位承載（X 定義的倍數另由 _extract_actions 處理），
    # 回空字串使呼叫端標 needs_llm，不靜默丟運算/錯邊。
    if re.search(r"敵方[^。；;，,]{0,6}PP最大值", text):
        return ""
    # 線BY255：一半/二分之一/半數/減半同除以2，原未擋而
    # 靜默以全額 value_source 執行（2倍高估）；無除數承載
    # 時回空標 needs_llm，不臆測捨入。
    if re.search(r"合計|總和|相加|\d+\s*倍|乘以|除以|一半"
                 r"|二分之一|半數|減半"
                 r"|(?:加|減|＋|\+|－|-)\s*\d+", text):
        return ""
    for pat, src in _VALUE_SOURCES:
        if re.search(pat, text):
            return src
    return ""


def _extract_actions(segment: str, token_stat_map=None):
    """中文句式 → actions（Step14/21 基礎 + Step22 P2 擴充）。

    Step22 新增：action target（隨機/全體/雙方/我方）、召喚 HP/
    token 身分/陣營、加入手牌/檢索/複製/返回/放逐/變身/奪取、
    變量數值（value_source）、費用修正、回復 PP、減益、自傷、
    從者回復、棄牌/洗回、生命上限。近似語意在 sim 與報告標明；
    無法可靠解析者仍回 needs_llm=True，不臆測。
    """
    acts, needs_llm = [], False
    # 線H31：還原失去/移除謝幕曲佔位（見 _split_segments）
    seg = segment.replace("\x00LWKW\x00", "謝幕曲")
    # 線AU254：全形 X/符號正規化（＋X／＋X、Ｘ為…原靜默無解析）
    # 線JO255：官方 cht 具名引號為『X』，召喚等句式只認「X」
    # 原整段無解析（基本卡召喚真理/王室車夫等）；正規化引號。
    seg = seg.replace("『", "「").replace("』", "」")
    # 線JS2b：發動N次「隨機給予…點傷害」逐次獨立抽選（可重複
    # 命中同一目標，與隨機N張不重複區分）；展開為N句交既有
    # 隨機傷害句式。亡者召還等非傷害引號能力不展開（另有承載）。
    def _repeat_quoted(m):
        inner = m.group(2)
        if "點傷害" not in inner:
            return m.group(0)
        return "。".join([inner] * _n(m.group(1))) + "。"
    seg = re.sub(r"發動" + _NUM + r"次「([^」]+)」",
                 _repeat_quoted, seg)
    # 線JO255：官方指定語序（指定1張敵方戰場上的從者卡。
    # 將其破壞/使其消失/使其返回手牌中、隨機給予1張…、
    # 自己戰場上全部的從者卡）正規化為既有句式。
    seg = re.sub(r"指定1張(敵方|自己|自己的)戰場上(?:的)?"
                 r"(生命值為\d+以下的)?(從者卡|卡片)。將其破壞",
                 lambda m: "破壞1個" + ("敵方" if m.group(1) == "敵方"
                                        else "自己的") + "從者", seg)
    seg = re.sub(r"指定1張(敵方|自己|自己的)戰場上(?:的)?"
                 r"(生命值為\d+以下的)?(從者卡|卡片)。使其消失",
                 lambda m: "使1個" + (m.group(2) or "")
                 + ("敵方" if m.group(1) == "敵方" else "自己的")
                 + "從者消失", seg)
    seg = re.sub(r"指定1張(敵方|自己|自己的)戰場上(?:的)?"
                 r"(從者卡|卡片)。使其返回手牌中?",
                 lambda m: "使1個" + ("敵方" if m.group(1) == "敵方"
                                        else "自己的")
                 + ("從者" if m.group(2) == "從者卡" else "卡片")
                 + "返回手牌", seg)
    seg = re.sub(r"指定1張(敵方|自己|自己的)戰場上的從者卡。"
                 r"給予其(\d+)點傷害",
                 lambda m: "給予1個"
                 + ("敵方" if m.group(1) == "敵方" else "自己的")
                 + "從者" + m.group(2) + "點傷害", seg)
    seg = re.sub(r"隨機給予1張(敵方|自己|自己的)戰場上的"
                 r"從者卡(\d+)點傷害",
                 lambda m: "隨機給予1個"
                 + ("敵方" if m.group(1) == "敵方" else "自己的")
                 + "從者" + m.group(2) + "點傷害", seg)
    seg = seg.replace("自己戰場上全部的從者卡", "自己的全體從者")
    seg = seg.replace("敵方戰場上全部的從者卡", "敵方全體從者")
    seg = seg.replace("戰場上全部的從者卡", "全體從者")
    seg = (seg.replace("Ｘ", "X").replace("Ｙ", "Y")
           .replace("＋", "+")
           .replace("／", "/").replace("－", "-"))
    # Step34A：自己的回合中=光環近似為本回合（原永久高估）
    # 線E19：授予期間全形——原只認「直到回合結束」，
    # 「直到敵方回合結束/下個自己回合結束」期間遺失變永久
    # （潛行/威壓等關鍵字授予皆受影響）。
    if re.search(r"(?:直到|至)(?:下個自己的回合|自己的下個回合"
                 r"|下一個自己的回合|自己的下一個回合"
                 r"|下個自己回合)結束", seg):
        duration = "until_next_turn_end"
    elif re.search(r"(?:直到|至)(?:下個|下一個)?(?:敵方|對手)"
                   r"(?:的)?回合結束", seg):
        # 線D33：直到下個敵方回合結束原期間遺失變永久
        duration = "until_opp_end_of_turn"
    elif re.search(r"(?:直到|至)(?:(?:下個|下一個)?(?:自己|自己的)"
                   r"|(?:自己|自己的)(?:的)?(?:下個|下一個)?)"
                   r"(?:的)?回合開始", seg):
        # 線E33：直到下個自己回合開始原期間遺失變永久；
        # 到期點=敵方回合結束（自己下回合開始前）
        duration = "until_opp_end_of_turn"
    elif re.search(r"(?:直到|至)(?:自己|自己的)(?:的)?回合結束",
                   seg) or "直到回合結束" in seg \
            or "自己的回合中" in seg \
            or "自己回合中" in seg \
            or re.search(r"在本回合中?(?:獲得|給予|賦予)"
                         r"|^本回合中[，,]?(?:自己的|我方|敵方|使|給予)"
                         r"|[+-]\d+/[+-]\d+[，,]?本回合中", seg):
        # 線E33：本回合中授予原期間遺失變永久（守護等）
        duration = "until_end_of_turn"
    else:
        duration = ""
    # Step26B：目標費用過濾片語（費用為N以下/以上/至M/的），
    # 插入各指定/隨機/全體句式；_filter_cost_kwargs 解析。
    # 線G28：界詞變體（不高於/至少/等於/介於/在N以下/消費）
    # 同步進目標片語，原破壞指定句式整段無解析。
    # 線G37：中文數字/介於與和之間/在…之間/最多最少/
    # 最高最低為同步進目標片語（原指定句式整段無解析）。
    _CNN = r"(?:\d+|[一二兩三四五六七八九十])"
    _CF = (r"(?:(?:(?:原始消費|原始費用|費用|消費)"
           r"(?:(?:介於|在)" + _CNN + r"(?:點)?(?:至|到|與|和)"
           + _CNN + r"(?:點)?(?:之間)?"
           r"|" + _CNN + r"(?:點)?(?:至|到|~|～|-)" + _CNN
           + r"(?:點)?之間"
           r"|(?:為|等於|恰好為?|在)?"
           r"(?:(?:未滿|不滿|小於等於|大於等於|小於|低於|超過|大於|高於|不高於|不超過|不低於|不少於|至多|至少|最多|最少|最高為|最低為)"
           + _CNN + r"(?:點)?"
           # 線C32：費用N或更低/或更高同步進目標片語（保留G33點/range）
           r"|" + _CNN + r"(?:點)?(?:或(?:更低|更高)|(?:或)?(?:以下|以上|未滿|不滿|超過|至"
           + _CNN + r"(?:點)?|到" + _CNN + r"(?:點)?))?"
           r"(?:" + _CNN + r"(?:點)?(?:以下|以上))?))"
           r"|(?:\d+|[一二兩三四五六七八九十])費(?:以下|以上)?)的)?")
    # 線G27：傷害目標關鍵字過濾（具有【守護】的敵方全體/
    # 2個具有【守護】的敵方從者原丟過濾或整段無解析）。
    _KW_ALT = "(?:" + "|".join(_KEYWORD_ZH) + ")"
    _MF = (r"(?:" + _CF + r"|(?:具有|擁有)【?" + _KW_ALT
           + r"】?的)?")

    def _dmg_kw_kwargs(text):
        m = re.search(r"(?:具有|擁有)【?(" + _KW_ALT + r")】?的",
                      text)
        return ({"filter_keyword": _KEYWORD_ZH[m.group(1)]}
                if m else {})

    # 線E33：裸關鍵字前綴（守護從者）過濾 kwargs，供回手/
    # 消失等句式承載（原整段無解析 needs_llm）
    _KF = (r"(?:(?:具有|擁有)【?(?:" + _KW_ALT + r")】?的"
           r"|【?(?:" + _KW_ALT + r")】?)?")

    def _kw_filter_kwargs(text):
        m = re.search(r"(?:具有|擁有)【?(" + _KW_ALT + r")】?的"
                      r"|【?(" + _KW_ALT + r")】?從者", text)
        if not m:
            return {}
        return {"filter_keyword":
                _KEYWORD_ZH[m.group(1) or m.group(2)]}

    # --- 變量數值（先處理，避免常數句式誤吃 X）---
    # 線AU254（X 偏移）+BF255（Y 雙變量）+BT255（除法）聯集：
    # X/Y 定義皆可帶倍率/偏移/除法，執行值
    # =base+floor(來源/divisor)*mult（sim _resolve_act_value）。
    var_src, var_mult, var_base, var_divisor = "", 1, 0, 1
    var_y_src, var_y_mult, var_y_base, var_y_divisor = "", 1, 0, 1
    _var_cost_handled = False

    def _parse_var_def(_def):
        _mult, _base, _div = 1, 0, 1
        _def = _def.strip()
        # 線AU254：來源±N 偏移以 base 承載（倍數後偏移同承載）
        if _om := re.search(r"(?:^|[^0-9])(\+|-|加|減)\s*(\d+)\s*$",
                            _def) or (
                re.search(r"(\+|-)\s*(\d+)\s*$", _def)
                if re.search(r"除以|倍", _def) else None):
            _base = int(_om.group(2)) * (
                -1 if _om.group(1) in ("-", "減") else 1)
            _def = _def[:_om.start(1)].rstrip("的 ")
        # 線BT255：計數除以N（floor）以 divisor 承載
        if _dm := re.search(
                r"除以\s*(\d+|[一二兩三四五六七八九十])", _def):
            _div = max(1, _n(_dm.group(1)))
            if re.search(r"倍|乘以|\*", _def[_dm.end():]):
                return "", 1, 0, 1  # 除後再乘無欄位承載，不臆測
            _def = _def[:_dm.start()].rstrip("的 ")
        if re.search(r"合計|總和|相加", _def):
            # Step74：我方+敵方場上從者合計=all_board_count；
            # 其他合計無欄位承載，標 needs_llm 不靜默取一邊
            if re.search(r"自己的?場上從者數量|自己的從者數量", _def) \
                    and re.search(r"敵方場上從者數量|敵方從者數量",
                                  _def):
                return "all_board_count", 1, _base, _div
            return "", 1, 0, 1
        if _mm := re.search(
                r"(?:(\d+)\s*倍|乘以\s*(\d+)|\*\s*(\d+))", _def):
            # Step74：數量*N 以 mult 倍率承載（原丟倍數）
            return (_value_source_of(_def[:_mm.start()]),
                    int(_mm.group(1) or _mm.group(2)
                        or _mm.group(3)), _base, _div)
        return _value_source_of(_def), 1, _base, _div

    # 線BF255：X/Y 定義互截斷於對方定義，避免誤吃對方片語
    if m := re.search(r"Y\s*為([^。；;]+)", seg):
        (var_y_src, var_y_mult, var_y_base, var_y_divisor) = \
            _parse_var_def(re.split(r"[，,]\s*X\s*為", m.group(1))[0])
        if not var_y_src:
            needs_llm = True
    if m := re.search(r"X\s*為([^。；;]+)", seg):
        (var_src, var_mult, var_base, var_divisor) = \
            _parse_var_def(re.split(r"[，,]\s*Y\s*為", m.group(1))[0])
        if not var_src:
            needs_llm = True
    _xkw = {"base_value": var_base,
            **({"value_divisor": var_divisor}
               if var_divisor > 1 else {})}
    # 線BF255：雙變量/費用-X 未給定義不得靜默丟棄
    if re.search(r"[+\-＋－]X\s*/|[+\-＋－]Y\b|/\s*[+\-＋－][XY]"
                 r"|(?:費用|消費)\s*[+\-＋－][XY]", seg) and \
            not (var_src or var_y_src):
        needs_llm = True
    if var_src or var_y_src:
        # 線C23：X 傷害原只認敵方主戰者/敵方全體/敵方指定，
        # 自己的全體/主戰者/指定、全體從者、雙方主戰者全漏
        # 解析且不標 needs_llm。主戰者雙方並列只記 both。
        if re.search(r"(?:雙方(?:的)?主戰者|自己(?:和|與|及)敵方主戰者"
                     r"|敵方(?:和|與|及)自己主戰者)[^。；;]*?X\s*點傷害",
                     seg):
            acts.append(_act("dmg_face", var_mult, target="both_leaders",
                             value_source=var_src, **_xkw))
        else:
            if re.search(r"敵方主戰者[^。；;]*?X\s*點傷害", seg):
                acts.append(_act("dmg_face", var_mult, target="opp_leader",
                                 value_source=var_src, **_xkw))
            if re.search(r"(?:自己的|我方)主戰者[^。；;]*?X\s*點傷害", seg):
                acts.append(_act("dmg_face", var_mult, target="my_leader",
                                 value_source=var_src, **_xkw))
        # 線AU254+BF255+BT255 聯集：增益軸 X/Y/常數任意組合
        # （+X/+X、+X/+Y、-X/-Y、+X/+1、+0/+Y、攻擊力+X生命值+Y）
        # 與全體/其他/隨機/指定/自身目標，逐處解析不重複發射；
        # 偏移以 base/secondary_base（負軸同步翻號）、除法以
        # value_divisor 承載。雙軸除數不同無欄位可承載，標
        # needs_llm 不臆測。chosen_my 的 action_type 保留既有
        # 差異：AU254 buff_ally、BF255（含 Y）buff_follower，
        # target 明示時 sim 結算等價。
        _buff_toks = [(m.group(1), m.group(2), m.start())
                      for m in re.finditer(
                          r"([+-]?(?:X|Y|\d+))/([+-]?(?:X|Y|\d+))", seg)
                      if "X" in m.group(0) or "Y" in m.group(0)]
        if not _buff_toks:
            if _wm := re.search(
                    r"攻擊力\s*([+-])(X|Y)"
                    r"[^。；;]{0,4}?生命值\s*([+-])(X|Y)", seg):
                _buff_toks = [(_wm.group(1) + _wm.group(2),
                               _wm.group(3) + _wm.group(4),
                               _wm.start())]
        for _atok, _htok, _bpos in _buff_toks:
            def _axis(tok):
                _sign = -1 if tok.startswith("-") else 1
                _body = tok.lstrip("+-")
                if _body == "X":
                    return (_sign * var_mult, var_src,
                            _sign * var_base, var_divisor)
                if _body == "Y":
                    return (_sign * var_y_mult, var_y_src,
                            _sign * var_y_base, var_y_divisor)
                return int(tok), "", 0, 1
            _av, _as, _ab, _ad = _axis(_atok)
            _hv, _hs, _hb, _hd = _axis(_htok)
            if (_atok.lstrip("+-") in ("X", "Y") and not _as) or \
                    (_htok.lstrip("+-") in ("X", "Y") and not _hs):
                needs_llm = True
                continue
            _vdivs = [_d for _tok, _d in ((_atok, _ad), (_htok, _hd))
                      if _tok.lstrip("+-") in ("X", "Y")]
            if len(set(_vdivs)) > 1:
                needs_llm = True
                continue
            _bdiv = _vdivs[0] if _vdivs else 1
            _pre = seg[max(0, _bpos - 24):_bpos]
            if re.search(r"(?:自己的|我方)其他(?:全體|全部|所有)?從者"
                         r"|其他(?:自己的|我方)(?:全體|全部|所有)?從者",
                         _pre):
                _bt, _bact = "all_other_my_followers", "buff_all_ally"
            elif re.search(r"(?:自己的|我方)(?:全體|全部|所有)從者"
                           r"|(?:全體|全部|所有)(?:自己的|我方)從者",
                           _pre):
                _bt, _bact = "all_my_followers", "buff_all_ally"
            elif re.search(r"敵方(?:全體|全部|所有)從者"
                           r"|(?:全體|全部|所有)敵方從者", _pre):
                _bt, _bact = "all_opp_followers", "buff_follower"
            elif re.search(r"隨機[^。；;]*?敵方從者", _pre):
                _bt, _bact = "random_opp_follower", "buff_follower"
            elif re.search(r"隨機[^。；;]*?(?:自己的|我方)從者", _pre):
                _bt, _bact = "random_my_follower", "buff_follower"
            elif re.search(r"隨機\s*(?:1|一)個從者", _pre):
                # 線BF255：裸隨機1個從者歸 random_my_follower
                _bt, _bact = "random_my_follower", "buff_follower"
            elif re.search(r"1個(?:自己的|我方)從者"
                           r"|(?:自己的|我方)1個從者", _pre):
                _bt = "chosen_my_follower"
                _bact = ("buff_follower" if "Y" in (_atok + _htok)
                         else "buff_ally")
            elif re.search(r"1個敵方從者|敵方的?1個從者", _pre):
                _bt, _bact = "chosen_opp_follower", "buff_follower"
            elif re.search(r"1個從者", _pre):
                _bt, _bact = "chosen_any_follower", "buff_follower"
            else:
                _bt, _bact = "self", "buff_self"
            acts.append(_act(
                _bact, _av, _hv, target=_bt, duration=duration,
                **({"value_source": _as, "base_value": _ab}
                   if _as else {}),
                **({"secondary_source": _hs,
                    "secondary_base_value": _hb} if _hs else {}),
                **({"value_divisor": _bdiv} if _bdiv > 1 else {})))
        # 線BF255+BL255+BT255 聯集：費用±X/±Y 唯一發射點
        # （手牌減費 cost_reduce_hand、自身 cost_reduce_self、
        # +X 增費；偏移/除法承載，增費 base 同步翻號；手牌
        # 類型過濾承載線BT255 法術/從者/護符限定）。裸費用-X
        # 無主體標 needs_llm（線AU254/BF255），後段線BT255
        # 費用-X 以 _var_cost_handled 去重不重複發射。
        for _cm in re.finditer(
                r"(?:費用|消費)\s*([+-])\s*(X|Y)", seg):
            _var_cost_handled = True
            _csrc, _cmult, _cbase, _cdiv = (
                (var_src, var_mult, var_base, var_divisor)
                if _cm.group(2) == "X" else
                (var_y_src, var_y_mult, var_y_base, var_y_divisor))
            if not _csrc:
                needs_llm = True
                continue
            _cpre = seg[:_cm.start()]
            _inc = _cm.group(1) == "+"
            _ckw = {"value_source": _csrc,
                    **({"value_divisor": _cdiv} if _cdiv > 1 else {})}
            if re.search(r"(?:此卡|這張卡片?|此從者|自身)"
                         r"(?:的)?$", _cpre[-12:]):
                acts.append(_act(
                    "cost_reduce_self",
                    -_cmult if _inc else _cmult,
                    base_value=-_cbase if _inc else _cbase,
                    duration=duration, **_ckw))
            elif "手牌" in _cpre:
                _lim = 1 if re.search(
                    r"(?:隨機|指定)?\s*(?:1|一)張[^。；;]{0,8}手牌"
                    r"|手牌中(?:隨機|指定)?\s*(?:1|一)張",
                    _cpre) else 0
                _ftm = re.search(
                    r"手牌[^。；;]{0,16}?(法術|從者|護符)"
                    r"(?:卡片|卡)?(?:的)?$", _cpre)
                _ft = ({"法術": "spell", "從者": "follower",
                        "護符": "amulet"}[_ftm.group(1)]
                       if _ftm else "")
                acts.append(_act(
                    "cost_increase_hand" if _inc
                    else "cost_reduce_hand",
                    _cmult, _lim, base_value=_cbase,
                    duration=duration, **_ckw,
                    **({"filter_type": _ft} if _ft else {}),
                    **({"target": "opp_leader"}
                       if re.search(r"敵方[^。；;]{0,6}手牌", _cpre)
                       else {})))
            else:
                needs_llm = True
        # Step34A：全體/指定 X 點、抽 X 張
        _x_all = False
        for _pat, _tgt in (
                (r"(?:敵方全體從者|全部敵方從者|敵方從者全體)",
                 "all_opp_followers"),
                (r"(?:自己的全體從者|我方全體從者|自己的從者全體"
                 r"|我方從者全體|全部自己的從者|全部我方從者)",
                 "all_my_followers"),
                (r"(?:(?<!敵方)(?<!自己的)(?<!我方)全體從者"
                 r"|(?<!敵方)(?<!自己的)(?<!我方)全部從者"
                 r"|戰場上全部的從者卡|全部的從者卡)",  # 線JP255
                 "all_followers")):
            if re.search(_pat + r"[^。；;]*?X\s*點傷害", seg):
                acts.append(_act("dmg_follower", var_mult, target=_tgt,
                                 value_source=var_src, **_xkw))
                _x_all = True
        if not _x_all:
            if re.search(r"(?:1個敵方從者|敵方從者)[^。；;]*?X\s*點傷害",
                         seg):
                acts.append(_act("dmg_follower", var_mult,
                                 target="chosen_opp_follower",
                                 value_source=var_src, **_xkw))
            if re.search(r"(?:1個自己的從者|自己的1個從者|1個我方從者)"
                         r"[^。；;]*?X\s*點傷害", seg):
                acts.append(_act("dmg_follower", var_mult,
                                 target="chosen_my_follower",
                                 value_source=var_src, **_xkw))
        if m := re.search(
                r"(雙方(?:玩家)?各|自己(?:和|與|及)敵方各"
                r"|敵方(?:和|與|及)自己各|(?:使|讓)?敵方|自己)?"
                r"(?:抽取|抽)X\s*張", seg):
            # 線D23：變量抽牌原丟目標（敵方/雙方各抽X 誤歸自己）
            _who = m.group(1) or ""
            _tgt = ("both_players" if "各" in _who else
                    "opp_leader" if "敵方" in _who else "")
            acts.append(_act("draw", var_mult, value_source=var_src,
                             **_xkw,
                             **({"target": _tgt} if _tgt else {})))
        # 線BL255：此卡費用減少/增加/變為 X/Y（原無解析
        # needs_llm）；費用±X/Y 已由上方線BF255 承載，不重複
        # 發射。sim 靜態計價即時重算 value_source。
        if _blm := re.search(
                r"(?:此卡|這張卡片?|此從者|自身)(?:的)?(?:費用|消費)"
                r"(減少|降低|下降|增加|上升|提高|變為|變成|改為|設定為)"
                r"\s*(X|Y)", seg):
            _bsrc, _bmult, _bbase, _bdiv = (
                (var_src, var_mult, var_base, var_divisor)
                if _blm.group(2) == "X" else
                (var_y_src, var_y_mult, var_y_base, var_y_divisor))
            if not _bsrc:
                needs_llm = True
            elif _blm.group(1) in ("變為", "變成", "改為", "設定為"):
                acts.append(_act(
                    "set_cost_self", _bmult, value_source=_bsrc,
                    base_value=_bbase, duration=duration,
                    **({"value_divisor": _bdiv} if _bdiv > 1 else {})))
            else:
                _binc = _blm.group(1) in ("增加", "上升", "提高")
                acts.append(_act(
                    "cost_reduce_self",
                    -_bmult if _binc else _bmult,
                    value_source=_bsrc,
                    base_value=-_bbase if _binc else _bbase,
                    duration=duration,
                    **({"value_divisor": _bdiv} if _bdiv > 1 else {})))
    if var_src:
        # 線AU254：回復 X（原無解析）、隨機 X 個目標（原無解析
        # 或誤作指定）、破壞 X 個隨機（原無解析）；偏移/除法
        # 以 base_value/value_divisor 承載（線BT255）。
        if re.search(r"回復(?:自己的|我方)?主戰者X\s*點|回復X\s*點生命",
                     seg):
            acts.append(_act("heal", var_mult, target="my_leader",
                             value_source=var_src, **_xkw))
        elif re.search(r"(?:1個自己的從者|自己的1個從者)"
                       r"[^。；;]*?回復X\s*點", seg):
            acts.append(_act("heal", var_mult,
                             target="chosen_my_follower",
                             value_source=var_src, **_xkw))
        if m := re.search(r"隨機X個(敵方|自己的|我方)?從者"
                          r"[^。；;]*?(\d+)\s*點傷害", seg):
            # target_count_source 無偏移/除法欄位，不靜默 miscount
            if var_base or var_divisor > 1:
                needs_llm = True
            acts.append(_act(
                "dmg_follower", int(m.group(2)),
                target=("random_opp_follower" if m.group(1) == "敵方"
                        else "random_my_follower"
                        if m.group(1) in ("自己的", "我方")
                        else "random_follower"),
                target_count_source=var_src))
        # 線JP255：隨機給予N張敵方從者X點傷害（波搖花的裁斷）
        if m := re.search(r"隨機給予" + _NUM + r"[張個](敵方|自己的|我方)?(?:戰場上的)?從者卡?X\s*點傷害", seg):
            acts.append(_act("dmg_follower", var_mult,
                             target=("random_opp_follower" if m.group(2) == "敵方"
                                     else "random_my_follower" if m.group(2) else "random_follower"),
                             target_count=_n(m.group(1)),
                             value_source=var_src, **_xkw))
        if re.search(r"(?:破壞|消滅)X個隨機敵方從者"
                     r"|隨機(?:破壞|消滅)X個敵方從者", seg):
            acts.append(_act("destroy_opp_follower", var_mult,
                             target="random_opp_follower",
                             value_source=var_src, **_xkw))
    # 線C23：等同於傷害同 X，原只認敵方目標，自己的全體/
    # 指定/主戰者、全體從者、雙方主戰者全漏解析。
    _eq_all = False
    for _pat, _tgt in (
            (r"(?:敵方全體從者|全部敵方從者|敵方從者全體)(?!分配)",
             "all_opp_followers"),
            (r"(?:自己的全體從者|我方全體從者|自己的從者全體"
             r"|我方從者全體|全部自己的從者|全部我方從者)",
             "all_my_followers"),
            (r"(?:(?<!敵方)(?<!自己的)(?<!我方)全體從者"
             r"|(?<!敵方)(?<!自己的)(?<!我方)全部從者)",
             "all_followers")):
        if m := re.search(_pat + r"[^。；;]*?等同於([^。；;，,]+?)的傷害",
                          seg):
            src = _value_source_of(m.group(1))
            if src:
                acts.append(_act("dmg_follower", 1, target=_tgt,
                                 value_source=src))
                _eq_all = True
            else:
                needs_llm = True
    if not _eq_all:
        # 線C26：隨機/多指定等同傷害原誤作指定單體（隨機遺失、
        # target_count 遺失）；先承接，_eq_all 擋下方指定重複。
        for m in re.finditer(
                r"隨機(?:給予|對)?" + _NUM + r"個(敵方|自己的|我方)?從者"
                r"[^。；;]*?等同於([^。；;，,]+?)的傷害", seg):
            src = _value_source_of(m.group(3))
            if src:
                acts.append(_act(
                    "dmg_follower", 1,
                    target=("random_opp_follower" if m.group(2) == "敵方"
                            else "random_my_follower"
                            if m.group(2) in ("自己的", "我方")
                            else "random_follower"),
                    target_count=_n(m.group(1)), value_source=src))
                _eq_all = True
            else:
                needs_llm = True
        for m in re.finditer(
                r"(?<!隨機)(?<!隨機給予)(?<!隨機對)" + _NUM
                + r"個(敵方|自己的|我方)?從者各等同於"
                r"([^。；;，,]+?)的傷害", seg):
            if _n(m.group(1)) >= 2:
                src = _value_source_of(m.group(3))
                if src:
                    acts.append(_act(
                        "dmg_follower", 1,
                        target=("chosen_opp_follower"
                                if m.group(2) == "敵方"
                                else "chosen_my_follower"
                                if m.group(2) in ("自己的", "我方")
                                else "chosen_any_follower"),
                        target_count=_n(m.group(1)), value_source=src))
                    _eq_all = True
                else:
                    needs_llm = True
    if not _eq_all:
        if m := re.search(r"(?:1個敵方從者|敵方的?1個從者|敵方從者)[^。；;]*?等同於([^。；;，,]+?)的傷害", seg):
            src = _value_source_of(m.group(1))
            if src:
                acts.append(_act("dmg_follower", 1,
                                 target="chosen_opp_follower",
                                 value_source=src))
            else:
                needs_llm = True
        if m := re.search(r"(?:1個自己的從者|自己的1個從者|1個我方從者|我方1個從者)[^。；;]*?等同於([^。；;，,]+?)的傷害", seg):
            src = _value_source_of(m.group(1))
            if src:
                acts.append(_act("dmg_follower", 1,
                                 target="chosen_my_follower",
                                 value_source=src))
            else:
                needs_llm = True
    # Step34A：直傷等同於數量、抽等同於數量
    if m := re.search(r"(?:雙方(?:的)?主戰者|自己(?:和|與|及)敵方主戰者|敵方(?:和|與|及)自己主戰者)[^。；;]*?等同於([^。；;，,]+?)的傷害", seg):
        src = _value_source_of(m.group(1))
        if src:
            acts.append(_act("dmg_face", 1, target="both_leaders",
                             value_source=src))
        else:
            needs_llm = True
    else:
        if m := re.search(r"敵方主戰者[^。；;]*?等同於([^。；;，,]+?)的傷害", seg):
            src = _value_source_of(m.group(1))
            if src:
                acts.append(_act("dmg_face", 1, target="opp_leader",
                                 value_source=src))
            else:
                needs_llm = True
        if m := re.search(r"(?:自己的|我方)主戰者[^。；;]*?等同於([^。；;，,]+?)的傷害", seg):
            src = _value_source_of(m.group(1))
            if src:
                acts.append(_act("dmg_face", 1, target="my_leader",
                                 value_source=src))
            else:
                needs_llm = True
    if m := re.search(
            r"(雙方(?:玩家)?各|自己(?:和|與|及)敵方各"
            r"|敵方(?:和|與|及)自己各|(?:使|讓)?敵方|自己)?"
            # 線A30：「數量張卡片」語序原無解析（needs_llm）
            r"(?:抽取|抽)等同於([^。；;，,]+?)(?:的|張)(?:牌|卡片)", seg):
        src = _value_source_of(m.group(2))
        if src:
            _who = m.group(1) or ""
            _tgt = ("both_players" if "各" in _who else
                    "opp_leader" if "敵方" in _who else "")
            acts.append(_act("draw", 1, value_source=src,
                             **({"target": _tgt} if _tgt else {})))
        else:
            needs_llm = True
    if m := re.search(r"回復(?:自己的|我方)?主戰者等同於([^。；;，,]+?)的生命", seg):
        src = _value_source_of(m.group(1))
        if src:
            acts.append(_act("heal", 1, target="my_leader", value_source=src))
        else:
            needs_llm = True
    if re.search(r"等同於被破壞", seg):
        needs_llm = True  # 被破壞從者費用無上下文欄位，不臆測
    if var_src:
        if m := re.search(r"召喚X個(\d+)/(\d+)", seg):
            # Step72：召喚數量=X，secondary_source 供 sim 計數
            acts.append(_act("summon_follower", int(m.group(1)), var_mult,
                             hp_value=int(m.group(2))
                             if int(m.group(2)) != int(m.group(1)) else 0,
                             secondary_source=var_src,
                             secondary_base_value=var_base,
                             **({"value_divisor": var_divisor}
                                if var_divisor > 1 else {})))
        if re.search(r"(?:破壞|消滅)X個敵方從者", seg):
            acts.append(_act("destroy_opp_follower", var_mult,
                             target="chosen_opp_follower",
                             value_source=var_src, **_xkw))

    # --- 抽牌（雙方/直到 N 張/一般）---
    # 線B15：自己+敵方分別抽原 elif 只剩敵方；「自己和敵方
    # 各抽」原只剩自己；「抽取N張從者卡」原被一般抽牌重複
    # 命中（draw+tutor 雙計）。改逐一掃描分類，檢索形交 tutor。
    # 線D23：雙方/抽到N張與其他抽牌原 elif 互斥漏抽（抽1，
    # 雙方各抽1 只剩雙方）；「雙方抽/每位玩家抽/雙方各抽取」
    # 原只抽自己；draw_until 變為/達到/為 與敵方/雙方目標
    # 遺失。改三類全掃描、跳過已佔 span、依原文順序輸出。
    _draw_found = []  # (pos, act)
    _draw_spans = []
    # 線A30：抽後修正/條件/重複原靜默遺失且不標 needs_llm
    # （抽並使其費用-1、若為法術卡則…、重複N次只抽一次）；
    # 無 just_added 費用/條件欄位承載，明示 needs_llm。
    # 線A35：抽N張卡片M次/重複抽原只抽一次不標；該卡片/
    # 抽到的卡片費用-N 原靜默遺失。
    if re.search(r"抽[^。；;]*?(?:並使其|使其|其中\d+張|該卡片"
                 r"|抽到的卡片)[^。；;，,]*費用"
                 r"|若為(?:從者|法術|護符)卡則"
                 r"|重複(?:此效果)?\d+次|重複\d+次抽|重複抽"
                 r"|抽(?:取)?\d+張[^。；;，,]{0,8}?\d+次", seg):
        needs_llm = True
    for m in re.finditer(
            r"(?:雙方(?:玩家)?|每位玩家|所有玩家"
            r"|自己(?:和|與|及)敵方|敵方(?:和|與|及)自己)"
            r"各?(?:抽取|抽)" + _NUM + r"張([^。；;，,]{0,24})", seg):
        # 線A30：雙方各抽法術/職業/特徵卡原 draw+tutor 雙計
        # （檢索形交 tutor，target=both_players 已承載）
        # 線A35：具名/同名/進化/倒數原不屬限定，雙方各抽
        # 「X」draw+tutor 雙計。
        if re.match(r"(?:不同名稱的|同名|與[^，。；;]{0,8}同名|費用"
                    r"|具有|擁有|攻擊力|生命值|已進化|未進化|進化"
                    r"|倒數|「|"
                    + _CLASS_PAT
                    + r"|從者|法術|護符|[^卡片牌，。；;]{1,8}卡)",
                    m.group(2) or ""):
            continue
        _draw_found.append((m.start(), _act(
            "draw", _n(m.group(1)), target="both_players")))
        _draw_spans.append(m.span())
    for m in re.finditer(
            r"(雙方(?:玩家)?|自己(?:和|與|及)敵方"
            r"|敵方(?:和|與|及)自己|(?:使|讓)?敵方|自己)?"
            # 線A30：「抽卡直到」「直到自己的/敵方手牌」原無解析
            r"各?抽(?:牌|卡|取卡片)?直到(?:自己的?|敵方的?|對手的?|其)?手牌"
            r"(?:有|變為|達到|達|為)" + _NUM + r"張", seg):
        _who = m.group(1) or ""
        _tgt = ("both_players" if re.search(
                    r"雙方|和敵方|與敵方|及敵方|敵方(?:和|與|及)自己",
                    _who)
                else "opp_leader" if ("敵方" in _who or re.search(
                    r"直到(?:敵方|對手)的?手牌", m.group(0))) else "")
        _draw_found.append((m.start(), _act(
            "draw_until", _n(m.group(2)),
            **({"target": _tgt} if _tgt else {}))))
        _draw_spans.append(m.span())
    for m in re.finditer(
            r"(雙方(?:玩家)?|自己(?:和|與|及)敵方"
            r"|敵方(?:和|與|及)自己|(?:使|讓)?敵方|自己)?"
            r"各?抽(?:牌|卡|取卡片)?直到(?:自己的?|敵方的?|對手的?|其)?手牌上限", seg):
        _who = m.group(1) or ""
        _tgt = ("both_players" if re.search(
                    r"雙方|和敵方|與敵方|及敵方|敵方(?:和|與|及)自己",
                    _who)
                else "opp_leader" if ("敵方" in _who or re.search(
                    r"直到(?:敵方|對手)的?手牌", m.group(0))) else "")
        _draw_found.append((m.start(), _act(
            "draw_until", 9,  # MAX_HAND=9
            **({"target": _tgt} if _tgt else {}))))
        _draw_spans.append(m.span())
    # 線A30：「抽滿手牌/將手牌抽滿」原無解析（needs_llm）；
    # 語意即抽直到手牌上限。敵方/雙方目標同步承載。
    for m in re.finditer(
            r"(雙方(?:玩家)?|自己(?:和|與|及)敵方"
            r"|敵方(?:和|與|及)自己|(?:使|讓)?敵方|自己)?"
            r"各?(?:抽滿手牌|將手牌抽滿)", seg):
        _who = m.group(1) or ""
        _tgt = ("both_players" if re.search(
                    r"雙方|和敵方|與敵方|及敵方|敵方(?:和|與|及)自己",
                    _who)
                else "opp_leader" if "敵方" in _who else "")
        _draw_found.append((m.start(), _act(
            "draw_until", 9,
            **({"target": _tgt} if _tgt else {}))))
        _draw_spans.append(m.span())
    # 線A33：「將手牌補至/抽至N張」「抽至手牌有N張」原無
    # 解析（needs_llm 且動作遺失）；語意即 draw_until。
    for m in re.finditer(
            r"(雙方(?:玩家)?|自己(?:和|與|及)敵方"
            r"|敵方(?:和|與|及)自己|(?:使|讓)?敵方|自己)?"
            r"各?(?:將(?:自己的|敵方的|其)?手牌(?:補至|抽至)"
            r"|抽至(?:自己的|敵方的|其)?手牌有)" + _NUM + r"張",
            seg):
        if any(a <= m.start() < b for a, b in _draw_spans):
            continue
        _who = m.group(1) or ""
        _tgt = ("both_players" if re.search(
                    r"雙方|和敵方|與敵方|及敵方|敵方(?:和|與|及)自己",
                    _who)
                else "opp_leader" if ("敵方" in _who or re.search(
                    r"(?:將敵方的|抽至敵方的)手牌", m.group(0)))
                else "")
        _draw_found.append((m.start(), _act(
            "draw_until", _n(m.group(2)),
            **({"target": _tgt} if _tgt else {}))))
        _draw_spans.append(m.span())
    # 線A33：「補滿手牌/手牌補滿/抽到手牌上限」原無解析。
    for m in re.finditer(
            r"(雙方(?:玩家)?|自己(?:和|與|及)敵方"
            r"|敵方(?:和|與|及)自己|(?:使|讓)?敵方|自己)?"
            r"各?(?:補滿手牌|手牌補滿|抽到手牌上限)", seg):
        if any(a <= m.start() < b for a, b in _draw_spans):
            continue
        _who = m.group(1) or ""
        _tgt = ("both_players" if re.search(
                    r"雙方|和敵方|與敵方|及敵方|敵方(?:和|與|及)自己",
                    _who)
                else "opp_leader" if "敵方" in _who else "")
        _draw_found.append((m.start(), _act(
            "draw_until", 9,
            **({"target": _tgt} if _tgt else {}))))
        _draw_spans.append(m.span())
    # 線A30：語序「抽牌N張/抽取卡片N張/抽卡N張」原無解析
    for m in re.finditer(
            r"(雙方(?:玩家)?|自己(?:和|與|及)敵方"
            r"|敵方(?:和|與|及)自己|(?:使|讓)?敵方|自己)?"
            r"各?(?:抽牌|抽取卡片|抽卡)" + _NUM + r"張", seg):
        if any(a <= m.start() < b for a, b in _draw_spans):
            continue
        _who = m.group(1) or ""
        _tgt = ("both_players" if re.search(
                    r"雙方|和敵方|與敵方|及敵方|敵方(?:和|與|及)自己",
                    _who)
                else "opp_leader" if "敵方" in _who else "")
        _draw_found.append((m.start(), _act(
            "draw", _n(m.group(2)),
            **({"target": _tgt} if _tgt else {}))))
        _draw_spans.append(m.span())
    for m in re.finditer(
            r"(敵方|自己)?(?:使敵方)?(抽出|抽取|抽)"
            + _NUM + r"張([^。；;，,]{0,24})", seg):
        if any(a <= m.start() < b for a, b in _draw_spans):
            continue  # 已由雙方/draw_until 句式承載
        _who, _verb, _num, _tail = m.groups()
        _qual = re.match(
            # 線A35：具名原雙計；同名/進化/倒數交 tutor 段。
            r"(?:不同名稱的|同名|與[^，。；;]{0,8}同名"
            r"|費用(?:為)?\d+|費用(?:最高|最低)"
            r"|具有|擁有|攻擊力|生命值|已進化|未進化|進化"
            r"|倒數|「|" + _CLASS_PAT
            # 線A30：特徵卡（吸血鬼卡等）原丟特徵只剩一般抽
            + r"|從者|法術|護符|[^卡片牌，。；;]{1,8}卡)",
            _tail or "")
        if _qual:
            continue  # 檢索形，tutor 段處理（counts_as_draw）
        if _verb == "抽出":
            continue  # 抽出=tutor counts_as_draw（下方）
        # 線A30：從敵方牌組抽原靜默歸自己牌組抽；來源無欄位
        # 承載，明示 needs_llm（動作 partial，比照 tutor A29）
        if re.search(r"從(?:敵方|對手)(?:的)?牌(?:組|堆)中?$",
                     seg[max(0, m.start() - 12):m.start()]):
            needs_llm = True
        _tgt = "opp_leader" if (
            _who == "敵方" or "使敵方" in m.group(0)) else ""
        _draw_found.append((m.start(), _act(
            "draw", _n(_num),
            **({"target": _tgt} if _tgt else {}))))
    acts.extend(a for _, a in sorted(_draw_found))

    # --- 分配傷害（線C13：原無句式，「對敵方全體從者分配
    # 5點」誤解析為全體各5點 dmg_all_opp；總量分配須用
    # distribute_damage，與覆寫卡一致）。解析後遮罩該段，
    # 避免下方全體傷害句式重複命中。---
    _dist_pats = [
        (r"(?:對|給予)敵(?:方)?(?:全部|全體)(?:的)?從者(?:與|和|及)(?:敵方(?:的)?)?主戰者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_opp_followers_and_leader"),
        # 線D19：分配N點給敵方全體與主戰者（原只給從者）
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給敵(?:方)?(?:全部|全體)(?:的)?從者(?:與|和|及)(?:敵方(?:的)?)?主戰者",
         "all_opp_followers_and_leader"),
        (r"(?:對|給予)敵(?:方)?(?:全部|全體)(?:的)?從者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_opp_followers"),
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給敵(?:方)?(?:全部|全體)(?:的)?從者",
         "all_opp_followers"),
        # 線G27：與主戰者（承前敵方）簡寫同上兩式。
        # 線C26：主戰者在前/從者全體語序原無解析，
        # 「對敵方從者全體分配」更誤作全體各N點。
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給(?:敵方(?:的)?)?主戰者(?:與|和|及)敵(?:方)?(?:全部|全體)(?:的)?從者",
         "all_opp_followers_and_leader"),
        (r"(?:對|給予)敵(?:方)?從者全體(?:與|和|及)(?:敵方(?:的)?)?主戰者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_opp_followers_and_leader"),
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給敵(?:方)?(?:從者全體|全部從者)",
         "all_opp_followers"),
        (r"(?:對|給予)敵(?:方)?(?:從者全體|全部從者)分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_opp_followers"),
        # 線C32：將N點傷害分配給…語序原無解析
        (r"將(?:總計|合計)?" + _NUM + r"點傷害分配給(?:敵方(?:的)?)?主戰者(?:與|和|及)敵(?:方)?(?:全部|全體)?(?:的)?從者(?:全體|全部)?",
         "all_opp_followers_and_leader"),
        (r"將(?:總計|合計)?" + _NUM + r"點傷害分配給敵(?:方)?(?:全部|全體)(?:的)?從者(?:與|和|及)(?:敵方(?:的)?)?主戰者",
         "all_opp_followers_and_leader"),
        (r"將(?:總計|合計)?" + _NUM + r"點傷害分配給敵(?:方)?(?:從者全體|全部從者|(?:全部|全體)(?:的)?從者)",
         "all_opp_followers"),
        # 線C32：分配N點給敵方從者（無全體字樣）原無解析
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給敵(?:方)?從者(?!全體|全部)",
         "all_opp_followers"),
        # 線AH254：自方/雙方分配（sim 已承載，雙方序[近似]
        # 先敵後己）；原標 needs_llm 靜默丟失。
        (r"(?:分配(?:總計|合計)?|將(?:總計|合計)?)" + _NUM + r"點傷害分配給雙方(?:全部|全體)?(?:的)?從者(?:全體|全部)?(?:與|和|及)雙方(?:的)?主戰者",
         "all_followers_and_leaders"),
        (r"(?:對|給予)雙方(?:全部|全體)(?:的)?從者(?:與|和|及)雙方(?:的)?主戰者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_followers_and_leaders"),
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給雙方(?:全部|全體)?(?:的)?從者(?:全體|全部)?",
         "all_followers"),
        (r"將(?:總計|合計)?" + _NUM + r"點傷害分配給雙方(?:全部|全體)?(?:的)?從者(?:全體|全部)?",
         "all_followers"),
        (r"(?:對|給予)雙方(?:全部|全體)(?:的)?從者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_followers"),
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給(?:自己的|我方|自己)(?:全部|全體)?(?:的)?從者(?:全體|全部)?(?:與|和|及)(?:自己的|我方)?主戰者",
         "all_my_followers_and_leader"),
        (r"(?:對|給予)(?:自己的|我方)(?:全部|全體)(?:的)?從者(?:與|和|及)(?:自己的|我方)?主戰者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_my_followers_and_leader"),
        (r"分配(?:總計|合計)?" + _NUM + r"點傷害給(?:自己的|我方|自己)(?:全部|全體)?(?:的)?從者(?:全體|全部)?",
         "all_my_followers"),
        (r"將(?:總計|合計)?" + _NUM + r"點傷害分配給(?:自己的|我方|自己)(?:全部|全體)?(?:的)?從者(?:全體|全部)?",
         "all_my_followers"),
        (r"(?:對|給予)(?:自己的|我方)(?:全部|全體)(?:的)?從者分配(?:總計|合計)?" + _NUM + r"點(?:傷害)?",
         "all_my_followers"),
    ]
    for _pat, _tgt in _dist_pats:
        if m := re.search(_pat, seg):
            acts.append(_act("distribute_damage", _n(m.group(1)),
                             target=_tgt))
            seg = seg[:m.start()] + "。" + seg[m.end():]
            break
    else:
        if re.search(r"(?:分配(?:總計|合計)?" + _NUM
                     + r"點傷害給(?:自己的|我方|雙方)(?:(?:全部|全體)(?:的)?從者|從者(?:全體|全部))"
                     r"|將(?:總計|合計)?" + _NUM
                     + r"點傷害分配給(?:自己的|我方|雙方)(?:(?:全部|全體)(?:的)?從者|從者(?:全體|全部))"
                     r"|(?:對|給予)(?:自己的|我方|雙方)?(?:全部|全體)(?:的)?從者分配"
                     + _NUM + r"點)", seg):
            # 線G27/AH254：未解析之自方/雙方分配變體（雙方序[近似]），
            # 原誤作全體各N點或靜默丟失；標 needs_llm 並遮罩，
            # 不臆測分配順序。
            needs_llm = True
            seg = re.sub(r"[^。；;]*分配[^。；;]*", "。", seg, count=1)
        if m := re.search(
                r"(?:對|給予)敵(?:方)?(?:全部|全體)(?:的)?從者分配"
                r"(?:等同於|等於)([^。；;，,]+?)的?(?:總)?傷害", seg) or re.search(
                # 線C26：分配等同於…的傷害給敵方全體原無解析
                r"分配(?:等同於|等於)([^。；;，,]+?)的?(?:總)?傷害"
                r"給敵(?:方)?(?:全部|全體)(?:的)?從者", seg):
            _src = _value_source_of(m.group(1))
            if _src:
                acts.append(_act("distribute_damage", 1,
                                 target="all_opp_followers",
                                 value_source=_src))
                seg = seg[:m.start()] + "。" + seg[m.end():]
            else:
                needs_llm = True

    # --- 傷害：全體/隨機/指定/主戰者/自傷/雙方 ---
    # 線C32：「造成N點傷害給X」語序原整段無解析且不標
    # needs_llm；正規化為「給予XN點傷害」供下方句式承接。
    seg = re.sub(r"造成" + _NUM + r"點傷害給([^。；;，,]+)",
                 lambda m: "給予" + m.group(2) + m.group(1) + "點傷害",
                 seg)
    dmg_done = any(a["action_type"] in ("dmg_follower", "dmg_face")
                   and a.get("value_source") for a in acts)
    if not dmg_done:
        # 線D19：自己的其他（全體）從者原誤作雙方其他；
        # 我方全體原誤作雙方全體。先於泛全體句式。
        # 線C23：elif 鏈使並列全體（敵方全體…，自己的全體…）
        # 只剩一邊；改各目標獨立判定（lookbehind 防重疊誤歸）。
        # 從者全體/全部X 語序原漏解析（我方從者全體、全部
        # 敵方/自己的/從者皆無動作）。
        for m in re.finditer(r"(?:自己的其他(?:全體)?" + _CF + r"從者|其他自己的" + _CF + r"從者|自己的" + _CF + r"其他從者)[^。；;]*?"
                          + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="all_other_my_followers",
                             **_filter_cost_kwargs(m.group(0))))
        for m in re.finditer(r"(?:雙方其他從者全體|(?<!自己的)(?<!我方)(?<!敵方)其他所有" + _CF + r"從者|(?<!自己的)(?<!我方)(?<!敵方)其他全體" + _CF + r"從者|(?<!自己的)(?<!我方)(?<!敵方)所有其他" + _CF + r"從者)[^。；;]*?"
                          + _NUM + r"點傷害", seg):
            # Step72：其他全體排除自身（原誤含自身）
            # 線G27：敵方其他全體原誤入此列傷及自己全體，
            # 改歸敵方全體（自身不在敵方，「其他」不另排除）。
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="all_other_followers",
                             **_filter_cost_kwargs(m.group(0)),
                             **_filter_stat_kwargs(m.group(0))))
        for m in re.finditer(r"(?:(?<!敵方)(?<!自己的)(?<!其他)(?<!我方)所有" + _CF + r"從者|(?<!敵方)(?<!自己的)(?<!其他)(?<!我方)全體" + _CF + r"從者|(?<!敵方)(?<!自己的)(?<!其他)(?<!我方)(?<!敵方戰場上)(?<!自己戰場上)(?<!我方戰場上)(?<!敵方場上)(?<!自己場上)(?<!我方場上)全部" + _CF + r"從者|雙方全體" + _CF + r"從者|雙方(?:的)?從者(?:全體|全部))[^。；;]*?"
                          + _NUM + r"點傷害", seg):
            # 線G27：過濾詞在全體前（費用3以下的全體）原遺失，
            # 往前取 ctx；同段重複全體傷害原只剩第一筆。
            _ctx = seg[max(0, m.start() - 16):m.end()]
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="all_followers",
                             **_filter_cost_kwargs(_ctx),
                             **_filter_stat_kwargs(_ctx),
                             **_dmg_kw_kwargs(_ctx)))
        for m in re.finditer(r"(?:自己的全體" + _CF + r"從者|我方全體" + _CF + r"從者|所有自己的" + _CF + r"從者|所有我方" + _CF + r"從者|自己的" + _CF + r"從者全體|我方" + _CF + r"從者全體|全部自己的" + _CF + r"從者|全部我方" + _CF + r"從者|自己的全部" + _CF + r"從者|我方全部" + _CF + r"從者|(?:自己|我方)(?:戰場上|場上)全部" + _CF + r"從者)[^。；;]*?"
                            + _NUM + r"點傷害", seg):
            _ctx = seg[max(0, m.start() - 16):m.end()]
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="all_my_followers",
                             **_filter_cost_kwargs(_ctx),
                             **_filter_stat_kwargs(_ctx),
                             **_dmg_kw_kwargs(_ctx)))
        _opp_all_found = False
        for pat in (r"(?:敵方其他全體" + _CF + r"從者|其他敵方全體" + _CF + r"從者|敵方全體" + _CF + r"從者|所有" + _CF + r"敵方從者|敵方所有" + _CF + r"從者|敵方" + _CF + r"從者全體|全部敵方" + _CF + r"從者|敵方全部" + _CF + r"從者|敵方(?:戰場上|場上)全部" + _CF + r"從者)"
                    r"[^。；;]*?" + _NUM + r"點傷害",
                    r"(?:給予|對|造成)[^。；;]*?(?:敵方全體|全體敵方)(?!(?:具有|擁有)【|已進化|未進化)"
                    r"[^。；;]*?" + _NUM + r"點傷害"):
            for m in re.finditer(pat, seg):
                # Step72：過濾詞可能在 match 前（給予攻擊力3
                # 以下的敵方全體…），往前取 16 字一併解析
                # 線G27：同段重複敵全體原只剩第一筆；關鍵字
                # 過濾（具有【守護】的敵方全體）原遺失。
                _ctx = seg[max(0, m.start() - 16):m.end()]
                acts.append(_act("dmg_all_opp", _n(m.group(1)),
                                 target="all_opp_followers",
                                 **_filter_cost_kwargs(_ctx),
                                 **_filter_stat_kwargs(_ctx),
                                 **_dmg_kw_kwargs(_ctx)))
                _opp_all_found = True
            if _opp_all_found:
                break
        # 線G35：裸「從者全體」傷害原無解析/誤作指定
        # （給予費用3以下的從者全體2點原只傷指定1個）
        for m in re.finditer(r"(?:給予|對)" + _CF + r"從者全體"
                             r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="all_followers",
                             **_filter_cost_kwargs(m.group(0))))
        # 線C26：關鍵字在全體後（自己的全體具有【守護】的
        # 從者）原整段無解析；上方全體句式皆要求全體後接從者。
        for _side_pat, _tgt, _atype in (
                (r"敵方全體", "all_opp_followers", "dmg_all_opp"),
                (r"(?:自己的|我方)全體", "all_my_followers",
                 "dmg_follower"),
                (r"其他全體", "all_other_followers", "dmg_follower"),
                (r"(?<!敵方)(?<!自己的)(?<!我方)(?<!其他)全體",
                 "all_followers", "dmg_follower")):
            for m in re.finditer(
                    _side_pat + r"(?:具有|擁有)【?(" + _KW_ALT
                    + r")】?的從者[^。；;]*?" + _NUM + r"點傷害", seg):
                acts.append(_act(_atype, _n(m.group(2)), target=_tgt,
                                 filter_keyword=_KEYWORD_ZH[m.group(1)]))
        # 線E31：全部具有【X】的敵方從者/敵方具有【X】的
        # 從者全體原無解析或誤作指定單體（needs_llm=False）
        for m in re.finditer(
                r"(?:全部|所有)(?:具有|擁有)【?(" + _KW_ALT
                + r")】?的(敵方|自己的|我方)?從者[^。；;]*?"
                + _NUM + r"點傷害"
                r"|(敵方|自己的|我方)(?:具有|擁有)【?(" + _KW_ALT
                + r")】?的從者(?:全體|全部)[^。；;]*?"
                + _NUM + r"點傷害"
                r"|(敵方|自己的|我方)【?(" + _KW_ALT
                + r")】?從者(?:全體|全部)[^。；;]*?"
                + _NUM + r"點傷害", seg):
            _kw = m.group(1) or m.group(5) or m.group(8)
            _side = m.group(2) or m.group(4) or m.group(7)
            _val = m.group(3) or m.group(6) or m.group(9)
            acts.append(_act(
                "dmg_all_opp" if _side == "敵方" else "dmg_follower",
                _n(_val),
                target=("all_opp_followers" if _side == "敵方"
                        else "all_my_followers"
                        if _side in ("自己的", "我方")
                        else "all_followers"),
                filter_keyword=_KEYWORD_ZH[_kw]))
        # 線C32：每個/每1個X從者原無解析或誤作指定單體，
        # 語意為該方全體各受傷害。
        for m in re.finditer(
                r"每(?:個|1個|一個)(其他)?(敵方|自己的|我方)?從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            _other, _side = m.group(1), m.group(2)
            if _side == "敵方":
                acts.append(_act("dmg_all_opp", _n(m.group(3)),
                                 target="all_opp_followers"))
            elif _side in ("自己的", "我方"):
                acts.append(_act(
                    "dmg_follower", _n(m.group(3)),
                    target=("all_other_my_followers" if _other
                            else "all_my_followers")))
            else:
                acts.append(_act(
                    "dmg_follower", _n(m.group(3)),
                    target=("all_other_followers" if _other
                            else "all_followers")))
        # 隨機傷害（可多目標：隨機2個…各2點）
        for m in re.finditer(r"隨機" + _NUM + r"個" + _MF
                             + r"(敵方|自己的|我方)?" + _MF + r"從者"
                             r"[^。；;]*?" + _NUM + r"點傷害", seg):
            side = m.group(2)
            # Step34A：無陣營=任一從者（原誤作敵方且下方重複加一筆）
            tgt = ("random_my_follower" if side in ("自己的", "我方")
                   else "random_opp_follower" if side == "敵方"
                   else "random_follower")
            acts.append(_act("dmg_follower", _n(m.group(3)), target=tgt,
                             target_count=_n(m.group(1)),
                             **_filter_cost_kwargs(m.group(0)),
                             **_dmg_kw_kwargs(m.group(0))))
        # 線C26：隨機的1個原誤作指定、隨機對1個原無解析
        for _rp in (r"隨機的", r"隨機對"):
            for m in re.finditer(_rp + _NUM + r"個" + _CF
                                 + r"(敵方|自己的|我方)?" + _CF
                                 + r"從者[^。；;]*?" + _NUM + r"點傷害",
                                 seg):
                tgt = ("random_my_follower"
                       if m.group(2) in ("自己的", "我方")
                       else "random_opp_follower" if m.group(2) == "敵方"
                       else "random_follower")
                acts.append(_act("dmg_follower", _n(m.group(3)),
                                 target=tgt,
                                 target_count=_n(m.group(1)),
                                 **_filter_cost_kwargs(m.group(0))))
        if m := re.search(r"隨機的" + _CF + r"(敵方|自己的)?" + _CF
                          + r"從者[^。；;]*?" + _NUM + r"點傷害", seg):
            tgt = ("random_my_follower" if m.group(1) == "自己的"
                   else "random_opp_follower" if m.group(1) == "敵方"
                   else "random_follower")
            acts.append(_act("dmg_follower", _n(m.group(2)), target=tgt,
                             **_filter_cost_kwargs(m.group(0))))
        if m := re.search(r"給予攻擊者" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)), target="attacker"))
        # 線C13：自傷句式（原無解析，靜默丟失）
        # 線D19：這張卡/此卡/造成語序/使此從者受到/與敵全體並列
        if m := re.search(r"(?:給予|對)(?:自身|此從者|這張卡片?|此卡)(?:造成)?" + _NUM
                          + r"點傷害", seg) or re.search(
                r"(?:使)?(?:自身|此從者)受到" + _NUM + r"點傷害", seg) or re.search(
                r"(?:自身|此從者)(?:與|和|及)敵方全體從者" + _NUM
                + r"點傷害", seg) or re.search(
                r"敵方全體從者(?:與|和|及)(?:自身|此從者)" + _NUM
                + r"點傷害", seg) or re.search(
                # 線G27：自身與主戰者並列原只傷主戰者、自傷遺失
                r"(?:自身|此從者)(?:與|和|及)(?:敵方|自己的|我方|雙方)(?:的)?主戰者各?" + _NUM
                + r"點傷害", seg) or re.search(
                r"(?:敵方|自己的|我方|雙方)(?:的)?主戰者(?:與|和|及)(?:自身|此從者)各?" + _NUM
                + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="self"))
        # 指定傷害（排除隨機句式已處理者：指定句式不含「隨機」前綴）
        for m in re.finditer(
                r"(?:(?<!隨機)(?<!隨機給予)(?<!隨機對)(?<!隨機的)(?<!每)1個" + _CF + r"敵方" + _CF + r"從者"
                r"|指定1個" + _CF + r"敵方" + _CF + r"從者"
                r"|敵方1個" + _CF + r"從者|敵方的1個" + _CF + r"從者|一個" + _CF + r"敵方" + _CF + r"從者)"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="chosen_opp_follower",
                             **_filter_cost_kwargs(
                                 seg[max(0, m.start() - 16):m.end()]),
                             **_filter_stat_kwargs(
                                 seg[max(0, m.start() - 16):m.end()])))
        for m in re.finditer(
                r"(?:(?<!隨機)(?<!隨機給予)(?<!隨機對)(?<!隨機的)(?<!每)1個" + _CF + r"自己的" + _CF + r"從者"
                r"|指定1個" + _CF + r"自己的" + _CF + r"從者|自己的1個" + _CF + r"從者|1個" + _CF + r"我方" + _CF + r"從者|我方1個" + _CF + r"從者|一個" + _CF + r"(?:自己的|我方)" + _CF + r"從者)"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="chosen_my_follower",
                             **_filter_cost_kwargs(
                                 seg[max(0, m.start() - 16):m.end()]),
                             **_filter_stat_kwargs(
                                 seg[max(0, m.start() - 16):m.end()])))
        # Step72：任一從者指定傷害/給予其傷害（觸發來源）
        for m in re.finditer(r"(?:給予|對)(?:(?<!每)1個|指定1個)" + _CF + r"從者"
                             r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="chosen_any_follower",
                             **_filter_cost_kwargs(
                                 seg[max(0, m.start() - 16):m.end()]),
                             **_filter_stat_kwargs(
                                 seg[max(0, m.start() - 16):m.end()])))
        # 線C26：其他指定/隨機傷害原全無解析（sim 已有
        # chosen_other_*/random_other_* target）。敵方其他
        # 自身不在敵方，即一般指定敵方。
        for m in re.finditer(
                r"(?<!隨機)(?:給予|對)(?:其他1個|1個其他)(自己的|我方|敵方)?"
                r"從者[^。；;]*?" + _NUM + r"點傷害"
                r"|(?:給予|對)(自己的|我方)其他1個從者"
                r"[^。；;]*?" + _NUM + r"點傷害"
                r"|(?:給予|對)1個其他的(敵方|自己的|我方)從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            _side = m.group(1) or m.group(3) or m.group(5)
            _val = m.group(2) or m.group(4) or m.group(6)
            acts.append(_act(
                "dmg_follower", _n(_val),
                target=("chosen_opp_follower" if _side == "敵方"
                        else "chosen_other_my_follower"
                        if _side in ("自己的", "我方")
                        else "chosen_other_any_follower")))
        for m in re.finditer(
                r"隨機(?:給予|對)?(?:其他1個|1個其他)(自己的|我方)?"
                r"從者[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act(
                "dmg_follower", _n(m.group(2)),
                target=("random_other_my_follower"
                        if m.group(1) in ("自己的", "我方")
                        else "random_other_any_follower")))
        # 線C29：隨機其他多目標原無解析（隨機其他2個/隨機
        # 2個其他）；敵方其他即一般隨機敵方。
        for m in re.finditer(
                r"隨機(?:給予|對)?(?:其他" + _NUM + r"個|"
                + _NUM + r"個其他)(自己的|我方|敵方)?從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            _cnt = _n(m.group(1) or m.group(2))
            if _cnt >= 2:
                acts.append(_act(
                    "dmg_follower", _n(m.group(4)),
                    target=("random_opp_follower"
                            if m.group(3) == "敵方"
                            else "random_other_my_follower"
                            if m.group(3) in ("自己的", "我方")
                            else "random_other_any_follower"),
                    target_count=_cnt))
        # 線C29：進化狀態/職業/特徵限定指定傷害原無解析
        # （吸血鬼還誤作授予自身【吸血】，下方守衛同步）；
        # sim eligible 已支援 filter_evolved/class_id/trait。
        for m in re.finditer(
                r"(?:給予|對)(?:1個|指定1個)(已進化|未進化)的?"
                r"(敵方|自己的|我方)?從者[^。；;]*?" + _NUM
                + r"點傷害"
                r"|(?:給予|對)(?:1個|指定1個)(敵方|自己的|我方)"
                r"(已進化|未進化)從者[^。；;]*?" + _NUM
                + r"點傷害", seg):
            _ev = m.group(1) or m.group(5)
            _side = m.group(2) or m.group(4)
            # 線C32：隨機給予1個已進化…原誤歸指定
            _rand = seg[max(0, m.start() - 2):m.start()] == "隨機"
            acts.append(_act(
                "dmg_follower", _n(m.group(3) or m.group(6)),
                target=(("random_opp_follower" if _side == "敵方"
                         else "random_my_follower"
                         if _side in ("自己的", "我方")
                         else "random_follower") if _rand else
                        ("chosen_opp_follower" if _side == "敵方"
                         else "chosen_my_follower"
                         if _side in ("自己的", "我方")
                         else "chosen_any_follower")),
                filter_evolved=1 if _ev == "已進化" else 0))
        for m in re.finditer(
                r"(?:給予|對)(?:1個|指定1個)(敵方|自己的|我方)?"
                r"(精靈|皇家|巫師|龍族|夜魔|夢魘|主教|超越者|中立)"
                r"從者[^。；;]*?" + _NUM + r"點傷害", seg):
            _rand = seg[max(0, m.start() - 2):m.start()] == "隨機"
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=(("random_opp_follower" if m.group(1) == "敵方"
                         else "random_my_follower"
                         if m.group(1) in ("自己的", "我方")
                         else "random_follower") if _rand else
                        ("chosen_opp_follower" if m.group(1) == "敵方"
                         else "chosen_my_follower"
                         if m.group(1) in ("自己的", "我方")
                         else "chosen_any_follower")),
                filter_class_id=_CLASS_ZH[m.group(2)]))
        for m in re.finditer(
                r"(?:給予|對)(?:1個|指定1個)(敵方|自己的|我方)?"
                r"(吸血鬼|士兵|創造物|巨像|死者)從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            _rand = seg[max(0, m.start() - 2):m.start()] == "隨機"
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=(("random_opp_follower" if m.group(1) == "敵方"
                         else "random_my_follower"
                         if m.group(1) in ("自己的", "我方")
                         else "random_follower") if _rand else
                        ("chosen_opp_follower" if m.group(1) == "敵方"
                         else "chosen_my_follower"
                         if m.group(1) in ("自己的", "我方")
                         else "chosen_any_follower")),
                filter_trait=m.group(2)))
        # 線C29：戰場上指定傷害原無解析
        for m in re.finditer(
                r"(?:給予|對)(敵方|自己|我方)?戰場上的?1個從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act(
                "dmg_follower", _n(m.group(2)),
                target=("chosen_opp_follower" if m.group(1) == "敵方"
                        else "chosen_my_follower"
                        if m.group(1) in ("自己", "我方")
                        else "chosen_any_follower")))
        # 線C32：任一/任意/任1個指定傷害原無解析
        for m in re.finditer(
                r"(?:給予|對)(?:任一|任意|任1個)(敵方|自己的|我方)?從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act(
                "dmg_follower", _n(m.group(2)),
                target=("chosen_opp_follower" if m.group(1) == "敵方"
                        else "chosen_my_follower"
                        if m.group(1) in ("自己的", "我方")
                        else "chosen_any_follower")))
        # 線C32：張單位指定/隨機傷害原無解析（官方張單位
        # 同破壞線G29）
        for m in re.finditer(
                r"隨機(?:給予|對)?" + _NUM + r"張" + _CF
                + r"(敵方|自己的|我方)?(?:戰場上的?)?" + _CF
                + r"從者卡?各?"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=("random_opp_follower" if m.group(2) == "敵方"
                        else "random_my_follower"
                        if m.group(2) in ("自己的", "我方")
                        else "random_follower"),
                target_count=_n(m.group(1)),
                **_filter_cost_kwargs(m.group(0))))
        for m in re.finditer(
                r"(?<!隨機)(?:給予|對)" + _NUM + r"張" + _CF
                + r"(敵方|自己的|我方)?" + _CF + r"從者各?"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            _cnt = _n(m.group(1))
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=("chosen_opp_follower" if m.group(2) == "敵方"
                        else "chosen_my_follower"
                        if m.group(2) in ("自己的", "我方")
                        else "chosen_any_follower"),
                **({"target_count": _cnt} if _cnt >= 2 else {}),
                **_filter_cost_kwargs(m.group(0))))
        # 線C32：關鍵字限定無數量（敵方具有【守護】的從者）
        # 原無解析；全體形由上方全體句式承接不重複。
        for m in re.finditer(
                r"(?:給予|對)(敵方|自己的|我方|自己)?"
                r"(?:具有|擁有)【?(" + _KW_ALT + r")】?的從者"
                r"(?!全體|全部)[^。；;]*?" + _NUM + r"點傷害", seg):
            _rand = seg[max(0, m.start() - 2):m.start()] == "隨機"
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=(("random_opp_follower" if m.group(1) == "敵方"
                         else "random_my_follower"
                         if m.group(1) in ("自己的", "我方", "自己")
                         else "random_follower") if _rand else
                        ("chosen_opp_follower" if m.group(1) == "敵方"
                         else "chosen_my_follower"
                         if m.group(1) in ("自己的", "我方", "自己")
                         else "chosen_any_follower")),
                filter_keyword=_KEYWORD_ZH[m.group(2)]))
        # 線C29：進化狀態全體傷害原無解析或過濾遺失
        for m in re.finditer(
                r"(敵方|自己的|我方)?(已進化|未進化)從者全體"
                r"[^。；;]*?" + _NUM + r"點傷害"
                r"|(敵方全體|自己的全體|我方全體|全體)"
                r"(已進化|未進化)的?從者[^。；;]*?" + _NUM
                + r"點傷害", seg):
            _side = m.group(1) or m.group(4)
            _ev = m.group(2) or m.group(5)
            _opp = _side in ("敵方", "敵方全體")
            acts.append(_act(
                "dmg_all_opp" if _opp else "dmg_follower",
                _n(m.group(3) or m.group(6)),
                target=("all_opp_followers" if _opp
                        else "all_my_followers"
                        if _side in ("自己的", "我方",
                                      "自己的全體", "我方全體")
                        else "all_followers"),
                filter_evolved=1 if _ev == "已進化" else 0))
        # 線C23：關鍵字過濾指定傷害（1個具有【守護】的敵方
        # 從者/敵方守護從者）原無解析，關鍵字還誤作授予自身
        # （下方 gain_keyword 守衛同步）。sim eligible 支援
        # filter_keyword（線E22 破壞同例）。
        _kw_alt_d = "(?:" + "|".join(_KEYWORD_ZH) + ")"
        for m in re.finditer(
                r"(?:(?<!隨機)(?<!隨機給予)(?<!隨機對)1個|指定1個)(?:具有|擁有)?【?("
                + _kw_alt_d + r")】?的?(敵方|自己的|我方)?從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            _side = m.group(2)
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=("chosen_opp_follower" if _side == "敵方"
                        else "chosen_my_follower"
                        if _side in ("自己的", "我方")
                        else "chosen_any_follower"),
                filter_keyword=_KEYWORD_ZH[m.group(1)]))
        for m in re.finditer(
                r"(?:(?<!隨機)(?<!隨機給予)(?<!隨機對)1個|指定1個)(敵方|自己的|我方)【?("
                + _kw_alt_d + r")】?從者"
                r"[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=("chosen_opp_follower" if m.group(1) == "敵方"
                        else "chosen_my_follower"),
                filter_keyword=_KEYWORD_ZH[m.group(2)]))
        # 線JP255：指定N張敵方戰場上的從者卡。給予其M點
        for m in ([] if any(a["action_type"] == "dmg_follower"
                            and str(a.get("target", "")).startswith("chosen")
                            for a in acts) else re.finditer(
                r"指定" + _NUM + r"[張個](敵方|自己的|我方)戰場上的從者卡?[。；;，,]?(?:給予其|對其造成)(?:各)?" + _NUM + r"點傷害", seg)):
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=("chosen_opp_follower" if m.group(2) == "敵方"
                        else "chosen_my_follower"),
                target_count=_n(m.group(1))))
        if m := re.search(r"(?:給予其|對其造成)" + _NUM + r"點傷害", seg):
            if not any(a["action_type"] == "dmg_follower"
                       and str(a.get("target", "")).startswith(
                           ("attacker", "chosen")) for a in acts):
                acts.append(_act("dmg_follower", _n(m.group(1)),
                                 target="attacker"))
        if m := re.search(r"隨機(?:給予|對)(敵方|自己的)從者"
                          + _NUM + r"點傷害", seg):
            # Step72：隨機給予無個數=隨機1個
            if not any(a["action_type"] == "dmg_follower"
                       and str(a.get("target", "")).startswith("random")
                       for a in acts):
                acts.append(_act(
                    "dmg_follower", _n(m.group(2)),
                    target="random_my_follower" if m.group(1) == "自己的"
                    else "random_opp_follower"))
        # 線C29：隨機從者或主戰者無 sim target 承載，
        # 原靜默只傷主戰者；標 needs_llm 不臆測。
        if re.search(r"隨機[^。；;]*?(?:從者或(?:敵方)?主戰者"
                     r"|主戰者或[^。；;]*?從者)[^。；;]*?點傷害",
                     seg):
            needs_llm = True
        # 線C32：無 sim 承載傷害句式原靜默遺失，標 needs_llm
        # 不臆測（護符/卡片/紋章無 HP、最高最低/攻擊中/
        # 本回合進場無 filter、裸陣營/裸從者單複不明、
        # 分配只給主戰者無 distribute target）。
        if re.search(r"(?:給予|對|造成)[^。；;，,]*?(?:護符|卡片|紋章)"
                     r"[^。；;，,]*?點傷害", seg) or re.search(
                r"(?:(?:攻擊力|體力|費用)(?:最高|最低)的|生命值(?:最高|最低)的(?!全部主戰者))"
                r"[^。；;，,]*?點傷害", seg) or re.search(
                r"(?:攻擊中|本回合進場|本回合登場)的?"
                r"[^。；;，,]*?點傷害", seg) or re.search(
                r"給予(?:敵方|自己|我方|雙方)" + _NUM + r"點傷害",
                seg) or re.search(
                r"給予(?:敵方|自己的|我方)?從者" + _NUM + r"點傷害",
                seg) or re.search(
                r"分配(?:總計|合計)?" + _NUM
                + r"點傷害給(?:敵方(?:的)?)?主戰者(?!與|和|及)",
                seg):
            needs_llm = True
        # 線JP255：生命值最低的全部主戰者（同血雙方皆受）
        if m := re.search(r"生命值最低的全部主戰者[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_face", _n(m.group(1)), target="lowest_hp_leaders"))
        # 線C23：自己與敵方/敵方與自己主戰者原只傷敵方或漏解析
        elif m := re.search(r"(?:雙方(?:的)?主戰者|自己(?:和|與|及)敵方主戰者|敵方(?:和|與|及)自己主戰者)[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_face", _n(m.group(1)), target="both_leaders"))
        else:
            for m in re.finditer(r"敵方主戰者[^。；;]*?" + _NUM + r"點傷害", seg):
                acts.append(_act("dmg_face", _n(m.group(1)), target="opp_leader"))
            for m in re.finditer(r"(?:自己的|我方)主戰者[^。；;，,]*?"
                              + _NUM + r"點傷害", seg):
                acts.append(_act("dmg_face", _n(m.group(1)), target="my_leader"))

    # 線JO255：由左數來的N張從者+X/+Y（俯視的眼神模式2）
    if m := re.search(r"使自己戰場上由左數來的" + _NUM
                      + r"張從者卡([+\-]\d+)/([+\-]\d+)", seg):
        acts.append(_act("buff_ally", int(m.group(2)),
                         int(m.group(3)),
                         target="leftmost_my_followers",
                         target_count=_n(m.group(1))))
    # --- 破壞/消滅：全體/隨機/指定/我方/自身/費用過濾 ---
    if m := re.search(r"(?:破壞|消滅)(?:其他所有" + _CF + r"從者|其他全體" + _CF + r"從者|所有其他" + _CF + r"從者)", seg):
        acts.append(_act("destroy_follower", target="all_other_followers",
                         **_filter_cost_kwargs(m.group(0)),
                         **_filter_stat_kwargs(m.group(0))))
    elif m := re.search(r"(?:破壞|消滅)(?:費用(?:為)?\d+(?:以下|以上)的?|(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)的?)"
                        r"(?:敵方全體|所有敵方|全體敵方)從者", seg):
        # Step72：過濾詞在陣營前（原未解析/過濾被丟）
        acts.append(_act("destroy_follower", target="all_opp_followers",
                         **_filter_cost_kwargs(m.group(0)),
                         **_filter_stat_kwargs(m.group(0))))
    elif m := re.search(r"(?:破壞|消滅)(?:敵方全體" + _CF + r"|所有" + _CF + r"敵方|全體" + _CF + r"敵方)從者", seg):
        acts.append(_act("destroy_follower", target="all_opp_followers",
                         **_filter_cost_kwargs(m.group(0)),
                         **_filter_stat_kwargs(m.group(0))))
    elif m := re.search(r"(?:破壞|消滅)(?:(?<!敵方)(?<!其他)所有" + _CF + r"從者|(?<!敵方)(?<!自己的)(?<!其他)全體" + _CF + r"從者)", seg):
        acts.append(_act("destroy_follower", target="all_followers",
                         **_filter_cost_kwargs(m.group(0)),
                         **_filter_stat_kwargs(m.group(0))))
    elif m := re.search(r"(?:破壞|消滅)(?:自己的全體" + _CF + r"|我方全體" + _CF + r")從者", seg):
        acts.append(_act("destroy_follower", target="all_my_followers",
                         **_filter_cost_kwargs(m.group(0)),
                         **_filter_stat_kwargs(m.group(0))))
    # 線JS2b：隨機破壞攻擊力最高/生命值最低敵從者（同值隨機，
    # sim highest_atk/lowest_hp target 承載）；原整段無解析遺失。
    if m := re.search(r"(?:隨機)?(?:破壞|消滅)" + _NUM
                      + r"[張個]敵方(?:戰場上的?)?(?:的)?"
                      r"(攻擊力最高|生命值最低)的從者卡?", seg):
        acts.append(_act(
            "destroy_follower",
            target=("highest_atk_opp_follower"
                    if m.group(2) == "攻擊力最高"
                    else "lowest_hp_opp_follower"),
            target_count=_n(m.group(1))))
    if m := re.search(
            r"隨機(?:破壞|消滅)(?:戰場上|場上)?其他" + _NUM
            + r"[張個](?:從者卡|從者)"
            r"|隨機(?:破壞|消滅)其他" + _NUM
            + r"[張個](?:從者卡|從者)", seg):
        # 線JS3：隨機破壞其他N張（10554110 進化隨機破壞
        # 戰場上其他6張從者卡）原無解析；張數走
        # target_count 非 value。與線JS2b 最高/最低區塊並存。
        acts.append(_act("destroy_follower",
                         target="random_other_any_follower",
                         target_count=_n(m.group(1)
                                         or m.group(2))))
    if m := re.search(r"隨機(?:破壞|消滅)" + _NUM + r"個" + _CF
                      + r"(敵方|自己的)?" + _CF + r"從者", seg):
        # Step72：隨機在動詞前（原誤作指定破壞）
        tgt = ("random_my_follower" if m.group(2) == "自己的"
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("destroy_follower", target=tgt,
                         target_count=_n(m.group(1)),
                         **_filter_cost_kwargs(m.group(0))))
    if m := re.search(r"(?:破壞|消滅)隨機" + _NUM + r"個" + _CF
                      + r"(敵方|自己的)?" + _CF + r"從者", seg):
        tgt = ("random_my_follower" if m.group(2) == "自己的"
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("destroy_follower", target=tgt,
                         target_count=_n(m.group(1)),
                         **_filter_cost_kwargs(m.group(0))))
    # 線E22：指定破壞關鍵字過濾（具有【守護】的敵方從者/
    # 敵方守護從者）原無解析整段丟失；sim eligible 與
    # legal mask 皆支援 filter_keyword（mask 本線泛化）。
    _kw_alt = "(?:" + "|".join(_KEYWORD_ZH) + ")"
    for m in re.finditer(
            r"(?:破壞|消滅)(?:1個|指定1個)(?:具有|擁有)?【?("
            + _kw_alt + r")】?的?(敵方|自己的)?從者", seg):
        if "隨機" in seg[max(0, m.start() - 2):m.start()]:
            continue
        _side = m.group(2)
        acts.append(_act(
            "destroy_opp_follower" if _side == "敵方"
            else "destroy_follower",
            target=("chosen_opp_follower" if _side == "敵方"
                    else "chosen_my_follower" if _side == "自己的"
                    else "chosen_any_follower"),
            filter_keyword=_KEYWORD_ZH[m.group(1)]))
    for m in re.finditer(
            r"(?:破壞|消滅)(?:1個|指定1個)(敵方|自己的)【?("
            + _kw_alt + r")】?從者", seg):
        if "隨機" in seg[max(0, m.start() - 2):m.start()]:
            continue
        _side = m.group(1)
        acts.append(_act(
            "destroy_opp_follower" if _side == "敵方"
            else "destroy_follower",
            target=("chosen_opp_follower" if _side == "敵方"
                    else "chosen_my_follower"),
            filter_keyword=_KEYWORD_ZH[m.group(2)]))
    # Step26B：指定破壞費用過濾（以下/以上/範圍/等於，敵我皆可；
    # sim mask 與 _resolve_targets 同步過濾，超費不可選）
    if not re.search(r"(?:破壞|消滅)隨機", seg):
        for m in re.finditer(r"(?:破壞|消滅)(?:1個|指定1個)" + _CF
                             + r"敵方" + _CF + r"從者", seg):
            if "隨機" in seg[max(0, m.start() - 2):m.start()]:
                continue  # Step72：隨機破壞已由 random 處理
            acts.append(_act("destroy_opp_follower",
                             target="chosen_opp_follower",
                             **_filter_cost_kwargs(m.group(0))))
        for m in re.finditer(r"(?:破壞|消滅)(?:1個|指定1個)" + _CF
                             + r"從者", seg):
            if "隨機" in seg[max(0, m.start() - 2):m.start()]:
                continue
            acts.append(_act("destroy_follower",
                             target="chosen_any_follower",
                             **_filter_cost_kwargs(m.group(0))))
    if m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)" + _CF
                      + r"自己的" + _CF + r"從者", seg):
        acts.append(_act("destroy_follower", target="chosen_my_follower",
                         **_filter_cost_kwargs(m.group(0))))
    if re.search(r"(?:破壞|消滅)(?:此從者|自身)(?!以外)", seg):
        acts.append(_act("destroy_follower", target="self"))
    # 線A16：指定/選擇後破壞、其他指定、雙方/全部過濾全體、
    # 多目標（自己/任意/護符）、從者與護符並列破壞
    # 線JT255：指定具名從者破壞（10632310 指定自己戰場上
    # 的『天晶的魔手』將其破壞）原整段遺失、只剩抽牌收益；
    # filter_name 限定 sim eligible 與 mask 約束。
    if m := re.search(
            r"(?:指定|選擇)" + _NUM
            + r"張(敵方|自己的|自己|我方)戰場上的「([^」]+)」"
            r"。將其(?:破壞|消滅)", seg):
        acts.append(_act(
            "destroy_follower",
            target=("chosen_opp_follower" if m.group(2) == "敵方"
                    else "chosen_my_follower"),
            target_count=_n(m.group(1)),
            filter_name=m.group(3).strip()))
    if m := re.search(r"(?:指定|選擇)1個(敵方|自己的)?(?:其他)?從者"
                      r"[^。；;]*?(?:將其|並將其|，將其)(?:破壞|消滅)",
                      seg):
        _t = ("chosen_opp_follower" if m.group(1) == "敵方"
              else "chosen_my_follower" if m.group(1) == "自己的"
              else "chosen_any_follower")
        if not any(a["action_type"].startswith("destroy")
                   and a.get("target") == _t for a in acts):
            acts.append(_act("destroy_follower", target=_t))
    if (m := re.search(r"(?:破壞|消滅)(?:其他1個|1個其他)(自己的)?從者"
                      r"|(?:破壞|消滅)1個其他的(敵方|自己的)從者", seg)) \
            and "隨機" not in seg[max(0, m.start() - 2):m.start()]:
        _side = m.group(1) or m.group(2)
        _t = ("chosen_other_my_follower" if _side == "自己的"
              else "chosen_other_any_follower")
        if not any(a["action_type"].startswith("destroy")
                   for a in acts):
            acts.append(_act("destroy_follower", target=_t))
    if re.search(r"(?:破壞|消滅)(?:雙方全體|敵我全體)從者", seg) \
            and not any(a["action_type"] == "destroy_follower"
                        for a in acts):
        acts.append(_act("destroy_follower", target="all_followers"))
    if (m := re.search(r"(?:破壞|消滅)(?:全部|所有)" + _CF + r"從者",
                      seg)) and not any(
            a["action_type"] == "destroy_follower" for a in acts):
        acts.append(_act("destroy_follower", target="all_followers",
                         **_filter_cost_kwargs(m.group(0)),
                         **_filter_stat_kwargs(m.group(0))))
    if (m := re.search(r"(?:破壞|消滅)" + _NUM
                       + r"個(自己的)?從者", seg)) \
            and _n(m.group(1)) >= 2 and not any(
            a["action_type"].startswith("destroy") for a in acts):
        acts.append(_act(
            "destroy_follower",
            target=("chosen_my_follower" if m.group(2)
                    else "chosen_any_follower"),
            target_count=_n(m.group(1))))
    if (m := re.search(r"與(?:1個)?(敵方|自己的)?護符", seg)) \
            and any(a["action_type"].startswith("destroy")
                    for a in acts) and not any(
            a["action_type"] == "destroy_amulet" for a in acts):
        _all = any(str(a.get("target", "")).startswith("all_")
                   for a in acts
                   if a["action_type"].startswith("destroy"))
        _inherit = next((a.get("target") for a in acts
                         if a["action_type"].startswith("destroy")
                         and str(a.get("target", "")).startswith(
                             "all_")), "all_followers")
        _t = (("all_opp_followers" if m.group(1) == "敵方"
               else "all_my_followers" if m.group(1) == "自己的"
               else _inherit) if _all else
              ("chosen_opp_follower" if m.group(1) == "敵方"
               else "chosen_my_follower" if m.group(1) == "自己的"
               else "chosen_any_follower"))
        acts.append(_act("destroy_amulet", target=_t))

    # 線D24：破壞二輪——陣營在數量前（破壞敵方1個從者）、
    # 從者/護符全體語序、我方/自己的全部、其他全部、
    # 指定N個將其破壞、隨機陣營前置。原全漏解析（同段有
    # 其他動作時靜默丟棄），護符全體更誤判指定單體。
    _SIDE = r"(敵方|自己的|自己|我方)"
    def _side_tgt(side, kind):
        if kind == "all":
            return ("all_opp_followers" if side == "敵方"
                    else "all_my_followers")
        if kind == "random":
            return ("random_opp_follower" if side == "敵方"
                    else "random_my_follower")
        return ("chosen_opp_follower" if side == "敵方"
                else "chosen_my_follower")
    def _has_destroy(atype=None):
        return any(a["action_type"].startswith("destroy")
                   and (atype is None
                        or a["action_type"] == atype)
                   for a in acts)
    # 其他全部/除此以外全部（不含自身）
    if re.search(r"(?:破壞|消滅)(?:其他(?:全部|所有|全體)"
                 r"|(?:除)?此從者以外的(?:全部|所有|全體))從者",
                 seg) and not _has_destroy("destroy_follower"):
        acts.append(_act("destroy_follower",
                         target="all_other_followers"))
    elif re.search(r"(?:破壞|消滅)(?:其他自己的|自己的其他"
                   r"|其他我方|我方其他)(?:全部|所有|全體)從者",
                   seg) and not _has_destroy("destroy_follower"):
        acts.append(_act("destroy_follower",
                         target="all_other_my_followers"))
    elif re.search(r"(?:破壞|消滅)其他(?:敵方)?(?:全部|所有|全體)"
                   r"(?:敵方)?從者", seg) \
            and not _has_destroy("destroy_follower"):
        acts.append(_act("destroy_follower",
                         target="all_opp_followers"))
    # 全體語序：敵方/我方/自己從者全體、全部自己的/我方從者、
    # 自己的/我方（的）全部從者、場上全部從者
    if (m := re.search(r"(?:破壞|消滅)" + _SIDE
                       + r"(?:的)?從者全體"
                       r"|(?:破壞|消滅)(?:全部|所有|全體)" + _SIDE
                       + r"(?:的)?從者"
                       r"|(?:破壞|消滅)" + _SIDE
                       + r"(?:的)?(?:全部|所有)從者", seg)) \
            and not _has_destroy("destroy_follower"):
        _sd = m.group(1) or m.group(2) or m.group(3)
        acts.append(_act("destroy_follower",
                         target=_side_tgt(_sd, "all"),
                         **_filter_cost_kwargs(m.group(0))))
    elif re.search(r"(?:破壞|消滅)(?:場上|戰場上)(?:的)?"
                   r"(?:全部|所有|全體)從者", seg) \
            and not _has_destroy("destroy_follower"):
        acts.append(_act("destroy_follower",
                         target="all_followers"))
    # 護符全體語序/我方全部護符（後段護符句式不認我方/全體
    # 後置，敵方護符全體原誤判指定單體，須先於後段承接）
    if (m := re.search(r"(?:破壞|消滅)" + _SIDE
                       + r"(?:的)?護符全體"
                       r"|(?:破壞|消滅)(?:全部|所有|全體)" + _SIDE
                       + r"(?:的)?護符"
                       r"|(?:破壞|消滅)" + _SIDE
                       + r"(?:的)?(?:全部|所有)護符", seg)) \
            and not _has_destroy("destroy_amulet"):
        _sd = m.group(1) or m.group(2) or m.group(3)
        acts.append(_act("destroy_amulet",
                         target=_side_tgt(_sd, "all")))
    elif re.search(r"(?:破壞|消滅)護符全體", seg) \
            and not _has_destroy("destroy_amulet"):
        acts.append(_act("destroy_amulet",
                         target="all_followers"))
    # 隨機陣營前置：隨機破壞敵方/自己的/我方N個從者/護符
    if (m := re.search(r"隨機(?:破壞|消滅)" + _SIDE + _NUM
                       + r"個(從者|護符)", seg)):
        _at = ("destroy_amulet" if m.group(3) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            acts.append(_act(_at,
                             target=_side_tgt(m.group(1),
                                              "random"),
                             target_count=_n(m.group(2))))
    # 陣營在數量前：破壞敵方/我方/自己的N個從者/護符
    # （隨機版已由上承接，隨機守衛防重複指定）
    if (m := re.search(r"(?:破壞|消滅)" + _SIDE + _NUM
                       + r"個(從者|護符)", seg)) \
            and "隨機" not in seg[max(0, m.start() - 2):m.start()]:
        _at = ("destroy_amulet" if m.group(3) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            acts.append(_act(_at,
                             target=_side_tgt(m.group(1),
                                              "chosen"),
                             target_count=_n(m.group(2))))
    # 1個我方從者/護符（我方單體原漏，自己的已由上方承接）
    if re.search(r"(?:破壞|消滅)(?:1個|指定1個)我方從者", seg) \
            and not _has_destroy("destroy_follower"):
        acts.append(_act("destroy_follower",
                         target="chosen_my_follower"))
    if re.search(r"(?:破壞|消滅)(?:1個|指定1個)我方護符", seg) \
            and not _has_destroy("destroy_amulet"):
        acts.append(_act("destroy_amulet",
                         target="chosen_my_follower"))
    # 指定/選擇N個（敵方/自己的/我方）從者/護符，將其破壞
    if (m := re.search(r"(?:指定|選擇)" + _NUM + r"個"
                       + r"(敵方|自己的|我方)?(從者|護符)"
                       r"[^。；;]*?(?:將其|並將其|，將其)"
                       r"(?:破壞|消滅)", seg)):
        _at = ("destroy_amulet" if m.group(3) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            _t = (_side_tgt(m.group(2), "chosen")
                  if m.group(2) else "chosen_any_follower")
            acts.append(_act(_at, target=_t,
                             target_count=_n(m.group(1))))
    # 1個其他敵方從者（其他相對自身，敵方全屬其他）
    if re.search(r"(?:破壞|消滅)1個其他敵方從者", seg) \
            and not _has_destroy():
        acts.append(_act("destroy_opp_follower",
                         target="chosen_opp_follower"))

    # 線D27：破壞三輪——全體語序補遺（我方全體護符/自己
    # 全體從者/敵方全體的從者/雙方全部護符/場上全部護符）、
    # 卡片指定（破壞1張敵方戰場上的卡片、1個敵方從者或
    # 護符原誤作只破壞從者）、數量前置隨機（破壞2個隨機
    # 敵方從者）、其他指定（自己的其他1個/其他2個）、
    # 將…破壞前置、無數量費用過濾單體（破壞費用為3的
    # 敵方從者）、並列第二目標（與1個敵方從者）。原全漏
    # 解析且不標 needs_llm，同段有其他動作時靜默丟棄。
    # sim destroy_follower chosen_*_card 已依實體分派護符。
    def _card_tgt(side):
        return ("chosen_opp_card" if side == "敵方"
                else "chosen_my_card" if side in ("自己的", "自己", "我方")
                else "chosen_any_card")
    # 從者或護符：前段 chosen_*_follower 為前綴誤判，換卡片指定
    if m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)" + _SIDE + r"?"
                      r"(?:從者或護符|護符或從者)", seg):
        _sd = m.group(1)
        acts[:] = [a for a in acts if not (
            a["action_type"].startswith("destroy")
            and a.get("target") in ("chosen_opp_follower",
                                    "chosen_my_follower",
                                    "chosen_any_follower"))]
        acts.append(_act("destroy_follower", target=_card_tgt(_sd)))
    elif m := re.search(r"(?:破壞|消滅)(?:指定)?1張" + _SIDE + r"?"
                        r"(?:戰場上|場上)?的?卡片", seg):
        if not _has_destroy():
            acts.append(_act("destroy_follower",
                             target=_card_tgt(m.group(1))))
    # 全體語序：SIDE+全體/全部/所有+(的)?從者/護符、
    # 雙方+(全體/全部/所有)?從者/護符(全體)?、場上全部護符
    if m := re.search(r"(?:破壞|消滅)" + _SIDE
                      + r"(?:的)?(?:全體|全部|所有)(?:的)?(從者|護符)",
                      seg):
        _at = ("destroy_amulet" if m.group(2) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            acts.append(_act(_at, target=_side_tgt(m.group(1), "all"),
                             **_filter_cost_kwargs(m.group(0)),
                             **_filter_stat_kwargs(m.group(0))))
    if m := re.search(r"(?:破壞|消滅)雙方(?:的)?"
                      r"(?:全體|全部|所有)?(從者|護符)(?:全體)?", seg):
        _at = ("destroy_amulet" if m.group(1) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            acts.append(_act(_at, target="all_followers"))
    if re.search(r"(?:破壞|消滅)(?:戰場上|場上)(?:的)?"
                 r"(?:全部|所有|全體)護符", seg) \
            and not _has_destroy("destroy_amulet"):
        acts.append(_act("destroy_amulet", target="all_followers"))
    # 敵方的其他全部從者（敵方全屬其他）
    if re.search(r"(?:破壞|消滅)敵方(?:的)?其他(?:全部|所有|全體)從者",
                 seg) and not _has_destroy("destroy_follower"):
        acts.append(_act("destroy_follower",
                         target="all_opp_followers"))
    # 數量前置隨機：破壞N個隨機(SIDE)?從者/護符
    if m := re.search(r"(?:破壞|消滅)" + _NUM + r"個隨機" + _SIDE
                      + r"?(從者|護符)", seg):
        _at = ("destroy_amulet" if m.group(3) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            _t = (_side_tgt(m.group(2), "random") if m.group(2)
                  else "random_follower")
            acts.append(_act(_at, target=_t,
                             target_count=_n(m.group(1))))
    # 其他指定：自己的其他N個/N個自己的其他/其他N個從者
    if m := re.search(r"(?:破壞|消滅)(?:自己的其他|我方其他)" + _NUM
                      + r"個從者|(?:破壞|消滅)" + _NUM
                      + r"個(?:自己的|我方)其他從者", seg):
        if not _has_destroy("destroy_follower"):
            acts.append(_act(
                "destroy_follower",
                target="chosen_other_my_follower",
                target_count=_n(m.group(1) or m.group(2))))
    elif m := re.search(r"(?:破壞|消滅)其他" + _NUM + r"個從者", seg):
        if not _has_destroy("destroy_follower"):
            acts.append(_act(
                "destroy_follower",
                target="chosen_other_any_follower",
                target_count=_n(m.group(1))))
    # 將…破壞前置：將(SIDE)?(全體/全部/所有)?從者/護符破壞、
    # 將N個(SIDE)?從者/護符破壞
    if m := re.search(r"將" + _SIDE + r"?(?:的)?"
                      r"(?:全體|全部|所有)(?:的)?(從者|護符)"
                      r"(?:破壞|消滅)", seg):
        _at = ("destroy_amulet" if m.group(2) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            _t = (_side_tgt(m.group(1), "all") if m.group(1)
                  else "all_followers")
            acts.append(_act(_at, target=_t))
    elif m := re.search(r"將" + _NUM + r"個" + _SIDE + r"?"
                        r"(從者|護符)(?:破壞|消滅)", seg):
        _at = ("destroy_amulet" if m.group(3) == "護符"
               else "destroy_follower")
        if not _has_destroy(_at):
            _t = (_side_tgt(m.group(2), "chosen") if m.group(2)
                  else "chosen_any_follower")
            acts.append(_act(_at, target=_t,
                             target_count=_n(m.group(1))))
    # 無數量費用/身材過濾：破壞費用為3的敵方從者（單體，
    # 同 _target_mode_of 既有判定）、破壞費用3以下的全部從者
    if m := re.search(r"(?:破壞|消滅)" + _CF
                      + r"(?:全部|所有|全體)從者", seg):
        if not _has_destroy("destroy_follower"):
            acts.append(_act("destroy_follower",
                             target="all_followers",
                             **_filter_cost_kwargs(m.group(0)),
                             **_filter_stat_kwargs(m.group(0))))
    elif m := re.search(r"(?:破壞|消滅)(?:(?:費用|原始費用)(?:為)?"
                        r"(?:不超過|不高於|不低於|至少|至多)?\d+(?:點)?"
                        r"(?:或)?(?:以下|以上)?的|(?:攻擊力|生命值)(?:為)?"
                        r"\d+(?:以下|以上)的?)" + _SIDE
                        + r"?從者(全體|全部)?", seg):
        if not _has_destroy("destroy_follower"):
            _sd = m.group(1)
            # 線G35：過濾從者全體破壞原誤作指定1個
            _kind = "all" if m.group(2) else "chosen"
            acts.append(_act(
                "destroy_opp_follower" if _sd == "敵方"
                else "destroy_follower",
                target=(_side_tgt(_sd, _kind) if _sd
                        else "all_followers" if m.group(2)
                        else "chosen_any_follower"),
                **_filter_cost_kwargs(m.group(0)),
                **_filter_stat_kwargs(m.group(0))))
    # 並列第二目標：破壞…與1個(SIDE)從者（護符並列線A16 已有）
    if (m := re.search(r"與(?:1個)" + _SIDE + r"從者", seg)) \
            and _has_destroy() \
            and not any(a["action_type"].startswith("destroy")
                        and a.get("target")
                        == _side_tgt(m.group(1), "chosen")
                        for a in acts):
        acts.append(_act("destroy_follower",
                         target=_side_tgt(m.group(1), "chosen")))
    # 線G32：破壞六輪——場上前綴指定、指定並破壞、將陣營
    # 數量前置、隨機將破壞、自身以外全部/指定（原誤破壞
    # 自身）、其他護符指定、隨機其他、進化狀態過濾（sim
    # eligible 已支援 filter_evolved）、過濾全體語序、並列
    # 及/頓號第二目標、從者或護符並列卡片指定。原全漏解析
    # 或誤判，同段有其他動作時靜默丟棄。
    def _add_destroy(atype, target, count=None, **kw):
        if any(a["action_type"] == atype
               and a.get("target") == target for a in acts):
            return
        acts.append(_act(atype, target=target,
                         target_count=count, **kw))
    def _kind_at(kind):
        return "destroy_amulet" if kind == "護符" else "destroy_follower"
    # 線JT255B：隨機破壞N張敵方戰場上攻擊力最高的從者卡
    # （10743110 龍人引導者，模式外無條件）原無解析靜默遺失；
    # sim highest_atk_opp_follower/lowest_hp_opp_follower 已支援
    # （並列最高者隨機取 target_count 張）。僅敵方有 target 承載。
    if m := re.search(
            r"(?:隨機)?(?:破壞|消滅)" + _NUM + r"張敵方"
            r"(?:戰場上|場上)?的?(攻擊力最高|生命值最低)的?從者卡?"
            r"|(?:隨機)?(?:破壞|消滅)(攻擊力最高|生命值最低)的?"
            r"敵方(?:戰場上|場上)?的?" + _NUM + r"張從者卡?", seg):
        _ext = m.group(2) or m.group(3)
        _cnt = _n(m.group(1) or m.group(4))
        _add_destroy(
            "destroy_follower",
            "highest_atk_opp_follower" if _ext == "攻擊力最高"
            else "lowest_hp_opp_follower", _cnt)
    # 自身/此從者以外：全部/所有/全體與 N個指定
    if m := re.search(r"(?:破壞|消滅)(?:除)?(?:自身|此從者)以外的?"
                      r"(?:全部|所有|全體)(從者|護符)", seg):
        _add_destroy(_kind_at(m.group(1)), "all_other_followers")
    elif m := re.search(r"(?:破壞|消滅)(?:除)?(?:自身|此從者)以外的?"
                        + _NUM + r"個(從者|護符)", seg):
        _add_destroy(_kind_at(m.group(2)),
                     "chosen_other_any_follower", _n(m.group(1)))
    # 場上/戰場上前綴：破壞場上的N個(SIDE)從者/護符、
    # 破壞SIDE場上的N個從者/護符
    if m := re.search(r"(?:破壞|消滅)(?:戰場上|場上)的?" + _NUM
                      + r"個" + _SIDE + r"?(從者|護符)", seg):
        _t = (_side_tgt(m.group(2), "chosen") if m.group(2)
              else "chosen_any_follower")
        _add_destroy(_kind_at(m.group(3)), _t, _n(m.group(1)))
    elif m := re.search(r"(?:破壞|消滅)" + _SIDE
                        + r"(?:戰場上|場上)的?" + _NUM
                        + r"個(從者|護符)", seg):
        _add_destroy(_kind_at(m.group(3)),
                     _side_tgt(m.group(1), "chosen"),
                     _n(m.group(2)))
    # 指定/選擇N個(SIDE)從者/護符並破壞/破壞之/破壞該從者
    if m := re.search(r"(?:指定|選擇)" + _NUM + r"個" + _SIDE + r"?"
                      r"(從者|護符)(?:並|，|,)?(?:將其)?"
                      r"(?:破壞|消滅)(?:之)?"
                      r"|(?:指定|選擇)" + _NUM + r"個" + _SIDE + r"?"
                      r"(從者|護符)[，,](?:破壞|消滅)該(?:從者|護符)",
                      seg):
        _cnt = _n(m.group(1) or m.group(4))
        _sd = m.group(2) or m.group(5)
        _kind = m.group(3) or m.group(6)
        _t = (_side_tgt(_sd, "chosen") if _sd
              else "chosen_any_follower")
        _add_destroy(_kind_at(_kind), _t, _cnt)
    # 指定/選擇1張(SIDE)卡片並破壞/將其破壞
    if m := re.search(r"(?:指定|選擇)1張" + _SIDE + r"?"
                      r"(?:戰場上|場上)?的?卡片(?:並|，|,)?(?:將其)?"
                      r"(?:破壞|消滅)(?:之)?", seg):
        _add_destroy("destroy_follower", _card_tgt(m.group(1)))
    # 將前置：將SIDE N個從者/護符破壞、將隨機N個/將N個隨機
    if m := re.search(r"將" + _SIDE + _NUM + r"個(從者|護符)"
                      r"(?:破壞|消滅)", seg):
        _add_destroy(_kind_at(m.group(3)),
                     _side_tgt(m.group(1), "chosen"),
                     _n(m.group(2)))
    if m := re.search(r"將(?:隨機" + _NUM + r"個|" + _NUM + r"個隨機)"
                      + _SIDE + r"?(從者|護符)(?:破壞|消滅)", seg):
        _cnt = _n(m.group(1) or m.group(2))
        _t = (_side_tgt(m.group(3), "random") if m.group(3)
              else "random_follower")
        _add_destroy(_kind_at(m.group(4)), _t, _cnt)
    # 其他護符指定（敵方護符全屬其他）
    if m := re.search(r"(?:破壞|消滅)(?:自己的其他|我方其他)" + _NUM
                      + r"個護符|(?:破壞|消滅)" + _NUM
                      + r"個(?:自己的|我方)其他護符", seg):
        _add_destroy("destroy_amulet", "chosen_other_my_follower",
                     _n(m.group(1) or m.group(2)))
    elif m := re.search(r"(?:破壞|消滅)其他" + _NUM
                        + r"個(?:自己的|我方)護符", seg):
        _add_destroy("destroy_amulet", "chosen_other_my_follower",
                     _n(m.group(1)))
    elif m := re.search(r"(?:破壞|消滅)(?:其他" + _NUM + r"個|"
                        + _NUM + r"個其他)(敵方)?護符", seg):
        _t = ("chosen_opp_follower" if m.group(3)
              else "chosen_other_any_follower")
        _add_destroy("destroy_amulet", _t,
                     _n(m.group(1) or m.group(2)))
    # 隨機其他從者（原誤作指定其他/漏解析）
    if m := re.search(r"(?:隨機(?:破壞|消滅)|(?:破壞|消滅)隨機)"
                      + _NUM + r"個其他(自己的|我方)?從者", seg):
        _t = ("random_other_my_follower" if m.group(2)
              else "random_other_any_follower")
        _add_destroy("destroy_follower", _t, _n(m.group(1)))
    # 進化狀態過濾：N個/全部/隨機（裸單體維持 needs_llm 守衛）
    _EV = r"(已進化|進化後|未進化|進化前)的?"
    if m := re.search(r"(?:隨機(?:破壞|消滅)|(?:破壞|消滅)隨機)"
                      + _NUM + r"個" + _EV + _SIDE + r"?從者", seg):
        _t = (_side_tgt(m.group(3), "random") if m.group(3)
              else "random_follower")
        _add_destroy("destroy_follower", _t, _n(m.group(1)),
                     filter_evolved=1 if m.group(2) in
                     ("已進化", "進化後") else 0)
    elif m := re.search(r"(?:破壞|消滅)" + _NUM + r"個" + _EV
                        + _SIDE + r"?從者", seg):
        _t = (_side_tgt(m.group(3), "chosen") if m.group(3)
              else "chosen_any_follower")
        _add_destroy("destroy_follower", _t, _n(m.group(1)),
                     filter_evolved=1 if m.group(2) in
                     ("已進化", "進化後") else 0)
    if m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)" + _EV
                      + _SIDE + r"?從者"
                      r"|(?:破壞|消滅)" + _SIDE
                      + r"(?:全部|所有|全體)" + _EV + r"從者", seg):
        _ev = m.group(1) or m.group(4)
        _sd = m.group(2) or m.group(3)
        _t = (_side_tgt(_sd, "all") if _sd else "all_followers")
        _add_destroy("destroy_follower", _t,
                     filter_evolved=1 if _ev in
                     ("已進化", "進化後") else 0)
    # 過濾全體語序：全部CF(SIDE)從者、SIDE全部CF從者、
    # CF全部從者（身材版；費用版線D27 已有）
    _SF = r"(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)的"
    if m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)(?:"
                      + _CF + r"|" + _SF + r")" + _SIDE + r"?從者"
                      r"|(?:破壞|消滅)" + _SIDE
                      + r"(?:全部|所有|全體)(?:" + _CF + r"|"
                      + _SF + r")從者"
                      r"|(?:破壞|消滅)" + _SF
                      + r"(?:全部|所有|全體)從者", seg):
        _sd = m.group(1) or m.group(2)
        _t = (_side_tgt(_sd, "all") if _sd else "all_followers")
        _add_destroy("destroy_follower", _t,
                     **_filter_cost_kwargs(m.group(0)),
                     **_filter_stat_kwargs(m.group(0)))
    # 從者或護符並列指定：破壞1個SIDE從者或1個SIDE護符
    if m := re.search(r"(?:破壞|消滅)1個" + _SIDE
                      + r"(?:從者或1個" + _SIDE + r"護符"
                      r"|護符或1個" + _SIDE + r"從者)", seg):
        _sd = m.group(1)
        acts[:] = [a for a in acts if not (
            a["action_type"].startswith("destroy")
            and a.get("target") in ("chosen_opp_follower",
                                    "chosen_my_follower",
                                    "chosen_any_follower"))]
        _add_destroy("destroy_follower", _card_tgt(_sd))
    # 並列第二目標：與/及/頓號 N個SIDE從者/護符、
    # 全部SIDE從者/護符、裸與從者/護符（繼承全體陣營）
    if _has_destroy():
        if m := re.search(r"(?:與|及|、)" + _NUM + r"個" + _SIDE
                          + r"(從者|護符)", seg):
            _add_destroy(_kind_at(m.group(3)),
                         _side_tgt(m.group(2), "chosen"),
                         _n(m.group(1)))
        if m := re.search(r"(?:與|及|、)(?:全部|所有|全體)" + _SIDE
                          + r"(從者|護符)"
                          r"|(?:與|及|、)" + _SIDE
                          + r"(?:全部|所有|全體)(從者|護符)", seg):
            _sd = m.group(1) or m.group(3)
            _kind = m.group(2) or m.group(4)
            _add_destroy(_kind_at(_kind),
                         _side_tgt(_sd, "all"))
        elif m := re.search(r"(?:與|及)(從者|護符)(?:。|；|;|$)",
                            seg):
            _all = next((a for a in acts
                         if a["action_type"].startswith("destroy")
                         and str(a.get("target", "")).startswith(
                             "all_")), None)
            if _all is not None:
                _add_destroy(_kind_at(m.group(1)),
                             _all.get("target"))
    # 雙方各破壞/使敵方破壞：對方選擇無 sim 承載，明示
    if re.search(r"(?:雙方|每位玩家|雙方玩家)各?(?:破壞|消滅)"
                 r"|使(?:敵方|對方)(?:破壞|消滅)", seg):
        needs_llm = True

    # 無 sim filter 承載的限定（最高/最低/已進化/倒數護符/
    # 其他全部護符）：明示 needs_llm，不靜默丟棄或誤破壞全部
    if re.search(r"(?:破壞|消滅)(?:攻擊力|生命值|費用)(?:最高|最低)"
                 r"|(?:破壞|消滅)(?:已進化|進化後|未進化)的?"
                 r"(?:敵方|自己的)?從者"
                 r"|(?:破壞|消滅)(?:全部|所有|全體|敵方全部|自己的全部)?"
                 r"倒數護符|(?:破壞|消滅)(?:1個|指定1個)?倒數護符"
                 r"|(?:破壞|消滅)(?:其他全部|所有其他|自己的其他全部"
                 r"|其他自己的全部)護符", seg):
        needs_llm = True

    # 線G30：破壞五輪——任一/任意指定、張單位隨機、將隨機
    # …破壞（原誤作指定）、隨機卡片（sim 無 random_card，
    # 原誤作指定卡片）、並列第二全體/護符（A16 守衛時機
    # 早於全體/護符承接而遺失）、每個=全體、職業/特徵/
    # 關鍵字全體/護符費用過濾、最多/任意數量/手牌/證據/
    # 該從者/攻擊中/本回合進場無承載明示 needs_llm。
    # 原全漏解析且不標 needs_llm，同段有其他動作時靜默丟棄。
    def _add_destroy(atype, target, **kw):
        # Step248：target_count=1 經 _act 正規化省略，G32 將隨機
        # 句式先加者 a.get 為 None、G30 再加 kw=1 原誤判非重複
        # 而雙破壞；去重須正規化 1/None，新增 filter 補進既有者
        for a in acts:
            if a["action_type"] == atype \
                    and a.get("target") == target \
                    and (a.get("target_count") or 1) \
                    == (kw.get("target_count") or 1):
                for _k, _v in kw.items():
                    if _k != "target_count" and _k not in a \
                            and _v not in ("", None):
                        a[_k] = _v
                return
        acts.append(_act(atype, target=target, **kw))
    # 隨機卡片：無 random_*_card 承載，移除指定卡片誤判
    if re.search(r"(?:隨機(?:破壞|消滅)|(?:破壞|消滅)隨機)"
                 + _NUM + r"張" + _SIDE + r"?(?:戰場上|場上)?的?卡片"
                 r"|(?:破壞|消滅)" + _NUM + r"張隨機" + _SIDE
                 + r"?卡片", seg):
        acts[:] = [a for a in acts if not (
            a["action_type"].startswith("destroy")
            and str(a.get("target", "")).endswith("_card"))]
        needs_llm = True
    # 張單位隨機/將隨機…破壞/隨機將…破壞（從者/護符）
    _rand_pats = [
        r"隨機(?:破壞|消滅)" + _NUM + r"張" + _SIDE
        + r"?(從者|護符)",
        r"(?:破壞|消滅)隨機" + _NUM + r"張" + _SIDE
        + r"?(從者|護符)",
        r"(?:破壞|消滅)" + _NUM + r"張隨機" + _SIDE + r"?(從者|護符)",
        r"將隨機" + _NUM + r"(?:個|張)" + _SIDE
        + r"?(從者|護符)(?:破壞|消滅)",
        r"隨機將" + _NUM + r"(?:個|張)" + _SIDE
        + r"?(從者|護符)(?:破壞|消滅)",
    ]
    for _rp in _rand_pats:
        if m := re.search(_rp, seg):
            _at = ("destroy_amulet" if m.group(3) == "護符"
                   else "destroy_follower")
            if "隨機將" in m.group(0):
                # 將N個…破壞前段誤作指定，移除同目標指定
                _ct = (_side_tgt(m.group(2), "chosen")
                       if m.group(2) else "chosen_any_follower")
                acts[:] = [a for a in acts if not (
                    a["action_type"] == _at
                    and a.get("target") == _ct)]
            _t = (_side_tgt(m.group(2), "random") if m.group(2)
                  else "random_follower")
            _add_destroy(_at, _t, target_count=_n(m.group(1)))
            break
    # 任一/任意指定（從者/護符/卡片）
    if m := re.search(r"(?:破壞|消滅)(?:任一|任意|任1個|任意1個)"
                      + _SIDE + r"?(從者|護符)", seg):
        _at = ("destroy_amulet" if m.group(2) == "護符"
               else "destroy_follower")
        _t = (_side_tgt(m.group(1), "chosen") if m.group(1)
              else "chosen_any_follower")
        if not _has_destroy(_at):
            _add_destroy(_at, _t)
    elif m := re.search(r"(?:破壞|消滅)(?:任一張|任意1張|任1張)"
                        + _SIDE + r"?(?:戰場上|場上)?的?卡片", seg):
        if not _has_destroy():
            _add_destroy("destroy_follower", _card_tgt(m.group(1)))
    # 每個/每1個 SIDE 從者/護符 = 該方全體
    if m := re.search(r"(?:破壞|消滅)每(?:1個|個)" + _SIDE
                      + r"(從者|護符)", seg):
        _at = ("destroy_amulet" if m.group(2) == "護符"
               else "destroy_follower")
        _add_destroy(_at, _side_tgt(m.group(1), "all"))
    # 並列第二目標：與(SIDE)?(全部|所有|全體)(SIDE)?從者/護符、
    # 與護符（繼承前段全體陣營）、與1個(SIDE)的從者/護符
    if _has_destroy() or re.search(
            r"(?:破壞|消滅)[^。；;]*與1個", seg):
        if m := re.search(r"與" + _SIDE + r"?(?:的)?"
                          r"(?:全部|所有|全體)" + _SIDE
                          + r"?(?:的)?(從者|護符)", seg):
            _sd = m.group(1) or m.group(2)
            _at = ("destroy_amulet" if m.group(3) == "護符"
                   else "destroy_follower")
            _t = (_side_tgt(_sd, "all") if _sd else "all_followers")
            _add_destroy(_at, _t)
        elif re.search(r"與護符", seg) and any(
                str(a.get("target", "")).startswith("all_")
                for a in acts if a["action_type"].startswith("destroy")):
            _inh = next(a.get("target") for a in acts
                        if a["action_type"].startswith("destroy")
                        and str(a.get("target", "")).startswith("all_"))
            _add_destroy("destroy_amulet", _inh)
        if m := re.search(r"與1個" + _SIDE + r"的(從者|護符)", seg):
            _at = ("destroy_amulet" if m.group(2) == "護符"
                   else "destroy_follower")
            _add_destroy(_at, _side_tgt(m.group(1), "chosen"))
            # 第一目標護符原由後段承接、被第二目標守衛擋下
            if m2 := re.search(r"(?:破壞|消滅)1個" + _SIDE
                               + r"的?(護符|從者)與", seg):
                _at2 = ("destroy_amulet" if m2.group(2) == "護符"
                        else "destroy_follower")
                _add_destroy(_at2, _side_tgt(m2.group(1), "chosen"))
    # 職業/特徵限定指定與全體（sim filter_class_id/filter_trait）
    _cls_alt = "(?:" + "|".join(_CLASS_ZH) + ")"
    if m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)" + _SIDE + r"?"
                      + r"(" + _cls_alt + r")從者", seg):
        if not _has_destroy("destroy_follower"):
            _t = (_side_tgt(m.group(1), "chosen") if m.group(1)
                  else "chosen_any_follower")
            _add_destroy("destroy_follower", _t,
                         filter_class_id=_CLASS_ZH[m.group(2)])
    elif m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)" + _SIDE
                        + r"(" + _cls_alt + r")從者", seg):
        if not _has_destroy("destroy_follower"):
            _add_destroy("destroy_follower",
                         _side_tgt(m.group(1), "all"),
                         filter_class_id=_CLASS_ZH[m.group(2)])
    if m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)"
                      r"(?:具有|擁有)「([^」]+)」特徵的" + _SIDE
                      + r"?從者", seg):
        if not _has_destroy("destroy_follower"):
            _t = (_side_tgt(m.group(2), "chosen") if m.group(2)
                  else "chosen_any_follower")
            _add_destroy("destroy_follower", _t,
                         filter_trait=m.group(1).strip())
    # 關鍵字全體：具有【X】的全部 SIDE 從者 / SIDE 全部具有【X】的從者
    if m := re.search(r"(?:破壞|消滅)(?:具有|擁有)【?(" + _kw_alt
                      + r")】?的(?:全部|所有|全體)" + _SIDE + r"從者"
                      r"|(?:破壞|消滅)" + _SIDE
                      + r"(?:全部|所有|全體)(?:具有|擁有)【?("
                      + _kw_alt + r")】?的從者", seg):
        if not _has_destroy("destroy_follower"):
            _kw = m.group(1) or m.group(4)
            _sd = m.group(2) or m.group(3)
            _add_destroy("destroy_follower", _side_tgt(_sd, "all"),
                         filter_keyword=_KEYWORD_ZH[_kw])
    # 護符費用過濾：1個費用…的 SIDE 護符 / 費用…的全部護符 /
    # SIDE 全部費用…的護符
    if m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)" + _CF + _SIDE
                      + r"護符", seg):
        if _filter_cost_kwargs(m.group(0)) \
                and not _has_destroy("destroy_amulet"):
            _add_destroy("destroy_amulet",
                         _side_tgt(m.group(1), "chosen"),
                         **_filter_cost_kwargs(m.group(0)))
    elif m := re.search(r"(?:破壞|消滅)" + _CF
                        + r"(?:全部|所有|全體)護符"
                        r"|(?:破壞|消滅)(?:全部|所有|全體)" + _CF
                        + r"護符"
                        r"|(?:破壞|消滅)" + _SIDE
                        + r"(?:全部|所有|全體)" + _CF + r"護符", seg):
        if _filter_cost_kwargs(m.group(0)) \
                and not _has_destroy("destroy_amulet"):
            _t = (_side_tgt(m.group(1), "all") if m.group(1)
                  else "all_followers")
            _add_destroy("destroy_amulet", _t,
                         **_filter_cost_kwargs(m.group(0)))
    # 無承載限定明示 needs_llm（不靜默丟棄/誤破壞）
    if re.search(r"(?:破壞|消滅)(?:最多|至多)" + _NUM + r"個"
                 r"|(?:破壞|消滅)任意數量"
                 r"|(?:破壞|消滅)(?:自己|敵方)?手牌中"
                 r"|(?:破壞|消滅)(?:1個|全部|所有)?證據"
                 r"|(?:破壞|消滅)該(?:從者|護符|卡片)"
                 r"|(?:破壞|消滅)(?:攻擊中|本回合進場|剛進場)的?"
                 r"(?:敵方|自己的)?從者"
                 r"|(?:破壞|消滅)(?:未具有|不具有|沒有)【?"
                 + _kw_alt + r"】?的", seg):
        needs_llm = True

    # 線G34：破壞七輪——陣營「的」形指定/隨機、全部的/場上
    # 所有/SIDE場上全部、每個無陣營、任N個、職業/特徵/關鍵字
    # 全體與多指定/隨機、費用/身材過濾全體語序與前置指定、
    # 護符費用無陣營/多指定、並列重複、與自身第二目標、
    # 隨機費用重複指定。原漏解析/誤判且不標 needs_llm。
    _SDE = r"(敵方|我方|自己)的"
    def _atype(kind):
        return "destroy_amulet" if kind == "護符" else "destroy_follower"
    def _rm_chosen_dup(atype, target):
        acts[:] = [a for a in acts if not (
            a["action_type"] in (atype, "destroy_opp_follower")
            and a.get("target") == target)]
    _opp_tgts = {(a.get("target"), a.get("target_count")) for a in acts
                 if a["action_type"] == "destroy_opp_follower"}
    if _opp_tgts:
        acts[:] = [a for a in acts if not (
            a["action_type"] == "destroy_follower"
            and (a.get("target"), a.get("target_count")) in _opp_tgts
            and str(a.get("target", "")).startswith("chosen_opp"))]
    if _has_destroy() and re.search(r"與(?:自身|此從者)(?![以])", seg) \
            and not any(a.get("target") == "self" for a in acts
                        if a["action_type"].startswith("destroy")):
        _add_destroy("destroy_follower", "self")
    _NN = r"(?P<num>\d+|[一二兩三四五六七八九十])"
    _SDN = r"(?P<side>敵方|我方|自己)的"
    for _pat, _kind in [
            (r"隨機(?:破壞|消滅)" + _SDN + _NN + r"個(?P<kind>從者|護符)", "random"),
            (r"隨機(?:破壞|消滅)" + _NN + r"個" + _SDN + r"(?P<kind>從者|護符)", "random"),
            (r"(?:破壞|消滅)隨機" + _NN + r"個" + _SDN + r"(?P<kind>從者|護符)", "random"),
            (r"(?:破壞|消滅)" + _NN + r"個" + _SDN + r"(?P<kind>從者|護符)", "chosen"),
            (r"(?:破壞|消滅)" + _SDN + _NN + r"個(?P<kind>從者|護符)", "chosen"),
            (r"將" + _NN + r"個" + _SDN + r"(?P<kind>從者|護符)(?:破壞|消滅)", "chosen"),
            (r"(?:指定|選擇)" + _NN + r"個" + _SDN + r"(?P<kind>從者|護符)"
             r"[^。；;]*?(?:將其|並將其|，將其)(?:破壞|消滅)", "chosen")]:
        if m := re.search(_pat, seg):
            if _kind == "chosen" and "隨機" in seg[max(0, m.start() - 2):m.start()]:
                continue
            _at = _atype(m.group("kind"))
            if _kind == "random":
                _rm_chosen_dup(_at, _side_tgt(m.group("side"), "chosen"))
            if not _has_destroy(_at):
                _add_destroy(_at, _side_tgt(m.group("side"), _kind),
                             target_count=_n(m.group("num")))
            break
    if m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)的" + _SIDE + r"(從者|護符)", seg):
        _add_destroy(_atype(m.group(2)), _side_tgt(m.group(1), "all"))
    if m := re.search(r"(?:破壞|消滅)(?:場上|戰場上)所有(?:的)?(從者|護符)", seg):
        _add_destroy(_atype(m.group(1)), "all_followers")
    if m := re.search(r"(?:破壞|消滅)" + _SIDE + r"(?:場上|戰場上)的(?:全部|所有|全體)(從者|護符)", seg):
        _add_destroy(_atype(m.group(2)), _side_tgt(m.group(1), "all"))
    if m := re.search(r"將(?:全部|所有|全體)" + _SIDE + r"(從者|護符)(?:破壞|消滅)", seg):
        _add_destroy(_atype(m.group(2)), _side_tgt(m.group(1), "all"))
    if m := re.search(r"(?:破壞|消滅)每(?:1個|個)(從者|護符)", seg):
        _add_destroy(_atype(m.group(1)), "all_followers")
    if m := re.search(r"(?:破壞|消滅)(?:任|任意)" + _NUM + r"個" + _SIDE + r"?(從者|護符)", seg):
        _at = _atype(m.group(3))
        _t = _side_tgt(m.group(2), "chosen") if m.group(2) else "chosen_any_follower"
        if not _has_destroy(_at):
            _add_destroy(_at, _t, target_count=_n(m.group(1)))
    if m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)(" + _cls_alt + r")從者", seg):
        if not _has_destroy("destroy_follower"):
            _add_destroy("destroy_follower", "all_followers",
                         filter_class_id=_CLASS_ZH[m.group(1)])
    if m := re.search(r"(?:破壞|消滅)(" + _cls_alt + r")從者全體", seg):
        if not _has_destroy("destroy_follower"):
            _add_destroy("destroy_follower", "all_followers",
                         filter_class_id=_CLASS_ZH[m.group(1)])
    if m := re.search(r"隨機(?:破壞|消滅)" + _NUM + r"個" + _SIDE + r"?(" + _cls_alt + r")從者", seg):
        _t = _side_tgt(m.group(2), "random") if m.group(2) else "random_follower"
        _ct = _side_tgt(m.group(2), "chosen") if m.group(2) else "chosen_any_follower"
        _rm_chosen_dup("destroy_follower", _ct)
        _add_destroy("destroy_follower", _t, target_count=_n(m.group(1)),
                     filter_class_id=_CLASS_ZH[m.group(3)])
    elif (m := re.search(r"(?:破壞|消滅)" + _NUM + r"個" + _SIDE + r"?(" + _cls_alt + r")從者", seg)) \
            and (_n(m.group(1)) >= 2 or not m.group(2)):
        if not _has_destroy("destroy_follower"):
            _t = _side_tgt(m.group(2), "chosen") if m.group(2) else "chosen_any_follower"
            _add_destroy("destroy_follower", _t, target_count=_n(m.group(1)),
                         filter_class_id=_CLASS_ZH[m.group(3)])
    if m := re.search(r"(?:破壞|消滅)(?:具有|擁有)「([^」]+)」特徵的(?:全部|所有|全體)" + _SIDE + r"?從者"
                      r"|(?:破壞|消滅)(?:全部|所有|全體)(?:具有|擁有)「([^」]+)」特徵的" + _SIDE + r"?從者", seg):
        if not _has_destroy("destroy_follower"):
            _sd = m.group(2) or m.group(4)
            _t = _side_tgt(_sd, "all") if _sd else "all_followers"
            _add_destroy("destroy_follower", _t,
                         filter_trait=(m.group(1) or m.group(3)).strip())
    elif m := re.search(r"(?:破壞|消滅)" + _NUM + r"個「([^」]+)」特徵的" + _SIDE + r"?從者", seg):
        if not _has_destroy("destroy_follower"):
            _t = _side_tgt(m.group(3), "chosen") if m.group(3) else "chosen_any_follower"
            _add_destroy("destroy_follower", _t, target_count=_n(m.group(1)),
                         filter_trait=m.group(2).strip())
    if m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)(?:具有|擁有)【?(" + _kw_alt + r")】?的" + _SIDE + r"?從者"
                      r"|(?:破壞|消滅)(?:具有|擁有)【?(" + _kw_alt + r")】?的(?:全部|所有|全體)從者", seg):
        if not _has_destroy("destroy_follower"):
            _kw = m.group(1) or m.group(3)
            _t = _side_tgt(m.group(2), "all") if m.group(2) else "all_followers"
            _add_destroy("destroy_follower", _t, filter_keyword=_KEYWORD_ZH[_kw])
    if m := re.search(r"隨機(?:破壞|消滅)" + _NUM + r"個(?:具有|擁有)【?(" + _kw_alt + r")】?的" + _SIDE + r"?從者", seg):
        _t = _side_tgt(m.group(3), "random") if m.group(3) else "random_follower"
        _add_destroy("destroy_follower", _t, target_count=_n(m.group(1)),
                     filter_keyword=_KEYWORD_ZH[m.group(2)])
    elif (m := re.search(r"(?:破壞|消滅)" + _NUM + r"個(?:具有|擁有)【?(" + _kw_alt + r")】?的" + _SIDE + r"?從者", seg)) \
            and _n(m.group(1)) >= 2:
        if not _has_destroy("destroy_follower"):
            _t = _side_tgt(m.group(3), "chosen") if m.group(3) else "chosen_any_follower"
            _add_destroy("destroy_follower", _t, target_count=_n(m.group(1)),
                         filter_keyword=_KEYWORD_ZH[m.group(2)])
    _SF = r"(?:(?:攻擊力|生命值)(?:為|等於)?\d+(?:以下|以上)?的)"
    if m := re.search(r"(?:破壞|消滅)(?:" + _CF + r"|" + _SF + r")(?:全部|所有|全體)" + _SIDE + r"?從者"
                      r"|(?:破壞|消滅)(?:全部|所有|全體)(?:" + _CF + r"|" + _SF + r")" + _SIDE + r"?從者"
                      r"|(?:破壞|消滅)" + _SIDE + r"(?:全部|所有|全體)(?:" + _CF + r"|" + _SF + r")從者", seg):
        _kw = {**_filter_cost_kwargs(m.group(0)), **_filter_stat_kwargs(m.group(0))}
        _sd = m.group(1) or m.group(2) or m.group(3)
        if _kw and not _has_destroy("destroy_follower"):
            _t = _side_tgt(_sd, "all") if _sd else "all_followers"
            _add_destroy("destroy_follower", _t, **_kw)
    elif m := re.search(r"(?:破壞|消滅)(?:" + _CF + r"|" + _SF + r")" + _NUM + r"個" + _SIDE + r"?從者"
                        r"|(?:破壞|消滅)(?:攻擊力|生命值)(?:為|等於)\d+的" + _SIDE + r"?從者", seg):
        _kw = {**_filter_cost_kwargs(m.group(0)), **_filter_stat_kwargs(m.group(0))}
        _sd = m.group(2) or m.group(3)
        if _kw and not _has_destroy("destroy_follower"):
            _t = _side_tgt(_sd, "chosen") if _sd else "chosen_any_follower"
            _add_destroy("destroy_follower", _t,
                         target_count=_n(m.group(1)) if m.group(1) else None, **_kw)
    if m := re.search(r"(?:破壞|消滅)" + _NUM + r"個" + _CF + _SIDE + r"?護符"
                      r"|(?:破壞|消滅)" + _CF + _NUM + r"個" + _SIDE + r"?護符", seg):
        _kw = _filter_cost_kwargs(m.group(0))
        _sd = m.group(2) or m.group(4)
        if _kw and not _has_destroy("destroy_amulet"):
            _t = _side_tgt(_sd, "chosen") if _sd else "chosen_any_follower"
            _add_destroy("destroy_amulet", _t,
                         target_count=_n(m.group(1) or m.group(3)), **_kw)
    if (m := re.search(r"隨機(?:破壞|消滅)" + _CF + _SIDE + r"?從者", seg)) \
            and _filter_cost_kwargs(m.group(0)):
        _t = _side_tgt(m.group(1), "random") if m.group(1) else "random_follower"
        _ct = _side_tgt(m.group(1), "chosen") if m.group(1) else "chosen_any_follower"
        _rm_chosen_dup("destroy_follower", _ct)
        _add_destroy("destroy_follower", _t, **_filter_cost_kwargs(m.group(0)))
    elif (m := re.search(r"隨機(?:破壞|消滅)" + _NUM + r"個" + _CF + _SIDE + r"?從者", seg)) \
            and _filter_cost_kwargs(m.group(0)):
        _ct = _side_tgt(m.group(2), "chosen") if m.group(2) else "chosen_any_follower"
        _rm_chosen_dup("destroy_follower", _ct)
    elif (m := re.search(r"(?:破壞|消滅)" + _CF + r"隨機" + _SIDE + r"?從者", seg)) \
            and _filter_cost_kwargs(m.group(0)):
        _t = _side_tgt(m.group(1), "random") if m.group(1) else "random_follower"
        _add_destroy("destroy_follower", _t, **_filter_cost_kwargs(m.group(0)))


    # 線G36：破壞八輪——後置數量（破壞敵方從者1個/護符2個
    # 原漏解析或 target_count 遺失、隨機護符後置誤作指定）、
    # 量詞隻/名/位、張單位陣營「的」形、後置卡片、將/使/令/
    # 讓…全體破壞與令/讓N個…破壞、場上全部的、其他變體
    # （其他N個敵方/N個敵方的其他/全部其他SIDE，隨機其他原
    # 誤作指定）、身材N點過濾、同名全部（指定者同名 sim
    # destroy_same_name_opp；自身同名無承載明示）、主戰者/
    # 證據破壞無承載明示 needs_llm。原靜默丟棄不標 needs_llm。
    if re.search(r"(?:破壞|消滅)敵方與(?:其|指定(?:的)?(?:敵方)?從者)"
                 r"同名的?(?:全部|所有|全體)?從者"
                 r"|(?:破壞|消滅)與指定敵方從者同名的?"
                 r"(?:全部|所有|全體)?從者", seg):
        acts[:] = [a for a in acts if not (
            a["action_type"].startswith("destroy")
            and a.get("target") == "chosen_opp_follower")]
        _add_destroy("destroy_same_name_opp", "chosen_opp_follower")
    elif re.search(r"(?:破壞|消滅)[^。；;]*?(?:自身|此從者)同名", seg):
        needs_llm = True
    _parallel = bool(re.search(r"與|及|、", seg))
    # 後置數量：(隨機)破壞(SIDE的)?從者/護符(卡)N個/張
    if m := re.search(r"(隨機)?(?:破壞|消滅)" + _SIDE
                      + r"?(?:的)?(從者|護符)(?:卡)?" + _NUM
                      + r"(?:個|張)", seg):
        _at = _atype(m.group(3))
        _sd = m.group(2)
        if m.group(1):
            _t = (_side_tgt(_sd, "random") if _sd
                  else "random_follower")
            if not _parallel:
                _ct = (_side_tgt(_sd, "chosen") if _sd
                       else "chosen_any_follower")
                _rm_chosen_dup(_at, _ct)
        else:
            _t = (_side_tgt(_sd, "chosen") if _sd
                  else "chosen_any_follower")
            if not _parallel:
                # 護符後置原誤判單體 count 遺失，先移除再帶 count
                acts[:] = [a for a in acts if not (
                    a["action_type"] == _at
                    and a.get("target") == _t
                    and (a.get("target_count") or 1) == 1
                    and _n(m.group(4)) >= 2)]
        _add_destroy(_at, _t, target_count=_n(m.group(4)))
    # 後置卡片/張的形卡片指定（隨機卡片無承載明示）
    if re.search(r"隨機(?:破壞|消滅)(?:" + _SIDE + r"?(?:的)?卡片"
                 + _NUM + r"張|" + _NUM + r"張" + _SIDE + r"的卡片)",
                 seg):
        acts[:] = [a for a in acts if not (
            a["action_type"].startswith("destroy")
            and str(a.get("target", "")).endswith("_card"))]
        needs_llm = True
    elif m := re.search(r"(?:破壞|消滅)" + _SIDE + r"?(?:的)?卡片"
                        + _NUM + r"張"
                        r"|(?:破壞|消滅)" + _NUM + r"張" + _SIDE
                        + r"的卡片", seg):
        _sd = m.group(1) or m.group(3)
        if not _has_destroy():
            _add_destroy("destroy_follower", _card_tgt(_sd))
    # 量詞隻/名/位、張單位陣營「的」形（指定/隨機）
    for _pat, _kind in [
            (r"隨機(?:破壞|消滅)" + _NUM + r"(?:隻|名|位)" + _SIDE
             + r"?(?:的)?(從者|護符)", "random"),
            (r"(?:破壞|消滅)隨機" + _NUM + r"(?:隻|名|位)" + _SIDE
             + r"?(?:的)?(從者|護符)", "random"),
            (r"(?:破壞|消滅)" + _NUM + r"(?:隻|名|位)" + _SIDE
             + r"?(?:的)?(從者|護符)", "chosen"),
            (r"隨機(?:破壞|消滅)" + _NUM + r"張" + _SIDE
             + r"的(從者|護符)(?:卡)?", "random"),
            (r"(?:破壞|消滅)" + _NUM + r"張" + _SIDE
             + r"的(從者|護符)(?:卡)?", "chosen")]:
        if m := re.search(_pat, seg):
            if _kind == "chosen" and "隨機" in seg[
                    max(0, m.start() - 2):m.start()]:
                continue
            _at = _atype(m.group(3))
            _t = (_side_tgt(m.group(2), _kind) if m.group(2)
                  else "random_follower" if _kind == "random"
                  else "chosen_any_follower")
            if _kind == "random" and not _parallel:
                _ct = (_side_tgt(m.group(2), "chosen") if m.group(2)
                       else "chosen_any_follower")
                _rm_chosen_dup(_at, _ct)
            _add_destroy(_at, _t, target_count=_n(m.group(1)))
            break
    # 將/使/令/讓 SIDE 從者/護符全體破壞、令/讓/使N個…破壞
    if m := re.search(r"(?:將|使|令|讓)" + _SIDE + r"?(?:的)?"
                      r"(從者|護符)全體(?:破壞|消滅)", seg):
        _t = (_side_tgt(m.group(1), "all") if m.group(1)
              else "all_followers")
        _add_destroy(_atype(m.group(2)), _t)
    if m := re.search(r"(?:令|讓|使)" + _NUM + r"個" + _SIDE + r"?"
                      r"(從者|護符)(?:破壞|消滅)", seg):
        _t = (_side_tgt(m.group(2), "chosen") if m.group(2)
              else "chosen_any_follower")
        _add_destroy(_atype(m.group(3)), _t,
                     target_count=_n(m.group(1)))
    # 場上全部的/SIDE場上全部的
    if m := re.search(r"(?:破壞|消滅)(?:場上|戰場上)"
                      r"(?:全部|所有|全體)的(從者|護符)", seg):
        _add_destroy(_atype(m.group(1)), "all_followers")
    if m := re.search(r"(?:破壞|消滅)" + _SIDE
                      + r"(?:場上|戰場上)(?:全部|所有|全體)的"
                      r"(從者|護符)", seg):
        _add_destroy(_atype(m.group(2)),
                     _side_tgt(m.group(1), "all"))
    # 其他變體：隨機其他N個(SIDE)從者（原誤作指定其他）
    if m := re.search(r"(?:隨機(?:破壞|消滅)|(?:破壞|消滅)隨機)"
                      r"其他" + _NUM + r"個" + _SIDE + r"?(?:的)?從者",
                      seg):
        acts[:] = [a for a in acts if not (
            a["action_type"].startswith("destroy")
            and str(a.get("target", "")).startswith(
                "chosen_other"))]
        _t = ("random_opp_follower" if m.group(2) == "敵方"
              else "random_other_my_follower" if m.group(2)
              else "random_other_any_follower")
        _add_destroy("destroy_follower", _t,
                     target_count=_n(m.group(1)))
    # 其他N個SIDE/N個SIDE的其他/N個其他SIDE 指定
    if m := re.search(r"(?:破壞|消滅)其他" + _NUM + r"個" + _SIDE
                      + r"(?:的)?從者"
                      r"|(?:破壞|消滅)" + _NUM + r"個" + _SIDE
                      + r"的其他從者"
                      r"|(?:破壞|消滅)" + _NUM + r"個其他" + _SIDE
                      + r"從者", seg):
        _cnt = _n(m.group(1) or m.group(3) or m.group(5))
        _sd = m.group(2) or m.group(4) or m.group(6)
        _t = ("chosen_opp_follower" if _sd == "敵方"
              else "chosen_other_my_follower")
        if not _has_destroy():
            _add_destroy("destroy_follower", _t, target_count=_cnt)
    # 全部其他SIDE從者
    if m := re.search(r"(?:破壞|消滅)(?:全部|所有|全體)其他"
                      + _SIDE + r"?(?:的)?從者", seg):
        _t = ("all_opp_followers" if m.group(1) == "敵方"
              else "all_other_my_followers" if m.group(1)
              else "all_other_followers")
        _add_destroy("destroy_follower", _t)
    # 身材N點過濾指定/全體（_filter_stat_kwargs 同步認點）
    if m := re.search(r"(?:破壞|消滅)" + _NUM + r"個"
                      r"(?:攻擊力|生命值)(?:為|等於)?\d+(?:點)?"
                      r"(?:以下|以上)?的" + _SIDE + r"?(?:的)?從者",
                      seg):
        _kw = _filter_stat_kwargs(m.group(0))
        if _kw and not _has_destroy("destroy_follower"):
            _t = (_side_tgt(m.group(2), "chosen") if m.group(2)
                  else "chosen_any_follower")
            _add_destroy("destroy_follower", _t,
                         target_count=_n(m.group(1)), **_kw)
    if m := re.search(r"(?:破壞|消滅)(?:攻擊力|生命值)(?:為|等於)?"
                      r"\d+(?:點)?(?:以下|以上)的"
                      r"(?:全部|所有|全體)" + _SIDE + r"?(?:的)?從者",
                      seg):
        _kw = _filter_stat_kwargs(m.group(0))
        if _kw:
            _t = (_side_tgt(m.group(1), "all") if m.group(1)
                  else "all_followers")
            _add_destroy("destroy_follower", _t, **_kw)
    # 主戰者/證據破壞無 sim 承載，明示 needs_llm
    if re.search(r"(?:破壞|消滅)(?:" + _NUM + r"個)?"
                 r"(?:敵方|自己的|自己|我方)?主戰者"
                 r"|(?:破壞|消滅)(?:敵方|自己的|自己|我方)的?證據",
                 seg):
        needs_llm = True

    # --- 回復：主戰者/至上限/從者（Step34A 全體/敵方主戰者）---
    # 線C12：雙方主戰者/全體從者/隨機/任意指定/自身回復原漏解析，
    # 「此從者回復N點生命」更被通用句式誤判為主戰者回復；
    # 同段我方+敵方主戰者各回復原 elif 鏈只取第一個。
    # 線C16：變量回復（等同於）不擋同段常數回復，
    # 常數句式須 N點/至上限不會重複命中變量句。
    if True:
        _healed_leader = False
        if m := re.search(r"(?:回復雙方(?:玩家)?主戰者|雙方(?:玩家)?"
                          r"主戰者(?:各)?回復|回復兩方主戰者)"
                          + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="both_leaders"))
            _healed_leader = True
        elif re.search(r"(?:回復)?雙方(?:玩家)?主戰者(?:各)?回復至上限"
                       r"|回復雙方(?:玩家)?主戰者至上限", seg):
            acts.append(_act("heal", 1, target="my_leader",
                             value_source="hp_missing"))
            acts.append(_act("heal", 1, target="opp_leader",
                             value_source="opp_hp_missing"))
            _healed_leader = True
        elif re.search(r"回復敵方主戰者至上限|敵方主戰者回復至上限",
                       seg):
            acts.append(_act("heal", 1, target="opp_leader",
                             value_source="opp_hp_missing"))
            _healed_leader = True
        elif re.search(r"回復(?:自己的|我方)?主戰者至上限|主戰者回復至上限"
                       r"|自己的生命值回復至上限|生命值回復至上限", seg):
            acts.append(_act("heal", 1, target="my_leader",
                             value_source="hp_missing"))
            _healed_leader = True
        else:
            for m in re.finditer(r"回復敵方主戰者" + _NUM + r"點"
                                 r"|敵方主戰者回復" + _NUM + r"點",
                                 seg):
                acts.append(_act(
                    "heal", _n(m.group(1) or m.group(2)),
                    target="opp_leader"))
                _healed_leader = True
            # 線H23：回復自己主戰者N點（自己無「的」原漏解析）
            for m in re.finditer(r"回復(?:自己的|自己|我方)主戰者" + _NUM
                                 + r"點|(?:自己的|我方)主戰者回復"
                                 + _NUM + r"點", seg):
                acts.append(_act(
                    "heal", _n(m.group(1) or m.group(2)),
                    target="my_leader"))
                _healed_leader = True
        if m := re.search(r"(?:回復(?:隨機|任意)" + _NUM + r"個"
                          r"(自己的|我方|敵方)?" + _CF + r"從者"
                          + _NUM + r"點)", seg):
            _tgt = ("random_my_follower"
                    if m.group(2) in ("自己的", "我方")
                    else "random_opp_follower"
                    if m.group(2) == "敵方" else "random_follower")
            acts.append(_act("heal", _n(m.group(3)), target=_tgt,
                             target_count=_n(m.group(1)),
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"回復(?:1個|指定1個)" + _CF + r"敵方"
                            + _CF + r"從者" + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="chosen_opp_follower",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"回復(?:1個|指定1個)" + _CF + r"自己的"
                            + _CF + r"從者" + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="chosen_my_follower",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"回復(?:1個|指定1個)" + _CF + r"從者"
                            + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="chosen_any_follower",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"(?:回復敵方全體" + _CF + r"從者"
                            r"|回復所有敵方" + _CF + r"從者"
                            r"|敵方全體" + _CF + r"從者回復"
                            r"|所有敵方" + _CF + r"從者回復)"
                            + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="all_opp_followers",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"(?:回復(?:自己的|我方)全體" + _CF + r"從者|回復所有(?:自己的|我方)"
                            + _CF + r"從者|(?:自己的|我方)全體" + _CF + r"從者回復|"
                            r"所有(?:自己的|我方)" + _CF + r"從者回復)"
                            + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="all_my_followers",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"(?:回復(?:所有|全體)" + _CF + r"從者"
                            r"|(?:所有|全體)" + _CF + r"從者回復)"
                            + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="all_followers",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"(?:此從者回復|回復此從者|自身回復"
                            r"|回復自身)" + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)), target="self"))
        # 線C16：從者回復至上限（value99 sim 夾至 max_hp）、
        # 主戰者+全體從者複合句、N個從者各M點、指定後回復其。
        if not any(a["action_type"] == "heal"
                   and a.get("target") not in ("my_leader",
                                               "opp_leader")
                   for a in acts):
            _full = [
                (r"回復(?:1個|指定1個)" + _CF + r"敵方" + _CF
                 + r"從者至上限", "chosen_opp_follower"),
                (r"回復(?:1個|指定1個)" + _CF + r"(?:自己的|我方)"
                 + _CF + r"從者至上限", "chosen_my_follower"),
                (r"回復(?:1個|指定1個)" + _CF + r"從者至上限",
                 "chosen_any_follower"),
                (r"(?:回復(?:自己的|我方)全體|回復所有(?:自己的|我方)|"
                 r"(?:自己的|我方)全體|所有(?:自己的|我方))"
                 + _CF + r"從者回復至上限|回復(?:自己的|我方)全體"
                 + _CF + r"從者至上限", "all_my_followers"),
                (r"(?:回復敵方全體|回復所有敵方|敵方全體|所有敵方)"
                 + _CF + r"從者回復至上限|回復敵方全體" + _CF
                 + r"從者至上限", "all_opp_followers"),
                (r"(?:回復(?:所有|全體)|(?:所有|全體))" + _CF
                 + r"從者回復至上限|回復(?:所有|全體)" + _CF
                 + r"從者至上限", "all_followers"),
                (r"(?:此從者回復|回復此從者|自身回復|回復自身)至上限",
                 "self"),
            ]
            for _pat, _tgt in _full:
                if re.search(_pat, seg):
                    acts.append(_act("heal", 99, target=_tgt))
                    break
        if m := re.search(r"回復(?:所有(?:自己的|我方)|(?:自己的|我方)全體)"
                          + _CF + r"從者(?:與|和|及)(?:自己的|我方)主戰者"
                          + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="all_my_followers"))
            acts.append(_act("heal", _n(m.group(1)),
                             target="my_leader"))
        elif m := re.search(r"回復(?:自己的|我方)主戰者(?:與|和|及)"
                            r"(?:自己的|我方)全體" + _CF + r"從者"
                            + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target="my_leader"))
            acts.append(_act("heal", _n(m.group(1)),
                             target="all_my_followers"))
        if m := re.search(r"回復" + _NUM + r"個(自己的|我方|敵方)?"
                          + _CF + r"從者各" + _NUM + r"點", seg):
            _tgt = ("chosen_my_follower"
                    if m.group(2) in ("自己的", "我方")
                    else "chosen_opp_follower"
                    if m.group(2) == "敵方"
                    else "chosen_any_follower")
            acts.append(_act("heal", _n(m.group(3)), target=_tgt,
                             target_count=_n(m.group(1))))
        elif m := re.search(r"指定1個(自己的|我方|敵方)?" + _CF
                            + r"從者[，,]?回復其" + _NUM + r"點",
                            seg):
            _tgt = ("chosen_my_follower"
                    if m.group(1) in ("自己的", "我方")
                    else "chosen_opp_follower"
                    if m.group(1) == "敵方"
                    else "chosen_any_follower")
            acts.append(_act("heal", _n(m.group(2)), target=_tgt))
        if re.search(r"回復[^。；;]*?X點生命", seg) and not any(
                a["action_type"] == "heal" for a in acts):
            needs_llm = True  # X 未定義不猜
        if not _healed_leader and not any(
                a["action_type"] == "heal" for a in acts):
            # 線C16：裸「自己的從者回復N點」主體不明，
            # 不誤判主戰者，標 needs_llm。
            if re.search(r"(?:自己的|我方|敵方)從者回復" + _NUM
                         + r"點", seg):
                needs_llm = True
            for pat in (r"回復(?:自己的|自己|我方)?主戰者" + _NUM + r"點",
                        r"(?:自己的|我方)主戰者回復" + _NUM + r"點",
                        r"(?<!從者)回復" + _NUM + r"點生命"):
                if needs_llm and "主戰者" not in pat:
                    continue
                if m := re.search(pat, seg):
                    acts.append(_act("heal", _n(m.group(1)),
                                     target="my_leader"))
                    break

    # --- PP：跳費/回復當回合/敵方減 PP ---
    # 線G35：敵方/雙方回復PP、PP最大值+1、回復至最大值
    # 原 side 遺失誤歸自己（needs_llm=False 靜默反轉）；
    # 回復1個PP/PP回復1/回復敵方1點PP 原無解析（同段
    # 有抽牌時靜默遺失）。sim ramp/restore_pp 皆認
    # side=opp，雙方拆兩筆（比照線H25 進化點）。
    def _pp_emit(atype, val, side):
        if side == "雙方":
            acts.append(_act(atype, val))
            acts.append(_act(atype, val, side="opp"))
        elif side in ("敵方", "對手"):
            acts.append(_act(atype, val, side="opp"))
        else:
            acts.append(_act(atype, val))
    if m := re.search(r"(?:敵方|對手)[^。；;]*?PP最大值(?:-|減少)" + _NUM, seg):
        acts.append(_act("reduce_opp_pp", _n(m.group(1))))
    elif m := re.search(r"(?:敵方|對手)[^。；;]*?PP-" + _NUM, seg):
        # Step72：敵方下回合 PP-N 近似立即扣減（同時機近似）
        acts.append(_act("reduce_opp_pp", _n(m.group(1))))
    if m := re.search(r"(雙方|敵方|對手|自己|我方)?的?PP最大值減少" + _NUM, seg):
        # 自己最大值減少以 ramp 負值承載（sim 夾 0..10）；
        # 敵方已由上方 reduce_opp_pp 承接不重複
        if m.group(1) == "雙方":
            acts.append(_act("ramp", -_n(m.group(2))))
        elif m.group(1) not in ("敵方", "對手"):
            acts.append(_act("ramp", -_n(m.group(2))))
    if m := re.search(r"(?:使|讓)?(雙方|敵方|對手|自己|我方)?的?PP(?:最大值|上限)(?:\+|增加)" + _NUM, seg) or \
            re.search(r"(?:使|讓)?(雙方|敵方|對手|自己|我方)?(?:獲得|增加)" + _NUM + r"個PP(?:最大值|上限)", seg):
        _pp_emit("ramp", _n(m.group(2)), m.group(1))
    elif m := re.search(
            r"(?:使|讓)?(雙方|敵方|對手|自己|我方)?(?:的)?(?:回復|獲得)"
            + _NUM + r"(?:點|個)PP"
            r"|回復(雙方|敵方|對手|自己|我方)?的?" + _NUM + r"(?:點|個)PP"
            r"|(雙方|敵方|對手|自己|我方)?的?PP回復" + _NUM + r"點?"
            r"|回復(雙方|敵方|對手|自己|我方)?的?PP\s*" + _NUM + r"點"
            r"|(?:獲得|回復)PP\s*" + _NUM + r"點", seg):
        _side = m.group(1) or m.group(3) or m.group(5) or m.group(7)
        _val = (m.group(2) or m.group(4) or m.group(6)
                or m.group(8) or m.group(9))
        _pp_emit("restore_pp", _n(_val), _side)
    elif m := re.search(
            r"(?:使|讓)?(雙方|敵方|對手|自己|我方)?(?:的)?"
            r"(?:回復PP至最大值|PP回復至最大值|回復PP最大值)", seg):
        _pp_emit("restore_pp", 99, m.group(1))  # sim 截斷至 max_pp
    elif m := re.search(r"(雙方|敵方|自己|自己的)的PP(?:\+|增加)" + _NUM, seg):
        # 線A36 句式保留（g35 未涵蓋）
        _pp_emit("restore_pp", _n(m.group(2)), m.group(1))
    if re.search(r"PP減少|減少PP", seg) and not any(
            a["action_type"] in ("ramp", "reduce_opp_pp")
            for a in acts):
        # 裸 PP減少 是當回合或最大值不明，不臆測；原同段
        # 有抽牌時靜默遺失且不標 needs_llm
        needs_llm = True

    # Step34A/35A：EP/SEP 回復（sim 上限 2）；含中文
    # 進化點/超進化點與 EP回復N點/回復EPN點 語序
    # （原僅「回復N點EP」可解析，其餘標 needs_llm）
    # 線H25：敵方/雙方回復進化點原誤歸自己（side 遺失、
    # needs_llm=False 靜默反轉）；進化點+N/增加N/自己的
    # 進化點回復N點原未解析。逐筆解析並承載 side。
    for _ep_zh, _ep_en, _ep_type in (
            ("超進化點", "SEP", "gain_sep"),
            ("進化點", "EP", "gain_ep")):
        _neg = "(?<!超)" if _ep_zh == "進化點" else ""
        _neg_en = "(?<!S)" if _ep_en == "EP" else ""
        for m in re.finditer(
                r"(雙方|敵方|自己|自己的)?(?:使)?(雙方|敵方|自己|自己的)?"
                r"(?:回復|獲得)" + _NUM + r"點(?:" + _neg_en + _ep_en
                + r"|" + _neg + _ep_zh + r")"
                r"|(雙方|敵方|自己|自己的)?(?:的)?(?:" + _neg + _ep_zh
                + r"|" + _neg_en + _ep_en + r")(?:回復|增加|\+)"
                + _NUM + r"點?"
                r"|(?:回復|獲得)(?:" + _neg_en + _ep_en + r"|"
                + _neg + _ep_zh + r")" + _NUM + r"點", seg):
            _side = m.group(2) or m.group(1) or m.group(4)
            _val = _n(m.group(3) or m.group(5) or m.group(6))
            if _side == "雙方":
                acts.append(_act(_ep_type, _val))
                acts.append(_act(_ep_type, _val, side="opp"))
            elif _side == "敵方":
                acts.append(_act(_ep_type, _val, side="opp"))
            else:
                acts.append(_act(_ep_type, _val))
        # 線H27：失去進化點原無解析（同段有抽牌時靜默遺失
        # 且不標 needs_llm）；sim gain_ep 負 value 扣減下限0，
        # 以負值+side 承載。回復至上限比照 restore_pp 99 截斷。
        for m in re.finditer(
                r"(雙方|敵方|自己|自己的)?(?:使)?(雙方|敵方|自己|自己的)?"
                r"失去" + _NUM + r"點(?:" + _neg_en + _ep_en
                + r"|" + _neg + _ep_zh + r")"
                r"|(雙方|敵方|自己|自己的)?(?:的)?(?:" + _neg + _ep_zh
                + r"|" + _neg_en + _ep_en + r")(?:減少|\-)"
                + _NUM + r"點?"
                r"|失去(?:" + _neg_en + _ep_en + r"|"
                + _neg + _ep_zh + r")" + _NUM + r"點", seg):
            _side = m.group(2) or m.group(1) or m.group(4)
            _val = _n(m.group(3) or m.group(5) or m.group(6))
            if _side == "雙方":
                acts.append(_act(_ep_type, -_val))
                acts.append(_act(_ep_type, -_val, side="opp"))
            elif _side == "敵方":
                acts.append(_act(_ep_type, -_val, side="opp"))
            else:
                acts.append(_act(_ep_type, -_val))
        _full = re.search(
            r"(雙方|敵方|自己|自己的)?(?:使)?(雙方|敵方|自己|自己的)?"
            r"(?:的)?(?:" + _neg + _ep_zh + r"|" + _neg_en + _ep_en
            + r")回復至(?:上限|最大值)"
            r"|(雙方|敵方|自己|自己的)?(?:使)?(雙方|敵方|自己|自己的)?"
            r"回復(?:" + _neg + _ep_zh + r"|" + _neg_en + _ep_en
            + r")至(?:上限|最大值)", seg)
        _to_n = None if _full else re.search(
            r"(雙方|敵方|自己|自己的)?(?:使)?(雙方|敵方|自己|自己的)?"
            r"(?:的)?(?:" + _neg + _ep_zh + r"|" + _neg_en + _ep_en
            + r")回復至" + _NUM + r"點", seg)
        if _full or (_to_n and _n(_to_n.group(3)) >= 2):
            _m = _full or _to_n
            _side = (_m.group(2) or _m.group(1)
                     or (_m.group(4) if _full else None)
                     or (_m.group(3) if _full else None))
            if _side == "雙方":
                acts.append(_act(_ep_type, 99))
                acts.append(_act(_ep_type, 99, side="opp"))
            elif _side == "敵方":
                acts.append(_act(_ep_type, 99, side="opp"))
            else:
                acts.append(_act(_ep_type, 99))
        elif _to_n:
            # 回復至上限(2)才與 gain 截斷等價；至1點以下
            # 無 set-to 承載，明示 needs_llm 不靜默灌滿
            needs_llm = True

    # --- 增益/減益 ---
    # 線D29：關鍵字/攻防過濾片語（具有【守護】的/攻擊力3以下
    # 的）原在增益目標前整段無解析或過濾遺失；sim eligible
    # 已支援 filter_keyword/filter_atk_*/filter_hp_*。
    _QF = (r"(?:(?:具有|擁有)【?(?:" + "|".join(_KEYWORD_ZH)
           + r")】?的|(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)的"
           # 線D30：已進化/未進化限定原整段無解析或過濾遺失；
           # sim eligible 已支援 filter_evolved
           r"|(?:已進化|進化後|未進化|進化前)的)?")
    def _qual_kwargs(text):
        _q = _tutor_qualifier_kwargs(text)
        _out = {k: v for k, v in _q.items()
                if k in ("filter_keyword", "filter_atk_min",
                         "filter_atk_max", "filter_hp_min",
                         "filter_hp_max")}
        if re.search(r"(?:已進化|進化後)的", text):
            _out["filter_evolved"] = 1
        elif re.search(r"(?:未進化|進化前)的", text):
            _out["filter_evolved"] = 0
        return _out
    def _cost_lb_kwargs(seg_, start):
        # 線D30：費用限定在數量/全體前（費用5以上的1個自己的
        # 從者/自己的從者全體）原過濾靜默遺失；只取緊貼句式
        # 前的費用片語，不跨子句
        _pre = seg_[max(0, start - 16):start]
        _m = re.search(r"((?:原始消費|原始費用|費用|消費)"
                       r"(?:介於\d+(?:至|到)\d+"
                       r"|(?:為|等於|恰好為?|在)?"
                       r"(?:(?:未滿|不滿|小於|超過|大於|不高於|"
                       r"不低於|至多|至少)\d+"
                       r"|\d+(?:或)?(?:以下|以上|未滿|不滿|超過"
                       r"|至\d+|到\d+)?))的?)$", _pre)
        return _filter_cost_kwargs(_m.group(1)) if _m else {}
    buff_found = any(a["action_type"].startswith("buff") for a in acts)
    # 線F15：手牌/牌庫從者增益先行解析（原落入 buff_self，
    # 把全手牌/牌庫增益誤作自身增益）；sim 已有對應動作。
    # 線C24：隨機1張/N張手牌從者原誤作全手牌或未解析，
    # 以 buff_hand_follower+target_count 承載張數（sim 近似選擇）
    if m := re.search(r"(?:隨機1張(敵方|自己|自己的)?手牌中(?:的)?"
                      r"|(敵方|自己|自己的)?手牌中(?:的)?([2-9])張)"
                      r"[^。；;]*?從者卡?[^。；;]*?([+-]\d+)/([+-]?\d+)", seg):
        acts.append(_act(
            "buff_hand_follower" if m.group(3)
            else "buff_hand_follower_single",
            int(m.group(4)), int(m.group(5)), duration=duration,
            target_count=int(m.group(3) or 1),
            side="opp" if "敵方" in (m.group(1), m.group(2)) else ""))
        buff_found = True
    elif m := re.search(r"(?:指定)?1張(敵方|自己|自己的)?手牌中(?:的)?"
                      r"[^。；;]*?從者卡?[^。；;]*?([+-]?\d+)/([+-]\d+)", seg) or \
            re.search(r"(?:自己|自己的)?手牌中(?:的)?(?:1張|指定1張)"
                      r"[^。；;]*?從者卡?[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        # 線D29：「1張自己手牌中」語序原誤作全手牌增益
        _g = m.groups()
        _side = _g[0] if len(_g) == 3 else ""
        _v, _sv = (_g[1], _g[2]) if len(_g) == 3 else _g
        acts.append(_act("buff_hand_follower_single",
                         int(_v), int(_sv), duration=duration,
                         side="opp" if _side == "敵方" else ""))
        buff_found = True
    elif m := re.search(r"(雙方|敵方|自己|自己的)?(?:的)?手牌中?(?:的)?(?:全部|所有)?"
                        r"(?:自己的|我方)?" + _CF + _CLASS_PAT + r"?從者卡?"
                        r"[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        # 線A26：全部/所有前置原誤歸場上全體；敵方手牌原誤加自己
        # 線D29：雙方手牌原只加自己；職業/費用限定原整段無解析
        for _sd in (("", "opp") if m.group(1) == "雙方"
                    else ("opp" if m.group(1) == "敵方" else "",)):
            acts.append(_act("buff_hand_follower",
                             int(m.group(2)), int(m.group(3)),
                             duration=duration, side=_sd,
                             **_filter_cost_kwargs(m.group(0)),
                             **_class_filter_kwargs(m.group(0))))
        buff_found = True
    if m := re.search(r"(雙方|敵方|自己|自己的)?(?:的)?牌庫中?(?:的)?(?:全部|所有)?"
                      r"(?:自己的|我方)?" + _CF + _CLASS_PAT + r"?從者卡?"
                      r"[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        for _sd in (("", "opp") if m.group(1) == "雙方"
                    else ("opp" if m.group(1) == "敵方" else "",)):
            acts.append(_act("buff_deck_followers",
                             int(m.group(2)), int(m.group(3)),
                             duration=duration, side=_sd,
                             **_filter_cost_kwargs(m.group(0)),
                             **_class_filter_kwargs(m.group(0))))
        buff_found = True
    # 線F19：手牌/牌庫單軸增益（原誤歸 buff_self/未解析）
    # 線C24：手牌/牌庫雙軸單寫（攻擊力+X、生命值+Y）原丟第二軸；
    # N張/隨機1張單軸原誤歸自身/全手牌
    _DUAL = r"(攻擊力|生命值)([+-]\d+)(?:[、與和](攻擊力|生命值)([+-]\d+))?"
    def _dual_vals(m, i):
        _a = _h = 0
        for _ax, _vv in ((m.group(i), m.group(i + 1)),
                         (m.group(i + 2), m.group(i + 3))):
            if _vv:
                if _ax == "攻擊力":
                    _a += int(_vv)
                else:
                    _h += int(_vv)
        return _a, _h
    if m := re.search(r"(?:隨機1張(敵方|自己|自己的)?手牌中(?:的)?"
                      r"|(敵方|自己|自己的)?手牌中(?:的)?([2-9])張)"
                      r"[^。；;]*?從者卡?[^。；;]*?" + _DUAL, seg):
        _a, _h = _dual_vals(m, 4)
        acts.append(_act(
            "buff_hand_follower" if m.group(3)
            else "buff_hand_follower_single", _a, _h,
            duration=duration, target_count=int(m.group(3) or 1),
            side="opp" if "敵方" in (m.group(1), m.group(2)) else ""))
        buff_found = True
    elif m := re.search(r"(?:指定)?1張(敵方|自己|自己的)?手牌中(?:的)?"
                      r"[^。；;]*?從者卡?[^。；;]*?" + _DUAL, seg) or \
            re.search(r"(?:自己|自己的)?手牌中(?:的)?(?:1張|指定1張)"
                      r"[^。；;]*?從者卡?[^。；;]*?" + _DUAL, seg):
        _off = 2 if len(m.groups()) == 5 else 1
        _a, _h = _dual_vals(m, _off)
        acts.append(_act("buff_hand_follower_single", _a, _h,
                         duration=duration,
                         side="opp" if m.group(1) == "敵方"
                         and _off == 2 else ""))
        buff_found = True
    elif m := re.search(r"(雙方|敵方|自己|自己的)?(?:的)?手牌中?(?:的)?(?:全部|所有)?"
                        r"(?:自己的|我方)?" + _CF + _CLASS_PAT + r"?從者卡?"
                        r"[^。；;]*?" + _DUAL, seg):
        _a, _h = _dual_vals(m, 2)
        for _sd in (("", "opp") if m.group(1) == "雙方"
                    else ("opp" if m.group(1) == "敵方" else "",)):
            acts.append(_act("buff_hand_follower", _a, _h,
                             duration=duration, side=_sd,
                             **_filter_cost_kwargs(m.group(0)),
                             **_class_filter_kwargs(m.group(0))))
        buff_found = True
    if m := re.search(r"(雙方|敵方|自己|自己的)?(?:的)?牌庫中?(?:的)?(?:全部|所有)?"
                      r"(?:自己的|我方)?" + _CF + _CLASS_PAT + r"?從者卡?"
                      r"[^。；;]*?" + _DUAL, seg):
        _a, _h = _dual_vals(m, 2)
        for _sd in (("", "opp") if m.group(1) == "雙方"
                    else ("opp" if m.group(1) == "敵方" else "",)):
            acts.append(_act("buff_deck_followers", _a, _h,
                             duration=duration, side=_sd,
                             **_filter_cost_kwargs(m.group(0)),
                             **_class_filter_kwargs(m.group(0))))
        buff_found = True
    for m in re.finditer(
            r"(?<!其他)" + _QF + r"(?:自己全體從者|自己的全體從者|所有自己的從者|全體自己的從者|全體我方從者|每(?:1)?個自己的從者|每(?:1)?個我方從者|自己戰場上的從者全體|自己的戰場上的從者全體|自己場上的從者全體|我方戰場上的從者全體|我方場上的從者全體|(?<!手牌中)(?<!牌庫中)(?<!手牌中的)(?<!牌庫中的)自己的從者卡全體|(?<!手牌中)(?<!牌庫中)(?<!手牌中的)(?<!牌庫中的)我方從者卡全體|"
            r"自己的從者全體|我方全體從者|我方從者全體|"
            r"全部自己的從者|全部我方從者|自己的全部從者|"
            r"自己的所有從者|我方全部從者|我方所有從者|"
            r"所有我方從者|我方的全體從者|我方全體的從者|"
            r"自己的" + _CLASS_PAT + r"從者全體|"
            r"自己的全體" + _CLASS_PAT + r"從者)"
            r"[^。；;]*?([+-]?\d+)/\+(\d+)", seg):
        # 線A26：自己的全部/我方全部原誤歸雙方全體；職業限定
        # 全體原誤歸自身，帶 filter_class_id
        # 線D29：我方的全體原誤歸雙方全體、我方全體的原無解析；
        # 關鍵字/攻防過濾全體原遺失；0/+N 原無解析
        acts.append(_act("buff_all_ally", m.group(1), m.group(2),
                         target="all_my_followers", duration=duration,
                         **_cost_lb_kwargs(seg, m.start()),
                         **_class_filter_kwargs(m.group(0)),
                         **_qual_kwargs(m.group(0))))
        buff_found = True
    # Step34A：全體敵方/全體/其他我方/我方全體減益（原誤歸
    # buff_self 或 chosen ally，或未解析）
    for pat, tgt in (
            (_QF + r"(?:敵方全體" + _CLASS_PAT + r"?從者|所有敵方從者|全體敵方從者|每(?:1)?個敵方從者|敵方戰場上的從者全體|敵方場上的從者全體|敵方從者卡全體|"
             r"給予敵方全體從者|敵方從者全體|全部敵方從者|"
             r"敵方全部從者|敵方的全體從者|敵方所有從者|敵方的所有從者|"
             r"所有敵方的從者|敵方的從者全體|敵方全體的從者|"
             r"敵方" + _CLASS_PAT + r"從者全體)"
             r"[^。；;]*?([+-]?\d+)/([+-]\d+)", "all_opp_followers"),
            (r"(?:(?<!個)自己的其他" + _CLASS_PAT + r"?從者(?:全體)?"
             r"|(?<!個)其他自己的" + _CLASS_PAT + r"?從者"
             r"|自己戰場上其他" + _CLASS_PAT + r"?從者全體"
             # Step75：徒姬句式「自己戰場上全部的其他從者卡+2/+2」
             # 原落入 buff_self（自己戰場上...自己 匹配）
             r"|(?:使)?自己戰場上全部的其他" + _CLASS_PAT + r"?從者卡?"
             r"|(?:使)?自己戰場上的其他" + _CLASS_PAT + r"?從者卡?全部|其他(?:所有|全部)自己的從者)"
             r"[^。；;]*?([+-]?\d+)/([+-]\d+)", "all_other_my_followers"),
            (r"(?:(?<!個)其他所有從者|(?<!個)其他全體從者|所有其他從者|(?<!個)(?<!敵方的)(?<!敵方)其他從者全體)"
             r"[^。；;]*?([+-]?\d+)/([+-]\d+)", "all_other_followers"),
            (r"(?:(?<!敵方)(?<!自己的)(?<!其他)(?<!手牌中)(?<!牌庫中)(?<!的)所有從者|(?<!敵方)(?<!自己的)(?<!其他)(?<!我方)(?<!自己)(?<!的)全體從者|雙方全體從者|雙方從者全體|雙方全部從者|雙方的從者全體|雙方的全部從者|雙方的所有從者|雙方所有從者|(?:^|給予|賦予|使)從者全體|(?<!自己的)(?<!我方)(?<!敵方)(?<!的)每(?:1)?個從者|(?<!自己的)(?<!我方)(?<!敵方)(?<!的)(?<!手牌中)(?<!牌庫中)全部(?!自己|敵方|我方)從者)"
             r"[^。；;]*?([+-]?\d+)/([+-]\d+)", "all_followers"),
            (r"(?:自己的全體從者|自己全體從者|我方全體從者)"
             r"[^。；;，,並]*?-(\d+)/(-?)(\d+)", "all_my_followers")):
        if m := re.search(pat, seg):
            if tgt == "all_my_followers" and m.lastindex == 3:
                acts.append(_act("buff_follower", -int(m.group(1)),
                                 -int(m.group(3)) if m.group(2)
                                 else int(m.group(3)),
                                 target=tgt, duration=duration))
            elif tgt in ("all_my_followers", "all_other_my_followers") \
                    and int(m.group(1)) >= 0 and int(m.group(2)) >= 0:
                # Step70：其他從者排除自身（sim all_other_*）；
                # 職業限定（其他夜魔從者全體）帶 filter_class_id
                acts.append(_act("buff_all_ally", m.group(1), m.group(2),
                                 target=tgt, duration=duration,
                                 **_class_filter_kwargs(m.group(0))))
            else:
                # 線D29：敵方全體職業/關鍵字/攻防過濾原遺失
                acts.append(_act("buff_follower", int(m.group(1)),
                                 int(m.group(2)), target=tgt,
                                 duration=duration,
                                 **_class_filter_kwargs(m.group(0)),
                                 **_qual_kwargs(m.group(0))))
            buff_found = True
    # Step74：隨機增益（原誤作 chosen/全體）：給予隨機N個…、
    # 隨機N個…獲得、隨機自己的從者獲得（無個數=隨機1個）
    for m in re.finditer(
            r"(?:(?:給予|賦予)?隨機|隨機(?:給予|賦予))" + _NUM + r"個(敵方|自己的|我方)?"
            r"從者[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        tgt = ("random_my_follower" if m.group(2) in ("自己的", "我方")
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("buff_follower", int(m.group(3)),
                         int(m.group(4)), target=tgt,
                         target_count=_n(m.group(1)), duration=duration))
        buff_found = True
    if not buff_found and (m := re.search(
            r"隨機(?:的)?(敵方|自己的|我方)從者[^。；;]*?"
            r"([+-]?\d+)/([+-]\d+)", seg)):
        tgt = ("random_my_follower" if m.group(1) in ("自己的", "我方")
               else "random_opp_follower")
        acts.append(_act("buff_follower", int(m.group(2)),
                         int(m.group(3)), target=tgt, duration=duration))
        buff_found = True
    # 線F19：隨機單軸增減益（原誤歸 chosen/未解析）
    for m in re.finditer(
            r"(?:(?:給予|賦予)?隨機|隨機(?:給予|賦予))" + _NUM + r"個(敵方|自己的|我方)?"
            r"從者[^。；;]*?(攻擊力|生命值)([+-]\d+)"
            r"(?:、(攻擊力|生命值)([+-]\d+))?", seg):
        tgt = ("random_my_follower" if m.group(2) in ("自己的", "我方")
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        _v = int(m.group(4))
        _v2 = int(m.group(6)) if m.group(6) else 0
        acts.append(_act("buff_follower",
                         (_v if m.group(3) == "攻擊力" else 0)
                         + (_v2 if m.group(5) == "攻擊力" else 0),
                         (_v if m.group(3) == "生命值" else 0)
                         + (_v2 if m.group(5) == "生命值" else 0),
                         target=tgt, target_count=_n(m.group(1)),
                         duration=duration))
        buff_found = True
    if not buff_found and (m := re.search(
            r"隨機(?:的)?(敵方|自己的|我方)從者[^。；;]*?"
            r"(攻擊力|生命值)([+-]\d+)", seg)):
        tgt = ("random_my_follower" if m.group(1) in ("自己的", "我方")
               else "random_opp_follower")
        _v = int(m.group(3))
        acts.append(_act("buff_follower",
                         _v if m.group(2) == "攻擊力" else 0,
                         _v if m.group(2) == "生命值" else 0,
                         target=tgt, duration=duration))
        buff_found = True
    # 線C24：1個/隨機N個「其他」指定原誤作全體其他或未解析
    for m in re.finditer(
            r"(隨機)?([1-9])個其他(?:的)?(自己的|我方)?" + _CF + r"從者"
            r"[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        _my = m.group(3) in ("自己的", "我方")
        _tgt = (("random_other_my_follower" if _my
                 else "random_other_any_follower") if m.group(1)
                else ("chosen_other_my_follower" if _my
                      else "chosen_other_any_follower"))
        acts.append(_act("buff_follower", int(m.group(4)),
                         int(m.group(5)), target=_tgt,
                         target_count=int(m.group(2))
                         if int(m.group(2)) > 1 else None,
                         duration=duration,
                         **_filter_cost_kwargs(m.group(0))))
        buff_found = True
    for m in re.finditer(
            r"(隨機)?([1-9])個其他(?:的)?(自己的|我方)?" + _CF + r"從者"
            r"[^。；;]*?(攻擊力|生命值)([+-]\d+)"
            r"(?:[、與和](攻擊力|生命值)([+-]\d+))?", seg):
        _my = m.group(3) in ("自己的", "我方")
        _tgt = (("random_other_my_follower" if _my
                 else "random_other_any_follower") if m.group(1)
                else ("chosen_other_my_follower" if _my
                      else "chosen_other_any_follower"))
        _v, _v2 = int(m.group(5)), int(m.group(7) or 0)
        acts.append(_act(
            "buff_follower",
            (_v if m.group(4) == "攻擊力" else 0)
            + (_v2 if m.group(6) == "攻擊力" else 0),
            (_v if m.group(4) == "生命值" else 0)
            + (_v2 if m.group(6) == "生命值" else 0),
            target=_tgt,
            target_count=int(m.group(2))
            if int(m.group(2)) > 1 else None,
            duration=duration, **_filter_cost_kwargs(m.group(0))))
        buff_found = True
    # 自己的從者獲得+X/+Y（全體意涵，原誤歸 buff_self）
    if not buff_found and (m := re.search(
            r"(?<!1個)(?<!隨機)(?<!隨機給予)(?<!隨機賦予)自己的從者獲得\+(\d+)/\+(\d+)", seg)):
        acts.append(_act("buff_all_ally", m.group(1), m.group(2),
                         target="all_my_followers", duration=duration))
        buff_found = True
    for m in re.finditer(
            r"(?:(?<!隨機)(?<!每)(?<!隨機給予)(?<!隨機賦予)1個" + _QF + _CF + r"自己的" + _QF + _CF + _CLASS_PAT + r"?從者|自己的1個" + _CF
            + _CLASS_PAT + r"?從者|指定1個" + _QF + _CF + r"自己的" + _CF + _CLASS_PAT + r"?從者|我方的1個" + _CF + _CLASS_PAT + r"?從者|我方1個" + _CF + _CLASS_PAT + r"?從者|1個我方的" + _CF + _CLASS_PAT + r"?從者|其(?!他)|該從者)"
            r"[^。；;]*?([+-]?\d+)/\+(\d+)", seg):
        # 線JT255B/JV255聯集：指定N張自己戰場上的從者卡。使其+X/+Y
        # （10751310 靈魂調音）由下方張單位多指定承載 target_count，
        # 此處「其」單體版跳過防雙重增益。
        if m.group(0).startswith("其") and re.search(
                r"指定[1-9]張(?:自己|我方|敵方)(?:戰場上|場上)?的?從者卡?。"
                r"使其", seg):
            continue
        # 線A26：職業限定指定原誤歸自身
        # 線D29：關鍵字/攻防過濾指定、1個我方的原無解析
        acts.append(_act("buff_ally", m.group(1), m.group(2),
                         target="chosen_my_follower", duration=duration,
                         **_cost_lb_kwargs(seg, m.start()),
                         **_filter_cost_kwargs(m.group(0)),
                         **_class_filter_kwargs(m.group(0)),
                         **_qual_kwargs(m.group(0))))
        buff_found = True
    for m in re.finditer(r"(?:給予|使)(?:1個|指定1個|任一|任意1個|任意)" + _QF + _CF + r"從者"
                         r"[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        # Step72：任一從者指定增減益；線D29 過濾指定原無解析
        acts.append(_act("buff_follower", int(m.group(1)),
                         int(m.group(2)), target="chosen_any_follower",
                         duration=duration,
                         **_filter_cost_kwargs(m.group(0)),
                         **_qual_kwargs(m.group(0))))
        buff_found = True
    # 線F15：多指定增益（原2個自己的從者誤歸 buff_self、
    # 2個敵方丟 target_count、2個從者未解析）與1個我方從者
    # （原未解析且不標 needs_llm）。
    for m in re.finditer(
            r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)(?:指定)?(?:(自己的|我方|敵方)的?([2-9])個"
            r"|([2-9])個" + _CF + r"(自己的|我方|敵方)?的?)"
            + _CF + r"從者[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        # 線C24：陣營前置多指定原遺失陣營誤作任一
        _side = m.group(1) or m.group(4)
        acts.append(_act(
            "buff_ally" if _side in ("自己的", "我方")
            else "buff_follower",
            int(m.group(5)), int(m.group(6)),
            target=("chosen_my_follower"
                    if _side in ("自己的", "我方")
                    else "chosen_opp_follower" if _side == "敵方"
                    else "chosen_any_follower"),
            target_count=int(m.group(2) or m.group(3)),
            duration=duration,
            **_filter_cost_kwargs(m.group(0))))
        buff_found = True
    for m in re.finditer(
            r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)1個" + _CF + r"我方" + _CF
            + r"從者[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        acts.append(_act("buff_ally", int(m.group(1)),
                         int(m.group(2)),
                         target="chosen_my_follower",
                         duration=duration,
                         **_filter_cost_kwargs(m.group(0))))
        buff_found = True
    # 線D32：張單位指定/多指定（1張自己的從者卡原無解析、
    # 2張自己的原無解析；1張敵方原靠裸敵方句式）
    for m in re.finditer(
            # 線JT255B：指定2張自己戰場上的從者卡。使其+0/+1
            # （10751310）原張單位形不認「指定/自己戰場上的」，
            # 只剩「其」單體 buff 且 target_count 遺失。
            r"(?<!隨機)(?:指定)?([1-9])張(自己的|自己|我方|敵方)"
            r"(?:戰場上|場上)?的?從者卡"
            r"(?:。使其|[^。；;])*?([+-]?\d+)/([+-]\d+)", seg):
        _side = m.group(2)
        acts.append(_act(
            "buff_ally" if _side in ("自己的", "自己", "我方")
            else "buff_follower",
            int(m.group(3)), int(m.group(4)),
            target=("chosen_my_follower"
                    if _side in ("自己的", "自己", "我方")
                    else "chosen_opp_follower"),
            target_count=int(m.group(1))
            if int(m.group(1)) > 1 else None,
            duration=duration))
        buff_found = True
    # 減益（敵方/我方 -x/-y，含 -3/0）；Step34A 敵方正增益與
    # 我方指定減益（原誤歸 buff_self / 未解析）
    for m in re.finditer(r"(?:(?<!隨機)(?<!每)(?<!隨機給予)(?<!隨機賦予)1個" + _QF + _CF + r"敵方" + _CF + _CLASS_PAT + r"?從者|敵方的1個" + _CF + _CLASS_PAT + r"?從者|(?<!所有)(?<!全體)(?<!全部)(?<!1個)(?<!2個)(?<!3個)(?<!4個)(?<!5個)(?<!每個)(?<!每1個)(?<!張)敵方(?!從者全體|從者卡全體)" + _CF + _CLASS_PAT + r"?從者)[^。；;]*?([+-]?\d+)/([+-]\d+)", seg):
        # 線D29：敵方職業/關鍵字/攻防過濾指定原無解析或過濾遺失
        acts.append(_act("buff_follower", int(m.group(1)),
                         int(m.group(2)),
                         target="chosen_opp_follower", duration=duration,
                         **_filter_cost_kwargs(m.group(0)),
                         **_class_filter_kwargs(m.group(0)),
                         **_qual_kwargs(m.group(0))))
        buff_found = True
    for m in re.finditer(r"(?:(?<!隨機)(?<!隨機給予)(?<!隨機賦予)1個" + _CF + r"自己的" + _CF + r"從者|自己的1個" + _CF
                         + r"從者)[^。；;，,並]*?-(\d+)/(-?)(\d+)", seg):
        acts.append(_act("buff_follower", -int(m.group(1)),
                         -int(m.group(3)) if m.group(2) else int(m.group(3)),
                         target="chosen_my_follower", duration=duration,
                         **_filter_cost_kwargs(m.group(0))))
        buff_found = True
    if True:
        # 線A26：自身增益與指定/全體增益並列時原被 buff_found
        # 擋下遺失；自己(?!的) 避免吃到自己的從者
        for m in re.finditer(r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡|自己(?!的|手牌|牌庫|戰場|場上))[^。；;，,]*?\+(\d+)/\+(\d+)", seg):
            acts.append(_act("buff_self", m.group(1), m.group(2),
                             target="self", duration=duration))
            buff_found = True
        # 線F19/A26：自身減益（並列其他增益時亦不遺失）
        for m in re.finditer(
                r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡)[^。；;，,]*?-(\d+)/(-?)(\d+)",
                seg):
            acts.append(_act(
                "buff_self", -int(m.group(1)),
                -int(m.group(3)) if m.group(2) else int(m.group(3)),
                target="self", duration=duration))
            buff_found = True
    if not buff_found and (m := re.search(r"獲得\+(\d+)/\+(\d+)", seg)):
        acts.append(_act("buff_self", m.group(1), m.group(2), target="self",
                         duration=duration))
        buff_found = True
    if True:
        # 線D29：單軸與雙軸/全體並列時原被 buff_found 擋下遺失
        # （自身攻擊力+2，給予全體+1/+1）；下方以既有 acts 去重
        # 單軸增益/減益：攻擊力±X / 生命值±X
        # 線F19：雙軸單寫（攻擊力+X、生命值+Y）合併不丟軸；
        # 全體語序/敵方正增益/任一指定/多指定/獲得+X攻擊力/
        # 攻擊力與生命值+X 原未解析或誤歸。
        _ALLMY = _QF + (r"(?<!其他)(?:自己全體從者|自己的全體從者|我方全體從者|全體自己的從者|全體我方從者|每(?:1)?個自己的從者|每(?:1)?個我方從者|自己戰場上的從者全體|自己的戰場上的從者全體|自己場上的從者全體|我方戰場上的從者全體|我方場上的從者全體|(?<!手牌中)(?<!牌庫中)(?<!手牌中的)(?<!牌庫中的)自己的從者卡全體|(?<!手牌中)(?<!牌庫中)(?<!手牌中的)(?<!牌庫中的)我方從者卡全體|"
                  r"自己的從者全體|我方從者全體|全部自己的從者|"
                  r"全部我方從者|所有自己的從者|所有我方從者|"
                  r"自己的全部從者|自己的所有從者|我方全部從者|"
                  r"我方所有從者|我方的全體從者|我方全體的從者|"
                  r"自己的" + _CLASS_PAT + r"從者全體|"
                  r"自己的全體" + _CLASS_PAT + r"從者)")
        _ALLOPP = _QF + (r"(?:敵方全體" + _CLASS_PAT + r"?從者|所有敵方從者|全體敵方從者|每(?:1)?個敵方從者|敵方戰場上的從者全體|敵方場上的從者全體|敵方從者卡全體|"
                   r"敵方從者全體|全部敵方從者|敵方全部從者|"
                   r"敵方的全體從者|敵方所有從者|敵方的所有從者|敵方的從者全體|"
                   r"敵方全體的從者|敵方" + _CLASS_PAT + r"從者全體)")
        _CHMY = (r"(?<!隨機)(?<!每)(?<!隨機給予)(?<!隨機賦予)(?:1個" + _QF + _CF + r"自己的" + _CF
                 + _CLASS_PAT + r"?從者|"
                 r"指定1個" + _QF + _CF + r"自己的" + _CF + _CLASS_PAT
                 + r"?從者|1個" + _CF + r"我方" + _CF + r"從者|"
                 r"自己的1個" + _CF + _CLASS_PAT + r"?從者|"
                 r"我方的1個" + _CF + _CLASS_PAT + r"?從者|"
                 r"我方1個" + _CF + _CLASS_PAT + r"?從者)")
        _entries = []
        for m in re.finditer(
                r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)(?:指定)?(?:(自己的|我方|敵方)的?([2-9])個"
                r"|([2-9])個(自己的|我方|敵方)?)從者"
                r"[^。；;]*?(攻擊力|生命值)([+-]\d+)"
                r"(?:[、與和](攻擊力|生命值)([+-]\d+))?", seg):
            # 線A26：多指定雙軸單寫原丟第二軸；線C24 陣營前置
            _side = m.group(1) or m.group(4)
            _v = int(m.group(6))
            _v2 = int(m.group(8)) if m.group(8) else 0
            _entries.append((
                "buff_ally" if _side in ("自己的", "我方")
                else "buff_follower",
                "chosen_my_follower" if _side in ("自己的", "我方")
                else "chosen_opp_follower" if _side == "敵方"
                else "chosen_any_follower",
                (_v if m.group(5) == "攻擊力" else 0)
                + (_v2 if m.group(7) == "攻擊力" else 0),
                (_v if m.group(5) == "生命值" else 0)
                + (_v2 if m.group(7) == "生命值" else 0),
                m.start(), m.end(),
                int(m.group(2) or m.group(3))))
        single = [
            (_ALLMY + r"[^。；;]*?攻擊力(?:與|和|及|/)生命值(?:各)?([+-]\d+)",
             "buff_all_ally", "all_my_followers", 1, 1),
            (_ALLMY + r"[^。；;]*?攻擊力([+-]\d+)",
             "buff_all_ally", "all_my_followers", 1, 0),
            (_ALLMY + r"[^。；;]*?生命值([+-]\d+)",
             "buff_all_ally", "all_my_followers", 0, 1),
            (_CHMY + r"[^。；;]*?攻擊力(?:與|和|及|/)生命值(?:各)?([+-]\d+)",
             "buff_ally", "chosen_my_follower", 1, 1),
            (_CHMY + r"[^。；;]*?攻擊力([+-]\d+)",
             "buff_ally", "chosen_my_follower", 1, 0),
            (_CHMY + r"[^。；;]*?生命值([+-]\d+)",
             "buff_ally", "chosen_my_follower", 0, 1),
            (_CHMY + r"[^。；;]*?\+(\d+)攻擊力",
             "buff_ally", "chosen_my_follower", 1, 0),
            (_CHMY + r"[^。；;]*?\+(\d+)生命值",
             "buff_ally", "chosen_my_follower", 0, 1),
            (r"(?<!隨機)(?<!每)(?<!隨機給予)(?<!隨機賦予)1個敵方從者[^。；;]*?攻擊力([+-]\d+)",
             "buff_follower", "chosen_opp_follower", 1, 0),
            (r"(?<!隨機)(?<!每)(?<!隨機給予)(?<!隨機賦予)1個敵方從者[^。；;]*?生命值([+-]\d+)",
             "buff_follower", "chosen_opp_follower", 0, 1),
            (r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)(?:給予|使)(?:1個|任一|任意1個|任意)從者[^。；;]*?攻擊力([+-]\d+)",
             "buff_follower", "chosen_any_follower", 1, 0),
            (r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)(?:給予|使)(?:1個|任一|任意1個|任意)從者[^。；;]*?生命值([+-]\d+)",
             "buff_follower", "chosen_any_follower", 0, 1),
            (r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡|自己(?!的|手牌|牌庫|戰場|場上))[^。；;]*?攻擊力(?:與|和|及|/)生命值(?:各)?([+-]\d+)",
             "buff_self", "self", 1, 1),
            (r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡|自己(?!的|手牌|牌庫|戰場|場上))[^。；;]*?攻擊力([+-]\d+)",
             "buff_self", "self", 1, 0),
            (r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡|自己(?!的|手牌|牌庫|戰場|場上))[^。；;]*?生命值([+-]\d+)",
             "buff_self", "self", 0, 1),
            (r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡|自己(?!的|手牌|牌庫|戰場|場上))[^。；;]*?\+(\d+)攻擊力",
             "buff_self", "self", 1, 0),
            (r"(?:自身|此從者|這張從者卡|這張卡片|這張卡|此卡片|此卡|自己(?!的|手牌|牌庫|戰場|場上))[^。；;]*?\+(\d+)生命值",
             "buff_self", "self", 0, 1),
            (_ALLOPP + r"[^。；;]*?攻擊力(?:與|和|及|/)生命值(?:各)?([+-]\d+)",
             "buff_follower", "all_opp_followers", 1, 1),
            (_ALLOPP + r"[^。；;]*?攻擊力([+-]\d+)",
             "buff_follower", "all_opp_followers", 1, 0),
            (_ALLOPP + r"[^。；;]*?生命值([+-]\d+)",
             "buff_follower", "all_opp_followers", 0, 1),
            # 線A26：敵方/自己全體單軸原另生 all_followers 重複
            (r"(?:雙方全體從者|雙方從者全體|雙方全部從者|雙方的從者全體|雙方的全部從者|雙方的所有從者|"
             r"(?<!敵方)(?<!自己的)(?<!我方)(?<!其他)(?<!的)(?<!手牌中)(?<!牌庫中)所有從者|"
             r"(?<!敵方)(?<!自己的)(?<!我方)(?<!其他)(?<!的)全體從者|"
             r"(?<!自己的)(?<!我方)(?<!敵方)(?<!的)(?<!手牌中)(?<!牌庫中)全部(?!自己|敵方|我方)從者|(?:^|給予|賦予|使)從者全體|(?<!自己的)(?<!我方)(?<!敵方)(?<!的)每(?:1)?個從者)"
             r"[^。；;]*?攻擊力([+-]\d+)",
             "buff_follower", "all_followers", 1, 0),
            (r"(?:雙方全體從者|雙方從者全體|雙方全部從者|雙方的從者全體|雙方的全部從者|雙方的所有從者|"
             r"(?<!敵方)(?<!自己的)(?<!我方)(?<!其他)(?<!的)(?<!手牌中)(?<!牌庫中)所有從者|"
             r"(?<!敵方)(?<!自己的)(?<!我方)(?<!其他)(?<!的)全體從者|"
             r"(?<!自己的)(?<!我方)(?<!敵方)(?<!的)(?<!手牌中)(?<!牌庫中)全部(?!自己|敵方|我方)從者|(?:^|給予|賦予|使)從者全體|(?<!自己的)(?<!我方)(?<!敵方)(?<!的)每(?:1)?個從者)"
             r"[^。；;]*?生命值([+-]\d+)",
             "buff_follower", "all_followers", 0, 1),
            (r"(?:自己的其他從者全體|其他自己的從者全體|其他(?:所有|全部)自己的從者|"
             r"(?<!個)自己的其他從者|(?<!個)其他自己的從者)"
             r"[^。；;]*?攻擊力([+-]\d+)",
             "buff_all_ally", "all_other_my_followers", 1, 0),
            (r"(?:自己的其他從者全體|其他自己的從者全體|其他(?:所有|全部)自己的從者|"
             r"(?<!個)自己的其他從者|(?<!個)其他自己的從者)"
             r"[^。；;]*?生命值([+-]\d+)",
             "buff_all_ally", "all_other_my_followers", 0, 1),
            # 線C24：+N攻擊力/+N生命值全體與敵方指定、陣營前置
            # 敵方指定、其他全體單軸原未解析
            (_ALLMY + r"[^。；;]*?\+(\d+)攻擊力",
             "buff_all_ally", "all_my_followers", 1, 0),
            (_ALLMY + r"[^。；;]*?\+(\d+)生命值",
             "buff_all_ally", "all_my_followers", 0, 1),
            (_ALLOPP + r"[^。；;]*?([+-]\d+)攻擊力",
             "buff_follower", "all_opp_followers", 1, 0),
            (_ALLOPP + r"[^。；;]*?([+-]\d+)生命值",
             "buff_follower", "all_opp_followers", 0, 1),
            (r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)(?:1個敵方從者|敵方的1個從者)"
             r"[^。；;]*?([+-]\d+)攻擊力",
             "buff_follower", "chosen_opp_follower", 1, 0),
            (r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)(?:1個敵方從者|敵方的1個從者)"
             r"[^。；;]*?([+-]\d+)生命值",
             "buff_follower", "chosen_opp_follower", 0, 1),
            (r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)敵方的1個從者[^。；;]*?攻擊力([+-]\d+)",
             "buff_follower", "chosen_opp_follower", 1, 0),
            (r"(?<!隨機)(?<!隨機給予)(?<!隨機賦予)敵方的1個從者[^。；;]*?生命值([+-]\d+)",
             "buff_follower", "chosen_opp_follower", 0, 1),
            (r"(?:(?<!個)其他所有從者|(?<!個)其他全體從者|"
             r"所有其他從者|(?<!敵方的)(?<!敵方)其他從者全體)[^。；;]*?攻擊力([+-]\d+)",
             "buff_follower", "all_other_followers", 1, 0),
            (r"(?:(?<!個)其他所有從者|(?<!個)其他全體從者|"
             r"所有其他從者|(?<!敵方的)(?<!敵方)其他從者全體)[^。；;]*?生命值([+-]\d+)",
             "buff_follower", "all_other_followers", 0, 1),
        ]
        if not _entries:
            for pat, atype, tgt, _as, _hs in single:
                if m := re.search(pat, seg):
                    v = int(m.group(1))
                    _entries.append((atype, tgt, v * _as, v * _hs,
                                     m.start(), m.end(), None))
        # 線C24：攻擊力與生命值+N 的生命值軸已被雙軸條目涵蓋，
        # 同終點的純生命值條目丟棄（攻擊力+X與生命值+Y 則保留合併）
        _entries = [_e for _e in _entries if not (
            _e[2] == 0 and _e[3] != 0 and any(
                _o is not _e and _o[1] == _e[1] and _o[5] == _e[5]
                and _o[2] != 0 and _o[3] == _e[3]
                for _o in _entries))]
        _merged = []
        for _e in sorted(_entries, key=lambda x: x[4]):
            if _merged and _merged[-1][0] == _e[0] \
                    and _merged[-1][1] == _e[1] \
                    and _merged[-1][6] == _e[6] \
                    and not re.search(r"給予|指定|隨機",
                                      seg[_merged[-1][5]:_e[4]]):
                _p = _merged[-1]
                _merged[-1] = (_p[0], _p[1], _p[2] + _e[2],
                               _p[3] + _e[3], _p[4], _e[5], _p[6])
            else:
                _merged.append(_e)
        for atype, tgt, _atk, _hp, _st, _en, _cnt in _merged:
            if re.search(r"[，,](?:給予|賦予|使|指定)",
                         seg[_st:_en]):
                continue
            if any(a["action_type"] == atype
                   and a.get("target") == tgt
                   and a.get("value") == _atk
                   and a.get("secondary_value") == _hp
                   and a.get("target_count") == _cnt
                   for a in acts):
                continue
            _kw = {"target": tgt, "duration": duration,
                   **_cost_lb_kwargs(seg, _st),
                   **_filter_cost_kwargs(seg[_st:_en]),
                   **_class_filter_kwargs(seg[_st:_en]),
                   **_qual_kwargs(seg[_st:_en])}
            if _cnt:
                _kw["target_count"] = _cnt
            acts.append(_act(atype, _atk, _hp, **_kw))
            buff_found = True

    # 線D30：無 sim 承載的增益句式原靜默遺失（needs=False）：
    # 敵方其他全體/指定增益、護符增益、主戰者攻擊力增益，
    # 明示 needs_llm 不臆測（線E30：窄化至增益語境，關鍵字
    # 授予/移除其他敵方已承載，不再誤標；線D33：等同於…
    # 的攻擊力/生命值、+X/+X 無承載亦明示）
    if re.search(r"(?:敵方的?其他從者全體|其他敵方從者全體"
                 r"|其他(?:所有|全部)敵方從者"
                 r"|[1-9]個其他(?:的)?敵方從者)"
                 r"[^。；;]*?(?:[+-]\d+/[+-]\d+|攻擊力[+-]\d+"
                 r"|生命值[+-]\d+)"
                 r"|(?:[1-9]個)?(?:自己的|敵方|我方)?護符"
                 r"[^。；;]*?(?:[+-]\d+/[+-]\d+|攻擊力[+-]\d+"
                 r"|生命值[+-]\d+)"
                 r"|(?:自己|敵方|我方)?主戰者[^。；;]*?攻擊力[+-]\d+"
                 r"|等同於[^。；;]*?(?:攻擊力|生命值)",
                 seg) or (not var_src
                          and re.search(r"[+-]X/[+-]X", seg)):
        # 線AU254：+X/+X 已由變量增益承載，不再誤標 partial；
        # X 來源未解析時仍明示 needs_llm
        needs_llm = True

    # --- 複製（先於召喚，避免「召喚複製」被當一般召喚）---
    copied = False
    # 線C21：複製落場陣營（原「在敵方戰場上召喚複製」落自己場）
    _copy_side = "opp" if re.search(
        r"(?:在|到)敵方(?:戰場|場)上[^。；;]*複製"
        r"|複製[^。；;]*(?:到|至)敵方(?:戰場|場)上", seg) else ""
    if m := re.search(r"召喚" + _NUM + r"[個張]與(自己的|敵方)從者相同能力的複製",
                      seg):
        # 未指定複製對象：隨機近似（determinized rng）；張數原忽略
        acts.append(_act(
            "copy_follower", _n(m.group(1)),
            target="random_my_follower" if m.group(2) == "自己的"
            else "random_opp_follower", side=_copy_side))
        copied = True
    elif m := re.search(r"(隨機)?複製(?:指定)?" + _NUM + r"個" + _CF
                        + r"自己的" + _CF + r"從者", seg) or re.search(
            r"(隨機)?複製自己的" + _NUM + r"個" + _CF + r"從者", seg):
        # 線C21：隨機複製原誤作指定
        acts.append(_act("copy_follower", _n(m.group(2)),
                         target="random_my_follower" if m.group(1)
                         else "chosen_my_follower", side=_copy_side,
                         **_filter_cost_kwargs(m.group(0))))
        copied = True
    if re.search(r"將其加入(?:自己的)?手牌", seg):
        # Step34A：破壞並將其加入手牌近似複製指定敵方原卡
        acts.append(_act("copy_to_hand", 1, target="chosen_opp_follower"))
        copied = True
    if m := re.search(r"將(?:此卡|這張卡)的複製" + _NUM
                      + r"張加入(?:自己的)?手牌", seg) or re.search(
            r"複製" + _NUM + r"張(?:此卡|這張卡)加入(?:自己的)?手牌", seg):
        acts.append(_act("copy_to_hand", _n(m.group(1)), source="copy_self"))
        copied = True
    elif re.search(r"將(?:此卡|這張卡)的複製加入(?:自己的)?手牌"
                   r"|將(?:此卡|這張卡)複製到手牌"
                   r"|複製(?:此卡|這張卡)[，,]?加入(?:自己的)?手牌", seg):
        acts.append(_act("copy_to_hand", 1, source="copy_self"))
        copied = True
    # 線C21：隨機複製敵方手牌/牌組入手（sim 動作既有，compile
    # 原無句式）；無「隨機」指定語意不明，維持 needs_llm 不猜
    if m := re.search(r"隨機複製敵方(手牌|牌組|牌堆)(?:中)?(?:的)?"
                      + _NUM + r"張", seg) or re.search(
            r"隨機複製" + _NUM + r"張敵方(手牌|牌組|牌堆)", seg):
        _src, _cnt = ((m.group(1), m.group(2)) if m.group(1) in
                      ("手牌", "牌組", "牌堆")
                      else (m.group(2), m.group(1)))
        acts.append(_act("copy_opp_hand_to_hand" if _src == "手牌"
                         else "copy_opp_deck_to_hand", _n(_cnt)))
        copied = True
    # 線JS2b：將自己手牌中由左數來的N張各複製1張入手
    # （捨棄後以剩餘手牌左起快照，sim copy_leftmost_hand）。
    if m := re.search(r"(?:將)?自己手牌中由左數來的" + _NUM
                      + r"張卡片各複製1張[^。；;]*加入"
                      r"(?:自己的)?手牌", seg) or re.search(
            r"(?:將)?自己手牌中由左數來的" + _NUM
            + r"張卡片各複製1張[^。；;]*增加到自己的手牌中", seg):
        acts.append(_act("copy_leftmost_hand", _n(m.group(1))))
        copied = True
    # Step72：複製敵方/自身/複製加入手牌
    if m := re.search(r"(隨機)?複製(?:指定)?" + _NUM + r"個" + _CF
                      + r"敵方" + _CF + r"從者", seg) or re.search(
            r"(隨機)?複製敵方的" + _NUM + r"個" + _CF + r"從者", seg):
        acts.append(_act("copy_follower", _n(m.group(2)),
                         target="random_opp_follower" if m.group(1)
                         else "chosen_opp_follower", side=_copy_side,
                         **_filter_cost_kwargs(m.group(0))))
        copied = True
    # 線H23：召喚N張與此卡相同能力的複製（張/此卡原漏解析）
    if m := re.search(r"召喚" + _NUM
                      + r"[個張]與(?:此從者|此卡|自身|這張卡片|這張卡)"
                      r"相同能力的複製", seg):
        # 線C21：張數原忽略（召喚2個只複製1）
        acts.append(_act("copy_follower", _n(m.group(1)), target="self",
                         side=_copy_side))
        copied = True
    elif m := re.search(
            r"(?:將(?:此從者|此卡|這張卡)(?:的)?複製" + _NUM
            + r"[張個]召喚|召喚" + _NUM + r"[張個](?:此從者|此卡|這張卡)的複製"
            r"|將(?:此從者|此卡|這張卡)的複製召喚"
            r"|召喚(?:此從者|此卡|這張卡)的複製"
            r"|複製(?:此從者|自身)(?![^。；;]*加入手牌))", seg):
        acts.append(_act("copy_follower",
                         _n(m.group(1) or m.group(2) or 1),
                         target="self", side=_copy_side))
        copied = True
    if m := re.search(r"將" + _NUM + r"[個張](敵方|自己的)" + _CF
                      + r"從者的複製召喚", seg):
        acts.append(_act("copy_follower", _n(m.group(1)),
                         target="chosen_opp_follower"
                         if m.group(2) == "敵方" else "chosen_my_follower",
                         side=_copy_side,
                         **_filter_cost_kwargs(m.group(0))))
        copied = True
    if m := re.search(r"將(?:1[個張])?(敵方|自己的)" + _CF
                      + r"從者的複製加入(?:自己的)?手牌", seg):
        acts.append(_act("copy_to_hand", 1,
                         target="chosen_opp_follower"
                         if m.group(1) == "敵方" else "chosen_my_follower",
                         **_filter_cost_kwargs(m.group(0))))
        copied = True

    # --- Step70 從牌組/手牌召喚（徒姬：隨機召喚2個不同名稱
    # 原始消費2以下夜魔從者；原誤作1/1衍生物佔位沒拉牌）---
    deck_summoned = False
    if re.search(r"從(?:自己的|敵方|對手)?(?:牌組|牌堆|手牌)[^。；;]*召喚"
                 r"|(?:牌組|牌堆)中[^。；;]*召喚"
                 r"|召喚[^。；;]*(?:牌組|牌堆)中"
                 # 線G22：將手牌中的N個從者召喚到戰場上（動詞在後）
                 r"|手牌中的?" + _NUM + r"個[^。；;]*召喚到",
                 seg) and "加入手牌" not in seg:
        # Step72：原「手牌…召喚」會把捨牌+召喚衍生物誤作拉怪
        m_cnt = (re.search(r"將" + _NUM + r"種", seg)  # 線JO255 水鏡
                 or re.search(r"召喚" + _NUM + r"個", seg)
                 or re.search(r"將" + _NUM + r"個", seg)
                 or re.search(_NUM + r"個[^。；;]*?從者", seg)
                 # 線G26：數量後置「召喚費用2以下的從者1個」
                 # 原無數量命中、整段拉怪遺失
                 or re.search(r"從者" + _NUM + r"個", seg))
        if m_cnt:
            # 線G22：從敵方牌組/手牌拉怪原誤拉自己牌組。明示
            # 到自己戰場者以 side=opp 承載來源（sim 讀敵方區域）；
            # 其餘敵方來源去向不明，needs_llm 抑制不臆測。
            # 線D31：將敵方牌組中的N個…召喚到自己原來源
            # 遺失誤拉自己牌組（_opp_src 只認從敵方）
            _opp_src = re.search(
                r"(?:從|將)(?:敵方|對手)(?:的)?(?:牌組|牌堆|手牌)", seg)
            # 線A31：拉怪落敵方場原陣營遺失（落自己場）；
            # target=opp 承載去向（side 仍表來源，sim 分開讀）
            _dest_opp = bool(re.search(
                r"到敵方(?:的)?(?:戰場|場)上", seg))
            if _opp_src and not _dest_opp and not re.search(
                    r"到(?:自己的|我方)(?:戰場|場)上", seg):
                needs_llm = True
                deck_summoned = True
            else:
                # 線D17：範圍（2至4）原靜默丟棄，改共用解析
                cost_kw = _filter_cost_kwargs(seg)
                acts.append(_act(
                    "summon_from_deck", _n(m_cnt.group(1)),
                    source="hand" if "手牌" in seg.split("召喚")[0]
                    and "牌組" not in seg and "牌堆" not in seg
                    else "deck",
                    # 線D31：召喚護符/倒數護符原 filter_type
                    # 硬編 follower 誤拉從者且不標 needs_llm
                    filter_type=("countdown_amulet"
                                 if "倒數護符" in seg
                                 else "amulet" if "護符" in seg
                                 else "follower"),
                    distinct_name=("不同名稱" in seg
                                   or "不同卡名" in seg
                                   or "種「" in seg),  # 線JO255
                    side="opp" if _opp_src else "",
                    target="opp" if _dest_opp else "",
                    # 線A31：從牌組/手牌召喚具名原 filter_name
                    # 遺失拉任意從者，且晚段再生成 token 雙召喚；
                    # 具名承載為名稱過濾（sim _card_filter_ok）
                    **({"filter_name": _nm.group(2)} if (
                        _nm := re.search(
                            r"(?:召喚|叫出)" + _NUM
                            + r"[個張]「([^」]+)」", seg))
                        and seg.count("召喚") == 1 else {}),
                    # 線G26：具有【守護】的從者原丟關鍵字過濾，
                    # 拉到無守護者；sim _card_filter_ok 已支援
                    **{k: v for k, v in
                       _tutor_qualifier_kwargs(seg).items()
                       if k == "filter_keyword"},
                    **cost_kw, **_class_filter_kwargs(seg)))
                deck_summoned = True
                # 線A31：費用/攻擊力最高最低拉怪原過濾遺失
                # 靜默隨機拉（sim 無極值承載），明示 needs_llm
                if re.search(r"(?:費用|消費|攻擊力|生命值)"
                             r"(?:最高|最低)", seg):
                    needs_llm = True
    # --- 召喚（HP/token 身分/陣營/關鍵字）---
    summoned = copied or deck_summoned
    for m in re.finditer(
            # 線G22：在敵方的戰場上/讓敵方在戰場上原陣營遺失；
            # 身材搜尋不得跨「具名」或與N個（原具名+身材並列
            # 把具名吞掉、身材重複計）。
            # 線D31：敵方/對手召喚主語原陣營遺失落自己場；
            # 到我方戰場上原名稱污染；、並列第二召喚原吞入
            # 第一隻名稱靜默遺失；並給予其原名稱污染
            # 線D34：敵方在自己的戰場上召喚原落自己場；
            # 召喚出/隻名位張量詞原無解析；至目的地、和/及
            # 並列、並進化、直到填滿原名稱污染靜默遺失
            r"(在敵方(?:的)?(?:戰場|場)上|使敵方(?:在(?:戰場|場)上)?|讓敵方(?:在(?:戰場|場)上)?|(?:敵方|對手)(?:在自己的(?:戰場|場)上)?(?=(?:召喚|叫出|特殊召喚)))?(?:召喚出|召喚|叫出|特殊召喚)" + _NUM
            + r"[個隻名位張](?:(?!(?:與|和|及)" + _NUM + r"[個隻名位張]|「)[^。；;])*?(\d+)/(\d+)(?:並具有【?([^】的]+)】?)?的?([^。；;，,、]+?)?(?=(?:到|至)(?:敵方|自己的|我方)?(?:戰場|場)上|(?:與|、|和|及)\d+[個隻名位張]|並(?:召喚|叫出|使其|給予其|使之|超?進化)|直到|到滿場|。|；|;|，|,|、|$)",
            seg):
        count, atk, hp = _n(m.group(2)), int(m.group(4)), int(m.group(5))
        kw = _KEYWORD_ZH.get((m.group(6) or "").strip(), "")
        if not kw:
            kw = next((en for zh, en in _KEYWORD_ZH.items()
                       if f"具有【{zh}】" in seg or f"具有{zh}" in seg), "")
        # 線D34：【守護】1/1的X 關鍵字在身材前原遺失
        # （段落前處理已剝【】，故同時認量詞後裸關鍵字）
        if not kw:
            kw = next((en for zh, en in _KEYWORD_ZH.items()
                       if f"【{zh}】" in m.group(0)
                       or re.search(rf"[個隻名位張]{zh}\d+/",
                                    m.group(0))), "")
        name = (m.group(7) or "").strip(" 。")
        # 線D34：1/1守護妖精（無「的」）原名稱污染+關鍵字
        # 遺失；1/1的守護騎士名稱可能含關鍵字，不剝
        if not kw and f"{hp}的{name}" not in m.group(0):
            for zh, en in _KEYWORD_ZH.items():
                if name.startswith(zh) and len(name) > len(zh):
                    kw, name = en, name[len(zh):]
                    break
        # 線D31：1/1的具有【守護】的妖精原名稱污染；
        # 召喚…2次原名稱含次數且次數靜默遺失
        name = re.sub(r"^具有【?[^】的]+】?的", "", name)
        name = re.sub(r"\d+次$", "", name)
        acts.append(_act("summon_follower", atk, count, keyword=kw,
                         hp_value=hp if hp != atk else 0,
                         token_name=name,
                         side="opp" if m.group(1) or
                         seg[m.end():].startswith(("到敵方", "至敵方"))
                         else ""))
        summoned = True
    # 線A15：將N個A/B的X召喚到(敵方/自己)戰場上（動詞在後）
    if not summoned:
        for m in re.finditer(
                r"將" + _NUM + r"[個隻名位張](\d+)/(\d+)"
                r"(?:並具有【?([^】的]+)】?)?的?([^。；;，,]+?)"
                # 線G26：將A與B召喚到原 A 名稱吞入「與B」；
                # 目的地在 B 之後，A 陣營同目的地
                # 線D34：和/及並列、召喚至原無解析
                r"(?:(?:與|和|及)(?:\d+|[一二兩三四五六七八九十])[個隻名位張]"
                # 線D31：將…特殊召喚到原名稱含「特殊」
                r"[^。；;，,]*?)?(?:特殊)?(?:召喚|叫出)(?:到|至)(敵方|自己的|我方)?"
                r"(?:戰場|場)上", seg):
            kw = _KEYWORD_ZH.get((m.group(4) or "").strip(), "")
            acts.append(_act(
                "summon_follower", int(m.group(2)), _n(m.group(1)),
                keyword=kw,
                hp_value=int(m.group(3))
                if int(m.group(3)) != int(m.group(2)) else 0,
                token_name=(m.group(5) or "").strip(" 。"),
                side="opp" if m.group(6) == "敵方" else ""))
            summoned = True
    # 線G22：具名語序變體（召喚N張「X」/召喚「X」N個/
    # 將N個「X」召喚到/將「X」召喚到）原全無解析；具名到敵方
    # 場上原陣營遺失。統一正規化為 (數量,名稱,敵方?)。
    # 線A31：具名命中帶名稱 span，晚段以 span 去重（原以名稱
    # 去重，同名第二隻「妖精」與「妖精」靜默遺失）
    _named_hits = []
    for _m in re.finditer(
            r"(在敵方(?:的)?(?:戰場|場)上|使敵方(?:在(?:戰場|場)上)?"
            # 線D31：敵方召喚具名原落自己場
            r"|讓敵方(?:在(?:戰場|場)上)?|(?:敵方|對手)(?:在自己的(?:戰場|場)上)?(?=(?:召喚|叫出|特殊召喚)))?(?:召喚出|召喚|叫出|特殊召喚)"
            + _NUM + r"[個張隻名位][「『《]([^」』》]+)[」』》]"
            r"((?:到|至)敵方(?:的)?(?:戰場|場)上)?", seg):
        _named_hits.append((_n(_m.group(2)), _m.group(3),
                            bool(_m.group(1) or _m.group(4)),
                            _m.start(3)))
    for _m in re.finditer(
            r"(?:召喚出|召喚|叫出|特殊召喚)[「『《]([^」』》]+)[」』》]" + _NUM + r"[個張隻名位]"
            r"((?:到|至)敵方(?:的)?(?:戰場|場)上)?", seg):
        _named_hits.append((_n(_m.group(2)), _m.group(1),
                            bool(_m.group(3)), _m.start(1)))
    for _m in re.finditer(
            r"將(?:" + _NUM + r"[個張隻名位])?[「『《]([^」』》]+)[」』》](?:召喚|叫出)(?:到|至)"
            r"(敵方|自己的|我方)?(?:戰場|場)上", seg):
        _named_hits.append((_n(_m.group(1)) if _m.group(1) else 1,
                            _m.group(2), _m.group(3) == "敵方",
                            _m.start(2)))
    # 線A31：將「X」與「Y」召喚到／將N個「X」與M個「Y」召喚到
    # 原全無解析（或只剩第二隻佔位）；逐名解析，陣營同目的地
    for _m in re.finditer(
            r"將([^。；;]*?「[^」]+」[^。；;]*?)(?:召喚|叫出)(?:到|至)"
            r"(敵方|自己的|我方)?(?:戰場|場)上", seg):
        # 線D31：將「X」、1個「Y」召喚到原全無解析
        # 線D34：和/及並列原同遺失
        if not any(_c in _m.group(1) for _c in "與、和及"):
            continue
        for _nm in re.finditer(
                r"(?:" + _NUM + r"[個張隻名位])?「([^」]+)」", _m.group(1)):
            _pos = _m.start(1) + _nm.start(2)
            if any(_h[3] == _pos for _h in _named_hits):
                continue
            _named_hits.append((
                _n(_nm.group(1)) if _nm.group(1) else 1,
                _nm.group(2), _m.group(2) == "敵方", _pos))
    # 線A31：召喚「X」與「Y」各N個原全無解析
    for _m in re.finditer(
            # 線D34：、/和/及各N個原無解析
            r"(?:召喚出|召喚|叫出|特殊召喚)(「[^」]+」(?:(?:與|、|和|及)「[^」]+」)+)各"
            + _NUM + r"[個張隻名位]((?:到|至)敵方(?:的)?(?:戰場|場)上)?", seg):
        for _nm in re.finditer(r"「([^」]+)」", _m.group(1)):
            _pos = _m.start(1) + _nm.start(1)
            if any(_h[3] == _pos for _h in _named_hits):
                continue
            _named_hits.append((_n(_m.group(2)), _nm.group(1),
                                bool(_m.group(3)), _pos))
    # 線A31：與N個「Y」第二具名原只在晚段補（單具名路徑
    # 先建第一隻，目的地後綴繼承不到）；在此一併登記
    for _m in re.finditer(
            # 線D31：召喚「X」、1個「Y」原第二隻靜默遺失
            r"(?:與|、|和|及)" + _NUM + r"[個張隻名位][「『《]([^」』》]+)[」』》]"
            r"((?:到|至)敵方(?:的)?(?:戰場|場)上)?", seg):
        if "召喚" not in seg[:_m.start()] and \
                "叫出" not in seg[:_m.start()]:
            continue
        if any(_h[3] == _m.start(2) for _h in _named_hits):
            continue
        _named_hits.append((
            _n(_m.group(1)), _m.group(2),
            bool(_m.group(3)) or bool(
                re.search(r"在敵方(?:的)?(?:戰場|場)上"
                          r"(?:召喚|叫出)", seg)
                and not seg[_m.end():].startswith(
                    ("到自己", "到我方", "至自己", "至我方"))),
            _m.start(2)))
    if summoned or _named_hits:
        # Step34A：與N個A/B的X（省略召喚動詞的第二召喚）
        for m in re.finditer(
                # 線D31：、並列第二身材召喚原遺失
                # 線D34：和/及並列第二身材原吞入第一隻名稱
                r"(?:與|、|和|及)" + _NUM + r"[個隻名位張](\d+)/(\d+)(?:並具有【?([^】的]+)】?)?"
                r"的?([^。；;，,、]+?)?(?=(?:到|至)(?:敵方|自己的|我方)?(?:戰場|場)上|(?:與|、|和|及)\d+[個隻名位張]|並(?:召喚|叫出|使其|給予其|超?進化)|召喚(?:到|至)|直到|到滿場|。|；|;|，|,|、|$)", seg):
            kw = _KEYWORD_ZH.get((m.group(4) or "").strip(), "")
            acts.append(_act(
                "summon_follower", int(m.group(2)), _n(m.group(1)),
                keyword=kw,
                hp_value=int(m.group(3))
                if int(m.group(3)) != int(m.group(2)) else 0,
                token_name=(m.group(5) or "").strip(" 。"),
                # 線G22：第二召喚到敵方原陣營遺失、名稱含後綴
                # 線G26：在敵方戰場上召喚A與B，B 原落自己場；
                # 明示到自己者不繼承
                side="opp" if seg[m.end():].startswith(
                    ("到敵方", "至敵方", "召喚到敵方", "召喚至敵方"))
                or (re.search(r"在敵方(?:的)?(?:戰場|場)上"
                              r"(?:召喚|叫出)", seg)
                    and not seg[m.end():].startswith(
                        ("到自己", "到我方", "至自己", "至我方")))
                else ""))
    if not summoned and len(_named_hits) == 1:
        _cnt, _name, _opp = _named_hits[0][:3]
        m = True  # 下方共用查表段以 _cnt/_name/_opp 為準
        # Step26A 具名衍生物查 TOKEN_STAT_MAP/卡池表：查到填
        # 正確身材（關鍵字僅能填一，action schema 限制；多關鍵字
        # token 其餘關鍵字遺失，sim 靜態表查表可補靜態表內者）；
        # 查不到不臆測，標 needs_llm（sim 以 1/1 佔位）。
        hit = lookup_token(_name, token_stat_map)
        if hit:
            kws = hit.get("keywords") or []
            acts.append(_act(
                "summon_follower", hit["atk"], _cnt,
                keyword=kws[0] if kws else "",
                hp_value=hit["hp"] if hit["hp"] != hit["atk"] else 0,
                token_name=_name,
                side="opp" if _opp else ""))
        elif is_amulet_token(_name):
            # 線I254：具名護符 token 召喚登記護符實體，
            # 不落入 1/1 從者佔位
            acts.append(_act("summon_follower", 0, _cnt,
                             token_name=_name, filter_type="amulet",
                             side="opp" if _opp else ""))
        else:
            acts.append(_act("summon_follower", 0, _cnt,
                             token_name=_name,
                             side="opp" if _opp else ""))
            needs_llm = True
        summoned = True
    if not summoned and (m := re.search(r"(?:召喚|叫出|特殊召喚)" + _NUM + r"個", seg)) \
            and not seg[m.end():].startswith("土之印"):
        # Step72：召喚土之印由 add_earth_sigil 處理，不加 1/1 佔位
        acts.append(_act("summon_follower", 0, _n(m.group(1)),
                         side="opp" if re.search(
                             r"(?:使|讓)敵方(?:在(?:戰場|場)上)?(?:召喚|叫出)"
                             r"|在敵方(?:的)?(?:戰場|場)上(?:召喚|叫出)",
                             seg) else ""))
        needs_llm = True

    # --- 檢索 / 加入手牌 ---
    tutored = False
    # 延後清單4：卡文「抽出/抽取」算抽牌（counts_as_draw），
    # 與「加入手牌/檢索」區分。
    # 線B15：限定詞 blob（不同名稱/費用/具有【】/攻防/職業
    # 可交錯）統一捕捉後解析。
    # 線A35：同名/極值/進化/倒數原不在限定 blob。
    _QUAL = (r"((?:不同名稱的|不同的|與此卡相同名稱的|相同名稱的"
             r"|同名的|同名|與[^，。；;「」]{0,8}同名的?"
             r"|(?:費用|攻擊力|生命值)(?:最高|最低)(?!為)的?"
             r"|(?:已進化|未進化|進化)的?|倒數(?=護符)"
             # 線A33：裸關鍵字前綴（守護從者卡）原檢索形
             # 匹配在張數處截斷、類型/關鍵字全遺失
             r"|(?:守護|疾馳|突進|必殺|吸血|潛行|潛伏|威壓|威懾"
             r"|障壁|光紋|雙重攻擊|三重攻擊)(?=從者|卡)"
             # 線G28：檢索限定詞同步界詞變體（原靜默丟過濾）
             # 線G37：中文數字/介於與和之間/在…之間/最多
             # 最少/最高最低為同步（原丟過濾且類型遺失）
             r"|(?:原始消費|原始費用|費用|消費)"
             r"(?:(?:介於|在)(?:\d+|[一二兩三四五六七八九十])"
             r"(?:點)?(?:至|到|與|和)"
             r"(?:\d+|[一二兩三四五六七八九十])(?:點)?(?:之間)?"
             r"|(?:\d+|[一二兩三四五六七八九十])(?:點)?(?:至|到|~|～|-)"
             r"(?:\d+|[一二兩三四五六七八九十])(?:點)?(?:之間)?"
             r"|(?:為|等於|恰好為?|在)?"
             r"(?:(?:未滿|不滿|小於等於|大於等於|小於|低於|超過|大於|高於|不高於|不超過|不低於|不少於|至多|至少|最多|最少|最高為|最低為)"
             r"(?:\d+|[一二兩三四五六七八九十])(?:點)?"
             r"|(?:\d+|[一二兩三四五六七八九十])(?:點)?(?:或(?:更低|更高)|(?:或)?"
             r"(?:以下|以上|未滿|不滿|超過|至(?:\d+|[一二兩三四五六七八九十])(?:點)?"
             r"|到(?:\d+|[一二兩三四五六七八九十])(?:點)?)?)"
             r"(?:(?:\d+|[一二兩三四五六七八九十])(?:點)?(?:以下|以上))?))的?"
             r"|(?:\d+|[一二兩三四五六七八九十])費(?:以下|以上)?的?"
             r"|(?:具有|擁有)【?[^】的]+】?的"
             r"|(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)的?"
             # 線JT255B：職業‧卡片（中立‧卡片 10701110）原 ‧
             # 被檢索形誤作 filter_trait='‧' 永遠檢索不到
             + r"|" + _CLASS_PAT + r"‧?)*)")
    # 線A29：檢索受益方（使敵方/敵方/雙方各檢索）原遺失、
    # 一律歸自己；多筆檢索原只取第一筆、其餘靜默遺失；
    # 具名檢索（檢索1張「X」）原 filter_name 遺失誤取任意卡。
    _SIDE = (r"(雙方(?:玩家)?各|雙方(?:玩家)?|每位玩家各|每位玩家"
             r"|所有玩家各|(?:使|讓)敵方|敵方)?")
    def _tutor_target(side_txt):
        if not side_txt:
            return ""
        return ("both_players" if re.search(
                    r"雙方|每位玩家|所有玩家", side_txt)
                else "opp_leader")
    def _tutor_unmodeled(m):
        # 同名/或類型/非類型/敵方牌組來源無 filter 欄位承載，
        # 明示 needs_llm 不靜默近似（動作仍 partial 執行）
        txt = m.group(0)
        tail = seg[m.end():m.end() + 6]
        return bool(re.search(
            # 線A35：同名/進化無 deck filter 承載明示。
            r"相同名稱|(?<!不)同名|(?:已進化|未進化|進化)(?:的|從者|卡)"
            r"|從敵方牌(?:組|堆)|非(?:從者|法術|護符)", txt)
            or re.match(r"或(?:從者|法術|護符)", tail))
    # 線D23：裸「抽取N張卡片」是一般抽牌，原 tutor 無條件
    # 命中與 draw 雙計（敵方抽取的 tutor 還歸自己）；僅
    # 抽出、或有限定詞/類型/費用最高最低時才是檢索形。
    # 「抽N張從者卡」原丟類型只剩一般抽，改檢索形承載。
    for m in re.finditer(
            _SIDE + r"(?:從(?:自己的|敵方)?牌(?:組|堆)中?|由牌庫"
            r"|從牌庫中?)?"
            # 線A30：職業卡（精靈卡）原 draw 跳過、tutor 不認
            # → 無動作；特徵卡（吸血鬼卡）原丟特徵只剩一般抽
            r"(?P<verb>抽出|抽取|抽(?=\d+張(?:費用|不同名稱|同名|與|進化|已進化|未進化|倒數|具有|擁有|攻擊力|生命值|從者|法術|護符|「|"
            + _CLASS_PAT + r"|[^卡片牌，。；;]{1,8}卡)))"
            + _NUM + r"張" + _QUAL
            + r"(?:「([^」]+)」)?(非)?"
            + r"(?:((?:(?!從者卡|法術卡|護符卡)[^，。；;「」]){1,8}?)"
            + r"(?=(?:從者|法術|護符)?卡))?(從者|法術|護符)?"
            + r"(?:卡片|卡)?",
            seg):
        # 線A35：攻防最高/最低原誤作特徵不標 needs_llm。
        _extreme = bool(re.search(
            r"張(?:費用|攻擊力|生命值)(?:最高|最低)(?!為)",
            seg[m.start():m.start() + 24]))
        # group: side / verb / 張數 / 限定詞 / 具名 / 非 / 類型 / 特徵
        # 線JT255/JT255B：「皇家護衛‧從者卡」職業後分隔符原被當
        # 特徵 filter_trait='‧'（10621120），檢索永遠無目標；
        # 特徵尾隨分隔符（創造物‧從者）一併剝除。
        _trait = (m.group(7) or "").strip().strip("‧・·")
        if _trait in ("卡", "卡片", "牌") or re.fullmatch(
                r"(?:費用|攻擊力|生命值)(?:最高|最低)的?"
                r"|同名的?|(?:已進化|未進化|進化)的?|倒數",
                _trait):
            _trait = ""
        # 線A33：不同的=distinct、裸關鍵字=filter_keyword，
        # 皆由 _tutor_qualifier_kwargs 承載，不作特徵。
        if _trait in ("不同的", "不同") or _trait in _KEYWORD_ZH:
            _trait = ""
        if m.group("verb") == "抽出" or m.group(4) or m.group(5) \
                or m.group(8) or _trait or _extreme \
                or _tutor_qualifier_kwargs(m.group(0)):
            ftype = {"從者": "follower", "法術": "spell",
                     "護符": "amulet"}.get(m.group(8) or "", "")
            # 線A35：倒數護符原 filter_trait=倒數永遠檢索不到。
            if ftype == "amulet" and "倒數" in m.group(0):
                ftype = "countdown_amulet"
            _tgt = _tutor_target(m.group(1))
            acts.append(_act(
                "tutor", _n(m.group(3)), source="deck",
                filter_type=ftype, counts_as_draw=True,
                filter_name=m.group(5) or "",
                **({"filter_trait": _trait} if _trait else {}),
                **({"target": _tgt} if _tgt else {}),
                **_filter_cost_kwargs(m.group(0)),
                **_class_filter_kwargs(m.group(4) or ""),
                **_tutor_qualifier_kwargs(m.group(0))))
            tutored = True
            if _extreme or _tutor_unmodeled(m):
                needs_llm = True
    for m in re.finditer(
            _SIDE + r"(?:從(?:自己的|敵方)?牌(?:組|堆)中?)?檢索"
            + _NUM + r"張" + _QUAL
            + r"(?:「([^」]+)」)?(非)?(從者|法術|護符)?(?:卡片|卡)?",
            seg):
        # Step25B/26B 費用過濾；Step72 職業過濾。
        ftype = {"從者": "follower", "法術": "spell",
                 "護符": "amulet"}.get(m.group(6) or "", "")
        if ftype == "amulet" and "倒數" in m.group(0):
            ftype = "countdown_amulet"  # 線A35 同上
        _tgt = _tutor_target(m.group(1))
        acts.append(_act(
            "tutor", _n(m.group(2)), source="deck",
            filter_type=ftype, filter_name=m.group(4) or "",
            **({"target": _tgt} if _tgt else {}),
            **_filter_cost_kwargs(m.group(0)),
            **_class_filter_kwargs(m.group(3) or ""),
            **_tutor_qualifier_kwargs(m.group(0))))
        tutored = True
        # 線A35：檢索極值原靜默丟棄誤取任意卡。
        if _tutor_unmodeled(m) or re.search(
                r"(?:費用|攻擊力|生命值)(?:最高|最低)(?!為)", m.group(0)):
            needs_llm = True
    # 線A29：牌組入手限定詞原只認費用（_CF）——不同名稱/
    # 關鍵字/特徵/職業/攻防全遺失（「隨機將2張不同名稱的
    # 從者卡加入手牌」甚至誤作生成卡）；具名牌組入手原誤作
    # generated 生成（不扣牌組、牌組無此卡亦入手）。
    _deck_named = [
        r"(?:從(?:自己的)?牌(?:組|堆)中?)(?:隨機)?將" + _NUM
        + r"張「([^」]+)」加入(?:自己的)?手牌",
        r"將" + _NUM + r"張「([^」]+)」從(?:自己的)?牌(?:組|堆)"
        r"中?加入(?:自己的)?手牌",
    ]
    for _pat in _deck_named:
        if m := re.search(_pat, seg):
            acts.append(_act("tutor", _n(m.group(1)), source="deck",
                             filter_name=m.group(2)))
            tutored = True
            break
    if not tutored and (m := re.search(
            r"(?:從(?:自己的)?牌組中?|從牌組中?)(?:隨機)?將" + _NUM
            + r"張" + _QUAL + r"(從者|法術|護符)?(?:卡片|卡)?"
            r"加入(?:自己的)?手牌"
            r"|將(?:隨機)?" + _NUM + r"張" + _QUAL
            + r"(從者|法術|護符)?(?:卡片|卡)?從(?:自己的)?牌組中?"
            r"加入(?:自己的)?手牌",
            seg)):
        # Step34A：牌組來源=檢索（原誤作 generated 生成卡）
        num = m.group(1) or m.group(4)
        qual = m.group(2) or m.group(5) or ""
        ftype = {"從者": "follower", "法術": "spell",
                 "護符": "amulet"}.get(m.group(3) or m.group(6) or "", "")
        acts.append(_act("tutor", _n(num), source="deck",
                         filter_type=ftype,
                         **_filter_cost_kwargs(m.group(0)),
                         **_class_filter_kwargs(qual),
                         **_tutor_qualifier_kwargs(m.group(0))))
        tutored = True
        if _tutor_unmodeled(m):
            needs_llm = True
    # 線A33：「將牌組最上方的N張卡片加入手牌」原無動作，
    # 「從牌組最上方將N張卡片加入手牌」原誤作 generated
    # 生成佔位卡（不扣牌組）；語意即抽N張。敵方牌組來源
    # 無欄位承載，明示 needs_llm（動作 partial，比照 A30）。
    if not tutored and (m := re.search(
            r"(?:將|公開)(敵方|對手|自己)?(?:的)?牌(?:組|堆)最上方的?"
            + _NUM + r"張(?:卡片|卡)?(?:並)?加入(?:自己的)?手牌"
            r"|從(敵方|對手|自己)?(?:的)?牌(?:組|堆)最上方將"
            + _NUM + r"張(?:卡片|卡)?加入(?:自己的)?手牌",
            seg)):
        _src_side = m.group(1) or m.group(3) or ""
        acts.append(_act("draw", _n(m.group(2) or m.group(4))))
        tutored = True
        if _src_side in ("敵方", "對手"):
            needs_llm = True
    # 線O254：隨機池費用限定詞（隨機3費法術/費用為2至4的
    # 隨機從者/生成隨機1張5費從者）原不匹配，落入無引號
    # 具名生成 token_name="隨機3費法術"，sim 變 1費1/1 從者。
    _POOL_Q = (r"(?:(?:" + _CF + r")|(?:\d+|[一二兩三四五六七八九十])費)?")
    if not tutored and (m := re.search(
            r"(?:生成|將)" + _NUM + r"張(?:隨機" + _POOL_Q
            + r"|" + _POOL_Q + r"的?隨機)(法術|從者|護符)(?:卡片|卡)?加入(?:自己的)?手牌"
            r"|生成隨機" + _NUM + r"張" + _POOL_Q
            + r"(法術|從者|護符)(?:卡片|卡)?加入(?:自己的)?手牌",
            seg)):
        # Step72：隨機生成卡以通用類型卡近似（身分隨機，見報告）
        _num = m.group(1) or m.group(3)
        _kind = m.group(2) or m.group(4)
        _ckw = _filter_cost_kwargs(m.group(0))
        if not _ckw and (bm := re.search(
                r"(\d+|[一二兩三四五六七八九十])費", m.group(0))):
            _ckw = {"filter_cost": _n(bm.group(1))}
        acts.append(_act("add_to_hand", _n(_num), source="generated",
                         filter_type={"法術": "spell", "從者": "follower",
                                      "護符": "amulet"}[_kind], **_ckw))
        tutored = True
    if not tutored:
        if m := re.search(r"將隨機" + _NUM + r"張自己的(從者|法術)從墓地加入手牌", seg):
            # 墓地回收：身分未知，sim 以通用卡近似並扣墓地（見報告）
            acts.append(_act("add_to_hand", _n(m.group(1)), source="graveyard",
                             filter_type="follower" if m.group(2) == "從者" else "spell"))
        elif m := re.search(
                r"(?:將" + _NUM + r"張(?:自己的)?(從者|法術)從墓地加入(?:自己的)?手牌"
                r"|從墓地中?將" + _NUM + r"張(從者|法術)?加入(?:自己的)?手牌)", seg):
            # Step34A：墓地回收非隨機句式（身分未知，通用卡近似）
            num = m.group(1) or m.group(3)
            kind = m.group(2) or m.group(4) or "從者"
            acts.append(_act("add_to_hand", _n(num), source="graveyard",
                             filter_type="follower" if kind == "從者"
                             else "spell"))
        elif m := re.search(
                # 線H33：官方『X』/《X》引號原 token_name 含引號
                # 查表必 miss；「增加N張『X』到自己的手牌中」
                # （深淵系官方句式）原整段無動作。動詞將/增加、
                # 目的地加入手牌/到手牌中一併承載，群組序不變。
                r"(?:將|增加)" + _NUM
                + r"張[「『《]([^」』》]+)[」』》]"
                # 線JO255：增加「A」與1張「B」到手牌（異次元槍擊）
                r"(?:與(?:\d+|[一二兩三四五六七八九十])張"
                r"[「『《][^」』》]+[」』》])*"
                r"(?:加入(?:自己的)?手牌|到(?:自己的)?手牌中?)"
                r"|(?:將|增加)[「『《]([^」』》]+)[」』》]" + _NUM
                + r"張(?:加入(?:自己的)?手牌|到(?:自己的)?手牌中?)"
                r"|加入" + _NUM + r"張[「『《]([^」』》]+)[」』》]"
                r"到(?:自己的)?手牌中?"
                # 線A35：無張數將「X」加入手牌原無動作
                r"|(?:將|增加)[「『《]([^」』》]+)[」』》]"
                r"(?:加入(?:自己的)?手牌|到(?:自己的)?手牌中?)", seg):
            # Step34A 語序變體正規化為 (張數, 名稱)
            _pairs = [(m.group(1), m.group(2)), (m.group(4), m.group(3)),
                      (m.group(5), m.group(6)), ("1", m.group(7))]
            _num, _name = next((a, b) for a, b in _pairs if a and b)
            # Step26A：查到身材嵌入 secondary_value=ATK/
            # hp_value=HP/filter_cost=費用（sim _generated_card
            # 讀取）；查不到標 needs_llm（舊版靜默 1/1 佔位）。
            hit = lookup_token(_name, token_stat_map)
            if hit:
                kws = hit.get("keywords") or []
                acts.append(_act(
                    "add_to_hand", _n(_num), hit["atk"],
                    keyword=kws[0] if kws else "", source="generated",
                    token_name=_name, hp_value=hit["hp"],
                    filter_cost=(hit["cost"]
                                 if hit.get("cost") is not None else -1)))
            elif is_amulet_token(_name):
                # 線JO255：已知護符 token（未來/過往之核等）
                # 身分由 override identity 承載，不標 needs_llm
                acts.append(_act("add_to_hand", _n(_num),
                                 source="generated",
                                 token_name=_name,
                                 filter_type="amulet"))
            else:
                acts.append(_act("add_to_hand", _n(_num),
                                 source="generated",
                                 token_name=_name))
                needs_llm = True
            # 線JO255：與N張「B」第二具名入手逐筆補（同上）
            for _xm in re.finditer(
                    r"與" + _NUM + r"張[「『《]([^」』》]+)[」』》]"
                    r"(?=到(?:自己的)?手牌|加入(?:自己的)?手牌)", seg):
                _xhit = lookup_token(_xm.group(2), token_stat_map)
                if _xhit:
                    _xkws = _xhit.get("keywords") or []
                    acts.append(_act(
                        "add_to_hand", _n(_xm.group(1)), _xhit["atk"],
                        keyword=_xkws[0] if _xkws else "",
                        source="generated", token_name=_xm.group(2),
                        hp_value=_xhit["hp"],
                        filter_cost=(_xhit["cost"]
                                     if _xhit.get("cost") is not None
                                     else -1)))
                elif is_amulet_token(_xm.group(2)):
                    acts.append(_act(
                        "add_to_hand", _n(_xm.group(1)),
                        source="generated", token_name=_xm.group(2),
                        filter_type="amulet"))
                else:
                    acts.append(_act(
                        "add_to_hand", _n(_xm.group(1)),
                        source="generated", token_name=_xm.group(2)))
                    needs_llm = True
        elif (m := re.search(r"將" + _NUM + r"張(?:" + _CF
                             + r"|(\d+|[一二兩三四五六七八九十])費)"
                             + r"(從者|法術|護符)加入(?:自己的)?手牌", seg)) \
                and (_filter_cost_kwargs(m.group(0)) or m.group(2)):
            # 線O254：裸「3費法術」原 _CF 不認，落具名佔位
            ftype = {"從者": "follower", "法術": "spell", "護符": "amulet"}[m.group(3)]
            _ckw = _filter_cost_kwargs(m.group(0)) or {
                "filter_cost": _n(m.group(2))}
            acts.append(_act("add_to_hand", _n(m.group(1)), source="generated",
                             filter_type=ftype,
                             generated_cost=_ckw.get("filter_cost", -1),
                             **_ckw))
        elif m := re.search(
                # 線H33：「將1張1費法術加入手牌」無「的」原落入
                # 無引號具名，token_name=「1費法術」查表 miss 後
                # sim 預設 1費1/1 從者（法術身分遺失）。裸 N費
                # +類型為通用生成，filter_type/cost 明示承載；
                # generated_cost 同步（0 費 _act 丟棄，sim 讀
                # filter_cost=0 仍正確）。
                r"(?:將|增加)" + _NUM
                + r"張(\d+|[一二兩三四五六七八九十])費"
                r"(倒數護符|從者|法術|護符)(?:卡片|卡)?"
                r"(?:加入(?:自己的)?手牌|到(?:自己的)?手牌中?)", seg):
            _gcost = _n(m.group(2))
            acts.append(_act(
                "add_to_hand", _n(m.group(1)), source="generated",
                filter_type={"從者": "follower", "法術": "spell",
                             "護符": "amulet",
                             "倒數護符": "countdown_amulet"}[m.group(3)],
                filter_cost=_gcost, generated_cost=_gcost))
        elif (m := re.search(r"將" + _NUM + r"張([^。；;，,]{1,12}?)加入(?:自己的)?手牌", seg)) \
                and not (copied and "複製" in m.group(2)):
            # Step34A：無引號具名生成卡先查 token 表，查到不標記
            # 線C21：「將1張自己的從者的複製加入手牌」已由
            # copy_to_hand 承載，原另生成佔位卡多入手1張
            hit = lookup_token(m.group(2), token_stat_map)
            if hit:
                kws = hit.get("keywords") or []
                acts.append(_act(
                    "add_to_hand", _n(m.group(1)), hit["atk"],
                    keyword=kws[0] if kws else "", source="generated",
                    token_name=m.group(2), hp_value=hit["hp"],
                    filter_cost=(hit["cost"]
                                 if hit.get("cost") is not None else -1)))
            else:
                acts.append(_act("add_to_hand", _n(m.group(1)),
                                 source="generated",
                                 token_name=m.group(2)))
                needs_llm = True  # 生成卡身分/身材不明

    # --- 線D254：加入牌堆（add_to_deck）---
    # 原 compile 從不產 add_to_deck：「增加『X』到牌堆」整段
    # 無動作 needs_llm，僅 override 手寫（琳庫露同名10張）。
    # sim 執行：_generated_card(act, card) 生成 value 張入
    # 自己牌堆並洗牌，generated_cost 可覆寫費用；無 side
    # 承載，敵方/雙方牌堆明示 needs_llm 不靜默歸自己。
    _DECK_DEST = (r"(?:到|入|進)?(自己|我方|敵方|對手|雙方|每位玩家)?"
                  r"(?:的)?牌(?:組|堆|庫)(?:中|裡|內)?")
    _QUOTE = r"(?:「([^」]+)」|『([^』]+)』|《([^》]+)》)"
    _deck_cands = []  # (start, end, act, needs_llm)
    def _deck_side_needs(side_txt):
        return side_txt in ("敵方", "對手", "雙方", "每位玩家")
    # 具名（引號三變體；張數在名前/名後/省略=1；洗入同義）
    for m in re.finditer(
            r"(?:增加|加入|將|把)(?:隨機)?(?:"
            + _NUM + r"張)?" + _QUOTE + r"(?:"
            + _NUM + r"張)?(?:加入|增加|洗入|放入)?"
            + _DECK_DEST, seg):
        _num = m.group(1) or m.group(5) or "1"
        _name = m.group(2) or m.group(3) or m.group(4)
        hit = lookup_token(_name, token_stat_map)
        if hit:
            kws = hit.get("keywords") or []
            _a = _act("add_to_deck", _n(_num), hit["atk"],
                      keyword=kws[0] if kws else "",
                      source="generated", token_name=_name,
                      hp_value=hit["hp"],
                      filter_cost=(hit["cost"]
                                   if hit.get("cost") is not None
                                   else -1))
            _deck_cands.append((m.start(), m.end(), _a,
                                _deck_side_needs(m.group(6))))
        else:
            # 身分/身材不明比照 add_to_hand：動作照產、
            # needs_llm 明示，不靜默 1/1 佔位
            _deck_cands.append((m.start(), m.end(),
                                _act("add_to_deck", _n(_num),
                                     source="generated",
                                     token_name=_name),
                                True))
    # 通用類型/費用（N費法術、費用為N以下的從者、倒數護符）
    for m in re.finditer(
            r"(?:增加|加入|將|把)(?:隨機)?" + _NUM + r"張"
            r"((?:原始消費|原始費用|費用|消費)(?:為|等於)?"
            + _NUM + r"(?:點)?(?:以下|以上)?的?|"
            + _NUM + r"費)?(倒數)?(從者|法術|護符)(?:卡片|卡)?"
            r"(?:加入|洗入|放入)?" + _DECK_DEST, seg):
        _qual = m.group(2) or ""
        _ftype = {"從者": "follower", "法術": "spell",
                  "護符": "amulet"}[m.group(6)]
        if _ftype == "amulet" and m.group(5):
            _ftype = "countdown_amulet"
        _kw = _filter_cost_kwargs(_qual) if _qual else {}
        if not _kw and m.group(4):
            # 裸「N費」=生成卡費用（filter_cost 承載，
            # sim _generated_card 讀取；0費亦保留）
            _kw = {"filter_cost": _n(m.group(4))}
        _deck_cands.append((m.start(), m.end(),
                            _act("add_to_deck", _n(m.group(1)),
                                 source="generated",
                                 filter_type=_ftype, **_kw),
                            _deck_side_needs(m.group(7))))
    # 同名/無引號具名（增加2張妖精到牌堆、增加10張同名到牌堆）
    for m in re.finditer(
            r"(?:增加|加入|將|把)(?:隨機)?" + _NUM
            + r"張([^，。；;、]{1,16}?)(?:加入|洗入|放入)?"
            + _DECK_DEST, seg):
        _name = (m.group(2) or "").strip()
        if not _name or re.search(
                r"從者|法術|護符|卡片|費用|消費|隨機|自己|敵方|對手|[「」『』《》從]",
                _name):
            continue
        if re.fullmatch(r"(?:與此卡)?(?:相同名稱|同名)(?:的)?(?:卡片|卡)?",
                        _name):
            # compile 無執行卡名可填 token_name（sim 同名
            # 自複製靠 token_name==來源卡名），明示 needs_llm
            _deck_cands.append((m.start(), m.end(),
                                _act("add_to_deck", _n(m.group(1)),
                                     source="copy_self"),
                                True))
            continue
        hit = lookup_token(_name, token_stat_map)
        if hit:
            kws = hit.get("keywords") or []
            _deck_cands.append((m.start(), m.end(),
                                _act("add_to_deck", _n(m.group(1)),
                                     hit["atk"],
                                     keyword=kws[0] if kws else "",
                                     source="generated",
                                     token_name=_name,
                                     hp_value=hit["hp"],
                                     filter_cost=(
                                         hit["cost"]
                                         if hit.get("cost") is not None
                                         else -1)),
                                _deck_side_needs(m.group(3))))
        else:
            _deck_cands.append((m.start(), m.end(),
                                _act("add_to_deck", _n(m.group(1)),
                                     source="generated",
                                     token_name=_name),
                                True))
    _deck_spans = []
    for _s, _e, _a, _nl in sorted(_deck_cands,
                                  key=lambda c: (c[0], c[1])):
        if any(_s < _oe and _os < _e for _os, _oe in _deck_spans):
            continue
        _deck_spans.append((_s, _e))
        acts.append(_a)
        if _nl:
            needs_llm = True

    # --- 返回手牌 / 放逐 / 變身 / 奪取（Step34A 持有者/使/全體）---
    _RET = r"返回(?:其持有者|自己的|持有者)?手牌"
    # 線E33：關鍵字過濾回手/消失（守護從者/具有【守護】的
    # 從者原整段無解析 needs_llm；sim eligible 已支援
    # filter_keyword）。通用關鍵字，守護為代表。
    _KWP = (r"(?:(?:具有|擁有)【?(" + _KW_ALT + r")】?的"
            r"|【?(" + _KW_ALT + r")】?)")
    if m := re.search(r"(?:將|使)(?:隨機)?" + _NUM + r"個" + _KWP
                      + r"(敵方|自己的|我方)?從者" + _RET, seg) or \
            re.search(r"(?:將|使)(?:隨機)?" + _NUM + r"個"
                      r"(敵方|自己的|我方)" + _KWP + r"從者" + _RET,
                      seg):
        if m.group(2) in ("敵方", "自己的", "我方"):
            _sd, _kw = m.group(2), m.group(3) or m.group(4)
        else:
            _kw, _sd = m.group(2) or m.group(3), m.group(4)
        _rnd = "隨機" in m.group(0)
        tgt = (("random_" if _rnd else "chosen_")
               + ("opp_follower" if _sd == "敵方"
                  else "my_follower" if _sd else "any_follower")
               if not _rnd or _sd else "random_follower")
        acts.append(_act("bounce_follower", target=tgt,
                         target_count=_n(m.group(1)),
                         filter_keyword=_KEYWORD_ZH[_kw]))
    elif m := re.search(r"(?:將)?(敵方|自己的|我方)?" + _KWP
                        + r"從者全體" + _RET, seg) or \
            re.search(r"(?:將)?(敵方|自己的|我方)全體" + _KWP
                      + r"從者" + _RET, seg):
        _kw = m.group(2) or m.group(3)
        tgt = ("all_opp_followers" if m.group(1) == "敵方"
               else "all_my_followers" if m.group(1)
               else "all_followers")
        acts.append(_act("bounce_follower", target=tgt,
                         filter_keyword=_KEYWORD_ZH[_kw]))
    if m := re.search(r"(?:使|放逐)(?:隨機)?" + _NUM + r"個" + _KWP
                      + r"(敵方|自己的|我方)?從者(?:消失)?", seg) or \
            re.search(r"(?:使|放逐)(?:隨機)?" + _NUM + r"個"
                      r"(敵方|自己的|我方)" + _KWP
                      + r"從者(?:消失)?", seg):
        if "消失" in m.group(0) or m.group(0).startswith("放逐"):
            if m.group(2) in ("敵方", "自己的", "我方"):
                _sd, _kw = m.group(2), m.group(3) or m.group(4)
            else:
                _kw, _sd = m.group(2) or m.group(3), m.group(4)
            _rnd = "隨機" in m.group(0)
            tgt = (("random_" if _rnd else "chosen_")
                   + ("opp_follower" if _sd == "敵方"
                      else "my_follower" if _sd else "any_follower")
                   if not _rnd or _sd else "random_follower")
            if not any(a.get("action_type") == "banish_follower"
                       for a in acts):
                acts.append(_act("banish_follower", target=tgt,
                                 target_count=_n(m.group(1)),
                                 filter_keyword=_KEYWORD_ZH[_kw]))
    elif m := re.search(r"使(敵方|自己的|我方)?" + _KWP
                        + r"從者全體消失", seg):
        _kw = m.group(2) or m.group(3)
        tgt = ("all_opp_followers" if m.group(1) == "敵方"
               else "all_my_followers" if m.group(1)
               else "all_followers")
        acts.append(_act("banish_follower", target=tgt,
                         filter_keyword=_KEYWORD_ZH[_kw]))
    if m := re.search(r"(?:自己的全體" + _CF + r"從者" + _RET + r"|全體自己的"
                      + _CF + r"從者" + _RET + r")", seg):
        acts.append(_act("bounce_follower", target="all_my_followers",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:敵方全體" + _CF + r"從者" + _RET
                        + r"|將敵方全體" + _CF + r"從者" + _RET + r")", seg):
        acts.append(_act("bounce_follower", target="all_opp_followers",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將)?(?:所有|全體)" + _CF + r"從者" + _RET, seg):
        acts.append(_act("bounce_follower", target="all_followers",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"將隨機" + _NUM + r"個" + _CF
                        + r"(敵方|自己的)?" + _CF + r"從者" + _RET, seg):
        tgt = ("random_my_follower" if m.group(2) == "自己的"
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("bounce_follower", target=tgt,
                         target_count=_n(m.group(1)),
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"隨機將" + _NUM + r"個" + _CF
                        + r"(敵方|自己的)?" + _CF + r"從者" + _RET, seg):
        # Step72：隨機在將之前（原誤作指定回手）
        tgt = ("random_my_follower" if m.group(2) == "自己的"
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("bounce_follower", target=tgt,
                         target_count=_n(m.group(1)),
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將|使)1個" + _CF + r"從者" + _RET, seg):
        acts.append(_act("bounce_follower", target="chosen_any_follower",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將|使)1個" + _CF + r"敵方" + _CF + r"從者" + _RET, seg):
        acts.append(_act("bounce_follower", target="chosen_opp_follower",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將|使)1個" + _CF + r"自己的" + _CF + r"從者" + _RET, seg):
        acts.append(_act("bounce_follower", target="chosen_my_follower",
                         **_filter_cost_kwargs(m.group(0))))
    if re.search(r"將(?:此從者|這張卡片|這張卡|自身)" + _RET
                 + r"|(?:此從者|這張卡片)" + _RET, seg):
        # Step72：自身回手（謝幕曲回手等）
        acts.append(_act("bounce_follower", target="self"))
    if re.search(r"敵方[^。；;]{0,12}從者返回(?:自己的|我方)手牌", seg):
        # Step74：敵方從者回「自己」手牌=奪取入我方手牌，
        # bounce 近似回持有者（敵方）語意相反，標 needs_llm
        # 使 branch partial 供 sim 抑制，不靜默。
        needs_llm = True
    if m := re.search(r"(?:放逐(?:敵方全體|所有敵方|全體敵方)" + _CF
                      + r"從者|將敵方全體" + _CF + r"從者放逐)", seg):
        acts.append(_act("banish_follower", target="all_opp_followers",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:放逐(?:所有|全體)" + _CF + r"從者|將(?:所有|全體)"
                        + _CF + r"從者放逐)", seg):
        acts.append(_act("banish_follower", target="all_followers",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將)?隨機" + _NUM + r"個" + _CF
                      + r"(敵方|自己的)?" + _CF + r"從者放逐"
                      r"|放逐隨機" + _NUM + r"個" + _CF
                      + r"(敵方|自己的)?" + _CF + r"從者", seg):
        # Step34A：隨機放逐依陣營（原固定敵方，我方/任一誤向）
        _side = m.group(2) or m.group(4)
        _cnt = m.group(1) or m.group(3)
        tgt = ("random_my_follower" if _side == "自己的"
               else "random_opp_follower" if _side == "敵方"
               else "random_follower")
        acts.append(_act("banish_follower", target=tgt,
                         target_count=_n(_cnt),
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將)?1個" + _CF + r"敵方" + _CF + r"從者放逐"
                        r"|放逐1個" + _CF + r"敵方" + _CF + r"從者", seg):
        acts.append(_act("banish_follower", target="chosen_opp_follower",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將)?1個" + _CF + r"自己的" + _CF + r"從者放逐"
                        r"|放逐1個" + _CF + r"自己的" + _CF + r"從者", seg):
        acts.append(_act("banish_follower", target="chosen_my_follower",
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:將)?1個" + _CF + r"從者放逐|放逐1個" + _CF
                        + r"從者", seg):
        # 任一從者：無動作編碼可指定，sim 以最佳敵方目標近似（見報告）
        acts.append(_act("banish_follower", target="chosen_any_follower",
                         **_filter_cost_kwargs(m.group(0))))
    # 線F16：官方「使其消失」=放逐（覆寫卡麗金花/膽小開拓者
    # 等皆 banish_follower）；原 compile 只認「放逐」，
    # 「使1個敵方從者消失」靜默無動作。護符/卡片回手與
    # 消失同理（sim chosen_*_card+bounce/banish 已支援護符）。
    if not any(a.get("action_type") == "banish_follower"
               for a in acts):
        if m := re.search(r"使(?:敵方全體|全體敵方)" + _CF
                          + r"從者消失", seg):
            acts.append(_act("banish_follower",
                             target="all_opp_followers",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"使(?:所有|全體|場上全部其他?)" + _CF
                            + r"從者消失", seg):
            acts.append(_act("banish_follower",
                             target="all_followers",
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"(?:隨機使|使隨機)" + _NUM + r"個"
                            + _CF + r"(敵方|自己的)?" + _CF
                            + r"從者消失", seg):
            tgt = ("random_my_follower" if m.group(2) == "自己的"
                   else "random_opp_follower"
                   if m.group(2) == "敵方" else "random_follower")
            acts.append(_act("banish_follower", target=tgt,
                             target_count=_n(m.group(1)),
                             **_filter_cost_kwargs(m.group(0))))
        elif m := re.search(r"使1個" + _CF + r"(敵方|自己的)?"
                            + _CF + r"從者消失", seg):
            tgt = ("chosen_my_follower" if m.group(1) == "自己的"
                   else "chosen_opp_follower"
                   if m.group(1) == "敵方"
                   else "chosen_any_follower")
            acts.append(_act("banish_follower", target=tgt,
                             **_filter_cost_kwargs(m.group(0))))
    if m := re.search(r"(?:將|使)1個" + _CF + r"(敵方|自己的)?"
                      + _CF + r"(?:護符|卡片)" + _RET, seg):
        tgt = ("chosen_my_card" if m.group(1) == "自己的"
               else "chosen_opp_card" if m.group(1) == "敵方"
               else "chosen_any_card")
        acts.append(_act("bounce_follower", target=tgt,
                         **_filter_cost_kwargs(m.group(0))))
    if m := re.search(r"(?:使1個" + _CF + r"(敵方|自己的)?" + _CF
                      + r"(?:護符|卡片)消失|放逐1個" + _CF
                      + r"(敵方|自己的)?" + _CF
                      + r"(?:護符|卡片))", seg):
        _sd = m.group(1) or m.group(2)
        tgt = ("chosen_my_card" if _sd == "自己的"
               else "chosen_opp_card" if _sd == "敵方"
               else "chosen_any_card")
        acts.append(_act("banish_follower", target=tgt,
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"使(?:全部|所有|全體)(敵方|自己的)?"
                        + _CF + r"護符消失", seg):
        _sd = ("opp" if m.group(1) == "敵方"
               else "my" if m.group(1) == "自己的" else "")
        acts.append(_act("banish_amulet", side=_sd))
    # 線A24：變身二輪。原只認「使1個敵方/自己的從者變身為
    # X/Y」等四式：隨機/多指定/其他/將/我方/陣營前置
    # （自己的1個）/全體語序（全體自己的、無使）/具名全體與
    # 自身具名皆漏解析，同段有其他動作時靜默遺失且不標
    # needs_llm；同段第二筆變身亦被 search 吃掉。改逐筆
    # finditer 統一解析（sim _resolve_targets 已支援
    # random_*/all_*/chosen_other_*）。手牌變身語意不明
    # （transform_hand_card/transform_self_in_hand 各有專屬
    # 路徑）不猜、維持 needs_llm。
    _TR_SUBJ = (
        r"(?:(?P<self>自身|此從者)"
        r"|(?:使|將)?隨機(?P<rcnt>" + _NUM + r")個" + _CF
        + r"(?P<rside>敵方|自己的|我方)?" + _CF + r"從者"
        r"|(?:使|將)(?P<side1>敵方|自己|我方)的(?P<cnt1>" + _NUM
        + r")個" + _CF + r"從者"
        r"|(?:使|將)(?P<ocnt>" + _NUM + r")個" + _CF
        + r"(?P<oside>敵方|自己的|我方|其他)?" + _CF
        + r"(?P<oother>其他)?從者"
        r"|(?:使|將)其他(?P<ocnt2>" + _NUM + r")個" + _CF
        + r"(?P<oside2>敵方|自己的|我方)?" + _CF + r"從者"
        r"|(?:使|將)?(?P<all>敵方全體|全體敵方|自己的全體|"
        r"全體自己的|我方全體|全體我方|自己的其他全體|"
        r"其他全體自己的|所有其他|其他全體|所有|全體)"
        + _CF + r"從者)")
    for m in re.finditer(
            _TR_SUBJ + r"變身為(?:(?P<atk>\d+)/(?P<hp>\d+)的?"
            r"(?P<name>[^。；;，,]+)?|「(?P<qname>[^」]+)」)", seg):
        if m.group("self"):
            tgt, cnt = "self", 1
        elif m.group("rcnt"):
            cnt = _n(m.group("rcnt"))
            tgt = ("random_my_follower"
                   if m.group("rside") in ("自己的", "我方")
                   else "random_opp_follower"
                   if m.group("rside") == "敵方"
                   else "random_follower")
        elif m.group("all"):
            cnt = 1
            _a = m.group("all")
            tgt = ("all_other_my_followers"
                   if _a in ("自己的其他全體", "其他全體自己的")
                   else "all_my_followers"
                   if _a in ("自己的全體", "全體自己的",
                             "我方全體", "全體我方")
                   else "all_opp_followers"
                   if _a in ("敵方全體", "全體敵方")
                   else "all_other_followers"
                   if _a in ("所有其他", "其他全體")
                   else "all_followers")
        else:
            _side = (m.group("side1") or m.group("oside")
                     or m.group("oside2"))
            cnt = _n(m.group("cnt1") or m.group("ocnt")
                     or m.group("ocnt2"))
            _other = bool(m.group("ocnt2")) or _side == "其他" \
                or bool(m.group("oother"))
            if _other and _side not in ("敵方", "自己的", "我方",
                                        "自己"):
                tgt = "chosen_other_any_follower"
            elif _side == "敵方":
                tgt = "chosen_opp_follower"
            elif _side in ("自己的", "我方", "自己"):
                tgt = "chosen_my_follower"
            else:
                tgt = "chosen_any_follower"
        _kw = ""
        if m.group("qname"):
            _nm = m.group("qname")
            hit = lookup_token(_nm, token_stat_map)
            if hit:
                _kws = hit.get("keywords") or []
                _kw = _kws[0] if _kws else ""
                if len(_kws) > 1:
                    needs_llm = True  # keyword 欄只承載一個
                acts.append(_act(
                    "transform_follower", hit["atk"], target=tgt,
                    keyword=_kw, hp_value=hit["hp"],
                    token_name=_nm, target_count=cnt,
                    **_filter_cost_kwargs(m.group(0))))
            else:
                # Step26A：具名查不到 needs_llm（sim 佔位）
                acts.append(_act(
                    "transform_follower", 0, target=tgt,
                    token_name=_nm, target_count=cnt,
                    **_filter_cost_kwargs(m.group(0))))
                needs_llm = True
        else:
            _nm = (m.group("name") or "").strip(" 。")
            # 「1/1且擁有【守護】的青蛙」：關鍵字原污染
            # token_name 且遺失，剝出承載（多個只承載一）
            _km = re.findall(r"(?:擁有|與|和)([疾馳突進守護必殺吸血潛伏潛行威壓威懾障壁雙重攻擊三重攻擊]+)", _nm)
            if _km:
                _found = [_KEYWORD_ZH[k] for k in _km
                          if k in _KEYWORD_ZH]
                if _found:
                    _kw = _found[0]
                if len(_km) > 1 or len(_found) != len(_km):
                    needs_llm = True
                _nm = re.sub(r"且?擁有[^的]*的", "", _nm)
                _nm = _nm.strip(" 。與和")
            acts.append(_act(
                "transform_follower", int(m.group("atk")),
                target=tgt, keyword=_kw,
                hp_value=int(m.group("hp")), token_name=_nm,
                target_count=cnt,
                **_filter_cost_kwargs(m.group(0))))
    # 線AE254：變身為牌堆隨機從者複本（壯美明越花全體
    # 變身）與指定戰場任意卡變身（含護符，誠心盡小花
    # 「指定1張戰場上的卡片」）。舊版兩式皆無解析、
    # needs_llm。sim transform_follower source=deck_copy
    # 承載複本身分；任意卡走 chosen_any_card 實體目標。
    if m := re.search(
            r"(?:使自己戰場上全部的從者卡各自|自己戰場上的從者全體|自己的從者全體|全體自己的從者"
            r"|自己全體從者)(?:分別)?變身為[「『]?(?:由)?(自己|敵方)牌堆(?:中)?"
            r"(?:複製的)?隨機1張從者卡(?:的複製)?", seg):
        acts.append(_act(
            "transform_follower", 0, target="all_my_followers",
            source="deck_copy" if m.group(1) == "自己"
            else "opp_deck_copy"))
    elif m := re.search(
            r"(?:使|將)?(?:指定)?1個(自己的|敵方|我方)?從者變身為"
            r"(自己|敵方)牌堆(?:中)?隨機1張從者卡的複製", seg):
        _tside = m.group(1)
        acts.append(_act(
            "transform_follower", 0,
            target=("chosen_my_follower"
                    if _tside in ("自己的", "我方")
                    else "chosen_opp_follower"
                    if _tside == "敵方" else "chosen_any_follower"),
            source="deck_copy" if m.group(2) == "自己"
            else "opp_deck_copy"))
    if m := re.search(
            r"指定1張戰場上的卡片[。，,]?使其變身為"
            r"(?:[「『](?P<qname>[^」』]+)[」』]|(?P<atk>\d+)/(?P<hp>\d+)的?"
            r"(?P<name>[^。；;，,]+)?)", seg):
        if m.group("qname"):
            _nm = m.group("qname")
            hit = lookup_token(_nm, token_stat_map)
            if hit:
                _kws = hit.get("keywords") or []
                acts.append(_act(
                    "transform_follower", hit["atk"],
                    target="chosen_any_card",
                    keyword=_kws[0] if _kws else "",
                    hp_value=hit["hp"], token_name=_nm))
                if len(_kws) > 1:
                    needs_llm = True
            else:
                acts.append(_act(
                    "transform_follower", 0,
                    target="chosen_any_card", token_name=_nm))
                needs_llm = True
        else:
            acts.append(_act(
                "transform_follower", int(m.group("atk")),
                target="chosen_any_card",
                hp_value=int(m.group("hp")),
                token_name=(m.group("name") or "").strip(" 。")))
    # 線C22：期間後綴「操控權，直到回合結束為止」與
    # 「本回合中，奪取」原誤編永久奪取；一併抑制。
    # 線AD254：暫時奪取（直到回合結束）sim 已有歸還機制
    # （steal_follower+duration=until_end_of_turn，回合結束
    # 同實例歸還原控制者），不再標 needs_llm。期間後綴
    # 「操控權，直到回合結束為止」與「本回合中，奪取」同。
    # （「操控權，直到…給予【疾馳】」期間屬授予不在此列：
    # 後綴須緊接操控權且以為止/結束收尾。）
    _temp_steal = bool(
        re.search(r"直到[^。；;]*回合結束[^。；;]*"
                  r"(?:奪取|獲得)[^。；;]*操控權", seg) or
        re.search(r"(?:奪取|獲得)[^。；;]*操控權，?"
                  r"(?:直到|至)[^。；;]*回合結束(?:為止)?(?=[。；;]|$)",
                  seg) or
        re.search(r"本回合中，?(?:奪取|獲得)[^。；;]*操控權",
                  seg))
    _steal_dur = ({"duration": "until_end_of_turn"}
                  if _temp_steal else {})
    if m := re.search(r"(?:奪取|獲得)(?:敵方全體的?|敵方所有|所有敵方"
                        r"|全部敵方)" + _CF + r"從者的操控權"
                        r"|(?:奪取|獲得)敵方" + _CF
                        + r"從者全體的操控權", seg):
        # 線C22：全體語序變體（敵方所有/所有敵方/全部敵方/
        # 敵方從者全體）原無解析，同段有其他動作時靜默丟棄。
        acts.append(_act("steal_follower", target="all_opp_followers",
                         **_steal_dur,
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:隨機(?:奪取|獲得)|(?:奪取|獲得)隨機)"
                        + _NUM + r"個" + _CF + r"敵方" + _CF
                        + r"從者的操控權", seg) or \
            re.search(r"隨機(?:奪取|獲得)敵方的?" + _NUM + r"個" + _CF
                      + r"從者的操控權", seg):
        # 線C22：「奪取隨機N個」「隨機奪取敵方的N個」原無解析。
        acts.append(_act("steal_follower",
                         target="random_opp_follower",
                         target_count=_n(m.group(1)),
                         **_steal_dur,
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:奪取|獲得)" + _NUM + r"個" + _CF + r"敵方" + _CF
                      + r"從者的操控權", seg) or \
            re.search(r"(?:奪取|獲得)敵方的?" + _NUM + r"個" + _CF
                      + r"從者的操控權", seg) or \
            re.search(r"(?:奪取|獲得)" + _CF + _NUM + r"個" + _CF
                      + r"敵方" + _CF + r"從者的操控權", seg):
        # 線C22：陣營前置「奪取敵方的N個」與費用前置
        # 「奪取費用N以下的N個敵方」原無解析。
        acts.append(_act("steal_follower", target="chosen_opp_follower",
                         target_count=_n(m.group(1)),
                         **_steal_dur,
                         **_filter_cost_kwargs(m.group(0))))

    # --- 費用修正（Step25B/26B duration + 費用過濾）---
    # 線D17：全手牌減費認「減少」/法術卡/手牌中的所有/
    # 自己的手牌所有（原 needs_llm 或同段有其他動作時
    # 靜默丟棄）；敵方手牌減費原誤作用自己手牌、敵方的
    # 手牌費用+N 原誤判 my_leader，皆以 target 標陣營。
    # 線A36：費用變為N倍/一半原誤作 set_cost_hand=N/1 靜默
    # 執行；無倍率承載，標 needs_llm 並遮蔽數字防誤解析
    if re.search(r"(?:費用|消費)(?:變為|變成|改為|設定為)"
                 r"(?:\d+倍|一半|半)", seg):
        needs_llm = True
        seg = re.sub(r"((?:費用|消費)(?:變為|變成|改為|設定為))"
                     r"(?:\d+倍|一半|半)", r"\1X倍", seg)
    # 線G37：下一張卡費用±N/牌組全體費用±N/費用減半無
    # sim 承載，原同段有抽牌時靜默丟棄且不標 needs_llm
    # （單獨出現才因無動作標記）。明示 needs_llm 不臆測。
    if re.search(r"(?:下(?:一|1)張|下張)[^。；;]{0,8}?(?:費用|消費)"
                 r"(?:-|\+|減少|降低|增加|變為|變成)"
                 r"|牌(?:組|堆)中[^。；;]{0,12}?(?:費用|消費)"
                 r"(?:-|\+|減少|降低|增加|變為|變成)"
                 r"|(?:費用|消費)減半", seg):
        needs_llm = True
    cost_duration = _cost_duration_of(seg)
    _FT = {"法術": "spell", "從者": "follower",
           "護符": "amulet", "倒數護符": "countdown_amulet",
           "卡片": ""}
    # 線G24：費用動詞降低/下降/增加/上升/提高原無解析
    # （同段有抽牌時靜默丟棄）；雙方手牌原只作用自己；
    # 隨機/指定 N 張（非 1）原丟棄；職業過濾（中立/龍族
    # 等）原 needs_llm；同段第二筆全手牌修正原被 search
    # 吃掉。統一 finditer 逐筆，雙方拆自己+敵方兩筆
    # （sim cost_*_hand 只認單邊 target）。
    _DEC = r"(?:-|減少|降低|下降)"
    _INC = r"(?:\+|增加|上升|提高)"
    _CLS = "(?:" + "|".join(_CLASS_ZH) + ")"
    _cost_seen = []
    def _emit_hand_cost(atype, val, side, ftype, text, limit=0,
                        lowest=False):
        # 線G37：關鍵字/特徵限定（具有【守護】的/「機械」
        # 特徵的）原手牌減費整段無解析；sim _card_filter_ok
        # 已支援 filter_keyword/filter_trait。
        _q = _tutor_qualifier_kwargs(text)
        _ft = _FT.get(ftype or "", "")
        if _ft == "amulet" and "倒數" in text:
            _ft = "countdown_amulet"  # 線G37 倒數護符限定
        _kw = dict(filter_type=_ft,
                   duration=cost_duration,
                   **({"pick_lowest_cost": True} if lowest else {}),
                   **_filter_cost_kwargs(text),
                   **_class_filter_kwargs(text),
                   **{k: _q[k] for k in
                      ("filter_trait", "filter_keyword")
                      if k in _q})
        _sides = ("my_leader", "opp_leader") if side == "雙方" \
            else (("opp_leader",) if side in ("敵方", "對手")
                  else ("my_leader",))
        for _sd in _sides:
            acts.append(_act(
                atype, val, limit,
                **({"target_count": limit} if limit else {}),
                **({"target": _sd}
                   if atype == "cost_increase_hand"
                   or _sd == "opp_leader" else {}),
                **_kw))
    # 線BT255：每N個計數費用∓M（floor 除法）與費用-X（X除以N）
    # 原靜默變固定∓M／needs_llm。以 value_source+value_divisor
    # 承載：執行值=floor(計數/N)*M。計數來源只認明示關鍵詞，
    # 認不出標 needs_llm 並遮蔽費用數字防固定減費誤執行。
    def _per_count_source(text):
        if "敵方" in text and "墓地" in text:
            return "opp_graveyard"
        if "墓地" in text:
            return "my_graveyard"
        if "敵方" in text and "信仰" in text:
            return "opp_faith_count"
        for _kw, _src in (("證據", "evidence_count"),
                          ("土之印", "earth_sigils"),
                          ("信仰", "faith_count"),
                          ("連携", "rally_count"),
                          ("連擊", "combo_count"),
                          ("敵方場上從者", "opp_board_count"),
                          ("敵方從者", "opp_board_count"),
                          ("場上從者", "my_board_count"),
                          ("自己的從者", "my_board_count"),
                          ("敵方手牌", "opp_hand_count"),
                          ("手牌", "my_hand_count"),
                          ("護符", "my_amulet_count")):
            if _kw in text:
                return _src
        return ""
    _per_m = re.search(
        r"每(?:有)?" + _NUM + r"(?:個|張|點|次)?[^。；;]{0,24}?"
        r"(?:費用|消費)(" + _DEC + r"|" + _INC + r")" + _NUM, seg)
    if _per_m:
        _src = _per_count_source(seg[:_per_m.end()])
        _val = _n(_per_m.group(3))
        if re.fullmatch(_INC, _per_m.group(2)):
            _val = -_val
        _hand_m = re.search(
            r"(敵方|自己|我方)?的?手牌中?的?(?:所有|全部)?"
            r"(法術|從者|護符|卡片)?卡?的?(?:費用|消費)", seg)
        if _src and _hand_m and "此卡" not in seg:
            acts.append(_act(
                "cost_reduce_hand", _val,
                filter_type=_FT.get(_hand_m.group(2) or "", ""),
                duration=cost_duration,
                **({"target": "opp_leader"}
                   if _hand_m.group(1) == "敵方" else {}),
                value_source=_src,
                value_divisor=max(1, _n(_per_m.group(1)))))
        elif _src:
            acts.append(_act(
                "cost_reduce_self", _val, duration=cost_duration,
                value_source=_src,
                value_divisor=max(1, _n(_per_m.group(1)))))
        else:
            needs_llm = True
        seg = seg[:_per_m.start()] + seg[_per_m.end():]
    elif var_src and not _var_cost_handled and \
            re.search(r"(?:費用|消費)\s*-\s*X", seg):
        _hand_m = re.search(
            r"(敵方|自己|我方)?的?手牌中?的?(?:所有|全部)?"
            r"(法術|從者|護符|卡片)?卡?的?(?:費用|消費)\s*-\s*X", seg)
        _kw = {"value_source": var_src, "base_value": var_base,
               **({"value_divisor": var_divisor}
                  if var_divisor > 1 else {})}
        if _hand_m and "此卡" not in seg:
            acts.append(_act(
                "cost_reduce_hand", var_mult,
                filter_type=_FT.get(_hand_m.group(2) or "", ""),
                duration=cost_duration,
                **({"target": "opp_leader"}
                   if _hand_m.group(1) == "敵方" else {}), **_kw))
        else:
            acts.append(_act("cost_reduce_self", var_mult,
                             duration=cost_duration, **_kw))
        seg = re.sub(r"(?:費用|消費)\s*-\s*X", "費用", seg)
    for m in re.finditer(
            r"(雙方|敵方|自己|我方)?的?手牌中?的?(?:所有|全部)"
            + _CF + r"(?:" + _CLS + r")?"
            + r"(法術|從者|護符|卡片)卡?的?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        _cost_seen.append(m.span())
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(3))
            else "cost_reduce_hand",
            _n(m.group(4)), m.group(1), m.group(2), m.group(0))
    # 線G37：職業/關鍵字/特徵限定手牌費用（手牌中精靈卡/
    # 所有精靈卡/具有【守護】的從者卡/「機械」特徵的/
    # 倒數護符卡）原整段無解析，同段抽牌時靜默丟棄且
    # 不標 needs_llm；set_cost 版同。類型可省略（精靈卡）。
    _HQ = (r"(?:(?:具有|擁有)(?:「[^」]+」特徵的"
           r"|【?[^】的]+】?的)|倒數(?=護符)|" + _CLS + r")")
    for m in re.finditer(
            r"(雙方|敵方|對手|自己|我方)?的?手牌中?的?"
            r"(?:所有|全部)?" + _CF + _HQ
            + r"(倒數護符|法術|從者|護符|卡片)?卡?的?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        if any(m.start() < b and a < m.end()
               for a, b in _cost_seen) or re.search(
                r"(?:隨機|指定)(?:\d+|[一二兩三四五六七八九十])張$",
                seg[:m.start()]):
            continue
        _cost_seen.append(m.span())
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(3))
            else "cost_reduce_hand",
            _n(m.group(4)), m.group(1), m.group(2), m.group(0))
    if not cost_duration:
        for m in re.finditer(
                r"(雙方|敵方|對手|自己|我方)?的?手牌中?的?"
                r"(?:所有|全部)?" + _CF + _HQ
                + r"(倒數護符|法術|從者|護符|卡片)?卡?的?"
                r"(?:費用|消費)(?:變為|變成|改為|設定為)"
                + _NUM, seg):
            if any(m.start() < b and a < m.end()
                   for a, b in _cost_seen):
                continue
            _cost_seen.append(m.span())
            _emit_hand_cost("set_cost_hand", _n(m.group(3)),
                            m.group(1), m.group(2), m.group(0))
    # 線G37：N張限定手牌費用（手牌中隨機1張精靈卡/
    # 隨機1張手牌中精靈卡）原整段無解析靜默丟棄。
    for m in re.finditer(
            r"(雙方|敵方|對手|自己|我方)?的?手牌中(?:隨機)?"
            + _NUM + r"張(?:隨機)?" + _CF + _HQ
            + r"(倒數護符|法術|從者|護符|卡片)?卡?的?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        if any(m.start() < b and a < m.end()
               for a, b in _cost_seen):
            continue
        _cost_seen.append(m.span())
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(4))
            else "cost_reduce_hand",
            _n(m.group(5)), m.group(1), m.group(3), m.group(0),
            limit=_n(m.group(2)))
    for m in re.finditer(
            r"(?:隨機|指定)" + _NUM
            + r"張(雙方|敵方|對手|自己|我方)?的?手牌中?" + _CF
            + _HQ
            + r"(倒數護符|法術|從者|護符|卡片)?卡?的?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        if any(m.start() < b and a < m.end()
               for a, b in _cost_seen):
            continue
        _cost_seen.append(m.span())
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(4))
            else "cost_reduce_hand",
            _n(m.group(5)), m.group(2), m.group(3), m.group(0),
            limit=_n(m.group(1)))
    if not _cost_seen:
        # 無「所有」舊式：自己的手牌…法術的費用/手牌中卡片
        # 的費用/自己手牌的卡片費用（全手牌語意）
        if m := re.search(r"自己的手牌[^。；;]*?" + _CF
                          + r"(法術|從者)的(?:費用|消費)" + _DEC + _NUM,
                          seg) or \
                re.search(r"(敵方|自己|我方)?的?手牌中?" + _CF
                          + r"(?:的)?(法術|從者|護符|卡片)卡?的?(?:費用|消費)"
                          + _DEC + _NUM, seg):
            if len(m.groups()) == 3:
                _emit_hand_cost("cost_reduce_hand", _n(m.group(3)),
                                m.group(1), m.group(2), m.group(0))
            else:
                _emit_hand_cost("cost_reduce_hand", _n(m.group(2)),
                                None, m.group(1), m.group(0))
    if not _cost_seen:
        if m := re.search(r"(敵方|自己|我方)?的?手牌中?" + _CF
                          + r"(?:的)?(法術|從者|護符|卡片)卡?的?(?:費用|消費)"
                          + _INC + _NUM, seg):
            _emit_hand_cost("cost_increase_hand", _n(m.group(3)),
                            m.group(1), m.group(2), m.group(0))
    # N 張（隨機/指定）手牌費用修正：secondary=N 上限
    for m in re.finditer(
            r"(雙方|敵方|自己|我方)?的?手牌中(?:隨機)?" + _NUM
            + r"張(?:隨機)?" + _CF
            + r"(法術|從者|護符)?(?:卡片|卡)?的?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        if any(m.start() < b and a < m.end()
               for a, b in _cost_seen):
            continue
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(4))
            else "cost_reduce_hand",
            _n(m.group(5)), m.group(1), m.group(3), m.group(0),
            limit=_n(m.group(2)))
    # 指定手牌中 N 張卡片，使其費用±N
    if m := re.search(r"指定(?:自己|我方|敵方)?的?手牌中" + _NUM
                      + r"張" + _CF
                      + r"(法術|從者|護符)?(?:卡片|卡)?，?使其(?:費用|消費)"
                      + r"(" + _DEC + r"|" + _INC + r")" + _NUM,
                      seg):
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(3))
            else "cost_reduce_hand",
            _n(m.group(4)),
            "敵方" if "敵方" in m.group(0) else None,
            m.group(2), m.group(0), limit=_n(m.group(1)))
    # 線G33：隨機/指定N張手牌語序（隨機2張手牌費用-1/
    # 敵方隨機1張手牌費用+1/指定1張敵方手牌使其費用+2）
    # 原被裸手牌句式吃掉變全手牌、陣營遺失誤作用自己；
    # 費用最高手牌原同段抽牌時靜默丟棄（sim limit 取
    # 印刷費用最高者，limit=1 精確承載），費用最低無
    # 承載（limit 固定取最高）明示 needs_llm 不靜默。
    for m in re.finditer(
            r"(?:(雙方|敵方|對手|自己|我方)的?)?(?:隨機|指定)"
            + _NUM + r"張(敵方|對手|自己|我方)?的?手牌"
            r"(?:，?使其)?(?:的)?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        _cost_seen.append(m.span())
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(4))
            else "cost_reduce_hand",
            _n(m.group(5)), m.group(3) or m.group(1), None,
            m.group(0), limit=_n(m.group(2)))
    if not cost_duration:
        for m in re.finditer(
                r"(?:(雙方|敵方|對手|自己|我方)的?)?(?:隨機|指定)"
                + _NUM + r"張(敵方|對手|自己|我方)?的?手牌"
                r"(?:，?使其)?(?:的)?(?:費用|消費)"
                r"(?:變為|變成|改為|設定為)" + _NUM, seg):
            _cost_seen.append(m.span())
            _emit_hand_cost("set_cost_hand", _n(m.group(4)),
                            m.group(3) or m.group(1), None,
                            m.group(0), limit=_n(m.group(2)))
    for m in re.finditer(
            r"(雙方|敵方|對手|自己|我方)?的?手牌中"
            r"(?:費用|消費)(最高|最低)的?(?:1張)?"
            r"(法術|從者|護符)?(?:卡片|卡)?(?:的)?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        _cost_seen.append(m.span())
        # 線A36：費用最低以 pick_lowest_cost 承載（原只標
        # needs_llm，sim limit 固定取最高）
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(4))
            else "cost_reduce_hand",
            _n(m.group(5)), m.group(1), m.group(3),
            m.group(0), limit=1, lowest=m.group(2) == "最低")
    if not cost_duration:
        for m in re.finditer(
                r"(雙方|敵方|對手|自己|我方)?的?手牌中"
                r"(?:費用|消費)(最高|最低)的?(?:1張)?"
                r"(法術|從者|護符)?(?:卡片|卡)?(?:的)?(?:費用|消費)"
                r"(?:變為|變成|改為|設定為)" + _NUM, seg):
            _cost_seen.append(m.span())
            _emit_hand_cost("set_cost_hand", _n(m.group(4)),
                            m.group(1), m.group(3), m.group(0),
                            limit=1, lowest=m.group(2) == "最低")
    # 線G28：裸手牌費用±N（自己的手牌費用-1/敵方手牌
    # 費用+1/雙方手牌費用-1）原無解析；手牌費用變為N
    # （全手牌/類型/N張/指定N張）原無動作，同段有抽牌時
    # 靜默丟棄。set_cost_hand 由 sim 存 _set_cost；帶
    # duration 者無到期軌承載，不編（維持 needs_llm）。
    for m in re.finditer(
            r"(雙方|敵方|對手|自己|我方)?的?(?:所有|全部)?手牌"
            r"(?:全部|所有)?的?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        if any(m.start() < b and a < m.end()
               for a, b in _cost_seen):
            continue
        _emit_hand_cost(
            "cost_increase_hand"
            if re.fullmatch(_INC, m.group(2))
            else "cost_reduce_hand",
            _n(m.group(3)), m.group(1), None, m.group(0))
    if not cost_duration:
        for m in re.finditer(
                r"(雙方|敵方|對手|自己|我方)?的?手牌中?的?"
                r"(?:所有|全部)?" + _CF + r"(?:" + _CLS + r")?"
                + r"(法術|從者|護符|卡片)?卡?的?(?:費用|消費)"
                + r"(?:變為|變成|改為|設定為)" + _NUM, seg):
            if any(m.start() < b and a < m.end()
                   for a, b in _cost_seen):
                continue
            _emit_hand_cost("set_cost_hand", _n(m.group(3)),
                            m.group(1), m.group(2), m.group(0))
        for m in re.finditer(
                r"(雙方|敵方|對手|自己|我方)?的?手牌中(?:隨機)?"
                + _NUM + r"張(?:隨機)?" + _CF
                + r"(法術|從者|護符)?(?:卡片|卡)?的?(?:費用|消費)"
                + r"(?:變為|變成|改為|設定為)" + _NUM, seg):
            _emit_hand_cost("set_cost_hand", _n(m.group(4)),
                            m.group(1), m.group(3), m.group(0),
                            limit=_n(m.group(2)))
        if m := re.search(
                r"指定(自己|我方|敵方|對手)?的?手牌中" + _NUM
                + r"張" + _CF
                + r"(法術|從者|護符)?(?:卡片|卡)?，?使其(?:費用|消費)"
                + r"(?:變為|變成|改為|設定為)" + _NUM, seg):
            _emit_hand_cost("set_cost_hand", _n(m.group(4)),
                            m.group(1), m.group(3), m.group(0),
                            limit=_n(m.group(2)))
    # 線BL255：動態自身減費——「<計數>每有/每增加1，此卡
    # 費用-N」與「此卡費用減少等同於<計數>」原誤編無條件
    # -N（計數 0 亦減、計數 3 仍只減 N）。以 value_source
    # 承載即時重算；每 N>1 個才減（floor 除法）無欄位
    # 承載，標 needs_llm 且不產生錯誤固定減費。
    _dyn_cost_spans = []
    for m in re.finditer(
            r"([^。；;，,]{2,24}?)(?:每有|每增加|每多)" + _NUM
            + r"(?:個|張|點|次)?[，,]?\s*"
            r"(?:此卡|這張卡片?|此從者|自身)(?:的)?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        _dyn_cost_spans.append(m.span())
        _src = (_value_source_of(m.group(1))
                or _value_source_of(m.group(1) + "數量"))
        if _n(m.group(2)) != 1 or not _src:
            needs_llm = True
            continue
        acts.append(_act(
            "cost_reduce_self",
            -_n(m.group(4)) if re.fullmatch(_INC, m.group(3))
            else _n(m.group(4)),
            duration=cost_duration, value_source=_src))
    if m := re.search(
            r"(?:此卡|這張卡片?|此從者|自身)(?:的)?(?:費用|消費)"
            r"(?:減少|降低)等同於([^。；;，,]+)", seg):
        _dyn_cost_spans.append(m.span())
        _src = _value_source_of(m.group(1))
        if _src:
            acts.append(_act("cost_reduce_self", 1,
                             duration=cost_duration,
                             value_source=_src))
        else:
            needs_llm = True
    # 自身費用修正：此卡/此從者/自身 ±N（+N 以負減費承載，
    # sim 靜態 cost-=value、手牌觸發累積皆支援負值）
    for m in re.finditer(
            r"(?:此卡|這張卡片?|此從者|自身)(?:的)?(?:費用|消費)"
            + r"(" + _DEC + r"|" + _INC + r")" + _NUM, seg):
        if any(a <= m.start() < b for a, b in _dyn_cost_spans):
            continue
        acts.append(_act(
            "cost_reduce_self",
            -_n(m.group(2)) if re.fullmatch(_INC, m.group(1))
            else _n(m.group(2)),
            duration=cost_duration))
    # 線G28：變成/改為/設定為、自身/此從者主體原無解析
    if m := re.search(r"(?:此卡|這張卡片?|此從者|自身)(?:的)?(?:費用|消費)"
                      r"(?:變為|變成|改為|設定為)" + _NUM, seg):
        acts.append(_act("set_cost_self", _n(m.group(1)),
                         duration=cost_duration))

    # 線JS2b：抽/加入後「使其消費-N」指剛入手者（模式2抽2
    # 消費-8原遺失）；無剛入手動作時其指代不明，不臆測。
    if any(a["action_type"] in ("draw", "draw_until", "tutor",
                                "add_to_hand", "copy_to_hand",
                                "copy_leftmost_hand")
           for a in acts):
        for m in re.finditer(r"使其(?:費用|消費)(" + _DEC
                             + r"|" + _INC + r")" + _NUM, seg):
            acts.append(_act(
                "cost_increase_hand"
                if re.fullmatch(_INC, m.group(1))
                else "cost_reduce_hand",
                _n(m.group(2)), target="just_added_hand",
                duration=cost_duration))
    # --- 棄牌/洗回/生命上限/證據/融合（Step34A 全部=9 張上限）---
    # 線D18：主體（雙方/敵方/對手）全棄原誤捨自己；隨機/敵方
    # +類型遺失 random/target；手牌中N張/將N張手牌捨棄/費用
    # 為N/所有類型卡原無動作（收益免費）。sim 已支援
    # both_players/opp_leader/filter_type/filter_cost/random。
    _FT = {"法術": "spell", "從者": "follower", "護符": "amulet"}
    # 線AN254：指定/選擇棄牌句式原靜默漏解析（收益免費、
    # needs_llm 亦未標）：官方「指定1張自己手牌中的卡片。
    # 將其捨棄。」（override 實例）、「選擇1張自己的手牌
    # 捨棄」、「指定自己手牌1張捨棄」、「指定捨棄手牌2張」。
    # 指定棄僅己手（定版），sim 以啟發式選牌近似玩家指定
    # （Step161），不標 random_choice。
    _disc_m = (
        re.search(r"(?:指定|選擇)" + _NUM
                  + r"張(?:自己的?)?手牌中?(?:的)?"
                  r"(法術|從者|護符)?(?:卡片|卡)?"
                  r"(?:。|，)?(?:將其)?(?:捨棄|棄置)", seg)
        or re.search(r"(?:指定|選擇)(?:自己)?的?" + _NUM
                     + r"張手牌(?:。|，)?(?:將其)?(?:捨棄|棄置)",
                     seg)
        or re.search(r"(?:指定|選擇)(?:自己)?手牌" + _NUM
                     + r"張(?:捨棄|棄置)", seg)
        or re.search(r"(?:指定|選擇)(?:捨棄|棄置)手牌" + _NUM
                     + r"張", seg))
    if _disc_m:
        _dtype = (_disc_m.group(2)
                  if _disc_m.lastindex and _disc_m.lastindex >= 2
                  else None)
        acts.append(_act(
            "discard_hand", _n(_disc_m.group(1)),
            **({"filter_type": _FT[_dtype]}
               if _dtype in _FT else {})))
    elif re.search(r"雙方(?:玩家)?各?(?:隨機)?(?:捨棄|棄置)"
                 r"(?:所有|全部)手牌", seg):
        acts.append(_act("discard_hand", 9, target="both_players"))
    elif re.search(r"(?:敵方|對手)(?:玩家)?[^。；;]{0,12}?"
                   r"(?:捨棄|棄置)(?:所有|全部)手牌", seg):
        acts.append(_act("discard_hand", 9, target="opp_leader"))
    elif re.search(r"(?:捨棄|棄置)(?:自己|我方)?(?:所有|全部)的?手牌"
                   r"|將(?:自己|我方)?(?:所有|全部)的?手牌(?:捨棄|棄置)"
                   r"|手牌全部捨棄", seg):
        acts.append(_act("discard_hand", 9))
    elif m := re.search(r"雙方(?:玩家)?各(隨機)?(?:捨棄|棄置)"
                        + _NUM + r"張手牌", seg):
        # Step72：雙方捨牌（原只捨自己）；Step161 隨機標記
        acts.append(_act("discard_hand", _n(m.group(2)),
                         target="both_players",
                         **({"random_choice": True}
                            if m.group(1) else {})))
    elif m := re.search(r"(?:使)?敵方(?:玩家)?[^。；;]{0,12}?"
                        r"(隨機)?(?:捨棄|棄置)" + _NUM + r"張手牌", seg):
        # Step72：敵方捨牌（原誤捨自己手牌）；Step161 隨機標記
        acts.append(_act("discard_hand", _n(m.group(2)),
                         target="opp_leader",
                         **({"random_choice": True}
                            if m.group(1) else {})))
    elif m := re.search(r"雙方(?:玩家)?(隨機)?(?:捨棄|棄置)"
                        + _NUM + r"張手牌", seg):
        # 線A23：雙方無「各」原只捨自己
        acts.append(_act("discard_hand", _n(m.group(2)),
                         target="both_players",
                         **({"random_choice": True}
                            if m.group(1) else {})))
    elif m := re.search(r"(?:使)?(?:敵方|對手)(?:玩家)?[^。；;]{0,12}?"
                        r"(隨機)?(?:捨棄|棄置)" + _NUM
                        + r"張(法術|從者|護符)(?:卡片|卡)", seg):
        # 線A23：敵方+類型原遺失 target/random，誤捨自己
        acts.append(_act("discard_hand", _n(m.group(2)),
                         target="opp_leader", filter_type=_FT[m.group(3)],
                         **({"random_choice": True}
                            if m.group(1) else {})))
    elif m := re.search(r"隨機(?:捨棄|棄置)" + _NUM
                        + r"張(法術|從者|護符)(?:卡片|卡)", seg):
        acts.append(_act("discard_hand", _n(m.group(1)),
                         filter_type=_FT[m.group(2)],
                         random_choice=True))
    elif re.search(r"(?:捨棄|棄置)" + _NUM
                   + r"張(?:法術|從者|護符)卡或(?:法術|從者|護符)卡", seg):
        # 線A23：或類型 filter 單欄承載不了，標 needs_llm 不誤捨單一類型
        needs_llm = True
    elif m := re.search(r"(?:捨棄|棄置)(?:手牌中)?(?:所有|全部)"
                        r"(法術|從者|護符)(?:卡片|卡)", seg):
        acts.append(_act("discard_hand", 9, filter_type=_FT[m.group(1)]))
    elif m := re.search(r"(?:捨棄|棄置)" + _NUM
                        + r"張(?:原始消費|原始費用|費用)(?:為)?(\d+)"
                        r"(以上|以下)的?(法術|從者|護符)?(?:卡片|卡|手牌)", seg):
        acts.append(_act("discard_hand", _n(m.group(1)),
                         **({"filter_cost_min": int(m.group(2))}
                            if m.group(3) == "以上"
                            else {"filter_cost_max": int(m.group(2))}),
                         **({"filter_type": _FT[m.group(4)]}
                            if m.group(4) else {})))
    elif m := re.search(r"(?:捨棄|棄置)" + _NUM
                        + r"張(?:原始消費|原始費用|費用)為(\d+)"
                        r"的?(?:手牌|卡片|卡)", seg):
        acts.append(_act("discard_hand", _n(m.group(1)),
                         filter_cost=int(m.group(2))))
    elif m := re.search(r"(?:捨棄|棄置)(?:手牌中|手牌中的)?(隨機)?"
                        + _NUM + r"張(?:卡片|卡)", seg):
        # 線A23：捨棄手牌中N張卡片原無動作、收益免費
        acts.append(_act("discard_hand", _n(m.group(2)),
                         **({"random_choice": True}
                            if m.group(1) else {})))
    elif m := re.search(r"將(?:手牌中)?(隨機)?" + _NUM
                        + r"張(?:手牌|卡片|卡)(?:捨棄|棄置)", seg):
        acts.append(_act("discard_hand", _n(m.group(2)),
                         **({"random_choice": True}
                            if m.group(1) else {})))
    elif m := re.search(r"(?:捨棄|棄置)" + _NUM
                        + r"張(?:原始消費|原始費用|費用)(?:為)?(\d+)"
                        r"(以上|以下)的手牌", seg):
        acts.append(_act("discard_hand", _n(m.group(1)),
                         **({"filter_cost_min": int(m.group(2))}
                            if m.group(3) == "以上"
                            else {"filter_cost_max": int(m.group(2))})))
    elif re.search(r"(?:捨棄|棄置)(?:手牌中)?(?:費用|攻擊力|生命值)"
                   r"(?:最高|最低)的(?:卡片|卡|從者|法術|護符)", seg):
        # Step74：最高/最低 filter 無欄位承載；保留 discard
        # 數量並標 needs_llm，compile 端另抑制收益 branch
        # （原捨棄段消失、收益免費靜默執行）。
        acts.append(_act("discard_hand", 1))
        needs_llm = True
    elif m := re.search(r"(?:捨棄|棄置)" + _NUM
                        + r"張(法術|從者|護符)(?:卡片|卡)", seg):
        # Step74：捨棄1張法術卡（原未解析、收益免費）
        acts.append(_act("discard_hand", _n(m.group(1)),
                         filter_type={"法術": "spell", "從者": "follower",
                                      "護符": "amulet"}[m.group(2)]))
    elif re.search(r"(?:捨棄|棄置)該(法術|從者|護符|卡片)", seg):
        _k = re.search(r"(?:捨棄|棄置)該(法術|從者|護符|卡片)", seg).group(1)
        acts.append(_act("discard_hand", 1,
                         filter_type={"法術": "spell", "從者": "follower",
                                      "護符": "amulet", "卡片": ""}[_k]))
    elif m := re.search(r"(?:捨棄|棄置)" + _NUM
                        + r"張手牌中的(法術|從者|護符)", seg):
        acts.append(_act("discard_hand", _n(m.group(1)),
                         filter_type={"法術": "spell", "從者": "follower",
                                      "護符": "amulet"}[m.group(2)]))
    elif m := re.search(r"將隨機" + _NUM + r"張手牌(?:捨棄|棄置)", seg):
        # Step161：隨機捨棄標 random_choice，sim 以 rng 選牌；
        # 指定捨棄（無隨機字樣）sim 以玩家選擇啟發式選牌。
        acts.append(_act("discard_hand", _n(m.group(1)),
                         random_choice=True))
    elif m := re.search(r"(隨機)?(?:捨棄|棄置|棄)" + _NUM
                        + r"張手牌", seg):
        acts.append(_act("discard_hand", _n(m.group(2)),
                         **({"random_choice": True}
                            if m.group(1) else {})))
    if acts and acts[-1].get("action_type") == "discard_hand":
        # 線A23：再捨棄N張原只算第一筆
        for _m in re.finditer(r"再(?:隨機)?(?:捨棄|棄置)" + _NUM
                              + r"張手牌", seg):
            acts.append(_act("discard_hand", _n(_m.group(1)),
                             **({"target": acts[-1]["target"]}
                                if acts[-1].get("target") else {})))
    if re.search(r"將(?:所有|全部)手牌洗(?:入|回)牌組|將手牌全部洗(?:入|回)牌組", seg):
        acts.append(_act("shuffle_hand_to_deck", 9))
    elif m := re.search(r"將" + _NUM + r"張手牌洗(?:入|回)牌組", seg):
        acts.append(_act("shuffle_hand_to_deck", _n(m.group(1))))
    elif m := re.search(
            r"(?:使|將)?(?:自己)?手牌中隨機" + _NUM
            + r"張(?:卡片|卡)?(?:返回|放回|洗回|洗入)(?:牌堆|牌庫)"
            r"|隨機(?:使|將)?" + _NUM
            + r"張手牌(?:返回|放回|洗回|洗入)(?:牌堆|牌庫)", seg):
        # 線JS3：隨機洗回（10561310 隨機1洗回抽3/10563210
        # 策動隨機2洗回抽2/10564120）原無解析、收益免費；
        # random_choice 標記供 sim rng 真隨機選牌。
        acts.append(_act("shuffle_hand_to_deck",
                         _n(m.group(1) or m.group(2)),
                         random_choice=True))
    elif m := re.search(
            r"(?:使|將)(?:自己)?手牌中" + _NUM
            + r"張(?:卡片|卡)?(?:返回|放回|洗回|洗入)(?:牌堆|牌庫)",
            seg):
        # 線JS3：指定/自選返回牌堆（無隨機字樣）不標
        # random_choice，sim 以啟發式選牌近似玩家指定。
        acts.append(_act("shuffle_hand_to_deck", _n(m.group(1))))
    if m := re.search(
            r"隨機將" + _NUM + r"種與[^。；;]*?已被破壞的"
            r"(從者|護符)?卡?同名[^。；;]*?各1張[^。；;]*?"
            r"(?:增加到|加入)(?:自己的)?手牌", seg):
        # 線JS3：已破壞同名N種各1入手（10572310）原無
        # 解析；distinct_name 不同名各1、非公開入手。
        acts.append(_act(
            "copy_from_destroyed", _n(m.group(1)),
            distinct_name=True,
            **({"filter_type": {"從者": "follower",
                                "護符": "amulet"}[m.group(2)]}
               if m.group(2) else {})))
    elif m := re.search(
            # 線JT255/JT255B：指定手牌返回牌堆（10621120 懶散的
            # 女僕、10711310 人格切換）原整段遺失、只剩檢索/抽牌
            # 收益。[近似] 指定選擇無出牌槽位，sim
            # shuffle_hand_to_deck 以啟發式選費用最高者近似玩家
            # 指定（同指定捨棄 Step161）。
            r"指定" + _NUM + r"張(?:自己|我方)手牌中的卡片。"
            r"使其返回(?:自己的)?牌(?:堆|組)中?", seg):
        acts.append(_act("shuffle_hand_to_deck", _n(m.group(1))))
    # 線C12：生命上限主體區分——敵方主戰者帶 side、負值照記；
    # 從者主體的生命上限+N 語意未查證，標 needs_llm 不誤加主戰者。
    if m := re.search(r"敵方主戰者生命上限([+\-])" + _NUM, seg):
        acts.append(_act("gain_max_hp",
                         _n(m.group(2)) if m.group(1) == "+"
                         else -_n(m.group(2)), side="opp"))
    elif re.search(r"(?:此從者|該從者|自己的從者|敵方從者)"
                   r"[^。；;]*?生命上限[+\-]", seg):
        needs_llm = True
    elif m := re.search(r"生命上限([+\-])" + _NUM, seg):
        acts.append(_act("gain_max_hp",
                         _n(m.group(2)) if m.group(1) == "+"
                         else -_n(m.group(2))))
    if m := re.search(r"證據\+" + _NUM, seg):
        acts.append(_act("gain_evidence", _n(m.group(1))))
    if m := re.search(r"證據-" + _NUM, seg):
        # Step136：證據-N 為消耗場上證據護符攜帶數
        acts.append(_act("gain_evidence", -_n(m.group(1))))
    if m := re.search(r"將手牌中" + _NUM
                      + r"張(從者|法術|護符|卡片)(?:卡片|卡)?"
                      r"與此卡(?:進行)?融合", seg):
        # 線A20：護符卡/進行融合變體原未解析（收益免費）；
        # 素材類型以 filter_type 承載，sim 依此選素材
        # （原一律只融從者，護符素材句式融錯牌）。
        acts.append(_act(
            "fuse", _n(m.group(1)),
            filter_type={"從者": "follower", "法術": "spell",
                         "護符": "amulet", "卡片": ""}[m.group(2)]))

    # 線AW254：主戰者屏障授予（障壁定義含主戰者；原落入
    # 從者關鍵字分支誤歸 self/全體）。僅 barrier 有主戰者
    # 語意，其他關鍵字給主戰者維持原路徑/needs_llm。
    if m := re.search(
            r"(自己的|我方|敵方|雙方)?主戰者[^。；;]{0,8}?"
            r"(?:獲得|給予|賦予)[^。；;]{0,6}【?障壁】?", seg):
        _side = m.group(1)
        acts.append(_act(
            "gain_keyword", keyword="barrier",
            target=("opp_leader" if _side == "敵方"
                    else "both_leaders" if _side == "雙方"
                    else "my_leader")))
    # --- 給予關鍵字（全體/指定/自身；Step34A 敵方目標）---
    for zh, en in _KEYWORD_ZH.items():
        # 線E33：牌庫中從者授予無 sim 承載（原誤歸 self
        # 靜默授予自身）；引號內無視守護授予他人亦無承載
        # （原誤授全體守護+自身 ignore_ward），皆明示
        # needs_llm 不誤執行
        if zh == "障壁" and re.search(
                r"主戰者[^。；;]{0,8}?(?:獲得|給予|賦予)"
                r"[^。；;]{0,6}【?障壁】?", seg):
            continue
        if re.search(rf"牌庫中(?:的)?[^。；;]{{0,16}}從者"
                     rf"[^。；;]{{0,12}}(?:獲得|給予|賦予)"
                     rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            needs_llm = True
            continue
        if zh == "守護" and re.search(
                r"(?:無視【?守護】?|攻擊不受【?守護】?(?:的)?影響)",
                seg):
            _stripped = re.sub(
                r"(?:無視【?守護】?(?:進行)?攻擊?"
                r"|攻擊不受【?守護】?(?:的)?影響)", "", seg)
            if "守護" not in _stripped:
                if re.search(r"(?:使|給予|賦予)[^。；;]{0,24}?"
                             r"(?:獲得|給予|賦予)「", seg):
                    needs_llm = True
                continue
        if en == "barrier" and (m := re.search(
                rf"(?:給予|賦予|使)(自己的|我方|敵方)?主戰者"
                rf"[^。；;]{{0,6}}(?:獲得)?【?{zh}】?", seg)):
            # 線AL254：主戰者屏障（原落入 self 誤授自身從者）
            acts.append(_act(
                "gain_keyword", keyword=en,
                target=("opp_leader" if m.group(1) == "敵方"
                        else "my_leader"),
                duration=duration))
        elif (m := re.search(rf"(?:(?:給予|賦予)?隨機|隨機(?:給予|賦予)){_NUM}個(敵方|自己的|我方)?從者[^。；;]{{0,8}}【?{zh}】?"
                          rf"|隨機(?:給予|賦予|使){_NUM}個(敵方|自己的|我方)?從者[^。；;]{{0,8}}【?{zh}】?", seg)) and \
                not re.search(r"失去|移除",
                              seg[max(0, m.start() - 4):m.end()]):
            # Step74：隨機目標賦予關鍵字（原誤歸自身 self）
            _side = m.group(2) or m.group(4)
            tgt = ("random_my_follower" if _side in ("自己的", "我方")
                   else "random_opp_follower" if _side == "敵方"
                   else "random_follower")
            acts.append(_act("gain_keyword", keyword=en, target=tgt,
                             target_count=_n(m.group(1) or m.group(3)),
                             duration=duration))
        elif m := re.search(rf"隨機(?:的)?(敵方|自己的|我方)從者[^。；;]{{0,8}}【?{zh}】?", seg):
            tgt = ("random_my_follower" if m.group(1) in ("自己的", "我方")
                   else "random_opp_follower")
            acts.append(_act("gain_keyword", keyword=en, target=tgt,
                             duration=duration))
        elif re.search(rf"(?:給予|賦予)(?:敵方全體從者|所有敵方從者)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:敵方全體從者|所有敵方從者)[^。；;]{{0,8}}?(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_opp_followers", duration=duration))
        elif re.search(rf"(?:給予|賦予)(?:敵方從者全體|敵方全部從者)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:敵方從者全體|敵方全部從者)[^。；;]{{0,8}}?(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E22：從者全體語序（原誤歸 self，敵方全體授予
            # 變成給自己；自己的從者全體同例見下）
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_opp_followers", duration=duration))
        elif m := re.search(rf"(?:給予|賦予)" + _NUM + rf"個(敵方|自己的|我方)?從者[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E22：多指定授予（原 N>=2 誤歸 self 且無計數）
            tgt = ("chosen_my_follower" if m.group(2) in ("自己的", "我方")
                   else "chosen_opp_follower" if m.group(2) == "敵方"
                   else "chosen_any_follower")
            acts.append(_act("gain_keyword", keyword=en, target=tgt,
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif re.search(rf"(?:自己的全體從者|自己全體從者|我方全體從者"
                     rf"|自己的從者全體|自己從者全體|我方從者全體"
                     rf"|自己的全部從者|我方全部從者)"
                     rf"[^。；;]{{0,8}}?(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:給予|賦予)(?:自己的全體從者|自己的從者全體"
                          rf"|我方從者全體|我方全體從者)[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_my_followers", duration=duration))
        elif re.search(rf"(?:自己的|自己|我方)(?:的)?其他(?:全體從者|從者全體)"
                     rf"[^。；;]{{0,8}}?(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                (re.search(rf"(?:給予|賦予|使)(?:自己的|自己|我方)(?:的)?其他"
                          rf"(?:全體從者|從者全體)[^。；;]{{0,8}}【?{zh}】?", seg)
                 and not re.search(rf"其他(?:全體從者|從者全體)"
                                   rf"[^。；;]{{0,8}}(?:失去|移除)", seg)):
            # 線E25：自己的其他全體原誤歸 self／雙方其他
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_other_my_followers",
                             duration=duration))
        elif re.search(rf"(?:其他全體從者|所有其他從者|其他所有從者)"
                     rf"[^。；;]{{0,8}}?(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:給予|賦予)其他全體從者[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線G16：其他全體不含自身（原誤歸 all_followers 含自身、
            # 所有其他從者未解析）
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_other_followers", duration=duration))
        elif "手牌" not in seg and (re.search(rf"(?:使|給予|賦予)(?:所有從者|全體從者|雙方全體從者|雙方從者全體|雙方全部從者)(?![^。；;]{{0,8}}?(?:失去|移除))[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?<!敵方)(?<!自己的)(?:所有從者|全體從者|雙方從者全體|雙方全部從者)[^。；;]{{0,8}}?(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg)):
            # Step72：全體/所有從者=雙方（原誤歸自己全體/自身）
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_followers", duration=duration))
        elif m := re.search(rf"(?:使|給予|賦予)?{_NUM}個其他自己的從者[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E27：1個其他自己的原誤歸 self
            acts.append(_act("gain_keyword", keyword=en,
                             target="chosen_other_my_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif re.search(rf"(?:使|給予|賦予)?(?<!個)其他自己的從者[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg) and \
                not re.search(rf"其他自己的從者[^。；;]{{0,8}}(?:失去|移除)", seg):
            # 線E27：其他自己的從者獲得/給予其他自己的原誤歸
            # self 或 needs_llm（自己的其他語序原已正確）
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_other_my_followers",
                             duration=duration))
        elif (m := re.search(rf"(?:使|給予|賦予)?隨機{_NUM}個"
                            rf"(?:其他敵方|敵方其他)從者"
                            rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"隨機(?:使|給予|賦予){_NUM}個"
                          rf"(?:其他敵方|敵方其他)從者"
                          rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(rf"從者[^。；;]{{0,10}}(?:失去|移除)"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E30：其他敵方=敵方全體（來源在自己場，敵方皆
            # 為其他），原誤歸 self 靜默授予自身
            acts.append(_act("gain_keyword", keyword=en,
                             target="random_opp_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif (m := re.search(rf"(?:使|給予|賦予)?{_NUM}個"
                            rf"(?:其他敵方|敵方其他)從者"
                            rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(rf"從者[^。；;]{{0,10}}(?:失去|移除)"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="chosen_opp_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif re.search(rf"(?:使|給予|賦予)?(?:其他敵方|敵方其他)從者"
                       rf"(?:全體[^。；;]{{0,8}}?(?:獲得)?"
                       rf"|[^。；;]{{0,8}}?獲得)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg) and \
                not re.search(rf"(?:其他敵方|敵方其他)從者"
                              rf"[^。；;]{{0,8}}(?:失去|移除)", seg) and \
                not re.search(rf"移除[^。；;]{{0,10}}從者"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_opp_followers",
                             duration=duration))
        elif (m := re.search(rf"(?:使|給予|賦予)?隨機{_NUM}個"
                            rf"(?:其他自己的|其他我方|我方其他)從者"
                            rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(rf"從者[^。；;]{{0,10}}(?:失去|移除)"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="random_other_my_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif (m := re.search(rf"(?:使|給予|賦予)?{_NUM}個"
                            rf"(?:其他我方|我方其他)從者"
                            rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(rf"從者[^。；;]{{0,10}}(?:失去|移除)"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E30：2個其他我方原誤歸 self（E27 僅其他自己的）
            acts.append(_act("gain_keyword", keyword=en,
                             target="chosen_other_my_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif re.search(rf"(?:使|給予|賦予)?(?:其他我方|我方其他"
                       rf"|自己其他)從者(?:全體[^。；;]{{0,8}}?(?:獲得)?"
                       rf"|[^。；;]{{0,8}}?獲得)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg) and \
                not re.search(rf"(?:其他我方|我方其他|自己其他)從者"
                              rf"[^。；;]{{0,8}}(?:失去|移除)", seg):
            # 線E30：其他我方原誤歸 self、我方其他原 needs_llm
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_other_my_followers",
                             duration=duration))
        elif (m := re.search(rf"(?:使|給予|賦予)?隨機{_NUM}個其他從者"
                            rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(rf"從者[^。；;]{{0,10}}(?:失去|移除)"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="random_other_any_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif (m := re.search(rf"(?:使|給予|賦予)?{_NUM}個其他從者"
                            rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(rf"從者[^。；;]{{0,10}}(?:失去|移除)"
                              rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="chosen_other_any_follower",
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif re.search(rf"(?:使|給予|賦予)?(?:雙方)?其他從者"
                       rf"(?:全體[^。；;]{{0,8}}?(?:獲得)?"
                       rf"|[^。；;]{{0,8}}?獲得)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg) and \
                not re.search(rf"其他從者[^。；;]{{0,8}}(?:失去|移除)", seg):
            # 線E30：裸其他從者=雙方其他全體，原 needs_llm
            acts.append(_act("gain_keyword", keyword=en,
                             target="all_other_followers",
                             duration=duration))
        elif (m := re.search(
                rf"(?:使|給予|賦予){_NUM}個(自己的|我方|敵方)"
                rf"(?:具有【?({'|'.join(sorted((k for k in _KEYWORD_ZH if k != zh), key=len, reverse=True))})】?的"
                rf"|【?({'|'.join(sorted((k for k in _KEYWORD_ZH if k != zh), key=len, reverse=True))})】?的?)從者"
                rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?", seg)):
            # 線E30：1個自己的守護從者獲得【必殺】原誤歸 self；
            # filter_keyword 承載（sim eligible 計授予關鍵字）
            acts.append(_act(
                "gain_keyword", keyword=en,
                target=("chosen_opp_follower" if m.group(2) == "敵方"
                        else "chosen_my_follower"),
                target_count=_n(m.group(1)),
                filter_keyword=_KEYWORD_ZH[m.group(3) or m.group(4)],
                duration=duration))
        elif (m := re.search(
                rf"(?:使|給予|賦予)?(自己的|我方|敵方)?"
                rf"(?:具有【?({'|'.join(sorted((k for k in _KEYWORD_ZH if k != zh), key=len, reverse=True))})】?的"
                rf"|【?({'|'.join(sorted((k for k in _KEYWORD_ZH if k != zh), key=len, reverse=True))})】?的?)從者"
                rf"(?:全體[^。；;]{{0,8}}?(?:獲得)?|[^。；;]{{0,8}}?獲得)"
                rf"[^。；;]{{0,6}}【?{zh}】?", seg)) and \
                not re.search(r"從者(?:全體)?[^。；;]{0,8}(?:失去|移除)", seg):
            # 線E30：自己的守護從者（全體）獲得【必殺】原誤歸
            # self；無陣營=雙方守護全體
            acts.append(_act(
                "gain_keyword", keyword=en,
                target=("all_opp_followers" if m.group(1) == "敵方"
                        else "all_my_followers" if m.group(1)
                        else "all_followers"),
                filter_keyword=_KEYWORD_ZH[m.group(2) or m.group(3)],
                duration=duration))
        elif (m := re.search(
                rf"(?:使|給予|賦予)?(?:{_NUM}個)?(自己的|自己|我方|敵方)(?:的)?"
                rf"(已進化|未進化|{_CLASS_PAT}"
                rf"|具有「[^」]+」特徵的"
                rf"|(?:機械|士兵|創造物|巨像|死者)(?=從者)"
                rf"|費用\d+(?:點)?(?:以下|以上)"
                rf"|攻擊力\d+(?:以下|以上)"
                rf"|生命值\d+(?:以下|以上))的?從者(?:全體)?"
                rf"[^。；;]{{0,8}}?(?:獲得)?[^。；;]{{0,6}}【?{zh}】?",
                seg)) and not re.search(
                rf"從者(?:全體)?[^。；;]{{0,8}}(?:失去|移除)", seg):
            # 線E32：過濾授予（已進化/未進化/職業/特徵/費用/
            # 攻防限定）原誤歸 self 靜默授予自身且不標
            # needs_llm；filter 承載（sim eligible 已支援）
            _txt = m.group(0)
            _fkw = {}
            _fkw.update(_filter_cost_kwargs(_txt))
            _fkw.update(_filter_stat_kwargs(_txt))
            _fkw.update(_class_filter_kwargs(_txt))
            if "已進化" in _txt:
                _fkw["filter_evolved"] = 1
            elif "未進化" in _txt:
                _fkw["filter_evolved"] = 0
            _tm = re.search(r"具有「([^」]+)」特徵的", _txt) or \
                re.search(r"(機械|士兵|創造物|巨像|死者)從者", _txt)
            if _tm:
                _fkw["filter_trait"] = _tm.group(1)
            _opp = m.group(2) == "敵方"
            if m.group(1):
                acts.append(_act(
                    "gain_keyword", keyword=en,
                    target=("chosen_opp_follower" if _opp
                            else "chosen_my_follower"),
                    target_count=_n(m.group(1)),
                    duration=duration, **_fkw))
            else:
                acts.append(_act(
                    "gain_keyword", keyword=en,
                    target=("all_opp_followers" if _opp
                            else "all_my_followers"),
                    duration=duration, **_fkw))
        elif m := re.search(rf"(?:使|給予|賦予){_NUM}個(敵方|自己的|我方)?從者"
                            rf"[^。；;]{{0,8}}?獲得[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E28：使1個自己的/敵方從者獲得【X】原誤歸 self
            # （給予語序原已正確）；多指定帶 target_count
            tgt = ("chosen_my_follower" if m.group(2) in ("自己的", "我方")
                   else "chosen_opp_follower" if m.group(2) == "敵方"
                   else "chosen_any_follower")
            acts.append(_act("gain_keyword", keyword=en, target=tgt,
                             target_count=_n(m.group(1)),
                             duration=duration))
        elif re.search(rf"(?:給予|賦予)1個從者[^。；;]{{0,12}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="chosen_any_follower", duration=duration))
        elif re.search(rf"(?:給予|賦予)1個自己的從者[^。；;]{{0,12}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en,
                             target="chosen_my_follower", duration=duration))
        elif (m := re.search(
                rf"(?:使|給予|賦予|指定|選擇)?(自己的|我方|敵方)(?:的)?"
                rf"(其他)?{_NUM}個從者[^。；;]{{0,12}}?"
                rf"(?:獲得|給予|賦予)?[^。；;]{{0,6}}【?{zh}】?",
                seg)) and not re.search(
                rf"從者[^。；;]{{0,12}}(?:失去|移除)", seg):
            # 線T254：陣營在數量前（給予自己的1個從者【疾馳】/
            # 使敵方的1個從者獲得【守護】/選擇…給予其）原誤歸
            # self 靜默授予自身；buff+關鍵字（+2/+2與【疾馳】）
            # 原關鍵字遺失。指定目標承載比照數量在前語序。
            _opp = m.group(1) == "敵方"
            acts.append(_act(
                "gain_keyword", keyword=en,
                target=("chosen_opp_follower" if _opp
                        else "chosen_other_my_follower"
                        if m.group(2) else "chosen_my_follower"),
                target_count=_n(m.group(3)), duration=duration))
        elif "其他從者" not in seg and "其他全體" not in seg and \
                "給予其" not in seg and \
                "手牌" not in seg and \
                not re.search(rf"(?:具有|擁有)【?{zh}】?的[^。；;]*?(?:點傷害|[+-]?\d+/[+-]\d+|攻擊力[+-]\d+|生命值[+-]\d+)"
                              rf"|(?:敵方|自己的|我方)【?{zh}】?從者"
                              rf"|{zh}鬼從者"
                              rf"[^。；;]*?點傷害"
                              # 線E30：守護從者全體+1/+1／守護從者
                              # 獲得【X】是引用他者，原誤授予自身
                              rf"|(?:敵方|自己的|我方)?【?{zh}】?從者"
                              rf"[^。；;]*?(?:[+-]?\d+/[+-]\d+"
                              rf"|攻擊力[+-]\d+|生命值[+-]\d+"
                              rf"|獲得【?|失去【?)"
                              rf"|【?{zh}】?從者(?:"
                              + "|".join(_KEYWORD_ZH) + r")"
                              rf"|(?:給予|賦予)(?:敵方|自己的|我方|其他)"
                              rf"從者【?{zh}】?"
                              rf"|【?{zh}】?從者全體【?(?:"
                              + "|".join(_KEYWORD_ZH) + r")", seg) and \
                re.search(rf"(?:獲得|給予|賦予)[^。；;]{{0,12}}【?{zh}】?", seg):
            # 線C23：具有【X】的…N點傷害是過濾指定，非授予自身
            # 召喚 token 的「具有【X】」不是賦予；上方 pattern 需獲得/給予動詞
            acts.append(_act("gain_keyword", keyword=en, target="self",
                             duration=duration))

    # 線G16：手牌從者賦予關鍵字（原誤歸自身 self 靜默執行）；
    # 全體手牌從者 -> gain_keyword_hand，單體指定無手牌槽 needs_llm
    for zh, en in _KEYWORD_ZH.items():
        if re.search(rf"手牌中(?:的)?(?:所有|全部)從者[^。；;]{{0,8}}"
                     rf"(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:給予|賦予)手牌中(?:的)?(?:所有|全部)從者"
                          rf"[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:自己的|我方)?手牌中(?:的)?從者"
                          rf"(?:全體|全部|所有)[^。；;]{{0,8}}"
                          rf"(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?",
                          seg):
            # 線E33：手牌中從者全體語序原 needs_llm 無動作
            if not any(a["action_type"] == "gain_keyword_hand"
                       and a.get("keyword") == en for a in acts):
                acts.append(_act("gain_keyword_hand", keyword=en,
                                 duration=duration))
        elif re.search(rf"手牌[^。；;]{{0,12}}(?:獲得|給予|賦予)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg) and not any(
                a.get("keyword") == en for a in acts):
            needs_llm = True
    # 線C18：土之印增減逐筆（原只取第一筆、敵方/雙方誤歸
    # 自己、負值遺失）；side=opp sim 已支援，雙方拆兩筆。
    for m in re.finditer(
            r"(雙方各|自己與敵方各|敵方與自己各)?"
            r"(?:土之印([+-])" + _NUM
            + r"|(使)?(敵方)?(?:獲得|增加|召喚)" + _NUM + r"個土之印"
            + r"|將" + _NUM + r"個土之印加入(敵方|自己的)?(?:戰場上|場上|戰場)"
            + r"|(使)?(敵方)?失去" + _NUM + r"個土之印)", seg):
        _both = bool(m.group(1))
        if m.group(2):
            _val = _n(m.group(3)) * (1 if m.group(2) == "+" else -1)
            _opp = False
        elif m.group(6):
            _val, _opp = _n(m.group(6)), bool(m.group(5))
        elif m.group(7):
            _val, _opp = _n(m.group(7)), m.group(8) == "敵方"
        else:
            _val, _opp = -_n(m.group(11)), bool(m.group(10))
        if _both:
            acts.append(_act("add_earth_sigil", _val))
            acts.append(_act("add_earth_sigil", _val, side="opp"))
        elif _opp:
            acts.append(_act("add_earth_sigil", _val, side="opp"))
        else:
            acts.append(_act("add_earth_sigil", _val))
    if m := re.search(r"魔力增幅\+" + _NUM, seg) or \
            re.search(r"手牌[^。；;]*魔力增幅" + _NUM + r"次", seg) or \
            re.search(r"手牌[^。；;]*發動" + _NUM + r"次魔力增幅",
                      seg) or \
            re.search(r"(?:進行|獲得)魔力增幅" + _NUM + r"次", seg):
        # 線AP254：敵方/雙方手牌增幅原誤歸自己（sim
        # spellboost_hand side=opp 已支援，線H13）。
        if re.search(r"雙方[^。；;]*手牌[^。；;]*魔力增幅", seg):
            acts.append(_act("spellboost_hand", _n(m.group(1))))
            acts.append(_act("spellboost_hand", _n(m.group(1)),
                             side="opp"))
        elif re.search(r"敵方[^。；;]*手牌[^。；;]*魔力增幅", seg):
            acts.append(_act("spellboost_hand", _n(m.group(1)),
                             side="opp"))
        else:
            acts.append(_act("spellboost_hand", _n(m.group(1))))

    # --- Step72 新增句式 ---
    # 沉默：使 target 失去所有能力 / 沉默 target（sim 子任務B）
    _SIL = r"(?:失去所有能力|失去全部能力)"
    # 線H20：期間片語可夾在目標與「失去」之間（使1個敵方
    # 從者直到回合結束為止失去所有能力），原整段 needs_llm。
    _SD = r"(?:直到[^，。；;]*?為止)?"
    # 線H20：全體語序比照增益（線F19）——從者全體/全部X/
    # 我方全體/自己的其他全體，原誤歸雙方全體或 needs_llm；
    # 其他全體須先於泛全體判定，否則「全體從者」子字串誤吃。
    if re.search(r"(?:使)?(?:自己的其他全體從者|自己其他全體從者"
                 r"|我方其他全體從者|其他自己的全體從者"
                 r"|自己的其他從者全體)" + _SD + _SIL
                 + r"|沉默(?:自己的其他全體從者|我方其他全體從者)",
                 seg):
        acts.append(_act("silence",
                         target="all_other_my_followers",
                         duration=duration))
    elif re.search(r"(?:使)?(?:敵方全體從者|所有敵方從者"
                   r"|敵方從者全體|全部敵方從者)" + _SD + _SIL
                   + r"|沉默(?:敵方全體從者|所有敵方從者"
                   r"|敵方從者全體|全部敵方從者)", seg):
        acts.append(_act("silence", target="all_opp_followers",
                         duration=duration))
    elif re.search(r"(?:使)?(?:自己的全體從者|自己全體從者"
                   r"|我方全體從者|自己的從者全體|我方從者全體"
                   r"|全部自己的從者|全部我方從者)" + _SD + _SIL
                   + r"|沉默(?:自己的全體從者|我方全體從者"
                   r"|自己的從者全體|全部自己的從者)", seg):
        acts.append(_act("silence", target="all_my_followers",
                         duration=duration))
    elif re.search(r"(?:使)?(?:所有從者|全體從者|其他所有從者"
                   r"|所有其他從者|從者全體|全部從者)" + _SD + _SIL
                   + r"|沉默(?:所有從者|全體從者|從者全體"
                   r"|全部從者)", seg):
        acts.append(_act("silence",
                         target="all_other_followers"
                         if ("其他所有從者" in seg
                             or "所有其他從者" in seg)
                         else "all_followers",
                         duration=duration))
    elif m := re.search(r"(?:隨機使|使隨機|隨機)" + _NUM + r"個"
                        + r"(敵方|自己的|我方)?從者" + _SD + _SIL
                        + r"|沉默隨機" + _NUM
                        + r"個(敵方|自己的|我方)?從者", seg):
        _side = m.group(2) or m.group(4)
        _cnt = m.group(1) or m.group(3)
        acts.append(_act("silence",
                         target="random_my_follower"
                         if _side in ("自己的", "我方")
                         else "random_opp_follower" if _side == "敵方"
                         else "random_follower",
                         target_count=_n(_cnt), duration=duration))
    elif m := re.search(r"(?:使)?" + _NUM + r"個" + _CF
                        + r"(敵方|自己的|我方)" + _CF + r"從者"
                        + _SD + _SIL
                        + r"|沉默" + _NUM + r"個" + _CF
                        + r"(敵方|自己的|我方)" + _CF + r"從者", seg):
        # 線H20：多指定（2個敵方從者）原 needs_llm，比照
        # 破壞多指定以 target_count 承載；費用過濾可置於
        # 陣營之前（1個費用3以下的敵方從者，原 needs_llm）。
        _side = m.group(2) or m.group(4)
        _cnt = _n(m.group(1) or m.group(3))
        acts.append(_act("silence",
                         target="chosen_my_follower"
                         if _side in ("自己的", "我方")
                         else "chosen_opp_follower",
                         target_count=_cnt if _cnt > 1 else None,
                         duration=duration,
                         **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:使)?" + _NUM + r"個" + _CF + r"從者"
                        + _SD + _SIL
                        + r"|沉默" + _NUM + r"個" + _CF + r"從者",
                        seg):
        _cnt = _n(m.group(1) or m.group(2))
        acts.append(_act("silence", target="chosen_any_follower",
                         target_count=_cnt if _cnt > 1 else None,
                         duration=duration,
                         **_filter_cost_kwargs(m.group(0))))
    elif re.search(r"(?:使)?(?:自身|此從者|這張卡片?)" + _SIL, seg):
        acts.append(_act("silence", target="self", duration=duration))
    elif re.search(r"使其" + _SIL, seg):
        acts.append(_act("silence", target="attacker", duration=duration))
    # 交換手牌
    if re.search(r"交換(?:雙方玩家|雙方|彼此)?(?:的)?手牌"
                 r"|與敵方交換手牌|將手牌與敵方交換", seg):
        acts.append(_act("swap_hands", target="both_players"))
    # 連携數+N（線X254：敵方連携數+N 以 side=opp 承載，
    # sim 已支援，原誤加自己）
    if m := re.search(r"(敵方)?連携(?:數)?\+" + _NUM, seg):
        acts.append(_act("gain_rally", _n(m.group(2)),
                         side="opp" if m.group(1) else ""))
    # 線B18：連擊+N/連擊數+N（弓兵指揮者等覆寫句式）原無
    # compile 句式，同段有其他動作時靜默遺失且不標
    # needs_llm；敵方連擊+N 以 side=opp 承載（sim 已支援）。
    if m := re.search(r"(敵方)?連擊(?:數)?[+＋]" + _NUM, seg):
        acts.append(_act("gain_combo", _n(m.group(2)),
                         side="opp" if m.group(1) else ""))
    # 授予常駐型能力（不能攻擊/不能被攻擊/光紋/不會受到傷害/
    # 不能被指定）：以 gain_keyword 偽關鍵字編碼 target+duration，
    # 不得誤作自身常駐旗標（static 偵測另行排除，見 compile）。
    for _phrase, _kw in (("不能被攻擊", "cannot_be_attacked"),
                         ("不能被指定為能力目標", "untargetable"),
                         ("不能被指定", "untargetable"),
                         ("不會受到傷害", "immune_damage"),
                         ("不能攻擊", "cannot_attack"),
                         ("光紋", "light_rune")):
        if _phrase not in seg:
            continue
        # 線E24：失去/移除常駐型能力原被特例誤作授予
        # （使敵方從者失去【光紋】→gain light_rune，
        # needs_llm=False 靜默反轉）；移除由通用
        # remove_keyword 句式承接，此處跳過。
        if re.search(r"(?:失去|移除)[^。；;]{0,10}?"
                     + re.escape(_phrase), seg):
            continue
        _tgt = ""
        if re.search(r"(?:給予|使)(?:1個|指定1個)敵方" + _CF
                     + r"從者[^。；;]{0,8}" + _phrase, seg):
            _tgt = "chosen_opp_follower"
        elif re.search(r"(?:給予|使)(?:1個|指定1個)自己的" + _CF
                       + r"從者[^。；;]{0,8}" + _phrase, seg):
            _tgt = "chosen_my_follower"
        elif re.search(r"(?:給予|使)(?:1個|指定1個)" + _CF
                       + r"從者[^。；;]{0,8}" + _phrase, seg):
            _tgt = "chosen_any_follower"
        elif re.search(r"(?:給予|使)(?:敵方全體從者|所有敵方從者)"
                       r"[^。；;]{0,8}" + _phrase, seg):
            _tgt = "all_opp_followers"
        elif re.search(r"(?:給予|使)(?:自己的全體從者|自己全體從者)"
                       r"[^。；;]{0,8}" + _phrase, seg):
            _tgt = "all_my_followers"
        if _tgt and not any(a["action_type"] == "gain_keyword"
                            and a.get("keyword") == _kw
                            and a.get("target") == _tgt for a in acts):
            acts.append(_act("gain_keyword", keyword=_kw, target=_tgt,
                             duration=duration))
    # 破壞此護符（策動自毀）/破壞1個護符（任一）
    # 線G19：破壞這張卡片/此卡（策動自毀，覆寫卡陽光耳飾/
    # 完美之錶以 destroy_amulet self 表達）原靜默丟棄。
    if re.search(r"(?:破壞|消滅)(?:此護符|這個護符|自身護符"
                 r"|這張卡片|此卡)"
                 r"|將(?:這張卡片|此卡|此護符)(?:破壞|消滅)", seg):
        # 線JS3 補「將這張卡片破壞」語序（10563210 策動）
        acts.append(_act("destroy_amulet", target="self"))
    elif re.search(r"(?:破壞|消滅)(?:1個|指定1個)護符", seg) \
            and "隨機" not in seg:
        acts.append(_act("destroy_amulet", target="chosen_any_follower"))

    # 線D21：墓地/影子增加（sim gain_graveyard，side=opp
    # 作用敵方）；原全 needs_llm 無動作，同段有其他動作時
    # 靜默丟棄。覆寫卡「回合結束墓地+2」即此寫法。
    for m in re.finditer(
            r"(敵方|自己的?)?(?:墓地|影子)\+(\d+)"
            r"|使(敵方|自己的?)?墓地增加(\d+)張?"
            r"|獲得(\d+)個影子", seg):
        _side = m.group(1) or m.group(3) or ""
        _val = int(m.group(2) or m.group(4) or m.group(5))
        acts.append(_act("gain_graveyard", _val,
                         **({"side": "opp"}
                            if _side == "敵方" else {})))
    # --- Step70 新增句式 ---
    # 亡者召還_N（可多次：發動3次「亡者召還_2」/亡者召還_4與_2）
    for m in re.finditer(r"亡者召還[_\s]*(\d+)", seg):
        cnt = 1
        pre = seg[max(0, m.start() - 8):m.start()]
        if mm := re.search(r"發動" + _NUM + r"次[「『]?$", pre):
            cnt = _n(mm.group(1))
        acts.append(_act("reanimate", int(m.group(1)), cnt))
    # 破壞護符（全體/隨機/指定/自己/敵方）
    if re.search(r"(?:破壞|消滅)(?:自己戰場上(?:的)?全部護符"
                 r"|自己的(?:全體|全部)護符|自己全部護符)", seg) \
            and not any(a["action_type"] == "destroy_amulet"
                        for a in acts):
        # 線D24：自己的全部護符已由前段承接不重複
        acts.append(_act("destroy_amulet", target="all_my_followers"))
    elif re.search(r"(?:破壞|消滅)(?:敵方全體護符|敵方全部護符)", seg):
        acts.append(_act("destroy_amulet", target="all_opp_followers"))
    elif re.search(r"(?:破壞|消滅)(?:全部|所有)護符", seg):
        acts.append(_act("destroy_amulet", target="all_followers"))
    elif m := re.search(r"(?:隨機(?:破壞|消滅)|(?:破壞|消滅)隨機)"
                        + _NUM + r"個(敵方|自己的)?護符", seg):
        tgt = ("random_my_follower" if m.group(2) == "自己的"
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("destroy_amulet", target=tgt,
                         target_count=_n(m.group(1))))
    elif (m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)?(敵方|自己的)護符"
                        r"|指定1個(敵方|自己的)?護符[^。；;]*?(?:破壞|消滅)",
                        seg)) and not any(
            a["action_type"] == "destroy_amulet" for a in acts):
        # 線D24：護符全體/陣營前置已承接者不重複指定單體
        side = m.group(1) or m.group(2)
        tgt = ("chosen_my_follower" if side == "自己的"
               else "chosen_opp_follower")
        acts.append(_act("destroy_amulet", target=tgt))
    if (m := re.search(r"(?:破壞|消滅)" + _NUM
                       + r"個(敵方|自己的)?護符", seg)) \
            and _n(m.group(1)) >= 2 and not any(
            a["action_type"] == "destroy_amulet" for a in acts):
        acts.append(_act(
            "destroy_amulet",
            target=("chosen_opp_follower" if m.group(2) == "敵方"
                    else "chosen_my_follower"
                    if m.group(2) == "自己的"
                    else "chosen_any_follower"),
            target_count=_n(m.group(1))))
    # 移除/失去關鍵字（線H31：謝幕曲不入 _KEYWORD_ZH，
    # 否則所有謝幕曲卡常駐 keywords 誤含 last_words；
    # 僅移除句式特例承載，授予仍走 grant/needs_llm）
    for zh, en in list(_KEYWORD_ZH.items()) + [("謝幕曲", "last_words")]:
        if m := re.search(rf"隨機(?:使)?{_NUM}個(敵方|自己的|我方)?從者"
                          rf"[^。；;]{{0,10}}(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?"
                          rf"|(?:隨機(?:移除|失去)|(?:移除|失去)隨機)"
                          rf"{_NUM}個(敵方|自己的|我方)?從者"
                          rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E25：隨機失去原誤作指定
            # 線E31：隨機移除/移除隨機原誤作指定甚至反轉授予
            _side = m.group(2) or m.group(4)
            tgt = ("random_my_follower" if _side in ("自己的", "我方")
                   else "random_opp_follower" if _side == "敵方"
                   else "random_follower")
            acts.append(_act("remove_keyword", keyword=en, target=tgt,
                             target_count=_n(m.group(1) or m.group(3))))
        elif m := re.search(rf"(?:使|移除){_NUM}個(敵方|自己的|我方)從者"
                            rf"[^。；;]{{0,10}}(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E25：多指定失去原未解析
            tgt = ("chosen_my_follower" if m.group(2) in ("自己的", "我方")
                   else "chosen_opp_follower")
            acts.append(_act("remove_keyword", keyword=en, target=tgt,
                             target_count=_n(m.group(1))))
        elif re.search(rf"(?:使|移除)?(?:自己的|自己|我方)(?:的)?其他"
                       rf"(?:全體從者|從者全體)[^。；;]{{0,10}}"
                       rf"(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_other_my_followers"))
        elif re.search(rf"(?:使|移除)?(?:雙方全體從者|雙方從者全體|雙方全部從者|(?<!敵方)(?<!自己的)"
                       rf"(?<!我方)(?<!的)(?:全體從者|所有從者|全部從者))"
                       rf"[^。；;]{{0,10}}(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E25：全體失去原反轉為 gain_keyword 全體獲得
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_followers"))
        elif re.search(rf"(?:敵方全體從者|所有敵方從者|敵方從者全體"
                     rf"|敵方全部從者|敵方的從者全體|敵方的全體從者)[^。；;]{{0,10}}"
                     rf"(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"移除(?:敵方從者全體|敵方全體從者"
                          rf"|敵方的從者全體|敵方的全體從者)"
                          rf"[^。；;]{{0,8}}【?{zh}】?", seg):
            # 線E28：原 (?:使|移除) 使「使敵方從者全體獲得【X】」
            # 誤加 remove_keyword 與 gain 抵銷（全體授予失效）
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_opp_followers"))
        elif m := re.search(
                rf"(?:使|移除)?(?:{_NUM}個)?(自己的|自己|我方|敵方)(?:的)?"
                rf"(已進化|未進化|{_CLASS_PAT}"
                rf"|具有「[^」]+」特徵的"
                rf"|(?:機械|士兵|創造物|巨像|死者)(?=從者)"
                rf"|費用\d+(?:點)?(?:以下|以上)"
                rf"|攻擊力\d+(?:以下|以上)"
                rf"|生命值\d+(?:以下|以上))的?從者(?:全體)?"
                rf"[^。；;]{{0,10}}(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?",
                seg):
            # 線E32：過濾失去原整段 needs_llm 無動作；比照
            # 過濾授予以 filter 承載
            _txt = m.group(0)
            _fkw = {}
            _fkw.update(_filter_cost_kwargs(_txt))
            _fkw.update(_filter_stat_kwargs(_txt))
            _fkw.update(_class_filter_kwargs(_txt))
            if "已進化" in _txt:
                _fkw["filter_evolved"] = 1
            elif "未進化" in _txt:
                _fkw["filter_evolved"] = 0
            _tm = re.search(r"具有「([^」]+)」特徵的", _txt) or \
                re.search(r"(機械|士兵|創造物|巨像|死者)從者", _txt)
            if _tm:
                _fkw["filter_trait"] = _tm.group(1)
            _opp = m.group(2) == "敵方"
            if m.group(1):
                acts.append(_act(
                    "remove_keyword", keyword=en,
                    target=("chosen_opp_follower" if _opp
                            else "chosen_my_follower"),
                    target_count=_n(m.group(1)), **_fkw))
            else:
                acts.append(_act(
                    "remove_keyword", keyword=en,
                    target=("all_opp_followers" if _opp
                            else "all_my_followers"), **_fkw))
        elif re.search(rf"(?:1個敵方從者|指定1個敵方從者)[^。；;]{{0,10}}"
                       rf"(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:移除|失去)1個敵方從者[^。；;]{{0,8}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="chosen_opp_follower"))
        elif re.search(rf"(?:1個自己的從者|指定1個自己的從者)[^。；;]{{0,10}}"
                       rf"(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:移除|失去)1個自己的從者[^。；;]{{0,8}}【?{zh}】?", seg):
            # 線G16：自己的單體失去關鍵字（原未解析）
            acts.append(_act("remove_keyword", keyword=en,
                             target="chosen_my_follower"))
        elif m := re.search(rf"(?:使|移除){_NUM}個"
                            rf"(?:其他敵方|敵方其他)從者"
                            rf"[^。；;]{{0,10}}(?:失去|移除)"
                            rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E30：其他敵方失去原 needs_llm（=敵方指定）
            acts.append(_act("remove_keyword", keyword=en,
                             target="chosen_opp_follower",
                             target_count=_n(m.group(1))))
        elif re.search(rf"(?:使|移除)?(?:其他敵方|敵方其他)從者"
                       rf"(?:全體)?[^。；;]{{0,10}}(?:失去|移除)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"移除(?:其他敵方|敵方其他)從者的"
                          rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_opp_followers"))
        elif m := re.search(rf"(?:使|移除){_NUM}個"
                            rf"(?:其他自己的|其他我方|我方其他)從者"
                            rf"[^。；;]{{0,10}}(?:失去|移除)"
                            rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="chosen_other_my_follower",
                             target_count=_n(m.group(1))))
        elif re.search(rf"(?:使|移除)?(?:其他自己的|其他我方"
                       rf"|我方其他|自己其他)從者(?:全體)?"
                       rf"[^。；;]{{0,10}}(?:失去|移除)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            # 線E30：其他自己的從者失去原 needs_llm
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_other_my_followers"))
        elif m := re.search(rf"(?:使|移除){_NUM}個其他從者"
                            rf"[^。；;]{{0,10}}(?:失去|移除)"
                            rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="chosen_other_any_follower",
                             target_count=_n(m.group(1))))
        elif re.search(rf"(?:使|移除)?(?:雙方)?其他從者(?:全體)?"
                       rf"[^。；;]{{0,10}}(?:失去|移除)"
                       rf"[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_other_followers"))
        elif re.search(rf"(?:自身|此從者|這張卡)[^。；;]{{0,8}}"
                       rf"(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en, target="self"))
        elif re.search(rf"(?:移除|失去)(?:自己的全體從者|自己全體從者"
                       rf"|自己的從者全體|我方從者全體)"
                       rf"[^。；;]{{0,8}}【?{zh}】?", seg) or \
                re.search(rf"(?:自己的全體從者|自己全體從者|自己的從者全體"
                          rf"|我方從者全體)[^。；;]{{0,10}}"
                          rf"(?:失去|移除)[^。；;]{{0,6}}【?{zh}】?", seg):
            acts.append(_act("remove_keyword", keyword=en,
                             target="all_my_followers"))
    # 使從者進化/超進化（效果自動進化，不耗 EP/SEP；sim 不觸發
    # 進化時/超進化時關鍵字分支，見報告）
    for verb, atype in (("超進化", "super_evolve_follower"),
                        ("進化", "evolve_follower")):
        # 線H22：全體語序變體（自己的從者全體/全部自己的/
        # 自己的從者全部）原未解析，同段有其他動作時靜默
        # 遺失且不標 needs_llm
        if re.search(rf"(?:使|讓)(?:自己的全體從者|自己全體從者|自己的從者全體"
                     rf"|全部自己的從者|自己的從者全部|我方從者全體"
                     rf"|我方全體從者){verb}", seg):
            acts.append(_act(atype, target="all_my_followers"))
        elif re.search(rf"(?:使|讓)(?:未進化的(?:自己的|我方)從者全體"
                       rf"|(?:自己的|我方)未進化從者全體){verb}", seg):
            # 線H25：未進化全體（sim eligible 本就排除已進化）
            acts.append(_act(atype, target="all_my_followers"))
        elif re.search(rf"(?:使|讓)(?:敵方全體從者|敵方的從者全體|全部敵方從者"
                       rf"|敵方從者全部|敵方從者全體|敵方的全體從者"
                       rf"|未進化的敵方從者全體|敵方未進化從者全體){verb}", seg):
            # 線A19：敵方全體進化（原未解析 needs_llm）
            acts.append(_act(atype, target="all_opp_followers"))
        elif re.search(rf"(?:使|讓)(?:全體從者|所有從者|全部從者|從者全體"
                       rf"|雙方從者全體|雙方全體從者|雙方全部從者){verb}",
                       seg):
            acts.append(_act(atype, target="all_followers"))
        elif m := re.search(r"使隨機" + _NUM
                            + rf"個(自己的|敵方)?從者{verb}", seg):
            # 線H22：隨機N個（原只認1個，N>=2 靜默遺失）
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                target={"自己的": "random_my_follower",
                        "敵方": "random_opp_follower"}.get(
                            m.group(2), "random_follower")))
        elif m := re.search(r"隨機(?:使|讓|將)(其他)?" + _NUM
                            + rf"個(?:(其他)的?)?(自己的|敵方|我方)?"
                            rf"(?:的)?(其他)?從者{verb}", seg):
            # 線H29：隨機前置「隨機使1個…進化」原隨機遺失
            # 誤作指定（使隨機形已承接，前置形漏）
            acts.append(_act(
                atype, target_count=_n(m.group(2)),
                filter_other=bool(m.group(1) or m.group(3)
                                  or m.group(5)),
                target={"自己的": "random_my_follower",
                        "我方": "random_my_follower",
                        "敵方": "random_opp_follower"}.get(
                            m.group(4), "random_follower")))
        elif re.search(rf"(?:使|讓)(?:自己的其他從者|其他自己的從者)全體{verb}"
                       rf"|使自己的其他從者{verb}"
                       rf"|使自己的其他全體從者{verb}", seg):
            acts.append(_act(atype, target="all_other_my_followers"))
        elif m := re.search(
                r"(?:使|將|讓)(其他)?" + _NUM
                + r"個(?:(其他)的?)?(自己的|敵方|我方)(?:的)?(其他)?從者"
                + verb, seg):
            # 線H22：多指定N個/1個其他/將N個（原未解析，
            # 同段有抽牌時進化靜默遺失不標 needs_llm）
            # 線H28：其他的/自己的其他/其他N個/讓N個原未解析
            acts.append(_act(
                atype, target_count=_n(m.group(2)),
                filter_other=bool(m.group(1) or m.group(3)
                                  or m.group(5)),
                target="chosen_opp_follower"
                if m.group(4) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"(?:使|將|讓)(自己的|敵方|我方)(其他)?從者"
                + _NUM + r"個" + verb, seg):
            # 線H28：從者N個語序（使自己的從者1個進化）原未解析
            acts.append(_act(
                atype, target_count=_n(m.group(3)),
                filter_other=bool(m.group(2)),
                target="chosen_opp_follower"
                if m.group(1) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"(?:使|將|讓)" + _NUM
                + r"個(自己的|敵方|我方)?(" + _CLASS_PAT + r")從者"
                + verb, seg):
            # 線H28：職業限定指定進化原整段無解析；sim
            # eligible 已支援 filter_class_id
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                filter_class_id=_CLASS_ZH[m.group(3)],
                target="chosen_opp_follower"
                if m.group(2) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"(?:使|將|讓)(自己的|敵方|我方)(" + _CLASS_PAT
                + r")從者全體" + verb, seg):
            acts.append(_act(
                atype, filter_class_id=_CLASS_ZH[m.group(2)],
                target="all_opp_followers"
                if m.group(1) == "敵方" else "all_my_followers"))
        elif (m := re.search(
                r"(?:使|將|讓)(?:(自己的|敵方|我方))?"
                r"(費用|攻擊力|生命值|體力)(?:為)?" + _NUM
                + r"(以下|以上)的?(自己的|敵方|我方)?從者全體"
                + verb, seg)) and (m.group(1) or m.group(5)):
            # 線H29：費用/身材過濾全體進化原整段無解析
            # （指定形 H22/H28 已承接，全體形漏）
            _pfx = {"費用": "filter_cost", "攻擊力": "filter_atk"}.get(
                m.group(2), "filter_hp")
            _sk = _pfx + ("_max" if m.group(4) == "以下" else "_min")
            acts.append(_act(
                atype,
                target="all_opp_followers"
                if (m.group(1) or m.group(5)) == "敵方"
                else "all_my_followers",
                **{_sk: _n(m.group(3))}))
        elif m := re.search(
                r"(?:使|將|讓)" + _NUM
                + r"個(?:具有|擁有)「([^」]+)」特徵的"
                r"(自己的|敵方|我方)?從者" + verb, seg):
            # 線H28：特徵限定指定進化原整段無解析
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                filter_trait=m.group(2).strip(),
                target="chosen_opp_follower"
                if m.group(3) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"(?:使|將|讓)" + _NUM
                + r"個(攻擊力|生命值|體力)(?:為)?" + _NUM
                + r"(以下|以上)的?(自己的|敵方|我方)?從者" + verb,
                seg):
            # 線H28：身材過濾指定進化原整段無解析；sim
            # eligible 已支援 filter_atk_*/filter_hp_*
            _pfx = "filter_atk" if m.group(2) == "攻擊力" else "filter_hp"
            _sk = _pfx + ("_max" if m.group(4) == "以下" else "_min")
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                target="chosen_opp_follower"
                if m.group(5) == "敵方" else "chosen_my_follower",
                **{_sk: _n(m.group(3))}))
        elif m := re.search(
                r"使(自己的|敵方)" + _NUM + r"個從者" + verb, seg):
            # 線H22：陣營前置「使敵方1個從者進化」
            acts.append(_act(
                atype, target_count=_n(m.group(2)),
                target="chosen_opp_follower"
                if m.group(1) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"使1個費用" + _NUM + r"(以下|以上)的?(自己的|敵方)從者"
                + verb, seg):
            # 線H22：費用過濾指定進化
            _fk = ("filter_cost_max" if m.group(2) == "以下"
                   else "filter_cost_min")
            acts.append(_act(
                atype, target="chosen_opp_follower"
                if m.group(3) == "敵方" else "chosen_my_follower",
                **{_fk: _n(m.group(1))}))
        elif m := re.search(
                r"使" + _NUM + r"個(?:具有|擁有)【?("
                + "|".join(_KEYWORD_ZH) + r")】?的(自己的|我方|敵方)從者"
                + verb, seg):
            # 線H27：關鍵字過濾指定進化原整段無解析；
            # sim eligible 已支援 filter_keyword
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                filter_keyword=_KEYWORD_ZH[m.group(2)],
                target="chosen_opp_follower"
                if m.group(3) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"使隨機" + _NUM + r"個(?:具有|擁有)【?("
                + "|".join(_KEYWORD_ZH) + r")】?的(自己的|我方|敵方)?從者"
                + verb, seg):
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                filter_keyword=_KEYWORD_ZH[m.group(2)],
                target={"自己的": "random_my_follower",
                        "我方": "random_my_follower",
                        "敵方": "random_opp_follower"}.get(
                            m.group(3), "random_follower")))
        elif re.search(rf"使1個未進化的(?:自己的|我方)從者{verb}", seg):
            # 線H22：未進化限定（sim eligible 本就排除已進化）
            acts.append(_act(atype, target="chosen_my_follower"))
        elif re.search(rf"使1個未進化的敵方從者{verb}", seg):
            acts.append(_act(atype, target="chosen_opp_follower"))
        elif re.search(rf"使1個(?:自己的|我方)未進化從者{verb}", seg):
            # 線H25：未進化在陣營後語序原未解析
            acts.append(_act(atype, target="chosen_my_follower"))
        elif re.search(rf"使1個敵方未進化從者{verb}", seg):
            acts.append(_act(atype, target="chosen_opp_follower"))
        elif (m := re.search(
                r"(?:選擇|指定)?(?:自己戰場上|自己場上|敵方戰場上|敵方場上)?"
                + _NUM
                + r"個(?:未進化的)?(?:其他)?(自己的|敵方|我方)?從者"
                r"[^。；;]*?(?:使(?:其|之)|將其)" + verb, seg)) and not (
                # 線D31：從牌組召喚1個從者並使其進化原誤作
                # 指定進化（其=剛召喚者，非指定目標）
                "召喚" in seg[:m.end()] and "選擇" not in seg
                and "指定" not in seg):
            # 線H29：指定/選擇敵方、將其進化、多指定原無解析
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                target="chosen_opp_follower"
                if m.group(2) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"(?:使|將|讓)" + _NUM + r"個(自己的|我方|敵方)?"
                r"(?:具有|擁有)?【?(" + "|".join(_KEYWORD_ZH)
                + r")】?(?:的)?從者" + verb, seg):
            # 線E33：裸關鍵字指定進化（1個自己的守護從者
            # 進化原整段無解析）；sim eligible 支援 filter
            acts.append(_act(
                atype, target_count=_n(m.group(1)),
                filter_keyword=_KEYWORD_ZH[m.group(3)],
                target="chosen_opp_follower"
                if m.group(2) == "敵方" else "chosen_my_follower"))
        elif m := re.search(
                r"(?:使|將|讓)(自己的|我方|敵方)"
                r"(?:具有|擁有)?【?(" + "|".join(_KEYWORD_ZH)
                + r")】?(?:的)?從者全體" + verb, seg):
            # 線E33：關鍵字全體進化原整段無解析
            acts.append(_act(
                atype, filter_keyword=_KEYWORD_ZH[m.group(2)],
                target="all_opp_followers"
                if m.group(1) == "敵方" else "all_my_followers"))
        elif re.search(rf"使1個自己的從者{verb}", seg):
            acts.append(_act(atype, target="chosen_my_follower"))
        elif re.search(rf"使1個敵方從者{verb}", seg):
            acts.append(_act(atype, target="chosen_opp_follower"))
        elif any(a["action_type"] in (
                "summon_follower", "summon_from_deck",
                "copy_follower") for a in acts) and re.search(
                rf"使其與(?:這張卡片?|此卡|自身){verb}(?![後時狀態])",
                seg):
            # 線JS2b：召喚者與本體皆進化（原只進化本體）
            acts.append(_act(atype, target="just_summoned"))
            acts.append(_act(atype, target="self"))
        elif any(a["action_type"] in (
                "summon_follower", "summon_from_deck",
                "copy_follower") for a in acts) and re.search(
                rf"(?:並)?使其{verb}(?![後時狀態])"
                # 線D34：召喚…並進化/並進化它原名稱污染遺失
                rf"|並{verb}(?:它|其)?(?![後時狀態])"
                rf"|使剛召喚的從者{verb}", seg):
            # 線A31：召喚…並使其進化原進化靜默遺失且名稱
            # 污染（騎士並使其進化）；剛召喚者進化不耗點
            acts.append(_act(atype, target="just_summoned"))
        elif re.search(rf"(?:使)?(?:自身|此從者|這張卡片?|這個從者){verb}(?![後時狀態])", seg) \
                and "時" not in seg.split(verb)[0][-3:]:
            # Step74：進化後/進化時/進化狀態是觸發或條件，
            # 不主動進化自身（原「此從者進化後」誤加 evolve）
            acts.append(_act(atype, target="self"))
    # 多指定目標：破壞N個/給予N個各M點（N>=2，第一個用指定槽，
    # 其餘 sim 選最佳合法目標，不重複）
    if (m := re.search(r"(?:破壞|消滅)" + _NUM + r"個敵方從者", seg)) \
            and _n(m.group(1)) >= 2 and not any(
            a["action_type"].startswith("destroy")
            and str(a.get("target", "")).startswith("random")
            for a in acts):
        # 線D24：隨機多目標已承接，不再重複指定破壞
        acts.append(_act("destroy_opp_follower",
                         target="chosen_opp_follower",
                         target_count=_n(m.group(1))))
    # 線D19：多指定自己/任一從者各N點（原無解析）
    # 線C23：我方/陣營前置（自己的2個/敵方的2個）原漏解析；
    # 隨機給予N個…各原被指定句式吃掉誤作指定；elif 使並列
    # 雙方多指定只剩一邊。改獨立判定+隨機守衛。
    # 線G27：過濾詞夾在個數/陣營間（2個費用3以下的敵方/
    # 2個敵方具有【守護】的）原整段無解析；同段重複多指定
    # 原只剩第一筆。改 finditer 逐筆（上方無同型承接，不重複）。
    for _pat, _tgt in (
            (r"(?:(?<!隨機)給予|對)(?:敵方的?)?" + _NUM
             + r"個" + _MF + r"敵方" + _MF + r"從者各" + _NUM + r"點傷害",
             "chosen_opp_follower"),
            (r"(?:(?<!隨機)給予|對)(?:敵方的?)" + _NUM
             + r"個" + _MF + r"從者各" + _NUM + r"點傷害",
             "chosen_opp_follower"),
            (r"(?:(?<!隨機)給予|對)(?:自己的?|我方)?" + _NUM
             + r"個" + _MF + r"(?:自己的|我方)" + _MF + r"從者各" + _NUM + r"點傷害",
             "chosen_my_follower"),
            (r"(?:(?<!隨機)給予|對)(?:自己的|我方)" + _NUM
             + r"個" + _MF + r"從者各" + _NUM + r"點傷害",
             "chosen_my_follower"),
            (r"(?:(?<!隨機)給予|對)" + _NUM
             + r"個" + _MF + r"從者各" + _NUM + r"點傷害",
             "chosen_any_follower")):
        for m in re.finditer(_pat, seg):
            if _n(m.group(1)) >= 2:
                acts.append(_act("dmg_follower", _n(m.group(2)),
                                 target=_tgt,
                                 target_count=_n(m.group(1)),
                                 **_filter_cost_kwargs(m.group(0)),
                                 **_dmg_kw_kwargs(m.group(0))))
    # 攻防過濾指定目標（攻擊力/生命值N以下/以上）
    _SF = r"(?:攻擊力|生命值|費用)(?:為)?\d+(?:以下|以上)"
    # 線D17：_SF 含費用時與上方指定句式重複加一筆
    # （破壞1個費用3以下敵方從者變破壞2次），已有同型
    # 指定動作則不重加；無1個的費用句式仍由此承接。
    if m := re.search(r"(?:破壞|消滅)(?:1個|指定1個)?" + _SF
                      + r"的?敵方從者(全體|全部)?", seg):
        # 線G34：隨機費用破壞已承接隨機目標，後段不重加指定
        # 線G35：過濾全體破壞原誤作指定1個（全體遺失）
        if not any(a["action_type"] in
                   ("destroy_opp_follower", "destroy_follower")
                   and (a.get("target") in
                        ("chosen_opp_follower", "all_opp_followers")
                        or (str(a.get("target", "")).startswith("random")
                            and "隨機" in seg[:m.start() + 2]))
                   for a in acts):
            acts.append(_act("destroy_opp_follower",
                             target=("all_opp_followers"
                                     if m.group(1)
                                     else "chosen_opp_follower"),
                             **_filter_stat_kwargs(m.group(0)),
                             **_filter_cost_kwargs(m.group(0))))
    elif m := re.search(r"(?:給予|對)(?:1個|指定1個)?" + _SF
                        + r"的?(敵方|自己的|我方)?從者[^。；;]*?"
                        + _NUM + r"點傷害", seg) or re.search(
            # 線C26：身材過濾在數量前（攻擊力3以下的1個敵方
            # 從者）原過濾遺失、誤傷任意身材
            # 線C29：自己/任一陣營原無解析；隨機給予原誤歸
            # 指定（隨機遺失）。
            r"(?:給予|對)" + _SF
            + r"的(?:1個|指定1個)(敵方|自己的|我方)?從者"
            r"[^。；;]*?" + _NUM + r"點傷害", seg):
        _sf_side = m.group(1)
        _sf_rand = seg[max(0, m.start() - 2):m.start()] == "隨機"
        # 線G35：費用/身材過濾全體傷害原全體+指定雙計
        # （給予費用3以下的敵方從者全體2點=全體2+指定2）
        if re.search(r"從者(?:全體|全部)", m.group(0)):
            m = None
        _sf_tgt = (("random_opp_follower" if _sf_side == "敵方"
                    else "random_my_follower"
                    if _sf_side in ("自己的", "我方")
                    else "random_follower") if _sf_rand else
                   ("chosen_opp_follower" if _sf_side == "敵方"
                    else "chosen_my_follower"
                    if _sf_side in ("自己的", "我方")
                    else "chosen_any_follower"))
        if m is not None and not any(
                a["action_type"] == "dmg_follower"
                and a.get("target") == _sf_tgt
                for a in acts):
            acts.append(_act("dmg_follower", _n(m.group(2)),
                             target=_sf_tgt,
                             **_filter_stat_kwargs(m.group(0)),
                             **_filter_cost_kwargs(m.group(0))))
    # 線C29：指定/選擇N個…給予其各M點原無解析
    for m in re.finditer(
            r"(?:指定|選擇)" + _NUM + r"個(敵方|自己的|我方)?從者"
            r"[。；;，,]?(?:給予其|對其造成)各" + _NUM + r"點傷害",
            seg):
        if _n(m.group(1)) >= 2:
            acts.append(_act(
                "dmg_follower", _n(m.group(3)),
                target=("chosen_opp_follower" if m.group(2) == "敵方"
                        else "chosen_my_follower"
                        if m.group(2) in ("自己的", "我方")
                        else "chosen_any_follower"),
                target_count=_n(m.group(1))))
    # 選擇目標後接效果（選擇1個敵方從者。給予其N點傷害/返回手牌）
    if m := re.search(r"選擇1個敵方從者[。；;，,]?(?:給予其|對其造成)"
                      + _NUM + r"點傷害", seg):
        if not any(a["action_type"] == "dmg_follower" for a in acts):
            acts.append(_act("dmg_follower", _n(m.group(1)),
                             target="chosen_opp_follower"))
    if re.search(r"選擇1個(?:敵方)?從者[。；;，,]?將其返回"
                 r"(?:持有者的?|自己的)?手牌", seg):
        if not any(a["action_type"] == "bounce_follower" for a in acts):
            acts.append(_act("bounce_follower",
                             target="chosen_opp_follower"))
    # 隨機給予語序（隨機給予1個敵方從者3點傷害）
    # 線C23：隨機給予N個…各M點原無解析（且被指定句式誤吃）、
    # 我方/無陣營原誤歸敵方。
    # 線G27：過濾詞夾入原無解析；並列兩筆隨機原只剩第一筆
    # （守衛擋第二筆）。上方隨機句式不認「隨機給予」語序，
    # 逐筆加入不重複。
    for m in re.finditer(r"隨機(?:給予|對)" + _NUM
                      + r"個" + _MF + r"(敵方|自己的|我方)?" + _MF
                      + r"從者各?" + _NUM + r"點傷害", seg):
        tgt = ("random_my_follower"
               if m.group(2) in ("自己的", "我方")
               else "random_opp_follower" if m.group(2) == "敵方"
               else "random_follower")
        acts.append(_act("dmg_follower", _n(m.group(3)), target=tgt,
                         target_count=_n(m.group(1)),
                         **_filter_cost_kwargs(m.group(0)),
                         **_dmg_kw_kwargs(m.group(0))))
    # 其他從者全體獲得關鍵字（不誤歸自身/常駐）
    for zh, en in _KEYWORD_ZH.items():
        if re.search(rf"(?:自己的其他{_CLASS_PAT}?從者|其他自己的{_CLASS_PAT}?從者)[^。；;]{{0,10}}"
                     rf"(?:獲得|給予|賦予)[^。；;]{{0,6}}【?{zh}】?", seg) or \
                re.search(rf"(?:給予|賦予)自己的其他從者[^。；;]{{0,10}}【?{zh}】?", seg):
            if not any(a["action_type"] == "gain_keyword"
                       and a.get("keyword") == en for a in acts):
                acts.append(_act("gain_keyword", keyword=en,
                                 target="all_other_my_followers",
                                 duration=duration))
    # 線C20：紋章消失/倒數/獲得（原全無 compile 路徑：
    # 全部紋章消失 needs_llm 無動作、同段有抽牌時獲得紋章
    # 靜默遺失且不標 needs_llm）。sim remove_emblems 以
    # side 承載（空=雙方）；單個消失 sim 無數量承載，
    # 維持 needs_llm 不誤清全部。紋章限定倒數以
    # filter_name=紋章：承載（覆寫卡同寫法，護符不受影響）。
    for m in re.finditer(
            r"使(敵方|自己的|自己|雙方)?(?:所有|全部)紋章消失"
            r"|使(敵方|自己的|自己|雙方)紋章(?:全部|全數)消失"
            r"|(敵方|自己的|自己|雙方)(?:所有|全部)紋章消失", seg):
        _side = m.group(1) or m.group(2) or m.group(3)
        acts.append(_act("remove_emblems", **(
            {"side": "opp"} if _side == "敵方"
            else {"side": "my"} if _side in ("自己", "自己的")
            else {})))
    if re.search(r"使(?:敵方|自己的|自己|雙方)?(?:所有|全部)?紋章消失"
                 r"|紋章(?:全部|全數)消失", seg) and not any(
            a["action_type"] == "remove_emblems" for a in acts):
        # 無「全部/所有」限定（單個/未明數量）不臆測清全部
        needs_llm = True
    for m in re.finditer(
            r"使(敵方|自己的|自己|雙方)?(?:所有|全部)紋章的?"
            r"倒數(?:回合數)?([+\-＋－])" + _NUM, seg):
        _val = _n(m.group(3)) * (1 if m.group(2) in "+＋" else -1)
        _sides = (["opp"] if m.group(1) == "敵方"
                  else [None, "opp"] if m.group(1) == "雙方"
                  else [None])
        for _sd in _sides:
            acts.append(_act("adjust_countdown", _val,
                             filter_name="紋章：",
                             **({"side": _sd} if _sd else {})))
    if re.search(r"(?:獲得|得到)(?:紋章)?[『「《][^』」》]+[』」》]"
                 r"|(?:獲得|得到)紋章(?!時)", seg):
        # 紋章定義不在卡文（查無定義不臆測生成空紋章），
        # 標 needs_llm+partial，同段其他動作不白嫖。
        needs_llm = True
    # 信仰值增減（消耗由 condition faith 處理；+N 為獲得）
    # 線A22：多筆全取（原只取第一筆）、敵方信仰 side=opp
    # （原誤加自己）、信仰+N/獲得N點信仰值/信仰值增加N
    # 變體；敵方信仰值-N 為扣敵方動作（非自己消耗條件）。
    for m in re.finditer(
            r"(敵方|對手)?(?:使)?(?:信仰值|信仰)\+" + _NUM
            + r"|獲得" + _NUM + r"點信仰值"
            + r"|信仰值增加" + _NUM, seg):
        _val = _n(m.group(2) or m.group(3) or m.group(4))
        acts.append(_act(
            "gain_faith", _val,
            **({"side": "opp"} if m.group(1) else {})))
    for m in re.finditer(
            r"(?:使)?(?:敵方|對手)信仰值-" + _NUM, seg):
        acts.append(_act("gain_faith", -_n(m.group(1)),
                         side="opp"))
    # 具名召喚：多具名/無引號（查表；查不到 needs_llm，數量正確）
    _unnamed_summon = [a for a in acts
                       if a["action_type"] == "summon_follower"
                       and not a.get("token_name")]
    # 線G22：具名+身材並列時具名原遺失（已有身材召喚即跳過）；
    # 改補齊尚未入 acts 的具名（以名稱計數去重）。
    _named_all = [(str(_c), _nm, _o) for _c, _nm, _o, _p
                  in _named_hits]
    # 線A31：「X」與「Y」到敵方場上目的地套全體，第一隻
    # 原落自己場（與前無其他目的地時才繼承）
    _sfx = re.search(r"(?:與|和|及)" + _NUM + r"[個張隻名位]「[^」]+」(?:到|至)敵方", seg)
    if _sfx and "到" not in seg[:_sfx.start()]:
        _named_all = [(_c, _nm, True) for _c, _nm, _o in _named_all]
    _hit_pos = {_p for _c, _nm, _o, _p in _named_hits}
    for _wm in re.finditer(r"(?:與|、|和|及)" + _NUM + r"[個張隻名位][「『《]([^」』》]+)[」』》]", seg):
        if _wm.start(2) in _hit_pos:
            continue
        # 線JO255：增加「A」與1張「B」到手牌原誤作召喚 B
        # （『』正規化後浮現）；無召喚動詞/戰場目的地不補召喚。
        if not re.search(r"召喚|叫出", seg[:_wm.start()]) and \
                not re.search(r"(?:到|至)(?:敵方|自己的|我方)?"
                              r"(?:戰場|場)上", seg[_wm.end():]):
            continue
        # 線A31：第二具名陣營原遺失（在敵方場上召喚「X」與
        # 「Y」Y 落自己場；「X」與「Y」到敵方場上兩隻皆落
        # 自己場）；繼承敵方前綴/目的地後綴
        _wopp = bool(
            seg[_wm.end():].startswith(
                ("到敵方", "至敵方", "召喚到敵方", "召喚至敵方"))
            or (re.search(r"在敵方(?:的)?(?:戰場|場)上"
                          r"(?:召喚|叫出)", seg)
                and not seg[_wm.end():].startswith(
                    ("到自己", "到我方", "至自己", "至我方"))))
        _named_all.append((_wm.group(1), _wm.group(2), _wopp))
    _have_names = [a.get("token_name") for a in acts
                   if a["action_type"] == "summon_follower"]
    # 線A31：牌組/手牌具名拉怪已以 filter_name 承載，
    # 不再補 token 雙召喚
    _have_names += [a.get("filter_name") for a in acts
                    if a["action_type"] == "summon_from_deck"
                    and a.get("filter_name")]
    _missing_named = []
    for _num, _nm, _opp in _named_all:
        if _nm in _have_names:
            _have_names.remove(_nm)
        else:
            _missing_named.append((_num, _nm, _opp))
    if (not any(a["action_type"] == "summon_follower" for a in acts)
            and not any(a["action_type"] == "copy_follower"
                        for a in acts)) or _unnamed_summon \
            or _missing_named:
        named = _missing_named
        if named:
            for num, name, _opp in named:
                hit = lookup_token(name, token_stat_map)
                if hit:
                    kws = hit.get("keywords") or []
                    acts.append(_act(
                        "summon_follower", hit["atk"], _n(num),
                        keyword=kws[0] if kws else "",
                        hp_value=hit["hp"] if hit["hp"] != hit["atk"] else 0,
                        token_name=name,
                        side="opp" if _opp else ""))
                elif is_amulet_token(name):
                    acts.append(_act(
                        "summon_follower", 0, _n(num),
                        token_name=name, filter_type="amulet",
                        side="opp" if _opp else ""))
                else:
                    acts.append(_act("summon_follower", 0, _n(num),
                                     token_name=name,
                                     side="opp" if _opp else ""))
                    needs_llm = True
        elif not _named_all and not any(
                a["action_type"] in ("summon_from_deck",
                                     "copy_follower")
                for a in acts) and (m := re.search(
                r"(?:召喚|叫出)" + _NUM
                + r"個([^。；;，,「」]{1,12}?)(?:到(?:自己的|敵方|我方)?(?:戰場|場)上|。|$)", seg)):
            name = m.group(2).strip()
            if name and name != "土之印" and not re.search(
                    r"\d+/\d+|從者$|護符$", name):
                hit = lookup_token(name, token_stat_map)
                if hit:
                    kws = hit.get("keywords") or []
                    acts.append(_act(
                        "summon_follower", hit["atk"], _n(m.group(1)),
                        keyword=kws[0] if kws else "",
                        hp_value=hit["hp"] if hit["hp"] != hit["atk"] else 0,
                        token_name=name))
                elif is_amulet_token(name):
                    acts.append(_act(
                        "summon_follower", 0, _n(m.group(1)),
                        token_name=name, filter_type="amulet"))
                else:
                    acts.append(_act("summon_follower", 0, _n(m.group(1)),
                                     token_name=name))
                    needs_llm = True
    if _unnamed_summon and any(
            a["action_type"] == "summon_follower" and a.get("token_name")
            for a in acts):
        acts = [a for a in acts if a not in _unnamed_summon]
        # 具名查不到仍 needs_llm（上方已標）；查到則不因佔位誤標
        if all(lookup_token(a.get("token_name"), token_stat_map)
               for a in acts if a["action_type"] == "summon_follower"):
            needs_llm = False
    # 給予其關鍵字：其=觸發來源從者（進場者/攻擊者），sim 以
    # context_follower（target=attacker 槽）傳入
    for zh, en in _KEYWORD_ZH.items():
        if re.search(rf"給予其(?!他)[^。；;]{{0,6}}【?{zh}】?", seg) and not any(
                a["action_type"] == "gain_keyword"
                and a.get("keyword") == en for a in acts):
            acts.append(_act("gain_keyword", keyword=en,
                             target="attacker", duration=duration,
                             **_class_filter_kwargs(seg)))
    # 墓地回收語序變體/謝幕回手自身
    if not any(a["action_type"] == "add_to_hand"
               and a.get("source") == "graveyard" for a in acts):
        # 線A35：墓地回手卡片/從者卡原生成佔位+回收雙計。
        if m := re.search(r"從(?:自己的)?墓地中?(?:隨機)?將" + _NUM
                          + r"張(從者|法術|護符)?(?:卡片|卡)?加入(?:自己的)?手牌", seg):
            acts = [a for a in acts if not (
                a["action_type"] == "add_to_hand"
                and a.get("token_name") in (
                    "從者", "法術", "護符", "卡片", "卡",
                    "從者卡", "法術卡", "護符卡"))]
            acts.append(_act(
                "add_to_hand", _n(m.group(1)), source="graveyard",
                filter_type={"法術": "spell", "護符": "amulet",
                             "從者": "follower"}.get(
                                 m.group(2) or "", "")))
            needs_llm = False
        elif re.search(r"將(?:這張卡片|此卡|這張卡)(?:的複製)?加入(?:自己的)?手牌", seg) \
                and not any(a["action_type"] == "copy_to_hand"
                            and a.get("source") == "copy_self"
                            for a in acts):
            # 線C21：「將此卡的複製加入手牌」原與複製段重複
            # 生成兩筆，入手2張
            acts.append(_act("copy_to_hand", 1, source="copy_self"))
    # 破壞這個從者（自身）
    if re.search(r"(?:破壞|消滅)這個從者", seg) and not any(
            a["action_type"] == "destroy_follower"
            and a.get("target") == "self" for a in acts):
        acts.append(_act("destroy_follower", target="self"))

    # 線G26：雙方各召喚原只召自己場、敵方那隻靜默遺失
    # 且不標 needs_llm；複製每筆召喚至敵方場（已明示敵方
    # 者不重複）。
    # 線A31：每位/每名/所有玩家各召喚、雙方玩家召喚原只召
    # 自己場靜默遺失；雙方各從牌組召喚原只拉自己一邊
    if re.search(r"雙方(?:玩家)?各(?:從(?:自己的)?(?:牌組|牌堆|手牌)中?)?(?:召喚|叫出)"
                 r"|在雙方(?:的)?(?:戰場|場)上各(?:召喚|叫出)"
                 r"|使雙方(?:各)?(?:召喚|叫出)"
                 r"|雙方(?:的)?(?:戰場|場)上各(?:召喚|叫出)"
                 r"|雙方玩家(?:各)?(?:召喚|叫出)"
                 r"|(?:每位|每名|所有)玩家(?:各)?(?:從(?:自己的)?(?:牌組|牌堆|手牌)中?)?(?:召喚|叫出)", seg):
        _both = []
        for _a in acts:
            _both.append(_a)
            if _a["action_type"] == "summon_follower" \
                    and _a.get("side") != "opp":
                _dup = dict(_a); _dup["side"] = "opp"
                _both.append(_dup)
            elif _a["action_type"] == "summon_from_deck" \
                    and _a.get("side") != "opp" \
                    and _a.get("target") != "opp":
                # 敵方那邊從敵方自己牌組/手牌拉到敵方場
                _dup = dict(_a)
                _dup["side"] = "opp"; _dup["target"] = "opp"
                _both.append(_dup)
        acts = _both
    # 線C20：已解析紋章句式（全部消失/數量條件/全部倒數）
    # 不再被「紋章/倒數」複雜標記誤標 partial；獲得紋章/
    # 單個消失等未解析者仍留標記守衛。
    # 線D31：倒數護符拉怪已承載，不被「倒數」標記誤標
    # 線A35：倒數護符檢索同已承載。
    if any(a["action_type"] in ("summon_from_deck", "tutor",
                                "cost_reduce_hand",
                                "cost_increase_hand",
                                "set_cost_hand")
           and a.get("filter_type") == "countdown_amulet"
           for a in acts):
        seg = seg.replace("倒數護符", "護符")
    _seg_guard = re.sub(
        r"使(?:敵方|自己的|自己|雙方)?(?:所有|全部)紋章消失"
        r"|使(?:敵方|自己的|自己|雙方)紋章(?:全部|全數)消失"
        r"|(?:敵方|自己的|自己|雙方)(?:所有|全部)紋章消失"
        r"|使(?:敵方|自己的|自己|雙方)?(?:所有|全部)紋章的?"
        r"倒數(?:回合數)?[+\-＋－]\d+"
        r"|(?:敵方|自己的|自己)?紋章(?:數量)?(?:為|有)?\d+"
        r"(?:個)?(?:以上|以下)"
        r"|(?:敵方|自己)?擁有(?:\d+個以上)?紋章"
        r"|(?:敵方|自己)?(?:沒有|未擁有)紋章", "", seg)
    _seg_guard = re.sub(_CANNOT_EVO_SELF, "", _seg_guard)
    if any(marker in _seg_guard for marker in _COMPLEX_MARKERS):
        needs_llm = True
    if any(re.search(pat, seg) for pat in _COMPLEX_PATTERNS):
        needs_llm = True
    if any(t in seg for t in _UNSUPPORTED_TRIGGERS):
        needs_llm = True
    # 線D31：召喚次數/多關鍵字第二關鍵字/已進化召喚原
    # 靜默遺失且不標 needs_llm（schema 無承載，明示 partial）
    if re.search(r"(?:召喚|叫出)[^。；;]*\d+次", seg) or re.search(
            r"具有【?(?:" + "|".join(_KEYWORD_ZH) +
            r")】?(?:與|和|、)【?(?:" + "|".join(_KEYWORD_ZH) +
            r")】?", seg) or re.search(
            r"(?:召喚|叫出)(?:\d+個)?(?:已進化的|進化後的)", seg):
        needs_llm = True
    # Step34A：捨棄/洗回全部在抽牌之前時，執行序須先棄後抽
    # （抽牌動作抽取順序在前，原會把剛抽的牌一併棄掉）
    # 線JS2b：先捨N張後抽（明越花的轉變）同理，任一捨棄量皆然
    # 線JS3 泛化至任意洗回張數與「返回/放回牌堆」句式
    # （10561310 隨機洗回1抽3、10563210 策動洗回2抽2：
    # 原 compile 抽牌在前，剛抽的牌可能被洗回）。
    _disc = [a for a in acts if a["action_type"] in
             ("discard_hand", "shuffle_hand_to_deck")]
    if _disc and any(a["action_type"] in (
            "draw", "draw_until", "copy_leftmost_hand")
            for a in acts) and any(
            w in seg for w in ("捨棄", "棄置", "洗回", "洗入",
                               "返回牌堆", "放回牌堆",
                               "返回牌庫", "放回牌庫")):
        _dpos = min(seg.find(w) for w in
                    ("捨棄", "棄置", "洗回", "洗入",
                     "返回牌堆", "放回牌堆",
                     "返回牌庫", "放回牌庫")
                    if w in seg)
        # 線JS2b：捨3後複製左起3張，複製須在捨棄後以剩餘手牌計
        _draw_m = re.search(r"抽|由左數來", seg)
        if _draw_m and _dpos < _draw_m.start():
            acts = _disc + [a for a in acts if a not in _disc]
    # 線JT255B：洗回/指定增益在抽牌之前時執行序照原文
    # （10711310 先洗2再抽2、10751310 先+0/+1再抽1；原 draw
    # 解析在前，洗回會洗掉剛抽的牌、增益順序亦顛倒）。
    _draw_idx = next((i for i, a in enumerate(acts)
                      if a["action_type"] in ("draw", "draw_until")), None)
    if _draw_idx is not None:
        _draw_pos = seg.find("抽")
        _pre = []
        if re.search(r"返回(?:自己的)?牌(?:堆|組)|洗(?:入|回)牌", seg) \
                and 0 <= seg.find("返回") < _draw_pos \
                or re.search(r"洗(?:入|回)牌", seg) \
                and seg.find("洗") < _draw_pos:
            _pre += [a for a in acts[_draw_idx:]
                     if a["action_type"] == "shuffle_hand_to_deck"]
        _buff_m = re.search(r"使其[+-]\d+/[+-]\d+", seg)
        if _buff_m and _buff_m.start() < _draw_pos:
            _pre += [a for a in acts[_draw_idx:]
                     if a["action_type"] in ("buff_ally", "buff_follower")
                     and a not in _pre]
        if _pre:
            acts = (acts[:_draw_idx] + _pre
                    + [a for a in acts[_draw_idx:] if a not in _pre])
    # 線C21：「複製…並使其獲得【X】」的「其」指複製體，原
    # gain_keyword target=self 誤給本體
    # 線D31：召喚…使其獲得/並給予其【X】同理（原誤給
    # 本體/觸發來源 attacker）
    # 線JT255：「使其+1/+0並獲得【疾馳】」的其=剛召喚者
    # （10633310 模式1），原 gain_keyword storm 誤給 self。
    if ("使其獲得" in seg or "給予其" in seg or re.search(
            r"使其[^。；;]{0,16}?並獲得", seg)) and any(
            a["action_type"] in ("copy_follower", "summon_follower",
                                 "summon_from_deck")
            for a in acts):
        for a in acts:
            if a["action_type"] == "gain_keyword" \
                    and a.get("target") in ("self", "attacker"):
                a["target"] = "just_summoned"
    # 線H28：「使1個自己的從者進化並給予其【X】」的其=剛進化
    # 者，原 gain_keyword target=attacker 誤給觸發來源（入場曲
    # 無 context 靜默無效）；改同目標+same_target_as_previous。
    # 「進化並回復其體力N點」原回復靜默遺失不標 needs_llm。
    _evo = next((a for a in acts if a["action_type"] in
                 ("evolve_follower", "super_evolve_follower")), None)
    if _evo is not None and re.search(
            r"(?:超)?進化[^。；;]*給予其(?!他)", seg):
        for a in acts:
            if a["action_type"] == "gain_keyword" \
                    and a.get("target") == "attacker":
                a["target"] = _evo.get("target", "")
                a["same_target_as_previous"] = True
    if _evo is not None and not any(
            a["action_type"] == "heal" for a in acts):
        if m := re.search(r"(?:超)?進化[^。；;]*回復其(?:體力|生命值)?"
                          + _NUM + r"點", seg):
            acts.append(_act("heal", _n(m.group(1)),
                             target=_evo.get("target", ""),
                             same_target_as_previous=True))
        elif re.search(r"(?:超)?進化[^。；;]*回復其(?:體力|生命值)?至上限",
                       seg):
            acts.append(_act("heal", 99, target=_evo.get("target", ""),
                             same_target_as_previous=True))
    # 線H29：「進化並給予其/使其+N/+N、攻擊力/生命值±N」
    # 的其=剛進化者，原 buff 排在進化前且無 same_target
    # （啟發式可能增益到另一隻）；「使其體力+N」原靜默
    # 遺失不標 needs_llm。改同目標並移至進化後。
    if _evo is not None and re.search(
            r"(?:超)?進化[^。；;]*(?:給予其|使其)(?!他)", seg) \
            and not any(a["action_type"] in (
                "copy_follower", "summon_follower",
                "summon_from_deck") for a in acts):
        _eb = next((a for a in acts if a["action_type"] in
                    ("buff_ally", "buff_follower")
                    and str(a.get("target", "")).startswith("chosen")),
                   None)
        if _eb is not None:
            _eb["target"] = _evo.get("target", "")
            _eb["same_target_as_previous"] = True
            acts.remove(_eb)
            acts.insert(acts.index(_evo) + 1, _eb)
        else:
            _jb = re.search(
                r"(?:給予其|使其)(?:獲得)?([+-]?\d+)/([+-]\d+)", seg)
            _ja = re.search(
                r"(?:給予其|使其)(?:獲得)?攻擊力([+-]\d+)", seg)
            _jh = re.search(
                r"(?:給予其|使其)(?:獲得)?(?:生命值|體力)([+-]\d+)",
                seg)
            _atk = int(_jb.group(1)) if _jb else \
                int(_ja.group(1)) if _ja else 0
            _hp = int(_jb.group(2)) if _jb else \
                int(_jh.group(1)) if _jh else 0
            if _atk or _hp:
                acts.insert(acts.index(_evo) + 1, _act(
                    "buff_ally", _atk, _hp,
                    target=_evo.get("target", ""),
                    same_target_as_previous=True, duration=duration))
    # 線H28：進化N次無承載（同目標已進化不可再進化，次數
    # 語意未定版），原靜默只進化1次且不標 needs_llm
    if re.search(r"(?:超)?進化\d+次", seg):
        needs_llm = True
    # 線D34：召喚…並給予其/使其獲得+N/+N 原誤歸指定我方
    # （其=剛召喚者）；單軸使其攻擊力/生命值±N、攻擊力與
    # 生命值+N 原靜默遺失。buff 段在召喚段之前，故在此收尾
    if any(a["action_type"] in ("copy_follower", "summon_follower",
                                 "summon_from_deck") for a in acts):
        _jb = re.search(
            r"(?:使其|給予其)(?:獲得)?([+-]?\d+)/([+-]\d+)", seg)
        if _jb:
            _done = False
            for a in acts:
                if a["action_type"] in ("buff_ally", "buff_follower") \
                        and a.get("target") == "chosen_my_follower" \
                        and a["value"] == int(_jb.group(1)) \
                        and a["secondary_value"] == int(_jb.group(2)):
                    a["target"] = "just_summoned"
                    _done = True
                    break
            if not _done and not any(
                    a.get("target") == "just_summoned"
                    and a["action_type"].startswith("buff")
                    for a in acts):
                acts.append(_act("buff_ally", int(_jb.group(1)),
                                 int(_jb.group(2)),
                                 target="just_summoned",
                                 duration=duration))
        else:
            _js = re.search(
                r"(?:使其|給予其)(?:獲得)?攻擊力與生命值(?:各)?\+(\d+)",
                seg)
            _ja = re.search(
                r"(?:使其|給予其)(?:獲得)?攻擊力([+-]\d+)", seg)
            _jh = re.search(
                r"(?:使其|給予其)(?:獲得)?生命值([+-]\d+)", seg)
            _atk = (int(_js.group(1)) if _js else
                    int(_ja.group(1)) if _ja else 0)
            _hp = (int(_js.group(1)) if _js else
                   int(_jh.group(1)) if _jh else 0)
            if (_atk or _hp) and not any(
                    a.get("target") == "just_summoned"
                    and a["action_type"].startswith("buff")
                    for a in acts):
                acts.append(_act("buff_ally", _atk, _hp,
                                 target="just_summoned",
                                 duration=duration))
    # 線D34：召喚直到填滿/到滿場為止數量無承載，原名稱
    # 污染且不標 needs_llm；明示 partial
    if re.search(r"(?:召喚|叫出)[^。；;]*(?:直到[^。；;]*(?:填滿|滿場)"
                 r"|到滿場為止|填滿(?:自己的)?(?:戰場|場))", seg):
        needs_llm = True
    # 線AU254：X 用法未承載（費用-X、獲得X個土之印等）原靜默
    # 無動作且 needs=False；無變量動作時明示 needs_llm 不臆測
    if re.search(r"[+-]X|X\s*(?:點|張|個)|費用-X", seg) and not any(
            a.get("value_source") or a.get("secondary_source")
            or a.get("target_count_source") for a in acts):
        needs_llm = True
    # 線JT255：「使其與這張卡片進化」=其與本體皆進化
    # （10672110 複本/10512110 同名召喚、10472110 指定其他
    # 從者）；原只抽到 evolve self，複本/指定者未進化。
    if "使其與這張卡片進化" in seg:
        _summons = [a for a in acts if a["action_type"] in (
            "copy_follower", "summon_follower", "summon_from_deck")]
        _other_tgt = ("just_summoned" if _summons else
                      "chosen_other_my_follower" if re.search(
                          r"指定\d+張自己戰場上其他[^。；;]*從者",
                          seg) else "")
        if _other_tgt and not any(
                a["action_type"] == "evolve_follower"
                and a.get("target") == _other_tgt for a in acts):
            _self_evo = next((a for a in acts
                              if a["action_type"] == "evolve_follower"
                              and a.get("target") == "self"), None)
            _new_evo = _act("evolve_follower", target=_other_tgt)
            if _self_evo is not None:
                acts.insert(acts.index(_self_evo), _new_evo)
            else:
                acts.append(_new_evo)
                acts.append(_act("evolve_follower", target="self"))
        elif not _other_tgt:
            needs_llm = True
    # 線JT255：召喚後「使其+N/+N/獲得【X】/進化」的 buff/
    # gain/evolve 抽取序在召喚前，原執行時 just_summoned 為
    # 空/舊批次（10672310/10633310）；召喚句在使其句之前時
    # 把召喚動作移到 just_summoned 動作之前。多個召喚動作
    # 的「使其」指全部召喚者（Step159 前例），單一
    # just_summoned 動作改 just_summoned_all，否則只增益
    # 最後一批。
    _summon_acts = [a for a in acts if a["action_type"] in (
        "copy_follower", "summon_follower", "summon_from_deck")]
    _js_acts = [a for a in acts
                if a.get("target") == "just_summoned"]
    if _summon_acts and _js_acts:
        _summon_pos = min(
            (seg.find(w) for w in ("召喚", "叫出", "複製")
             if w in seg), default=-1)
        _its_pos = min(
            (seg.find(w) for w in ("使其", "給予其")
             if w in seg), default=-1)
        if 0 <= _summon_pos < _its_pos:
            if len(_summon_acts) > 1 and len(_js_acts) == 1:
                _js_acts[0]["target"] = "just_summoned_all"
            _first_js = min(acts.index(a) for a in _js_acts)
            if min(acts.index(a) for a in _summon_acts) > _first_js:
                acts = ([a for a in acts if a not in _summon_acts]
                        [:_first_js] + _summon_acts
                        + [a for a in acts if a not in _summon_acts]
                        [_first_js:])
    # 線JT255：指定洗回/具名破壞句在抽牌句之前時，執行序
    # 須先洗回/破壞後抽（10621120/10632310）；抽取序 tutor/
    # draw 在前，原會先抽後洗/破壞。
    _draw_acts = [a for a in acts if a["action_type"] in (
        "draw", "tutor", "draw_until")]
    if _draw_acts:
        _draw_pos = seg.find("抽")
        for _pre_type, _pre_words in (
                ("shuffle_hand_to_deck", ("返回牌堆", "洗回", "洗入")),
                ("destroy_follower", ("將其破壞", "將其消滅"))):
            _pre = [a for a in acts
                    if a["action_type"] == _pre_type]
            _pre_pos = min((seg.find(w) for w in _pre_words
                            if w in seg), default=-1)
            if _pre and 0 <= _pre_pos < _draw_pos:
                _first_draw = min(acts.index(a) for a in _draw_acts)
                if min(acts.index(a) for a in _pre) > _first_draw:
                    _rest = [a for a in acts if a not in _pre]
                    acts = (_rest[:_first_draw] + _pre
                            + _rest[_first_draw:])
    # 線JU255Ab（10802310 救世英姿）：隨機複製敵方手牌後
    # 「使其消費-N」原遺失（needs=False 靜默漏減費）；複製體
    # 登記 just_added_hand，減費只作用複製體。
    _copy_idx = [i for i, a in enumerate(acts)
                 if a["action_type"] in ("copy_opp_hand_to_hand",
                                         "copy_opp_deck_to_hand")]
    _cm = re.search(r"使其消費-(\d+)", seg)
    if _copy_idx and _cm and not any(
            a["action_type"] == "cost_reduce_hand"
            and a.get("target") == "just_added_hand" for a in acts):
        acts.insert(_copy_idx[-1] + 1, _act(
            "cost_reduce_hand", int(_cm.group(1)),
            target="just_added_hand"))
    # 線JU255Ab：段內動作依句式順序非原文順序，兩組順序
    # 具語意者依原文位置重排（10802310 複製在抽牌前；
    # 10813310 水鏡的信賴召喚在全體+1/+1 前，召喚體亦吃增益）。
    def _move_before(moving_types, before_types, moving_pat,
                     before_pat):
        _mp = re.search(moving_pat, seg)
        _bp = re.search(before_pat, seg)
        if not _mp or not _bp or _mp.start() >= _bp.start():
            return
        _moving = [a for a in acts
                   if a["action_type"] in moving_types]
        _before = [a for a in acts
                   if a["action_type"] in before_types]
        if not _moving or not _before:
            return
        if acts.index(_moving[0]) < acts.index(_before[0]):
            return
        for _a in _moving:
            acts.remove(_a)
        _at = acts.index(_before[0])
        for _j, _a in enumerate(_moving):
            acts.insert(_at + _j, _a)
    _move_before(
        ("copy_opp_hand_to_hand", "copy_opp_deck_to_hand",
         "cost_reduce_hand"),
        ("draw",), r"複製", r"抽取|抽\d")
    _move_before(
        ("summon_from_deck",), ("buff_all_ally",),
        r"召喚", r"全部的從者卡[+-]|全體從者[+-]")
    return acts, needs_llm

def _condition_card_name(segment: str) -> str:
    """Step71 同名歷史條件的引號卡名；無引號/同名寫法回空字串。"""
    m = re.search(
        r"自己已進入戰場的其他[『「《]([^』」》]+)[』」》]",
        segment)
    return m.group(1).strip() if m else ""


_MECHANIC_COND_PATTERNS = [
    r"連擊[_\s]*\d+", r"土之秘術[_\s]*\d+", r"死靈術[_\s]*\d+",
    r"證據[_\s]*\d+", r"連携[_\s]*\d+(?!次)", r"融合[_\s]*\d+",
    r"信仰[_\s]*\d+", r"協作[_\s]*\d+", r"爆能強化[_\s]*\d+",
    r"激奏[_\s]*\d+", r"結晶[_\s]*\d+", r"解放奧義", r"(?<!解放)奧義",
    r"覺醒", r"魔力增幅\d+次以上",
    r"若自己已超進化|處於超進化狀態",  # 線A27：裸已超進化含敵方，與門檻pattern重複計雙條件
    r"本回合[^。]*已使用[^。]*?\d+張以上",
    r"連擊(?:數)?(?:未滿|未達|不足)\d+|連擊數(?:為|達)\d+以上",
    r"本回合已進行連携|已進行連携",
]

_THRESHOLD_CLAUSE_PATTERNS = [
    r"敵方(?:的)?生命值(?:為)?\d+(?:以下|以上)",
    r"(?<!敵方)(?:自己的)?生命值(?:為)?\d+(?:以下|以上)",
    r"敵方手牌(?:為|有)?\d+張(?:以上|以下)",
    r"(?<!敵方)手牌(?:為|有)?\d+張(?:以上|以下)",
    r"敵方(?:場上)?從者(?:為|有)?\d+個(?:以上|以下)",
    r"(?:自己(?:的)?(?:場上)?從者|自己的從者)(?:為|有)?\d+個(?:以上|以下)",
    r"場上有\d+個以上的自己的從者",
    r"敵方場上有\d+個以上的從者",
    r"敵方墓地(?:為|有)?\d+張(?:以上|以下)",
    r"(?<!敵方)(?:自己的|自己)?墓地(?:為|有)?\d+張(?:以上|以下)",
    r"墓地有\d+張以上",
    r"(?:敵方|自己的|自己)?土之印(?:數量)?(?:為|有)?\d+個(?:以上|以下)",
    r"(?:敵方|自己的|自己)?(?:場上|戰場上)?沒有土之印",
    r"PP最大值(?:為)?\d+以上",
    r"敵方(?:場上|戰場上)沒有從者",
    r"(?:自己的場上|自己場上|(?<!敵方)場上)沒有(?:自己的)?從者",
    r"敵方手牌(?:為)?0張|敵方沒有手牌",
    r"(?<!敵方)手牌(?:為)?0張|沒有手牌",
    r"(?:敵方|自己的|自己)?(?:場上|戰場上)?有土之印|場上有護符|(?:敵方|自己的|自己|我方)(?:的)?(?:場上|戰場上)?(?:有|沒有)(?:具有)?【?守護】?(?:的)?從者|敵方場上有護符",
    # 線E27：守護計數條件納入雙條件偵測
    r"(?:敵方|自己的|自己|我方)(?:的)?(?:場上|戰場上)?(?:有)?(?:至少)?\d+個(?:以上|以下)(?:的)?(?:具有)?【?守護】?(?:的)?從者|(?:敵方|自己的|自己|我方)(?:的)?(?:具有)?【?守護】?(?:的)?從者(?:數量)?(?:為|有|未滿|恰好)?\d+個?(?:以上|以下)?",
    r"手牌中有(?:法術|從者)",
    r"(?:自己的)?墓地有從者|敵方墓地有從者",
    r"原始(?:消費|費用)(?:為)?\d+的(?:卡片|從者)(?:張數|數量)?(?:為|有)?\d+(?:張|個)?以上",
    r"已進入戰場的其他(?:[『「《][^』」》]+[』」》]|同名(?:卡片|從者)?)(?:張數|數量)?(?:為|有)?\d+(?:張|個)?以上",
    # 線A27：新條件句式納入雙條件偵測，避免第二條件靜默遺失
    r"(?:敵方(?:已|未|尚未)|(?:自己|自己的)(?:未|尚未))超進化",
    r"(?:自己的)?生命值比敵方(?:高|低|多|少)|敵方生命值比自己(?:高|低)",
    r"(?:手牌|自己的從者|從者)比敵方(?:多|少)",
    r"(?:敵方|自己|自己的)?(?:場上|戰場上)?(?:有)?\d+個(?:以上|以下)(?:的)?護符",
    r"(?:敵方|自己|自己的)?護符(?:為|有)?\d+個(?:以上|以下)",
    r"(?:敵方)?手牌(?:恰好|未滿|至少)(?:為|有)?\d+張",
    # 線H25：進化點剩餘條件納入雙條件偵測
    r"(?:敵方|自己|自己的)?(?:超進化點|進化點)(?:剩餘|為|有)?\d+點?(?:以上|以下)",
    r"(?:敵方|自己|自己的)?(?:超進化點|進化點)(?:未滿|不足)\d+點?",
    r"(?:敵方|自己|自己的)從者(?:未滿|至少)(?:為|有)?\d+個",
    r"(?:敵方|自己|自己的)?(?:墓地|牌組|牌堆)(?:至少|未滿|恰好)(?:為|有)?\d+張",
    r"(?:敵方|自己|自己的)?(?:墓地|牌組|牌堆)(?:為|有)?\d+張以上",
    r"(?:敵方|自己|自己的)?生命值(?:至少|恰好)(?:為)?\d+",
    r"(?:敵方|自己|自己的)?手牌中(?:有|沒有)(?:法術|從者|護符|中立)",
    r"回合數(?:為)?\d+(?:以上|以下)|目前PP(?:為)?\d+(?:以上|以下)",
    # 線C27：超過/不超過/不少於/至多/小於/大於、證據/連携
    # 計數、場上沒有卡片、手牌中有N張以上納入雙條件偵測
    r"(?:敵方|自己|自己的)?(?:生命值|手牌|從者|墓地|護符|影子|紋章|土之印|信仰值|連擊|證據|連携|協作)(?:數|值)?(?:超過|不超過|不少於|至多|小於|大於|至少|恰好)(?:為|有)?\d+",
    r"(?:敵方|自己|自己的)?(?:場上|戰場上)沒有卡片",
    r"(?:敵方)?手牌中有\d+張以上(?:法術|從者|護符|中立)",
    r"(?:本回合)?(?:連携|協作)(?:數)?(?:為|有)?\d+(?:以上|以下)",
    r"敵方目前PP(?:為)?\d+(?:以上|以下)|(?:自己|自己的)PP最大值(?:為)?\d+以下",
    # 線C30：低於/高於/不低於/不高於/正好、牌組/紋章/土之印/
    # 回合/PP/進化點比較、領先量、至少有N個、存在語序、
    # 為空/已滿/沒有進化點納入雙條件偵測
    r"(?:敵方|自己|自己的)?(?:生命值|手牌|從者|墓地|護符|影子|紋章|土之印|牌組|牌堆|信仰值|連擊|證據|連携|協作|回合數|PP最大值|目前PP|超進化點|進化點)(?:數|值)?(?:低於|高於|不低於|不高於|正好|達到?)(?:為|有)?\d+",
    r"(?:生命值|手牌|從者)比(?:敵方|自己)(?:的)?(?:生命值|手牌|從者)?(?:高|低|多|少)\d+(?:點|張|個)?以上",
    r"至少有\d+個(?:敵方|自己的|自己)從者",
    r"(?:場上|戰場上)?(?:有|沒有)(?:敵方|自己的)從者|(?:敵方|自己)沒有(?:從者|護符)",
    r"(?:敵方|自己的|自己)?(?:墓地|牌組|牌堆|手牌)為空|(?:敵方|自己的|自己)?(?:手牌|場上|戰場上)已滿",
    r"(?:敵方|自己|自己的)?沒有(?:超進化點|進化點)",
    r"本回合(?:已)?抽(?:牌)?\d+張以上",
]


def _normalize_condition_segment(segment: str) -> str:
    """線C27：條件同義詞正規化（僅條件判讀用，不改原文）。

    對方/對手原誤讀自己（靜默反轉、不標 needs_llm）、我方
    從者原 none、敵方主戰者生命值原誤讀自己、手牌/從者/
    墓地「數量為N」原 none。數量/張數移除後既有句式可承載
    （各 pattern 的數量皆 optional，不影響既有命中）。
    """
    segment = segment.replace("對方", "敵方").replace("對手", "敵方")
    segment = segment.replace("我方", "自己")
    segment = segment.replace("主戰者", "")
    segment = segment.replace("數量", "").replace("張數", "")
    return segment


def _has_multiple_conditions(segment: str) -> bool:
    """Step74：雙條件偵測（原只留第一個、第二個靜默遺失）。

    僅認明確型態，避免動作片語誤判：機制標頭（連擊_2 等）
    + 若/如果門檻子句、若子句內 >=2 個門檻、若子句以且/
    並且連接兩述詞、或 >=2 種機制標頭。命中時呼叫端標
    needs_llm + condition=unsupported 抑制，不臆測合併。
    """
    segment = _normalize_condition_segment(segment)
    mech = [pat for pat in _MECHANIC_COND_PATTERNS
            if re.search(pat, segment)]
    # 解放奧義與奧義同屬一機制，不重複計
    if len(mech) >= 2:
        return True
    clause = ""
    if m := re.search(r"(?:若|如果)([^。；;]{0,80}?)(?:，|,|則)",
                      segment):
        clause = m.group(1)
    elif m := re.match(r"\s*([^。；;，,]{0,60}?)(?:時，|時,)",
                       segment):
        clause = m.group(1)
    if not clause:
        return False
    hits = []
    for pat in _THRESHOLD_CLAUSE_PATTERNS:
        for mm in re.finditer(pat, clause):
            hits.append((mm.start(), mm.end()))
    # 去除重疊命中（同一片語被多 pattern 命中只計一次）
    hits.sort()
    merged = []
    for start, end in hits:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if len(merged) >= 2:
        return True
    if mech and merged:
        return True
    if merged and re.search(r"且|並且|同時", clause):
        # 且連接的第二述詞未被門檻 pattern 認出，仍是雙條件
        return True
    return False


def _segment_condition(segment: str):
    """段落條件 → (condition_type, threshold, metric, op)。

    Step22 新增證據/連携/融合與通用門檻（生命/場面/手牌/墓地/
    土之印存在/敵方守護）。metric/op 僅 threshold 時有值。
    """
    segment = _normalize_condition_segment(segment)
    # 線C30：雙方/每位玩家/任一方條件原誤讀自己且不標
    # needs_llm（「若雙方手牌為3張以上」只看自己手牌）。
    # sim 單一 threshold 無法承載雙方 AND/任一 OR，抑制；
    # 僅查條件子句，動作的「雙方各抽」不受影響。
    _clause = ""
    if _m := re.search(r"(?:若|如果)([^。；;]{0,80}?)(?:，|,|則)",
                       segment):
        _clause = _m.group(1)
    elif _m := re.match(
            r"\s*(?:入場曲|謝幕曲|進化時|超進化時)?\s*"
            r"([^。；;，,]{0,60}?)(?:時，|時,)", segment):
        _clause = _m.group(1)
    if re.search(r"雙方|每位玩家|每一位玩家|所有玩家|任一玩家"
                 r"|任一方", _clause):
        return "unsupported", 0, "", ">="
    # Step70 替代費用/新機制條件（激奏/結晶為出牌形態，
    # 現有 action 編碼不能選形態 -> unsupported 安全抑制，
    # 不在正常打出時誤觸；爆能強化 sim 扣差額 PP）
    if re.search(r"激奏[_\s]*\d+|結晶[_\s]*\d+", segment):
        return "unsupported", 0, "", ">="
    # Step74：替代形態無數字（激奏：/結晶：/爆能強化：）原
    # 誤歸 fanfare 無條件執行；無費用數字無法建模，抑制。
    if re.search(r"(?:^|[。；;，,\s【])(?:激奏|結晶|爆能強化)"
                 r"(?![_\s]*\d)\s*[：:]", segment) or \
            re.search(r"^(?:激奏|結晶|爆能強化)(?![_\s]*\d)", segment.strip()):
        return "unsupported", 0, "", ">="
    if m := re.search(r"爆能強化[_\s]*(\d+)", segment):
        return "enhance", int(m.group(1)), "", ">="
    # 線JS2b：自己/敵方手牌原始消費前N合計比較（軍扇偉丈夫；
    # 原條件遺失變無條件全破）。metric 差值 >0 承載，N入metric名。
    if (m := re.search(
            r"自己手牌中按「原始消費由大至小的前(\d+)張卡片之合計」"
            r"大於敵方手牌中按「原始消費由大至小的前(\d+)張卡片之合計」",
            segment)) and m.group(1) == m.group(2):
        return ("threshold", 0,
                f"hand_top{m.group(1)}_original_cost_diff", ">")
    # 線H25：進化點/超進化點剩餘條件原遺失、無條件執行
    # 且不標 needs_llm（「進化點為0時抽1」白抽）。
    if m := re.search(
            r"(敵方|自己|自己的)?(超進化點|(?<!超)進化點)"
            r"(?:剩餘|為|有)?(\d+)點?(以上|以下)", segment):
        _met = ("opp_" if m.group(1) == "敵方" else "my_") + (
            "sep" if m.group(2) == "超進化點" else "ep")
        return ("threshold", int(m.group(3)), _met,
                ">=" if m.group(4) == "以上" else "<=")
    if m := re.search(
            r"(敵方|自己|自己的)?(超進化點|(?<!超)進化點)"
            r"(?:未滿|不足)(\d+)點?", segment):
        _met = ("opp_" if m.group(1) == "敵方" else "my_") + (
            "sep" if m.group(2) == "超進化點" else "ep")
        return "threshold", int(m.group(3)), _met, "<"
    if m := re.search(
            r"(敵方|自己|自己的)?(超進化點|(?<!超)進化點)"
            r"(?:為|恰好為?|剩餘)(\d+)點?(?![以\d])", segment):
        _met = ("opp_" if m.group(1) == "敵方" else "my_") + (
            "sep" if m.group(2) == "超進化點" else "ep")
        return "threshold", int(m.group(3)), _met, "=="
    # 線A22：信仰條件分流（原僅【信仰_N】/使信仰值-N，
    # 其餘句式獎勵免費執行）：未滿/不足/以下為非消耗
    # threshold；消耗N點/信仰值-N 為消耗型 faith；
    # 信仰值N以上（無消耗）為非消耗 threshold。
    # 線C36+H30聯集：敵方信仰值讀 opp_faith_count（C36，
    # 取代H30 unsupported）；信仰無「值」形（H30）亦承載。
    if m := re.search(r"(敵方|對手)?(?:的)?信仰(?:值)?(?:未滿|不足|小於)(\d+)", segment):
        return ("threshold", int(m.group(2)),
                "opp_faith_count" if m.group(1) else "faith_count", "<")
    if m := re.search(r"(敵方|對手)?(?:的)?信仰(?:值)?(?:為)?(\d+)以下", segment):
        return ("threshold", int(m.group(2)),
                "opp_faith_count" if m.group(1) else "faith_count", "<=")
    if m := re.search(r"消耗(\d+)點信仰", segment) or \
            re.search(r"(?<!敵方)(?<!對手)信仰值-(\d+)", segment):
        return "faith", int(m.group(1)), "", ">="
    if m := re.search(r"(敵方|對手)?(?:的)?信仰(?:值)?(?:為)?(\d+)以上", segment):
        return ("threshold", int(m.group(2)),
                "opp_faith_count" if m.group(1) else "faith_count", ">=")
    if m := re.search(r"手牌中的法術卡(?:張數)?為(\d+)以上", segment):
        return "threshold", int(m.group(1)), "my_hand_spell", ">="  # 線JP255
    if m := re.search(r"信仰[_\s]*(\d+)", segment):
        return "faith", int(m.group(1)), "", ">="
    if "解放奧義" in segment:
        return "skybound", 15, "", ">="
    if re.search(r"奧義", segment):
        return "skybound", 10, "", ">="
    if m := re.search(r"協作[_\s]*(\d+)", segment):
        # 協作=本場自己從者進場累計（含本體），同連携計數器
        return "rally", int(m.group(1)), "", ">="
    # 線B18：反轉連擊（未滿/未達/不足/以下）原誤歸 >= 或
    # 無條件靜默執行；以 threshold combo_count 反轉 op
    # 承載（sim static_cost 已 +1 含本卡，同煙管互斥分支）。
    # 線C36：敵方連擊讀敵方計數（不含本卡），原誤歸自己
    # combo/combo_count（含本卡 static +1，雙重誤判）
    if m := re.search(r"(敵方)?連擊(?:數)?(?:未滿|未達|不足)(\d+)",
                      segment):
        return ("threshold", int(m.group(2)),
                "opp_combo_count" if m.group(1) else "combo_count", "<")
    if m := re.search(r"連擊[_\s]*(\d+)未滿", segment):
        return "threshold", int(m.group(1)), "combo_count", "<"
    if m := re.search(r"(敵方)?連擊(?:數)?(?:為|在)?(\d+)以下", segment):
        return ("threshold", int(m.group(2)),
                "opp_combo_count" if m.group(1) else "combo_count", "<=")
    if m := re.search(r"敵方連擊(?:數)?(?:為|達)(\d+)以上", segment):
        return "threshold", int(m.group(1)), "opp_combo_count", ">="
    if m := re.search(r"連擊[_\s]*(\d+)", segment) or \
            re.search(r"(?<!敵方)連擊(?:數)?(?:為|達)(\d+)以上", segment) or \
            re.search(r"(?<!敵方)本回合[^。]*已使用[^。]*?(\d+)張以上",
                      segment):
        return "combo", int(m.group(1)), "", ">="
    if m := re.search(r"土之秘術[_\s]*(\d+)", segment) or \
            re.search(r"消耗(\d+)個土之印", segment):
        return "earth_rite", int(m.group(1)), "", ">="
    if m := re.search(r"死靈術[_\s]*(\d+)", segment) or \
            re.search(r"消耗墓地[^。]*?(\d+)", segment) or \
            re.search(r"消耗(\d+)(?:張墓地|個影子)", segment):
        # 線D21：「消耗4張墓地卡片」「消耗2個影子」原未認，
        # 收益無條件免費執行（影子=墓地計數，同 sim）。
        return "necromancy", int(m.group(1)), "", ">="
    if m := re.search(r"敵方影子(?:數量)?(?:為|有)?(\d+)(?:個)?以上",
                      segment):
        return "threshold", int(m.group(1)), "opp_graveyard", ">="
    if m := re.search(r"(?:自己的)?影子(?:數量)?(?:為|有)?(\d+)"
                      r"(?:個)?以上", segment):
        # 線D21：影子數量門檻原遺失無條件執行
        return "threshold", int(m.group(1)), "my_graveyard", ">="
    if re.search(r"敵方墓地沒有從者", segment):
        return "threshold", 0, "opp_graveyard", "=="
    if re.search(r"(?:自己的)?(?<!敵方)墓地沒有從者", segment):
        # 線D21：原遺失無條件執行；同「墓地有從者」近似
        # 以墓地計數判定（計數含法術，報告明示）。
        return "threshold", 0, "my_graveyard", "=="
    if m := re.search(r"證據[_\s]*(\d+)", segment):
        return "evidence", int(m.group(1)), "", ">="
    # 線X254：連携條件分流（原僅【連携_N】，敵方連携誤讀
    # 自己、本回合連携N次誤歸累計、連携未滿無條件被抑制）。
    # 本回合連携只計入場從者（Step217 Nai），以
    # rally_this_turn/opp_rally_this_turn threshold 承載。
    if m := re.search(r"(敵方)?本回合(?:已進行)?(?:連携|協作)"
                      r"(?:數)?(\d+)次以上", segment) or \
            re.search(r"(敵方)?本回合已進行(?:連携|協作)(\d+)次",
                      segment):
        return ("threshold", int(m.group(2)),
                "opp_rally_this_turn" if m.group(1)
                else "rally_this_turn", ">=")
    if m := re.search(r"(敵方)?本回合(?:連携|協作)(?:數)?"
                      r"(?:未滿|未達|不足|小於)(\d+)次?", segment):
        return ("threshold", int(m.group(2)),
                "opp_rally_this_turn" if m.group(1)
                else "rally_this_turn", "<")
    if m := re.search(r"(敵方)?(?:連携|協作)(?:數)?"
                      r"(?:未滿|未達|不足|小於)(\d+)", segment):
        return ("threshold", int(m.group(2)),
                "opp_rally_count" if m.group(1)
                else "rally_count", "<")
    if m := re.search(r"敵方(?:連携|協作)[_\s]*(\d+)", segment) or \
            re.search(r"敵方(?:連携|協作)(?:數)?(?:為|有)?(\d+)以上",
                      segment):
        return "threshold", int(m.group(1)), "opp_rally_count", ">="
    if m := re.search(r"敵方(?:連携|協作)(?:數)?(?:為|有)?(\d+)時",
                      segment):
        return "threshold", int(m.group(1)), "opp_rally_count", "=="
    if m := re.search(r"敵方(?:連携|協作)(?:數)?(?:為|有)?(\d+)以下",
                      segment):
        return "threshold", int(m.group(1)), "opp_rally_count", "<="
    if m := re.search(r"敵方(?:連携|協作)(?:數)?恰好(?:為|有)?(\d+)",
                      segment):
        return "threshold", int(m.group(1)), "opp_rally_count", "=="
    if m := re.search(r"連携[_\s]*(\d+)", segment):
        return "rally", int(m.group(1)), "", ">="
    if re.search(r"本回合已進行連携|已進行連携", segment):
        # 近似：以累計連携>=1 代替「本回合已連携」（見報告）
        return "rally_this_turn", 1, "", ">="
    # 線C20：紋章數量條件（原「數量為2以上」無條件執行、
    # 「擁有紋章」unsupported；metric my_emblem_count 既有，
    # opp_emblem_count 本線補 sim）。
    if m := re.search(r"敵方(?:的)?紋章(?:數量)?(?:為|有)?(\d+)"
                      r"(?:個)?以上", segment) or re.search(
            r"敵方擁有(\d+)個以上紋章", segment):
        return "threshold", int(m.group(1)), "opp_emblem_count", ">="
    if m := re.search(r"(?:自己的)?紋章(?:數量)?(?:為|有)?(\d+)"
                      r"(?:個)?以上", segment) or re.search(
            r"(?:自己)?擁有(\d+)個以上紋章", segment):
        return "threshold", int(m.group(1)), "my_emblem_count", ">="
    if m := re.search(r"敵方(?:的)?紋章(?:數量)?(?:為|有)?(\d+)"
                      r"(?:個)?以下", segment):
        return "threshold", int(m.group(1)), "opp_emblem_count", "<="
    if m := re.search(r"(?:自己的)?紋章(?:數量)?(?:為|有)?(\d+)"
                      r"(?:個)?以下", segment):
        return "threshold", int(m.group(1)), "my_emblem_count", "<="
    if re.search(r"敵方(?:沒有|未擁有)紋章", segment):
        return "threshold", 0, "opp_emblem_count", "=="
    if re.search(r"(?:自己)?(?:沒有|未擁有)紋章", segment):
        return "threshold", 0, "my_emblem_count", "=="
    if re.search(r"敵方擁有紋章", segment):
        return "threshold", 1, "opp_emblem_count", ">="
    if re.search(r"(?:自己)?擁有紋章", segment):
        return "threshold", 1, "my_emblem_count", ">="
    # 線A20：此卡自身融合狀態條件（覆寫卡 fused_count /
    # self_fusion_kind_count 寫法）；原 unsupported 整段抑制。
    if m := re.search(r"融合種類(?:數)?(?:為|有)?(\d+)(?:種)?以上",
                      segment):
        return ("threshold", int(m.group(1)),
                "self_fusion_kind_count", ">=")
    if m := re.search(r"融合種類(?:數)?為(\d+)", segment):
        return ("threshold", int(m.group(1)),
                "self_fusion_kind_count", "==")
    if re.search(r"(?:若|如果)?(?:尚)?(?:未|沒有)有?卡片?與此卡"
                 r"(?:進行)?融合|若此卡尚未融合", segment):
        return "threshold", 0, "fused_count", "=="
    if re.search(r"(?:若|如果)?已有卡片?與此卡(?:進行)?融合"
                 r"|若此卡已(?:經)?融合", segment):
        return "threshold", 1, "fused_count", ">="
    if m := re.search(r"融合[_\s]*(\d+)", segment):
        return "fusion", int(m.group(1)), "", ">="
    if re.search(r"未覺醒|尚未覺醒|沒有覺醒", segment):
        return "threshold", 6, "max_pp", "<="
    if "覺醒" in segment:
        return "overflow", 7, "", ">="
    # 線A27：敵方超進化原誤歸自己 super_evolved_state 且不標
    # needs_llm（靜默誤判）；自己/敵方未超進化原 none 被抑制。
    # 敵方場上超進化從者原誤歸 my_super_evolved_on_board。
    if re.search(r"敵方(?:場上|戰場上)有(?:超進化|已超進化)(?:的)?從者", segment):
        return "threshold", 1, "opp_super_evolved_on_board", ">="
    if re.search(r"敵方(?:場上|戰場上)沒有(?:超進化|已超進化)(?:的)?從者", segment):
        return "threshold", 0, "opp_super_evolved_on_board", "=="
    if re.search(r"敵方(?:已|已經)超進化(?!點)", segment):
        return "threshold", 1, "opp_super_evolved_state", ">="
    if re.search(r"敵方(?:未|尚未|沒有)超進化(?!點)", segment):
        return "threshold", 0, "opp_super_evolved_state", "=="
    if re.search(r"(?:自己|我方)(?:未|尚未|沒有)超進化(?!點)", segment):
        return "threshold", 0, "my_super_evolved_state", "=="
    # Step75：超進化狀態分流——自身/場上存在/主戰者歷史
    # 原一律映射全場歷史（超進化者離場後仍成立誤判）
    if re.search(r"(?:此從者|這張卡片?|自身)(?:處於|已|是)?超進化"
                 r"(?:狀態)?", segment):
        return "threshold", 1, "self_super_evolved", ">="
    if re.search(r"(?:自己)?(?:戰場上|場上)有(?:超進化|已超進化)"
                 r"(?:的)?從者|有超進化從者", segment):
        return "threshold", 1, "my_super_evolved_on_board", ">="
    # 線JU255Ab：已超進化解禁的回合=解禁回合（先攻T7/後攻T6），
    # 非已超進化歷史（10872310 無垢的日子原誤 super_evolved_state，
    # 未超進化過的解禁回合不回復、超進化過的未解禁回合誤回復）。
    if re.search(r"超進化解禁", segment):
        return "threshold", 1, "super_evolve_unlocked", ">="
    if re.search(r"若自己已超進化(?!點)|處於超進化狀態|已超進化(?!點)", segment):
        return "super_evolved_state", 0, "", ">="
    if m := re.search(r"魔力增幅(\d+)次以上", segment):
        return "spellboost", int(m.group(1)), "", ">="
    # 線C25：條件四輪（皆探測重現）。敵方PP最大值原誤讀自己
    # max_pp、敵方墓地卡片N張以上原誤讀自己墓地；在N以下/以上、
    # 場上有N個以上從者、手牌張數、恰好為N張/個、復仇狀態、
    # 進化/中立從者在場、滿場原皆 none 被守衛抑制。
    if m := re.search(r"敵方(?:的)?PP最大值(?:為|在)?(\d+)以上", segment):
        return "threshold", int(m.group(1)), "opp_max_pp", ">="
    if m := re.search(r"敵方(?:的)?PP最大值(?:為|在)?(\d+)以下", segment):
        return "threshold", int(m.group(1)), "opp_max_pp", "<="
    if m := re.search(r"敵方(?:的)?PP最大值未滿(\d+)", segment):
        return "threshold", int(m.group(1)) - 1, "opp_max_pp", "<="
    if m := re.search(r"敵方(?:的)?PP最大值至少(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "opp_max_pp", ">="
    if m := re.search(r"敵方(?:的)?PP最大值恰好(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "opp_max_pp", "=="
    if m := re.search(r"敵方墓地卡片(?:為|有)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "opp_graveyard", ">="
    if re.search(r"敵方(?:處於)?復仇狀態|敵方已復仇", segment):
        return "threshold", 10, "opp_hp", "<="
    if re.search(r"(?:自己)?(?:處於)?復仇狀態|(?<!敵方)已復仇", segment):
        return "threshold", 10, "my_hp", "<="
    if re.search(r"敵方(?:場上|戰場上)?滿場", segment):
        return "threshold", 5, "opp_board_slots", ">="
    if re.search(r"(?:自己(?:的)?)?(?:場上|戰場上)滿場", segment):
        return "threshold", 5, "my_board_slots", ">="
    if m := re.search(r"敵方(?:場上|戰場上)有(\d+)個以上的?(?:敵方)?從者", segment):
        return "threshold", int(m.group(1)), "opp_board", ">="
    if m := re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)有(\d+)個以上的?(?:自己的)?從者", segment):
        return "threshold", int(m.group(1)), "my_board", ">="
    if m := re.search(r"敵方手牌張數(?:為|有)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "opp_hand", ">="
    if m := re.search(r"(?<!敵方)手牌張數(?:為|有)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "my_hand", ">="
    if m := re.search(r"敵方手牌張數(?:為|有)?(\d+)張以下", segment):
        return "threshold", int(m.group(1)), "opp_hand", "<="
    if m := re.search(r"(?<!敵方)手牌張數(?:為|有)?(\d+)張以下", segment):
        return "threshold", int(m.group(1)), "my_hand", "<="
    for _pat, _metric, _unit in (
            (r"敵方(?:的)?生命值", "opp_hp", ""),
            (r"(?:自己的)?(?<!敵方)生命值", "my_hp", ""),
            (r"敵方手牌", "opp_hand", "張"),
            (r"(?<!敵方)手牌", "my_hand", "張"),
            (r"敵方從者", "opp_board", "個"),
            (r"(?:自己的|自己)從者", "my_board", "個"),
            (r"敵方護符", "opp_amulet_count", "個"),
            (r"(?:自己的|自己)護符", "my_amulet_count", "個")):
        if m := re.search(_pat + r"在(\d+)" + _unit + r"以下", segment):
            return "threshold", int(m.group(1)), _metric, "<="
        if m := re.search(_pat + r"在(\d+)" + _unit + r"以上", segment):
            return "threshold", int(m.group(1)), _metric, ">="
    for _pat, _metric, _unit in (
            (r"敵方手牌", "opp_hand", "張"),
            (r"(?<!敵方)手牌", "my_hand", "張"),
            (r"敵方從者", "opp_board", "個"),
            (r"(?:自己的|自己)從者", "my_board", "個")):
        if m := re.search(_pat + r"為(\d+)" + _unit + r"(?:時|，|,)", segment):
            return "threshold", int(m.group(1)), _metric, "=="
    if m := re.search(r"敵方(?:場上|戰場上)?有(\d+)個以上的?進化從者"
                      r"|敵方進化從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "opp_evolved_board_count", ">="
    if m := re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)?有(\d+)個以上的?進化從者"
                      r"|(?:自己的|自己)進化從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_evolved_board_count", ">="
    if re.search(r"敵方(?:場上|戰場上)有進化從者", segment):
        return "threshold", 1, "opp_evolved_board_count", ">="
    if re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)有進化從者", segment):
        return "threshold", 1, "my_evolved_board_count", ">="
    if re.search(r"敵方(?:場上|戰場上)沒有進化從者", segment):
        return "threshold", 0, "opp_evolved_board_count", "=="
    if re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)沒有進化從者", segment):
        return "threshold", 0, "my_evolved_board_count", "=="
    # 線H27：「已進化的從者/進化後的從者」名詞變體原
    # unsupported（metric 已存在，僅句式缺）
    _EVN = r"(?:已進化的?|進化後的?)從者"
    if m := re.search(r"敵方(?:的)?(?:場上|戰場上)?(?:有)?(\d+)"
                      r"個以上的?" + _EVN
                      + r"|敵方(?:的)?" + _EVN + r"(?:為|有)?(\d+)"
                      r"個以上", segment):
        return ("threshold", int(m.group(1) or m.group(2)),
                "opp_evolved_board_count", ">=")
    if m := re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)?(?:有)?"
                      r"(\d+)個以上的?" + _EVN
                      + r"|(?:自己(?:的)?|我方)" + _EVN + r"(?:為|有)?"
                      r"(\d+)個以上", segment):
        return ("threshold", int(m.group(1) or m.group(2)),
                "my_evolved_board_count", ">=")
    if re.search(r"敵方(?:的)?(?:場上|戰場上)沒有" + _EVN, segment):
        return "threshold", 0, "opp_evolved_board_count", "=="
    if re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)沒有" + _EVN,
                 segment):
        return "threshold", 0, "my_evolved_board_count", "=="
    if re.search(r"敵方(?:的)?(?:場上|戰場上)有" + _EVN, segment):
        return "threshold", 1, "opp_evolved_board_count", ">="
    if re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)有" + _EVN,
                 segment):
        return "threshold", 1, "my_evolved_board_count", ">="
    if m := re.search(r"敵方(?:場上|戰場上)?有(\d+)個以上的?中立從者"
                      r"|敵方中立從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "opp_neutral_board_count", ">="
    if m := re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)?有(\d+)個以上的?中立從者"
                      r"|(?:自己的|自己)中立從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_neutral_board_count", ">="
    if re.search(r"敵方(?:場上|戰場上)有中立從者", segment):
        return "threshold", 1, "opp_neutral_board_count", ">="
    if re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)有中立從者", segment):
        return "threshold", 1, "my_neutral_board_count", ">="
    if re.search(r"敵方(?:場上|戰場上)沒有中立從者", segment):
        return "threshold", 0, "opp_neutral_board_count", "=="
    if re.search(r"(?:自己(?:的)?|我方)(?:場上|戰場上)沒有中立從者", segment):
        return "threshold", 0, "my_neutral_board_count", "=="
    # --- 通用門檻（Step34A 敵方生命/空場/空手/墓地有從者）---
    # Step71：賽菲巫「入神的實驗體」等本場同名進場歷史。
    # 這是累計歷史（已離場亦計），不是目前場上張數；卡名由
    # _condition_card_name 另行擷取填 branch.condition_card_name。
    if m := re.search(
            r"(?:本次對戰中|本場(?:對戰)?中|這場對戰中)?"
            r"自己已進入戰場的其他"
            r"(?:[『「《][^』」》]+[』」》]|同名(?:卡片|從者)?)"
            r"(?:張數|數量)?(?:為|有)?(\d+)(?:張|個)?以上",
            segment):
        return ("threshold", int(m.group(1)),
                "my_other_same_name_entered_count", ">=")
    # Step70：好奇的探鼠等「其他原始消費為 N 的卡片張數
    # 為 M 以上」不可丟棄條件，否則入場 +2/+1 會在空場
    # 誤觸。metric 帶原始消費 N，sim 計數時排除自身。
    if m := re.search(
            r"(?:自己(?:的)?(?:戰場上|場上)|戰場上|場上)其他"
            r"原始(?:消費|費用)(?:為)?(\d+)的(?:卡片|從者)"
            r"(?:張數|數量)?(?:為|有)?(\d+)(?:張|個)?以上",
            segment):
        return ("threshold", int(m.group(2)),
                f"my_other_board_original_cost_{int(m.group(1))}_count",
                ">=")
    if re.search(r"(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)[^。；;，,]{0,8}從者",
                 segment):
        return "none", 0, "", ">="  # 目標過濾非主戰者門檻，守衛標記
    if m := re.search(r"敵方(?:的)?生命值(?:為)?(\d+)(?:點)?以下", segment):
        return "threshold", int(m.group(1)), "opp_hp", "<="
    if m := re.search(r"敵方(?:的)?生命值(?:為)?(\d+)(?:點)?以上", segment):
        return "threshold", int(m.group(1)), "opp_hp", ">="
    if m := re.search(r"(?:自己的)?生命值(?:為)?(\d+)(?:點)?以下", segment):
        return "threshold", int(m.group(1)), "my_hp", "<="
    if m := re.search(r"(?:自己的)?生命值(?:為)?(\d+)(?:點)?以上", segment):
        return "threshold", int(m.group(1)), "my_hp", ">="
    if re.search(r"敵方(?:場上|戰場上)沒有從者", segment):
        return "threshold", 0, "opp_board", "=="
    if re.search(r"(?:自己的場上|自己場上|(?<!敵方)場上)沒有(?:自己的)?從者",
                 segment):
        return "threshold", 0, "my_board", "=="
    # Step74：敵方空手須先於我方裸片語（原誤 my_hand）
    if re.search(r"敵方手牌(?:為)?0張|敵方沒有手牌|敵方手牌沒有卡片",
                 segment):
        return "threshold", 0, "opp_hand", "=="
    if re.search(r"(?<!敵方)手牌(?:為)?0張|(?<!敵方)沒有手牌"
                 r"|(?<!敵方)手牌沒有卡片", segment):
        return "threshold", 0, "my_hand", "=="
    if re.search(r"敵方墓地有從者", segment):
        return "threshold", 1, "opp_graveyard", ">="
    if re.search(r"(?:自己的)?(?<!敵方)墓地有從者", segment):
        # 近似：墓地計數含法術，以 >=1 代替有從者（報告明示）
        return "threshold", 1, "my_graveyard", ">="
    if m := re.search(r"場上有(\d+)個以上的自己的從者|自己的從者(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_board", ">="
    if m := re.search(r"敵方場上有(\d+)個以上的從者|敵方從者(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "opp_board", ">="
    # 線E22：守護條件補齊——己方守護（my_ward metric 既有
    # 卻無 compile 句式，原 unsupported）、【守護】括號、
    # 計數門檻（metric 已改計數）；原僅敵方無括號有無判定。
    # 線E27：具有【守護】的/至少/以下/未滿/恰好/數量為
    # 原 unsupported（條件遺失標 needs_llm）；比照光紋/威壓補齊
    for _side_pat, _metric in ((r"敵方(?:的)?", "opp_ward"),
                               (r"(?:自己的|自己|我方)(?:的)?", "my_ward")):
        _w = r"(?:具有)?【?守護】?(?:的)?從者"
        if m := re.search(_side_pat + r"(?:場上|戰場上)?(?:有)?(?:至少)?(\d+)(?:個|名|張)以上(?:的)?" + _w
                          + r"|" + _side_pat + _w + r"(?:數量)?(?:為|有)?(\d+)(?:個|名|張)?以上"
                          + r"|" + _side_pat + r"(?:場上|戰場上)?有至少(\d+)(?:個|名|張)" + _w, segment):
            return "threshold", int(next(g for g in m.groups() if g)), _metric, ">="
        if m := re.search(_side_pat + r"(?:場上|戰場上)?(?:有)?(\d+)個以下(?:的)?" + _w
                          + r"|" + _side_pat + _w + r"(?:數量)?(?:為|有)?(\d+)個?以下", segment):
            return "threshold", int(m.group(1) or m.group(2)), _metric, "<="
        if m := re.search(_side_pat + _w + r"(?:數量)?未滿(\d+)個?", segment):
            return "threshold", int(m.group(1)) - 1, _metric, "<="
        if m := re.search(_side_pat + _w + r"(?:數量)?(?:恰好|為|有)(\d+)(?:個|名|張)?"
                          + r"|" + _side_pat + r"(?:場上|戰場上)?有(\d+)(?:個|名|張)(?:的)?" + _w,
                          segment):
            # 線E33：守護從者有2個/場上有2名守護原 unsupported
            return "threshold", int(m.group(1) or m.group(2)), _metric, "=="
        if re.search(_side_pat + r"(?:場上|戰場上)?有" + _w, segment):
            return "threshold", 1, _metric, ">="
        if re.search(_side_pat + r"(?:場上|戰場上)?沒有" + _w, segment):
            return "threshold", 0, _metric, "=="
    # 線E24：光紋條件比照守護（原 unsupported 且光紋
    # 洩漏為自身常駐）；metric my/opp_light_rune 計數。
    if m := re.search(r"敵方(?:的)?(?:場上|戰場上)?(?:有)?(\d+)個以上的?【?光紋】?從者"
                      r"|敵方【?光紋】?從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "opp_light_rune", ">="
    if m := re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?(?:有)?(\d+)個以上的?【?光紋】?從者"
                      r"|(?:自己的|自己|我方)【?光紋】?從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_light_rune", ">="
    if re.search(r"敵方(?:場上|戰場上)?有(?:具有)?【?光紋】?(?:的)?從者", segment):
        return "threshold", 1, "opp_light_rune", ">="
    if re.search(r"(?:自己的|自己|我方)(?:場上|戰場上)?有(?:具有)?【?光紋】?(?:的)?從者", segment):
        return "threshold", 1, "my_light_rune", ">="
    if re.search(r"(?:自己的|自己|我方)(?:場上|戰場上)?沒有【?光紋】?從者", segment):
        return "threshold", 0, "my_light_rune", "=="
    if re.search(r"敵方(?:場上|戰場上)?沒有【?光紋】?從者", segment):
        return "threshold", 0, "opp_light_rune", "=="
    # 線E25：威壓條件比照守護/光紋（原 unsupported，
    # 計數門檻更遺失條件無條件執行）；metric 計數。
    if m := re.search(r"敵方(?:的)?(?:場上|戰場上)?(?:有)?(\d+)個以上的?(?:具有)?【?威壓】?(?:的)?從者"
                      r"|敵方(?:的)?【?威壓】?從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "opp_intimidate", ">="
    if m := re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?(?:有)?(\d+)個以上的?(?:具有)?【?威壓】?(?:的)?從者"
                      r"|(?:自己的|自己|我方)(?:的)?【?威壓】?從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_intimidate", ">="
    if re.search(r"敵方(?:的)?(?:場上|戰場上)?有(?:具有)?【?威壓】?(?:的)?從者", segment):
        return "threshold", 1, "opp_intimidate", ">="
    if re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?有(?:具有)?【?威壓】?(?:的)?從者", segment):
        return "threshold", 1, "my_intimidate", ">="
    if re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?沒有【?威壓】?從者", segment):
        return "threshold", 0, "my_intimidate", "=="
    if re.search(r"敵方(?:的)?(?:場上|戰場上)?沒有【?威壓】?從者", segment):
        return "threshold", 0, "opp_intimidate", "=="
    # 線E26：潛行條件比照守護/光紋/威壓（原 unsupported，
    # 計數門檻更遺失條件無條件執行）；潛伏為同義別名，
    # metric my/opp_ambush 計數。
    if m := re.search(r"敵方(?:的)?(?:場上|戰場上)?(?:有)?(\d+)個以上的?(?:具有)?【?(?:潛行|潛伏)】?(?:的)?從者"
                      r"|敵方(?:的)?【?(?:潛行|潛伏)】?從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "opp_ambush", ">="
    if m := re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?(?:有)?(\d+)個以上的?(?:具有)?【?(?:潛行|潛伏)】?(?:的)?從者"
                      r"|(?:自己的|自己|我方)(?:的)?【?(?:潛行|潛伏)】?從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_ambush", ">="
    if re.search(r"敵方(?:的)?(?:場上|戰場上)?有(?:具有)?【?(?:潛行|潛伏)】?(?:的)?從者", segment):
        return "threshold", 1, "opp_ambush", ">="
    if re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?有(?:具有)?【?(?:潛行|潛伏)】?(?:的)?從者", segment):
        return "threshold", 1, "my_ambush", ">="
    if re.search(r"(?:自己的|自己|我方)(?:的)?(?:場上|戰場上)?沒有【?(?:潛行|潛伏)】?從者", segment):
        return "threshold", 0, "my_ambush", "=="
    if re.search(r"敵方(?:的)?(?:場上|戰場上)?沒有【?(?:潛行|潛伏)】?從者", segment):
        return "threshold", 0, "opp_ambush", "=="
    # 線E28：必殺/吸血條件比照守護/潛行（原 unsupported，
    # 計數門檻條件遺失）；metric my/opp_bane、my/opp_drain
    # 線E32：疾馳/突進條件同例（E29 未合併重做；原
    # unsupported、計數門檻遺失條件無條件執行）
    for _kw_zh, _kw_en in (("必殺", "bane"), ("吸血", "drain"),
                           ("疾馳", "storm"), ("突進", "rush")):
        for _side_pat, _metric in ((r"敵方(?:的)?", "opp_" + _kw_en),
                                   (r"(?:自己的|自己|我方)(?:的)?",
                                    "my_" + _kw_en)):
            _w = r"(?:具有)?【?" + _kw_zh + r"】?(?:的)?從者"
            if m := re.search(_side_pat + r"(?:場上|戰場上)?(?:有)?(?:至少)?(\d+)個以上(?:的)?" + _w
                              + r"|" + _side_pat + _w + r"(?:數量)?(?:為|有)?(\d+)個?以上"
                              + r"|" + _side_pat + r"(?:場上|戰場上)?有至少(\d+)個" + _w, segment):
                return "threshold", int(next(g for g in m.groups() if g)), _metric, ">="
            if m := re.search(_side_pat + r"(?:場上|戰場上)?(?:有)?(\d+)個以下(?:的)?" + _w
                              + r"|" + _side_pat + _w + r"(?:數量)?(?:為|有)?(\d+)個?以下", segment):
                return "threshold", int(m.group(1) or m.group(2)), _metric, "<="
            if m := re.search(_side_pat + _w + r"(?:數量)?未滿(\d+)個?", segment):
                return "threshold", int(m.group(1)) - 1, _metric, "<="
            if m := re.search(_side_pat + _w + r"(?:數量)?(?:恰好為?|為)(\d+)個?", segment):
                return "threshold", int(m.group(1)), _metric, "=="
            if re.search(_side_pat + r"(?:場上|戰場上)?有" + _w, segment):
                return "threshold", 1, _metric, ">="
            if re.search(_side_pat + r"(?:場上|戰場上)?沒有" + _w, segment):
                return "threshold", 0, _metric, "=="
            # 線E31：主語具有/存在變體原 unsupported 且關鍵字
            # 洩漏為自身常駐（若自己的從者具有【必殺】）
            if re.search(_side_pat + r"從者(?:具有|擁有)【?" + _kw_zh
                         + r"】?", segment) or re.search(
                    _side_pat + r"(?:場上|戰場上)?存在" + _w, segment):
                return "threshold", 1, _metric, ">="
    if m := re.search(r"敵方手牌(?:為|有)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "opp_hand", ">="
    if m := re.search(r"(?<!敵方)手牌(?:為|有)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "my_hand", ">="
    if m := re.search(r"(?<!敵方)手牌(?:為|有)?(\d+)張以下", segment):
        return "threshold", int(m.group(1)), "my_hand", "<="
    # Step72：無「若」的門檻句式（敵方從者為3個以上時…）
    if m := re.search(r"敵方從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1)), "opp_board", ">="
    if m := re.search(r"(?:自己的|自己)從者(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1)), "my_board", ">="
    if m := re.search(r"敵方墓地(?:有|為)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "opp_graveyard", ">="
    # Step74：「以下」metric 補齊（無「若」字也要守衛，
    # 原條件遺失無條件執行）；敵方片語先於我方裸片語。
    if m := re.search(r"敵方手牌(?:為|有)?(\d+)張以下", segment):
        return "threshold", int(m.group(1)), "opp_hand", "<="
    if m := re.search(r"敵方(?:場上|戰場上)?從者(?:為|有)?(\d+)個以下"
                      r"|敵方場上有(\d+)個以下的從者", segment):
        return "threshold", int(m.group(1) or m.group(2)), \
            "opp_board", "<="
    if m := re.search(r"(?:自己(?:的)?(?:場上|戰場上)?從者|自己的從者)"
                      r"(?:為|有)?(\d+)個以下"
                      r"|自己(?:的)?場上有(\d+)個以下的(?:自己的)?從者",
                      segment):
        return "threshold", int(m.group(1) or m.group(2)), \
            "my_board", "<="
    if m := re.search(r"(?:自己的|自己)從者(?:為|有)?(\d+)個以上"
                      r"|自己(?:的)?場上從者(?:為|有)?(\d+)個以上",
                      segment):
        return "threshold", int(m.group(1) or m.group(2)), \
            "my_board", ">="
    if m := re.search(r"敵方墓地(?:卡片)?(?:為|有)?(\d+)張以下",
                      segment):
        return "threshold", int(m.group(1)), "opp_graveyard", "<="
    if m := re.search(r"(?:自己的|自己)?(?<!敵方)墓地(?:卡片)?"
                      r"(?:為|有)?(\d+)張以下", segment):
        return "threshold", int(m.group(1)), "my_graveyard", "<="
    if m := re.search(r"敵方(?:的)?(?:主戰者)?生命值(?:為)?(\d+)(?:時|，|,)",
                      segment):
        return "threshold", int(m.group(1)), "opp_hp", "=="
    if m := re.search(r"(?:自己的)?(?:主戰者)?生命值(?:為)?(\d+)(?:時|，|,)",
                      segment):
        return "threshold", int(m.group(1)), "my_hp", "=="
    if m := re.search(r"墓地有(\d+)張以上|墓地(\d+)張以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "my_graveyard", ">="
    # 線C18：土之印條件敵我/以下/沒有（原敵方誤讀自己、
    # 以下/沒有 unsupported、自己數量句式遺失）
    if m := re.search(r"敵方(?:的)?土之印(?:數量)?(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1)), "opp_earth_sigils", ">="
    if m := re.search(r"敵方(?:的)?土之印(?:數量)?(?:為|有)?(\d+)個以下", segment):
        return "threshold", int(m.group(1)), "opp_earth_sigils", "<="
    if re.search(r"敵方(?:場上|戰場上)?有土之印", segment):
        return "threshold", 1, "opp_earth_sigils", ">="
    if re.search(r"敵方(?:場上|戰場上)?沒有土之印", segment):
        return "threshold", 0, "opp_earth_sigils", "=="
    if m := re.search(r"(?:自己的|自己)?土之印(?:數量)?(?:為|有)?(\d+)個以上", segment):
        return "threshold", int(m.group(1)), "earth_sigils", ">="
    if m := re.search(r"(?:自己的|自己)?土之印(?:數量)?(?:為|有)?(\d+)個以下", segment):
        return "threshold", int(m.group(1)), "earth_sigils", "<="
    if re.search(r"(?:自己的|自己)?(?:場上|戰場上)?沒有土之印", segment):
        return "threshold", 0, "earth_sigils", "=="
    if re.search(r"(?<!敵方)(?:自己的|自己)?(?:場上|戰場上)?有土之印", segment):
        return "threshold", 1, "earth_sigils", ">="
    if m := re.search(r"PP最大值(?:為)?(\d+)以上", segment):
        return "threshold", int(m.group(1)), "max_pp", ">="
    # Step70 條件變體
    # 線A27：「自己的其他從者2個以上」原只回 >=1 丟數量；
    # 以下/未滿/至少/恰好原遺失。計數句式先於有無判定。
    if m := re.search(r"(?:自己(?:的)?(?:戰場上|場上)?|自己的)其他從者"
                      r"(?:為|有)?(\d+)(?:個|張)?以上", segment):
        return "threshold", int(m.group(1)), "my_other_board", ">="
    if m := re.search(r"(?:自己(?:的)?(?:戰場上|場上)?|自己的)其他從者"
                      r"(?:為|有)?(\d+)(?:個|張)?以下", segment):
        return "threshold", int(m.group(1)), "my_other_board", "<="
    if m := re.search(r"(?:自己(?:的)?(?:戰場上|場上)?|自己的)其他從者"
                      r"未滿(\d+)(?:個|張)?", segment):
        return "threshold", int(m.group(1)) - 1, "my_other_board", "<="
    if m := re.search(r"(?:自己(?:的)?(?:戰場上|場上)?|自己的)其他從者"
                      r"至少(?:為|有)?(\d+)(?:個|張)?", segment):
        return "threshold", int(m.group(1)), "my_other_board", ">="
    if m := re.search(r"(?:自己(?:的)?(?:戰場上|場上)?|自己的)其他從者"
                      r"恰好(?:為|有)?(\d+)(?:個|張)?", segment):
        return "threshold", int(m.group(1)), "my_other_board", "=="
    if re.search(r"(?:自己(?:的)?(?:戰場上|場上))有其他從者"
                 r"|自己的其他從者", segment) and \
            re.search(r"若|如果", segment):
        return "threshold", 1, "my_other_board", ">="
    if re.search(r"(?:自己(?:的)?(?:戰場上|場上))有護符", segment) or \
            re.search(r"(?<!敵方)(?:戰場上|場上)有護符", segment):
        return "threshold", 1, "my_amulet_count", ">="
    if re.search(r"敵方(?:戰場上|場上)有護符", segment):
        return "threshold", 1, "opp_amulet_count", ">="
    if re.search(r"敵方(?:戰場上|場上)有從者", segment):
        return "threshold", 1, "opp_board", ">="
    if re.search(r"(?:自己(?:的)?(?:戰場上|場上))有從者", segment):
        return "threshold", 1, "my_board", ">="
    if m := re.search(r"(?:自己的)?墓地(?:卡片)?(?:為|有)?(\d+)張以上",
                      segment):
        return "threshold", int(m.group(1)), "my_graveyard", ">="
    # 線A27：敵方手牌類型原誤讀自己手牌；護符/中立原遺失
    if re.search(r"敵方手牌中有法術", segment):
        return "threshold", 1, "opp_hand_spell", ">="
    if re.search(r"敵方手牌中有從者", segment):
        return "threshold", 1, "opp_hand_follower", ">="
    if re.search(r"敵方手牌中有護符", segment):
        return "threshold", 1, "opp_hand_amulet_count", ">="
    if re.search(r"敵方手牌中沒有法術", segment):
        return "threshold", 0, "opp_hand_spell", "=="
    if re.search(r"敵方手牌中沒有從者", segment):
        return "threshold", 0, "opp_hand_follower", "=="
    if re.search(r"敵方手牌中沒有護符", segment):
        return "threshold", 0, "opp_hand_amulet_count", "=="
    if re.search(r"(?<!敵方)手牌中有法術", segment):
        return "threshold", 1, "my_hand_spell", ">="
    if re.search(r"(?<!敵方)手牌中有從者", segment):
        return "threshold", 1, "my_hand_follower", ">="
    if re.search(r"(?<!敵方)手牌中有護符", segment):
        return "threshold", 1, "my_hand_amulet_count", ">="
    if re.search(r"(?<!敵方)手牌中沒有護符", segment):
        return "threshold", 0, "my_hand_amulet_count", "=="
    if re.search(r"(?<!敵方)手牌中有中立", segment):
        return "threshold", 1, "my_hand_neutral_count", ">="
    if re.search(r"(?<!敵方)手牌中沒有中立", segment):
        return "threshold", 0, "my_hand_neutral_count", "=="
    if m := re.search(r"敵方(?:的)?牌(?:組|堆)(?:為|有|剩餘)?(\d+)張以下",
                      segment):
        return "threshold", int(m.group(1)), "opp_deck", "<="
    if m := re.search(r"(?:自己的)?牌(?:組|堆)(?:為|有|剩餘)?(\d+)張以下",
                      segment):
        return "threshold", int(m.group(1)), "my_deck", "<="
    if re.search(r"敵方場上有【?守護】?從者|敵方有守護從者", segment):
        return "threshold", 1, "opp_ward", ">="
    if re.search(r"此從者已進化|這張卡片已進化|自身已進化", segment):
        return "threshold", 1, "self_evolved", ">="
    if re.search(r"此從者未進化|自身未進化", segment):
        return "threshold", 0, "self_evolved", "=="
    # 線A17：否定/至少/未滿/恰好句式（原 none 被守衛抑制，
    # 未覺醒更反轉；皆明確語意不臆測）
    if re.search(r"(?:此從者|這張卡片?|自身)(?:未|尚未|沒有)超進化(?!點)",
                 segment):
        return "threshold", 0, "self_super_evolved", "=="
    if re.search(r"敵方(?:場上|戰場上)?沒有【?守護】?從者", segment):
        return "threshold", 0, "opp_ward", "=="
    if re.search(r"敵方(?:場上|戰場上)沒有護符", segment):
        return "threshold", 0, "opp_amulet_count", "=="
    if re.search(r"(?:自己(?:的)?(?:場上|戰場上)|(?<!敵方)場上)沒有護符",
                 segment):
        return "threshold", 0, "my_amulet_count", "=="
    if re.search(r"(?<!敵方)手牌中沒有法術", segment):
        return "threshold", 0, "my_hand_spell", "=="
    if re.search(r"(?<!敵方)手牌中沒有從者", segment):
        return "threshold", 0, "my_hand_follower", "=="
    if m := re.search(r"敵方手牌至少(?:有)?(\d+)張", segment):
        return "threshold", int(m.group(1)), "opp_hand", ">="
    if m := re.search(r"(?<!敵方)手牌至少(?:有)?(\d+)張", segment):
        return "threshold", int(m.group(1)), "my_hand", ">="
    if m := re.search(r"敵方(?:的)?生命值未滿(\d+)", segment):
        return "threshold", int(m.group(1)) - 1, "opp_hp", "<="
    if m := re.search(r"(?:自己的)?生命值未滿(\d+)", segment):
        return "threshold", int(m.group(1)) - 1, "my_hp", "<="
    if m := re.search(r"(?:自己的|自己)?(?<!敵方)墓地未滿(\d+)張",
                      segment):
        return "threshold", int(m.group(1)) - 1, "my_graveyard", "<="
    if m := re.search(r"PP最大值未滿(\d+)", segment):
        return "threshold", int(m.group(1)) - 1, "max_pp", "<="
    if m := re.search(r"(?:自己的|自己)從者恰好(?:為|有)?(\d+)個",
                      segment):
        return "threshold", int(m.group(1)), "my_board", "=="
    if m := re.search(r"敵方從者恰好(?:為|有)?(\d+)個", segment):
        return "threshold", int(m.group(1)), "opp_board", "=="
    # --- 線C27 條件五輪（皆探測重現，原 none 被守衛抑制，
    # 敵方目前PP更誤讀自己 cur_pp）---
    if m := re.search(r"敵方目前PP(?:為)?(\d+)以上", segment):
        return "threshold", int(m.group(1)), "opp_cur_pp", ">="
    if m := re.search(r"敵方目前PP(?:為)?(\d+)以下", segment):
        return "threshold", int(m.group(1)), "opp_cur_pp", "<="
    if m := re.search(r"敵方目前PP恰好(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "opp_cur_pp", "=="
    if m := re.search(r"(?:自己的|自己)?PP最大值(?:為)?(\d+)以下",
                      segment):
        return "threshold", int(m.group(1)), "max_pp", "<="
    if m := re.search(r"(?:回合數|目前回合)(?:為)?(\d+)(?:時|，|,)",
                      segment):
        return "threshold", int(m.group(1)), "turn", "=="
    if m := re.search(r"目前回合(?:為)?(\d+)以上", segment):
        return "threshold", int(m.group(1)), "turn", ">="
    if m := re.search(r"目前回合(?:為)?(\d+)以下", segment):
        return "threshold", int(m.group(1)), "turn", "<="
    if re.search(r"敵方(?:場上|戰場上)沒有卡片", segment):
        return "threshold", 0, "opp_board_slots", "=="
    if re.search(r"(?:自己(?:的)?(?:場上|戰場上)|(?<!敵方)場上)"
                 r"沒有卡片", segment):
        return "threshold", 0, "my_board_slots", "=="
    if m := re.search(r"敵方(?:的)?牌(?:組|堆)(?:為|剩餘)?(\d+)張"
                      r"(?:時|，|,)", segment):
        return "threshold", int(m.group(1)), "opp_deck", "=="
    if m := re.search(r"(?:自己的)?(?<!敵方)牌(?:組|堆)"
                      r"(?:為|剩餘)?(\d+)張(?:時|，|,)", segment):
        return "threshold", int(m.group(1)), "my_deck", "=="
    # 手牌類型計數（metric 本為計數，原僅有無判定）
    for _side, _pre in ((r"敵方", "opp"), (r"(?<!敵方)", "my")):
        for _kind, _suf in (("法術", "hand_spell"),
                            ("從者", "hand_follower"),
                            ("護符", "hand_amulet_count")):
            if m := re.search(_side + r"手牌中有(\d+)張以上(?:的)?"
                              + _kind, segment):
                return ("threshold", int(m.group(1)),
                        f"{_pre}_{_suf}", ">=")
            if m := re.search(_side + r"手牌中有(\d+)張以下(?:的)?"
                              + _kind, segment):
                return ("threshold", int(m.group(1)),
                        f"{_pre}_{_suf}", "<=")
    if m := re.search(r"(?<!敵方)手牌中有(\d+)張以上中立", segment):
        return "threshold", int(m.group(1)), \
            "my_hand_neutral_count", ">="
    if re.search(r"(?:此從者|這張卡片?|自身)(?:尚未|沒有)進化",
                 segment):
        return "threshold", 0, "self_evolved", "=="
    # 證據/連携/協作計數（證據_N/連携_N 標頭已於前段處理，
    # 此處為「證據為N以上」等非標頭句式）
    if m := re.search(r"本回合(?:連携|協作)(?:數)?(?:為|有)?(\d+)"
                      r"(?:以上|時)", segment):
        return "threshold", int(m.group(1)), "rally_this_turn", ">="
    if m := re.search(r"(?:連携|協作)(?:數)?(?:為|有)?(\d+)以上",
                      segment):
        return "threshold", int(m.group(1)), "rally_count", ">="
    if m := re.search(r"(?:連携|協作)(?:數)?(?:為|有)?(\d+)以下",
                      segment):
        return "threshold", int(m.group(1)), "rally_count", "<="
    if m := re.search(r"證據(?:為|有)?(\d+)以上", segment):
        return "threshold", int(m.group(1)), "evidence_count", ">="
    if m := re.search(r"證據(?:為|有)?(\d+)以下", segment):
        return "threshold", int(m.group(1)), "evidence_count", "<="
    if m := re.search(r"證據未滿(\d+)", segment):
        return "threshold", int(m.group(1)) - 1, \
            "evidence_count", "<="
    if m := re.search(r"證據至少(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "evidence_count", ">="
    if m := re.search(r"證據恰好(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "evidence_count", "=="
    # 影子以下/紋章未滿・至少・恰好（以上/以下既有）
    if m := re.search(r"敵方影子(?:為|有)?(\d+)(?:個)?以下", segment):
        return "threshold", int(m.group(1)), "opp_graveyard", "<="
    if m := re.search(r"(?:自己的)?(?<!敵方)影子(?:為|有)?(\d+)"
                      r"(?:個)?以下", segment):
        return "threshold", int(m.group(1)), "my_graveyard", "<="
    for _side_pat, _metric in ((r"敵方(?:的)?", "opp_emblem_count"),
                               (r"(?:自己的)?(?<!敵方)",
                                "my_emblem_count")):
        if m := re.search(_side_pat + r"紋章未滿(\d+)個?", segment):
            return "threshold", int(m.group(1)) - 1, _metric, "<="
        if m := re.search(_side_pat + r"紋章至少(?:為|有)?(\d+)個?",
                          segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_side_pat + r"紋章恰好(?:為|有)?(\d+)個?",
                          segment):
            return "threshold", int(m.group(1)), _metric, "=="
    # --- 線C30 條件六輪（皆探測重現，原 none 被守衛抑制）---
    # 本回合抽牌張數（drawn_this_turn metric 既有）
    if m := re.search(r"本回合(?:已)?抽(?:牌|取)?(\d+)張以上",
                      segment):
        return "threshold", int(m.group(1)), "drawn_this_turn", ">="
    if m := re.search(r"本回合(?:已)?抽(?:牌|取)?(\d+)張以下",
                      segment):
        return "threshold", int(m.group(1)), "drawn_this_turn", "<="
    # 至少有N個敵方/自己的從者（數量在陣營前）
    if m := re.search(r"至少有(\d+)個敵方從者", segment):
        return "threshold", int(m.group(1)), "opp_board", ">="
    if m := re.search(r"至少有(\d+)個(?:自己的|自己)從者", segment):
        return "threshold", int(m.group(1)), "my_board", ">="
    # 存在語序變體（沒有敵方從者/場上有自己的從者等）
    if re.search(r"(?:場上|戰場上)?沒有敵方從者|敵方沒有從者",
                 segment):
        return "threshold", 0, "opp_board", "=="
    if re.search(r"(?:場上|戰場上)沒有自己的從者|自己沒有從者",
                 segment):
        return "threshold", 0, "my_board", "=="
    if re.search(r"(?:場上|戰場上)有敵方從者", segment):
        return "threshold", 1, "opp_board", ">="
    if re.search(r"(?:場上|戰場上)有自己的從者", segment):
        return "threshold", 1, "my_board", ">="
    if re.search(r"敵方沒有護符", segment):
        return "threshold", 0, "opp_amulet_count", "=="
    if re.search(r"(?:自己|自己的)沒有護符", segment):
        return "threshold", 0, "my_amulet_count", "=="
    # 為空/已滿（手牌上限9、場上5格皆定版規則）
    for _pat, _metric, _val, _op in (
            (r"敵方(?:的)?墓地為空", "opp_graveyard", 0, "=="),
            (r"(?:自己的|自己)?(?<!敵方)墓地為空",
             "my_graveyard", 0, "=="),
            (r"敵方(?:的)?牌(?:組|堆)為空", "opp_deck", 0, "=="),
            (r"(?:自己的|自己)?(?<!敵方)牌(?:組|堆)為空",
             "my_deck", 0, "=="),
            (r"敵方手牌為空", "opp_hand", 0, "=="),
            (r"(?<!敵方)手牌為空", "my_hand", 0, "=="),
            (r"敵方手牌已滿", "opp_hand", 9, ">="),
            (r"(?<!敵方)手牌已滿", "my_hand", 9, ">="),
            (r"敵方(?:場上|戰場上)已滿", "opp_board_slots", 5, ">="),
            (r"(?:自己(?:的)?(?:場上|戰場上)|(?<!敵方)場上)已滿",
             "my_board_slots", 5, ">=")):
        if re.search(_pat, segment):
            return "threshold", _val, _metric, _op
    # 沒有進化點/超進化點、目前PP為0
    if re.search(r"敵方沒有超進化點", segment):
        return "threshold", 0, "opp_sep", "=="
    if re.search(r"(?:自己|自己的)?(?<!敵方)沒有超進化點", segment):
        return "threshold", 0, "my_sep", "=="
    if re.search(r"敵方沒有進化點", segment):
        return "threshold", 0, "opp_ep", "=="
    if re.search(r"(?:自己|自己的)?(?<!敵方)沒有進化點", segment):
        return "threshold", 0, "my_ep", "=="
    if re.search(r"敵方目前PP為0(?:點)?(?:時|，|,)", segment):
        return "threshold", 0, "opp_cur_pp", "=="
    if re.search(r"(?<!敵方)目前PP為0(?:點)?(?:時|，|,)", segment):
        return "threshold", 0, "cur_pp", "=="
    # 裸等值「為N時/，」（護符/墓地/土之印/紋章/影子/
    # 證據/連携/信仰值/連擊；牌組/手牌/從者/生命既有）
    for _pat, _metric, _unit in (
            (r"敵方護符", "opp_amulet_count", "個"),
            (r"(?:自己的|自己)護符", "my_amulet_count", "個"),
            (r"敵方墓地(?:卡片)?", "opp_graveyard", "張"),
            (r"(?:自己的|自己)?(?<!敵方)墓地(?:卡片)?",
             "my_graveyard", "張"),
            (r"敵方(?:的)?土之印", "opp_earth_sigils", "個"),
            (r"(?:自己的|自己)?(?<!敵方)土之印",
             "earth_sigils", "個"),
            (r"敵方(?:的)?紋章", "opp_emblem_count", "個"),
            (r"(?:自己的|自己)?(?<!敵方)紋章",
             "my_emblem_count", "個"),
            (r"敵方影子", "opp_graveyard", "個"),
            (r"(?:自己的)?(?<!敵方)影子", "my_graveyard", "個"),
            (r"證據", "evidence_count", ""),
            (r"(?:連携|協作)(?:數)?", "rally_count", ""),
            # 線C36：敵方信仰/連擊等值先行，防誤讀自己
            (r"敵方信仰值", "opp_faith_count", ""),
            (r"(?<!敵方)信仰值", "faith_count", ""),
            (r"敵方連擊(?:數)?", "opp_combo_count", ""),
            (r"(?<!敵方)連擊(?:數)?", "combo_count", "")):
        if m := re.search(_pat + r"為(\d+)" + _unit
                          + r"(?:時|，|,)", segment):
            return "threshold", int(m.group(1)), _metric, "=="
    # 通用比較詞：超過/大於/高於 (>N)、小於/低於 (<N)、
    # 不超過/至多/不高於 (<=N)、不少於/不低於/至少 (>=N)、
    # 恰好/正好 (==N)、達到/達 (>=N)、或以上/或以下。
    # 線C30 擴 metric：牌組/紋章/土之印/回合/PP/進化點
    # （敵方/超進化片語先行，防子字串誤讀自己/進化點）。
    for _pat, _metric, _unit in (
            (r"敵方(?:的)?生命值", "opp_hp", ""),
            (r"(?:自己的)?(?<!敵方)生命值", "my_hp", ""),
            (r"敵方手牌", "opp_hand", "張"),
            (r"(?<!敵方)手牌", "my_hand", "張"),
            (r"敵方從者", "opp_board", "個"),
            (r"(?:自己的|自己)從者", "my_board", "個"),
            (r"敵方墓地(?:卡片)?", "opp_graveyard", "張"),
            (r"(?:自己的|自己)?(?<!敵方)墓地(?:卡片)?",
             "my_graveyard", "張"),
            (r"敵方護符", "opp_amulet_count", "個"),
            (r"(?:自己的|自己)護符", "my_amulet_count", "個"),
            (r"敵方影子", "opp_graveyard", "個"),
            (r"(?:自己的)?(?<!敵方)影子", "my_graveyard", "個"),
            # 線C36：敵方信仰/連擊比較先行，防誤讀自己
            (r"敵方信仰值", "opp_faith_count", ""),
            (r"(?<!敵方)信仰值", "faith_count", ""),
            (r"敵方連擊(?:數)?", "opp_combo_count", ""),
            (r"(?<!敵方)連擊(?:數)?", "combo_count", ""),
            (r"(?:連携|協作)(?:數)?", "rally_count", ""),
            (r"證據", "evidence_count", ""),
            (r"敵方(?:的)?牌(?:組|堆)", "opp_deck", "張"),
            (r"(?:自己的|自己)?(?<!敵方)牌(?:組|堆)",
             "my_deck", "張"),
            (r"敵方(?:的)?紋章", "opp_emblem_count", "個"),
            (r"(?:自己的|自己)?(?<!敵方)紋章",
             "my_emblem_count", "個"),
            (r"敵方(?:的)?土之印", "opp_earth_sigils", "個"),
            (r"(?:自己的|自己)?(?<!敵方)土之印",
             "earth_sigils", "個"),
            (r"敵方(?:的)?PP最大值", "opp_max_pp", "(?:點)?"),
            (r"(?<!敵方)PP最大值", "max_pp", "(?:點)?"),
            (r"敵方目前PP", "opp_cur_pp", "(?:點)?"),
            (r"(?<!敵方)目前PP", "cur_pp", "(?:點)?"),
            (r"敵方(?:的)?超進化點", "opp_sep", "(?:點)?"),
            (r"(?:自己的|自己)?(?<!敵方)超進化點",
             "my_sep", "(?:點)?"),
            (r"敵方(?:的)?進化點", "opp_ep", "(?:點)?"),
            (r"(?:自己的|自己)?(?<!敵方)(?<!超)進化點",
             "my_ep", "(?:點)?"),
            (r"(?:回合數|目前回合|回合)", "turn", "")):
        if m := re.search(_pat + r"(?:超過|大於|高於)(\d+)"
                          + _unit, segment):
            return "threshold", int(m.group(1)), _metric, ">"
        if m := re.search(_pat + r"(?:小於|低於)(\d+)" + _unit,
                          segment):
            return "threshold", int(m.group(1)), _metric, "<"
        if m := re.search(_pat + r"(?:不超過|至多|不高於)"
                          r"(?:為|有)?(\d+)" + _unit, segment):
            return "threshold", int(m.group(1)), _metric, "<="
        if m := re.search(_pat + r"(?:不少於|不低於)"
                          r"(?:為|有)?(\d+)" + _unit, segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_pat + r"至少(?:為|有)?(\d+)" + _unit,
                          segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_pat + r"(?:恰好|正好)(?:為|有)?(\d+)"
                          + _unit, segment):
            return "threshold", int(m.group(1)), _metric, "=="
        if m := re.search(_pat + r"達到?(\d+)" + _unit, segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_pat + r"(?:為|有)?(\d+)" + _unit
                          + r"或以上", segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_pat + r"(?:為|有)?(\d+)" + _unit
                          + r"或以下", segment):
            return "threshold", int(m.group(1)), _metric, "<="
    # --- 線A27 條件三輪：比較/護符計數/未滿至少恰好/牌組/回合/PP ---
    # 原皆 none 被未知條件守衛抑制（needs_llm）；語意明確且
    # metric 既有或本線補 sim，不臆測（第N回合以後含否不明不編）。
    # 線C30：領先量原遺失（比敵方高5點以上只回 >0）；
    # 高出N/高N（無以上）含意不明，plain 版以 (?!\d|出\d) 擋下
    # 回 none 標 needs_llm，不臆測。敵方的/自己的「的」變體補齊。
    for _subj, _metric, _unit in (
            ("生命值", "hp_lead", "點"), ("手牌", "hand_lead", "張"),
            ("從者", "board_lead", "個")):
        if m := re.search(r"(?:自己的)?" + _subj + r"比敵方(?:的)?"
                          r"(?:高|多)(\d+)" + _unit + r"以上"
                          r"|敵方(?:的)?" + _subj + r"比自己(?:的)?"
                          r"(?:低|少)(\d+)" + _unit + r"以上",
                          segment):
            return ("threshold",
                    int(m.group(1) or m.group(2)), _metric, ">=")
        if m := re.search(r"(?:自己的)?" + _subj + r"比敵方(?:的)?"
                          r"(?:低|少)(\d+)" + _unit + r"以上"
                          r"|敵方(?:的)?" + _subj + r"比自己(?:的)?"
                          r"(?:高|多)(\d+)" + _unit + r"以上",
                          segment):
            return ("threshold",
                    -int(m.group(1) or m.group(2)), _metric, "<=")
    if re.search(r"(?:自己的)?生命值比敵方(?:的)?(?:生命值)?(?:高|多)(?!\d|出\d)"
                 r"|敵方(?:的)?生命值比自己(?:的)?(?:生命值)?(?:低|少)(?!\d|出\d)",
                 segment):
        return "threshold", 0, "hp_lead", ">"
    if re.search(r"(?:自己的)?生命值比敵方(?:的)?(?:生命值)?(?:低|少)(?!\d|出\d)"
                 r"|敵方(?:的)?生命值比自己(?:的)?(?:生命值)?(?:高|多)(?!\d|出\d)",
                 segment):
        return "threshold", 0, "hp_lead", "<"
    if re.search(r"(?:自己的)?生命值(?:與|和)敵方(?:相同|相等|一樣)", segment):
        return "threshold", 0, "hp_lead", "=="
    if re.search(r"(?:自己的)?手牌比敵方(?:的)?(?:手牌)?多(?!\d|出\d)"
                 r"|敵方(?:的)?手牌比自己(?:的)?(?:手牌)?少(?!\d|出\d)",
                 segment):
        return "threshold", 0, "hand_lead", ">"
    if re.search(r"(?:自己的)?手牌比敵方(?:的)?(?:手牌)?少(?!\d|出\d)"
                 r"|敵方(?:的)?手牌比自己(?:的)?(?:手牌)?多(?!\d|出\d)",
                 segment):
        return "threshold", 0, "hand_lead", "<"
    if re.search(r"(?:自己的)?從者比敵方(?:的)?(?:從者)?多(?!\d|出\d)"
                 r"|敵方(?:的)?從者比自己(?:的)?(?:從者)?少(?!\d|出\d)",
                 segment):
        return "threshold", 0, "board_lead", ">"
    if re.search(r"(?:自己的)?從者比敵方(?:的)?(?:從者)?少(?!\d|出\d)"
                 r"|敵方(?:的)?從者比自己(?:的)?(?:從者)?多(?!\d|出\d)",
                 segment):
        return "threshold", 0, "board_lead", "<"
    # 護符計數（場上有N個以上護符/護符為N個以上/未滿/至少/恰好）
    for _side_pat, _metric in ((r"敵方", "opp_amulet_count"),
                               (r"(?:自己(?:的)?|我方)?", "my_amulet_count")):
        if m := re.search(_side_pat + r"(?:場上|戰場上)?(?:有)?(\d+)個以上(?:的)?護符"
                          r"|" + _side_pat + r"護符(?:數量)?(?:為|有)?(\d+)個以上", segment):
            return "threshold", int(m.group(1) or m.group(2)), _metric, ">="
        if m := re.search(_side_pat + r"(?:場上|戰場上)?(?:有)?(\d+)個以下(?:的)?護符"
                          r"|" + _side_pat + r"護符(?:數量)?(?:為|有)?(\d+)個以下", segment):
            return "threshold", int(m.group(1) or m.group(2)), _metric, "<="
        if m := re.search(_side_pat + r"護符(?:數量)?未滿(\d+)個", segment):
            return "threshold", int(m.group(1)) - 1, _metric, "<="
        if m := re.search(_side_pat + r"護符(?:數量)?至少(?:為|有)?(\d+)個", segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_side_pat + r"護符(?:數量)?恰好(?:為|有)?(\d+)個", segment):
            return "threshold", int(m.group(1)), _metric, "=="
    if re.search(r"(?:自己(?:的)?(?:場上|戰場上)|(?<!敵方)場上)有其他護符", segment):
        return "threshold", 1, "my_other_amulet_count", ">="
    # 手牌/從者/墓地/生命/牌組 未滿・至少・恰好（敵方先於自己）
    for _pat, _metric, _unit in (
            (r"敵方手牌", "opp_hand", "張"), (r"(?<!敵方)手牌", "my_hand", "張"),
            (r"敵方從者", "opp_board", "個"),
            (r"(?:自己的|自己)從者", "my_board", "個"),
            (r"敵方墓地(?:卡片)?", "opp_graveyard", "張"),
            (r"(?:自己的|自己)?(?<!敵方)墓地(?:卡片)?", "my_graveyard", "張"),
            (r"敵方(?:的)?生命值", "opp_hp", ""),
            (r"(?:自己的)?(?<!敵方)生命值", "my_hp", ""),
            (r"敵方(?:的)?牌(?:組|堆)", "opp_deck", "張"),
            (r"(?:自己的)?(?<!敵方)牌(?:組|堆)", "my_deck", "張")):
        if m := re.search(_pat + r"未滿(\d+)" + _unit, segment):
            return "threshold", int(m.group(1)) - 1, _metric, "<="
        if m := re.search(_pat + r"至少(?:為|有)?(\d+)" + _unit, segment):
            return "threshold", int(m.group(1)), _metric, ">="
        if m := re.search(_pat + r"恰好(?:為|有)?(\d+)" + _unit, segment):
            return "threshold", int(m.group(1)), _metric, "=="
    if m := re.search(r"敵方(?:的)?牌(?:組|堆)(?:為|有|剩餘)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "opp_deck", ">="
    if m := re.search(r"(?:自己的)?(?<!敵方)牌(?:組|堆)(?:為|有|剩餘)?(\d+)張以上", segment):
        return "threshold", int(m.group(1)), "my_deck", ">="
    if re.search(r"敵方(?:的)?牌(?:組|堆)沒有卡片", segment):
        return "threshold", 0, "opp_deck", "=="
    if re.search(r"(?:自己的)?(?<!敵方)牌(?:組|堆)沒有卡片", segment):
        return "threshold", 0, "my_deck", "=="
    if m := re.search(r"回合數(?:為)?(\d+)以上", segment):
        return "threshold", int(m.group(1)), "turn", ">="
    if m := re.search(r"回合數(?:為)?(\d+)以下", segment):
        return "threshold", int(m.group(1)), "turn", "<="
    if m := re.search(r"回合數恰好(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "turn", "=="
    if m := re.search(r"PP最大值恰好(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "max_pp", "=="
    if m := re.search(r"目前PP(?:為)?(\d+)以上|PP剩餘(\d+)(?:點)?以上", segment):
        return "threshold", int(m.group(1) or m.group(2)), "cur_pp", ">="
    if m := re.search(r"目前PP(?:為)?(\d+)以下|PP剩餘(\d+)(?:點)?以下", segment):
        return "threshold", int(m.group(1) or m.group(2)), "cur_pp", "<="
    if m := re.search(r"目前PP恰好(?:為)?(\d+)", segment):
        return "threshold", int(m.group(1)), "cur_pp", "=="
    return "none", 0, "", ">="


def _split_segments(raw_text: str):
    """依觸發標記切段，回傳 [(trigger, segment_text)]。

    無標記的開頭段（法術/護符效果、常駐關鍵字）歸 fanfare；
    純關鍵字段不產生 branch（由呼叫端過濾無動作段）。
    """
    # Step70：【入場曲】等括號標記正規化，避免殘留【】段誤標
    raw_text = re.sub(r"【([^】]{1,16})】", r"\1", raw_text)
    # 線JP255：特徵從者進場監視（海月舞姬 海洋）/進化重發入場曲
    raw_text = re.sub(
        r"當自己的(海洋|妖精|死者|士兵|人偶|巨像|創造物|式神|財寶|獵境者|馬納歷亞|土之印|證據)‧?從者卡?進入戰場時",
        lambda m: "當自己的從者進入戰場時\x00TRAIT:" + m.group(1) + "\x00",
        raw_text)
    raw_text = re.sub(r"(^|[。；;\n])策動(?!\s*消費)(?=[^：:\d時後（(_])",
                      r"\1策動：", raw_text)  # 線JP255 裸策動
    raw_text = raw_text.replace("發動與入場曲相同的能力",
                                "\x00REPEATFANFARE\x00")
    # 線A29：「具有謝幕曲的從者」是檢索/目標限定、非謝幕曲
    # 觸發段——原被觸發標記切段，限定與類型全遺失。佔位保護，
    # _tutor_qualifier_kwargs 認 \x00LW\x00 為 last_words。
    raw_text = re.sub(r"((?:具有|擁有))謝幕曲(的)",
                      lambda m: m.group(1) + "\x00LW\x00" + m.group(2),
                      raw_text)
    # 線H31：「失去/移除…【謝幕曲】」原被謝幕曲標記切段，
    # 前段無動作、後段空，整段靜默遺失且 needs_llm=False。
    # 佔位保護，_extract_actions 還原後由 remove_keyword
    # 句式承載（keyword=last_words）。句界內才保護，
    # 「失去所有能力。謝幕曲…」的謝幕曲段不受影響。
    raw_text = re.sub(
        r"((?:失去|移除)[^。；;，,]{0,24}?)謝幕曲",
        lambda m: m.group(1) + "\x00LWKW\x00", raw_text)
    # 線C31：句首裸「魔力增幅時」（官方【魔力增幅時】標頭
    # 剝括號後形態）原無標記誤歸 fanfare 打出即發、複合段
    # 甚至併入入場曲；正規化為 token 標記映射
    # hand_spellboost。僅句首（開頭/句號後，可帶手牌中
    # 前綴），「擁有魔力增幅時的卡片」限定句不切段。
    # 句首裸「融合時」主體不明（被融合/進行融合未定版），
    # 正規化抑制，不誤歸 fanfare。
    raw_text = re.sub(
        r"(^|[。；;])\s*(?:手牌中\s*[：:，,、]?\s*)?魔力增幅時",
        lambda m: m.group(1) + "\x00SBTRIG\x00", raw_text)
    raw_text = re.sub(
        r"(^|[。；;])\s*(?:手牌中\s*[：:，,、]?\s*)?融合時",
        lambda m: m.group(1) + "\x00FUTRIG\x00", raw_text)
    # Step21 P1: 「若自己已超進化，則額外…」切成獨立段（條件只套額外效果）
    raw_text = re.sub(r"。(?=若自己已超進化)", "。入場曲 ", raw_text)
    # Step25B 策動費用句式正規化：策動_2：/策動（2費）：/策動2點PP：
    # /支付2點PP策動： → 策動：\x00ACTCOST2\x00，費用由呼叫端
    # 自段落取出填 branch.act_cost（無費用句式維持舊行為 act_cost=0）。
    # 線G19：官方句式【策動】消費N：/策動（消費N）/策動（0費，
    # 不可重複）/消費N策動/策動_N（可重複策動）原不認，整段落入
    # fanfare 入場免費觸發（覆寫卡消費N策動/策動（0費，不可
    # 重複）佐證）。括號內可重複資訊保留供 act_repeatable 判定，
    # 不可重複不保留（預設 False）。
    def _act_norm(m):
        inner = m.group(2) or ""
        rep = "（可重複策動）" if ("可重複" in inner
                                   and "不可重複" not in inner) else ""
        return "策動：\x00ACTCOST" + m.group(1) + "\x00" + rep
    raw_text = re.sub(r"(?:支付|消耗)(\d+)點PP(?:來)?策動\s*[：:]?",
                      lambda m: "策動：\x00ACTCOST" + m.group(1) + "\x00", raw_text)
    raw_text = re.sub(r"消費(\d+)(?:點PP)?策動\s*[：:]",
                      lambda m: "策動：\x00ACTCOST" + m.group(1) + "\x00", raw_text)
    raw_text = re.sub(r"策動[_\s]*(\d+)\s*[（(]([^）)]*)[）)]\s*[：:]",
                      _act_norm, raw_text)
    raw_text = re.sub(r"策動[_\s]*(\d+)\s*[：:]", lambda m: "策動：\x00ACTCOST" + m.group(1) + "\x00",
                      raw_text)
    raw_text = re.sub(
        r"策動[（(](?:消費|支付)?(\d+)(?:費|點PP)?"
        r"((?:[，,][^）)]*)?)[）)]\s*[：:]?", _act_norm, raw_text)
    raw_text = re.sub(r"策動\s*(?:消費|支付)(\d+)(?:點PP)?\s*[：:]",
                      lambda m: "策動：\x00ACTCOST" + m.group(1) + "\x00", raw_text)
    raw_text = re.sub(r"策動\s*(\d+)\s*(?:費|點PP)\s*[：:]",
                      lambda m: "策動：\x00ACTCOST" + m.group(1) + "\x00", raw_text)
    raw_text = re.sub(r"策動[（(](可重複策動|不可重複策動|不可重複)[）)]\s*[：:]",
                      lambda m: "策動：" + (
                          "（可重複策動）" if m.group(1) == "可重複策動"
                          else ""), raw_text)
    # Step72：條件句在句號後另起一句時切段，條件只套該句
    # （原「抽1。爆能強化_7：…」整段被 enhance 門檻污染，
    # 連擊/奧義/激奏等同理）。\x00SEG\x00 保持目前 trigger。
    raw_text = re.sub(r"。(?=(?:若|如果)[^。]{0,30}?(?:，|,))",
                      lambda m: "。\x00SEG\x00", raw_text)
    # 線G18：爆能段無冒號（。爆能強化_5抽2/，爆能強化_5時抽2）
    # 原整段被 enhance 門檻污染、基礎段亦被門檻擋下；標點後
    # 爆能強化_N（非「的」描述）切新段。
    # 線JS2b：句號後換行再爆能標頭（《世界》的提示）原不切段，
    # 基礎段被爆能門檻污染。標點與標頭間容許空白/換行。
    raw_text = re.sub(
        r"([。；;，,]\s*)(?=爆能強化[_\s]*\d+(?!的))",
        lambda m: m.group(1) + "\x00SEG\x00", raw_text)
    # 線JT255：官方句式「基礎段。\n【爆能強化_N】…」括號剝除後
    # 標點與條件間有換行，原 lookahead 失效使基礎段併入爆能
    # 分支（10621310 召喚3/10623110 破壞）；死靈術無冒號句式
    # 「抽2。【死靈術_4】回復2」同理（10651310）。消耗型條件
    # 前綴一律於句界/換行切段，條件只套其後段落。
    _COND_PREFIX = (r"(?:爆能強化|死靈術|土之秘術|連擊|證據|連携"
                    r"|融合|信仰|協作|激奏|結晶)[_\s]*\d+(?!的)")
    raw_text = re.sub(
        r"([。；;，,])\s*(?=" + _COND_PREFIX + r")",
        lambda m: m.group(1) + "\x00SEG\x00", raw_text)
    raw_text = re.sub(
        r"(\n)\s*(?=" + _COND_PREFIX + r")",
        lambda m: m.group(1) + "\x00SEG\x00", raw_text)
    raw_text = re.sub(
        r"([。；;])\s*(?=(?:激奏|結晶|爆能強化|連擊|土之秘術|死靈術|證據"
        r"|連携|融合|信仰|協作)[_\s]*\d+\s*[：:]"
        r"|(?:激奏|結晶|爆能強化)\s*[：:]"  # Step74 無數字替代形態
        r"|(?:解放奧義|奧義|覺醒)\s*[：:])",
        lambda m: m.group(1) + "\x00SEG\x00", raw_text)
    # 線B18：連擊條件句另起一句/子句（抽1。連擊3時再抽1／
    # 抽1，【連擊_3】再抽1）原整段歸 combo，前段無條件
    # 效果被誤加門檻。連擊_N 標頭與連擊N(以上)時/則切段；
    # 連擊+N 是動作不切（同段執行無礙）。
    raw_text = re.sub(
        r"([。；;，,])(?=(?:連擊_\d+|連擊\d+(?:以上)?(?:時|則)"
        r"|連擊(?:數)?(?:未滿|未達|不足)\d+(?:時|則)?"
        r"|連擊\d+(?:未滿|以下)(?:時|則)?))",
        lambda m: m.group(1) + "\x00SEG\x00", raw_text)
    pattern = "(" + "|".join(re.escape(m) for m, _ in _TRIGGER_MARKERS) + ")"
    parts = re.split(pattern, raw_text)
    marker_trigger = dict(_TRIGGER_MARKERS)
    segments, current, class_prefix = [], "fanfare", ""
    override_next = False
    # 線H30：雙觸發標頭【入場曲】【謝幕曲】/入場曲・謝幕曲
    # 原後標記覆寫前者，入場曲段靜默遺失且不標 needs_llm。
    # 標記間無正文（僅標點/・/）時累積 pending，正文到達
    # 時逐 trigger 複製 segment。
    pending = []  # [(trigger, class_prefix)]
    awaiting = False
    for idx, part in enumerate(parts):
        if awaiting and part not in marker_trigger and \
                not part.strip(" 。；;，,・/／:："):
            continue
        if "\x00SEG\x00" in part:
            _queued, _marker_pending = [], False
            # 條件句切段：句號前屬前段、後屬新段（同 trigger）；
            # 線B18 多個 SEG 全切（原只切第一個，餘 token
            # 殘留段內且後段條件污染前段）
            for _i, _chunk in enumerate(part.split("\x00SEG\x00")):
                if _chunk and _chunk.strip(" 。；;，,"):
                    if _i == 0 and pending:
                        for _t, _p in pending:
                            segments.append((_t, _p + _chunk))
                    else:
                        segments.append((current,
                                         (class_prefix if _i == 0
                                          else "") + _chunk))
            class_prefix = ""
            pending, awaiting = [], False
            continue
        if part in marker_trigger:
            current = ("unsupported" if override_next or
                       (awaiting and pending and
                        pending[0][0] == "unsupported" and
                        override_next is None)
                       else marker_trigger[part])
            if override_next:
                override_next = None  # 雙標頭第二個亦抑制
            elif not awaiting:
                override_next = False
            # Step70：職業限定進場觸發的職業詞在標記內被切掉，
            # 以前綴保留供 action filter_class_id 判定
            class_prefix = next(
                (c for c in _CLASS_ZH if c in part), "") \
                if current == "ally_follower_entered" else ""
            # 線E12：「其他從者進化時」以 token 保留
            # event_other（sim 以 context 判定非自身）
            # 線D28：其他攻擊/進場同理（原其他進場 event_other
            # 遺失、自身進場亦觸發）；職業前綴保留併存。
            if "其他" in part and current in (
                    "ally_evolved", "ally_super_evolved",
                    "ally_attack", "ally_follower_entered"):
                class_prefix = "\x00OTHER\x00" + class_prefix
            # 線D28：從者/護符消失監視以 event_filter_type
            # 區分（sim ally/opp_card_vanished 兩類皆分派，
            # 原從者卡消失監視護符消失亦誤發）。
            # 線A36：攻擊對象限定原只剩 strike（打從者亦觸發
            # 打臉效果）；以 token 保留供分支條件承載
            if part in ("攻擊敵方主戰者時", "攻擊主戰者時"):
                class_prefix += "\x00STRIKE:leader\x00"
            elif part in ("攻擊敵方從者時", "攻擊從者時"):
                class_prefix += "\x00STRIKE:follower\x00"
            # 線BJ255：敵方使用護符/從者同以 EVTYPE 區分
            if current in ("ally_card_vanished",
                           "opp_card_vanished",
                           # 線BJ255/CF255：敵方使用護符/從者
                           # 監視同以 event_filter_type 區分；
                           # 明示倒數者限 countdown_amulet，
                           # 一般護符含倒數（sim 正規化）。
                           "opp_card_played",
                           "hand_opp_card_played"):
                if "倒數護符" in part:
                    class_prefix += \
                        "\x00EVTYPE:countdown_amulet\x00"
                elif "從者" in part:
                    class_prefix += "\x00EVTYPE:follower\x00"
                elif "護符" in part:
                    class_prefix += "\x00EVTYPE:amulet\x00"
            # 線BU255/BZ255 聯集：使用護符/從者監視以
            # event_filter_type 區分；一般護符（含倒數）/
            # 明示倒數限 countdown_amulet/從者 follower。
            elif current in ("card_played", "hand_card_played"):
                if "使用倒數護符" in part:
                    class_prefix += \
                        "\x00EVTYPE:countdown_amulet\x00"
                elif "使用從者" in part:
                    class_prefix += "\x00EVTYPE:follower\x00"
                elif "使用護符" in part:
                    class_prefix += "\x00EVTYPE:amulet\x00"
            if awaiting and pending:
                if current not in [t for t, _ in pending]:
                    pending.append((current, class_prefix))
            else:
                pending = [(current, class_prefix)]
            awaiting = True
            continue
        if part and part.strip(" 。；;，,"):
            # Step74：觸發前綴殘渣（敵方抽牌時/自己的其他從者
            # 進化時/每個玩家的回合結束時等）原 trigger 錯邊
            # 只標記仍執行。標記前同句尾巴是主語殘渣時，下一
            # 段改 unsupported；關鍵字/連擊前綴與自身主語
            # （此從者進化時）不算殘渣。
            nxt = parts[idx + 1] if idx + 1 < len(parts) else None
            if nxt in marker_trigger:
                tail = re.split(r"[。；;]", part)[-1].strip()
                head = part[:len(part) - len(tail)] \
                    if tail and part.endswith(tail) else part
                self_subject = bool(re.fullmatch(
                    r"(?:當|每當)?(?:此從者|這張卡片?|自身|自己)",
                    tail)) and marker_trigger[nxt] in (
                    "evolve", "super_evolve", "strike", "attacked",
                    "follower_damaged", "last_words")
                # 線G25：「當/每當」前綴與自身主語（此從者進化時）
                # 是觸發句式的一部分，原殘留 fanfare 段誤標
                # needs_llm；丟棄尾巴、保留句號前正文。
                if tail and (self_subject or tail in ("當", "每當", "每",
                        "每當自己", "當自己")):
                    if head.strip(" 。；;，,"):
                        for _t, _p in (pending or
                                       [(current, class_prefix)]):
                            segments.append((_t, _p + head))
                    class_prefix = ""
                    pending, awaiting = [], False
                    continue
                if tail and not self_subject and re.fullmatch(
                        r"(?:當|每當)?(?:敵方|自己的其他|自己的|自己"
                        r"|每個玩家的?|其他|此從者|這張卡片?|自身)"
                        r"[^。；;，,]{0,12}", tail) and \
                        not re.search(r"獲得|給予|抽|破壞|召喚|回復"
                                      r"|傷害|捨棄|返回",
                                      tail):
                    if head.strip(" 。；;，,"):
                        for _t, _p in (pending or
                                       [(current, class_prefix)]):
                            segments.append((_t, _p + head))
                    class_prefix = ""
                    pending, awaiting = [], False
                    override_next = True
                    continue
            for _t, _p in (pending or [(current, class_prefix)]):
                segments.append((_t, _p + part))
            class_prefix = ""
            pending, awaiting = [], False
            if override_next is None:
                override_next = False
    return segments


# 常駐限制句式（Step22）：(regex, effects_v2 旗標名)
_STATIC_FLAGS = [
    (r"不能被指定(?:為能力目標)?", "untargetable"),
    # 線G16：光紋 != 不能被指定（Nai：自己能力可指定自己光紋從者，
    # 僅敵方不可指定），分開 light_rune 旗標供 sim 正確判定
    (r"【光紋】|光紋", "light_rune"),
    (r"不能被攻擊", "cannot_be_attacked"),
    (r"不會被能力破壞|不會被敵方能力破壞",
     "cannot_be_destroyed_by_effects"),
    (r"敵方能力只能選擇(?:這個|此)從者", "must_be_targeted"),
    (r"不會受到傷害", "immune_damage"),
    # 線E27：攻擊不受守護影響/無視守護攻擊原誤判自身
    # 【守護】常駐且標 needs_llm，改 ignore_ward 旗標
    (r"(?:此從者)?(?:攻擊不受【?(?:守護)?】?(?:的)?影響"
     r"|(?:可以)?無視【?(?:守護)?】?(?:進行)?攻擊"
     r"|攻擊時無視【?(?:守護)?】?"
     r"|無視【?(?:守護)?】?(?=[。；;]|$))",
     "ignore_ward"),
    (r"(?:此從者)?不能攻擊(?=[。；;]|$)", "cannot_attack"),
    (r"無法攻擊(?:從者或主戰者)?(?=[。；;]|$)", "cannot_attack"),  # 線JP255
    (r"(?:此從者)?(?:可以)?再次攻擊|(?:此從者)?攻擊兩次|(?:此從者)?可以攻擊2次", "double_attack"),
]


def _target_mode_of(raw_text: str) -> str:
    """出牌指定目標模式：明確指定單體才填，隨機/全體為 none。

    Step26B：費用過濾片語（費用為N以下/以上/至M的）可出現在
    數量與陣營之間或陣營與從者之間，皆屬指定目標，mask 再
    依 filter 過濾可選槽位。
    """
    cf = (r"(?:(?:原始消費|原始費用|費用)(?:為)?\d+"
          r"(?:(?:或)?(?:以下|以上|更低|更高)|至\d+|到\d+)?的)?")
    opp_pats = [
        # 線JT255：指定具名敵方從者破壞
        r"指定1張敵方戰場上的『[^』]+』。將其(?:破壞|消滅)",
        r"指定1張敵方戰場上的從者卡。將其(?:破壞|消滅)",
        # 線JU255Ab：官方 cht 指定1張敵方戰場上的從者卡
        # （10802110/10812310 原 target_mode=none，mask 不開指定槽）
        r"(?:指定|選擇)1張敵方戰場上的從者卡",
        r"(?:指定|選擇)1張敵方(?:戰場上|場上)的從者卡?",
        r"(?:給予|破壞|消滅|指定)(?:1個|指定1個)" + cf + r"敵方" + cf + r"從者",
        r"將1個" + cf + r"敵方" + cf + r"從者(?:返回手牌|放逐)",
        r"(?:使|將)1個" + cf + r"敵方" + cf + r"從者變身",
        r"(?:使|將)敵方的1個" + cf + r"從者變身",
        r"(?:奪取|獲得)(?:\d+|一)個" + cf + r"敵方" + cf + r"從者",
        # 線C22：陣營前置/費用前置奪取同屬指定目標
        r"(?:奪取|獲得)敵方的?(?:\d+|一)個" + cf + r"從者",
        r"(?:奪取|獲得)" + cf + r"(?:\d+|一)個" + cf + r"敵方" + cf
        + r"從者",
        r"回復1個" + cf + r"敵方" + cf + r"從者",
        r"1個" + cf + r"敵方" + cf + r"從者獲得[+-]",
        r"放逐1個" + cf + r"敵方" + cf + r"從者",
        r"使1個" + cf + r"敵方" + cf + r"從者返回",
        # 線E33：關鍵字過濾回手/消失指定
        r"(?:將|使)1個(?:具有【[^】]+】的|【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)敵方從者返回",
        r"(?:將|使)1個敵方(?:具有【[^】]+】的|【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)從者返回",
        r"使1個(?:具有【[^】]+】的|【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)敵方從者消失",
        r"使1個敵方(?:具有【[^】]+】的|【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)從者消失",
        r"選擇1個" + cf + r"敵方" + cf + r"從者",
        r"(?:破壞|消滅)\d+個" + cf + r"敵方" + cf + r"從者",
        # 線D24：陣營在數量前（破壞敵方1個從者）
        r"(?:破壞|消滅)敵方\d+個" + cf + r"從者",
        r"(?:指定|選擇)\d+個敵方從者[^。；;]*?(?:將其|並將其)(?:破壞|消滅)",
        r"給予\d+個" + cf + r"敵方" + cf + r"從者各",
        r"(?:破壞|消滅)(?:1個)?(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)的?敵方從者",
        r"(?:使|移除)1個" + cf + r"敵方" + cf + r"從者(?:失去|的【)",
        # 線E28：使1個敵方從者獲得【X】屬指定目標
        r"使1個" + cf + r"敵方" + cf + r"從者獲得【",
        # 線E30：其他敵方/敵方守護從者獲得【X】屬指定目標
        r"(?:使|給予)1個(?:其他敵方|敵方其他)從者(?:獲得【|【)",
        r"(?:使|給予)1個敵方(?:具有【?(?:" + "|".join(_KEYWORD_ZH)
        + r")】?的|【?(?:" + "|".join(_KEYWORD_ZH)
        + r")】?)從者(?:獲得【|【)",
        r"沉默1個" + cf + r"敵方" + cf + r"從者",
        # 線H20：沉默多指定/期間中綴亦屬指定目標
        r"(?:使|沉默)\d+個" + cf + r"敵方" + cf
        + r"從者(?:失去|直到|的【)",
        # 線G30：任一/任意/職業限定破壞指定
        r"(?:破壞|消滅)(?:任一|任意|任1個|任意1個)敵方從者",
        r"(?:破壞|消滅)(?:1個|指定1個)敵方(?:" + "|".join(_CLASS_ZH) + r")從者",
        r"(?:破壞|消滅)(?:1個|指定1個)(?:具有|擁有)「[^」]+」特徵的敵方從者",
        # 線C26：其他敵方/身材過濾前置/一個敵方傷害指定
        r"(?:給予|對)1個其他的敵方從者[^。；;]*?點傷害",
        r"(?:給予|對)(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)的1個敵方從者",
        r"(?:給予|對)一個" + cf + r"敵方" + cf + r"從者",
        # 線C29：費用前置/進化/職業/特徵/戰場上指定傷害
        r"(?:給予|對)" + cf + r"1個敵方" + cf + r"從者",
        r"(?:給予|對)1個(?:已進化|未進化)的?敵方從者",
        r"(?:給予|對)1個敵方(?:已進化|未進化)從者",
        r"(?:給予|對)1個敵方?(?:精靈|皇家|巫師|龍族|夜魔|夢魘|主教|超越者|中立)從者",
        r"(?:給予|對)1個敵方?(?:吸血鬼|士兵|創造物|巨像|死者)從者",
        r"(?:給予|對)敵方戰場上的?1個從者",
        r"(?:指定|選擇)\d+個敵方從者[。；;，,]?(?:給予其|對其造成)各",
        # 線G32：場上前綴/將陣營數量/進化過濾指定破壞
        r"(?:破壞|消滅)(?:戰場上|場上)的?1個敵方從者",
        r"(?:破壞|消滅)敵方(?:戰場上|場上)的?1個從者",
        r"將敵方1個從者(?:破壞|消滅)",
        r"(?:破壞|消滅)1個(?:已進化|未進化)的?敵方從者",
        # 線C32：造成…給/任一/張單位/關鍵字無數量指定傷害
        r"造成\d+點傷害給1個" + cf + r"敵方" + cf + r"從者",
        r"(?:給予|對)(?:任一|任意|任1個)敵方從者[^。；;]*?點傷害",
        r"(?:給予|對)1張" + cf + r"敵方" + cf + r"從者[^。；;]*?點傷害",
        r"(?:給予|對)敵方(?:具有|擁有)【[^】]+】的從者(?!全體|全部)[^。；;]*?點傷害",
        # 線G34：陣營「的」形/任N個/職業關鍵字多指定/過濾前置破壞指定
        r"(?:破壞|消滅)\d+個敵方的從者",
        r"(?:破壞|消滅)敵方的\d+個從者",
        r"(?:指定|選擇)\d+個敵方的從者[^。；;]*?(?:將其|並將其)(?:破壞|消滅)",
        r"(?:破壞|消滅)(?:任|任意)\d+個敵方從者",
        r"(?:破壞|消滅)\d+個敵方(?:" + "|".join(_CLASS_ZH) + r")從者",
        r"(?:破壞|消滅)\d+個(?:具有|擁有)【?(?:" + "|".join(_KEYWORD_ZH) + r")】?的敵方從者",
        r"(?:破壞|消滅)(?:費用|攻擊力|生命值)(?:為|等於)?\d+(?:以下|以上)?的\d+個敵方從者",
        r"(?:破壞|消滅)(?:攻擊力|生命值)(?:為|等於)\d+的敵方從者",
        # 線G36：後置數量/量詞/張的形/令讓/其他/身材點破壞指定
        r"(?:破壞|消滅)敵方(?:的)?從者(?:卡)?(?:\d+|一)(?:個|張)",
        r"(?:破壞|消滅)(?:\d+|一)(?:隻|名|位)敵方(?:的)?從者",
        r"(?:破壞|消滅)(?:\d+|一)張敵方的?從者",
        r"(?:破壞|消滅)與指定敵方從者同名",
        r"(?:令|讓|使)1個敵方從者(?:破壞|消滅)",
        r"(?:破壞|消滅)(?:其他1個敵方|1個敵方的其他|1個其他敵方)從者",
        r"(?:破壞|消滅)\d+個(?:攻擊力|生命值)(?:為|等於)?\d+(?:點)?(?:以下|以上)?的敵方從者",
        r"(?:破壞|消滅)敵方與指定(?:的)?(?:敵方)?從者同名",
    ]
    my_pats = [
        # 線JT255：指定具名自己從者破壞（10632310）、指定
        # 自己其他從者與本體進化（10472110）
        r"指定1張自己戰場上的『[^』]+』。將其(?:破壞|消滅)",
        r"指定1張自己戰場上的從者卡。將其(?:破壞|消滅)",
        r"指定1張自己戰場上其他[^。；;]*從者[^。；;]*。使其與這張卡片進化",
        r"(?:指定|選擇)1張(?:自己|自己的|我方)戰場上的從者卡",
        # 線JV255：官方張單位+戰場上語序（孤高鍛鍊
        # 指定1張自己戰場上的從者卡）原 target_mode=none
        r"(?:指定|選擇)1張(?:自己|我方)(?:戰場上|場上)的從者卡?",
        r"(?:給予|指定|破壞|消滅|複製|回復|選擇)(?:1個|指定1個)" + cf
        + r"自己的" + cf + r"從者",
        r"將1個" + cf + r"自己的" + cf + r"從者(?:返回手牌|放逐)",
        r"(?:使|將)1個" + cf + r"(?:自己的|我方)" + cf + r"從者變身",
        r"(?:使|將)(?:自己|我方)的1個" + cf + r"從者變身",
        r"放逐1個" + cf + r"自己的" + cf + r"從者",
        r"1個" + cf + r"自己的" + cf + r"從者獲得[+-]",
        r"使1個" + cf + r"自己的" + cf + r"從者返回",
        r"選擇(?:自己戰場上|自己場上)?1個(?:未進化的)?(?:其他)?(?:自己的)?從者",
        r"使1個自己的從者(?:超)?進化",
        # 線E33：關鍵字過濾指定進化
        r"使1個(?:自己的|我方)(?:具有【[^】]+】的|【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)從者(?:超)?進化",
        # 線E28：使1個自己的從者獲得【X】屬指定目標
        r"使1個" + cf + r"(?:自己的|我方)" + cf + r"從者獲得【",
        # 線E30：其他我方/自己守護從者獲得【X】屬指定目標
        r"(?:使|給予)1個(?:其他自己的|其他我方|我方其他)從者(?:獲得【|【)",
        r"(?:使|給予)1個(?:自己的|我方)(?:具有【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?的|【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)從者(?:獲得【|【)",
        r"(?:使|沉默)1個" + cf + r"自己的" + cf + r"從者失去所有能力",
        r"沉默1個" + cf + r"自己的" + cf + r"從者",
        # 線H20：沉默多指定/期間中綴亦屬指定目標
        r"(?:使|沉默)\d+個" + cf + r"(?:自己的|我方)" + cf
        + r"從者(?:失去|直到)",
        # 線D24：陣營在數量前（破壞我方/自己的1個從者）
        r"(?:破壞|消滅)(?:我方|自己的)\d+個" + cf + r"從者",
        r"(?:破壞|消滅)(?:1個|指定1個)我方從者",
        # 線G30：任一/任意/職業限定破壞指定（我方）
        r"(?:破壞|消滅)(?:任一|任意|任1個|任意1個)(?:自己的|我方)從者",
        r"(?:破壞|消滅)(?:1個|指定1個)(?:自己的|我方)(?:" + "|".join(_CLASS_ZH) + r")從者",
        # 線C26：我方1個/一個自己的/自己的其他1個傷害指定
        r"(?:給予|對)我方1個" + cf + r"從者",
        r"(?:給予|對)一個" + cf + r"(?:自己的|我方)" + cf + r"從者",
        r"(?:給予|對)(?:自己的|我方)其他1個從者[^。；;]*?點傷害",
        # 線C29：費用前置/進化/職業/特徵/戰場上指定傷害
        r"(?:給予|對)" + cf + r"1個(?:自己的|我方)" + cf + r"從者",
        r"(?:給予|對)1個(?:已進化|未進化)的?(?:自己的|我方)從者",
        r"(?:給予|對)1個(?:自己的|我方)(?:已進化|未進化)從者",
        r"(?:給予|對)1個(?:自己的|我方)(?:精靈|皇家|巫師|龍族|夜魔|夢魘|主教|超越者|中立)從者",
        r"(?:給予|對)1個(?:自己的|我方)(?:吸血鬼|士兵|創造物|巨像|死者)從者",
        r"(?:給予|對)(?:自己|我方)戰場上的?1個從者",
        r"(?:指定|選擇)\d+個(?:自己的|我方)從者[。；;，,]?(?:給予其|對其造成)各",
        # 線G32：場上前綴/將陣營數量/進化過濾指定破壞
        r"(?:破壞|消滅)(?:戰場上|場上)的?1個(?:自己的|我方)從者",
        r"(?:破壞|消滅)(?:自己|自己的|我方)(?:戰場上|場上)的?1個從者",
        r"將(?:自己的|我方)1個從者(?:破壞|消滅)",
        r"(?:破壞|消滅)1個(?:已進化|未進化)的?(?:自己的|我方)從者",
        # 線C32：造成…給/任一/張單位/關鍵字無數量指定傷害
        r"造成\d+點傷害給1個" + cf + r"(?:自己的|我方)" + cf + r"從者",
        r"(?:給予|對)(?:任一|任意|任1個)(?:自己的|我方)從者[^。；;]*?點傷害",
        r"(?:給予|對)1張" + cf + r"(?:自己的|我方)" + cf + r"從者[^。；;]*?點傷害",
        r"(?:給予|對)(?:自己的|我方|自己)(?:具有|擁有)【[^】]+】的從者[^。；;]*?點傷害",
        # 線G34：我方的/任N個/職業關鍵字多指定破壞指定（我方）
        r"(?:破壞|消滅)\d+個我方的從者",
        r"(?:破壞|消滅)我方的\d+個從者",
        r"(?:指定|選擇)\d+個我方的從者[^。；;]*?(?:將其|並將其)(?:破壞|消滅)",
        r"(?:破壞|消滅)(?:任|任意)\d+個(?:自己的|我方)從者",
        r"(?:破壞|消滅)\d+個(?:自己的|我方)(?:" + "|".join(_CLASS_ZH) + r")從者",
        r"(?:破壞|消滅)\d+個(?:具有|擁有)【?(?:" + "|".join(_KEYWORD_ZH) + r")】?的(?:自己的|我方)從者",
        # 線G36：後置數量/量詞/張的形/令讓破壞指定（我方）
        r"(?:破壞|消滅)(?:自己的|我方)(?:的)?從者(?:卡)?(?:\d+|一)(?:個|張)",
        r"(?:破壞|消滅)(?:\d+|一)(?:隻|名|位)(?:自己的|我方)(?:的)?從者",
        r"(?:破壞|消滅)(?:\d+|一)張(?:自己的|我方)的?從者",
        r"(?:令|讓|使)1個(?:自己的|我方)從者(?:破壞|消滅)",
    ]
    # Step102A：戰場卡片指定（從者或護符）先於從者指定判斷——
    # 「敵方戰場上的從者卡或護符卡」含「從者」字樣，若先跑
    # opp_pats 會誤判為 opp_follower。卡片指定以「卡片」結尾、
    # 不含「從者卡」單指從者為準。
    card_pats = [
        (r"(?:指定|選擇)1張戰場上的(?:其他)?卡片", "any_card"),
        (r"(?:指定|選擇)1張敵方戰場上的卡片", "opp_card"),
        (r"(?:指定|選擇)1張(?:自己|我方)戰場上的卡片", "my_card"),
        (r"(?:指定|選擇)1張敵方戰場上的(?:從者卡或護符卡|護符卡或從者卡)",
         "opp_card"),
        (r"(?:指定|選擇)1張(?:自己|我方)戰場上的(?:從者卡或護符卡|護符卡或從者卡)",
         "my_card"),
        # 線D27：破壞卡片指定（原 target_mode=none，mask 不開槽）
        (r"(?:破壞|消滅)(?:指定)?1張(?:戰場上|場上)?的?卡片", "any_card"),
        (r"(?:破壞|消滅)(?:指定)?1張敵方(?:戰場上|場上)?的?卡片",
         "opp_card"),
        (r"(?:破壞|消滅)(?:指定)?1張(?:自己|我方|自己的)(?:戰場上|場上)?的?卡片",
         "my_card"),
        (r"(?:破壞|消滅)(?:1個|指定1個)敵方(?:從者或護符|護符或從者)",
         "opp_card"),
        (r"(?:破壞|消滅)(?:1個|指定1個)(?:自己的|我方)(?:從者或護符|護符或從者)",
         "my_card"),
        (r"(?:破壞|消滅)(?:1個|指定1個)(?:從者或護符|護符或從者)",
         "any_card"),
        # 線G30：任一張卡片指定
        (r"(?:破壞|消滅)(?:任一張|任意1張|任1張)敵方(?:戰場上|場上)?的?卡片",
         "opp_card"),
        (r"(?:破壞|消滅)(?:任一張|任意1張|任1張)(?:自己|我方|自己的)(?:戰場上|場上)?的?卡片",
         "my_card"),
        (r"(?:破壞|消滅)(?:任一張|任意1張|任1張)(?:戰場上|場上)?的?卡片",
         "any_card"),
        # 線G32：指定卡片並破壞/從者或護符並列指定
        (r"(?:指定|選擇)1張敵方(?:戰場上|場上)?的?卡片", "opp_card"),
        (r"(?:指定|選擇)1張(?:自己|我方|自己的)(?:戰場上|場上)?的?卡片",
         "my_card"),
        (r"(?:指定|選擇)1張(?:戰場上|場上)?的?卡片", "any_card"),
        (r"(?:破壞|消滅)1個敵方(?:從者或1個敵方護符|護符或1個敵方從者)",
         "opp_card"),
        (r"(?:破壞|消滅)1個(?:自己的|我方)(?:從者或1個(?:自己的|我方)護符"
         r"|護符或1個(?:自己的|我方)從者)", "my_card"),
    ]
    for pat, mode in card_pats:
        for m in re.finditer(pat, raw_text):
            if "隨機" not in raw_text[max(0, m.start() - 4):m.start() + 4]:
                return mode
    for pat in opp_pats:
        for m in re.finditer(pat, raw_text):
            if "隨機" not in raw_text[max(0, m.start() - 4):m.start() + 4]:
                return "opp_follower"
    for pat in my_pats:
        for m in re.finditer(pat, raw_text):
            if "隨機" not in raw_text[max(0, m.start() - 4):m.start() + 4]:
                return "my_follower"
    return "none"


# Step88：舊版 cards.json 可能是舊版 clean_skill_text 建的，
# skill_text 仍殘留 <hr>/<ev>/<sev>/<ridx>/<nobr>；在此再轉
# 一次，與 module_1_database.clean_skill_text 的
# _SKILL_SEMANTIC_RES 同義（<hr>/<ev>/<sev> 改換行、<ridx>
# 改換行保留（1）（2）編號、<nobr> 刪標籤留內文；刻意不轉
# 成 • 選項符號，以免「指定1個模式」被靜默誤解析成全執行）。
# 刻意不 import module_1_database（會拉入 cv2/httpx）。
_LEGACY_SKILL_TAG_RES = [
    (re.compile(r"<\s*hr\s*/?>", re.IGNORECASE), "\n"),
    (re.compile(r"</?\s*(?:ev|sev)\s*>", re.IGNORECASE), "\n"),
    (re.compile(r"<\s*ridx(?:\s*=\s*\d+)?\s*>", re.IGNORECASE),
     "\n"),
    (re.compile(r"</\s*ridx\s*>", re.IGNORECASE), "\n"),
    (re.compile(r"</?\s*nobr\s*>", re.IGNORECASE), ""),
]


def compile_with_local_heuristic(raw_text: str, card_name: str = "",
                                 card_type: str = "",
                                 token_stat_map=None) -> dict:
    """規則式編譯中文技能文字 → effects_v2（+ needs_llm metadata）。

    Step26A：token_stat_map 為卡池動態 token 身材表
    （build_token_stat_map），具名召喚/加入手牌/變身查表
    （靜態 TOKEN_STAT_MAP 墊底）；查不到維持 needs_llm。
    """
    raw_text = raw_text.strip() if isinstance(raw_text, str) else ""
    for _pat, _rep in _LEGACY_SKILL_TAG_RES:
        raw_text = _pat.sub(_rep, raw_text)
    # Step34A：對手同義詞正規化（對手主戰者/對手的從者/對手回合）
    raw_text = raw_text.replace("對手的", "敵方").replace("對手", "敵方")
    # 線G25：對方同義詞（原「對方回合結束時」誤歸自己 end_of_turn）
    raw_text = raw_text.replace("對方的", "敵方").replace("對方", "敵方")
    # 線JO255：官方 cht 語序正規化（基本卡等）：從者卡進入
    # 戰場/護符卡的策動/敵方的主戰者 原 marker 與句式皆漏。
    raw_text = (raw_text.replace("從者卡進入戰場時", "從者進入戰場時")
                .replace("護符卡的【策動】", "護符策動")
                .replace("護符卡的策動", "護符策動")
                .replace("敵方的主戰者", "敵方主戰者"))
    # 線G15：【守護之壁】即障壁（覆寫卡瞬斷的劍聖 rush+
    # barrier、阻斷的龍鬥士 ward+barrier 佐證守護另計）；
    # 原 _KEYWORD_ZH 無此詞，子字串「守護」誤判 ward 且
    # 障壁遺失。先正規化為障壁，常駐/授予/進化形態皆然。
    raw_text = raw_text.replace("守護之壁", "障壁")
    # 線A20：【融合】<對象>。標頭解析為 fusion_target
    # （原完全未解析：compiled 融合卡無 fusion_target，
    # sim 融合自選合法性永遠不成立、filter_fusion 亦漏；
    # 標頭殘渣還污染首段觸發判定）。「A或B」具名素材
    # 展開 fusion_target_names（B 為字尾簡寫如 β或γ 時
    # 以 A 去末字補全，同覆寫卡破滅α寫法）。
    fusion_target, fusion_target_names = "", []
    _fm = re.search(r"(?:^|[。；;\n])\s*【融合】\s*"
                    r"([^。；;\n，,：:]{1,24})[。；;]", raw_text)
    if _fm and not _fm.group(1).strip().startswith("的"):
        _tgt = _fm.group(1).strip().replace("・", "‧") \
            .replace("·", "‧")
        raw_text = (raw_text[:_fm.start()] + "。"
                    + raw_text[_fm.end():])
        if "或" in _tgt:
            _parts = [x.strip() for x in _tgt.split("或") if x.strip()]
            if len(_parts) >= 2:
                _first = _parts[0]
                fusion_target_names = [_first] + [
                    x if len(x) >= len(_first)
                    else _first[:len(_first) - len(x)] + x
                    for x in _parts[1:]]
                fusion_target = _first
            else:
                fusion_target = _tgt
        else:
            fusion_target = _tgt
    # 線A20：無法使用（融合素材核）原殘渣 needs_llm 且
    # unusable 未設，AI 會把素材核當一般卡打出。
    unusable = bool(re.search(r"(?:^|[。；;\n])\s*無法使用"
                              r"\s*(?:[。；;]|$)", raw_text))
    if unusable:
        raw_text = re.sub(r"無法使用\s*(?:[。；;]|$)", "。",
                          raw_text)
    # 常駐關鍵字：排除「獲得X」的暫時賦予後仍出現者
    # Step34A 先剝多關鍵字賦予（給予1個自己的從者【突進】與【吸血】），
    # 否則後段單關鍵字剝除會留下與【吸血】誤作常駐
    _kw0 = "(?:" + "|".join(_KEYWORD_ZH) + ")"
    # 線JP255：引號內卡名含關鍵字字面（守護者巨像）非自身常駐
    raw_text_static = re.sub(r"[「『《][^」』》]+[」』》]", "", raw_text)
    static_text = re.sub(
        r"(?:給予|賦予)[^。；;]{0,16}?(?:從者)[^。；;]{0,12}?【?" + _kw0
        + r"】?(?:[與和及、，]【?" + _kw0 + r"】?)+", "", raw_text_static)
    static_text = re.sub(r"(?:獲得|給予|賦予)【?(?:" + "|".join(_KEYWORD_ZH)
                         + r")】?(?:[與和及、，]【?(?:" + "|".join(_KEYWORD_ZH) + r")】?)+",
                         "", static_text)
    static_text = re.sub(r"獲得【?(?:" + "|".join(_KEYWORD_ZH) + r")】?",
                         "", static_text)
    # Step72：給予自身/此從者關鍵字是賦予，非常駐（原雙重計算）
    # 線E21：「給予自己【疾馳】」原漏剝（自己不在清單），
    # 賦予誤作常駐疾馳；多關鍵字「與【守護】」第二個同漏。
    static_text = re.sub(
        r"(?:給予|賦予)(?:自己|自身|此從者|這張卡片?)(?!的)[^。；;]{0,8}?【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?(?:[與和及、，]【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?)*", "", static_text)
    static_text = re.sub(
        r"(?:使|給予|賦予)(?:所有從者|全體從者)[^。；;]{0,8}?【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?", "", static_text)
    # Step21 P0: 條件/召喚語境的關鍵字不是常駐（場上有守護從者、具有【守護】的騎士）
    static_text = re.sub(r"具有【?(?:" + "|".join(_KEYWORD_ZH) + r")】?的",
                         "", static_text)
    # 線E31：條件主語具有【X】（若自己的從者具有【必殺】，）
    # 無「的」原洩漏為自身常駐
    static_text = re.sub(
        r"((?:若|如果)[^。；;]{0,24}?(?:具有|擁有))【?(?:"
        + "|".join(_KEYWORD_ZH) + r")】?", r"\1", static_text)
    static_text = re.sub(r"(?:場上有|若|如果)[^。；;]{0,16}?(?:"
                         + "|".join(_KEYWORD_ZH) + r")從者", "", static_text)
    # 線E22：【守護】從者/kw從者 是引用他者（條件/破壞指定/
    # 檢索/召喚 token），原括號 】 隔斷上方剝除、裸寫法亦
    # 洩漏為自身常駐（破壞1個敵方守護從者→自身 ward）。
    static_text = re.sub(r"【?(?:" + "|".join(_KEYWORD_ZH)
                         + r")】?的?從者", "從者", static_text)
    # Step22: 全體/指定賦予關鍵字不是常駐
    static_text = re.sub(r"(?:全體從者|1個自己的從者)[^。；;]{0,8}?(?:獲得|給予|賦予)【?(?:"
                         + "|".join(_KEYWORD_ZH) + r")】?", "", static_text)
    static_text = re.sub(r"(?:給予|賦予)(?:1個自己的從者|自己的全體從者|全體從者)"
                         r"[^。；;]{0,6}?【?(?:" + "|".join(_KEYWORD_ZH) + r")】?",
                         "", static_text)
    # Step34A：賦予敵方/多關鍵字賦予/移除失去皆非常駐
    _kw = "(?:" + "|".join(_KEYWORD_ZH) + ")"
    static_text = re.sub(
        r"(?:給予|賦予)[^。；;]{0,16}?(?:從者)[^。；;]{0,12}?【?" + _kw
        + r"】?(?:[與和及、，]【?" + _kw + r"】?)*", "", static_text)
    # 線E21：移除/失去多關鍵字只剝第一個，第二個起
    # （【突進】與【守護】）誤作常駐。
    static_text = re.sub(
        r"(?:移除|失去)[^。；;]{0,16}?【?" + _kw
        + r"】?(?:[、，與及]【?" + _kw + r"】?)*", "", static_text)
    static_text = re.sub(
        r"(?:給予|賦予)其[^。；;]{0,8}?【?" + _kw + r"】?", "", static_text)
    static_text = re.sub(
        r"(?:自己的其他從者|其他自己的從者)[^。；;]{0,12}?"
        r"(?:獲得|給予|賦予)[^。；;]{0,6}?【?" + _kw + r"】?",
        "", static_text)
    static_text = re.sub(
        r"(?:獲得|給予|賦予)【?" + _kw + r"】?(?:[與和及、，]【?" + _kw + r"】?)+",
        "", static_text)
    # Step75 F6：獲得+X/+Y與【守護】/或【必殺】/觸發段內裸關鍵字
    # 皆為賦予，非常駐（原洩漏為進化前即有守護）
    static_text = re.sub(
        r"(?:獲得|給予|賦予)[^。；;]{0,16}?[與和]【?(?:" + _kw + r")】?",
        "", static_text)
    static_text = re.sub(r"或【?(?:" + _kw + r")】?", "", static_text)
    static_text = re.sub(
        r"【(?:進化時|超進化時|入場曲|謝幕曲)】\s*【?(?:" + _kw
        + r")】?\s*(?=[。；;]|$)", "", static_text)
    # 線E27：ignore_ward 句式中的守護非常駐
    static_text = re.sub(
        r"(?:攻擊不受【?守護】?(?:的)?影響"
        r"|(?:可以)?無視【?守護】?(?:進行)?攻擊"
        r"|攻擊時無視【?守護】?"
        r"|無視【?守護】?(?=[。；;]|$))", "", static_text)
    # 線D34：召喚 token 關鍵字（【守護】1/1的X、1/1守護X）
    # 原洩漏為本體常駐；1/1的守護騎士名稱含字不剝
    static_text = re.sub(
        r"((?:召喚|叫出)[^。；;]{0,16}?)【?" + _kw + r"】?(?=\d+/)",
        r"\1", static_text)
    static_text = re.sub(
        r"((?:召喚|叫出)[^。；;]{0,16}?\d+/\d+)【?" + _kw + r"】?",
        r"\1", static_text)
    # 線E32：光環句式（自己的從者全體具有【X】/其他從者
    # 具有【X】）sim 無光環承載維持 needs_llm，但原洩漏為
    # 本體常駐關鍵字；剝除引用他者的具有句式
    static_text = re.sub(
        r"(?:自己的|自己|我方|敵方|雙方)?(?:的)?(?:其他)?"
        r"(?:全體從者|從者全體|全部從者|其他從者|從者)"
        r"[^。；;]{0,8}?具有【?(?:" + _kw + r")】?",
        "", static_text)
    # 線AL254：給予主戰者【屏障】非常駐（原洩漏為自身 barrier）
    static_text = re.sub(
        r"(?:給予|賦予|使)(?:自己的|我方|敵方)?主戰者"
        r"[^。；;]{0,6}?(?:獲得)?【?(?:" + _kw + r")】?",
        "", static_text)
    keywords = [en for zh, en in _KEYWORD_ZH.items() if zh in static_text]
    keywords = list(dict.fromkeys(keywords))
    is_sigil = ("【土之印】" in raw_text or "土之印" in (card_name or "")
                or (card_type == "amulet" and "土之印" in raw_text
                    and "土之秘術" not in raw_text))
    # Step75 F5：target_mode 只看入場曲/法術段；進化/超進化/
    # 謝幕曲段的指定目標不污染出牌指定（原無入場曲卡被迫
    # 指定目標打出、甚至不開放無目標打出）
    # 線H30：雙標頭【入場曲】【謝幕曲】共用正文，原謝幕曲
    # 剝除連正文刪掉，入場曲指定目標遺失 target_mode=none。
    _tm_src = re.sub(
        r"【入場曲】\s*【(?:進化時|超進化時|謝幕曲)】"
        r"|【(?:進化時|超進化時|謝幕曲)】\s*【入場曲】"
        r"|入場曲\s*[・/／]\s*(?:進化時|超進化時|謝幕曲)"
        r"|(?:進化時|超進化時|謝幕曲)\s*[・/／]\s*入場曲",
        "【入場曲】", raw_text)
    _tm_text = re.sub(
        r"【(?:進化時|超進化時|謝幕曲)】[^。；;]*(?:[。；;]|$)",
        "", _tm_src)
    # 線A20：融合觸發段的指定目標不污染出牌指定
    # （融合動作無指定槽位，原被迫指定打出）。
    _tm_text = re.sub(
        r"(?:與此卡(?:進行)?融合時|自己將護符卡(?:進行)?融合時"
        r"|被當作融合素材(?:消耗)?時|自己進行融合時)"
        r"[^。；;]*(?:[。；;]|$)", "", _tm_text)
    target_mode = _target_mode_of(_tm_text)
    # Step72：授予指定/全體從者的不能攻擊/不能被攻擊/光紋等
    # 不是自身常駐（原誤設 self 旗標），先剝除再判定。
    _static_src = re.sub(
        r"(?:給予|使)(?:1個|指定1個)?(?:敵方|自己的)?從者[^。；;]{0,10}?"
        r"(?:不能被攻擊|不能被指定(?:為能力目標)?|不會受到傷害"
        r"|不能攻擊|【?光紋】?)", "", raw_text)
    _static_src = re.sub(
        r"(?:給予|使)(?:敵方全體從者|自己的全體從者|所有敵方從者)"
        r"[^。；;]{0,10}?(?:不能被攻擊|不能被指定(?:為能力目標)?"
        r"|不會受到傷害|不能攻擊|【?光紋】?)", "", _static_src)
    # 線E24：光紋授予/失去/引用語境非常駐（原自授予/全體/
    # 多指定/隨機/手牌/失去/filter/條件/召喚 token 皆洩漏
    # light_rune=True，卡本體誤獲光紋）。同句內有授予/失去
    # 動詞者剝除；具有【光紋】的/【光紋】從者為引用他者。
    _static_src = re.sub(
        r"(?:給予|賦予|使|獲得|失去|移除)[^。；;]{0,28}?【?光紋】?",
        "", _static_src)
    _static_src = re.sub(
        r"[^。；;，,]{0,24}?(?:獲得|失去)【?光紋】?", "", _static_src)
    _static_src = re.sub(r"具有【?光紋】?的", "", _static_src)
    _static_src = re.sub(r"【?光紋】?的?從者", "從者", _static_src)
    # 線E33：授予他人「無視守護」引號能力不是自身常駐
    _static_src = re.sub(
        r"(?:使|給予|賦予)(?:自己的|我方|敵方|其他)?"
        r"(?:從者全體|全體從者|\d+個[^。；;]{0,8}?從者)"
        r"[^。；;]{0,12}?(?:獲得|給予|賦予)「[^」]*"
        r"(?:無視【?守護】?|攻擊不受【?守護】?)[^」]*」",
        "", _static_src)
    _static_src = re.sub(
        r"(?:使|給予|賦予)(?:自己的|我方|敵方|其他)?"
        r"(?:從者全體|全體從者|\d+個[^。；;]{0,8}?從者)"
        r"[^。；;]{0,12}?(?:獲得|給予|賦予)"
        r"(?:無視【?守護】?(?:進行)?攻擊?"
        r"|攻擊不受【?守護】?(?:的)?影響)",
        "", _static_src)
    static_flags = {name: bool(re.search(pat, _static_src))
                    for pat, name in _STATIC_FLAGS}

    branches, unparsed, needs_llm = [], [], False
    _mode_enhance_tier = None  # 線JT255 模式爆能轉全部段
    def _cross_summon_retarget(acts, seg_text):
        """線JT255：基礎段召喚、後段（爆能/土之秘術等）
        「使其+N/+N/獲得【X】/與這張卡片進化」的其=基礎段
        剛召喚者（10621310 爆能 buff、10432120 土之秘術
        進化）；段內無召喚時 buff 原誤歸 chosen、gain/evolve
        原誤歸 self。"""
        if any(a["action_type"] in (
                "copy_follower", "summon_follower",
                "summon_from_deck") for a in acts):
            return acts
        if not any(a["action_type"] in (
                "copy_follower", "summon_follower",
                "summon_from_deck")
                for br in branches for a in br.get("actions", [])):
            return acts
        if not re.search(
                r"使其(?:獲得|[+-]\d|攻擊力|生命值|與這張卡片進化)"
                r"|給予其", seg_text):
            return acts
        for a in acts:
            if a["action_type"] in ("buff_ally", "buff_follower") \
                    and a.get("target") == "chosen_my_follower":
                a["target"] = "just_summoned"
            elif a["action_type"] == "gain_keyword" \
                    and a.get("target") in ("self", "attacker"):
                a["target"] = "just_summoned"
        if "使其與這張卡片進化" in seg_text and not any(
                a["action_type"] == "evolve_follower"
                and a.get("target") == "just_summoned"
                for a in acts):
            _self_evo = next((a for a in acts
                              if a["action_type"] == "evolve_follower"
                              and a.get("target") == "self"), None)
            _new_evo = _act("evolve_follower",
                            target="just_summoned")
            if _self_evo is not None:
                acts.insert(acts.index(_self_evo), _new_evo)
            else:
                acts.append(_new_evo)
                acts.append(_act("evolve_follower", target="self"))
        return acts
    pending_cond = None  # 觸發標記前的條件前綴（連擊_2 入場曲…）
    # 線KK255：結晶/激奏替代形態標頭之後整段皆替代形態
    # 文字（倒數/謝幕曲召喚自己/策動），原僅標頭段被
    # pending_cond 抑制、倒數段把 pending 消耗掉後，謝幕
    # 曲段變無條件編入本體（月兔妖本體帶謝幕曲召喚自己
    # 無限重生，Nai 回放實測）。標頭後所有段強制
    # unsupported（sim 不執行），替代形態由 ALT_FORMS 建模。
    _alt_tail = False
    pending_once = False  # 線CN255：獨立段的每自己回合限1次子句
    _pending_applied = None  # 線H30：雙標頭複製段同套前綴條件
    choose_counter = 0
    last_cond = ("none", 0, "", ">=")
    # Step72/74：；否則，… 拆為反轉條件的獨立段（原兩邊同
    # 條件全執行）；Step74 擴充「，否則」與「；反之，」型態
    _segments = []
    for _trig, _seg in _split_segments(raw_text):
        _m = re.split(r"[；;。，,]\s*(?:否則\s*[，,]?\s*"
                      r"|反之\s*[，,：:]\s*)", _seg, maxsplit=1)
        if len(_m) == 2 and _m[0].strip() and _m[1].strip():
            _segments.append((_trig, _m[0]))
            _segments.append((_trig, "\x00ELSE\x00" + _m[1]))
        else:
            _segments.append((_trig, _seg))
    for _seg_idx, (trigger, segment) in enumerate(_segments):
        # 線KK255：替代形態尾段強制抑制（見 _alt_tail 註）
        _force_unsupported = _alt_tail
        if re.match(r"\s*(?:結晶|激奏)[_\s]*\d+", segment):
            _alt_tail = True
        # 線JT255：模式爆能轉全部段（10623310/10633310
        # 「爆能強化_N由原本的指定1個轉變為全部」）本身無
        # 動作，記錄段數供迴圈後把基礎 choose 群組改
        # enhance_below 選1、複製爆能群組 choose_pick=全選；
        # 原整段併入爆能條件、未爆能模式全不發動。
        if trigger == "fanfare" and (m := re.fullmatch(
                r"\s*爆能強化[_\s]*(\d+)\s*由原本的指定1個轉變為全部"
                r"[。；;]?\s*", segment)):
            _mode_enhance_tier = int(m.group(1))
            continue
        # Step25B 策動費用/可重複：費用 token（_split_segments 正規化）
        # 或段內「支付X點PP」；可重複句式自段落移除避免殘渣誤標。
        act_cost, act_repeatable = 0, False
        if m := re.search(r"\x00ACTCOST(\d+)\x00", segment):
            act_cost = int(m.group(1))
            segment = segment.replace(m.group(0), "")
        if trigger == "act":
            if not act_cost and (m := re.search(
                    r"(?:支付|消耗)(\d+)點PP", segment)):
                act_cost = int(m.group(1))
                segment = segment.replace(m.group(0), "", 1)
            # 線G19：不可重複策動含可重複策動子字串，原誤判
            # 可重複；先剔除否定句式再判定。
            segment = re.sub(r"[（(]?(?:不可重複策動|不可重複)[）)]?",
                             "", segment)
            if re.search(r"可重複策動|可多次策動|策動次數不限"
                         r"|每回合可策動多次|重複策動", segment):
                act_repeatable = True
                segment = re.sub(
                    r"[（(]?(?:可重複策動|可多次策動|策動次數不限"
                    r"|每回合可策動多次|重複策動)[）)]?", "", segment)
        act_fields = {}
        # 線JP255：僅自己回合子句/特徵進場過濾
        if "如果是自己的回合" in segment:
            act_fields["event_own_turn"] = True
            segment = re.sub(r"，如果是自己的回合，則會", "，", segment)
            segment = segment.replace("如果是自己的回合，則", "")
        if _tm := re.search(r"\x00TRAIT:([^\x00]+)\x00", segment):
            act_fields["event_filter_trait"] = _tm.group(1)
            segment = segment.replace(_tm.group(0), "")
        _strike_vs = ""
        if _m := re.search(r"\x00STRIKE:(leader|follower)\x00",
                           segment):
            _strike_vs = _m.group(1)
            segment = segment.replace(_m.group(0), "")
        if "\x00OTHER\x00" in segment:
            segment = segment.replace("\x00OTHER\x00", "")
            act_fields["event_other"] = True
        if _m := re.search(
                r"\x00EVTYPE:(countdown_amulet|follower|amulet)\x00",
                segment):
            segment = segment.replace(_m.group(0), "")
            act_fields["event_filter_type"] = _m.group(1)
        if act_cost:
            act_fields["act_cost"] = act_cost
        if act_repeatable:
            act_fields["act_repeatable"] = True
        # 線CN255：once_per_turn 子句原靜默丟棄（needs_llm
        # 亦不標），compiled 分支無限次觸發。「每個自己
        # 的回合僅限（發動）1次」與 sim 語意一致（敵回合
        # 不發動不消耗，Step184；紋章英文 once on each of
        # your turns，GameWith）→ 剝除並設 once_per_turn，
        # 獨立段子句以 pending 套至下一分支。無「自己」
        # 的「每回合僅限1次」/敵方回合版語意未定版，不
        # 臆測套用：標 needs_llm+partial 待人工覆寫。
        _once_ambig = False
        _pass_once = False
        _had_pending_once = pending_once
        _own_once = re.search(
            r"每(?:個)?自己(?:的)?回合(?:中)?僅?限(?:發動)?[1一]次",
            segment)
        if _own_once:
            _before = segment[:_own_once.start()]
            _after = segment[_own_once.end():]
            segment = segment.replace(_own_once.group(0), "", 1)
            segment = re.sub(r"[，,：:]{2,}", "，", segment)
            segment = segment.strip(" ，,：:")
            if not segment:
                pending_once = True
                continue
            if not _after.strip(" 。；;，,、：:") and \
                    "。" in _before and \
                    _before.split("。")[0].strip(" 。；;，,、：:"):
                # 子句在前段句號後、下一觸發標記前：屬下一
                # 分支（原誤套前段入場曲），改 pending 傳遞
                _pass_once = True
            else:
                act_fields["once_per_turn"] = True
        elif re.search(
                r"每(?:個)?(?:敵方|雙方)?回合(?:中)?僅?限"
                r"(?:發動)?[1一]次|每回合只能發動[1一]次",
                segment):
            _once_ambig = True
            if not re.sub(
                    r"每(?:個)?(?:敵方|雙方)?回合(?:中)?僅?限"
                    r"(?:發動)?[1一]次|每回合只能發動[1一]次",
                    "", segment).strip(" 。；;，,、：:"):
                needs_llm = True
                unparsed.append(segment.strip())
                continue
        if _had_pending_once:
            act_fields["once_per_turn"] = True
            pending_once = False
        if _pass_once:
            pending_once = True
        # Step72：未知「當…時」觸發安全抑制（原誤歸入場曲靜默執行）
        if trigger == "fanfare" and re.search(
                r"(?:^|[。；;])\s*(?:當|每當)[^。；;，,]{2,24}時\s*[，,]",
                segment):
            trigger = "unsupported"
        if segment.startswith("\x00ELSE\x00"):
            segment = segment[len("\x00ELSE\x00"):]
            _inv = {">=": "<", "<=": ">", ">": "<=", "<": ">="}
            if last_cond[0] == "threshold" and last_cond[3] in _inv:
                cond_type, cond_val, cond_metric = last_cond[:3]
                cond_op = _inv[last_cond[3]]
            else:
                cond_type, cond_val, cond_metric, cond_op = \
                    "unsupported", 0, "", ">="
        else:
            cond_type, cond_val, cond_metric, cond_op = \
                _segment_condition(segment)
            if _strike_vs and cond_type == "none":
                cond_type = ("strike_vs_leader"
                             if _strike_vs == "leader"
                             else "strike_vs_follower")
                cond_val = 1
        cond_card_name = (_condition_card_name(segment)
                          if cond_metric ==
                          "my_other_same_name_entered_count" else "")
        if cond_type != "none" and re.fullmatch(
                r"[\s。；;，,、]*(?:連擊|土之秘術|死靈術|證據|連携|融合"
                # 線H24：爆能/激奏/結晶/協作/信仰前綴原遺失，
                # 入場曲段變無條件免費執行（激奏/結晶應抑制）
                r"|爆能強化|激奏|結晶|協作|信仰)[_\s]*\d+"
                r"[\s。；;，,、]*|覺醒|(?:解放)?奧義(?:[_\s]*\d+)?",
                segment.strip()):
            pending_cond = (cond_type, cond_val, cond_metric, cond_op,
                            cond_card_name)
            if act_fields.get("once_per_turn"):
                pending_once = True  # 線CN255：跨條件前綴段保留
            continue
        # Step74：pending 條件（連擊_2 前綴）+ 段內另一條件
        # = 雙條件，原 pending 靜默遺失
        multi_cond = bool(pending_cond and cond_type != "none")
        if pending_cond and cond_type == "none":
            (cond_type, cond_val, cond_metric, cond_op,
             cond_card_name) = pending_cond
            _pending_applied = (segment, pending_cond)
        elif (_pending_applied and cond_type == "none"
              and segment == _pending_applied[0]):
            (cond_type, cond_val, cond_metric, cond_op,
             cond_card_name) = _pending_applied[1]
        else:
            _pending_applied = None
        pending_cond = None
        cond_fields = ({"condition_card_name": cond_card_name}
                       if cond_card_name else {})
        # Step74：雙條件（生命門檻且手牌門檻、連擊+門檻等）
        # 無法以單一 condition 承載，抑制並標記，不靜默丟棄
        # 第二條件。else 段條件已反轉，不重複判定。
        if not multi_cond and cond_type != "unsupported":
            multi_cond = _has_multiple_conditions(segment)
        if multi_cond:
            cond_type, cond_val, cond_metric, cond_op = \
                "unsupported", 0, "", ">="
            cond_fields = {}
        if _force_unsupported:
            # 線KK255：替代形態尾段不編入本體（見 _alt_tail）
            cond_type, cond_val, cond_metric, cond_op = \
                "unsupported", 0, "", ">="
            cond_fields = {}
        last_cond = (cond_type, cond_val, cond_metric, cond_op)
        # Step74：未知「…時，/…後，」觸發守衛（使用護符時、
        # 捨棄手牌時、對戰開始時等原誤歸 fanfare）。已知
        # condition 的門檻時句（敵方手牌為3張以下時、魔力
        # 增幅3次以上時）由 cond_type 非 none 豁免。
        _trig_m = re.match(r"\s*(?:當|每當)?([^。；;，,]{2,24}?)"
                           r"(?:時|後)\s*[，,]", segment)
        if trigger == "fanfare" and _trig_m and not re.search(
                r"以下|以上|為\d|沒有|增幅|覺醒|超進化狀態"
                r"|連擊|融合|連携|證據|信仰|協作|土之秘術|死靈術"
                r"|已進化|未進化|有土之印|有護符|有從者|有守護"
                r"|手牌中有|爆能強化", _trig_m.group(1)):
            trigger = "unsupported"

        # Step22 choose-one：拆選項為同 choose_group 的多個 branch，
        # sim 依局面價值選最佳選項（Step25B）；選項解析不全仍標記。
        option_texts = None
        _pre_choose = ""
        _random_pick = 0  # 線JS2b 隨機發動N個能力（random_group）
        if (m := re.search(r"選擇1個(敵方|自己的)從者[，,](.+)", segment)) \
                and "或" in m.group(2) and "使其獲得" not in segment:
            # Step72：選目標後二選一，其=所選從者，逐選項還原
            # 線D26：「給予其N點傷害或將其破壞」無逗號或原兩邊全執行
            _side = m.group(1)
            option_texts = [
                re.sub(r"將其(破壞|消滅|返回手牌)",
                       r"\1其", opt).replace(
                           "其", f"1個{_side}從者", 1)
                for opt in re.split(r"[，,]?或", m.group(2))]
        if not option_texts and (m := re.search(
                r"(?:選擇|破壞)1個(敵方|自己的)(從者|護符)或"
                r"1個(敵方|自己的)(從者|護符)(?:[，,]?(?:將其)?破壞)?",
                segment)):
            # 線D26：選目標類型二選一原只破壞從者、護符選項遺失
            option_texts = [f"破壞1個{m.group(1)}{m.group(2)}",
                            f"破壞1個{m.group(3)}{m.group(4)}"]
        if not option_texts and (m := re.search(
                r"(給予1個(?:自己的|敵方)從者)"
                r"([+\-]\d+/[+\-]\d+|【?(?:" + "|".join(_KEYWORD_ZH)
                + r")】?)或([+\-]\d+/[+\-]\d+|【?(?:"
                + "|".join(_KEYWORD_ZH) + r")】?)", segment)):
            # 線D26：增益/關鍵字二選一原全給或遺失第二選項
            option_texts = [m.group(1) + m.group(2),
                            m.group(1) + m.group(3)]
        _pick_m = re.search(
            r"(?:選擇|任選)(?:以下)?(\d+|[一二兩三四五])"
            r"(?:項|個模式|個效果|個)"
            # 線JO255：指定N個【模式】並發動（俯視的眼神）
            r"|指定(\d+)個模式", segment)
        choose_pick = _n(_pick_m.group(1) or _pick_m.group(2)) if _pick_m else 1
        choose_two = choose_pick > 1
        # Step74：選擇模式標頭（選擇1項：/任選2項：/從以下
        # 效果中選擇1個發動：等，原 choose_group=0 全執行）
        choose_header = bool(re.search(
            r"(?:選擇|任選)[^。；;：:]{0,16}?(?:項|模式|效果|發動|個)",
            segment))
        if not option_texts and (m := re.search(
                r"選擇1個(自己的|敵方)從者[，,]使其獲得"
                r"(" + "|".join(_KEYWORD_ZH) + r")或("
                + "|".join(_KEYWORD_ZH) + r")", segment)):
            # Step72：選關鍵字二選一（原兩關鍵字全給自身）
            option_texts = [f"給予1個{m.group(1)}從者{m.group(2)}",
                            f"給予1個{m.group(1)}從者{m.group(3)}"]
        if not option_texts and re.search(r"指定\d+個模式", segment) \
                and "（1）" in segment:
            # 線JO255：（1）…（2）…條列模式，原全執行/遺失
            _opts = [x.strip(" 。；;，,\n") for x in
                     re.split(r"（\d+）", segment)[1:]]
            _opts = [x for x in _opts if x]
            if len(_opts) >= 2:
                option_texts = _opts
                # 線JS2b/JT255B 聯集：模式前置/標頭後無條件效果
                # 皆保留；只剝「指定N個模式」句與開頭觸發標籤，
                # 不吞標頭前的捨棄等效果。
                _pre = re.split(r"（\d+）", segment)[0]
                _pre = re.sub(r"指定\d+個模式並發動該能力。?", "", _pre)
                _pre = re.sub(r"^\s*(?:入場曲|進化時|謝幕曲|策動|激奏|結晶)[：:]\s*。?", "", _pre)
                if _pre.strip(" 。；;，,"):
                    _pre_choose = _pre
        if not option_texts and (m := re.search(
                r"隨機發動(\d+)個能力", segment)) \
                and "（1）" in segment:
            # 線JS2b：下列能力中隨機發動N個（魔貓戲法土秘2隨機
            # 2/3，原3項全執行）；random_group 無放回抽N。
            _opts = [x.strip(" 。；;，,\n") for x in
                     re.split(r"（\d+）", segment)[1:]]
            _opts = [x for x in _opts if x]
            if len(_opts) >= 2:
                option_texts = _opts
                _random_pick = int(m.group(1))
        if ("選擇" in segment or "任選" in segment) \
                and not option_texts:
            # 線D26：選擇標頭前效果（抽1。選擇1項：…）原被
            # 標頭剝除吞掉；先記下，選項 branch 前另行發出
            _hm = re.search(r"(?:從(?:以下|下列)[^。；;：:]{0,12}?)?"
                            r"(?:選擇|任選)[^。；;：:]{0,16}?"
                            r"(?:項|模式|效果|發動|個)[^。；;：:]{0,6}?"
                            r"[：:。]", segment)
            if _hm and segment[:_hm.start()].strip(" 。；;，,"):
                _pre_choose = segment[:_hm.start()]
            body = re.sub(r"^[^：:]*?(?:選擇|任選)[^：:]*[：:]",
                          "", segment.strip())
            if body == segment.strip() and _hm:
                # 線D26：句號/逗號標頭（選擇1項。A。B／
                # 選擇1項，A或B）原兩選項全執行
                body = segment[_hm.end():]
            body = re.sub(r"^選擇1個(?:自己的|敵方)?從者[，,]", "選擇目標，", body) \
                if "；或" in body or ";或" in body else body
            # Step72：條列選項（•…。•…）與「從以下效果中選擇1個
            # 發動：A；B」原會全選項一起執行（靜默誤解析）
            # Step74：選擇1項：A、B。/任選2項：A、B、C 以、分隔，
            # 從以下效果中選擇1個發動：A。B。以。分隔
            _header_colon = choose_header and \
                ("：" in segment or ":" in segment)
            if "•" in body or "・" in body:
                body = re.sub(r"^[^•・]*(?:選擇|任選)[^•・]*?(?=[•・])",
                              "", body)
                parts = [p for p in re.split(r"[•・]", body)
                         if p.strip(" 。；;，,")]
            elif _header_colon and ("；" in body or ";" in body):
                # Step72：模式選項以；分隔（或僅在末項前）
                parts = re.split(r"[；;](?:或)?", body)
            elif _header_colon and "、" in body:
                parts = [re.sub(r"^或", "", p.strip())
                         for p in re.split(r"、", body)]
            elif _header_colon and "。" in body.strip(" 。"):
                parts = re.split(r"。", body)
            elif _header_colon and re.search(r"[／/]", body):
                # 線D26：斜線分隔選項原全執行（僅標 partial）
                parts = re.split(r"[／/]", body)
            elif "。" in body.strip(" 。") and "或" not in body:
                parts = re.split(r"。", body)
            else:
                parts = re.split(r"[；;]或|[，,]?或", body)
            parts = [p for p in parts if p.strip(" 。；;，,")]
            if len(parts) >= 2:
                option_texts = parts
        if not option_texts and "或" in segment \
                and "選擇" not in segment and "任選" not in segment:
            # 線D26：隱含二選一（A，或B／A或者B）原兩邊全執行
            # 且不標 needs_llm；兩邊皆可解析為動作才拆，
            # 避免融合素材名/條件中的「或」誤拆
            _parts = re.split(r"[，,]?或者|[，,]或", segment)
            if len(_parts) == 2 and all(
                    _extract_actions(_pp.strip(" 。；;，,"),
                                     token_stat_map)[0]
                    for _pp in _parts):
                option_texts = _parts
        if option_texts and _pre_choose:
            _pacts, _pllm = _extract_actions(
                _pre_choose.strip(" 。；;，,"), token_stat_map)
            _pacts = _cross_summon_retarget(_pacts, _pre_choose)
            if _pacts:
                branches.append({
                    "trigger": trigger, "condition_type": cond_type,
                    "condition_threshold": cond_val,
                    "condition_metric": cond_metric,
                    "condition_op": cond_op, "choose_group": 0,
                    "actions": _pacts, **cond_fields, **act_fields})
                if _pllm:
                    needs_llm = True
                    unparsed.append(_pre_choose.strip())
        if option_texts:
            choose_counter += 1
            # 線AY254：任選N項已由 choose_pick 承載，不再近似；
            # 選項數少於 N 表示拆分不完整，仍標 partial。
            # 線CN255：_once_ambig 併入（choose_two 無條件
            # 標記為 CN 基底舊行為，AY254 已精修，勿回退）。
            seg_llm = bool(multi_cond or _once_ambig
                           or (_random_pick
                               and len(option_texts) < _random_pick)
                           or (choose_two and not _random_pick
                               and len(option_texts) < choose_pick)
                           or cond_type == "unsupported"
                           or trigger == "unsupported")
            _group_start = len(branches)
            for opt in option_texts:
                opt = opt.strip(" 。；;，,")
                if opt.startswith("選擇目標"):
                    opt = "給予1個自己的從者" + opt[len("選擇目標，"):] \
                        if opt.startswith("選擇目標，") else opt
                    opt = re.sub(r"^給予1個自己的從者其", "給予1個自己的從者", opt)
                acts, opt_llm = _extract_actions(opt, token_stat_map)
                acts = _cross_summon_retarget(acts, opt)
                if not acts:
                    seg_llm = True
                    continue
                _grp_fields = (
                    {"choose_group": 0,
                     "random_group": choose_counter,
                     "random_pick": _random_pick}
                    if _random_pick else
                    {"choose_group": choose_counter,
                     "choose_pick": choose_pick})
                branches.append({
                    "trigger": trigger, "condition_type": cond_type,
                    "condition_threshold": cond_val,
                    "condition_metric": cond_metric, "condition_op": cond_op,
                    **_grp_fields, "actions": acts,
                    **cond_fields, **act_fields})
                seg_llm = seg_llm or opt_llm
            if seg_llm:
                # 選項不完整/其他未解析段落必須標記；
                # Step74：任一選項 partial/缺失時全群組標
                # partial，供 sim 抑制高風險 partial 群組
                needs_llm = True
                unparsed.append(segment.strip())
                for _br in branches[_group_start:]:
                    _br["partial"] = True
            continue

        acts, seg_llm = _extract_actions(segment, token_stat_map)
        # 線JV255：爆能「由原本的N次/張轉變為M次/張」取代
        # 基礎段（冰錐蜥蜴1次→3次、堅槍方陣1張→5張）原
        # enhance 段無動作被丟棄且標 needs_llm，爆能只剩
        # 附帶效果。合成 enhance 全量段＋基礎段 enhance_below。
        _tm = re.search(r"由原本的(\d+)(次|張)轉變為(\d+)\2", segment) \
            if cond_type == "enhance" else None
        if _tm:
            _base = [b for b in branches
                     if b.get("trigger") == "fanfare"
                     and b.get("condition_type") == "none"]
            if _base:
                import copy as _copy2
                _bacts = _copy2.deepcopy(_base[-1]["actions"])
                if _tm.group(2) == "次":
                    _synth = _bacts * int(_tm.group(3))
                else:
                    _synth = _bacts
                    for _a in _synth:
                        if _a.get("action_type") in (
                                "summon_follower", "add_to_hand"):
                            _a["secondary_value"] = int(_tm.group(3)) \
                                if _a["action_type"] == \
                                "summon_follower" else \
                                _a.get("secondary_value", 0)
                            if _a["action_type"] == "add_to_hand":
                                _a["value"] = int(_tm.group(3))
                acts = _synth + acts
                _base[-1]["condition_type"] = "enhance_below"
                _base[-1]["condition_threshold"] = cond_val
                seg_llm = False
        # 線JV255：代詞「使其」授予關鍵字原誤歸 self——
        # 同段指定增益（孤高鍛鍊）跟隨指定目標；爆能段
        # （搬遷工房）跟隨基礎段召喚體。
        for _a in acts:
            if _a.get("action_type") == "gain_keyword" and \
                    _a.get("target") == "self" and \
                    "使其" in segment:
                _chosen = [x.get("target") for x in acts
                           if str(x.get("target", "")).startswith(
                               "chosen_")]
                if _chosen:
                    _a["target"] = _chosen[0]
                elif cond_type == "enhance" and any(
                        x.get("action_type") == "summon_follower"
                        for b in branches for x in b["actions"]):
                    _a["target"] = "just_summoned_all"
        acts = _cross_summon_retarget(acts, segment)
        if "\x00REPEATFANFARE\x00" in segment:
            # 線JP255：進化時重發入場曲（先識的聖職者/赤符）
            _fan = [b for b in branches if b.get("trigger") == "fanfare"]
            if _fan:
                import copy as _copy
                acts = _copy.deepcopy(_fan[-1]["actions"])
                seg_llm = False
            else:
                seg_llm = True
        # 線JP255：抽取卡費用傷害須在 tutor 後結算
        if any(a.get("value_source") == "last_drawn_cost" for a in acts) and \
                any(a.get("action_type") == "tutor" for a in acts):
            acts.sort(key=lambda a: 0 if a.get("action_type") == "tutor" else 1)
        if multi_cond or _once_ambig:
            seg_llm = True
        if choose_header and ("：" in segment or ":" in segment
                              or "模式" in segment):
            # 選擇模式但拆不出 >=2 選項，不臆測全執行
            seg_llm = True
            cond_type = "unsupported"
        if re.search(r"(?:捨棄|棄置)(?:手牌中)?(?:費用|攻擊力|生命值)"
                     r"(?:最高|最低)的", segment):
            # Step74：捨棄 filter 無法正確建模時抑制收益
            # branch（原捨棄段消失、收益免費）
            seg_llm = True
            cond_type = "unsupported"
        # Step22/70: 未知「若…」條件守衛——已知 condition 已由
        # _segment_condition 覆蓋；未覆蓋者標 needs_llm 且
        # condition=unsupported，sim 不無條件執行 partial。
        # 攻擊力/生命值過濾是目標過濾非條件，不抑制。
        if cond_type == "none" and re.search(
                r"(?:若|如果)[^。；;]{0,24}?(?:，|,)", segment) and \
                not re.search(r"(?:若|如果)[^。；;，,]{0,12}?"
                              r"(?:攻擊力|生命值)(?:為)?\d+(?:以下|以上)",
                              segment):
            seg_llm = True
            cond_type = "unsupported"
        if cond_type == "unsupported" or trigger == "unsupported":
            seg_llm = True
        # 純關鍵字/土印/常駐限制段：無動作且無複雜語意，不算未解析
        residue = re.sub(r"【?(?:" + "|".join(_KEYWORD_ZH) + r"|土之印)】?",
                         "", segment)
        for pat, _name in _STATIC_FLAGS:
            residue = re.sub(pat, "", residue)
        # 線A19：不能進化為 static flag 段，非未解析
        # 線H22：「不能超進化」原誤作不能進化，普通進化
        # 一併被擋；只剝「不能進化」，不能超進化留 residue
        # 標 needs_llm（sim 無此旗標，不臆測）
        residue = re.sub(_CANNOT_EVO_SELF, "", residue)
        # 線JO255：【倒數_N】由 sim _card_countdown 讀卡文，
        # 純倒數段非未解析（傳家皇冠等）
        residue = re.sub(r"倒數_\d+", "", residue)
        residue = residue.strip(" \t\r\n。；;，,、")  # 線JO/JP255：換行殘渣原誤標純關鍵字段
        if acts:
            # Step74：seg_llm 的 branch 加 partial 標記，
            # 供模擬器抑制高風險 partial（純收益白嫖/代價無收益）
            _partial = {"partial": True} if seg_llm else {}
            branches.append({"trigger": trigger,
                             "condition_type": cond_type,
                             "condition_threshold": cond_val,
                             "condition_metric": cond_metric,
                             "condition_op": cond_op,
                             "choose_group": 0,
                             "actions": acts, **cond_fields,
                             **act_fields, **_partial})
            if seg_llm:
                needs_llm = True
                unparsed.append(segment.strip())
        elif residue:
            needs_llm = True
            unparsed.append(segment.strip())
    # 線JT255：模式爆能轉全部——基礎 choose 群組改
    # enhance_below（未爆能選1），複製同群組為爆能群組
    # choose_pick=選項數（爆能全執行，sim choose_pick>=
    # 候選數全取）。未切段的併入形（choose 分支已帶
    # enhance 條件）以 raw_text 句式回退判定。
    if _mode_enhance_tier is None and (m := re.search(
            r"爆能強化[_\s]*(\d+)[】]?\s*由原本的指定1個轉變為全部",
            raw_text)):
        _mode_enhance_tier = int(m.group(1))
    if _mode_enhance_tier is not None:
        import copy as _copy_mode
        _groups = {}
        for _br in branches:
            if (_br.get("trigger") == "fanfare"
                    and int(_br.get("choose_group", 0)) > 0
                    and _br.get("condition_type") in (
                        "none", "enhance")):
                _groups.setdefault(
                    int(_br["choose_group"]), []).append(_br)
        if not _groups:
            needs_llm = True
            unparsed.append(
                f"爆能強化_{_mode_enhance_tier}"
                "由原本的指定1個轉變為全部")
        for _grp, _members in _groups.items():
            choose_counter += 1
            _dupes = []
            for _br in _members:
                _br["condition_type"] = "enhance_below"
                _br["condition_threshold"] = _mode_enhance_tier
                _br["choose_pick"] = 1
                _dupe = _copy_mode.deepcopy(_br)
                _dupe["condition_type"] = "enhance"
                _dupe["condition_threshold"] = _mode_enhance_tier
                _dupe["choose_group"] = choose_counter
                _dupe["choose_pick"] = len(_members)
                _dupes.append(_dupe)
            _insert_at = max(branches.index(_br)
                             for _br in _members) + 1
            branches[_insert_at:_insert_at] = _dupes
    # 線JR255：爆能「改為」型（官方「ではなく」/cht「改為」）
    # 基礎段與爆能段互斥：爆能段數值為全量取代值，基礎段
    # 改 enhance_below 單段結算。舊版基礎 none + 爆能全量
    # 兩段全執行（如抽1+爆能改為抽3=抽4、天劍1+2分段
    # 誤殺第二目標）。僅 fanfare 基礎段；「額外/再發動」
    # 無改為字樣不受影響。
    _replace_tiers = [int(m.group(1)) for m in re.finditer(
        r"爆能強化[_\s]*(\d+)\s*[：:]?\s*改為", raw_text)]
    if _replace_tiers:
        _tier = min(_replace_tiers)
        for _br in branches:
            if (_br.get("trigger") == "fanfare"
                    and _br.get("condition_type") == "none"
                    and not _br.get("choose_group")):
                _br["condition_type"] = "enhance_below"
                _br["condition_threshold"] = _tier
    if pending_once:
        # 線CN255：once 子句無後續分支可套，不靜默丟棄
        needs_llm = True
        unparsed.append("每個自己的回合僅限1次")
    # Step74 防禦驗證器：長技能文字卻無 branches/keywords/
    # static flags/is_sigil 且未標 needs_llm，必是整段靜默
    # 遺失，強制標記並記錄 unparsed。
    if len(raw_text) > 40 and not branches and not keywords \
            and not any(static_flags.values()) and not is_sigil \
            and not needs_llm:
        needs_llm = True
        unparsed.append(raw_text.strip())
    # Step74：紋章本體判定（【紋章】標記或卡名含紋章）；
    # 「獲得紋章」是賦予效果非本體，不在此標記。
    is_emblem = ("【紋章】" in raw_text
                 or "紋章" in (card_name or ""))
    return {"target_mode": target_mode, "keywords": keywords,
            "is_earth_sigil": is_sigil, "is_emblem": is_emblem,
            **({"fusion_target": fusion_target}
               if fusion_target else {}),
            **({"fusion_target_names": fusion_target_names}
               if fusion_target_names else {}),
            **({"unusable": True} if unusable else {}),
            "branches": branches,
            **static_flags,
            # Step75：不能進化旗標（原只標 needs_llm，sim 無從擋）
            "cannot_evolve": bool(re.search(
                _CANNOT_EVO_SELF, raw_text)),
            "needs_llm": needs_llm, "unparsed_segments": unparsed}


def compile_card_rule_based(card: dict, token_stat_map=None) -> dict:
    """以卡片 dict 編譯：skill_text 主文 + evo_skill_text 進化分支。"""
    skill = card.get("skill_text")
    skill = skill.strip() if isinstance(skill, str) else ""
    evo = card.get("evo_skill_text")
    evo = evo.strip() if isinstance(evo, str) else ""
    if skill or evo:
        compiled = compile_with_local_heuristic(
            skill, card_name=card.get("name", ""),
            card_type=card.get("type", ""),
            token_stat_map=token_stat_map)
        if evo and evo != skill:
            evo_compiled = compile_with_local_heuristic(
                evo, token_stat_map=token_stat_map)
            # Step75 F1：進化形態常駐關鍵字/靜態旗標不再丟棄，
            # 存 evo_* 供 sim 進化時套用（原守護/必殺靜默消失）
            compiled["evo_keywords"] = list(
                evo_compiled.get("keywords") or [])
            for _flag in ("untargetable", "light_rune", "immune_damage",
                          "cannot_attack", "double_attack",
                          "cannot_be_attacked",
                          "cannot_be_destroyed_by_effects",
                          "must_be_targeted"):
                if evo_compiled.get(_flag):
                    compiled["evo_" + _flag] = True
            if evo_compiled.get("cannot_evolve"):
                compiled["cannot_evolve"] = True
            # Step75 F7：choose_group 偏移防與本體組碰撞（原
            # 兩組各選1變4選1）
            _offset = max([int(b.get("choose_group", 0))
                           for b in compiled["branches"]] + [0])
            for br in evo_compiled["branches"]:
                br = dict(br)
                if int(br.get("choose_group", 0)) > 0:
                    br["choose_group"] = \
                        int(br["choose_group"]) + _offset
                if br["trigger"] == "fanfare":
                    br = {**br, "trigger": "evolve"}
                elif br["trigger"] not in ("evolve", "super_evolve"):
                    # Step75 F2：進化形態的謝幕曲/攻擊時等只在
                    # 已進化時生效（原未進化死亡也觸發）
                    br["evolved_only"] = True
                if br not in compiled["branches"]:
                    compiled["branches"].append(br)
            compiled["needs_llm"] = (compiled["needs_llm"]
                                     or evo_compiled["needs_llm"])
            compiled["unparsed_segments"] += \
                evo_compiled["unparsed_segments"]
        return compiled
    raw = card.get("raw_text", "")
    return compile_with_local_heuristic(
        raw if isinstance(raw, str) else "",
        card_name=card.get("name", ""),
        card_type=card.get("type", ""),
        token_stat_map=token_stat_map)


def effects_coverage(cards, latest_packs: int = 6) -> dict:
    """規則式編譯覆蓋率統計（純函式）。

    cards 為 dict 或 iterable；以 compile_card_rule_based 重算，
    回傳總數/有技能文字數/完全解析/needs_llm 與覆蓋率。
    Step34A：預設只計最新 6 彈（select_compile_scope），
    舊彈計 skipped_old_pack 不進分母、不誤標 needs_llm；
    latest_packs<=0 計全部。覆蓋率分母為範圍內有技能文字
    的卡（白板不計）。
    """
    items = _scope_items(cards)
    values = [c for _cid, c in items]
    scope = select_compile_scope(cards, latest_packs)
    # Step26A：以卡池本身建 token 表，具名召喚覆蓋率不低估
    token_stat_map, _amb = build_token_stat_map(values)
    with_text = fully = needs = skipped = skipped_text = 0
    manual = 0
    _overrides = load_overrides()
    for cid, card in items:
        text = (card.get("skill_text") or card.get("evo_skill_text")
                or card.get("raw_text") or "").strip()
        if cid in scope["skipped_ids"]:
            skipped += 1
            skipped_text += bool(text)
            continue
        if not text:
            continue
        with_text += 1
        _comp = apply_manual_override(
            card, compile_card_rule_based(card, token_stat_map),
            _overrides)
        manual += bool(_comp.get("manual_override"))
        if _comp["needs_llm"]:
            needs += 1
        else:
            fully += 1
    return {"total": len(values), "with_text": with_text,
            "fully_parsed": fully, "needs_llm": needs,
            "no_text": len(values) - with_text - skipped_text,
            "skipped_old_pack": skipped, "manual_override": manual,
            "scope_method": scope["method"],
            "selected_set_ids": scope["selected_set_ids"],
            "coverage": (fully / with_text) if with_text else 1.0}


def format_coverage_summary(cov: dict) -> list:
    """覆蓋率統計列（Step 7，純函式）：完整解析/needs_llm/無技能。

    batch 結束時印在最後，避免被進度輸出捲走（實機截圖只見
    「成功 993 張」未見覆蓋率）。
    """
    total = cov.get("total", 0) or 0

    def pct(n):
        return f"{(n / total * 100 if total else 0):.1f}%"

    return [
        f"[Compiler] 覆蓋率統計（共 {total} 張）:",
        f"[Compiler]   完整解析: {cov.get('fully_parsed', 0)} 張 "
        f"({pct(cov.get('fully_parsed', 0))})",
        f"[Compiler]   needs_llm（待 LLM 補強）: "
        f"{cov.get('needs_llm', 0)} 張 ({pct(cov.get('needs_llm', 0))})",
        f"[Compiler]   無技能文字: {cov.get('no_text', 0)} 張 "
        f"({pct(cov.get('no_text', 0))})",
        f"[Compiler]   有技能文字覆蓋率: "
        f"{cov.get('fully_parsed', 0)}/{cov.get('with_text', 0)} "
        f"({cov.get('coverage', 0):.1%})",
    ] + ([f"[Compiler]   舊彈跳過（skipped_old_pack，"
           f"不計 needs_llm）: {cov.get('skipped_old_pack', 0)} 張"]
          if cov.get("skipped_old_pack") else [])


_AUDIT_CATEGORIES = (
    ("條件", ("若", "如果", "原始消費", "信仰", "奧義", "爆能強化",
              "激奏", "結晶")),
    ("入場/謝幕", ("入場曲", "進入戰場", "謝幕曲", "被破壞時", "離場")),
    ("進化", ("進化", "超進化")),
    ("召喚/生成", ("召喚", "加入手牌", "檢索", "複製")),
    ("護符/紋章", ("護符", "紋章", "策動", "證據")),
    ("目標/過濾", ("選擇", "指定", "隨機", "全體", "其他從者",
                   "攻擊力為", "生命值為")),
    ("關鍵字/常駐", ("護盾", "障壁", "光紋", "不能", "不會", "移除",
                     "失去")),
    ("回合/攻擊觸發", ("回合開始", "回合結束", "攻擊時", "被攻擊",
                       "受到傷害", "使用法術", "抽牌時")),
)


def _audit_category(text: str) -> str:
    for name, markers in _AUDIT_CATEGORIES:
        if any(marker in text for marker in markers):
            return name
    return "其他"


def effects_audit(cards, latest_packs: int = 6) -> dict:
    """Step70 最新彈效果編譯稽核（純函式）。

    以目前規則式編譯器重算 compile 範圍，逐 card_set_id 統計
    有文字/完整解析/needs_llm，並彙總 trigger、condition、
    action 分布與未解析段落類別。partial 表示 needs_llm 卡仍
    有可執行 actions；unsupported 表示未知條件/觸發已被安全
    抑制、不會無條件誤觸。真實覆蓋率以 Nai 本機重新 crawl
    後的 cards.json 為準，本函式不捏造卡池資料。
    """
    from collections import Counter

    items = _scope_items(cards)
    values = [c for _cid, c in items]
    scope = select_compile_scope(cards, latest_packs)
    token_stat_map, _amb = build_token_stat_map(values)
    by_set = {}
    triggers, conditions, actions = Counter(), Counter(), Counter()
    unparsed_categories = Counter()
    with_text = fully = needs = partial = no_actions = 0
    unsupported_branches = 0
    manual = 0
    _overrides = load_overrides()
    for cid, card in items:
        if cid in scope["skipped_ids"]:
            continue
        text = " ".join(
            str(card.get(k) or "").strip()
            for k in ("skill_text", "evo_skill_text", "raw_text")).strip()
        if not text:
            continue
        set_id = _card_set_key(card) or "(unknown)"
        row = by_set.setdefault(set_id, {
            "with_text": 0, "fully_parsed": 0, "needs_llm": 0})
        compiled = apply_manual_override(
            card, compile_card_rule_based(card, token_stat_map),
            _overrides)
        manual += bool(compiled.get("manual_override"))
        with_text += 1
        row["with_text"] += 1
        card_actions = []
        for br in compiled.get("branches", []):
            triggers[br.get("trigger", "")] += 1
            conditions[br.get("condition_type", "")] += 1
            if br.get("trigger") == "unsupported" or \
                    br.get("condition_type") == "unsupported":
                unsupported_branches += 1
            for act in br.get("actions", []):
                actions[act.get("action_type", "")] += 1
                card_actions.append(act)
        if compiled.get("needs_llm"):
            needs += 1
            row["needs_llm"] += 1
            if card_actions:
                partial += 1
            else:
                no_actions += 1
            segments = compiled.get("unparsed_segments") or [text]
            for segment in segments:
                unparsed_categories[_audit_category(segment)] += 1
        else:
            fully += 1
            row["fully_parsed"] += 1
    for row in by_set.values():
        row["coverage"] = (row["fully_parsed"] / row["with_text"]
                           if row["with_text"] else 1.0)
    return {
        "total": len(values),
        "with_text": with_text,
        "fully_parsed": fully,
        "needs_llm": needs,
        "coverage": fully / with_text if with_text else 1.0,
        "scope_method": scope["method"],
        "selected_set_ids": scope["selected_set_ids"],
        "by_set": by_set,
        "trigger_dist": dict(triggers.most_common()),
        "condition_dist": dict(conditions.most_common()),
        "action_dist": dict(actions.most_common()),
        "unparsed_categories": dict(unparsed_categories.most_common()),
        "needs_llm_partial_actions": partial,
        "needs_llm_no_actions": no_actions,
        "unsupported_branches": unsupported_branches,
        "manual_override": manual,
        "core_override": override_coverage(_overrides, cards=values),
    }


def format_effects_audit(audit: dict) -> str:
    """effects_audit 的人類可讀報告（純函式）。"""
    lines = [
        "最新彈卡牌效果編譯稽核",
        f"範圍 method={audit.get('scope_method', '')}；"
        f"selected card_set_id={', '.join(audit.get('selected_set_ids') or []) or '(未篩選)'}",
        f"有技能文字 {audit.get('with_text', 0)} 張；"
        f"完整解析 {audit.get('fully_parsed', 0)} 張；"
        f"needs_llm {audit.get('needs_llm', 0)} 張；"
        f"覆蓋率 {audit.get('coverage', 0):.1%}",
        f"needs_llm 中仍有 partial actions {audit.get('needs_llm_partial_actions', 0)} 張；"
        f"無 actions {audit.get('needs_llm_no_actions', 0)} 張；"
        f"未知條件/觸發安全抑制 branch {audit.get('unsupported_branches', 0)} 個",
        f"人工覆寫（Step79，優先於自動解析）{audit.get('manual_override', 0)} 張；"
        f"主流核心卡覆寫覆蓋 "
        f"{len((audit.get('core_override') or {}).get('covered') or [])}/"
        f"{(audit.get('core_override') or {}).get('core_total', 0)} 種"
        f"（{(audit.get('core_override') or {}).get('coverage', 0):.1%}），"
        "未覆寫核心卡仍靠自動解析、待逐張人工補齊",
        "",
        "逐彈覆蓋（card_set_id: 完整/有文字 = 覆蓋率，needs_llm）:",
    ]
    by_set = audit.get("by_set") or {}
    if by_set:
        for set_id in sorted(by_set, reverse=True):
            row = by_set[set_id]
            lines.append(
                f"- {set_id}: {row['fully_parsed']}/{row['with_text']} "
                f"= {row['coverage']:.1%}，needs_llm {row['needs_llm']}")
    else:
        lines.append("- （無有技能文字的卡片）")
    lines += [
        "",
        f"未解析類別: {audit.get('unparsed_categories') or {}}",
        f"trigger 分布: {audit.get('trigger_dist') or {}}",
        f"condition 分布: {audit.get('condition_dist') or {}}",
        f"action 分布: {audit.get('action_dist') or {}}",
        "",
        "說明：覆蓋率只表示規則式編譯未標 needs_llm；近似語意"
        "（計數器、最佳目標、生成卡身材等）仍須看 STEP70_REPORT。",
        "逐卡未解析段落見同目錄 needs_llm_report.txt。",
    ]
    return "\n".join(lines) + "\n"


# Step34B：compile 後逐卡 needs_llm 清單，與 cards.json 同在 data/。
# Nai 指示：只列最新 6 彈卡包，舊彈不列；與 compile 卡包篩選
# 共用 latest_card_set_ids，確保兩邊範圍一致。
NEEDS_LLM_REPORT_PATH = os.path.join(
    os.path.dirname(CARDS_DB_PATH), "needs_llm_report.txt")
EFFECTS_AUDIT_REPORT_PATH = os.path.join(
    os.path.dirname(CARDS_DB_PATH), "effects_audit_report.txt")
# Step74：爬蟲資料驗證報告（欄位完整/卡包篩選/重複/缺漏）
DATA_VALIDATION_REPORT_PATH = os.path.join(
    os.path.dirname(CARDS_DB_PATH), "data_validation_report.txt")
LATEST_SET_COUNT = 6


def _collapse_ws(text) -> str:
    return " ".join(str(text or "").replace("\x00", " ").split())


def _card_set_key(card) -> str:
    value = card.get("card_set_id") if isinstance(card, dict) else None
    return "" if value is None else str(value).strip()


def latest_card_set_ids(cards, limit: int = LATEST_SET_COUNT) -> list:
    """卡池中最新 limit 彈的 card_set_id（純函式，新到舊）。

    card_set_id 隨卡包遞增（WB API，如 10001、10002…），取
    相異值最大 limit 個；數字以數值序、非數字以字串序排在
    數字之後。卡池全無 card_set_id（舊/種子資料）回空清單，
    呼叫端據此不篩選並明示。compile 卡包篩選與 needs_llm
    清單共用此函式，避免範圍漂移。
    """
    values = cards.values() if isinstance(cards, dict) else (cards or [])
    keys = {_card_set_key(c) for c in values if isinstance(c, dict)}
    keys.discard("")

    def sort_key(key):
        digits = key[1:] if key.startswith("-") else key
        return (1, int(key), "") if digits.isdigit() else (0, 0, key)

    return sorted(keys, key=sort_key, reverse=True)[:max(0, int(limit))]


def needs_llm_entries(cards, set_limit: int = LATEST_SET_COUNT) -> list:
    """逐卡 needs_llm 清單（純函式）：[{id, name, card_set_id,
    unparsed_segments, raw_text}]，依 id 排序（數字 id 數值序、
    其餘字串序在後）。

    只列 compile 範圍內且確屬最新彈的卡片（Step35A：以
    select_compile_scope 為準）。原 Step34B 只比對
    latest_card_set_ids 最大 6 彈，rotation 矛盾改以
    is_include_rotation 篩選時會漏列實際編譯的 rotation
    卡、甚至列出已被跳過的最大 6 彈；無 card_set_id 但
    rotation/前綴推定屬最新彈者亦漏列。維持 Step34B 原意：
    卡包不明（unknown，雖照常編譯）與被連結的舊彈 token
    不列，舊彈（skipped）不列。
    set_limit<=0/None = 全部卡包（同 select_compile_scope）。
    判定優先序：卡片頂層 needs_llm（compile 寫入）-> effects_v2
    內 needs_llm -> 皆缺時以規則式重算（舊 cards.json）。無技能
    文字者不列（頂層旗標可能是舊殘留）。未解析段落取
    effects_v2.unparsed_segments（去重保序）；重算時取重算結果。
    """
    if isinstance(cards, dict):
        items = list(cards.items())
    else:
        items = [(c.get("id") or c.get("card_id") or "", c)
                 for c in (cards or []) if isinstance(c, dict)]
    scope = select_compile_scope(cards, set_limit)
    compile_ids = scope["compile_ids"]
    selected_sets = set(scope["selected_set_ids"])
    entries, token_stat_map = [], None
    for cid, card in items:
        if not isinstance(card, dict):
            continue
        if str(cid) not in compile_ids:
            continue  # 範圍外舊彈不列（Nai：只列最新 6 彈）
        if scope["method"] == "card_set_id" \
                and str(cid) in scope["unknown_ids"]:
            continue  # 卡包不明不列（Step34B 原意，雖照常編譯；
            # unknown_all 時全卡皆 unknown，須全列）
        set_id = _card_set_key(card)
        if set_id and selected_sets and set_id not in selected_sets:
            continue  # 連結入編譯的舊彈 token 不列
        raw_text = _collapse_ws(
            card.get("skill_text") or card.get("raw_text")
            or card.get("evo_skill_text"))
        if not raw_text:
            continue
        compiled = card.get("effects_v2")
        compiled = compiled if isinstance(compiled, dict) else {}
        if "needs_llm" in card:
            needs = bool(card["needs_llm"])
        elif "needs_llm" in compiled:
            needs = bool(compiled["needs_llm"])
        else:
            if token_stat_map is None:
                token_stat_map, _amb = build_token_stat_map(
                    [c for _i, c in items if isinstance(c, dict)])
            compiled = compile_card_rule_based(card, token_stat_map)
            needs = bool(compiled.get("needs_llm"))
        if not needs:
            continue
        unparsed = []
        for seg in compiled.get("unparsed_segments") or []:
            seg = _collapse_ws(seg)
            if seg and seg not in unparsed:
                unparsed.append(seg)
        entries.append({
            "id": str(card.get("id") or cid or ""),
            "name": _collapse_ws(card.get("name")) or "（未命名）",
            "card_set_id": _card_set_key(card),
            "unparsed_segments": unparsed,
            "raw_text": raw_text,
        })

    def sort_key(entry):
        cid = entry["id"]
        return (0, int(cid), "") if cid.isdigit() else (1, 0, cid)

    return sorted(entries, key=sort_key)


def format_needs_llm_report(cards) -> str:
    """needs_llm 逐卡清單文字（純函式）：卡名/id/未解析段落。

    無未解析段落記錄（例如具名 token 身材未知、LLM 編譯結果
    未附段落）時附原文，仍可定位待補強處，不臆測段落。
    """
    scope = select_compile_scope(cards, LATEST_SET_COUNT)
    return _format_needs_llm_entries(
        needs_llm_entries(cards), scope["selected_set_ids"],
        scope=scope)


def _format_needs_llm_entries(entries, allowed_sets=None,
                              scope=None) -> str:
    lines = [f"needs_llm 逐卡清單（共 {len(entries)} 張）",
             "來源：compile 後卡片資料庫；每張列卡名/id/未解析段落。"]
    method = (scope or {}).get("method", "")
    if method == "unknown_all":
        lines.append("範圍：卡表無 card_set_id 資訊，未篩選卡包。")
    elif method and method != "card_set_id":
        # Step35A：非 card_set_id 篩選（rotation 矛盾/無彈號/
        # 未篩選）表頭明示 method 與推定說明，不假稱最新 N 彈
        lines.append(
            f"範圍：依 compile 篩選（method={method}）："
            f"{scope.get('note', '')}；範圍外舊彈不列。")
    elif allowed_sets:
        lines.append(
            f"範圍：最新 {len(allowed_sets)} 彈卡包"
            f"（card_set_id：{', '.join(allowed_sets)}），舊彈不列。")
    else:
        lines.append("範圍：卡表無 card_set_id 資訊，未篩選卡包。")
    if not entries:
        lines.append("（無 needs_llm 卡片）")
    for entry in entries:
        lines += ["", f"卡名：{entry['name']}",
                  f"id：{entry['id'] or '（未知）'}"]
        if entry.get("card_set_id"):
            lines.append(f"卡包（card_set_id）：{entry['card_set_id']}")
        lines.append("未解析段落：")
        if entry["unparsed_segments"]:
            lines += [f"  - {seg}" for seg in entry["unparsed_segments"]]
        else:
            lines.append(
                f"  - （無未解析段落記錄）原文：{entry['raw_text']}")
    return "\n".join(lines) + "\n"


def write_needs_llm_report(cards, path=None) -> tuple:
    """寫出 data/needs_llm_report.txt，回 (路徑, needs_llm 張數)。

    path 可注入供測試；父目錄不存在時建立。寫入失敗拋 OSError
    由呼叫端決定是否降級（batch 端僅警告，不推翻 compile 結果）。
    """
    path = path or NEEDS_LLM_REPORT_PATH
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    entries = needs_llm_entries(cards)
    scope = select_compile_scope(cards, LATEST_SET_COUNT)
    with open(path, "w", encoding="utf-8") as f:
        f.write(_format_needs_llm_entries(
            entries, scope["selected_set_ids"], scope=scope))
    return path, len(entries)


def write_effects_audit_report(cards, path=None) -> tuple:
    """寫出 data/effects_audit_report.txt，回 (路徑, audit dict)。"""
    path = path or EFFECTS_AUDIT_REPORT_PATH
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    audit = effects_audit(cards, LATEST_SET_COUNT)
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_effects_audit(audit))
    return path, audit


def write_data_validation_report(cards, path=None) -> tuple:
    """寫出 data/data_validation_report.txt（Step74 爬蟲驗證）。

    回 (路徑, result dict)。驗證模組缺席/失敗拋例外由呼叫端
    降級警告，不推翻 compile 結果。
    """
    from data_validation import (format_data_validation_report,
                                 validate_card_pool)
    path = path or DATA_VALIDATION_REPORT_PATH
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    result = validate_card_pool(cards, latest_packs=LATEST_SET_COUNT)
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_data_validation_report(result))
    return path, result


def _emit_needs_llm_report(cards_db):
    """batch 成功（含無待編譯）後寫清單/稽核並印路徑/張數。

    清單為輔助產物：寫入失敗只印警告，不使已存檔的 compile
    結果變失敗。
    """
    try:
        path, count = write_needs_llm_report(cards_db)
    except OSError as e:
        print(f"[Compiler] 警告：needs_llm 清單寫入失敗（{e}），"
              "卡片編譯結果不受影響。")
        return
    print(f"[Compiler] needs_llm 逐卡清單：{count} 張 -> {path}")
    try:
        audit_path, audit = write_effects_audit_report(cards_db)
    except OSError as e:
        print(f"[Compiler] 警告：effects 稽核報告寫入失敗（{e}），"
              "卡片編譯結果不受影響。")
        return
    print("[Compiler] 最新彈效果稽核："
          f"{audit['fully_parsed']}/{audit['with_text']} "
          f"({audit['coverage']:.1%})，needs_llm "
          f"{audit['needs_llm']} -> {audit_path}")
    try:
        dv_path, dv = write_data_validation_report(cards_db)
    except Exception as e:  # 驗證為輔助產物，失敗不推翻 compile
        print(f"[Compiler] 警告：資料驗證報告寫入失敗（{e}），"
              "卡片編譯結果不受影響。")
        return
    print("[Compiler] 爬蟲資料驗證："
          f"錯誤 {dv.get('counts', {}).get('errors', 0)}、"
          f"警告 {dv.get('counts', {}).get('warnings', 0)} -> {dv_path}")



# Step34A：效果編譯只做最新 6 彈（Nai 指示）。
# 篩選推定方式（明示，依序）：
# 1. card_set_id 存在：數值越大越新（WB API 遞增，如
#    10001、10002…），取相異值最大 latest_n 個（與
#    needs_llm 清單共用 latest_card_set_ids，範圍一致）。
#    若 is_include_rotation 與此矛盾（rotation 卡全不在
#    選中彈、且 rotation 彈數 <= latest_n），改以
#    is_include_rotation 為準並標 method 明示，不硬套。
# 2. 個別卡缺 card_set_id：先以卡池內 (card_id, card_set_id)
#    對照學習 id 前綴->彈對應（一致率 >=95% 才用）推定；
#    再看 is_include_rotation；皆無資訊者照常編譯並列
#    unknown（不假裝知道它屬於舊彈而跳過）。
# 3. 全卡池無 card_set_id：以 is_include_rotation 篩選；
#    連 rotation 欄位都沒有則全部編譯並明示未篩選。
# 衍生物（is_token）若被選中彈卡片以 related/specific/
# original 連結，即使其 card_set_id 為舊彈亦編譯（最新彈
# 召喚的 token 效果需正確）；token 身材表仍由全卡池建立
# （只用身材/關鍵字，不編譯舊彈效果）。
# 舊彈卡：保留身材/費用/關鍵字，effects 清空並標
# skipped_old_pack，needs_llm=False（勿誤標待 LLM）。


def _scope_items(cards):
    if isinstance(cards, dict):
        return [(str(cid), c) for cid, c in cards.items()
                if isinstance(c, dict)]
    return [(str(c.get("id") or c.get("card_id") or i), c)
            for i, c in enumerate(cards or [])
            if isinstance(c, dict)]


def _learn_id_prefix_sets(items):
    """由 (card_id, card_set_id) 對照學習 id 切片->彈對應。

    回 (slice, {prefix: set_id}) 或 None。一致率（每前綴多數
    彈佔比）>=95%、相異前綴 >=2 才採用，避免臆測編碼。
    """
    pairs = [(cid, _card_set_key(c)) for cid, c in items
             if cid.isdigit() and len(cid) >= 6 and _card_set_key(c)]
    if len(pairs) < 10:
        return None
    best = None
    for sl in ((1, 3), (2, 4), (0, 2), (1, 4), (2, 5), (0, 3)):
        groups = {}
        for cid, set_id in pairs:
            groups.setdefault(cid[sl[0]:sl[1]], []).append(set_id)
        if len(groups) < 2:
            continue
        mapping, correct = {}, 0
        for prefix, sets in groups.items():
            top = max(set(sets), key=sets.count)
            mapping[prefix] = top
            correct += sets.count(top)
        acc = correct / len(pairs)
        if acc >= 0.95 and (best is None or acc > best[0]):
            best = (acc, sl, mapping)
    return (best[1], best[2]) if best else None


def select_compile_scope(cards, latest_n=LATEST_SET_COUNT) -> dict:
    """最新 latest_n 彈編譯範圍（純函式）。

    回 {method, latest_n, selected_set_ids, all_set_ids,
    compile_ids, skipped_ids, unknown_ids, inferred_ids, note}；
    latest_n<=0 表示全部卡包（--all-packs）。
    """
    items = _scope_items(cards)
    all_ids = [cid for cid, _c in items]
    if latest_n is None or int(latest_n) <= 0:
        return {"method": "all_packs", "latest_n": 0,
                "selected_set_ids": [], "all_set_ids":
                latest_card_set_ids(cards, 10 ** 9),
                "compile_ids": set(all_ids), "skipped_ids": set(),
                "unknown_ids": set(), "inferred_ids": set(),
                "note": "全部卡包（未篩選）"}
    latest_n = int(latest_n)
    selected = latest_card_set_ids(cards, latest_n)
    all_sets = latest_card_set_ids(cards, 10 ** 9)
    compile_ids, unknown_ids, inferred_ids = set(), set(), set()
    method, note = "", ""
    if selected:
        sel = set(selected)
        rotation = [(cid, c) for cid, c in items
                    if c.get("is_include_rotation")
                    and not c.get("is_token")]
        rotation_sets = {_card_set_key(c) for _cid, c in rotation
                         if _card_set_key(c)}
        if rotation and rotation_sets and not (rotation_sets & sel) \
                and len(rotation_sets) <= latest_n:
            # card_set_id 遞增假設與 rotation 矛盾：以 rotation 為準
            method = "is_include_rotation_contradiction"
            note = ("card_set_id 最大彈與 is_include_rotation "
                    "完全不重疊，改以 is_include_rotation 篩選")
            compile_ids = {cid for cid, c in items
                           if c.get("is_include_rotation")}
            selected = sorted(rotation_sets)
        else:
            method = "card_set_id"
            note = (f"card_set_id 數值越大越新，取最大 {latest_n} 彈"
                    f"（{', '.join(selected)}）")
            learned = _learn_id_prefix_sets(items)
            for cid, card in items:
                set_id = _card_set_key(card)
                if set_id:
                    if set_id in sel:
                        compile_ids.add(cid)
                    continue
                # 缺 card_set_id：id 前綴推定 -> rotation -> unknown
                inferred = ""
                if learned and cid.isdigit():
                    sl, mapping = learned
                    inferred = mapping.get(cid[sl[0]:sl[1]], "")
                if inferred:
                    inferred_ids.add(cid)
                    if inferred in sel:
                        compile_ids.add(cid)
                elif card.get("is_include_rotation"):
                    compile_ids.add(cid)
                    inferred_ids.add(cid)
                elif "is_include_rotation" in card:
                    pass  # 明確不在 rotation：視為舊彈跳過
                else:
                    unknown_ids.add(cid)
                    compile_ids.add(cid)
    elif any("is_include_rotation" in c for _cid, c in items):
        method = "is_include_rotation"
        note = "卡表無 card_set_id，以 is_include_rotation 篩選"
        compile_ids = {cid for cid, c in items
                       if c.get("is_include_rotation")}
    else:
        method = "unknown_all"
        note = "卡表無 card_set_id 與 is_include_rotation，未篩選"
        compile_ids = set(all_ids)
        unknown_ids = set(all_ids)
    # 衍生物連動：被選中卡連結的 token 一併編譯
    linked = set()
    for cid, card in items:
        if cid in compile_ids:
            for key in ("related_card_ids", "specific_effect_card_ids"):
                for rid in card.get(key) or []:
                    linked.add(str(rid))
    for cid, card in items:
        if card.get("is_token") and (
                cid in linked
                or str(card.get("original_card_id") or "")
                in compile_ids):
            compile_ids.add(cid)
    return {"method": method, "latest_n": latest_n,
            "selected_set_ids": selected, "all_set_ids": all_sets,
            "compile_ids": compile_ids,
            "skipped_ids": set(all_ids) - compile_ids,
            "unknown_ids": unknown_ids,
            "inferred_ids": inferred_ids, "note": note}


def apply_skipped_old_pack(card: dict) -> dict:
    """舊彈卡保留身材/關鍵字、清空效果並標 skipped（就地）。

    關鍵字取既有 card.keywords，缺失時以規則式常駐關鍵字
    擷取補齊（只取 keywords/is_earth_sigil，不編譯效果）。
    needs_llm=False：跳過是範圍決策，不是待 LLM 補強。
    """
    text = (card.get("skill_text") or card.get("raw_text")
            or card.get("evo_skill_text") or "")
    keywords = card.get("keywords")
    if not isinstance(keywords, list) or not keywords:
        probe = compile_with_local_heuristic(
            text, card_name=card.get("name", ""),
            card_type=card.get("type", ""))
        keywords = probe["keywords"]
        is_sigil = probe["is_earth_sigil"]
    else:
        is_sigil = "土之印" in text and card.get("type") in (
            "amulet", 2, 3)  # Step190 數字類型
    compiled = {
        "target_mode": "none", "keywords": list(keywords),
        "is_earth_sigil": bool(is_sigil), "branches": [],
        "untargetable": False, "immune_damage": False,
        "cannot_attack": False, "double_attack": False,
        "needs_llm": False, "unparsed_segments": [],
        "skipped_old_pack": True,
        "compile_scope": "skipped_old_pack",
        "card_set_id": _card_set_key(card),
    }
    sync_legacy_effects(card, compiled)
    card["needs_llm"] = False
    card["skipped_old_pack"] = True
    return card


def sync_legacy_effects(card: dict, compiled: dict):
    legacy = {"draw": 0, "dmg_face": 0, "dmg_follower": 0, "heal": 0, "ramp": 0, "buff_atk": 0, "buff_hp": 0, "sevo_face": 0}
    seen_choose = {}  # group -> 已計選項數（choose_pick）
    seen_random = set()  # Step99C：random_group legacy 同 choose_group
    for br in compiled.get("branches", []):
        group = int(br.get("choose_group", 0))
        if group > 0:
            _pick = max(1, int(br.get("choose_pick", 0) or 0))
            if seen_choose.get(group, 0) >= _pick:
                continue  # legacy 只計前 choose_pick 選項
            seen_choose[group] = seen_choose.get(group, 0) + 1
        rgroup = int(br.get("random_group", 0) or 0)
        if rgroup > 0:
            # (trigger, group) 為鍵：fanfare 與 super_evolve
            # 共用 random_group 時各計第一選項，不互相遮擋
            rkey = (br.get("trigger"), rgroup)
            if rkey in seen_random:
                continue  # legacy 只計第一選項（隨機挑選期望值不展開）
            seen_random.add(rkey)
        if br["trigger"] == "fanfare" and br["condition_type"] == "none":
            for act in br["actions"]:
                if act.get("value_source"):
                    continue  # 變量數值 legacy 無法表達
                if act["action_type"] == "dmg_face" and \
                        act.get("target") in ("my_leader", "both_leaders"):
                    continue
                if act["action_type"] == "draw" and \
                        act.get("target") in ("both_players", "opp_leader"):
                    continue
                atype, val = act["action_type"], act["value"]
                if atype in ("draw", "dmg_face", "dmg_follower", "heal", "ramp"):
                    legacy[atype] += val
                elif atype == "buff_ally":
                    legacy["buff_atk"] += val
                    legacy["buff_hp"] += act["secondary_value"]
        elif br["trigger"] == "super_evolve":
            for act in br["actions"]:
                if act["action_type"] == "dmg_face":
                    legacy["sevo_face"] += act["value"]

    card["target"] = compiled.get("target_mode", "none")
    card["keywords"] = compiled.get("keywords", card.get("keywords", []))
    card["effects"] = legacy
    card["effects_v2"] = compiled
    card["compiled_v2"] = True


def fill_token_stats(compiled: dict, token_stat_map=None) -> dict:
    """回填具名 token 身材（Step26A，供 LLM 編譯結果）。

    summon/transform value 與 hp_value 皆零、add_to_hand 未嵌入
    身材且 token_name 查得到時填入；明文身材不覆寫，查不到
    不臆測（維持原值，sim 佔位）。就地修改並回傳 compiled。
    """
    for br in compiled.get("branches", []) or []:
        for act in br.get("actions", []) or []:
            name = act.get("token_name")
            if not name:
                continue
            hit = lookup_token(name, token_stat_map)
            if not hit:
                continue
            atype = act.get("action_type")
            if atype in ("summon_follower", "transform_follower") \
                    and not act.get("value") \
                    and not act.get("hp_value"):
                act["value"] = hit["atk"]
                if hit["hp"] != hit["atk"] or atype == "transform_follower":
                    act["hp_value"] = hit["hp"]
                kws = hit.get("keywords") or []
                if kws and not act.get("keyword"):
                    act["keyword"] = kws[0]
            elif atype == "add_to_hand" and not act.get("hp_value") \
                    and not act.get("secondary_value"):
                # 線H33：覆寫明文 secondary_value（ATK）不被查表
                # 覆寫（fill 改在套覆寫後執行，見 process_single_card）
                act["secondary_value"] = hit["atk"]
                act["hp_value"] = hit["hp"]
                if hit.get("cost") is not None \
                        and int(act.get("filter_cost", -1)) < 0:
                    act["filter_cost"] = int(hit["cost"])
                kws = hit.get("keywords") or []
                if kws and not act.get("keyword"):
                    act["keyword"] = kws[0]
    return compiled


# Step79：batch 進行中覆寫清單（process_single_card 共用，
# 避免改函式簽名破壞既有呼叫端/mock）
_ACTIVE_OVERRIDES = None

# Step79：人工覆寫 schema 驗證。覆寫檔手寫最容易打錯列舉值，
# 套用前逐欄驗證，錯誤直接拋出讓 compile 報錯，不靜默套用
# 錯誤牌效（sim 對未知 action/trigger 會抑制，看似無效果）。
import typing as _typing

_OVERRIDE_TOP_FIELDS = {
    "target_mode", "keywords", "evo_keywords", "is_earth_sigil",
    "is_emblem", "branches", "untargetable", "immune_damage",
    "cannot_attack", "double_attack", "cannot_be_attacked",
    "cannot_be_destroyed_by_effects", "must_be_targeted",
    "cannot_evolve", "needs_llm", "unparsed_segments",
    "countdown", "attack_count", "ignore_ward", "fusion_target",
    "light_rune", "unusable",
    # Step102B：fusion_target_names（精確融合素材卡名清單，
    # 如 90073110 的 ["破滅的創造物β", "破滅的創造物γ"]）。
    "fusion_target_names",
    # Step154：傷害上限常駐欄位（巨化熊）
    "damage_cap_threshold", "damage_cap_value",
    # Step156：離場消失常駐欄位（怨靈）
    "vanish_on_leave",
}
_OVERRIDE_BRANCH_FIELDS = {
    "trigger", "condition_type", "condition_threshold",
    "condition_metric", "condition_op", "condition_card_name",
    "choose_group", "choose_pick", "act_cost", "act_repeatable", "partial",
    "evolved_only", "actions", "unevolved_only", "once_per_turn",
    "event_filter_name", "event_filter_trait",
    "event_filter_cost_min", "event_filter_cost_max",
    "event_filter_class_id", "event_filter_type", "event_other",
    "event_self",  # 線JT255B 自身進化監視
    "event_own_turn",
    # Step103B：10864110 躍進的姊妹紋章（超進化攻擊者＋打從者）
    "event_filter_super_evolved", "event_target_is_follower",
    "sequence_index", "random_group", "random_pick", "random_unactivated",
    "condition_values",
}
_OVERRIDE_ACTION_FIELDS = {
    "action_type", "value", "secondary_value", "keyword", "target",
    "target_count", "hp_value", "token_name", "side", "value_source",
    "secondary_source", "source", "filter_type", "filter_cost",
    "filter_cost_max", "filter_cost_min", "filter_atk_min",
    "filter_atk_max", "filter_hp_min", "filter_hp_max",
    "filter_class_id", "distinct_name", "duration",
    "filter_name", "filter_trait", "filter_keyword",
    "filter_exclude_trait",
    "filter_evolved", "filter_other", "filter_fusion",
    "base_value", "secondary_base_value", "value_divisor",
    "generated_cost", "bonus_atk", "bonus_hp",
    "remove_last_words", "emblem_branches", "emblem_countdown",
    "target_count_source", "filter_last_words",
    "keyword_pool", "filter_damaged", "pick_lowest_cost",
    # Step156：同一隨機目標沿用
    "same_target_as_previous",
    # Step161：隨機捨棄標記
    "random_choice",
    # Step246：tutor 抽出算抽牌（覆寫已用，validator 漏列擋 setup_all）
    "counts_as_draw", "token_names",
    "emblem_suppress_fanfare_enhance", "destroy_emblem",
    "filter_cost_in",
    # 線JU255B：隨機未指定者（排除同分支指定實體）
    "exclude_chosen",
    # 線JW255：可選指定（t=0 不指定）
    "optional_target",
}
# Step91：double_attack 納入可授予關鍵字（90034350 宏大的回歸以
# gain_keyword 授予指定從者；sim 的 Follower.apply_keyword 與
# remove_temp_effects 已支援 double_attack，舊版只差 validator 擋下）。
# Step103 A1：triple_attack 納入可授予關鍵字（10654110 枯渴的神魔‧
# 阿爾梅斯超進化時授予自身；sim 的 apply_keyword / remove_keyword /
# remove_temp_effects 同步支援，attack_count 拉到 3、到期還原）。
# Step103 A1：cannot_attack 納入可授予關鍵字（10821120 寡言的暗殺者‧
# 夏莉進化時授予指定敵方從者；sim 的 apply_keyword 已有 cannot_attack
# 分支，remove_temp_effects 經 temp_keywords_opp_end 到敵方回合結束
# 才到期——此前 validator 擋下，覆寫寫不進去）。
_KEYWORDS = {"storm", "rush", "ward", "bane", "drain", "ambush",
             "intimidate", "barrier", "light_rune", "double_attack",
             # Step103D：cannot_attack 亦由 11004110 紋章以
             # gain_keyword 授予使用從者（與 Step91 double_attack 同例）。
             "triple_attack", "cannot_attack"}


def validate_override_effects(effects: dict, label: str = ""):
    """驗證人工覆寫 effects；錯誤拋 ValueError 明示欄位。"""
    def err(msg):
        raise ValueError(f"人工覆寫{label} schema 錯誤：{msg}")
    if not isinstance(effects, dict):
        err("effects 須為 dict")
    unknown = set(effects) - _OVERRIDE_TOP_FIELDS
    if unknown:
        err(f"未知頂層欄位 {sorted(unknown)}")
    if effects.get("target_mode", "none") not in (
            "none", "opp_follower", "my_follower",
            # Step102A：戰場卡片指定（含護符）
            "any_card", "opp_card", "my_card"):
        err(f"target_mode={effects.get('target_mode')!r} 不合法")
    for field in ("keywords", "evo_keywords"):
        bad = set(effects.get(field) or []) - _KEYWORDS
        if bad:
            err(f"{field} 含未知關鍵字 {sorted(bad)}")
    triggers = set(_typing.get_args(TriggerType))
    conditions = set(_typing.get_args(ConditionType))
    actions_t = set(_typing.get_args(ActionType))
    targets = set(_typing.get_args(TargetType))
    sources = set(_typing.get_args(ValueSource))
    for i, br in enumerate(effects.get("branches") or []):
        if not isinstance(br, dict):
            err(f"branches[{i}] 須為 dict")
        unknown = set(br) - _OVERRIDE_BRANCH_FIELDS
        if unknown:
            err(f"branches[{i}] 未知欄位 {sorted(unknown)}")
        if br.get("trigger") not in triggers:
            err(f"branches[{i}].trigger={br.get('trigger')!r} 不合法")
        if br.get("condition_type", "none") not in conditions:
            err(f"branches[{i}].condition_type="
                f"{br.get('condition_type')!r} 不合法")
        # Step99C：random_group/random_pick 須為非負整數；
        # random_pick<=0 時 sim 視為 1，不在此擋下
        for _field in ("random_group", "random_pick"):
            _v = br.get(_field, 0)
            if not isinstance(_v, int) or isinstance(_v, bool) or _v < 0:
                err(f"branches[{i}].{_field}={_v!r} 須為非負整數")
        for j, act in enumerate(br.get("actions") or []):
            if not isinstance(act, dict):
                err(f"branches[{i}].actions[{j}] 須為 dict")
            unknown = set(act) - _OVERRIDE_ACTION_FIELDS
            if unknown:
                err(f"branches[{i}].actions[{j}] 未知欄位 "
                    f"{sorted(unknown)}")
            if act.get("action_type") not in actions_t:
                err(f"branches[{i}].actions[{j}].action_type="
                    f"{act.get('action_type')!r} 不合法")
            if act.get("target", "") not in targets:
                err(f"branches[{i}].actions[{j}].target="
                    f"{act.get('target')!r} 不合法")
            # Step102A：chosen_*_card 護符實體僅 destroy/
            # banish 動作分派處理；其餘動作收到護符實體會誤
            # 用（見 module_2_simulator._resolve_targets），
            # 在此擋下。線JS3：sim AE254 已支援護符變身/
            # 返回手牌，transform/bounce 一併放行（10573310
            # 指定任意卡含護符變身原被 validator 擋下）。
            if act.get("target", "") in (
                    "chosen_any_card", "chosen_opp_card",
                    "chosen_my_card") and act.get(
                    "action_type") not in (
                    "destroy_follower", "destroy_opp_follower",
                    "banish_follower", "transform_follower",
                    "bounce_follower"):
                err(f"branches[{i}].actions[{j}].target="
                    f"{act.get('target')!r} 僅 destroy_follower/"
                    f"destroy_opp_follower/banish_follower/"
                    f"transform_follower/bounce_follower 可用"
                    f"（護符實體分派僅此五動作支援）")
            # 線H31：remove_keyword 可移除謝幕曲（sim 以
            # lost_keywords 擋分派）；gain/常駐仍不合法
            if act.get("keyword", "") and \
                    act["keyword"] not in _KEYWORDS and not (
                        act["keyword"] == "last_words" and act.get(
                            "action_type") == "remove_keyword"):
                err(f"branches[{i}].actions[{j}].keyword="
                    f"{act['keyword']!r} 不合法")
            # Step99C：gain_random_keywords 候選池須為 list，
            # 每項皆在 _KEYWORDS 內（池可為空：執行時不授予，
            # 不報錯）；filter_damaged 須為 bool
            if act.get("action_type") == "gain_random_keywords":
                _pool = act.get("keyword_pool", [])
                if not isinstance(_pool, list):
                    err(f"branches[{i}].actions[{j}].keyword_pool "
                        f"須為 list")
                _bad = [k for k in _pool if k not in _KEYWORDS]
                if _bad:
                    err(f"branches[{i}].actions[{j}].keyword_pool "
                        f"含未知關鍵字 {sorted(_bad)}")
            if "filter_damaged" in act and not isinstance(
                    act["filter_damaged"], bool):
                err(f"branches[{i}].actions[{j}].filter_damaged "
                    f"須為 bool")
            for field in ("value_source", "secondary_source",
                          "target_count_source"):
                if act.get(field, "") not in sources:
                    err(f"branches[{i}].actions[{j}].{field}="
                        f"{act.get(field)!r} 不合法")
            if act.get("emblem_branches"):
                validate_override_effects(
                    {"branches": act["emblem_branches"]},
                    label=label + f" 紋章{act.get('token_name','')}")
    return True


def apply_manual_override(card: dict, compiled: dict,
                          entries=None) -> dict:
    """有人工覆寫則驗證後套用（優先於自動解析），無則原樣。

    entries=None 時讀 effect_overrides.json。覆寫寫錯拋
    ValueError，呼叫端（process_single_card）轉成該卡錯誤
    明示，不靜默退回自動解析掩蓋人工錯誤。
    """
    if entries is None:
        entries = _ACTIVE_OVERRIDES
    if entries is None:
        entries = load_overrides()
    entry = find_override(card, entries)
    if entry is None:
        return compiled
    validate_override_effects(
        entry["effects"],
        label=f"（{entry.get('names') or entry.get('card_ids')}）")
    return apply_override(compiled, entry)



def process_single_card(cid: str, card: dict, provider: str, model_name: str,
                        token_stat_map=None, overrides=None) -> tuple[str, dict, str | None]:
    card.pop("skipped_old_pack", None)  # Step34A 重新入選即清除
    # Step35A：raw_text 可能為 None/非字串（損壞資料）不 crash；
    # raw_text 空但 skill_text/evo_skill_text 有文時以該文編譯
    # （原直接寫空 schema 靜默丟棄效果且 needs_llm 殘留 True）
    raw_text = ""
    for key in ("raw_text", "skill_text", "evo_skill_text"):
        value = card.get(key)
        if isinstance(value, str) and value.strip():
            raw_text = value.strip()
            break
    # Step75 F4：LLM 路徑原本只餵第一個非空文，skill 存在時
    # evo 文永遠不進 prompt（進化效果靜默遺失）。分段標示
    # 本體文/進化文一併餵入；local 路徑走 compile_card_rule_based
    # 不受影響。
    _skill = card.get("skill_text")
    _evo = card.get("evo_skill_text")
    if isinstance(_skill, str) and _skill.strip() \
            and isinstance(_evo, str) and _evo.strip() \
            and _evo.strip() != _skill.strip():
        raw_text = (f"本體文：{_skill.strip()}\n"
                    f"進化文：{_evo.strip()}")
    if not raw_text:
        empty_schema = {"target_mode": "none", "keywords": card.get("keywords", []), "is_earth_sigil": False, "branches": [], "needs_llm": False, "unparsed_segments": []}
        # Step79：無卡文但有人工覆寫時仍套用（覆寫優先）
        try:
            empty_schema = apply_manual_override(
                card, empty_schema, overrides)
            # 線H33：覆寫的具名 add_to_hand/summon 亦須回填
            # token 身材（原空卡文路徑完全不 fill）
            fill_token_stats(empty_schema, token_stat_map)
        except ValueError as e:
            return cid, card, str(e)
        sync_legacy_effects(card, empty_schema)
        card["needs_llm"] = False
        return cid, card, None

    user_prompt = f"卡名：{card.get('name')} | 類型：{card.get('type')} | 費用：{card.get('cost')}\n能力原文：{raw_text}"
    for attempt in range(3):
        try:
            if provider == "gemini":
                compiled = compile_with_gemini(user_prompt, model_name)
            elif provider == "openai":
                compiled = compile_with_openai(user_prompt, model_name)
            else:
                compiled = compile_card_rule_based(card, token_stat_map)
            # Step79：人工覆寫優先於自動/LLM 解析；覆寫寫錯
            # 拋 ValueError 走下方重試後明示錯誤，不靜默退回
            compiled = apply_manual_override(card, compiled, overrides)
            # 線H33：fill 須在套覆寫後——原順序覆寫整段取代
            # branches，覆寫的具名 add_to_hand 永遠補不到
            # secondary/hp/filter_cost（查得到身材亦遺失）
            fill_token_stats(compiled, token_stat_map)
            sync_legacy_effects(card, compiled)
            card["needs_llm"] = bool(compiled.get("needs_llm"))
            return cid, card, None
        except Exception as e:
            if attempt == 2:
                return cid, card, str(e)
            time.sleep(1.5 * (attempt + 1))
    return cid, card, "Unknown error"


def resolve_provider(provider: str, environ=None) -> str:
    """無 API 金鑰時 gemini/openai 自動退回 local（Step 31）。

    供 compile_effects_llm.py 直接執行與 main.py --mode compile
    （打包版 exe 無法執行獨立 .py，引導指令改走此模式）共用，
    避免兩處邏輯漂移。environ 可注入供測試。
    """
    environ = os.environ if environ is None else environ
    if provider == "gemini" and not environ.get("GEMINI_API_KEY"):
        print("[警告] 未偵測到環境變數 GEMINI_API_KEY，自動切換為 --provider local 啟發式編譯模式。")
        return "local"
    if provider == "openai" and not environ.get("OPENAI_API_KEY"):
        print("[警告] 未偵測到環境變數 OPENAI_API_KEY，自動切換為 --provider local 啟發式編譯模式。")
        return "local"
    return provider


def _clamp_positive(value, default: int) -> int:
    """把 workers/save_interval 夾到 >=1（Step 32 G4）。

    非整數/None 退回 default，避免 ThreadPoolExecutor
    max_workers<=0 拋 ValueError、completed % 0 拋
    ZeroDivisionError。main 與直接執行共用此函式層防護。
    """
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return max(1, int(default))


def _apply_overrides_to_db(cards_db: dict, entries=None,
                           token_stat_map=None) -> int:
    """對卡池全體補套人工覆寫，回傳實際變更張數。

    已編譯卡改覆寫檔後不需 --force 全量重編；覆寫與現有
    effects_v2 相同者不重寫。覆寫 schema 錯誤拋 ValueError。
    """
    entries = load_overrides() if entries is None else entries
    if not entries:
        return 0
    changed = 0
    for _cid, card in cards_db.items():
        if not isinstance(card, dict):
            continue
        entry = find_override(card, entries)
        if entry is None:
            continue
        compiled = apply_manual_override(
            card, card.get("effects_v2") or {}, entries)
        # 線H33：補套路徑同步回填具名 token 身材（原不 fill，
        # 改覆寫檔不重編時身分欄位遺失；fill 確定性冪等，
        # 第二次補套不誤報變更）
        fill_token_stats(compiled, token_stat_map)
        if compiled != card.get("effects_v2"):
            sync_legacy_effects(card, compiled)
            card["needs_llm"] = bool(compiled.get("needs_llm"))
            card.pop("skipped_old_pack", None)
            changed += 1
    if changed:
        print(f"[Compiler] 人工覆寫補套 {changed} 張"
              "（優先於自動解析）")
    return changed



def batch_compile_database(provider: str, model_name: str, workers: int, force: bool, save_interval: int, latest_packs: int = 6) -> bool:
    """批次編譯；回 True 成功（含無待編譯、部分成功）。

    回 False：缺 cards.json，或待編譯卡全數失敗（Step 32 G4，
    使 main/direct 執行 exit 非 0，不假成功）。
    workers/save_interval <=0 自動夾為 1 並印中文提示。
    Step34A：預設只編譯最新 latest_packs 彈（預設 6，Nai
    指示），舊彈標 skipped_old_pack 保留身材/關鍵字；
    latest_packs<=0 編譯全部卡包。推定方式見
    select_compile_scope，執行時印出範圍與張數。
    """
    clamped_workers = _clamp_positive(workers, 6)
    clamped_interval = _clamp_positive(save_interval, 25)
    if clamped_workers != workers or clamped_interval != save_interval:
        print(f"[Compiler] --workers/--save-interval 須為 >=1 的整數，"
              f"已自動調整為 workers={clamped_workers}、"
              f"save-interval={clamped_interval}。")
    workers, save_interval = clamped_workers, clamped_interval
    if not os.path.exists(CARDS_DB_PATH):
        print(f"[Compiler] 找不到 {CARDS_DB_PATH}，請先執行 --mode crawl 抓取卡片資料庫"
              "（原始碼版：python main.py --mode crawl；打包版：sv_ai_v2.exe --mode crawl）")
        return False

    # Step36：先驗證可解析才備份——舊版先覆寫 .bak 再讀，
    # 主檔已損壞時會把好備份也覆蓋掉。主檔損壞改用 .bak。
    try:
        cards_db, _src = read_json_with_backup(CARDS_DB_PATH)
    except (OSError, ValueError) as e:
        print(f"[Compiler] 錯誤：cards.json 與備份皆無法讀取（{e}），"
              "請先重跑 crawl")
        return False
    if not isinstance(cards_db, dict):
        print("[Compiler] 錯誤：cards.json 格式不符（應為 dict）")
        return False
    backup_path = CARDS_DB_PATH + ".bak"
    if _src == "backup":
        print("[Compiler] 警告：cards.json 損壞，已改用備份 .bak 編譯")
    else:
        shutil.copy2(CARDS_DB_PATH, backup_path)
        print(f"[Compiler] 已建立原始卡表備份：{backup_path}")

    scope = select_compile_scope(cards_db, latest_packs)
    print(f"[Compiler] 編譯範圍: {scope['note']} "
          f"（method={scope['method']}）")
    print(f"[Compiler] 範圍內 {len(scope['compile_ids'])} 張 | "
          f"舊彈跳過 {len(scope['skipped_ids'])} 張 | "
          f"卡包不明照常編譯 {len(scope['unknown_ids'])} 張 | "
          f"推定歸屬 {len(scope['inferred_ids'])} 張")
    skipped_changed = False
    for cid in scope["skipped_ids"]:
        info = cards_db.get(cid)
        if isinstance(info, dict) and not info.get("skipped_old_pack"):
            apply_skipped_old_pack(info)
            skipped_changed = True
    # Step79：人工覆寫載入（格式錯誤直接停，不帶錯牌效續跑）
    try:
        overrides = load_overrides()
    except (OSError, ValueError) as e:
        print(f"[Compiler] 錯誤：人工覆寫檔無法讀取（{e}）")
        return False
    global _ACTIVE_OVERRIDES
    _ACTIVE_OVERRIDES = overrides
    _core = override_coverage(overrides, cards=cards_db)
    print(f"[Compiler] 人工覆寫 {len(overrides)} 筆；主流核心卡"
          f"覆蓋 {len(_core['covered'])}/{_core['core_total']} 種"
          f"（{_core['coverage']:.1%}），未覆寫者仍自動解析")
    targets = [
        (cid, info) for cid, info in cards_db.items()
        if cid in scope["compile_ids"]
        and (force or not info.get("compiled_v2")
             or info.get("skipped_old_pack")
             or (provider != "local" and info.get("needs_llm")))
    ]
    print(f"[Compiler] 總卡數: {len(cards_db)} | 待編譯卡數: {len(targets)} | 引擎: {provider} ({model_name})")
    # Step26A：卡池（含衍生物）建 token 身材表供具名召喚查表
    # 線H33：提前建表，無待編譯補套覆寫時亦可回填身材
    token_stat_map, ambiguous_tokens = build_token_stat_map(cards_db)
    print(f"[Compiler] token 身材表: {len(token_stat_map)} 種"
          f"（同名衝突排除 {len(ambiguous_tokens)} 種）")
    if not targets:
        # Step79：無待編譯仍補套人工覆寫（改覆寫檔不需 --force）
        changed = _apply_overrides_to_db(
            cards_db, overrides, token_stat_map)
        if skipped_changed or changed:
            atomic_write_json(CARDS_DB_PATH, cards_db)
        print("[Compiler] 所有卡片皆已完成 v2 編譯，若需重新編譯請加上 --force 參數。")
        for line in format_coverage_summary(
                effects_coverage(cards_db, latest_packs)):
            print(line)
        _emit_needs_llm_report(cards_db)
        return True

    completed = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_single_card, cid, dict(info), provider,
                            model_name, token_stat_map): cid
            for cid, info in targets
        }
        for future in as_completed(futures):
            cid, updated_card, err = future.result()
            completed += 1
            if err:
                errors += 1
                print(f"  [ERROR] {cid} ({updated_card.get('name')}): {err}")
            else:
                cards_db[cid] = updated_card

            if completed % save_interval == 0 or completed == len(targets):
                atomic_write_json(CARDS_DB_PATH, cards_db)
                print(f"[Compiler] 進度: {completed}/{len(targets)} (失敗: {errors}) -> 已存檔")

    # Step79：非待編譯卡（已編譯/舊彈跳過）補套人工覆寫
    if _apply_overrides_to_db(cards_db, overrides, token_stat_map):
        atomic_write_json(CARDS_DB_PATH, cards_db)
    print(f"\n[Compiler] 批次編譯完成！成功: {completed - errors} 張，失敗: {errors} 張。")
    # Step 7: 覆蓋率統計印在最後（以編譯後卡表重算），避免捲走
    for line in format_coverage_summary(
            effects_coverage(cards_db, latest_packs)):
        print(line)
    # Step 32 G4：待編譯全數失敗回 False（exit 非 0），
    # 部分成功仍回 True（已存檔部分可供使用，重跑續編）。
    if targets and errors == len(targets):
        print("[Compiler] 錯誤：待編譯卡片全數失敗，效果未編譯；"
              "請依上方 [ERROR] 原因修復後重跑 compile。")
        return False
    _emit_needs_llm_report(cards_db)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="《闇影詩章：凌越世界》卡片能力結構化 JSON 編譯器")
    # Step 32 G4 文件化：直接執行本檔預設 gemini（開發者路徑，
    # 無金鑰自動退 local）；main.py --mode compile 預設 local
    # （exe 首次引導不需金鑰）。兩者刻意不同，勿擅自統一。
    parser.add_argument("--provider", choices=["gemini", "openai", "local"], default="gemini",
                        help="編譯引擎（直接執行本檔預設 gemini、無金鑰退 local；"
                             "main.py --mode compile 預設 local）")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--workers", type=int, default=6,
                        help="平行編譯執行緒數（預設 6；<=0 自動調整為 1）")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-interval", type=int, default=25,
                        help="每編譯 N 張存檔一次（預設 25；<=0 自動調整為 1）")
    parser.add_argument("--latest-packs", type=int, default=6,
                        help="只編譯最新 N 彈卡包（預設 6；舊彈標 "
                             "skipped_old_pack 保留身材/關鍵字）")
    parser.add_argument("--all-packs", action="store_true",
                        help="編譯全部卡包（覆寫 --latest-packs）")
    args = parser.parse_args()

    args.provider = resolve_provider(args.provider)
    ok = batch_compile_database(
        args.provider, args.model, args.workers, args.force,
        args.save_interval,
        latest_packs=0 if args.all_packs else args.latest_packs)
    raise SystemExit(0 if ok else 1)
