"""具名衍生物（token）身材對照表（Step26A）。

資料來源原則：不臆測未知身材。
1. 靜態表 TOKEN_STAT_MAP 只收程式內既有語料（effects_inventory/
   corpus.json 與既有測試句式）以明文給出、且全 repo 一致的
   身材；費用語料未給者 cost=None（不臆測）。
2. 動態表 build_token_stat_map(cards) 由實際卡池（Nai 本機
   cards.json，含 is_token 衍生物）建表：同名從者身材唯一才收，
   同名多種身材列 ambiguous 排除，召喚時維持 needs_llm /
   1/1 佔位，不猜。
3. 查不到的具名 token：compile 標 needs_llm，sim 以 1/1 佔位
   （舊行為），並可由 unknown_token_names() 列清單供補表。

已知但刻意不收（語料衝突或非從者）見 AMBIGUOUS_TOKEN_NAMES。
"""
import copy
import re

# name -> {"atk", "hp", "cost"(None=未知), "keywords", "source"}
TOKEN_STAT_MAP = {
    # Step102C：官方 90011110，1費1/1【突進】（official_cht/ja
    # 一致）。此前 keywords []，召喚體缺突進。
    # 線JT255B 官方API cht 90011110：class1 tribes[5]（妖精）
    "妖精": {"atk": 1, "hp": 1, "cost": 1, "keywords": ["rush"],
             "tribes": [5], "class_id": 1,
             "source": "official_cht 90011110 JT255B"},
    # Step136：泥塵巨像 1費2/2（召喚真理召喚；Nai 指正
    # 2費法術召喚 2/2，GameWith Clay Golem stats 1/2/2）。
    "泥塵巨像": {"atk": 2, "hp": 2, "cost": 1, "keywords": [],
                 "tribes": [12], "source": "Step136 Nai指正/GameWith Clay Golem"
                            "/CH255 官方API 90031110 1費2/2"},
    # Step139 證據包召喚體：被召喚複本須帶謝幕曲/進場觸發
    # （入場曲召喚不觸發，故犬伴不帶 fanfare）。
    "純真的報童": {"atk": 2, "hp": 1, "cost": 2,
                   "keywords": ["rush"],
                   "source": "official 11021110 Step139; GameWith JP 無垢なる新聞売り Type=-", "tribes": [],
                   "effects_v2": {
                       "target_mode": "none",
                       "keywords": ["rush"], "branches": [
                           {"trigger": "last_words",
                            "condition_type": "none",
                            "actions": [{
                                "action_type": "summon_follower",
                                "filter_type": "amulet",
                                "token_name": "神域的物證",
                                "secondary_value": 1,
                                "value": 0, "side": "my"}]}]}},
    "好奇的探鼠": {"atk": 1, "hp": 1, "cost": 1,
                   "keywords": ["rush"],
                   "source": "official 11012110 Step139; GameWith JP 好奇のネズミ Type=-", "tribes": [],
                   "effects_v2": {
                       "target_mode": "none",
                       "keywords": ["rush"], "branches": [
                           {"trigger": "self_entered",
                            "condition_type": "threshold",
                            "condition_metric":
                                "my_other_board_original_cost_1_count",
                            "condition_op": ">=",
                            "condition_threshold": 2,
                            "actions": [{
                                "action_type": "buff_self",
                                "target": "self",
                                "value": 2,
                                "secondary_value": 1}]}]}},
    "心契的犬伴": {"atk": 2, "hp": 3, "cost": 4,
                   "keywords": ["storm"],
                   "source": "official 11013110 Step139/156; GameWith JP 伝心の相棒犬 Type=-", "tribes": [],
                   "effects_v2": {
                       "target_mode": "none",
                       "keywords": ["storm"], "branches": [
                           {"trigger": "evolve",
                            "condition_type": "threshold",
                            "condition_metric":
                                "my_other_board_original_cost_1_count",
                            "condition_op": ">=",
                            "condition_threshold": 2,
                            "actions": [{
                                "action_type": "summon_follower",
                                "token_name": "好奇的探鼠",
                                "secondary_value": 1,
                                "value": 1, "hp_value": 1,
                                "keyword": "rush",
                                "side": "my"}]}]}},
    # Step154：巨化熊複本（10711110 入場曲召喚同名 6/6；
    # 官方突進/守護＋受到4點以上傷害轉變為3點；
    # CH255 官方 CardList API 核 8費（2026-12-15）；召喚不觸發入場曲故 branches 空）。
    "巨化熊": {"atk": 6, "hp": 6, "cost": 8, "class_id": 1,
               "keywords": ["rush", "ward"],
               "source": "official_cht 10711110 JT255B class1 Type=-", "tribes": [],
               "effects_v2": {
                   "target_mode": "none",
                   "keywords": ["rush", "ward"], "branches": [
                       # 線JT255B 入場曲複製召喚（生成/回手打出時；
                       # 被召喚不觸發 fanfare）
                       {"trigger": "fanfare",
                        "condition_type": "none",
                        "actions": [{
                            "action_type": "summon_follower",
                            "token_name": "巨化熊",
                            "secondary_value": 1, "value": 6,
                            "hp_value": 6, "side": "my"}]}],
                   "damage_cap_threshold": 4,
                   "damage_cap_value": 3}},
    # Step170 地害之兔（官方 90061140，1/1）：進場時隨機使
    # 1 張手牌中消費最低的卡片消失（消失非破壞/非捨棄：
    # 不進墓地、不入已破壞池、不觸發捨棄/謝幕曲），使這張
    # 卡片進化；謝幕曲打臉 2。此前 token 表無此卡，被召喚
    # 的兔子是無效果佔位（不消失手牌、不進化、無謝幕曲）。
    # CH255 官方 CardList API 核 2費（2026-12-15）；
    # tribes=[] 明示無特徵（線BN255 Type=- 查證）。
    "地害之兔": {"atk": 1, "hp": 1, "cost": 2, "keywords": [],
                 "source": "official 90061140 Step101/170; GameWith JP 地害の兎 Type=-", "tribes": [],
                 "effects_v2": {
                     "target_mode": "none", "keywords": [],
                     "branches": [
                         {"trigger": "self_entered",
                          "condition_type": "none",
                          "actions": [
                              {"action_type": "banish_hand",
                               "value": 1},
                              {"action_type": "evolve_follower",
                               "target": "self"}]},
                         {"trigger": "last_words",
                          "condition_type": "none",
                          "actions": [
                              {"action_type": "dmg_face",
                               "target": "opp_leader",
                               "value": 2}]}]}},
    # 線CP255 查證（官方 CardList API 2026-12-15 全量掃描
    # 1233 張 + WBArts 英文卡頁）：90051110 スケルトン/
    # Skeleton，0費1/1，tribes[6]（死者），is_token，無技能；
    # cht 名「骷髏士兵」（repo 覆寫 Step101 official_cht 筆記，
    # 召喚者卡文皆作『骷髏士兵』）。此前靜態表只有裸名
    # 「骷髏」且 cost=None，具名召喚/生成查表失敗落 1 費佔位、
    # 死者特徵判定不到。裸名為語料簡稱，費用/特徵對齊官方
    # 本體；官方無裸名「骷髏」獨立卡（API 日文名掃描僅
    # スケルトン 與 テイマースケルトン 含該子字串）。
    "骷髏": {"atk": 1, "hp": 1, "cost": 0, "keywords": [],
             "tribes": [6], "class_id": 5,
             "source": "official 90051110 簡稱（cht 骷髏士兵）"},
    "骷髏士兵": {"atk": 1, "hp": 1, "cost": 0, "keywords": [],
                 "tribes": [6], "class_id": 5,
                 "source": "official_cht 90051110 JT255B class5"},
    # 線CP255：官方唯一殭屍 token 為 90051140 腐臭のゾンビ/
    # Rotting Zombie（3費2/2，tribes[6]）；裸名「殭屍」為
    # 語料簡稱，身材 2/2 一致，費用/特徵對齊官方本體，
    # 但不帶謝幕曲 effects（簡稱是否指本體技能未明示，
    # 不臆測；全名條目見下）。
    "殭屍": {"atk": 2, "hp": 2, "cost": 3, "keywords": [],
             "tribes": [6], "class_id": 5,
             "source": "official 90051140 簡稱（cht 腐臭的殭屍）"},
    # Step111E：擊針看守（10974120 召喚；official_cht/ja 3/3，
    # 回復自己的主戰者2點生命值）。召喚不觸發入場曲，
    # 故只補 last_words 分支；_token_template 已會套用查表 effects_v2。
    "擊針看守": {"atk": 3, "hp": 3, "cost": 3, "keywords": ["ward"],
                 "source": "official_cht/ja 擊針看守; GameWith JP 撃針の看守 Type=アーティファクト", "tribes": [14],
                 "effects_v2": {
                     "target_mode": "none", "keywords": ["ward"],
                     "branches": [
                         {"trigger": "last_words",
                          "condition_type": "none",
                          "actions": [
                              {"action_type": "heal",
                               "target": "my_leader", "value": 2}]}]}},
    # Step111E：腐臭的殭屍（official_cht/ja 90051140，3費2/2）。
    # 線CP255 補 tribes[6] 與謝幕曲 effects_v2：被召喚的複本
    # 此前無謝幕曲（覆寫 90051140 只涵蓋手牌打出本體），
    # 破壞時不召喚複本，與官方卡文不符；謝幕曲召喚的複本
    # 由執行端 remove_last_words 剝除分支，不遞迴。
    "腐臭的殭屍": {"atk": 2, "hp": 2, "cost": 3, "keywords": [],
                  "tribes": [6], "class_id": 5,
                  "source": "official_cht/ja/eng 90051140",
                  "effects_v2": {
                      "target_mode": "none", "keywords": [],
                      "branches": [
                          {"trigger": "last_words",
                           "condition_type": "none",
                           "actions": [{
                               "action_type": "summon_follower",
                               "token_name": "腐臭的殭屍",
                               "secondary_value": 1,
                               "value": 2, "hp_value": 2,
                               "remove_last_words": True,
                               "side": "my"}]}]}},
    # Step111E：無心虐殺者‧菲亞（official_cht/ja 10272110，2費1/1
    # ；關鍵字由覆寫端 summon keyword=bane 補，此處只補費用）。
    "無心虐殺者‧菲亞": {"atk": 1, "hp": 1, "cost": 2,
                       "keywords": ["bane"],
                       "source": "official_cht/ja 10272110; Game8 ハートスローター・フィア Type=-", "tribes": []},
    # Step99 D1：1費1/1蝙蝠（夜魔衍生物）。Step102C 修正註記：
    # official_cht/ja 實有獨立條目 90051120（1費1/1【吸血】），
    # Step99 註記「無獨立卡條目」有誤；身材 1/1、費用 1 與原
    # 條目一致，僅補 keywords ["drain"]。
    "蝙蝠": {"atk": 1, "hp": 1, "cost": 1, "keywords": ["drain"],
             "tribes": [], "class_id": 5,
             "source": "official_cht 90051120 JT255B class5"},
    # Step99 D2：神聖獵鷹（10964120 能力(3)召喚；90061110，
    # 3費2/2疾馳，official_cht/ja）。Step102C 修正：此前
    # keywords 誤為 ["rush"]，官方為【疾馳】，改為 ["storm"]。
    "神聖獵鷹": {"atk": 2, "hp": 2, "cost": 3, "keywords": ["storm"],
             "source": "official_cht/ja 90061110; GameWith JP ホーリーファルコン Type=-", "tribes": [],
             "class_id": 6},
    # 線JU255B：聖炎猛虎 90061120 4費4/4【突進】class6
    # （10961210 咆哮的聖堂謝幕曲召喚，原無表缺突進）；
    # 神祕的創造物 90071150 3費4/5【守護】tribes[14]
    # 創造物/class7（10971310 次元的選定召喚，原無表
    # 缺守護與創造物特徵）。官方 CardList API cht。
    "聖炎猛虎": {"atk": 4, "hp": 4, "cost": 4,
                 "keywords": ["rush"], "tribes": [],
                 "class_id": 6,
                 "source": "official_cht 90061120 JU255B"},
    # 線JU255B：同名召喚體身分（召喚不觸發入場曲，帶
    # fanfare 分支供回手重打；謝幕曲/手牌觸發須保留）。
    # 鹿鷹獸 10961120 6費3/4突進，入場曲召喚2張同名；
    # 香風的轉變‧希硯 10914120 9費4/4，入場曲指定4傷、
    # 謝幕曲召喚同名、手牌中使用卡片時到回合結束消費-1。
    "鹿鷹獸": {"atk": 3, "hp": 4, "cost": 6,
               "keywords": ["rush"], "tribes": [],
               "class_id": 6,
               "source": "official_cht 10961120 JU255B",
               "effects_v2": {
                   "target_mode": "none",
                   "keywords": ["rush"], "branches": [
                       {"trigger": "fanfare",
                        "condition_type": "none",
                        "actions": [{
                            "action_type": "summon_follower",
                            "keyword": "rush",
                            "token_name": "鹿鷹獸",
                            "value": 3, "hp_value": 4,
                            "secondary_value": 2,
                            "side": "my"}]}]}},
    "香風的轉變‧希硯": {"atk": 4, "hp": 4, "cost": 9,
                         "keywords": [], "tribes": [],
                         "class_id": 1,
                         "source": "official_cht 10914120 JU255B",
                         "effects_v2": {
                             "target_mode": "opp_follower",
                             "keywords": [], "branches": [
                                 {"trigger": "fanfare",
                                  "condition_type": "none",
                                  "actions": [{
                                      "action_type":
                                          "dmg_follower",
                                      "target":
                                          "chosen_opp_follower",
                                      "value": 4}]},
                                 {"trigger": "last_words",
                                  "condition_type": "none",
                                  "actions": [{
                                      "action_type":
                                          "summon_follower",
                                      "token_name":
                                          "香風的轉變‧希硯",
                                      "value": 4, "hp_value": 4,
                                      "secondary_value": 1,
                                      "side": "my"}]},
                                 {"trigger": "hand_card_played",
                                  "condition_type": "none",
                                  "actions": [{
                                      "action_type":
                                          "cost_reduce_self",
                                      "duration":
                                          "until_end_of_turn",
                                      "value": 1}]}]}},
    # 線JQ255：純淨白狐 10061120 2費1/3守護；滄海虎鯨
    # 90041130 2費2/2突進海洋[17]（官方 cht 2026-12-15）。
    "純淨白狐": {"atk": 1, "hp": 3, "cost": 2, "keywords": ["ward"],
             "source": "official_cht 10061120", "tribes": [],
             "class_id": 6},
    "滄海虎鯨": {"atk": 2, "hp": 2, "cost": 2, "keywords": ["rush"],
             "source": "official_cht 90041130", "tribes": [17]},
    # Step102C：補 7 筆 token 靜態表（Step101 §1 缺條目）。
    # 全部身材／費用／關鍵字皆以 official_cht/ja 核對一致；
    # 條目只補身材與關鍵字，不寫效果（effects_v2 闕如者見註記）。
    # 伊萬里的小鬼（90074140，2費3/3突進）。
    "伊萬里的小鬼": {"atk": 3, "hp": 3, "cost": 2,
                    "keywords": ["rush"],
                    "source": "official_cht/ja 90074140; GameWith JP イマリの小鬼 Type=-", "tribes": []},
    # 古老的創造物（90071140，1費3/1突進）。
    "古老的創造物": {"atk": 3, "hp": 1, "cost": 1,
                    "tribes": [14], "class_id": 7,
                    "keywords": ["rush"],
                    "tribes": [14], "source": "official_cht/ja 90071140"},
    # 絢爛的創造物（90071160，3費2/2疾馳）。
    "絢爛的創造物": {"atk": 2, "hp": 2, "cost": 3,
                    "tribes": [14], "class_id": 7,
                    "keywords": ["storm"],
                    "tribes": [14], "source": "official_cht/ja 90071160"},
    # 懸絲人偶（90071110，0費1/1突進，超越者，特徵15）。
    # 線JS3 補 effects_v2 敵方回合結束自毀（官方日文
    # 「相手のターン終了時、これを破壊」；原只補身材，
    # 10571110 召喚的人偶不自毀）與 class_id。
    "懸絲人偶": {"atk": 1, "hp": 1, "cost": 0, "keywords": ["rush"],
                "tribes": [15], "class_id": 7,
                "source": "official_cht/ja 90071110",
                # 線JU255B：被召喚體須帶敵方回合結束破壞
                # （10972120 召喚；原只補身材/關鍵字）。
                "effects_v2": {
                    "target_mode": "none",
                    "keywords": ["rush"], "branches": [
                        {"trigger": "opp_end_of_turn",
                         "condition_type": "none",
                         "actions": [{
                             "action_type": "destroy_follower",
                             "target": "self"}]}]}},
    # 線C254：生成從者未知身材補表（此前 _generated_card
    # 一律落入 1費1/1 佔位）。
    # 凍劍冰晶‧伊芙（90014110，3費3/3疾馳+守護；Game8
    # 性能表 cost/atk/hp=3/3/3，repo 本體條目關鍵字一致）。
    "凍劍冰晶‧伊芙": {"atk": 3, "hp": 3, "cost": 3,
                    "keywords": ["storm", "ward"],
                    "source": "official_cht/ja 90014110/Game8"},
    # 改良型‧懸絲人偶（90071120，1費3/3突進，敵方回合
    # 結束時破壞自己；Game8/Gamerch 一致，repo 本體條目
    # 分支同此）。生成入手後打出與被召喚皆須帶此分支。
    "改良型‧懸絲人偶": {"atk": 3, "hp": 3, "cost": 1,
                    "keywords": ["rush"],
                    # 線JU255B：官方 tribes[15]（人偶）/class7，
                    # 原缺使 10972120 人偶進場觸發落空。
                    "tribes": [15], "class_id": 7,
                    "source": "official_cht/ja 90071120/Game8",
                    "effects_v2": {
                        "target_mode": "none",
                        "keywords": ["rush"], "branches": [
                            {"trigger": "opp_end_of_turn",
                             "condition_type": "none",
                             "actions": [{
                                 "action_type": "destroy_follower",
                                 "target": "self"}]}]}},
    # 鐵甲騎士（90021120，1費2/2，無關鍵字；repo 傳調
    # 聯絡兵 notes 明寫 official_cht 1費2/2，WB 卡表一致。
    # 注意 Shadowverse Evolve 版為2費，不適用 WB）。
    "鐵甲騎士": {"atk": 2, "hp": 2, "cost": 1, "keywords": [],
                "tribes": [2], "class_id": 2,
                "source": "official_cht 90021120; GameWith "
                          "Steelclad Knight Type=Officer (BH255)"},
    # 線JO255 官方 CardList API cht：騎士90021110 0費1/1士兵[2]；
    # 巨翼飛龍90041120 5費5/5威懾。原騎士列 ambiguous 待卡池
    # 確認，官方唯一身材已確認移出。
    "騎士": {"atk": 1, "hp": 1, "cost": 0, "keywords": [],
            "tribes": [2], "class_id": 2,
            "source": "official_cht 90021110 JO255/JT255B class2"},
    "巨翼飛龍": {"atk": 5, "hp": 5, "cost": 5, "class_id": 4,
                "keywords": ["intimidate"], "tribes": [],
                "source": "official_cht 90041120 JO255"},
    # 守護者巨像（90031120，3費3/3守護）。
    # 滄海虎鯨（90041130，2費2/2突進海洋，線JP255官方cht）。
    # 線JR255整合：同名召喚身分（官方 CardList API cht 2026-12-15）
    "新銳搭檔": {"atk": 2, "hp": 2, "cost": 2, "keywords": [],
            "tribes": [], "source": "official_cht 10512110"},
    "情念毒棘‧莉柯瑞絲": {"atk": 3, "hp": 4, "cost": 4,
            "keywords": ["rush", "bane"], "tribes": [],
            "source": "official_cht 10812120"},
    "拙劣的人偶": {"atk": 2, "hp": 1, "cost": 5, "keywords": [],
            "tribes": [], "source": "official_cht 10672110"},
    # 線JT255：愚劣的兵器複本補 effects（自己回合結束/
    # 進化時敵全體分配3傷；召喚不觸發入場曲故不帶 fanfare
    # 召喚段），原複本為無效果佔位。
    "愚劣的兵器": {"atk": 3, "hp": 4, "cost": 8, "keywords": [],
            "tribes": [], "source": "official_cht 10673110",
            "effects_v2": {
                "target_mode": "none", "keywords": [],
                "branches": [
                    {"trigger": "end_of_turn",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "distribute_damage",
                         "target": "all_opp_followers",
                         "value": 3}]},
                    {"trigger": "evolve",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "distribute_damage",
                         "target": "all_opp_followers",
                         "value": 3}]}]}},
    # 線JT255 token 補表（官方 CardList API cht 2026-12-15
    # 逐張核對；複本 effects 不帶 fanfare 召喚段，召喚不
    # 觸發入場曲）：
    # 商隊猛瑪象 10002120 7費10/10無技能。
    "商隊猛瑪象": {"atk": 10, "hp": 10, "cost": 7, "keywords": [],
            "tribes": [], "source": "official_cht 10002120"},
    # 歷險魔法書 10632120 3費3/3突進，謝幕曲手牌全增幅1。
    "歷險魔法書": {"atk": 3, "hp": 3, "cost": 3,
            "keywords": ["rush"], "tribes": [],
            "source": "official_cht 10632120",
            "effects_v2": {
                "target_mode": "none", "keywords": ["rush"],
                "branches": [
                    {"trigger": "last_words",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "spellboost_hand",
                         "value": 1}]}]}},
    # 熟成的海魚 10641120 2費2/2，謝幕曲回復主戰者1。
    "熟成的海魚": {"atk": 2, "hp": 2, "cost": 2, "keywords": [],
            "tribes": [], "source": "official_cht 10641120",
            "effects_v2": {
                "target_mode": "none", "keywords": [],
                "branches": [
                    {"trigger": "last_words",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "heal",
                         "target": "my_leader", "value": 1}]}]}},
    # 古老天刀‧沃拉萊 10644120 2費0/2必殺，天晶[19]；
    # 捨棄召喚同名、進化加天刀的深淵1、超進化額外+2。
    "古老天刀‧沃拉萊": {"atk": 0, "hp": 2, "cost": 2,
            "keywords": ["bane"], "tribes": [19],
            "source": "official_cht 10644120",
            "effects_v2": {
                "target_mode": "none", "keywords": ["bane"],
                "branches": [
                    {"trigger": "discarded",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "summon_follower",
                         "token_name": "古老天刀‧沃拉萊",
                         "secondary_value": 1, "value": 0,
                         "hp_value": 2, "side": "my"}]},
                    {"trigger": "evolve",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "add_to_hand",
                         "source": "generated",
                         "token_name": "天刀的深淵", "value": 1,
                         "filter_type": "spell",
                         "filter_cost": 2,
                         "generated_cost": 2}]},
                    {"trigger": "super_evolve",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "add_to_hand",
                         "source": "generated",
                         "token_name": "天刀的深淵", "value": 2,
                         "filter_type": "spell",
                         "filter_cost": 2,
                         "generated_cost": 2}]}]}},
    # 崇拜的聖騎士 10663110 6費2/4必殺+光紋，進化時
    # 破壞指定敵方從者（複本進化段）。
    "崇拜的聖騎士": {"atk": 2, "hp": 4, "cost": 6,
            "keywords": ["bane", "light_rune"], "tribes": [],
            "source": "official_cht 10663110",
            "effects_v2": {
                "target_mode": "none",
                "keywords": ["bane", "light_rune"],
                "light_rune": True,
                "branches": [
                    {"trigger": "evolve",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "destroy_follower",
                         "target": "chosen_opp_follower"}]}]}},
    "粗劣的玩具": {"atk": 1, "hp": 3, "cost": 6, "keywords": ["ward"],
            "tribes": [], "source": "official_cht 10671110"},
    "守護者巨像": {"atk": 3, "hp": 3, "cost": 3,
                  "keywords": ["ward"],
                  "tribes": [12], "source": "official_cht/ja 90031120"},
    # 線JS1：魔鋼騎兵同名複本（10072120 進化召喚1張、超進化
    # 合計2張；官方cht 5費4/4守護，複本進化/超進化分支同本體）。
    "魔鋼騎兵": {"atk": 4, "hp": 4, "cost": 5,
                 "keywords": ["ward"], "tribes": [],
                 "class_id": 7,
                 "source": "official_cht 10072120 線JS1",
                 "effects_v2": {
                     "target_mode": "none", "keywords": ["ward"],
                     "branches": [
                         {"trigger": "evolve",
                          "condition_type": "none",
                          "actions": [{
                              "action_type": "summon_follower",
                              "hp_value": 4, "keyword": "ward",
                              "secondary_value": 1,
                              "source": "generated",
                              "token_name": "魔鋼騎兵",
                              "value": 4}]},
                         {"trigger": "super_evolve",
                          "condition_type": "none",
                          "actions": [{
                              "action_type": "summon_follower",
                              "hp_value": 4, "keyword": "ward",
                              "secondary_value": 1,
                              "source": "generated",
                              "token_name": "魔鋼騎兵",
                              "value": 4}]}]}},
    # 怨靈（90051130，1費1/1疾馳）。Step156 補 effects_v2：
    # 離開戰場時消失（vanish_on_leave）＋自己回合結束消失，
    # 被召喚的怨靈複本亦然。
    "怨靈": {"atk": 1, "hp": 1, "cost": 1, "keywords": ["storm"],
            "tribes": [6], "class_id": 5,
            "source": "official_cht 90051130 Step156/JT255B class5",
            "effects_v2": {
                "target_mode": "none", "keywords": ["storm"],
                "vanish_on_leave": True, "branches": [
                    {"trigger": "end_of_turn",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "banish_follower",
                         "target": "self"}]}]}},
    # Step156：魅力飛怪複本（10732110 超進化召喚同名 4/2 突進；
    # 謝幕曲土之印+2、超進化土之秘術2再召喚2張；
    # CH255 官方 CardList API 核 3費（2026-12-15）；召喚不觸發入場曲，本卡無入場曲）。
    "魅力飛怪": {"atk": 4, "hp": 2, "cost": 3, "class_id": 3,
                 "keywords": ["rush"],
                 "source": "official 10732110 Step156; GameWith JP チャーミングモンスター Type=-", "tribes": [],
                 "effects_v2": {
                     "target_mode": "none", "keywords": ["rush"],
                     "branches": [
                         {"trigger": "last_words",
                          "condition_type": "none",
                          "actions": [{
                              "action_type": "add_earth_sigil",
                              "value": 2}]},
                         {"trigger": "super_evolve",
                          "condition_type": "earth_rite",
                          "condition_threshold": 2,
                          "actions": [{
                              "action_type": "summon_follower",
                              "token_name": "魅力飛怪",
                              "secondary_value": 2, "value": 4,
                              "hp_value": 2, "keyword": "rush",
                              "side": "my"}]}]}},
    # Step156：迷人的傑作複本（10734120 超進化召喚同名 4/8 守護；
    # 謝幕曲土之秘術2敵主戰者3傷；
    # CH255 官方 CardList API 核 8費（2026-12-15）；
    # 召喚不觸發入場曲，故不帶 fanfare 全體6傷）。
    "迷人的傑作": {"atk": 4, "hp": 8, "cost": 8, "class_id": 3,
                   "keywords": ["ward"],
                   "source": "official 10734120 Step156; GameWith JP ラブリーマスターピース Type=-", "tribes": [],
                   "effects_v2": {
                       "target_mode": "none",
                       "keywords": ["ward"], "branches": [
                           # 線JT255B 入場曲全體6傷（生成/回手打出
                           # 時；被召喚不觸發 fanfare）
                           {"trigger": "fanfare",
                            "condition_type": "none",
                            "actions": [{
                                "action_type": "dmg_all_opp",
                                "target": "all_opp_followers",
                                "value": 6}]},
                           {"trigger": "last_words",
                            "condition_type": "earth_rite",
                            "condition_threshold": 2,
                            "actions": [{
                                "action_type": "dmg_face",
                                "target": "opp_leader",
                                "value": 3}]},
                           {"trigger": "super_evolve",
                            "condition_type": "none",
                            "actions": [{
                                "action_type": "summon_follower",
                                "token_name": "迷人的傑作",
                                "secondary_value": 1, "value": 4,
                                "hp_value": 8, "keyword": "ward",
                                "side": "my"}]}]}},
    # Step156：解析的創造物（90071130，1/1，進入戰場時抽1；
    # 被召喚亦觸發 self_entered）。線M254：費用1（街頭疾走
    # 查證解析/古老皆1費）、tribes 創造物14/class 超越者7，
    # 生成/回手不靠卡名子字串判定融合素材。
    # CH255 官方 CardList API 核 1費（2026-12-15）。
    "解析的創造物": {"atk": 1, "hp": 1, "cost": 1,
                     "tribes": [14], "class_id": 7,
                     "keywords": [],
                     "tribes": [14], "source": "official 90071130 Step156",
                     "effects_v2": {
                         "target_mode": "none", "keywords": [],
                         "branches": [
                             {"trigger": "self_entered",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "draw",
                                  "value": 1}]}]}},
    # Step157：天命子彈‧峇妮＆峇儂複本（10824110 入場曲召喚
    # 同名 4/4 突進；進化時加亡命者的槍擊入手；
    # CH255 官方 CardList API 核 5費（2026-12-15）；召喚不觸發入場曲，故不帶 fanfare 召喚/協作段）。
    "天命子彈‧峇妮＆峇儂": {"atk": 4, "hp": 4, "cost": 5,
                     "keywords": ["rush"],
                     "source": "official 10824110 Step157; GameWith JP 天命の弾丸バニー&バロン Type=-", "tribes": [],
                     "effects_v2": {
                         "target_mode": "none", "keywords": ["rush"],
                         "branches": [
                             {"trigger": "evolve",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "add_to_hand",
                                  "source": "generated",
                                  "token_name": "亡命者的槍擊",
                                  "value": 1}]}]}},
    # 線JU255Ab（10008 命運典錄逐張稽核，官方 CardList API
    # cht 2026-12-15）：召喚體查無 token 表原缺關鍵字/費用/
    # 特徵/非入場曲分支。召喚不觸發入場曲，故複本 effects_v2
    # 不帶 fanfare（天命子彈前例）；[近似]回手後重打入場曲
    # 不發動，同既有複本通例。
    # 溫柔讀心者‧米榭兒 10813110 6費1/1守護（10812120 召喚）。
    "溫柔讀心者‧米榭兒": {"atk": 1, "hp": 1, "cost": 6,
                     "keywords": ["ward"], "tribes": [],
                     "class_id": 1,
                     "source": "official_cht 10813110 JU255Ab",
                     "effects_v2": {"target_mode": "none",
                                    "keywords": ["ward"],
                                    "branches": []}},
    # 娜哈特的私兵 90021130 3費4/4士兵[2]（10821110 召喚）。
    "娜哈特的私兵": {"atk": 4, "hp": 4, "cost": 3,
                     "keywords": [], "tribes": [2],
                     "class_id": 2,
                     "source": "official_cht 90021130 JU255Ab"},
    # 異形 90022110 2費4/1突進（10822310 爆能召喚3張）。
    "異形": {"atk": 4, "hp": 1, "cost": 2,
             "keywords": ["rush"], "tribes": [],
             "class_id": 2,
             "source": "official_cht 90022110 JU255Ab"},
    # 閃亮之音‧凜菲＆洛蘿 10842110 5費3/4突進+回合結束
    # 加滄海虎鯨入手（入場曲召喚同名複本）。
    "閃亮之音‧凜菲＆洛蘿": {"atk": 3, "hp": 4, "cost": 5,
                     "keywords": ["rush"], "tribes": [],
                     "class_id": 4,
                     "source": "official_cht 10842110 JU255Ab",
                     "effects_v2": {
                         "target_mode": "none",
                         "keywords": ["rush"], "branches": [
                             {"trigger": "end_of_turn",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "add_to_hand",
                                  "filter_cost": 2,
                                  "filter_type": "follower",
                                  "generated_cost": 2,
                                  "token_name": "滄海虎鯨",
                                  "value": 1}]}]}},
    # 治癒的修女 10061110 6費3/5守護（10861120 召喚；
    # 入場曲回復5召喚不觸發，不帶）。
    "治癒的修女": {"atk": 3, "hp": 5, "cost": 6,
                     "keywords": ["ward"], "tribes": [],
                     "class_id": 6,
                     "source": "official_cht 10061110 JU255Ab",
                     "effects_v2": {"target_mode": "none",
                                    "keywords": ["ward"],
                                    "branches": []}},
    # 天陽使徒‧亞狄德 10862110 8費6/7守護光紋；謝幕曲
    # 召喚同名（召喚動作 remove_last_words 剝除複本謝幕曲）、
    # 超進化時破壞指定敵從者。
    "天陽使徒‧亞狄德": {"atk": 6, "hp": 7, "cost": 8,
                     "keywords": ["ward", "light_rune"],
                     "tribes": [], "class_id": 6,
                     "source": "official_cht 10862110 JU255Ab",
                     "effects_v2": {
                         "target_mode": "none",
                         "keywords": ["ward", "light_rune"],
                         "light_rune": True, "branches": [
                             {"trigger": "last_words",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "summon_follower",
                                  "hp_value": 7,
                                  "remove_last_words": True,
                                  "secondary_value": 1,
                                  "side": "my",
                                  "token_name": "天陽使徒‧亞狄德",
                                  "value": 6}]},
                             {"trigger": "super_evolve",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "destroy_follower",
                                  "target": "chosen_opp_follower",
                                  "value": 0}]}]}},
    # 希望的光彩‧莉迪耶爾 10864120 5費2/4；進化時獲得
    # 紋章（倒數1，謝幕曲召喚同名並使其進化，定義同本體
    # override）。紋章召喚的複本進化時再獲紋章，同卡面語意。
    "希望的光彩‧莉迪耶爾": {"atk": 2, "hp": 4, "cost": 5,
                     "keywords": [], "tribes": [],
                     "class_id": 6,
                     "source": "official_cht 10864120 JU255Ab",
                     "effects_v2": {
                         "target_mode": "none", "keywords": [],
                         "branches": [
                             {"trigger": "evolve",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "gain_emblem",
                                  "emblem_countdown": 1,
                                  "token_name":
                                      "希望的光彩‧莉迪耶爾",
                                  "value": 0,
                                  "emblem_branches": [{
                                      "trigger": "last_words",
                                      "condition_type": "none",
                                      "actions": [
                                          {"action_type":
                                               "summon_follower",
                                           "hp_value": 4,
                                           "secondary_value": 1,
                                           "side": "my",
                                           "token_name":
                                               "希望的光彩‧莉迪耶爾",
                                           "value": 2},
                                          {"action_type":
                                               "evolve_follower",
                                           "target": "just_summoned",
                                           "value": 0}]}]}]}]}},
    # 平凡的幸福‧庫倫特司 10871110 7費7/7守護；謝幕曲
    # 召喚同名（remove_last_words 剝除複本謝幕曲）。
    "平凡的幸福‧庫倫特司": {"atk": 7, "hp": 7, "cost": 7,
                     "keywords": ["ward"], "tribes": [],
                     "class_id": 7,
                     "source": "official_cht 10871110 JU255Ab",
                     "effects_v2": {
                         "target_mode": "none",
                         "keywords": ["ward"], "branches": [
                             {"trigger": "last_words",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "summon_follower",
                                  "hp_value": 7,
                                  "remove_last_words": True,
                                  "secondary_value": 1,
                                  "side": "my",
                                  "token_name": "平凡的幸福‧庫倫特司",
                                  "value": 7}]}]}},
    # Step157：狂樂的襲擊者複本（10942110 本體 1/2 疾馳；
    # 10943110 進化召喚。攻擊時若上個自己回合自己從者曾攻擊
    # 主戰者，回合結束前自身+1/+0；
    # CH255 官方 CardList API 核 2費（2026-12-15））。
    "狂樂的襲擊者": {"atk": 1, "hp": 2, "cost": 2,
                "keywords": ["storm"],
                "source": "official 10942110 Step157; GameWith JP 絶倒の襲撃者 Type=-", "tribes": [],
                "effects_v2": {
                    "target_mode": "none", "keywords": ["storm"],
                    "branches": [
                        {"trigger": "strike",
                         "condition_type": "threshold",
                         "condition_metric":
                             "prev_turn_attacked_leader",
                         "condition_op": ">=",
                         "condition_threshold": 1,
                         "actions": [{
                             "action_type": "buff_self",
                             "duration": "until_end_of_turn",
                             "secondary_value": 0,
                             "target": "self", "value": 1}]}]}},
    # 費心的雜役（11031110，3費3/3守護）。線JV255：補
    # effects_v2，召喚複本帶護符策動+1/+1（入場曲召喚物證
    # 召喚不觸發，仍寫供入手打出）。
    "費心的雜役": {"atk": 3, "hp": 3, "cost": 3,
                  "keywords": ["ward"], "tribes": [],
                  "source": "official_cht/ja 11031110",
                  "effects_v2": {
                      "target_mode": "none",
                      "keywords": ["ward"], "branches": [
                          {"trigger": "fanfare",
                           "condition_type": "none",
                           "actions": [{
                               "action_type": "summon_follower",
                               "filter_type": "amulet",
                               "hp_value": 0, "secondary_value": 1,
                               "side": "my",
                               "token_name": "神域的物證",
                               "value": 0}]},
                          {"trigger": "amulet_act",
                           "condition_type": "none",
                           "actions": [{
                               "action_type": "buff_self",
                               "value": 1, "secondary_value": 1,
                               "target": "self"}]}]}},
    # Step71：Nai 截圖卡面（2費2/2突進；本場其他同名進場
    # 5張以上時進場+3/+3）。被召喚亦觸發 self_entered。
    "入神的實驗體": {
        "atk": 2, "hp": 2, "cost": 2, "keywords": ["rush"],
        "source": "card face: Sephie Runecraft token; GameWith JP 没入の実験体 Type=-", "tribes": [],
        "effects_v2": {
            "target_mode": "none", "keywords": ["rush"],
            "is_earth_sigil": False,
            "branches": [{
                "trigger": "self_entered",
                "condition_type": "threshold",
                "condition_threshold": 5,
                "condition_metric":
                    "my_other_same_name_entered_count",
                "condition_op": ">=",
                "condition_card_name": "入神的實驗體",
                "choose_group": 0,
                "actions": [{
                    "action_type": "buff_self", "value": 3,
                    "secondary_value": 3, "keyword": "",
                    "target": "self"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    # Step91：融合變身目標（90072110 進攻的創造物 / 90072120 堡壘的
    # 創造物以 transform_follower 變身至此；身材與回合結束效果皆
    # 為官網原文。α 自身的融合變身至卓絕的創造物Ω另需融合種類
    # metric，不在本步範圍，見 STEP91_REPORT.md）。
    # Step99B：α 自身融合變身已建模——effects_v2 補 fusion_target
    # （「破滅的創造物」子字串匹配 β/γ）與 hand_fusion 分支：
    # 融合種類數==2 時以 transform_self_in_hand 變身為卓絕的
    # 創造物Ω（出牌前變身，Ω 入場曲照常發動）。
    # Step102B：fusion_target_names 精確列出可融合素材
    # （β/γ）；sim 具名清單優先精確卡名比對，α 自身不再被
    # 誤當成素材，且單次出牌可融 β+γ 兩種（種類數==2 可達）。
    "破滅的創造物α": {
        "atk": 3, "hp": 5, "cost": 5, "keywords": [],
        "tribes": [14], "class_id": 7,
        "source": "official_cht/ja 90073110",
        "effects_v2": {
            "target_mode": "none", "keywords": [],
            "is_earth_sigil": False,
            "fusion_target": "破滅的創造物",
            "fusion_target_names": ["破滅的創造物β",
                                    "破滅的創造物γ"],
            "branches": [
                {"trigger": "hand_fusion",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_kind_count",
                 "condition_op": "==", "condition_threshold": 2,
                 "actions": [{
                     "action_type": "transform_self_in_hand",
                     "token_name": "卓絕的創造物Ω", "value": 10,
                     "hp_value": 10, "target": "self"}]},
                {"trigger": "end_of_turn",
                 "condition_type": "none",
                 "actions": [{
                     "action_type": "heal", "value": 3,
                     "target": "my_leader"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    # Step99B：卓絕的創造物Ω（90074110，10費10/10疾馳/守護/光紋；
    # 光紋依編譯慣例為 untargetable=true + light_rune 標記）。
    # 入場曲：敵全體從者5傷＋回復主戰者5。
    "卓絕的創造物Ω": {
        "atk": 10, "hp": 10, "cost": 10,
        "tribes": [14], "class_id": 7,
        "keywords": ["rush", "ward", "light_rune"],
        "tribes": [14], "source": "official_cht/ja 90074110",
        "effects_v2": {
            "target_mode": "none",
            "keywords": ["rush", "ward", "light_rune"],
            "is_earth_sigil": False,
            "untargetable": True, "light_rune": True,
            "branches": [{
                "trigger": "fanfare",
                "condition_type": "none",
                "actions": [
                    {"action_type": "dmg_all_opp", "value": 5,
                     "target": "all_opp_followers"},
                    {"action_type": "heal", "value": 5,
                     "target": "my_leader"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    # Step99B：進攻的創造物（90072110，3費5/1突進）與堡壘的
    # 創造物（90072120，3費1/5守護）。effects_v2 同其
    # effect_overrides 覆寫（融合創造物卡，依融合消費合計變身
    # α/β/γ），供未來/過往之核變身（transform_self_in_hand）
    # 與召喚/生成路徑取用。
    "進攻的創造物": {
        "atk": 5, "hp": 1, "cost": 3, "keywords": ["rush"],
        "tribes": [14], "class_id": 7,
        "source": "official_cht/ja 90072110",
        "effects_v2": {
            "target_mode": "none", "keywords": ["rush"],
            "is_earth_sigil": False,
            "fusion_target": "創造物",
            "branches": [
                {"trigger": "fanfare",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_cost_sum",
                 "condition_op": "==", "condition_threshold": 1,
                 "actions": [{"action_type": "transform_follower",
                              "token_name": "破滅的創造物α",
                              "value": 3, "hp_value": 5,
                              "target": "self"}]},
                {"trigger": "fanfare",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_cost_sum",
                 "condition_op": "==", "condition_threshold": 2,
                 "actions": [{"action_type": "transform_follower",
                              "token_name": "破滅的創造物β",
                              "value": 4, "hp_value": 4,
                              "target": "self"}]},
                {"trigger": "fanfare",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_cost_sum",
                 "condition_op": ">=", "condition_threshold": 3,
                 "actions": [{"action_type": "transform_follower",
                              "token_name": "破滅的創造物γ",
                              "value": 5, "hp_value": 3,
                              "target": "self"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    "堡壘的創造物": {
        "atk": 1, "hp": 5, "cost": 3, "keywords": ["ward"],
        "tribes": [14], "class_id": 7,
        "source": "official_cht/ja 90072120",
        "effects_v2": {
            "target_mode": "none", "keywords": ["ward"],
            "is_earth_sigil": False,
            "fusion_target": "創造物",
            "branches": [
                {"trigger": "fanfare",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_cost_sum",
                 "condition_op": "==", "condition_threshold": 1,
                 "actions": [{"action_type": "transform_follower",
                              "token_name": "破滅的創造物α",
                              "value": 3, "hp_value": 5,
                              "target": "self"}]},
                {"trigger": "fanfare",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_cost_sum",
                 "condition_op": "==", "condition_threshold": 2,
                 "actions": [{"action_type": "transform_follower",
                              "token_name": "破滅的創造物β",
                              "value": 4, "hp_value": 4,
                              "target": "self"}]},
                {"trigger": "fanfare",
                 "condition_type": "threshold",
                 "condition_metric": "self_fusion_cost_sum",
                 "condition_op": ">=", "condition_threshold": 3,
                 "actions": [{"action_type": "transform_follower",
                              "token_name": "破滅的創造物γ",
                              "value": 5, "hp_value": 3,
                              "target": "self"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    # Step99B：天晶的魔手（10631110，1費1/1突進；90034330
    # 天晶的深淵召喚對象）。此前無靜態表，召喚以 1/1 佔位且
    # 無費用/關鍵字；現補官網身材（既有覆寫召喚亦同步受益）。
    "天晶的魔手": {
        "atk": 1, "hp": 1, "cost": 1, "keywords": ["rush"],
        # 線JT255：官方 tribes[19]（天晶），原缺特徵判定。
        "tribes": [19],
        "source": "official_cht/ja 10631110"},
    "破滅的創造物β": {
        "atk": 4, "hp": 4, "cost": 5, "keywords": [],
        "tribes": [14], "class_id": 7,
        "source": "official_cht/ja 90073120",
        "effects_v2": {
            "target_mode": "none", "keywords": [],
            "is_earth_sigil": False,
            "branches": [{
                "trigger": "end_of_turn",
                "condition_type": "none",
                "actions": [{
                    "action_type": "dmg_face", "value": 3,
                    "target": "opp_leader"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    "破滅的創造物γ": {
        "atk": 5, "hp": 3, "cost": 5, "keywords": [],
        "tribes": [14], "class_id": 7,
        "source": "official_cht/ja 90073130",
        "effects_v2": {
            "target_mode": "none", "keywords": [],
            "is_earth_sigil": False,
            "branches": [{
                "trigger": "end_of_turn",
                "condition_type": "none",
                "actions": [{
                    "action_type": "dmg_all_opp", "value": 3,
                    "target": "all_opp_followers"}]}],
            "needs_llm": False, "unparsed_segments": []}},
    # Step103B：勇烈的士兵（10621110，2費2/2【突進】，
    # official_cht/ja；10622310 威武行軍紋章召喚體，召喚身材
    # 亦以 10624110 前例明文寫入覆寫，token_stats 供
    # fill_token_stats／sim token 查表補齊費用與關鍵字）。
    "勇烈的士兵": {"atk": 2, "hp": 2, "cost": 2,
                "keywords": ["rush"],
                "source": "official_cht/ja 10621110; AppMedia 勇烈の兵士 Type=空", "tribes": []},
    # 線BN255：勇烈的士兵 AppMedia Type=空，tribes=[]
    # 明示無特徵（取代 BH255 未查證不補）。
    # 線BH255 特徵 token 補齊（GameWith Type 欄查證）：
    # 骷髏士兵 Skeleton=Departed 死者[6]（非士兵[2]，名稱
    # 子字串原誤判）、0費1/1；新綠的妖精 Springbloom Fairy
    # =Pixie 妖精[5]、2費1/1守護、自己回合結束進化；
    # 鐵甲騎士 Steelclad Knight=Officer 士兵[2]、1費2/2。
    # 蝙蝠 Bat GameWith Type="-" 無特徵，tribes=[] 明示
    # （非未知）；妖精 Fairy 官方 tribes[5]（線JU255B 更正
    # BH255 的 GameWith Type="-"），_trait_ok 不以名稱誤判。
    # 線JV255：指定生成 token 缺表補齊（官方 CardList API
    # cht 2026-12-15；原召喚缺關鍵字/費用/特徵）
    "壯麗大神隼": {"atk": 4, "hp": 4, "cost": 6,
                  "keywords": ["storm"], "tribes": [],
                  "source": "official_cht 90061130"},
    "熾炎幼龍": {"atk": 1, "hp": 1, "cost": 1,
                "keywords": ["intimidate"], "tribes": [],
                "source": "official_cht 90041110"},
    "群狼的侍奉者": {"atk": 4, "hp": 3, "cost": 7,
                    "keywords": ["rush"], "tribes": [],
                    "source": "official_cht 11011120",
                    "effects_v2": {
                        "target_mode": "none",
                        "keywords": ["rush"], "branches": [
                            {"trigger": "evolve",
                             "condition_type": "none",
                             "actions": [{
                                 "action_type": "summon_follower",
                                 "hp_value": 3, "secondary_value": 2,
                                 "side": "my",
                                 "token_name": "群狼的侍奉者",
                                 "value": 4,
                                 "keyword": "rush"}]}]}},
    "新綠的妖精": {"atk": 1, "hp": 1, "cost": 2,
                  "keywords": ["ward"], "tribes": [5],
                  "source": "GameWith Springbloom Fairy "
                            "Type=Pixie",
                  "effects_v2": {
                      "target_mode": "none",
                      "keywords": ["ward"], "branches": [
                          {"trigger": "end_of_turn",
                           "condition_type": "none",
                           "actions": [{
                               "action_type": "evolve_follower",
                               "target": "self"}]}]}},
    # 鐵甲騎士（BH255 Type=Officer 士兵[2]）條目已合併至
    # 上方線C254 鐵甲騎士（單一條目，避免重複鍵）。
    # 線JT255B 同名複本完整身分（官方CardList API cht
    # 2026-12-15逐張原文；effects 與本體 override 一致，
    # fanfare 僅打出時觸發、被召喚不觸發）：
    # 神事記者 10702110 3費3/2 class0 謝幕抽1/超進化召喚2同名
    "神事記者": {"atk": 3, "hp": 2, "cost": 3, "class_id": 0,
                "keywords": [], "tribes": [],
                "source": "official_cht 10702110 JT255B",
                "effects_v2": {"target_mode": "none", "keywords": [],
                    "branches": [
                        {"trigger": "last_words",
                         "condition_type": "none",
                         "actions": [{"action_type": "draw",
                                      "value": 1}]},
                        {"trigger": "super_evolve",
                         "condition_type": "none",
                         "actions": [{
                             "action_type": "summon_follower",
                             "token_name": "神事記者",
                             "secondary_value": 2, "value": 3,
                             "hp_value": 2, "side": "my"}]}]}},
    # 特別註記目標‧赫萊哈妮 10704110 6費1/4 class0
    "特別註記目標‧赫萊哈妮": {
        "atk": 1, "hp": 4, "cost": 6, "class_id": 0,
        "keywords": [], "tribes": [],
        "source": "official_cht 10704110 JT255B",
        "effects_v2": {"target_mode": "none", "keywords": [],
            "branches": [
                {"trigger": "strike",
                 "condition_type": "strike_vs_follower",
                 "actions": [
                     {"action_type": "gain_keyword",
                      "keyword": "barrier", "target": "self"},
                     {"action_type": "mark_vanish",
                      "target": "attacker"}]},
                {"trigger": "last_words",
                 "condition_type": "none",
                 "actions": [{
                     "action_type": "gain_emblem",
                     "token_name": "紋章：特別註記目標‧赫萊哈妮",
                     "emblem_countdown": 2,
                     "emblem_branches": [{
                         "trigger": "last_words",
                         "condition_type": "none",
                         "actions": [
                             {"action_type": "summon_follower",
                              "token_name":
                                  "特別註記目標‧赫萊哈妮",
                              "secondary_value": 1, "value": 1,
                              "hp_value": 4, "side": "my"},
                             {"action_type": "evolve_follower",
                              "target": "just_summoned"}]}]}]}]}},
    # 萬食的弒滅者‧菈菈安瑟姆 10734110 6費4/4 class3 tribes[20] 光紋
    "萬食的弒滅者‧菈菈安瑟姆": {
        "atk": 4, "hp": 4, "cost": 6, "class_id": 3,
        "keywords": ["light_rune"], "tribes": [20],
        "source": "official_cht 10734110 JT255B",
        "effects_v2": {"target_mode": "opp_follower",
            "keywords": ["light_rune"], "light_rune": True,
            "branches": [
                {"trigger": "fanfare",
                 "condition_type": "earth_rite",
                 "condition_threshold": 1,
                 "actions": [{
                     "action_type": "gain_emblem",
                     "token_name": "紋章：萬食的弒滅者‧菈菈安瑟姆",
                     "emblem_countdown": 1,
                     "emblem_branches": [{
                         "trigger": "opp_end_of_turn",
                         "condition_type": "none",
                         "actions": [
                             {"action_type": "summon_follower",
                              "token_name":
                                  "萬食的弒滅者‧菈菈安瑟姆",
                              "secondary_value": 1, "value": 4,
                              "hp_value": 4, "keyword": "light_rune",
                              "side": "my"},
                             {"action_type": "evolve_follower",
                              "target": "just_summoned",
                              "target_count": 1}]}]}]},
                {"trigger": "evolve",
                 "condition_type": "earth_rite",
                 "condition_threshold": 1,
                 "actions": [{
                     "action_type": "destroy_opp_follower",
                     "target": "chosen_opp_follower",
                     "target_count": 1}]}]}},
    # 傳播的龍人 10741110 2費2/1 class4 突進 爆能4召喚2同名
    "傳播的龍人": {"atk": 2, "hp": 1, "cost": 2, "class_id": 4,
                  "keywords": ["rush"], "tribes": [],
                  "source": "official_cht 10741110 JT255B",
                  "effects_v2": {"target_mode": "none",
                      "keywords": ["rush"], "branches": [
                          {"trigger": "fanfare",
                           "condition_type": "enhance",
                           "condition_threshold": 4,
                           "actions": [{
                               "action_type": "summon_follower",
                               "token_name": "傳播的龍人",
                               "secondary_value": 2, "value": 2,
                               "hp_value": 1, "keyword": "rush",
                               "side": "my"}]}]}},
    # 營利的支援者 10761110 4費3/2 class6 突進/謝幕抽1
    "營利的支援者": {"atk": 3, "hp": 2, "cost": 4, "class_id": 6,
                    "keywords": ["rush"], "tribes": [],
                    "source": "official_cht 10761110 JT255B",
                    "effects_v2": {"target_mode": "none",
                        "keywords": ["rush"], "branches": [
                            {"trigger": "fanfare",
                             "condition_type": "threshold",
                             "condition_metric": "my_amulet_count",
                             "condition_op": ">=",
                             "condition_threshold": 3,
                             "actions": [{
                                 "action_type": "summon_follower",
                                 "token_name": "營利的支援者",
                                 "secondary_value": 1, "value": 3,
                                 "hp_value": 2, "keyword": "rush",
                                 "side": "my"}]},
                            {"trigger": "last_words",
                             "condition_type": "none",
                             "actions": [{"action_type": "draw",
                                          "value": 1}]}]}},
    # 酷炫舞者 10771120 7費5/4 class7 突進 入場召喚1/2同名
    "酷炫舞者": {"atk": 5, "hp": 4, "cost": 7, "class_id": 7,
                "keywords": ["rush"], "tribes": [],
                "source": "official_cht 10771120 JT255B",
                "effects_v2": {"target_mode": "none",
                    "keywords": ["rush"], "branches": [
                        {"trigger": "fanfare",
                         "condition_type": "threshold",
                         "condition_metric":
                             "artifact_kinds_entered",
                         "condition_op": "<",
                         "condition_threshold": 3,
                         "actions": [{
                             "action_type": "summon_follower",
                             "token_name": "酷炫舞者",
                             "secondary_value": 1, "value": 5,
                             "hp_value": 4, "keyword": "rush",
                             "side": "my"}]},
                        {"trigger": "fanfare",
                         "condition_type": "threshold",
                         "condition_metric":
                             "artifact_kinds_entered",
                         "condition_op": ">=",
                         "condition_threshold": 3,
                         "actions": [{
                             "action_type": "summon_follower",
                             "token_name": "酷炫舞者",
                             "secondary_value": 2, "value": 5,
                             "hp_value": 4, "keyword": "rush",
                             "side": "my"}]}]}},
    # 神祕的創造物 90071150 3費4/5守護 class7 tribes[14]
    "神祕的創造物": {"atk": 4, "hp": 5, "cost": 3, "class_id": 7,
                    "keywords": ["ward"], "tribes": [14],
                    "source": "official_cht 90071150 JT255B",
                    "effects_v2": {"target_mode": "none",
                        "keywords": ["ward"], "branches": []}},
}

# 語料出現但身材衝突/未知，不收表（動態卡池若唯一可覆蓋）。
AMBIGUOUS_TOKEN_NAMES = {
    "鋼鐵巨像": "語料僅具名召喚、無身材資訊（合成範例），維持 needs_llm",
    "土之印": "護符而非從者，土印計數另行處理，不入從者身材表",
}

# 線I254：具名護符 token（非從者，不入身材表）。召喚此類
# token 須以 filter_type=amulet 登記護符實體，否則 compile
# 查不到身材、sim 落入 1/1 從者佔位。身分來源：各卡本體
# override reading_notes（official_cht/ja）與 sim
# AMULET_SUMMON_MAP（戰慄的海賊旗 90021210 倒數7、月影指環
# 90064210 倒數1、新約‧黑/白之章 90074220/90074210 倒數1、
# 神域的物證 1費證據護符）。
AMULET_TOKEN_NAMES = {
    "神域的物證", "戰慄的海賊旗", "月影指環",
    # 線JO255：官方 90071210/90071220 type2 護符，原不在表
    # 使增加到手牌誤標 needs_llm
    "未來之核", "過往之核",
    "新約‧黑之章", "新約‧白之章",
}

_STRIP_CHARS = "「」《》\"' " + chr(0x3010) + chr(0x3011)


def normalize_token_name(name) -> str:
    """正規化 token 名：去引號括號、空白與尾隨標點。"""
    s = str(name or "").strip().strip(_STRIP_CHARS)
    s = re.sub(r"\s+", "", s)
    return s.strip("。；;，,、")


def is_amulet_token(name) -> bool:
    """具名 token 是否為已知護符（線I254，見 AMULET_TOKEN_NAMES）。"""
    return normalize_token_name(name) in AMULET_TOKEN_NAMES


def lookup_token(name, extra_map=None):
    """查 token 身材；extra_map（卡池動態表）優先於靜態表。

    回傳 dict（atk/hp/cost/keywords/source）或 None（未知，
    呼叫端須標 needs_llm 或維持佔位，不可臆測）。
    """
    key = normalize_token_name(name)
    if not key:
        return None
    if extra_map:
        # Step29（Gemini 審查 Step28 #5）：正規化鍵先 O(1) 直查
        # （build_token_stat_map 產出即正規化鍵，為常態路徑），
        # 未命中才線性掃描未正規化鍵（Step28A 自查的容錯）。
        hit = extra_map.get(key)
        if hit is not None:
            return dict(hit)
        for k, v in extra_map.items():
            if normalize_token_name(k) == key:
                return dict(v)
    hit = TOKEN_STAT_MAP.get(key)
    return dict(hit) if hit else None


def build_token_stat_map(cards):
    """由卡池建具名 token 身材表。

    cards: dict[id, card] 或 iterable[card]。只收 type=follower
    且 atk/hp 可解析者；同名身材（含費用/關鍵字）完全一致才收，
    不一致列入 ambiguous 並排除。回傳 (stat_map, ambiguous)。
    靜態表不在此合併，lookup_token 以 extra 優先、靜態墊底。
    """
    values = cards.values() if isinstance(cards, dict) else (cards or [])
    by_name = {}
    ambiguous = set()
    for card in values:
        if not isinstance(card, dict) or card.get("type") != "follower":
            continue
        name = normalize_token_name(card.get("name"))
        if not name:
            continue
        # Step28A 自查：atk/hp 缺失或 hp<=0/atk<0 的髒資料不收
        # （原版缺欄位以 0 收表，召喚出 0 血 token）；cost 缺失
        # 維持 None 不臆測 0 費（與靜態表原則一致）；keywords
        # 為字串時不拆字元。
        if card.get("atk") is None or card.get("hp") is None:
            continue
        try:
            atk, hp = int(card["atk"]), int(card["hp"])
            cost = (None if card.get("cost") is None
                    else int(card["cost"]))
        except (TypeError, ValueError):
            continue
        if atk < 0 or hp <= 0 or (cost is not None and cost < 0):
            continue
        raw_kw = card.get("keywords") or []
        if isinstance(raw_kw, str):
            raw_kw = [raw_kw]
        effects_v2 = card.get("effects_v2") or {}
        # Step71：卡池 token 的常駐關鍵字可能只在 effects_v2；
        # 召喚模板須一併保留，否則突進/進場效果會遺失。
        kw = tuple(sorted({str(k) for k in raw_kw}
                          | {str(k) for k in
                             effects_v2.get("keywords") or []}))
        entry = {"atk": atk, "hp": hp, "cost": cost,
                 "keywords": list(kw), "source": "card_pool"}
        # 線BH255+CP255：卡池 tribes 一併承載（含明示 []
        # 無特徵，與缺欄位未知區分），召喚/生成 token
        # 特徵判定不再靠名稱子字串；非 list/tuple 不捏造。
        tribes = card.get("tribes")
        if isinstance(tribes, (list, tuple)):
            try:
                entry["tribes"] = [int(t) for t in tribes]
            except (TypeError, ValueError):
                pass
        if effects_v2:
            entry["effects_v2"] = copy.deepcopy(effects_v2)
        prev = by_name.get(name)
        if prev is None:
            by_name[name] = entry
        elif (prev["atk"], prev["hp"], prev["cost"],
              tuple(prev["keywords"]),
              tuple(prev.get("tribes") or ()),
              prev.get("effects_v2")) != (
                  atk, hp, cost, kw,
                  tuple(entry.get("tribes") or ()),
                  entry.get("effects_v2")):
            ambiguous.add(name)
    for name in ambiguous:
        by_name.pop(name, None)
    return by_name, sorted(ambiguous)


def unknown_token_names(names, extra_map=None) -> list:
    """給定 token 名清單，回傳查不到身材者（補表/needs_llm 清單）。"""
    out = []
    for n in names or []:
        key = normalize_token_name(n)
        if key and lookup_token(key, extra_map) is None \
                and key not in out:
            out.append(key)
    return out
