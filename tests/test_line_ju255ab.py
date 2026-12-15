# -*- coding: utf-8 -*-
"""線JU255Ab：指定卡包10008命運典錄78張主動稽核（重派）。

官方 CardList API cht 原文 fixture（2026-12-15 實抓
https://shadowverse-wb.com/web/CardList/cardList Lang:cht，
card_set_id=10008 共78張），compile+override 後 needs_llm
全 False；修復點逐項 sim 斷言防假綠：
- 10802310 救世英姿 複製後使其消費-1遺失+抽牌順序在複製前
- 10813310 水鏡的信賴 全體+1/+1 在召喚前（召喚體吃不到增益）
- 10872310 無垢的日子 超進化解禁誤作已超進化歷史
- 10802110/10812310 指定1張敵方戰場上的從者卡 target_mode=none
- 10843110 天頂戰火 障壁誤加 until_end_of_turn 期間
- 10844110 返照 X 三段門檻封頂3（紋章循環 X 可>3）
- 召喚體身分缺表：米榭兒守護/娜哈特私兵士兵/異形突進/
  閃亮突進+回合結束/治癒修女費用/天陽守護光紋/希望進化紋章/
  平凡守護；滄海虎鯨生成入手 1/1（identity 缺 atk/hp）
未知/近似：10833310 鋼鐵的小憩 PP回復2 是否在 X>=5 條件內
原文分句未定版，維持既有無條件不猜；妖精 tribes 以官方API[5]（線JU255B）為準，BH255 已同步更正。
python tests/test_line_ju255ab.py
"""
import copy, json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_card_rule_based, validate_override_effects  # noqa: E402
from effect_overrides import apply_override, find_override, load_overrides  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

CARDS = [[10801110, '克己聖鳥‧漢薩', 1, 2, '【進化時】使這張卡片+5/+5。', '【進化時】使這張卡片+5/+5。'], [10801120, '永久的旅行‧蕾娜', 1, 5, '【入場曲】回復自己的EP 1點。', '【入場曲】回復自己的EP 1點。'], [10802110, '雀躍的欣喜‧艾爾斐德', 1, 4, '【入場曲】指定1張敵方戰場上的從者卡。給予其4點傷害。\n【進化時】使這張卡片獲得【疾馳】。', '【入場曲】指定1張敵方戰場上的從者卡。給予其4點傷害。\n【進化時】使這張卡片獲得【疾馳】。'], [10802310, '救世英姿', 4, 3, '隨機複製1張敵方手牌中的卡片並以非公開形式增加到自己的手牌中。使其消費-1。由自己的牌堆中抽取1張卡片。', ''], [10803110, '遺忘的純潔‧雅卡', 1, 2, '【入場曲】隨機將1張與「本次對戰中自己已被破壞的從者卡」同名的卡片以非公開形式增加到自己的手牌中。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】隨機將1張與「本次對戰中自己已被破壞的從者卡」同名的卡片以非公開形式增加到自己的手牌中。\n【進化時】發動與【入場曲】相同的能力。'], [10803310, '相承的意志', 4, 2, '指定1個【模式】並發動該能力。\n（1）隨機給予1張敵方戰場上的從者卡3點傷害。\n（2）發動【亡者召還_2】。\n（3）使自己戰場上全部的從者卡+1/+0。', ''], [10804110, '白銀巴哈姆特', 1, 9, '【入場曲】指定1個【模式】並發動該能力。\n（1）使戰場上全部的其他從者卡消失。\n（2）使戰場上全部的護符卡消失。\n（3）使全部的紋章消失。', '【入場曲】指定1個【模式】並發動該能力。\n（1）使戰場上全部的其他從者卡消失。\n（2）使戰場上全部的護符卡消失。\n（3）使全部的紋章消失。'], [10804120, '高潔的黑翼‧奧莉薇', 1, 9, '【入場曲】回復自己的SEP 2點。\n【守護】', '【入場曲】回復自己的SEP 2點。\n【守護】'], [10811110, '昔日的天秤‧馬龍', 1, 7, '【入場曲】隨機破壞X張敵方戰場上的從者卡。X為「敵方戰場上的從者卡張數減去自己戰場上的從者卡張數」。', '【入場曲】隨機破壞X張敵方戰場上的從者卡。X為「敵方戰場上的從者卡張數減去自己戰場上的從者卡張數」。'], [10811120, '異端隱者‧希托萊絲', 1, 3, '【入場曲】召喚2張『妖精』到自己的戰場上。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】召喚2張『妖精』到自己的戰場上。\n【進化時】發動與【入場曲】相同的能力。'], [10811130, '灰暗少女‧莫耶兒', 1, 1, '【入場曲】指定1張自己手牌中的卡片。使其返回牌堆中。由自己的牌堆中抽取1張卡片。\n【守護】', '【入場曲】指定1張自己手牌中的卡片。使其返回牌堆中。由自己的牌堆中抽取1張卡片。\n【守護】'], [10812110, '太古妖精‧露芙蕊', 1, 2, '當這張卡片的攻擊力或生命值在戰場上因「+」而增加時，每個自己的回合僅限發動1次，召喚1張『妖精』到自己的戰場上。\n【謝幕曲】增加1張『妖精』到自己的手牌中。', '當這張卡片的攻擊力或生命值在戰場上因「+」而增加時，每個自己的回合僅限發動1次，召喚1張『妖精』到自己的戰場上。\n【謝幕曲】增加1張『妖精』到自己的手牌中。'], [10812120, '情念毒棘‧莉柯瑞絲', 1, 4, '【入場曲】召喚1張『溫柔讀心者‧米榭兒』到自己的戰場上。\n【突進】\n【必殺】', '【入場曲】召喚1張『溫柔讀心者‧米榭兒』到自己的戰場上。\n【突進】\n【必殺】'], [10812310, '平靜的孤獨', 4, 4, '指定1張敵方戰場上的從者卡。將其破壞。回復自己的主戰者2點生命值。', ''], [10813110, '溫柔讀心者‧米榭兒', 1, 6, '【入場曲】召喚1張『情念毒棘‧莉柯瑞絲』到自己的戰場上。使自己戰場上全部的從者卡獲得【障壁】。\n【守護】', '【入場曲】召喚1張『情念毒棘‧莉柯瑞絲』到自己的戰場上。使自己戰場上全部的從者卡獲得【障壁】。\n【守護】'], [10813310, '水鏡的信賴', 4, 5, '隨機將2種「自己牌堆中消費為2以下的從者卡」召喚到自己的戰場上。使自己戰場上全部的從者卡+1/+1。', ''], [10814110, '聚散終定‧賽德斯＆梅希亞', 1, 7, '【入場曲】指定1張敵方戰場上的從者卡。將其破壞。使自己戰場上全部的其他從者卡+1/+1。\n【疾馳】\n【守護】', '【入場曲】指定1張敵方戰場上的從者卡。將其破壞。使自己戰場上全部的其他從者卡+1/+1。\n【疾馳】\n【守護】'], [10814120, '永恆冰晶‧蒂亞', 1, 2, '【爆能強化_4】使自己戰場上全部的從者卡+1/+1。\n【突進】\n當這張卡片的攻擊力或生命值在戰場上因「+」而增加時，每個自己的回合僅限發動1次，增加1張『凍劍冰晶‧伊芙』到自己的手牌中。', '【爆能強化_4】使自己戰場上全部的從者卡+1/+1。\n【突進】\n當這張卡片的攻擊力或生命值在戰場上因「+」而增加時，每個自己的回合僅限發動1次，增加1張『凍劍冰晶‧伊芙』到自己的手牌中。'], [10821110, '武力與秩序‧娜哈特‧娜哈特＆賓森特', 1, 7, '【入場曲】召喚1張『娜哈特的私兵』到自己的戰場上。給予敵方戰場上全部的從者卡3點傷害。\n【超進化時】發動與【入場曲】相同的能力。', '【入場曲】召喚1張『娜哈特的私兵』到自己的戰場上。給予敵方戰場上全部的從者卡3點傷害。\n【超進化時】發動與【入場曲】相同的能力。'], [10821120, '寡言的暗殺者‧夏莉', 1, 2, '【潛行】\n【進化時】指定1張敵方戰場上的從者卡。到敵方的回合結束為止，使其獲得「無法攻擊從者或主戰者」。', '【潛行】\n【進化時】指定1張敵方戰場上的從者卡。到敵方的回合結束為止，使其獲得「無法攻擊從者或主戰者」。'], [10821130, '悠久騎士‧薩莎', 1, 4, '【入場曲】召喚1張『鐵甲騎士』到自己的戰場上。使其獲得【突進】。\n【進化時】召喚1張『鐵甲騎士』到自己的戰場上。使其獲得【守護】。', '【入場曲】召喚1張『鐵甲騎士』到自己的戰場上。使其獲得【突進】。\n【進化時】召喚1張『鐵甲騎士』到自己的戰場上。使其獲得【守護】。'], [10822110, '越獄逃脫‧卡婕', 1, 3, '當自己使用法術卡時，每個自己的回合僅限發動1次，隨機給予1張敵方戰場上的從者卡2點傷害。\n【進化時】增加1張『閃耀的金幣』到自己的手牌中。', '當自己使用法術卡時，每個自己的回合僅限發動1次，隨機給予1張敵方戰場上的從者卡2點傷害。\n【進化時】增加1張『閃耀的金幣』到自己的手牌中。'], [10822120, '織田信長', 1, 10, '【入場曲】給予敵方戰場上全部的從者卡6點傷害。\n【威懾】', '【入場曲】給予敵方戰場上全部的從者卡6點傷害。\n【威懾】'], [10822310, '嶄新的開始', 4, 4, '隨機使1張敵方戰場上攻擊力最高的從者卡-10/-10。\n【爆能強化_6】召喚3張『異形』到自己的戰場上。', ''], [10823110, '沖田總司', 1, 3, '【入場曲】如果為已超進化解禁的回合，則會使這張卡片進化。\n【突進】\n【攻擊時】如果對從者卡進行攻擊，則會發動1次「給予交戰對象3點傷害」。如果這張卡片已進化，則會由原本的1次轉變為3次。', '【入場曲】如果為已超進化解禁的回合，則會使這張卡片進化。\n【突進】\n【攻擊時】如果對從者卡進行攻擊，則會發動1次「給予交戰對象3點傷害」。如果這張卡片已進化，則會由原本的1次轉變為3次。'], [10823310, '相伴的日常', 4, 2, '指定1個【模式】並發動該能力。如果自己戰場上的卡片張數為2以上，則會由原本的指定1個轉變為全部。\n（1）隨機給予1張敵方戰場上的從者卡4點傷害。\n（2）回復自己的主戰者2點生命值。', ''], [10824110, '天命子彈‧峇妮＆峇儂', 1, 5, '【入場曲】召喚1張『天命子彈‧峇妮＆峇儂』到自己的戰場上。【協作_20】給予敵方的主戰者4點傷害。\n【突進】\n【進化時】增加1張『亡命者的槍擊』到自己的手牌中。', '【入場曲】召喚1張『天命子彈‧峇妮＆峇儂』到自己的戰場上。【協作_20】給予敵方的主戰者4點傷害。\n【突進】\n【進化時】增加1張『亡命者的槍擊』到自己的手牌中。'], [10824120, '熱望的炎將‧瑪爾斯', 1, 8, '【入場曲】召喚3張『騎士』到自己的戰場上。\n【疾馳】\n【必殺】\n當自己的士兵‧從者卡進入戰場時，使其+2/+0並獲得【突進】。使這張卡片+1/+0。\n【超進化時】召喚1張『騎士』到自己的戰場上。', '【入場曲】召喚3張『騎士』到自己的戰場上。\n【疾馳】\n【必殺】\n當自己的士兵‧從者卡進入戰場時，使其+2/+0並獲得【突進】。使這張卡片+1/+0。\n【超進化時】召喚1張『騎士』到自己的戰場上。'], [10831110, '自然的恩惠‧喵魯＆圓滾滾2號＆吉娜', 1, 2, '【入場曲】指定1張敵方戰場上的從者卡。給予其1點傷害。使自己手牌中全部的卡片發動1次魔力增幅。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】指定1張敵方戰場上的從者卡。給予其1點傷害。使自己手牌中全部的卡片發動1次魔力增幅。\n【進化時】發動與【入場曲】相同的能力。'], [10831120, '馬納歷亞書記‧波比', 1, 2, '【入場曲】增加1張『馬納歷亞魔彈』到自己的手牌中。', '【入場曲】增加1張『馬納歷亞魔彈』到自己的手牌中。'], [10831310, '暴風噴射', 4, 1, 'X由2開始。\n【魔力增幅時】使這張卡片的X+1。\n指定1張敵方戰場上的從者卡。給予其X點傷害。', ''], [10832110, '歡悅之花‧薩米＆瑪莉', 1, 5, '【魔力增幅時】使這張卡片的消費-1。\n【入場曲】由自己的牌堆中抽取2張卡片。使敵方由其牌堆中抽取1張卡片。', '【魔力增幅時】使這張卡片的消費-1。\n【入場曲】由自己的牌堆中抽取2張卡片。使敵方由其牌堆中抽取1張卡片。'], [10832310, '和睦歡聚', 4, 2, '回復自己的主戰者2點生命值。使自己手牌中全部的卡片發動1次魔力增幅。', ''], [10832320, '伏地雷擊', 4, 5, '隨機給予1張敵方戰場上攻擊力最高的從者卡8點傷害。給予敵方的主戰者2點傷害。【土之秘術_2】增加1張『伏地雷擊』到自己的手牌中。', ''], [10833110, '馬納歷亞記錄者‧琪可', 1, 3, '【入場曲】增加2張『馬納歷亞魔彈』到自己的手牌中。\n【進化時】使自己手牌中全部的馬納歷亞‧法術卡消費-1。\n【超進化時】使自己獲得『紋章：馬納歷亞記錄者‧琪可』。', '【入場曲】增加2張『馬納歷亞魔彈』到自己的手牌中。\n【進化時】使自己手牌中全部的馬納歷亞‧法術卡消費-1。\n【超進化時】使自己獲得『紋章：馬納歷亞記錄者‧琪可』。'], [10833310, '鋼鐵的小憩', 4, 3, 'X由0開始。\n【魔力增幅時】使這張卡片的X+1。\n由自己的牌堆中抽取2張卡片。如果X為5以上，則會回復自己的主戰者2點生命值。回復自己的PP 2點。', ''], [10834110, '恩愛的大地‧坦忒菈＆拉緹卡', 1, 6, 'X由0開始。\n【魔力增幅時】使這張卡片的X+1。\n【入場曲】如果X為10以上，則會增加1張『蒼奏之四』到自己的手牌中。如果為20以上，則會增加1張『宏大的回歸』到自己的手牌中。\n【疾馳】', 'X由0開始。\n【魔力增幅時】使這張卡片的X+1。\n【入場曲】如果X為10以上，則會增加1張『蒼奏之四』到自己的手牌中。如果為20以上，則會增加1張『宏大的回歸』到自己的手牌中。\n【疾馳】'], [10834120, '災厄言靈‧洋荷', 1, 7, '【入場曲】召喚2張『守護者巨像』到自己的戰場上。\n當自己的其他從者卡進入戰場時，使其獲得【突進】。使自己手牌中全部的卡片發動1次魔力增幅。\n【進化時】召喚1張『守護者巨像』到自己的戰場上。', '【入場曲】召喚2張『守護者巨像』到自己的戰場上。\n當自己的其他從者卡進入戰場時，使其獲得【突進】。使自己手牌中全部的卡片發動1次魔力增幅。\n【進化時】召喚1張『守護者巨像』到自己的戰場上。'], [10841110, '狼人族長‧契特', 1, 4, '【入場曲】如果自己主戰者的生命值為10以下，則會使這張卡片進化。\n【必殺】\n【守護】', '【入場曲】如果自己主戰者的生命值為10以下，則會使這張卡片進化。\n【必殺】\n【守護】'], [10841120, '沙塵護寶龍', 1, 7, '【守護】\n【謝幕曲】由自己的牌堆中抽取3張卡片。', '【守護】\n【謝幕曲】由自己的牌堆中抽取3張卡片。'], [10841130, '掌海精靈', 1, 2, '【入場曲】增加1張『滄海虎鯨』到自己的手牌中。\n【進化時】使自己獲得『紋章：掌海精靈』。', '【入場曲】增加1張『滄海虎鯨』到自己的手牌中。\n【進化時】使自己獲得『紋章：掌海精靈』。'], [10842110, '閃亮之音‧凜菲＆洛蘿', 1, 5, '【入場曲】召喚1張『閃亮之音‧凜菲＆洛蘿』到自己的戰場上。\n【突進】\n自己的回合結束時，增加1張『滄海虎鯨』到自己的手牌中。', '【入場曲】召喚1張『閃亮之音‧凜菲＆洛蘿』到自己的戰場上。\n【突進】\n自己的回合結束時，增加1張『滄海虎鯨』到自己的手牌中。'], [10842120, '喜笑顏開的烹飪‧希美加', 1, 2, '【入場曲】指定1張自己手牌中的卡片。將其捨棄。由自己的牌堆中抽取1張卡片。回復自己的主戰者1點生命值。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】指定1張自己手牌中的卡片。將其捨棄。由自己的牌堆中抽取1張卡片。回復自己的主戰者1點生命值。\n【進化時】發動與【入場曲】相同的能力。'], [10842310, '末世死化粧', 4, 6, '隨機給予1張敵方戰場上的從者卡4點傷害。給予敵方的主戰者4點傷害。', ''], [10843110, '天頂戰火‧潔安達', 1, 6, '【突進】\n【威懾】\n【攻擊時】使這張卡片獲得【障壁】。如果對從者卡進行攻擊，則到回合結束為止，使這張卡片獲得「1回合中可進行2次攻擊」。', '【突進】\n【威懾】\n【攻擊時】使這張卡片獲得【障壁】。如果對從者卡進行攻擊，則到回合結束為止，使這張卡片獲得「1回合中可進行2次攻擊」。'], [10843310, '狐火陽炎', 4, 1, '指定1張敵方戰場上的從者卡或敵方的主戰者。給予其1點傷害。增加1張『狐火陽炎』到自己的牌堆中。如果【覺醒】已發動，則會由自己的牌堆中抽取1張卡片。', ''], [10844110, '返照的赤紅‧德萊克＆亞瑞札特', 1, 4, '【入場曲】使這張卡片+X/+X。如果X為2以上，則會使這張卡片進化。X為「本次對戰中自己已進入戰場的其他『返照的赤紅‧德萊克＆亞瑞札特』張數」。\n【守護】\n【謝幕曲】使自己獲得『紋章：返照的赤紅‧德萊克＆亞瑞札特』。', '【入場曲】使這張卡片+X/+X。如果X為2以上，則會使這張卡片進化。X為「本次對戰中自己已進入戰場的其他『返照的赤紅‧德萊克＆亞瑞札特』張數」。\n【守護】\n【謝幕曲】使自己獲得『紋章：返照的赤紅‧德萊克＆亞瑞札特』。'], [10844120, '金銀絢爛‧璐米歐兒＆雅爾貞特', 1, 8, '【入場曲】指定2張自己手牌中的卡片。將其捨棄。給予敵方戰場上全部的從者卡與敵方的主戰者4點傷害。\n【超進化時】由自己的牌堆中抽取3張卡片。', '【入場曲】指定2張自己手牌中的卡片。將其捨棄。給予敵方戰場上全部的從者卡與敵方的主戰者4點傷害。\n【超進化時】由自己的牌堆中抽取3張卡片。'], [10851110, '澄澈的信念‧安瑟喬', 1, 4, '【疾馳】\n可無視【守護】進行攻擊。', '【疾馳】\n可無視【守護】進行攻擊。'], [10851120, '甜美惡魔‧莉莉姆', 1, 1, '【攻擊時】給予全部的主戰者1點傷害。\n【謝幕曲】增加1張『蝙蝠』到自己的手牌中。', '【攻擊時】給予全部的主戰者1點傷害。\n【謝幕曲】增加1張『蝙蝠』到自己的手牌中。'], [10851130, '俏麗惡魔‧莉蜜兒', 1, 2, '【入場曲】如果自己主戰者的生命值大於敵方主戰者的生命值，則會召喚2張『蝙蝠』到自己的戰場上。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】如果自己主戰者的生命值大於敵方主戰者的生命值，則會召喚2張『蝙蝠』到自己的戰場上。\n【進化時】發動與【入場曲】相同的能力。'], [10852110, '母愛惡魔‧費歐菈', 1, 6, '【入場曲】召喚3張『蝙蝠』到自己的戰場上。\n當自己的『蝙蝠』進入戰場時，使其獲得【突進】。', '【入場曲】召喚3張『蝙蝠』到自己的戰場上。\n當自己的『蝙蝠』進入戰場時，使其獲得【突進】。'], [10852120, '黑暗騎士‧瑪瑟', 1, 5, '【入場曲】給予敵方戰場上全部的從者卡與全部的主戰者1點傷害。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】給予敵方戰場上全部的從者卡與全部的主戰者1點傷害。\n【進化時】發動與【入場曲】相同的能力。'], [10852310, '行途止息', 4, 3, '指定2個【模式】並發動該能力。\n（1）給予敵方的主戰者1點傷害。\n（2）回復自己的主戰者2點生命值。\n（3）隨機給予1張敵方戰場上的從者卡3點傷害。\n（4）使自己的墓場+4。', ''], [10853110, '誠實的詛咒師‧絲姞', 1, 4, '【入場曲】指定1張敵方戰場上的從者卡。使其-0/-3。\n【進化時】指定1張自己手牌中的從者卡。使其+3/+0。', '【入場曲】指定1張敵方戰場上的從者卡。使其-0/-3。\n【進化時】指定1張自己手牌中的從者卡。使其+3/+0。'], [10853310, '蛻變的波流', 4, 2, '指定1張自己手牌中的卡片。使其返回牌堆中。由自己的牌堆中抽取2張卡片。如果為已超進化解禁的回合，則會使其消費-1。', ''], [10854110, '啟程的憧憬‧壹劍＆武祇', 1, 8, '【入場曲】指定1個【模式】並發動該能力。\n（1）給予敵方的主戰者4點傷害。回復自己的主戰者4點生命值。\n（2）給予敵方戰場上全部的從者卡5點傷害。回復自己的EP 1點。\n【進化時】指定1個【模式】並發動該能力。\n（1）由自己的牌堆中抽取2張卡片。\n（2）回復自己的PP 2點。', '【入場曲】指定1個【模式】並發動該能力。\n（1）給予敵方的主戰者4點傷害。回復自己的主戰者4點生命值。\n（2）給予敵方戰場上全部的從者卡5點傷害。回復自己的EP 1點。\n【進化時】指定1個【模式】並發動該能力。\n（1）由自己的牌堆中抽取2張卡片。\n（2）回復自己的PP 2點。'], [10854120, '陽與月之薔薇‧賽蕾絲', 1, 5, '【入場曲】【死靈術_20】使自己手牌中全部的夜魔‧卡片消費-2。\n【交戰時】給予交戰對象4點傷害。\n自己的回合結束時，回復自己的主戰者4點生命值。', '【入場曲】【死靈術_20】使自己手牌中全部的夜魔‧卡片消費-2。\n【交戰時】給予交戰對象4點傷害。\n自己的回合結束時，回復自己的主戰者4點生命值。'], [10861110, '圖書室的魔女‧莉莉尤姆', 1, 2, '【謝幕曲】由自己的牌堆中抽取1張卡片。\n【進化時】指定1張敵方戰場上的從者卡。使其失去全部能力。給予其2點傷害。', '【謝幕曲】由自己的牌堆中抽取1張卡片。\n【進化時】指定1張敵方戰場上的從者卡。使其失去全部能力。給予其2點傷害。'], [10861120, '埃洱穹的神官‧泰瑞莎', 1, 7, '【入場曲】召喚1張『治癒的修女』到自己的戰場上。使其+2/-2並獲得【疾馳】。', '【入場曲】召喚1張『治癒的修女』到自己的戰場上。使其+2/-2並獲得【疾馳】。'], [10861130, '不滅的獵人‧古蘭特', 1, 5, '【入場曲】指定1張敵方戰場上的從者卡。將其破壞。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】指定1張敵方戰場上的從者卡。將其破壞。\n【進化時】發動與【入場曲】相同的能力。'], [10862110, '天陽使徒‧亞狄德', 1, 8, '【守護】\n【光紋】\n【謝幕曲】召喚1張『天陽使徒‧亞狄德』到自己的戰場上。使其失去【謝幕曲】。\n【超進化時】指定1張敵方戰場上的從者卡。將其破壞。', '【守護】\n【光紋】\n【謝幕曲】召喚1張『天陽使徒‧亞狄德』到自己的戰場上。使其失去【謝幕曲】。\n【超進化時】指定1張敵方戰場上的從者卡。將其破壞。'], [10862120, '深淵研究家‧薇茜', 1, 6, '於手牌中發動。當自己的從者卡超進化時，使這張卡片的消費-3。\n【突進】\n【必殺】', '於手牌中發動。當自己的從者卡超進化時，使這張卡片的消費-3。\n【突進】\n【必殺】'], [10862310, '威脅的餘燼', 4, 2, '指定1張敵方戰場上生命值為3以下的從者卡。使其消失。\n【爆能強化_5】由原本的指定1張轉變為全部。', ''], [10863110, '聖潔驅魔師‧珂蕾特', 1, 3, '【入場曲】如果自己戰場上有已進化的從者卡，則會使這張卡片進化。\n【守護】\n當這張卡片進化時，發動2次「隨機給予1張敵方戰場上的從者卡1點傷害」。', '【入場曲】如果自己戰場上有已進化的從者卡，則會使這張卡片進化。\n【守護】\n當這張卡片進化時，發動2次「隨機給予1張敵方戰場上的從者卡1點傷害」。'], [10863210, '同窗之友', 3, 2, '【倒數_2】\n自己的回合結束時，由自己的牌堆中抽取1張卡片。如果自己戰場上有已進化的從者卡，則會回復自己的主戰者1點生命值。如果自己戰場上有已超進化的從者卡，則會由原本的回復1點轉變為回復2點。', ''], [10864110, '躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒', 1, 7, '【入場曲】隨機將1張「自己牌堆中消費為2以下的從者卡」召喚到自己的戰場上。使其超進化。\n【超進化時】使自己獲得『紋章：躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒』。', '【入場曲】隨機將1張「自己牌堆中消費為2以下的從者卡」召喚到自己的戰場上。使其超進化。\n【超進化時】使自己獲得『紋章：躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒』。'], [10864120, '希望的光彩‧莉迪耶爾', 1, 5, '【入場曲】指定1個【模式】並發動該能力。給予這張卡片3點傷害。\n（1）給予敵方戰場上全部的從者卡3點傷害。\n（2）給予敵方的主戰者3點傷害。\n（3）回復自己的主戰者3點生命值。\n【進化時】使自己獲得『紋章：希望的光彩‧莉迪耶爾』。', '【入場曲】指定1個【模式】並發動該能力。給予這張卡片3點傷害。\n（1）給予敵方戰場上全部的從者卡3點傷害。\n（2）給予敵方的主戰者3點傷害。\n（3）回復自己的主戰者3點生命值。\n【進化時】使自己獲得『紋章：希望的光彩‧莉迪耶爾』。'], [10871110, '平凡的幸福‧庫倫特司', 1, 7, '【守護】\n【謝幕曲】召喚1張『平凡的幸福‧庫倫特司』到自己的戰場上。使其失去【謝幕曲】。', '【守護】\n【謝幕曲】召喚1張『平凡的幸福‧庫倫特司』到自己的戰場上。使其失去【謝幕曲】。'], [10871120, '過度保護的隨扈‧里歐娜', 1, 2, '【守護】\n【超進化時】指定1張自己戰場上的其他從者卡。使其獲得【潛行】。', '【守護】\n【超進化時】指定1張自己戰場上的其他從者卡。使其獲得【潛行】。'], [10871130, '器械操縱者‧吉爾克', 1, 1, '【入場曲】隨機將1張與「本次對戰中自己已被破壞的創造物‧從者卡」同名的卡片以非公開形式增加到自己的手牌中。', '【入場曲】隨機將1張與「本次對戰中自己已被破壞的創造物‧從者卡」同名的卡片以非公開形式增加到自己的手牌中。'], [10872110, '人造的禮物‧萊菈', 1, 4, '【突進】\n【謝幕曲】增加1張『古老的創造物』到自己的手牌中。', '【突進】\n【謝幕曲】增加1張『古老的創造物』到自己的手牌中。'], [10872120, '門扉銜接者‧菈姿莉', 1, 3, '【入場曲】增加1張『絢爛的創造物』到自己的手牌中。', '【入場曲】增加1張『絢爛的創造物』到自己的手牌中。'], [10872310, '無垢的日子', 4, 3, '由自己的牌堆中抽取2張卡片。如果為已超進化解禁的回合，則會回復自己的主戰者2點生命值。', ''], [10873110, '銘恩圖報‧米莉亞姆', 1, 7, '【入場曲】指定1張敵方戰場上的從者卡。將其破壞。召喚1張『絢爛的創造物』到自己的戰場上。', '【入場曲】指定1張敵方戰場上的從者卡。將其破壞。召喚1張『絢爛的創造物』到自己的戰場上。'], [10873310, '開闢未來', 4, 3, '指定1張敵方戰場上的從者卡。給予其6點傷害。如果本次對戰中自己已進入戰場的創造物‧從者卡種類為3以上，則會回復自己的EP 1點。', ''], [10874110, '決斷的交會‧亞修雷＆莉媞雅', 1, 5, '【入場曲】指定1張敵方戰場上的從者卡。使其獲得【守護】。\n【爆能強化_9】使這張卡片進化。使這張卡片獲得【疾馳】。\n當這張卡片進化時，隨機破壞2張敵方戰場上擁有【守護】的從者卡。', '【入場曲】指定1張敵方戰場上的從者卡。使其獲得【守護】。\n【爆能強化_9】使這張卡片進化。使這張卡片獲得【疾馳】。\n當這張卡片進化時，隨機破壞2張敵方戰場上擁有【守護】的從者卡。'], [10874120, '你的前輩‧歐絲', 1, 2, '【入場曲】增加1張『解析的創造物』到自己的手牌中。\n【進化時】指定1張自己戰場上其他進化前的從者卡。使其進化。', '【入場曲】增加1張『解析的創造物』到自己的手牌中。\n【進化時】指定1張自己戰場上其他進化前的從者卡。使其進化。']]

def _env(pp=10, turn=8):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.turn = turn
    env.cur_pp = [pp, 7]; env.max_pp = [10, 7]
    env.hp = [20, 20]
    return env


def _fol(name="靶", atk=2, hp=5, cost=3, **kw):
    f = Follower({"name": name, "type": "follower", "cost": cost,
                  "atk": atk, "hp": hp,
                  "keywords": kw.pop("keywords", []),
                  "effects_v2": {"branches": [], "keywords": [],
                                 "target_mode": "none"}},
                 summon_sick=False)
    for k, v in kw.items():
        setattr(f, k, v)
    return f


def _compiled(cid):
    entries = load_overrides()
    row = [c for c in CARDS if c[0] == cid][0]
    card = {"card_id": row[0], "name": row[1], "type": row[2],
            "cost": row[3], "skill_text": row[4],
            "evo_skill_text": row[5]}
    comp = compile_card_rule_based(card)
    ov = find_override(card, entries)
    if ov:
        comp = apply_override(comp, ov)
    return card, comp, ov


def _play_card(cid, atk=2, hp=2, typ="follower"):
    card, comp, _ = _compiled(cid)
    return {"name": card["name"], "type": typ, "cost": card["cost"],
            "atk": atk, "hp": hp, "keywords": comp.get("keywords") or [],
            "effects_v2": copy.deepcopy(comp)}


class TestAudit78(unittest.TestCase):
    def test_78_cards_needs_false(self):
        self.assertEqual(len(CARDS), 78)
        entries = load_overrides()
        bad, ov_count, compile_only = [], 0, []
        for cid, name, typ, cost, skill, evo in CARDS:
            card = {"card_id": cid, "name": name, "type": typ,
                    "cost": cost, "skill_text": skill,
                    "evo_skill_text": evo}
            comp = compile_card_rule_based(card)
            ov = find_override(card, entries)
            if ov:
                ov_count += 1
                validate_override_effects(ov["effects"])
                comp = apply_override(comp, ov)
            else:
                compile_only.append(cid)
            if comp.get("needs_llm"):
                bad.append((cid, comp.get("unparsed_segments")))
        self.assertEqual(bad, [])
        self.assertEqual(ov_count, 69)
        self.assertEqual(compile_only,
                         [10801110, 10802110, 10802310, 10812310,
                          10813110, 10813310, 10821130, 10841110,
                          10872310])

    def test_target_mode_chosen_opp(self):
        for cid in (10802110, 10812310):
            _, comp, ov = _compiled(cid)
            self.assertIsNone(ov)
            self.assertEqual(comp["target_mode"], "opp_follower", cid)


class TestCompileFixes(unittest.TestCase):
    def test_救世英姿_copy_cost_minus1_before_draw(self):
        _, comp, _ = _compiled(10802310)
        acts = comp["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["copy_opp_hand_to_hand",
                          "cost_reduce_hand", "draw"])
        env = _env()
        env.hands[1] = [{"name": "敵卡", "type": "follower",
                         "cost": 5, "atk": 4, "hp": 4,
                         "keywords": [], "effects_v2": {}}]
        env.decks[0] = [{"name": "抽到", "type": "spell",
                         "cost": 1, "atk": 0, "hp": 0,
                         "keywords": [], "effects_v2": {}}]
        env.execute_compiled_branches(
            _play_card(10802310, typ="spell"),
            trigger="fanfare", owner=0)
        copied = [c for c in env.hands[0] if c["name"] == "敵卡"]
        self.assertEqual(len(copied), 1)
        self.assertEqual(env._effective_cost(copied[0]), 4)
        self.assertIn("抽到", [c["name"] for c in env.hands[0]])

    def test_水鏡的信賴_summoned_get_buff(self):
        _, comp, _ = _compiled(10813310)
        acts = comp["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["summon_from_deck", "buff_all_ally"])
        env = _env()
        env.decks[0] = [
            {"name": "甲", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": [],
             "effects_v2": {"branches": [], "keywords": []}},
            {"name": "乙", "type": "follower", "cost": 1,
             "atk": 1, "hp": 3, "keywords": [],
             "effects_v2": {"branches": [], "keywords": []}}]
        env.execute_compiled_branches(
            _play_card(10813310, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(sorted((f.name, f.atk, f.hp)
                                for f in env.boards[0]),
                         [("乙", 2, 4), ("甲", 3, 3)])

    def test_無垢的日子_super_evolve_unlocked_not_history(self):
        _, comp, _ = _compiled(10872310)
        heal = [b for b in comp["branches"]
                if b["actions"][0]["action_type"] == "heal"][0]
        self.assertEqual(heal["condition_type"], "threshold")
        self.assertEqual(heal["condition_metric"],
                         "super_evolve_unlocked")
        # 解禁回合（先攻T7）未曾超進化亦回復
        env = _env(turn=7)
        env.hp[0] = 10
        env.decks[0] = [{"name": "x", "type": "spell", "cost": 1,
                         "atk": 0, "hp": 0, "keywords": [],
                         "effects_v2": {}}] * 2
        env.execute_compiled_branches(
            _play_card(10872310, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(env.hp[0], 12)
        # 未解禁（先攻T6）即使已超進化過亦不回復
        env = _env(turn=6)
        env.hp[0] = 10
        env.has_super_evolved = [True, False]
        env.decks[0] = [{"name": "x", "type": "spell", "cost": 1,
                         "atk": 0, "hp": 0, "keywords": [],
                         "effects_v2": {}}] * 2
        env.execute_compiled_branches(
            _play_card(10872310, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(env.hp[0], 10)


class TestOverrideFixes(unittest.TestCase):
    def test_天頂戰火_barrier_no_duration(self):
        _, comp, _ = _compiled(10843110)
        strike = [b for b in comp["branches"]
                  if b["trigger"] == "strike"][0]
        self.assertEqual(strike["actions"][0]["keyword"], "barrier")
        self.assertNotIn("duration", strike["actions"][0])
        env = _env()
        me = _fol("天頂戰火‧潔安達", atk=6, hp=2)
        env.boards[0] = [me]
        env.execute_compiled_branches(
            _play_card(10843110, atk=6, hp=2), trigger="strike",
            owner=0, self_follower=me)
        self.assertTrue(me.barrier)
        self.assertNotIn("barrier", me.temp_keywords)

    def test_返照_x_over_three(self):
        _, comp, _ = _compiled(10844110)
        buff = [b for b in comp["branches"]
                if b["actions"][0]["action_type"] == "buff_self"]
        self.assertEqual(len(buff), 1)
        self.assertEqual(buff[0]["actions"][0]["value_source"],
                         "my_other_same_name_entered_count")
        env = _env()
        me = _fol("返照的赤紅‧德萊克＆亞瑞札特", atk=4, hp=4)
        me.entered_recorded = True
        env.boards[0] = [me]
        env.entered_name_counts = [
            {"返照的赤紅‧德萊克＆亞瑞札特": 6}, {}]
        env.execute_compiled_branches(
            _play_card(10844110, atk=4, hp=4), trigger="fanfare",
            owner=0, self_follower=me)
        # X=5（已進場6含自身）+5/+5，舊封頂只+3/+3；
        # X>=2 進化分支亦發動 +2/+2
        self.assertEqual((me.atk, me.hp), (11, 11))

    def test_滄海虎鯨_generated_2_2(self):
        env = _env()
        for cid in (10841130, 10842110):
            _, comp, _ = _compiled(cid)
            act = [a for b in comp["branches"]
                   for a in b["actions"]
                   if a.get("token_name") == "滄海虎鯨"][0]
            gen = env._generated_card(dict(act))
            self.assertEqual((gen["type"], gen["cost"],
                              gen["atk"], gen["hp"]),
                             ("follower", 2, 2, 2), cid)
            self.assertIn("rush", gen["keywords"])

    def test_亡命者的槍擊_identity_cost1(self):
        env = _env()
        _, comp, _ = _compiled(10824110)
        act = [a for b in comp["branches"] for a in b["actions"]
               if a.get("token_name") == "亡命者的槍擊"][0]
        gen = env._generated_card(dict(act))
        self.assertEqual((gen["type"], gen["cost"]), ("spell", 1))
        self.assertEqual(len(gen["effects_v2"]["branches"]), 1)


class TestSummonIdentity(unittest.TestCase):
    def _summon_tpl(self, cid, token):
        env = _env()
        _, comp, _ = _compiled(cid)
        acts = [a for b in comp["branches"] for a in b["actions"]]
        for a in list(acts):
            for ea in a.get("emblem_branches") or []:
                acts += ea.get("actions") or []
        act = [a for a in acts
               if a["action_type"] == "summon_follower"
               and a.get("token_name") == token][0]
        return env._token_template(
            dict(act), int(act.get("value") or 0),
            act.get("keyword") or "", token)

    def test_summoned_keywords_cost_tribes(self):
        cases = [
            (10812120, "溫柔讀心者‧米榭兒", 6, ["ward"], []),
            (10821110, "娜哈特的私兵", 3, [], [2]),
            (10822310, "異形", 2, ["rush"], []),
            (10842110, "閃亮之音‧凜菲＆洛蘿", 5, ["rush"], []),
            (10861120, "治癒的修女", 6, ["ward"], []),
            (10862110, "天陽使徒‧亞狄德", 8,
             ["ward", "light_rune"], []),
            (10864120, "希望的光彩‧莉迪耶爾", 5, [], []),
            (10871110, "平凡的幸福‧庫倫特司", 7, ["ward"], []),
        ]
        for cid, token, cost, kws, tribes in cases:
            tpl = self._summon_tpl(cid, token)
            self.assertEqual(tpl.get("cost"), cost, token)
            self.assertEqual(tpl.get("keywords"), kws, token)
            self.assertEqual(tpl.get("tribes"), tribes, token)

    def test_summoned_copy_branches(self):
        tpl = self._summon_tpl(10842110, "閃亮之音‧凜菲＆洛蘿")
        self.assertEqual(
            [b["trigger"] for b in tpl["effects_v2"]["branches"]],
            ["end_of_turn"])
        tpl = self._summon_tpl(10862110, "天陽使徒‧亞狄德")
        self.assertEqual(
            [b["trigger"] for b in tpl["effects_v2"]["branches"]],
            ["last_words", "super_evolve"])
        self.assertTrue(tpl["effects_v2"]["light_rune"])
        tpl = self._summon_tpl(10864120, "希望的光彩‧莉迪耶爾")
        self.assertEqual(
            [b["trigger"] for b in tpl["effects_v2"]["branches"]],
            ["evolve"])
        tpl = self._summon_tpl(10871110, "平凡的幸福‧庫倫特司")
        self.assertEqual(
            [b["trigger"] for b in tpl["effects_v2"]["branches"]],
            ["last_words"])

    def test_異形_rush_can_attack_follower(self):
        env = _env(pp=6)
        env.boards[1] = [_fol("敵", atk=1, hp=1)]
        card = _play_card(10822310, typ="spell")
        env.hands[0] = [card]
        # 爆能6：基礎段-10/-10最高攻者 + 召喚3張異形（突進）
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        aliens = [f for f in env.boards[0] if f.name == "異形"]
        self.assertEqual(len(aliens), 3)
        self.assertTrue(all(
            "rush" in (f.card_data.get("keywords") or [])
            and f.can_attack and not f.can_face for f in aliens))


class TestEnhanceLabels(unittest.TestCase):
    def test_enhance_cost_labels_10008(self):
        import sandbox_replay as sr
        cases = [(10814120, 2, "2費・爆能4"),
                 (10822310, 4, "4費・爆能6"),
                 (10862310, 2, "2費・爆能5"),
                 (10874110, 5, "5費・爆能9")]
        for cid, cost, label in cases:
            card = _play_card(cid, typ="spell")
            card["cost"] = cost
            self.assertEqual(sr.enhance_cost_label(card), label, cid)

    def test_威脅的餘燼_enhance_replace_single_target(self):
        # 爆能改為全部：基礎段 enhance_below 互斥，不先放逐指定者
        _, comp, _ = _compiled(10862310)
        self.assertEqual(
            [(b["condition_type"], b["condition_threshold"],
              b["actions"][0]["target"]) for b in comp["branches"]],
            [("enhance_below", 5, "chosen_opp_follower"),
             ("enhance", 5, "all_opp_followers")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
