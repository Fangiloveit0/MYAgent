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

TriggerType = Literal[
    "fanfare",       # 入場曲 / 使用法術時
    "evolve",        # 進化時
    "super_evolve",  # 超進化時
    "last_words",    # 謝幕曲
    "strike",        # 攻擊時
    "end_of_turn",   # 自己回合結束時
]

ConditionType = Literal[
    "none",                 # 無條件直接觸發
    "combo",                # 精靈：連擊（本回合已使用卡片數 >= threshold）
    "earth_rite",           # 巫師：土之秘術（消耗場上土之印 >= threshold）
    "burial_rite",          # 夢魘：葬送（破壞手牌中從者 >= threshold）
    "necromancy",           # 夢魘：死靈術（消耗墓地 >= threshold）
    "overflow",             # 龍族：覺醒狀態（PP最大值 >= 7）
    "super_evolved_state",  # 通用：處於超進化狀態分支
    "spellboost",           # 巫師：魔力增幅次數 >= threshold
]

ActionType = Literal[
    "draw",                 # 抽取 value 張卡片
    "dmg_face",             # 對敵方主戰者造成 value 點傷害
    "dmg_follower",         # 對指定敵方從者造成 value 點傷害
    "dmg_all_opp",          # 對敵方全體從者造成 value 點傷害
    "heal",                 # 回復我方主戰者 value 點生命
    "ramp",                 # 我方 PP 最大值 +value
    "buff_self",            # 自身獲得 +value / +secondary_value
    "buff_ally",            # 指定我方從者獲得 +value / +secondary_value
    "buff_all_ally",        # 我方全體從者獲得 +value / +secondary_value
    "destroy_opp_follower", # 直接破壞指定敵方從者
    "summon_follower",      # 召喚 secondary_value 個 ATK=value, HP=value 的衍生物
    "gain_keyword",         # 獲得關鍵字 (填入 keyword 欄位)
    "add_earth_sigil",      # 場上增加 value 個土之印計數
    "spellboost_hand",      # 手牌魔力增幅 +value 次
]


class AtomicAction(BaseModel):
    action_type: ActionType
    value: int = Field(default=0, description="主要數值：傷害量、抽牌數、回復量、跳費數或攻擊力增益")
    secondary_value: int = Field(default=0, description="次要數值：生命值增益或召喚從者數量")
    keyword: str = Field(default="", description="關鍵字名稱：storm, rush, ward, bane, drain, ambush, intimidate")


class ConditionalBranch(BaseModel):
    trigger: TriggerType = Field(description="發動時機，法術與護符入場效果統一填 fanfare")
    condition_type: ConditionType = Field(default="none", description="發動所需的前置機制條件")
    condition_threshold: int = Field(default=0, description="條件門檻數值，例如連擊2填2、土之秘術1填1、覺醒填7")
    actions: list[AtomicAction] = Field(default_factory=list, description="條件滿足時依序執行的原子動作列表")


class CardCompiledSchema(BaseModel):
    target_mode: Literal["none", "opp_follower", "my_follower"] = Field(
        default="none",
        description="打出此卡時是否需要手動指定單一目標；全體傷害或隨機目標填 none"
    )
    keywords: list[Literal["storm", "rush", "ward", "bane", "drain", "ambush", "intimidate"]] = Field(
        default_factory=list,
        description="卡片自帶的常駐關鍵字"
    )
    is_earth_sigil: bool = Field(default=False, description="此卡片本身是否具有「土之印」屬性")
    branches: list[ConditionalBranch] = Field(default_factory=list, description="所有效果與超進化/連擊/土印/葬送分支")


SYSTEM_PROMPT = """你是一個《闇影詩章：凌越世界（Shadowverse: Worlds Beyond）》卡牌規則編譯器。
請將輸入的繁體中文卡片能力原文，精準轉譯為符合 JSON Schema 的結構化效果樹。

編譯規則：
1. 拆分主幹與分支：若卡片同時有「入場曲 抽1張牌」與「超進化時 給予敵方主戰者3點傷害」，請拆分為兩筆 ConditionalBranch（一筆 trigger=fanfare，一筆 trigger=super_evolve）。
2. 連擊（Combo）：若原文出現「連擊_X」或「若本回合中已使用的卡片為X張以上」，設定 condition_type="combo", condition_threshold=X。
3. 土之秘術：若原文出現「土之秘術_X」或「消耗X個土之印」，設定 condition_type="earth_rite", condition_threshold=X。
4. 葬送：若原文出現「葬送」，設定 condition_type="burial_rite", condition_threshold=1。
5. 超進化分支：
   - 若為「超進化時 ...」，設定 trigger="super_evolve", condition_type="none"。
   - 若為「入場曲 ...；若自己已超進化，則額外...」，前者為 condition_type="none"，後者為 trigger="fanfare", condition_type="super_evolved_state"。
6. 目標模式判定：只有明確寫「給予1個敵方從者...」或「破壞1個敵方從者」時 target_mode 才填 "opp_follower"；寫「給予1個自己的從者...」填 "my_follower"；寫「隨機1個」或「全體」一律填 "none"。
7. 無能力白板卡請回傳空的 keywords 與 branches 陣列。"""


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

_KEYWORD_ZH = {"疾馳": "storm", "突進": "rush", "守護": "ward",
               "必殺": "bane", "吸血": "drain", "潛伏": "ambush",
               "潛行": "ambush", "威壓": "intimidate"}

# 觸發標記 → trigger（長標記優先，避免「超進化時」被「進化時」吃掉）
_TRIGGER_MARKERS = [
    ("超進化時", "super_evolve"), ("進化時", "evolve"),
    ("入場曲", "fanfare"), ("謝幕曲", "last_words"),
    ("攻擊時", "strike"), ("自己回合結束時", "end_of_turn"),
    ("自己的回合結束時", "end_of_turn"), ("回合結束時", "end_of_turn"),
    ("進場時", "fanfare"), ("登場時", "fanfare"),
]

# 規則式無法可靠處理的複雜語意（出現即標 needs_llm）
_COMPLEX_MARKERS = [
    "選擇", "模式", "複製", "返回手牌", "回到手牌", "放逐", "變身",
    "費用變為", "費用-","費用+", "不能攻擊", "免疫", "檢索",
    "加入手牌", "加入自己的手牌", "捨棄", "洗入牌組", "直到回合結束",
    "攻擊力變為", "生命值變為", "隨機棄", "奪取", "操控",
    "手牌上限", "生命上限", "費用減少", "費用增加", "不能被指定",
    "不會受到傷害", "攻擊次數", "再次攻擊", "額外回合",
    # Step21 P0: WB機制/隨機/雙方/敵方回合等 schema 無法表達，標記不靜默執行
    "策動", "證據", "融合", "連携", "隨機", "雙方", "敵方回合",
    "被攻擊", "敵方場上召喚", "回合開始時", "被破壞時", "並破壞",
]


def _act(action_type, value=0, secondary=0, keyword=""):
    return {"action_type": action_type, "value": int(value),
            "secondary_value": int(secondary), "keyword": keyword}


_ZH_NUM = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_NUM = r"(\d+|[一二兩三四五六七八九十])"

def _n(v):
    return int(v) if str(v).isdigit() else _ZH_NUM.get(v, 0)

def _extract_actions(segment: str):
    """Step 14 擴充中文句式：中文數字、對/造成句式、多重效果等。

    無法以 effects_v2 schema 表達者（自傷、全體破壞、減益、
    當回合 PP 回復、ATK!=HP 召喚）仍標 needs_llm，不臆測。
    """
    acts, needs_llm = [], False
    seg = segment
    for m in re.finditer(r"(?:抽取|抽)" + _NUM + r"張(?:卡片|牌)?", seg):
        acts.append(_act("draw", _n(m.group(1))))
    dmg_all = False
    for pat in (r"(?:敵方全體從者|所有敵方從者|敵方所有從者|敵方從者全體)"
                r"[^。；;]*?" + _NUM + r"點傷害",
                r"(?:給予|對|造成)[^。；;]*?(?:敵方全體|全體敵方)"
                r"[^。；;]*?" + _NUM + r"點傷害"):
        if m := re.search(pat, seg):
            acts.append(_act("dmg_all_opp", _n(m.group(1))))
            dmg_all = True
            break
    if not dmg_all:
        if m := re.search(r"(?:所有從者|全體從者)[^。；;]*?" + _NUM + r"點傷害", seg):
            acts.append(_act("dmg_all_opp", _n(m.group(1))))
            needs_llm = True
        else:
            for m in re.finditer(
                    r"(?:1個敵方從者|隨機1個敵方從者|指定1個敵方從者|"
                    r"敵方1個從者)[^。；;]*?" + _NUM + r"點傷害", seg):
                acts.append(_act("dmg_follower", _n(m.group(1))))
    for m in re.finditer(r"敵方主戰者[^。；;]*?" + _NUM + r"點傷害", seg):
        acts.append(_act("dmg_face", _n(m.group(1))))
    if re.search(r"(?:自己的|我方)主戰者[^。；;，,]*?\d+點傷害", seg):
        needs_llm = True
    if re.search(r"破壞(?:敵方全體|所有敵方|全體敵方|所有從者|全體從者)", seg):
        needs_llm = True
    else:
        for _ in re.finditer(r"破壞(?:1個|隨機1個|指定1個|隨機)?敵方從者", seg):
            acts.append(_act("destroy_opp_follower"))
    if re.search(r"破壞(?:1個|隨機1個)?自己的從者", seg):
        needs_llm = True
    for pat in (r"回復(?:自己的|我方)?主戰者" + _NUM + r"點",
                r"(?:自己的|我方)主戰者回復" + _NUM + r"點",
                r"回復" + _NUM + r"點生命"):
        if m := re.search(pat, seg):
            acts.append(_act("heal", _n(m.group(1))))
            break
    if m := re.search(r"PP(?:最大值|上限)(?:\+|增加)" + _NUM, seg) or \
            re.search(r"(?:獲得|增加)" + _NUM + r"個PP(?:最大值|上限)", seg):
        acts.append(_act("ramp", _n(m.group(1))))
    elif re.search(r"(?:回復|獲得)\d+點PP", seg):
        needs_llm = True
    buff_found = False
    # Step 16：全體增益獨立為 buff_all_ally，不再降格單體近似
    for m in re.finditer(
            r"(?:自己全體從者|自己的全體從者|所有自己的從者|"
            r"自己的從者全體|我方全體從者)"
            r"[^。；;]*?\+(\d+)/\+(\d+)", seg):
        acts.append(_act("buff_all_ally", m.group(1), m.group(2)))
        buff_found = True
    for m in re.finditer(
            r"(?:1個自己的從者|自己的1個從者|指定1個自己的從者)"
            r"[^。；;]*?\+(\d+)/\+(\d+)", seg):
        acts.append(_act("buff_ally", m.group(1), m.group(2)))
        buff_found = True
    if not buff_found:
        for m in re.finditer(r"(?:自身|此從者|這張卡|自己)[^。；;]*?\+(\d+)/\+(\d+)", seg):
            acts.append(_act("buff_self", m.group(1), m.group(2)))
            buff_found = True
    if not buff_found and (m := re.search(r"獲得\+(\d+)/\+(\d+)", seg)):
        acts.append(_act("buff_self", m.group(1), m.group(2)))
    if re.search(r"-\d+/-\d+", seg):
        needs_llm = True
    summoned = False
    for m in re.finditer(r"(?:召喚|叫出|特殊召喚)" + _NUM + r"個[^。；;]*?(\d+)/(\d+)", seg):
        count, atk, hp = _n(m.group(1)), int(m.group(2)), int(m.group(3))
        kw = next((en for zh, en in _KEYWORD_ZH.items()
                   if f"具有【{zh}】" in seg or f"具有{zh}" in seg), "")
        acts.append(_act("summon_follower", atk, count, keyword=kw))
        summoned = True
        if atk != hp:
            needs_llm = True
    if not summoned and (m := re.search(r"(?:召喚|叫出|特殊召喚)" + _NUM + r"個", seg)):
        acts.append(_act("summon_follower", 0, _n(m.group(1))))
        needs_llm = True
    for zh, en in _KEYWORD_ZH.items():
        if re.search(rf"(?:獲得|給予|賦予)[^。；;]{{0,12}}【?{zh}】?", seg):
            acts.append(_act("gain_keyword", keyword=en))
    if m := re.search(r"土之印\+" + _NUM, seg) or \
            re.search(r"(?:獲得|增加|召喚)" + _NUM + r"個土之印", seg):
        acts.append(_act("add_earth_sigil", _n(m.group(1))))
    if m := re.search(r"魔力增幅\+" + _NUM, seg) or \
            re.search(r"手牌[^。；;]*魔力增幅" + _NUM + r"次", seg) or \
            re.search(r"(?:進行|獲得)魔力增幅" + _NUM + r"次", seg):
        acts.append(_act("spellboost_hand", _n(m.group(1))))
    # Step21 P1: 消滅同義詞、單軸增益
    for _ in re.finditer(r"消滅(?:1個|指定1個)?敵方從者", seg):
        acts.append(_act("destroy_opp_follower"))
    if not buff_found:
        if m := re.search(r"(?:自己全體從者|自己的全體從者|我方全體從者)[^。；;]*?攻擊力\+(\d+)", seg):
            acts.append(_act("buff_all_ally", m.group(1), 0)); buff_found=True
        elif m := re.search(r"(?:自己全體從者|自己的全體從者|我方全體從者)[^。；;]*?生命值\+(\d+)", seg):
            acts.append(_act("buff_all_ally", 0, m.group(1))); buff_found=True
        elif m := re.search(r"(?:自身|此從者|自己)[^。；;]*?攻擊力\+(\d+)", seg):
            acts.append(_act("buff_self", m.group(1), 0)); buff_found=True
        elif m := re.search(r"(?:自身|此從者|自己)[^。；;]*?生命值\+(\d+)", seg):
            acts.append(_act("buff_self", 0, m.group(1))); buff_found=True
    if re.search(r"(?:全體從者|所有自己的從者)[^。；;]*?(?:獲得|給予|賦予)[^。；;]*?(?:【?(?:疾馳|突進|守護|必殺|吸血|潛伏|威壓)】?)", seg):
        needs_llm = True  # gain_keyword 無全體目標欄位
    # Step21 P0: 未知條件子句守衛（已知 condition 除外）
    if re.search(r"(?:若|如果)[^。；;]{0,24}?(?:，|,)", seg) and not re.search(
            r"連擊|土之秘術|死靈術|葬送|覺醒|已超進化|處於超進化|魔力增幅\d+次以上|本回合[^。]*已使用", seg):
        needs_llm = True
    # Step21 P0: 自傷偵測限同一子句（修過度標記 multi01）
    if any(marker in seg for marker in _COMPLEX_MARKERS):
        needs_llm = True
    return acts, needs_llm

def _segment_condition(segment: str):
    """段落條件（combo/土印/葬送/死靈/覺醒/超進化狀態）。"""
    if m := re.search(r"連擊[_\s]*(\d+)", segment) or \
            re.search(r"本回合[^。]*已使用[^。]*?(\d+)張以上", segment):
        return "combo", int(m.group(1))
    if m := re.search(r"土之秘術[_\s]*(\d+)", segment) or \
            re.search(r"消耗(\d+)個土之印", segment):
        return "earth_rite", int(m.group(1))
    if m := re.search(r"死靈術[_\s]*(\d+)", segment) or \
            re.search(r"消耗墓地[^。]*?(\d+)", segment):
        return "necromancy", int(m.group(1))
    if "葬送" in segment:
        return "burial_rite", 1
    if "覺醒" in segment:
        return "overflow", 7
    if re.search(r"若自己已超進化|處於超進化狀態|已超進化", segment):
        return "super_evolved_state", 0
    if m := re.search(r"魔力增幅(\d+)次以上", segment):
        return "spellboost", int(m.group(1))
    return "none", 0


def _split_segments(raw_text: str):
    """依觸發標記切段，回傳 [(trigger, segment_text)]。

    無標記的開頭段（法術/護符效果、常駐關鍵字）歸 fanfare；
    純關鍵字段不產生 branch（由呼叫端過濾無動作段）。
    """
    # Step21 P1: 「若自己已超進化，則額外…」切成獨立段（條件只套額外效果）
    raw_text = re.sub(r"。(?=若自己已超進化)", "。入場曲 ", raw_text)
    pattern = "(" + "|".join(re.escape(m) for m, _ in _TRIGGER_MARKERS) + ")"
    parts = re.split(pattern, raw_text)
    marker_trigger = dict(_TRIGGER_MARKERS)
    segments, current = [], "fanfare"
    for part in parts:
        if part in marker_trigger:
            current = marker_trigger[part]
            continue
        if part and part.strip(" 。；;，,"):
            segments.append((current, part))
    return segments


def compile_with_local_heuristic(raw_text: str, card_name: str = "",
                                 card_type: str = "") -> dict:
    """規則式編譯中文技能文字 → effects_v2（+ needs_llm metadata）。"""
    raw_text = (raw_text or "").strip()
    # 常駐關鍵字：排除「獲得X」的暫時賦予後仍出現者
    static_text = re.sub(r"獲得【?(?:" + "|".join(_KEYWORD_ZH) + r")】?",
                         "", raw_text)
    # Step21 P0: 條件/召喚語境的關鍵字不是常駐（場上有守護從者、具有【守護】的騎士）
    static_text = re.sub(r"具有【?(?:" + "|".join(_KEYWORD_ZH) + r")】?的",
                         "", static_text)
    static_text = re.sub(r"(?:場上有|若|如果)[^。；;]{0,16}?(?:"
                         + "|".join(_KEYWORD_ZH) + r")從者", "", static_text)
    keywords = [en for zh, en in _KEYWORD_ZH.items() if zh in static_text]
    keywords = list(dict.fromkeys(keywords))
    is_sigil = ("【土之印】" in raw_text or "土之印" in (card_name or "")
                or (card_type == "amulet" and "土之印" in raw_text
                    and "土之秘術" not in raw_text))
    # 目標模式：明確指定單體才填，隨機/全體為 none
    if re.search(r"(?:給予|破壞|指定)(?:1個|指定1個)敵方從者", raw_text) \
            and "隨機" not in raw_text.split("敵方從者")[0][-6:]:
        target_mode = "opp_follower"
    elif re.search(r"(?:給予|指定)(?:1個|指定1個)自己的從者", raw_text):
        target_mode = "my_follower"
    else:
        target_mode = "none"

    branches, unparsed, needs_llm = [], [], False
    pending_cond = None  # 觸發標記前的條件前綴（連擊_2 入場曲…）
    for trigger, segment in _split_segments(raw_text):
        acts, seg_llm = _extract_actions(segment)
        cond_type, cond_val = _segment_condition(segment)
        if not acts and cond_type != "none" and re.fullmatch(
                r"[\s。；;，,、]*(?:連擊|土之秘術|死靈術)[_\s]*\d+"
                r"[\s。；;，,、]*|葬送|覺醒", segment.strip()):
            pending_cond = (cond_type, cond_val)
            continue
        if pending_cond and cond_type == "none":
            cond_type, cond_val = pending_cond
        pending_cond = None
        # 純關鍵字/土印屬性段：無動作且無複雜語意，不算未解析
        residue = re.sub(r"【?(?:" + "|".join(_KEYWORD_ZH) + r"|土之印)】?",
                         "", segment).strip(" 。；;，,、")
        if acts:
            if trigger != "fanfare" and any(
                    a["action_type"] in ("dmg_follower", "destroy_opp_follower", "buff_ally")
                    for a in acts):
                seg_llm = True  # 指定目標僅出牌時可選，進化/攻擊等觸發 sim 不執行
            branches.append({"trigger": trigger,
                             "condition_type": cond_type,
                             "condition_threshold": cond_val,
                             "actions": acts})
            if seg_llm:
                needs_llm = True
                unparsed.append(segment.strip())
        elif residue:
            needs_llm = True
            unparsed.append(segment.strip())
    return {"target_mode": target_mode, "keywords": keywords,
            "is_earth_sigil": is_sigil, "branches": branches,
            "needs_llm": needs_llm, "unparsed_segments": unparsed}


def compile_card_rule_based(card: dict) -> dict:
    """以卡片 dict 編譯：skill_text 主文 + evo_skill_text 進化分支。"""
    skill = (card.get("skill_text") or "").strip()
    evo = (card.get("evo_skill_text") or "").strip()
    if skill or evo:
        compiled = compile_with_local_heuristic(
            skill, card_name=card.get("name", ""),
            card_type=card.get("type", ""))
        if evo and evo != skill:
            evo_compiled = compile_with_local_heuristic(evo)
            for br in evo_compiled["branches"]:
                if br["trigger"] == "fanfare":
                    br = {**br, "trigger": "evolve"}
                if br not in compiled["branches"]:
                    compiled["branches"].append(br)
            compiled["needs_llm"] = (compiled["needs_llm"]
                                     or evo_compiled["needs_llm"])
            compiled["unparsed_segments"] += \
                evo_compiled["unparsed_segments"]
        return compiled
    return compile_with_local_heuristic(
        card.get("raw_text", ""), card_name=card.get("name", ""),
        card_type=card.get("type", ""))


def effects_coverage(cards) -> dict:
    """規則式編譯覆蓋率統計（純函式）。

    cards 為 dict 或 iterable；以 compile_card_rule_based 重算，
    回傳總數/有技能文字數/完全解析/needs_llm 與覆蓋率。
    覆蓋率分母為有技能文字的卡（白板不計）。
    """
    values = cards.values() if isinstance(cards, dict) else list(cards or [])
    with_text = fully = needs = 0
    for card in values:
        text = (card.get("skill_text") or card.get("raw_text") or "").strip()
        if not text:
            continue
        with_text += 1
        if compile_card_rule_based(card)["needs_llm"]:
            needs += 1
        else:
            fully += 1
    return {"total": len(values), "with_text": with_text,
            "fully_parsed": fully, "needs_llm": needs,
            "no_text": len(values) - with_text,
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
    ]



def sync_legacy_effects(card: dict, compiled: dict):
    legacy = {"draw": 0, "dmg_face": 0, "dmg_follower": 0, "heal": 0, "ramp": 0, "buff_atk": 0, "buff_hp": 0, "sevo_face": 0}
    for br in compiled.get("branches", []):
        if br["trigger"] == "fanfare" and br["condition_type"] == "none":
            for act in br["actions"]:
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


def process_single_card(cid: str, card: dict, provider: str, model_name: str) -> tuple[str, dict, str | None]:
    raw_text = card.get("raw_text", "").strip()
    if not raw_text:
        empty_schema = {"target_mode": "none", "keywords": card.get("keywords", []), "is_earth_sigil": False, "branches": []}
        sync_legacy_effects(card, empty_schema)
        return cid, card, None

    user_prompt = f"卡名：{card.get('name')} | 類型：{card.get('type')} | 費用：{card.get('cost')}\n能力原文：{raw_text}"
    for attempt in range(3):
        try:
            if provider == "gemini":
                compiled = compile_with_gemini(user_prompt, model_name)
            elif provider == "openai":
                compiled = compile_with_openai(user_prompt, model_name)
            else:
                compiled = compile_card_rule_based(card)
            sync_legacy_effects(card, compiled)
            card["needs_llm"] = bool(compiled.get("needs_llm"))
            return cid, card, None
        except Exception as e:
            if attempt == 2:
                return cid, card, str(e)
            time.sleep(1.5 * (attempt + 1))
    return cid, card, "Unknown error"


def batch_compile_database(provider: str, model_name: str, workers: int, force: bool, save_interval: int):
    if not os.path.exists(CARDS_DB_PATH):
        print(f"[Compiler] 找不到 {CARDS_DB_PATH}，請先執行 python main.py --mode crawl")
        return

    backup_path = CARDS_DB_PATH + ".bak"
    shutil.copy2(CARDS_DB_PATH, backup_path)
    print(f"[Compiler] 已建立原始卡表備份：{backup_path}")

    with open(CARDS_DB_PATH, "r", encoding="utf-8") as f:
        cards_db: dict[str, dict] = json.load(f)

    targets = [
        (cid, info) for cid, info in cards_db.items()
        if force or not info.get("compiled_v2")
        or (provider != "local" and info.get("needs_llm"))
    ]
    print(f"[Compiler] 總卡數: {len(cards_db)} | 待編譯卡數: {len(targets)} | 引擎: {provider} ({model_name})")
    if not targets:
        print("[Compiler] 所有卡片皆已完成 v2 編譯，若需重新編譯請加上 --force 參數。")
        for line in format_coverage_summary(effects_coverage(cards_db)):
            print(line)
        return

    completed = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_single_card, cid, dict(info), provider, model_name): cid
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
                with open(CARDS_DB_PATH, "w", encoding="utf-8") as f:
                    json.dump(cards_db, f, ensure_ascii=False, indent=2)
                print(f"[Compiler] 進度: {completed}/{len(targets)} (失敗: {errors}) -> 已存檔")

    print(f"\n[Compiler] 批次編譯完成！成功: {completed - errors} 張，失敗: {errors} 張。")
    # Step 7: 覆蓋率統計印在最後（以編譯後卡表重算），避免捲走
    for line in format_coverage_summary(effects_coverage(cards_db)):
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="《闇影詩章：凌越世界》卡片能力結構化 JSON 編譯器")
    parser.add_argument("--provider", choices=["gemini", "openai", "local"], default="gemini")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-interval", type=int, default=25)
    args = parser.parse_args()

    if args.provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        print("[警告] 未偵測到環境變數 GEMINI_API_KEY，自動切換為 --provider local 啟發式編譯模式。")
        args.provider = "local"
    elif args.provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print("[警告] 未偵測到環境變數 OPENAI_API_KEY，自動切換為 --provider local 啟發式編譯模式。")
        args.provider = "local"

    batch_compile_database(args.provider, args.model, args.workers, args.force, args.save_interval)
