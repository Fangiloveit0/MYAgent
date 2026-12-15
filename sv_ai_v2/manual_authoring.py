# -*- coding: utf-8 -*-
"""Step81：牌效逐張人工編寫流程。

Nai 指示：爬下來的卡文要用自然語言理解逐張轉成程式碼，
不能直接用腳本自動生成牌效（規則式 compile 會漏、會誤
解析，Step70-74 已多次實證）。本模組是「人工編寫」的
工作流工具，刻意不解析卡文、不產生 effects：

- queue：依優先序排待編寫清單（主流核心卡 > needs_llm >
  最新 6 彈有卡文者），已人工覆寫者自動排除。
- template：為單卡產生空白工作表（worksheet JSON），內含
  爬蟲卡文原文與空白 effects/checklist，內容必須由編寫者
  讀懂卡文後親自填寫。
- check：驗證工作表——schema 列舉、來源/理解筆記/checklist
  是否齊全，並做「交叉核對警告」（effects 用到的數字、
  關鍵字、觸發詞是否能在卡文中找到依據；卡文提到的
  入場曲/謝幕曲/進化時等是否漏寫分支）。警告只提示人工
  複核，工具不會自動補牌效。
- 讀回摘要（describe_effects）：把人工填的 effects 轉回
  中文敘述，讓編寫者與卡文逐句對照（readback）。
- submit：check 通過才寫入 effect_overrides.json（Step79
  人工覆寫層，compile 時優先於自動解析）；同卡已有舊覆寫
  時新的人工編寫結果直接覆蓋舊筆（Step82），另有
  clear-overrides 可封存後清除全部舊覆寫重新開始。
- progress / verify-all：核心卡覆蓋率、佇列剩餘、既有
  覆寫全量 schema 驗證。

用法（於 sv_ai_v2 目錄）：
    python manual_authoring.py queue [--limit 20]
    python manual_authoring.py template <卡名或card_id>
    python manual_authoring.py check manual_work/<card_id>.json
    python manual_authoring.py submit manual_work/<card_id>.json
    python manual_authoring.py progress
    python manual_authoring.py verify-all
    python manual_authoring.py clear-overrides  # 封存後清除舊覆寫

亦可經 main.py --mode manual-effects --manual-cmd queue 等
呼叫（打包版 exe 無法執行獨立 .py 時用此入口）。
完整流程與範例見 MANUAL_EFFECTS.md。
"""
import argparse
import copy
import json
import os
import re
import sys
from datetime import date

from effect_overrides import (
    OVERRIDES_PATH, core_card_names, find_override,
    load_overrides, normalize_name, override_coverage)
from io_utils import atomic_write_json

_HERE = os.path.dirname(os.path.abspath(__file__))
CARDS_PATH = os.path.join(_HERE, "data", "cards.json")
WORK_DIR = os.path.join(_HERE, "manual_work")
WORKSHEET_VERSION = 1

CHECKLIST_ITEMS = (
    "read_skill_text",
    "read_evo_text",
    "trigger_checked",
    "condition_checked",
    "target_checked",
    "numbers_checked",
    "keywords_checked",
    "readback_compared",
)

_KEYWORD_ZH = {
    "storm": "疾馳", "rush": "突進", "ward": "守護",
    "bane": "必殺", "drain": "吸血", "ambush": "潛伏",
    "intimidate": "威壓", "barrier": "障壁",
    # Step91：double_attack 可授予（90034350 宏大的回歸；顯示用二回攻擊）
    "double_attack": "二回攻擊",
    # Step103 A1：triple_attack 可授予（10654110 枯渴的神魔‧阿爾梅斯
    # 超進化時授予自身；顯示用三回攻擊）
    "triple_attack": "三回攻擊",
    # Step103 A1：cannot_attack 可授予（10821120 寡言的暗殺者‧夏莉
    # 進化時授予指定敵方從者；顯示用不能攻擊，與 sandbox_replay 譯名一致）
    "cannot_attack": "不能攻擊",
    # Step99C：light_rune 補中文對照（10603110 徘徊黑暗的野獸
    # 隨機池含光紋；此前 _KEYWORDS 有 light_rune 但此表缺漏，
    # 讀回摘要會顯示英文原名）
    "light_rune": "光紋",
}
_TRIGGER_ZH = {
    "fanfare": "入場曲/使用時", "evolve": "進化時",
    "super_evolve": "超進化時", "last_words": "謝幕曲",
    "strike": "攻擊時", "end_of_turn": "自己回合結束時",
    "start_of_turn": "自己回合開始時",
    "opp_end_of_turn": "敵方回合結束時",
    "opp_start_of_turn": "敵方回合開始時", "act": "策動",
    "attacked": "被攻擊時", "strike_destroy": "攻擊破壞敵從者時",
    "ally_follower_destroyed": "我方從者被破壞時",
    "opp_follower_destroyed": "敵方從者被破壞時",
    "ally_amulet_destroyed": "我方護符被破壞時",
    "opp_amulet_destroyed": "敵方護符被破壞時",
    "self_entered": "此卡進入戰場時",
    "ally_follower_entered": "我方其他從者進場時",
    "opp_follower_entered": "敵方從者進場時",
    "spell_played": "使用法術時", "card_played": "使用卡片時",
    "opp_card_played": "敵方使用卡片時",
    "hand_opp_card_played": "手牌中敵方使用卡片時",
    "card_drawn": "抽牌時", "follower_damaged": "此從者受傷時",
    "leader_damaged": "我方主戰者受傷時",
    "unsupported": "未支援觸發（sim 不執行）",
    # --- Step99B 新增 ---
    "hand_fusion": "與此卡進行融合時（目標角色）",
    "hand_fused_as_material": "此卡被當作融合素材時（素材角色）",
}
_CONDITION_ZH = {
    "none": "無條件", "combo": "連擊", "earth_rite": "土之秘術",
    "necromancy": "死靈術",
    "overflow": "覺醒", "super_evolved_state": "已超進化",
    "spellboost": "魔力增幅", "evidence": "證據",
    "rally": "連携", "fusion": "融合", "threshold": "門檻",
    "enhance": "爆能強化", "enhance_below": "未爆能至該段（改為型基礎段）",
    "faith": "信仰", "skybound": "奧義",
    "rally_this_turn": "本回合連携",
    "target_is_my_amulet": "指定目標為自己的護符卡",
    # --- Step99E 新增 ---
    "used_costs_cover_1_to_8": "本局已使用卡片原始消費含 1～8 全部",
    "unsupported": "未支援條件（sim 不發動）",
}
_TARGET_ZH = {
    "": "（依動作推斷）", "self": "自身",
    "attacker": "攻擊者/進場者",
    "chosen_opp_follower": "指定敵方從者",
    "chosen_my_follower": "指定我方從者",
    "chosen_any_follower": "指定任一從者",
    # Step102A：戰場卡片指定（含護符）
    "chosen_opp_card": "指定敵方戰場卡片",
    "chosen_my_card": "指定我方戰場卡片",
    "chosen_any_card": "指定任一戰場卡片",
    "random_opp_follower": "隨機敵方從者",
    "random_my_follower": "隨機我方從者",
    "random_follower": "隨機從者",
    # Step103A2：手牌指定（單張）
    "chosen_my_hand_follower": "指定自己手牌從者",
    "chosen_my_hand_spellboost": "指定自己手牌魔力增幅時卡片",
    "all_opp_followers": "敵方全體從者",
    "all_my_followers": "我方全體從者",
    "all_followers": "雙方全體從者",
    "all_other_my_followers": "我方其他全體從者",
    "all_other_followers": "其他全體從者",
    "opp_leader": "敵方主戰者", "my_leader": "我方主戰者",
    "both_leaders": "雙方主戰者", "both_players": "雙方玩家",
}
_TRIGGER_TERMS = (
    ("入場曲", ("fanfare", "self_entered")),
    ("謝幕曲", ("last_words",)),
    ("超進化時", ("super_evolve",)),
    ("進化時", ("evolve", "super_evolve")),
    ("策動", ("act",)),
    ("攻擊時", ("strike", "strike_destroy")),
    ("回合結束時", ("end_of_turn", "opp_end_of_turn")),
    ("回合開始時", ("start_of_turn", "opp_start_of_turn")),
)


def load_cards(path=None) -> dict:
    """讀 data/cards.json 回 {card_id: card}；缺檔回 {}。"""
    path = path or CARDS_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        inner = raw.get("cards")
        if isinstance(inner, dict):
            return inner
        return raw
    if isinstance(raw, list):
        return {str(c.get("card_id") or c.get("id") or i): c
                for i, c in enumerate(raw) if isinstance(c, dict)}
    return {}


def _card_text(card: dict) -> str:
    parts = []
    for key in ("skill_text", "evo_skill_text", "raw_text"):
        value = card.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    seen, out = set(), []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return "\n".join(out)


def _needs_llm(card: dict) -> bool:
    if card.get("needs_llm"):
        return True
    eff = card.get("effects_v2")
    return bool(isinstance(eff, dict) and eff.get("needs_llm"))


def build_queue(cards, entries=None, meta_dir=None,
                latest_packs: int = 6) -> list:
    """待人工編寫佇列（純函式，依優先序排序）。

    優先序：0 主流核心卡且 needs_llm、1 主流核心卡、
    2 最新 N 彈 needs_llm、3 最新 N 彈有卡文、
    4 衍生物（token）有卡文。已人工覆寫、無卡文（白板）
    者不列。卡池無 card_set_id 時最新彈範圍視為全部。
    """
    entries = load_overrides() if entries is None else entries
    core = core_card_names(meta_dir)
    core_keys = {normalize_name(n) for n in core}
    latest_sets = set()
    if latest_packs and latest_packs > 0:
        try:
            from compile_effects_llm import latest_card_set_ids
            latest_sets = set(latest_card_set_ids(cards, latest_packs))
        except Exception:
            latest_sets = set()
    items = cards.items() if isinstance(cards, dict) else (
        (c.get("card_id") or "", c) for c in (cards or []))
    queue = []
    for cid, card in items:
        if not isinstance(card, dict):
            continue
        if not _card_text(card):
            continue
        if find_override(card, entries):
            continue
        names = {normalize_name(card.get(k)) for k in
                 ("name", "name_ja", "card_name")}
        names.discard("")
        is_core = bool(names & core_keys)
        needs = _needs_llm(card)
        set_id = str(card.get("card_set_id") or "")
        in_latest = (not latest_sets) or set_id in latest_sets
        if card.get("is_token"):
            priority, reason = 4, "衍生物"
        elif is_core and needs:
            priority, reason = 0, "主流核心卡、自動解析未完成"
        elif is_core:
            priority, reason = 1, "主流核心卡"
        elif needs and in_latest:
            priority, reason = 2, "最新彈、自動解析未完成"
        elif in_latest:
            priority, reason = 3, "最新彈"
        else:
            continue
        decks = []
        for ja, ds in core.items():
            if normalize_name(ja) in names:
                decks = ds
        queue.append({
            "card_id": str(card.get("card_id") or cid or ""),
            "name": card.get("name") or card.get("card_name") or "",
            "name_ja": card.get("name_ja") or "",
            "cost": card.get("cost"),
            "card_set_id": set_id,
            "priority": priority, "reason": reason,
            "needs_llm": needs, "core_decks": decks,
        })
    queue.sort(key=lambda q: (
        q["priority"],
        q["cost"] if isinstance(q["cost"], int) else 99,
        q["name"] or q["name_ja"]))
    return queue


def find_card(cards, query: str):
    """依 card_id 或任一名稱（正規化）找卡，回 (cid, card)。"""
    q = normalize_name(query)
    items = cards.items() if isinstance(cards, dict) else (
        (c.get("card_id") or "", c) for c in (cards or []))
    for cid, card in items:
        if not isinstance(card, dict):
            continue
        if str(card.get("card_id") or cid) == str(query):
            return str(card.get("card_id") or cid), card
        names = {normalize_name(card.get(k)) for k in
                 ("name", "name_ja", "card_name")}
        if q and q in names:
            return str(card.get("card_id") or cid), card
    return None, None


def make_worksheet(card: dict, card_id: str = "") -> dict:
    """產生空白工作表：卡文原文 + 空 effects + checklist。

    effects 刻意留空——工具不解析卡文、不預填任何牌效；
    編寫者讀懂卡文後親自填寫，再以 check 驗證。
    """
    names = []
    for k in ("name", "name_ja", "card_name"):
        v = card.get(k)
        if v and v not in names:
            names.append(v)
    return {
        "worksheet_version": WORKSHEET_VERSION,
        "_說明": ("逐張人工編寫工作表：先逐字讀 card.skill_text / "
                  "evo_skill_text，用自己的話寫 reading_notes，"
                  "再把理解轉成 effects（欄位列舉見 "
                  "MANUAL_EFFECTS.md），最後逐項勾 checklist，"
                  "跑 check 讀回對照後 submit。禁止貼上自動解析"
                  "結果充數。"),
        "card": {
            "card_id": str(card.get("card_id") or card_id or ""),
            "names": names,
            "cost": card.get("cost"),
            "type": card.get("type"),
            "class_id": card.get("class_id", card.get("class")),
            "atk": card.get("atk"), "life": card.get("life"),
            "card_set_id": card.get("card_set_id"),
            "skill_text": card.get("skill_text") or "",
            "evo_skill_text": card.get("evo_skill_text") or "",
        },
        "reading_notes": "",
        "vanilla": False,
        "checklist": {k: False for k in CHECKLIST_ITEMS},
        "author": "",
        "reviewed_by": "",
        "source": "",
        "mode": "replace",
        "effects": {
            "target_mode": "none",
            "keywords": [],
            "evo_keywords": [],
            "branches": [],
        },
    }


def write_worksheet(card: dict, card_id: str = "",
                    work_dir=None) -> str:
    """寫工作表到 manual_work/<card_id>.json，回路徑。

    已存在不覆寫（保護編寫中內容），拋 FileExistsError。
    """
    work_dir = work_dir or WORK_DIR
    os.makedirs(work_dir, exist_ok=True)
    cid = str(card.get("card_id") or card_id or "unknown")
    path = os.path.join(work_dir, f"{cid}.json")
    if os.path.exists(path):
        raise FileExistsError(
            f"工作表已存在，不覆寫編寫中內容：{path}")
    atomic_write_json(path, make_worksheet(card, cid))
    return path


def load_worksheet(path: str) -> dict:
    with open(path, encoding="utf-8-sig") as f:
        ws = json.load(f)
    if not isinstance(ws, dict) or "card" not in ws \
            or "effects" not in ws:
        raise ValueError(f"工作表格式錯誤（缺 card/effects）：{path}")
    return ws


def _describe_action(act: dict) -> str:
    at = act.get("action_type", "?")
    v, sv = act.get("value", 0), act.get("secondary_value", 0)
    target = _TARGET_ZH.get(act.get("target", ""),
                            act.get("target", ""))
    kw = _KEYWORD_ZH.get(act.get("keyword", ""),
                         act.get("keyword", ""))
    parts = [f"{at}"]
    if target:
        parts.append(f"目標={target}")
    if v or sv:
        parts.append(f"數值={v}/{sv}" if sv else f"數值={v}")
    if act.get("value_source"):
        parts.append(f"變量來源={act['value_source']}")
    if act.get("secondary_source"):
        parts.append(f"次要變量來源={act['secondary_source']}")
    if act.get("filter_last_words"):
        # Step99A：bool 值 True==1，通用迴圈的 `val not in
        # (..., 1)` 會誤排除，故在此明示。
        parts.append("filter_last_words=true")
    if kw:
        parts.append(f"關鍵字={kw}")
    if act.get("keyword_pool"):
        parts.append("隨機關鍵字池=" + "、".join(
            _KEYWORD_ZH.get(k, k)
            for k in act["keyword_pool"]))
    if act.get("filter_damaged"):
        parts.append("只取已受傷")
    if act.get("token_name"):
        parts.append(f"衍生物={act['token_name']}")
    for key in ("filter_type", "filter_cost", "filter_cost_max",
                "filter_cost_min", "filter_class_id",
                "filter_name", "distinct_name", "source", "duration",
                "target_count", "hp_value"):
        val = act.get(key)
        # Step99E：值 1 只有 target_count 是預設（不印），其餘
        # 欄位的 1 皆有意義（filter_class_id=1 精靈、
        # filter_cost=1、distinct_name=True），須印出；舊版
        # 一律排除 1，會使上述欄位在讀回時靜默消失。
        if val not in (None, "", -1, False) and not (
                key == "target_count" and val == 1):
            parts.append(f"{key}={val}")
    return " ".join(parts)


def describe_effects(effects: dict) -> list:
    """effects 讀回摘要（中文敘述行 list，純函式）。"""
    lines = []
    if not isinstance(effects, dict):
        return ["（effects 非 dict）"]
    tm = effects.get("target_mode", "none")
    if tm != "none":
        lines.append(f"打出時指定目標：{tm}")
    for field, label in (("keywords", "常駐關鍵字"),
                         ("evo_keywords", "進化後關鍵字")):
        kws = effects.get(field) or []
        if kws:
            lines.append(f"{label}：" + "、".join(
                _KEYWORD_ZH.get(k, k) for k in kws))
    flags = [k for k in ("is_earth_sigil", "is_emblem",
                         "untargetable", "immune_damage",
                         "cannot_attack", "double_attack",
                         "cannot_be_attacked",
                         "cannot_be_destroyed_by_effects",
                         "must_be_targeted", "cannot_evolve",
                         # Step99B：無法使用（90071210/20 核）
                         "unusable")
             if effects.get(k)]
    if flags:
        lines.append("常駐旗標：" + "、".join(flags))
    for i, br in enumerate(effects.get("branches") or []):
        if not isinstance(br, dict):
            lines.append(f"分支{i + 1}：（格式錯誤）")
            continue
        trig = _TRIGGER_ZH.get(br.get("trigger"),
                               br.get("trigger", "?"))
        cond = br.get("condition_type", "none")
        cond_zh = _CONDITION_ZH.get(cond, cond)
        if cond == "threshold":
            cond_zh = (f"門檻 {br.get('condition_metric', '')} "
                       f"{br.get('condition_op', '>=')} "
                       f"{br.get('condition_threshold', 0)}")
        elif cond != "none":
            cond_zh = (f"{cond_zh}"
                       f"（門檻 {br.get('condition_threshold', 0)}）")
        extra = []
        if br.get("evolved_only"):
            extra.append("僅進化後")
        if br.get("choose_group"):
            extra.append(f"選擇群組{br['choose_group']}")
        if br.get("random_group"):
            extra.append(f"隨機群組{br['random_group']}"
                         f"（挑{br.get('random_pick', 0) or 1}個）")
        if br.get("act_cost"):
            extra.append(f"策動費用{br['act_cost']}PP")
        head = f"分支{i + 1}【{trig}】條件：{cond_zh}"
        if extra:
            head += "（" + "、".join(extra) + "）"
        lines.append(head)
        for act in br.get("actions") or []:
            if isinstance(act, dict):
                lines.append(f"  - {_describe_action(act)}")
    if not lines:
        lines.append("（無效果：白板）")
    return lines


def _text_numbers(text: str) -> set:
    norm = text.translate(str.maketrans(
        "０１２３４５６７８９", "0123456789"))
    return {int(x) for x in re.findall(r"\d+", norm)}


def _effect_numbers(effects: dict) -> set:
    nums = set()
    for br in effects.get("branches") or []:
        if not isinstance(br, dict):
            continue
        if br.get("condition_threshold"):
            nums.add(int(br["condition_threshold"]))
        if br.get("act_cost"):
            nums.add(int(br["act_cost"]))
        for act in br.get("actions") or []:
            if not isinstance(act, dict):
                continue
            for key in ("value", "secondary_value", "hp_value",
                        "filter_cost", "filter_cost_max",
                        "filter_cost_min", "target_count"):
                val = act.get(key)
                if isinstance(val, int) and val > 0:
                    nums.add(val)
    return nums


def check_worksheet(ws: dict) -> dict:
    """驗證工作表，回 {ok, errors, warnings, readback}。

    errors：流程未完成或 schema 錯誤，submit 會被拒。
    warnings：與卡文交叉核對的可疑處（數字/關鍵字/觸發詞
    找不到依據或疑似漏寫），須人工複核——工具只提示，
    不自動修正牌效。
    """
    errors, warnings = [], []
    card = ws.get("card") or {}
    effects = ws.get("effects")
    text = "\n".join(t for t in (card.get("skill_text"),
                                 card.get("evo_skill_text")) if t)
    if not str(ws.get("reading_notes") or "").strip():
        errors.append("reading_notes 未填：須先用自己的話寫下"
                      "對卡文的理解，再轉成 effects")
    if not str(ws.get("source") or "").strip():
        errors.append("source 未填：須註明卡面/查證來源")
    if not str(ws.get("author") or "").strip():
        errors.append("author 未填：須註明編寫者")
    checklist = ws.get("checklist") or {}
    undone = [k for k in CHECKLIST_ITEMS if not checklist.get(k)]
    if undone:
        errors.append("checklist 未全勾：" + "、".join(undone))
    blob = json.dumps(ws, ensure_ascii=False)
    if "TODO" in blob or "待填" in blob:
        errors.append("工作表仍含 TODO/待填佔位字樣")
    if not isinstance(effects, dict):
        errors.append("effects 須為 dict")
        effects = {}
    else:
        try:
            from compile_effects_llm import validate_override_effects
            validate_override_effects(
                effects, label=f"（{card.get('names')}）")
        except ValueError as e:
            errors.append(str(e))
        except ImportError as e:
            errors.append(f"無法載入 schema 驗證（{e}），"
                          "請先安裝 requirements.txt 套件")
    branches = effects.get("branches") or []
    has_effect = bool(branches or effects.get("keywords")
                      or effects.get("evo_keywords"))
    if text.strip() and not has_effect and not ws.get("vanilla"):
        errors.append("卡文有文字但 effects 為空：若確為白板請"
                      "將 vanilla 設 true 並在 reading_notes 說明")
    if ws.get("vanilla") and "【" in text:
        warnings.append("vanilla=true 但卡文含【】效果標記，"
                        "請複核是否漏寫")
    text_nums = _text_numbers(text)
    for n in sorted(_effect_numbers(effects) - text_nums):
        warnings.append(
            f"effects 使用數字 {n}，但卡文中找不到此數字，"
            "請複核（可能為隱含數量，如召喚 1 個）")
    used_kw = set(effects.get("keywords") or []) \
        | set(effects.get("evo_keywords") or [])
    for br in branches:
        if isinstance(br, dict):
            for act in br.get("actions") or []:
                if isinstance(act, dict) and act.get("keyword"):
                    used_kw.add(act["keyword"])
                # Step99C：隨機池關鍵字亦計入已用關鍵字
                if isinstance(act, dict):
                    used_kw |= {k for k in
                                (act.get("keyword_pool") or [])
                                if isinstance(k, str)}
    for kw in sorted(used_kw):
        zh = _KEYWORD_ZH.get(kw, kw)
        if zh not in text:
            warnings.append(f"effects 含關鍵字「{zh}」，卡文中"
                            "找不到此詞，請複核")
    for kw, zh in _KEYWORD_ZH.items():
        if zh in text and kw not in used_kw:
            warnings.append(f"卡文提到「{zh}」，effects 未含此"
                            "關鍵字，請複核是否漏寫")
    triggers = {br.get("trigger") for br in branches
                if isinstance(br, dict)}
    for term, accepted in _TRIGGER_TERMS:
        if term in text and not (triggers & set(accepted)):
            warnings.append(
                f"卡文提到「{term}」，effects 無對應分支"
                f"（{'/'.join(accepted)}），請複核是否漏寫")
    if (card.get("evo_skill_text") or "").strip() \
            and not effects.get("evo_keywords") \
            and not (triggers & {"evolve", "super_evolve"}) \
            and not any(isinstance(br, dict)
                        and br.get("evolved_only")
                        for br in branches):
        warnings.append("有進化文但 effects 無 evo_keywords / "
                        "進化分支 / evolved_only 分支，請複核"
                        "進化效果是否漏寫")
    return {"ok": not errors, "errors": errors,
            "warnings": warnings,
            "readback": describe_effects(effects)}


def format_check(result: dict, ws: dict) -> str:
    card = ws.get("card") or {}
    lines = [f"卡片：{'/'.join(card.get('names') or [])}"
             f"（{card.get('card_id', '')}）",
             "卡文：", card.get("skill_text") or "（無）"]
    if card.get("evo_skill_text"):
        lines += ["進化文：", card["evo_skill_text"]]
    lines += ["", "人工 effects 讀回摘要（與卡文逐句對照）："]
    lines += [f"  {l}" for l in result["readback"]]
    if result["errors"]:
        lines += ["", "錯誤（須修正才能 submit）："]
        lines += [f"  ✗ {e}" for e in result["errors"]]
    if result["warnings"]:
        lines += ["", "警告（人工複核，工具不自動修正）："]
        lines += [f"  △ {w}" for w in result["warnings"]]
    lines += ["", "結果：" + ("通過，可 submit" if result["ok"]
                              else "未通過")]
    return "\n".join(lines)


def _entry_matches_card(entry: dict, probe: dict) -> bool:
    """覆寫 entry 是否對應 probe 卡（card_id 或任一卡名）。"""
    cid = str(probe.get("card_id") or "")
    if cid and cid in [str(x) for x in entry.get("card_ids") or []]:
        return True
    probe_names = {normalize_name(probe.get(k))
                   for k in ("name", "name_ja", "card_name")
                   if probe.get(k)}
    entry_names = {normalize_name(n)
                   for n in entry.get("names") or []}
    return bool(probe_names & entry_names)


def clear_overrides(overrides_path=None, today: str = "") -> dict:
    """封存後清除全部舊牌效覆寫（Step82，Nai 要求重做時用）。

    舊檔先複製為 effect_overrides.bak-<日期時間>.json 封存
    （不刪除、可還原），再把 overrides 清空（保留「說明」
    等其他欄位）。回傳 {cleared, archive_path}。檔案不存在
    或本來就空時 cleared=0、不捏造封存檔。清除後 compile
    會退回自動解析，須逐張人工編寫 submit 新結果覆蓋，
    並重跑 compile 才生效。
    """
    path = overrides_path or OVERRIDES_PATH
    if not os.path.exists(path):
        return {"cleared": 0, "archive_path": None}
    entries = load_overrides(path)
    if not entries:
        return {"cleared": 0, "archive_path": None}
    stamp = today or __import__("datetime").datetime.now().strftime(
        "%Y%m%d-%H%M%S")
    archive = f"{path}.bak-{stamp}"
    seq = 1
    while os.path.exists(archive):
        seq += 1
        archive = f"{path}.bak-{stamp}-{seq}"
    with open(path, encoding="utf-8-sig") as f:
        raw_text = f.read()
    with open(archive, "w", encoding="utf-8") as f:
        f.write(raw_text)
    try:
        raw = json.loads(raw_text)
    except ValueError:
        raw = {}
    if not isinstance(raw, dict):
        raw = {"overrides": []}
    raw["overrides"] = []
    atomic_write_json(path, raw, backup=False)
    return {"cleared": len(entries), "archive_path": archive}


def submit_worksheet(ws: dict, overrides_path=None,
                     today: str = "") -> dict:
    """check 通過後寫入 effect_overrides.json，回新 entry。

    Step82：人工編寫結果覆蓋舊覆寫——同卡已有舊筆（或
    多筆重複舊筆）時以新結果取代第一筆位置、其餘重複
    舊筆一併清除，不再拒絕 submit。回傳 entry 另含
    replaced（是否覆蓋了舊筆）與 removed_duplicates，
    此二欄只在回傳值、不寫入檔案。寫入保留原檔其他
    欄位（如「說明」），原子寫入並備份。
    """
    result = check_worksheet(ws)
    if not result["ok"]:
        raise ValueError("工作表未通過 check，拒絕 submit："
                         + "；".join(result["errors"]))
    path = overrides_path or OVERRIDES_PATH
    entries = load_overrides(path) if os.path.exists(path) else []
    card = ws.get("card") or {}
    names = card.get("names") or [""]
    probe = {"card_id": card.get("card_id"),
             "name": names[0], "name_ja": names[-1]}
    entry = {
        "names": names,
        "card_ids": [card["card_id"]] if card.get("card_id") else [],
        "mode": ws.get("mode", "replace"),
        "source": ws["source"],
        "author": ws["author"],
        "reviewed_by": ws.get("reviewed_by", ""),
        "reading_notes": ws["reading_notes"],
        "authored_date": today or date.today().isoformat(),
        "effects": copy.deepcopy(ws["effects"]),
    }
    raw = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raw = {"overrides": raw}
    matching = [i for i, e in enumerate(entries)
                if _entry_matches_card(e, probe)]
    if matching:
        kept = [e for i, e in enumerate(entries)
                if i not in set(matching)]
        kept.insert(matching[0], entry)
        raw["overrides"] = kept
    else:
        raw["overrides"] = entries + [entry]
    atomic_write_json(path, raw, backup=True)
    return dict(entry, replaced=bool(matching),
                removed_duplicates=max(0, len(matching) - 1))


def progress_report(cards, entries=None, meta_dir=None) -> dict:
    """人工編寫進度（純函式）：覆寫總數/核心覆蓋/佇列剩餘。"""
    entries = load_overrides() if entries is None else entries
    coverage = override_coverage(entries, meta_dir, cards=cards)
    queue = build_queue(cards, entries, meta_dir)
    by_priority = {}
    for q in queue:
        by_priority[q["priority"]] = \
            by_priority.get(q["priority"], 0) + 1
    return {
        "overrides_total": len(entries),
        "core_total": coverage["core_total"],
        "core_covered": len(coverage["covered"]),
        "core_missing": coverage["missing"],
        "core_coverage": coverage["coverage"],
        "queue_remaining": len(queue),
        "queue_by_priority": by_priority,
    }


def format_progress(report: dict) -> str:
    lines = [
        f"人工覆寫總數：{report['overrides_total']} 筆",
        f"主流核心卡覆蓋：{report['core_covered']}/"
        f"{report['core_total']}"
        f"（{report['core_coverage']:.1%}）",
        f"待編寫佇列剩餘：{report['queue_remaining']} 張"
        f"（依優先序 {report['queue_by_priority']}）",
    ]
    if report["core_missing"]:
        lines.append("核心卡待編寫（前 20）："
                     + "、".join(report["core_missing"][:20]))
    return "\n".join(lines)


def verify_all_overrides(entries=None) -> dict:
    """既有覆寫全量驗證：schema + 重複比對鍵偵測。"""
    entries = load_overrides() if entries is None else entries
    try:
        from compile_effects_llm import validate_override_effects
    except ImportError as e:
        return {"ok": False, "total": len(entries),
                "errors": [f"無法載入 schema 驗證（{e}），"
                           "請先安裝 requirements.txt 套件"]}
    errors, seen = [], {}
    for i, entry in enumerate(entries):
        label = entry.get("names") or entry.get("card_ids")
        try:
            validate_override_effects(entry.get("effects") or {},
                                      label=f"（{label}）")
        except ValueError as e:
            errors.append(str(e))
        for name in entry.get("names") or []:
            key = normalize_name(name)
            if key in seen:
                errors.append(f"覆寫重複卡名：{name}"
                              f"（第 {seen[key]} 與 {i} 筆）")
            seen[key] = i
        for cid in entry.get("card_ids") or []:
            key = f"id:{cid}"
            if key in seen:
                errors.append(f"覆寫重複 card_id：{cid}")
            seen[key] = i
    return {"ok": not errors, "total": len(entries),
            "errors": errors}


def run_manual_authoring(cmd: str, card_query: str = "",
                         file_path: str = "", limit: int = 20,
                         cards_path=None, overrides_path=None,
                         work_dir=None) -> int:
    """CLI 主邏輯（main.py --mode manual-effects 共用）。"""
    # Windows 主控台預設 cp950，卡名/卡文含 ・（U+30FB）等字元
    # 時 print 會 UnicodeEncodeError；改以 replace 輸出（缺字
    # 顯示 ?），不讓佇列印不出來。StringIO 等無 reconfigure 的
    # 導向目標直接略過。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass
    if cmd == "clear-overrides":
        result = clear_overrides(overrides_path)
        if result["cleared"]:
            print(f"已清除舊牌效覆寫 {result['cleared']} 筆，"
                  f"封存於 {result['archive_path']}（可還原）。")
            print("下一步逐張人工編寫 submit 新結果，並重跑 "
                  "compile 生效：python main.py --mode compile "
                  "--provider local")
        else:
            print("目前沒有舊牌效覆寫可清除。")
        return 0
    cards = load_cards(cards_path)
    if cmd == "verify-all":
        entries = load_overrides(overrides_path) \
            if overrides_path and os.path.exists(overrides_path) \
            else load_overrides()
        result = verify_all_overrides(entries)
        print(f"人工覆寫共 {result['total']} 筆，"
              + ("全數通過 schema 驗證" if result["ok"]
                 else "有錯誤："))
        for e in result["errors"]:
            print(f"  ✗ {e}")
        return 0 if result["ok"] else 1
    if cmd in ("check", "submit"):
        if not file_path:
            print("[ManualEffects] 請指定工作表路徑")
            return 2
        ws = load_worksheet(file_path)
        if cmd == "check":
            result = check_worksheet(ws)
            print(format_check(result, ws))
            return 0 if result["ok"] else 1
        try:
            entry = submit_worksheet(ws, overrides_path)
        except ValueError as e:
            print(f"[ManualEffects] {e}")
            return 1
        action = "已覆蓋舊覆寫" if entry.get("replaced") \
            else "已寫入人工覆寫"
        print(f"{action}：{entry['names']}")
        print("下一步重跑 compile 生效："
              "python main.py --mode compile --provider local")
        return 0
    if not cards:
        print("[ManualEffects] 找不到 data/cards.json，"
              "請先爬蟲：python main.py --mode crawl，"
              "再 --mode compile 產出稽核後編寫。")
        return 1
    entries = load_overrides(overrides_path) \
        if overrides_path and os.path.exists(overrides_path) \
        else load_overrides()
    if cmd == "queue":
        queue = build_queue(cards, entries)
        print(f"待人工編寫佇列共 {len(queue)} 張"
              f"（顯示前 {min(limit, len(queue))} 張，"
              "優先序 0=核心+未解析 … 4=衍生物）：")
        for q in queue[:limit]:
            print(f"  [P{q['priority']}] "
                  f"{q['name'] or q['name_ja']}"
                  f"（{q['card_id']}，{q['cost']}費）{q['reason']}")
        print("下一步：python manual_authoring.py template <卡名>")
        return 0
    if cmd in ("template", "show"):
        cid, card = find_card(cards, card_query)
        if card is None:
            print(f"[ManualEffects] 卡池找不到：{card_query}")
            return 1
        if find_override(card, entries):
            # Step82：允許修訂重編，submit 時新結果覆蓋舊筆
            print(f"[ManualEffects] {card_query} 已有人工覆寫，"
                  "本次為修訂重編，submit 後新結果將覆蓋舊筆。")
            if cmd == "show":
                pass
            else:
                try:
                    path = write_worksheet(card, cid, work_dir)
                except FileExistsError as e:
                    print(f"[ManualEffects] {e}")
                    return 1
                print(f"工作表已產生：{path}")
                return 0
        if cmd == "show":
            print(f"卡名：{card.get('name')} / "
                  f"{card.get('name_ja')}（{cid}，"
                  f"{card.get('cost')}費）")
            print("卡文：", card.get("skill_text") or "（無）")
            if card.get("evo_skill_text"):
                print("進化文：", card["evo_skill_text"])
            return 0
        try:
            path = write_worksheet(card, cid, work_dir)
        except FileExistsError as e:
            print(f"[ManualEffects] {e}")
            return 1
        print(f"工作表已產生：{path}")
        print("請讀懂卡文後親自填寫 reading_notes / effects / "
              "checklist，再跑 check 對照讀回摘要。")
        return 0
    if cmd == "progress":
        print(format_progress(progress_report(cards, entries)))
        return 0
    print(f"[ManualEffects] 未知指令：{cmd}")
    return 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="牌效逐張人工編寫（Step81）：佇列/範本/"
                    "驗證/提交，工具不自動生成牌效")
    parser.add_argument("cmd", choices=[
        "queue", "show", "template", "check", "submit",
        "progress", "verify-all", "clear-overrides"])
    parser.add_argument("target", nargs="?", default="",
                        help="卡名/card_id（show/template）或"
                             "工作表路徑（check/submit）")
    parser.add_argument("--limit", type=int, default=20,
                        help="queue 顯示張數（預設 20）")
    args = parser.parse_args(argv)
    if args.cmd in ("show", "template"):
        return run_manual_authoring(args.cmd,
                                    card_query=args.target,
                                    limit=args.limit)
    return run_manual_authoring(args.cmd, file_path=args.target,
                                limit=args.limit)


if __name__ == "__main__":
    sys.exit(main())
