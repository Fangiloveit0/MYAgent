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


def compile_with_local_heuristic(raw_text: str) -> dict:
    kw_map = {"疾馳": "storm", "突進": "rush", "守護": "ward", "必殺": "bane", "吸血": "drain", "潛行": "ambush", "威壓": "intimidate"}
    keywords = [v for k, v in kw_map.items() if k in raw_text]
    is_sigil = "土之印" in raw_text and "土之秘術" not in raw_text
    target_mode = "opp_follower" if "1個敵方從者" in raw_text else ("my_follower" if "1個自己的從者" in raw_text else "none")
    branches = []

    def extract_actions(segment: str) -> list[dict]:
        acts = []
        if m := re.search(r"抽取(\d+)張", segment):
            acts.append({"action_type": "draw", "value": int(m.group(1)), "secondary_value": 0, "keyword": ""})
        if m := re.search(r"給予敵方主戰者(\d+)點傷害", segment):
            acts.append({"action_type": "dmg_face", "value": int(m.group(1)), "secondary_value": 0, "keyword": ""})
        if m := re.search(r"給予1個敵方從者(\d+)點傷害", segment):
            acts.append({"action_type": "dmg_follower", "value": int(m.group(1)), "secondary_value": 0, "keyword": ""})
        if m := re.search(r"給予敵方全體從者(\d+)點傷害", segment):
            acts.append({"action_type": "dmg_all_opp", "value": int(m.group(1)), "secondary_value": 0, "keyword": ""})
        if m := re.search(r"回復自己的主戰者(\d+)點", segment):
            acts.append({"action_type": "heal", "value": int(m.group(1)), "secondary_value": 0, "keyword": ""})
        if "PP最大值+1" in segment:
            acts.append({"action_type": "ramp", "value": 1, "secondary_value": 0, "keyword": ""})
        if m := re.search(r"土之印\+(\d+)", segment):
            acts.append({"action_type": "add_earth_sigil", "value": int(m.group(1)), "secondary_value": 0, "keyword": ""})
        return acts

    cond_type, cond_val = "none", 0
    if m := re.search(r"連擊[_\s]*(\d+)", raw_text):
        cond_type, cond_val = "combo", int(m.group(1))
    elif m := re.search(r"土之秘術[_\s]*(\d+)", raw_text):
        cond_type, cond_val = "earth_rite", int(m.group(1))
    elif "葬送" in raw_text:
        cond_type, cond_val = "burial_rite", 1

    base_acts = extract_actions(raw_text.split("超進化時")[0])
    if base_acts:
        branches.append({"trigger": "fanfare", "condition_type": cond_type, "condition_threshold": cond_val, "actions": base_acts})

    if "超進化時" in raw_text:
        sevo_part = raw_text.split("超進化時", 1)[1]
        sevo_acts = extract_actions(sevo_part)
        if sevo_acts:
            branches.append({"trigger": "super_evolve", "condition_type": "none", "condition_threshold": 0, "actions": sevo_acts})

    return {"target_mode": target_mode, "keywords": keywords, "is_earth_sigil": is_sigil, "branches": branches}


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
                compiled = compile_with_local_heuristic(raw_text)
            sync_legacy_effects(card, compiled)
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
    ]
    print(f"[Compiler] 總卡數: {len(cards_db)} | 待編譯卡數: {len(targets)} | 引擎: {provider} ({model_name})")
    if not targets:
        print("[Compiler] 所有卡片皆已完成 v2 編譯，若需重新編譯請加上 --force 參數。")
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
