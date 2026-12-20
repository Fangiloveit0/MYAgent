"""Step 43B：自我演進變體引擎（evolution）。

以現有主流構築（14 套代表表 + meta_decks/variants/ 變體，
經 data/meta_archetypes.json 的 deck_ids 載入）為母體，用遺傳
算法（突變 / 交叉 / 合法性修復）產生新變體，以模擬器自我對局
（貪婪策略，或呼叫端提供的 brain evaluator/policy）對主流池
評估綜合勝率，保留高勝率者寫入
meta_decks/variants/<slug>/evolved_*.txt。

誠實標示原則：
- evolved 檔頭明示「演化產物（非人工牌表）」、世代、評估勝率、
  局數與日期；weight 依勝率換算且上限 1.0，不讓演化產物在
  belief/inclusion 中壓過人工蒐集的真實變體。
- 勝率為「貪婪策略自我對局」的相對指標（雙方同策略），
  不是實戰勝率；局數少時噪音大，檔頭與回傳 dict 皆附局數。
- 不覆蓋既有檔案：檔名含日期與內容雜湊，碰撞時加序號；
  與母體代表表/既有變體完全相同的構築不寫檔。
- meta_archetypes.json 缺失或 deck_ids 未填滿（尚未 build-meta）
  時明確回報錯誤，不捏造牌組假裝演化。

核心契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、hand (9,16)、
board (5,16)；本模組只組牌與對弈，不改張量形狀。

主要介面（供 UI 背景呼叫）：
- evaluate_deck_vs_meta(deck_ids, db, games=52, ...) -> dict
    {winrate, games, wins, losses, draws,
     per_archetype: {slug: {name, winrate, games, wins, ...}}}
    games 為「總局數」，輪替分配到各 archetype、先後手交替。
- run_evolution(generations, population, games_per_eval,
                log_callback, ...) -> dict 摘要
    log_callback(str) 逐行回報進度（UI 背景執行緒安全地轉送即可）。
- run_evolution_from_deck(deck_ids, deck_name, generations,
                population, games_per_eval, log_callback,
                should_stop, seed, db, save, ...) -> dict
    Step 49B：以匯入牌組為母體種子自然演進出其變體
Step 58：變體差異明示（format_deck_diff 逐卡列出
    移除/加入哪些牌、張數變化、費用曲線變化），log 與
    回傳 diff_text 皆附，UI 直接顯示「換了哪些牌」。
    （原牌組納入菁英、突變 1-3 張、同 slug 主流/變體作
    交叉第二親本）；slug 推斷不出時存 user_evolved 目錄
    明示，不亂歸入主流 archetype。
- infer_deck_slug(deck_ids, db, meta_pool) -> dict
    以職業 + 對主流 archetype 相似度推斷 slug。
- repair_deck / mutate_deck / crossover_decks / is_legal_deck
- load_meta_pool(db) / save_evolved_variant(...)
- Step116：沙盒限定官方輪替環境——is_rotation_card /
  deck_pool_ids / repair_deck / mutate_deck / crossover_decks
  預設 rotation_only=True；newest_rotation_printing /
  normalize_deck_printings 同名卡換最新輪替版。

db 介面：CardDatabase（.cards dict）或直接傳 cards dict 皆可。
卡片欄位沿用 module_1_database：id/name/name_ja/class_id
（0=中立）/cost/atk/hp/type/is_token/deck_enabled_num
（限制卡為 1，同名上限 = min(3, deck_enabled_num)，
與 deck_copy_cap 一致）。
"""
import hashlib
import json
import os
import random
import time
from collections import Counter

from config import META_ARCHETYPES_PATH, resource_path
from variant_model import slugify_archetype_name

DECK_SIZE = 40
MAX_COPIES = 3
# Step62 保留上限：每 slug 演進變體只留最新 10 份，
# 整夜演進不無限累積 evolved_*.txt（人工變體不受影響）
EVOLVED_VARIANT_KEEP = 10
END_TURN_ACTION = 158
MAX_EVAL_STEPS = 600

# 貪婪策略狀態評估權重（見 _evaluate_state）
_W_HP = 1.0
_W_BOARD_ATK = 0.55
_W_BOARD_HP = 0.35
_W_WARD = 0.4
_W_HAND = 0.25
_W_DECK = 0.02
_FACE_BONUS = 0.35
# 老師退場臂擾動考官（Nai 2026-12-20 核准）：處置是
# B 不吃啟發式老師，判準啟發式軸若用同一老師，量到
# 處置x考官交互。本臂評估軸換擾動版：六權重與打臉
# 加分各乘 lognormal(0, sd=0.3) 因子，seed 定死、
# 兩臂同考官同 seed 配對、局數不變。僅評估用
# （model_progress 讀 SV_EVAL_HEURISTIC_PERTURBED），
# 訓練端教師恆原版。冒煙：A 對擾動版勝率須在原版
# +-10pp 內，超出以 SV_EVAL_HEURISTIC_SD 調 sd。
PERTURBED_HEURISTIC_SEED = 20261220
PERTURBED_HEURISTIC_SD = 0.3
_HEURISTIC_WEIGHT_KEYS = ("hp", "board_atk", "board_hp",
                          "ward", "hand", "deck", "face_bonus")
_HEURISTIC_BASE_WEIGHTS = {
    "hp": _W_HP, "board_atk": _W_BOARD_ATK,
    "board_hp": _W_BOARD_HP, "ward": _W_WARD,
    "hand": _W_HAND, "deck": _W_DECK,
    "face_bonus": _FACE_BONUS}


def perturbed_heuristic_weights(sd=PERTURBED_HEURISTIC_SD,
                                seed=PERTURBED_HEURISTIC_SEED):
    """擾動考官權重（純函式，確定性）：原權重逐項乘
    lognormal(0, sd) 因子（固定順序抽樣）。sd<=0/壞值
    回原權重。打臉加分同法擾動、預先定死。"""
    try:
        sd = float(sd)
    except (TypeError, ValueError):
        sd = PERTURBED_HEURISTIC_SD
    if not (sd == sd) or sd in (float("inf"), float("-inf")):
        sd = PERTURBED_HEURISTIC_SD
    if sd <= 0:
        return dict(_HEURISTIC_BASE_WEIGHTS)
    rng = random.Random(int(seed))
    return {k: _HEURISTIC_BASE_WEIGHTS[k]
            * rng.lognormvariate(0.0, sd)
            for k in _HEURISTIC_WEIGHT_KEYS}


# ------------------------------------------------------------------
# 基礎：卡池存取與合法性
# ------------------------------------------------------------------

def _cards_of(db) -> dict:
    """db（CardDatabase 或 dict）-> {card_id(str): card dict}。"""
    cards = getattr(db, "cards", db)
    if not isinstance(cards, dict):
        raise TypeError("db 須為 CardDatabase 或 cards dict")
    return {str(cid): c for cid, c in cards.items()
            if isinstance(c, dict)}


def copy_cap(card: dict, max_copies: int = MAX_COPIES) -> int:
    """同名上限，與 module_1_database.deck_copy_cap 同語意。

    衍生物（is_token）或 deck_enabled_num=0 回 0（不可組牌）；
    限制卡 deck_enabled_num=1 回 1；其餘 min(3, deck_enabled_num)。
    本地實作避免 import module_1_database 拖入 cv2/httpx，
    使 UI 背景執行緒與測試可輕量載入本模組。
    """
    if not isinstance(card, dict) or card.get("is_token"):
        return 0
    enabled = card.get("deck_enabled_num")
    if enabled is None:
        return max_copies
    try:
        return max(0, min(max_copies, int(enabled)))
    except (TypeError, ValueError):
        return 0


def _class_of(card: dict):
    try:
        return int(card.get("class_id", 0))
    except (TypeError, ValueError):
        return None


def is_rotation_card(card: dict) -> bool:
    """是否為官方輪替環境合法卡（Step116）。

    官方輪替旗標 is_include_rotation is True 才算合法；
    缺欄位、False 或任何非 True 值一律視為非輪替
    （fail-closed：沙盒只用明確輪替合法的卡）。
    token 卡 rotation=False（衍生物本就不可組牌）。
    """
    return isinstance(card, dict) and \
        card.get("is_include_rotation") is True


def _card_set_rank(card: dict) -> int:
    """card_set_id 數值（Step116 再版新舊比較用）。

    缺欄位或非數字回 -1（排最後），不因缺資料而誤判為新版。
    """
    try:
        return int(card.get("card_set_id"))
    except (TypeError, ValueError):
        return -1


def deck_rotation_violations(deck_ids, db) -> list:
    """牌組中非輪替卡的 card_id 清單（Step116 防衛檢查用）。

    未知卡（不在 db）亦視為違規（fail-closed）；空清單
    表示全為輪替合法卡。
    """
    cards = _cards_of(db)
    bad = []
    for cid in deck_ids or []:
        cid = str(cid)
        if not is_rotation_card(cards.get(cid)):
            bad.append(cid)
    return bad


def _rotation_newest_map(cards: dict) -> dict:
    """{(卡名, 職業): 最新輪替版 card_id}（Step116，單次掃描）。

    只收輪替合法且可組牌的卡；卡名取 name_ja（無則 name）；
    同組取 card_set_id 最大者（同彈取 card_id 最大，確定性）。
    舊印刷（同名已有更新輪替版）不在此表對應的新 id 之列，
    呼叫端據此排除。
    """
    best = {}
    for cid, card in cards.items():
        if not is_rotation_card(card) or copy_cap(card) <= 0:
            continue
        key = card.get("name_ja") or card.get("name")
        if not key:
            continue
        group = (key, _class_of(card))
        cand = (_card_set_rank(card), cid)
        if group not in best or cand > best[group][0]:
            best[group] = (cand, cid)
    return {group: cid for group, (_rank, cid) in best.items()}


def newest_rotation_printing(card_id, db):
    """同名卡的最新輪替版本 card_id（Step116，純函式）。

    以 name_ja／name 找同名候選，限輪替合法且可組牌
    （copy_cap>0、非 token）、同職業，取 card_set_id 最大者
    （同彈取 card_id 最大，確定性）；原卡已是最新版或
    無輪替版本時回傳原 id（不捏造）。
    """
    cards = _cards_of(db)
    cid = str(card_id)
    card = cards.get(cid)
    if card is None:
        return cid
    key = card.get("name_ja") or card.get("name")
    if not key:
        return cid
    newest = _rotation_newest_map(cards).get((key, _class_of(card)))
    return newest if newest is not None else cid


def normalize_deck_printings(deck_ids, db):
    """牌組逐張換為最新輪替版本（Step116，純函式）。

    回傳 (new_ids, changes)，changes 為
    [{old_id, new_id, name}]；無輪替版本者保留原 id、
    不列入 changes。張數與順序不變。Step117：changes 以
    old_id 去重（同一張卡多張同換版只記一筆，順序維持
    首次出現順序），避免 load_meta_pool 對同一張卡發
    重複警告。
    """
    cards = _cards_of(db)
    new_ids, changes = [], []
    seen_old = set()
    for cid in deck_ids or []:
        cid = str(cid)
        new_id = newest_rotation_printing(cid, db)
        if new_id != cid and cid not in seen_old:
            seen_old.add(cid)
            card = cards.get(cid) or {}
            changes.append({
                "old_id": cid, "new_id": new_id,
                "name": card.get("name_ja") or card.get("name")
                or cid})
        new_ids.append(new_id)
    return new_ids, changes


def deck_pool_ids(db, class_id=None, rotation_only=True) -> list:
    """可組牌 card_id 清單（同職業 + 中立），依 id 排序。

    Step116：預設 rotation_only=True，只放官方輪替合法卡
    （fail-closed；缺 is_include_rotation 視為非輪替），且
    同名多版本只留最新輪替版（舊印刷不進池，否則突變／補卡
    可能把舊版與新版同時組進一副牌，同名合計超過 3 張）。
    明確傳 rotation_only=False 可取全池（僅供測試／診斷）。
    """
    cards = _cards_of(db)
    newest_map = _rotation_newest_map(cards) if rotation_only else {}
    pool = []
    for cid, card in cards.items():
        if copy_cap(card) <= 0:
            continue
        if rotation_only:
            if not is_rotation_card(card):
                continue
            key = card.get("name_ja") or card.get("name")
            if key:
                newest = newest_map.get((key, _class_of(card)))
                if newest is not None and newest != cid:
                    continue  # 舊印刷：已有更新輪替版
        cls = _class_of(card)
        if class_id is not None and cls not in (int(class_id), 0):
            continue
        pool.append(cid)
    return sorted(pool)


def infer_class_id(deck_ids, db):
    """由牌組推斷職業：非中立卡的眾數 class_id；全中立回 0。"""
    cards = _cards_of(db)
    counts = Counter()
    for cid in deck_ids or []:
        card = cards.get(str(cid))
        if card is None:
            continue
        cls = _class_of(card)
        if cls:
            counts[cls] += 1
    return counts.most_common(1)[0][0] if counts else 0


def is_legal_deck(deck_ids, db, class_id=None):
    """合法性檢查，回傳 (ok: bool, reasons: list[str])。

    規則：恰 40 張；每張存在、可組牌（非衍生物）、同職業或
    中立；同名不超上限（一般 3、限制卡 1）。
    class_id 未給時由牌組推斷（infer_class_id）。
    """
    cards = _cards_of(db)
    ids = [str(c) for c in (deck_ids or [])]
    reasons = []
    if len(ids) != DECK_SIZE:
        reasons.append(f"張數 {len(ids)} != {DECK_SIZE}")
    if class_id is None:
        class_id = infer_class_id(ids, db)
    for cid, qty in Counter(ids).items():
        card = cards.get(cid)
        if card is None:
            reasons.append(f"未知 card_id {cid}")
            continue
        cap = copy_cap(card)
        if cap <= 0:
            reasons.append(f"{cid} 為衍生物/不可組牌卡")
        elif qty > cap:
            reasons.append(f"{cid} 共 {qty} 張超過上限 {cap}")
        cls = _class_of(card)
        if cls not in (int(class_id), 0):
            reasons.append(f"{cid} 職業 {cls} 與牌組職業 "
                           f"{class_id} 不符")
    return (not reasons), reasons


def repair_deck(deck_ids, db, class_id=None, rng: random.Random = None,
                fill_preference=None, rotation_only=True) -> list:
    """修復任意 deck_ids 為合法 40 張（交叉/突變後共用）。

    步驟：丟棄未知/衍生物/異職業卡 -> 同名截斷至上限 ->
    超過 40 張隨機（有 rng）或由尾端（無 rng，確定性）移除 ->
    不足時補齊：先用 fill_preference（交叉時傳雙親聯集）
    內尚可加的卡，再用同職業+中立全池；有 rng 時池內順序
    隨機，無 rng 時依 id 排序（確定性，同 sanitize_deck_ids）。
    卡池不足以補滿 40 張時 raise ValueError（不捏造卡片）。
    Step116：預設 rotation_only=True，丟棄與補卡皆只限
    官方輪替合法卡（fill_preference 內非輪替卡亦跳過）。
    """
    cards = _cards_of(db)
    if class_id is None:
        class_id = infer_class_id(deck_ids, db)
    class_id = int(class_id)
    counts = Counter()
    kept = []
    for cid in deck_ids or []:
        cid = str(cid)
        card = cards.get(cid)
        if card is None or copy_cap(card) <= 0:
            continue
        if rotation_only and not is_rotation_card(card):
            continue
        if _class_of(card) not in (class_id, 0):
            continue
        if counts[cid] >= copy_cap(card):
            continue
        counts[cid] += 1
        kept.append(cid)
    if len(kept) > DECK_SIZE:
        if rng is not None:
            rng.shuffle(kept)
        kept = kept[:DECK_SIZE]
        counts = Counter(kept)
    if len(kept) < DECK_SIZE:
        pool = []
        seen = set()
        for cid in list(fill_preference or []) + \
                deck_pool_ids(db, class_id,
                              rotation_only=rotation_only):
            cid = str(cid)
            if cid not in seen:
                seen.add(cid)
                pool.append(cid)
        if rng is not None:
            # fill_preference 段保留優先、段內隨機；全池段隨機
            n_pref = len({str(c) for c in (fill_preference or [])})
            head, tail = pool[:n_pref], pool[n_pref:]
            rng.shuffle(head)
            rng.shuffle(tail)
            pool = head + tail
        for cid in pool:
            card = cards.get(cid)
            if card is None or copy_cap(card) <= 0:
                continue
            if rotation_only and not is_rotation_card(card):
                continue
            if _class_of(card) not in (class_id, 0):
                continue
            while len(kept) < DECK_SIZE and \
                    counts[cid] < copy_cap(card):
                counts[cid] += 1
                kept.append(cid)
            if len(kept) >= DECK_SIZE:
                break
    if len(kept) != DECK_SIZE:
        raise ValueError(
            f"職業 {class_id} 可組牌池不足以補滿 {DECK_SIZE} 張"
            f"（僅 {len(kept)} 張），請先 crawl/build-meta 補卡池")
    return kept


# ------------------------------------------------------------------
# 遺傳算子
# ------------------------------------------------------------------

def mutate_deck(deck_ids, db, class_id=None, rng: random.Random = None,
                swaps: int = None, rotation_only=True) -> list:
    """突變：換掉 1-3 張卡（swaps 未給時隨機 1..3）。

    每換一張：隨機移除一張現有卡，隨機加入一張同職業/中立
    且未達同名上限的卡（可與被移除者同名，等同無效突變，
    由呼叫端以勝率淘汰）。結果必合法 40 張（經 repair_deck
    保底）。母體不被修改。
    Step116：預設 rotation_only=True，加入的卡只限輪替合法卡。
    """
    rng = rng or random.Random()
    if class_id is None:
        class_id = infer_class_id(deck_ids, db)
    cards = _cards_of(db)
    deck = repair_deck(deck_ids, db, class_id=class_id, rng=rng,
                       rotation_only=rotation_only)
    pool = deck_pool_ids(db, class_id, rotation_only=rotation_only)
    if swaps is None:
        swaps = rng.randint(1, 3)
    for _ in range(max(0, int(swaps))):
        counts = Counter(deck)
        addable = [cid for cid in pool
                   if counts[cid] < copy_cap(cards[cid])]
        if not addable:
            break
        deck.pop(rng.randrange(len(deck)))
        deck.append(rng.choice(addable))
    return repair_deck(deck, db, class_id=class_id, rng=rng,
                       rotation_only=rotation_only)


def crossover_decks(deck_a, deck_b, db, class_id=None,
                    rng: random.Random = None,
                    rotation_only=True) -> list:
    """交叉：逐卡隨機取雙親之一的張數，再修復合法性。

    雙親須同職業（class_id 未給時以 deck_a 推斷，deck_b 的
    異職業卡會在修復時被丟棄——呼叫端應只配對同 slug）。
    修復補卡優先用雙親聯集，保留親代基因。
    Step116：預設 rotation_only=True，雙親的非輪替卡在修復
    時丟棄、補卡只限輪替合法卡。
    """
    rng = rng or random.Random()
    if class_id is None:
        class_id = infer_class_id(deck_a, db)
    counts_a, counts_b = Counter(map(str, deck_a or [])), \
        Counter(map(str, deck_b or []))
    child = []
    for cid in sorted(set(counts_a) | set(counts_b)):
        qty = counts_a[cid] if rng.random() < 0.5 else counts_b[cid]
        child.extend([cid] * qty)
    union = sorted(set(counts_a) | set(counts_b))
    return repair_deck(child, db, class_id=class_id, rng=rng,
                       fill_preference=union,
                       rotation_only=rotation_only)


# ------------------------------------------------------------------
# 主流池載入
# ------------------------------------------------------------------

def load_meta_pool(db, archetypes_path: str = None):
    """載入主流池，回傳 (pool, warnings)。

    pool: [{name, slug, class_id, prior, deck_ids(代表表,40),
            variants: [{name, weight, deck_ids(40)}]}]
    來源 data/meta_archetypes.json（build-meta 產物，含 variants
    的 deck_ids）。代表表或變體經 repair_deck 合法化；原始
    deck_ids 不足 20 張（未 build-meta）者略過並警告，不補卡
    假裝完整構築。檔案缺失回 ([], [警告])。
    Step116：載入前先 normalize_deck_printings 換為最新輪替
    版本（同名再版舊印刷換新版，記一條警告）；修復後若仍含
    非輪替卡，該構築略過並警告（不靜默放行）。
    """
    path = archetypes_path or META_ARCHETYPES_PATH
    warnings = []
    if not os.path.exists(path):
        return [], [f"找不到 {path}，請先執行 build-meta"]
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        return [], [f"meta_archetypes 讀取失敗（{e}）"]
    if isinstance(data, dict):
        entries = [(cls, arch) for cls, lst in data.items()
                   for arch in (lst or [])]
    elif isinstance(data, list):
        entries = [(arch.get("class_id"), arch) for arch in data
                   if isinstance(arch, dict)]
    else:
        return [], ["meta_archetypes 格式不符（應為 dict/list）"]
    pool = []
    for cls, arch in entries:
        if not isinstance(arch, dict):
            continue
        try:
            class_id = int(cls) if cls is not None else \
                infer_class_id(arch.get("deck_ids"), db)
        except (TypeError, ValueError):
            class_id = infer_class_id(arch.get("deck_ids"), db)
        name = str(arch.get("name") or "?")
        slug = str(arch.get("variant_dir")
                   or slugify_archetype_name(name))
        raw = [str(c) for c in arch.get("deck_ids") or []]
        if len(raw) < 20:
            warnings.append(
                f"[{name}] deck_ids 僅 {len(raw)} 張"
                "（尚未 build-meta？），略過")
            continue
        raw, _changes = normalize_deck_printings(raw, db)
        for change in _changes:
            warnings.append(
                f"[{name}] {change['name']}（{change['old_id']}）"
                f"換為最新輪替版 {change['new_id']}")
        try:
            deck_ids = repair_deck(raw, db, class_id=class_id)
        except ValueError as e:
            warnings.append(f"[{name}] 合法化失敗：{e}")
            continue
        _bad = deck_rotation_violations(deck_ids, db)
        if _bad:
            warnings.append(
                f"[{name}] 修復後仍含 {len(_bad)} 張非輪替卡，略過")
            continue
        variants = []
        for var in arch.get("variants") or []:
            if not isinstance(var, dict):
                continue
            v_raw = [str(c) for c in var.get("deck_ids") or []]
            if len(v_raw) < 20:
                continue
            v_raw, _v_changes = normalize_deck_printings(v_raw, db)
            for change in _v_changes:
                warnings.append(
                    f"[{name}/{var.get('name') or 'variant'}] "
                    f"{change['name']}（{change['old_id']}）"
                    f"換為最新輪替版 {change['new_id']}")
            try:
                v_ids = repair_deck(v_raw, db, class_id=class_id)
            except ValueError:
                continue
            if deck_rotation_violations(v_ids, db):
                warnings.append(
                    f"[{name}/{var.get('name') or 'variant'}] "
                    "修復後仍含非輪替卡，略過該變體")
                continue
            try:
                weight = float(var.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            variants.append({
                "name": str(var.get("name") or "variant"),
                "weight": max(0.0, weight),
                "deck_ids": v_ids,
            })
        try:
            prior = float(arch.get("prior", 0) or 0)
        except (TypeError, ValueError):
            prior = 0.0
        pool.append({"name": name, "slug": slug,
                     "class_id": class_id, "prior": prior,
                     "deck_ids": deck_ids, "variants": variants})
    if not pool:
        warnings.append("主流池為空：請先 crawl + build-meta "
                        "填滿 deck_ids 後再演化")
    return pool, warnings


# ------------------------------------------------------------------
# 自我對局評估（simulator + 貪婪 / brain 策略）
# ------------------------------------------------------------------

def _evaluate_state(env, player: int, weights=None) -> float:
    """貪婪策略的一步前瞻狀態分（player 視角，純讀取）。

    血量差為主、場面攻防與守護、手牌數為輔；勝負為極大值。
    刻意簡單透明：演化比較的是牌組相對強弱，雙方同策略下
    策略偏差大致抵銷；要更強評估可傳 evaluator（brain）。
    """
    if env.done:
        if env.winner == player:
            return 1e6
        if env.winner in (0, 1):
            return -1e6
        return 0.0
    w = weights or _HEURISTIC_BASE_WEIGHTS
    opp = 1 - player
    score = w["hp"] * (env.hp[player] - env.hp[opp])
    for sign, p in ((1, player), (-1, opp)):
        board = env.boards[p]
        score += sign * (
            w["board_atk"] * sum(f.atk for f in board)
            + w["board_hp"] * sum(f.hp for f in board)
            + w["ward"] * sum(1 for f in board if getattr(f, "ward", False))
            + w["hand"] * len(env.hands[p])
            + w["deck"] * len(env.decks[p]))
    return score


def make_heuristic_greedy_policy(weights=None):
    """一步前瞻貪婪 policy：clone 後試每合法動作取最高分。

    policy(env, player) -> action，與 train_eval policy 介面
    相同。結束回合（158）只在無更好動作時選（其前瞻分以
    對手回合開始狀態計，天然較低）。同分取動作編號小者，
    確定性（種子可重現的前提之一）。
    """
    def policy(env, player):
        mask = env.get_legal_mask()
        # 攻完才進化遮罩（與模型 masking 同口徑）：老師
        # 原只計身材不計 EP/SEP，攻完超進化恆正分，
        # 蒸餾把浪費順序教給模型。
        try:
            from shared_model import mask_wasteful_evolutions
            mask = mask_wasteful_evolutions(env, player, mask)
        except Exception:
            pass
        legal = [i for i in range(len(mask)) if mask[i] > 0]
        if not legal:
            return END_TURN_ACTION
        # 線ME255 打臉教師：有合法打臉永不結束回合，
        # 且打臉額外加分（免費傷害優先於邊際交換/鋪場）。
        _face = [a for a in legal
                 if 127 <= a <= 156 and (a - 127) % 6 == 0]
        if _face:
            legal = [a for a in legal if a != END_TURN_ACTION]
        best_action, best_score = END_TURN_ACTION, None
        for action in legal:
            child = env.clone()
            if not child.step(action):
                continue
            score = _evaluate_state(child, player, weights)
            if action in _face:
                _idx = (action - 127) // 6
                _atk = (env.boards[player][_idx].atk
                        if _idx < len(env.boards[player]) else 0)
                score += (weights or _HEURISTIC_BASE_WEIGHTS)[
                    "face_bonus"] * max(0, _atk)
            if 117 <= action <= 126:
                # EP/SEP 資源價格：純身材進化（+2/+2 分
                # 1.8、+3/+3 分 2.7）不值進化點；有效果、
                # 給突進攻擊、守護防守者不扣（價值在別處）。
                _idx = action - (122 if action >= 122 else 117)
                _f = (env.boards[player][_idx]
                      if _idx < len(env.boards[player]) else None)
                _useful = bool(_f is not None and (
                    getattr(_f, "ward", False)
                    or (int(getattr(_f, "attacks_used", 0) or 0)
                        < int(getattr(_f, "attack_count", 1) or 1)
                        and not getattr(_f, "can_attack", False))))
                if not _useful and _f is not None:
                    try:
                        from shared_model import _evolution_has_effect
                        _useful = _evolution_has_effect(
                            env, player, _f, action >= 122)
                    except Exception:
                        _useful = True
                if not _useful:
                    score -= 3.2 if action >= 122 else 2.2
                # 進化收益（Nai 攻擊完才超進化）：一步前瞻
                # 只看到身材變大會教浪費進化；以 lethal
                # 收益評估扣浪費、獎打臉收益，教師先學會
                # 攻擊前進化。
                try:
                    from lethal import evolution_assessment
                    _evo = evolution_assessment(
                        env, action, side=player)
                except Exception:
                    _evo = None
                if _evo:
                    score += (0.35 * _evo["face_gain"]
                              + 0.10 * _evo["effect_value"])
                    if _evo["wasteful"]:
                        score -= 3.0
            if action == END_TURN_ACTION:
                score -= 0.01  # 同分時偏好有動作而非空過
            if best_score is None or score > best_score:
                best_action, best_score = action, score
        return best_action
    return policy


def make_perturbed_heuristic_policy(
        sd=PERTURBED_HEURISTIC_SD,
        seed=PERTURBED_HEURISTIC_SEED):
    """擾動考官 policy（僅老師退場臂評估軸）。"""
    return make_heuristic_greedy_policy(
        perturbed_heuristic_weights(sd=sd, seed=seed))


def _resolve_policy(db, policy=None, evaluator=None):
    """policy 優先；其次 evaluator（brain）走 train_eval 貪婪；
    皆無用內建一步前瞻貪婪。"""
    if policy is not None:
        return policy
    if evaluator is not None:
        from train_eval import make_greedy_policy
        return make_greedy_policy(evaluator, db)
    return make_heuristic_greedy_policy()


def _play_one_game(deck_ids_a, deck_ids_b, cards, policy,
                   a_is_first: bool, seed: int,
                   max_steps: int = MAX_EVAL_STEPS) -> int:
    """打一局，回傳 1=A 勝 / 0=和 / -1=A 敗。

    SVHeadlessEnv 以全域 random 洗牌：播種後建構再還原全域
    狀態（同 train_eval.evaluate_policies），env 內隨機效果
    以 seed 固定，整局可重現。
    """
    from module_2_simulator import SVHeadlessEnv
    deck_a = [cards[cid] for cid in deck_ids_a]
    deck_b = [cards[cid] for cid in deck_ids_b]
    first, second = (deck_a, deck_b) if a_is_first else (deck_b, deck_a)
    state = random.getstate()
    random.seed(seed)
    try:
        env = SVHeadlessEnv(list(first), list(second), seed=seed)
    finally:
        random.setstate(state)
    a_player = 0 if a_is_first else 1
    steps = 0
    while not env.done and steps < max_steps:
        action = int(policy(env, env.active))
        if not env.step(action):
            env.step(END_TURN_ACTION)  # 非法動作強制結束回合
        steps += 1
    if not env.done or env.winner not in (0, 1):
        return 0
    return 1 if env.winner == a_player else -1


def _opponent_deck_ids(arch: dict, rng: random.Random) -> list:
    """對手構築：代表表（權重 1）與各變體依 weight 抽樣。"""
    options = [(1.0, arch["deck_ids"])]
    options += [(v["weight"], v["deck_ids"])
                for v in arch.get("variants") or []
                if v.get("weight", 0) > 0]
    total = sum(w for w, _ in options)
    pick = rng.random() * total
    for weight, ids in options:
        pick -= weight
        if pick <= 0:
            return ids
    return options[-1][1]


def evaluate_deck_vs_meta(deck_ids, db, games: int = 52,
                          meta_pool: list = None, seed: int = None,
                          policy=None, evaluator=None,
                          archetypes_path: str = None,
                          class_id: int = None) -> dict:
    """評估一副牌對主流池的綜合勝率（供 UI 顯示）。

    games 為總局數：輪替分配各 archetype（每套 floor/ceil 局），
    先後手逐局交替，對手構築在代表表/變體間依 weight 抽樣，
    雙方同 policy（預設一步前瞻貪婪；傳 evaluator 用 brain
    貪婪，傳 policy 自訂）。seed 固定時結果可重現。
    待評牌組先 repair_deck 合法化（回傳含 repaired 旗標，
    不靜默改牌假裝原樣評估）；class_id 未給時由牌組推斷，
    UI 已知職業時應明示（殘缺牌組推斷可能失真）。

    回傳 {winrate, games, wins, losses, draws, class_id,
          repaired, per_archetype: {slug: {name, winrate,
          games, wins, losses, draws}}, warnings}
    主流池為空時 winrate=None、games=0（不捏造勝率）。
    """
    cards = _cards_of(db)
    warnings = []
    if meta_pool is None:
        meta_pool, warnings = load_meta_pool(db, archetypes_path)
    if class_id is None:
        class_id = infer_class_id(deck_ids, db)
    legal, _ = is_legal_deck(deck_ids, db, class_id=class_id)
    repaired_ids = repair_deck(deck_ids, db, class_id=class_id)
    result = {"winrate": None, "games": 0, "wins": 0, "losses": 0,
              "draws": 0, "class_id": class_id,
              "repaired": not legal, "per_archetype": {},
              "warnings": warnings}
    games = int(games)
    if not meta_pool or games <= 0:
        if not meta_pool:
            warnings.append("主流池為空，無法評估")
        return result
    pol = _resolve_policy(db, policy=policy, evaluator=evaluator)
    rng = random.Random(seed)
    per = {arch["slug"]: {"name": arch["name"], "games": 0,
                          "wins": 0, "losses": 0, "draws": 0,
                          "winrate": None}
           for arch in meta_pool}
    for g in range(games):
        arch = meta_pool[g % len(meta_pool)]
        opp_ids = _opponent_deck_ids(arch, rng)
        outcome = _play_one_game(
            repaired_ids, opp_ids, cards, pol,
            a_is_first=(g % 2 == 0), seed=rng.randrange(2 ** 31))
        entry = per[arch["slug"]]
        entry["games"] += 1
        result["games"] += 1
        key = "wins" if outcome > 0 else \
            "losses" if outcome < 0 else "draws"
        entry[key] += 1
        result[key] += 1
    for entry in per.values():
        if entry["games"]:
            entry["winrate"] = round(
                (entry["wins"] + 0.5 * entry["draws"])
                / entry["games"], 4)
    result["per_archetype"] = per
    result["winrate"] = round(
        (result["wins"] + 0.5 * result["draws"]) / result["games"], 4)
    return result


# ------------------------------------------------------------------
# evolved 變體寫檔
# ------------------------------------------------------------------

def evolved_weight(winrate) -> float:
    """勝率 -> variant weight：夾在 [0.1, 1.0]，不壓過人工變體。"""
    try:
        wr = float(winrate)
    except (TypeError, ValueError):
        return 0.1
    return round(min(1.0, max(0.1, wr)), 3)


def _deck_fingerprint(deck_ids) -> str:
    key = ",".join(sorted(map(str, deck_ids)))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]


def format_evolved_deck_text(deck_ids, db, *, archetype_name: str,
                             generation: int, winrate,
                             eval_games: int, date_str: str = None,
                             parent_names=None,
                             mother_deck_name: str = None,
                             base_winrate=None) -> str:
    """evolved 牌表文字（檔頭相容 parse_variant_deck_text）。

    卡名優先 name_ja（與既有 variant 牌表一致，build-meta 可
    對應 card_id），缺漏退 name，再缺漏用 card_id 本身
    （parse_deck_text 支援 card_id 行，不捏造卡名）。
    Step 77：每行尾註 card_id，build-meta 優先以 id 對應，
    不受卡名語言影響（卡池缺 name_ja 時退中文名，舊版
    build-meta 只索引日文名，evolved 變體只對應 30/40
    致 setup_all 中斷）。
    排序：費用 -> 卡名，方便人工檢視 diff。
    """
    cards = _cards_of(db)
    date_str = date_str or time.strftime("%Y-%m-%d")
    weight = evolved_weight(winrate)
    wr_text = f"{float(winrate):.4f}" if winrate is not None else "n/a"
    lines = [
        f"# variant_name: evolved g{generation} {date_str}",
        f"# weight: {weight}",
        "# 來源: evolution 自我演進（演化產物，非人工牌表，"
        "未經實戰驗證）",
        "# evolved: true",
        f"# generation: {int(generation)}",
        f"# winrate: {wr_text}（貪婪策略自我對局 vs 主流池，"
        f"{int(eval_games)} 局，相對指標非實戰勝率）",
        f"# 日期: {date_str}",
    ]
    if mother_deck_name:
        # Step 49B：匯入牌組變體明示母體牌組名稱，不冒充主流表
        lines.append(f"# 母體牌組: {mother_deck_name}"
                     "（匯入牌組，本檔為其演化變體）")
        if base_winrate is not None:
            lines.append(
                f"# 原牌組勝率: {float(base_winrate):.4f}"
                "（同評估條件，貪婪自我對局相對指標）")
    if parent_names:
        lines.append("# 母體: " + "、".join(map(str, parent_names)))
    lines += ["", f"牌組名稱: {archetype_name} evolved "
              f"g{generation}", ""]
    counts = Counter(map(str, deck_ids))

    def sort_key(cid):
        card = cards.get(cid) or {}
        name = card.get("name_ja") or card.get("name") or cid
        try:
            cost = int(card.get("cost", 0) or 0)
        except (TypeError, ValueError):
            cost = 0
        return (cost, str(name))

    for cid in sorted(counts, key=sort_key):
        card = cards.get(cid) or {}
        name = card.get("name_ja") or card.get("name") or cid
        lines.append(f"{name} x{counts[cid]}  # card_id: {cid}")
    return "\n".join(lines) + "\n"


def default_variants_dir() -> str:
    return resource_path("meta_decks", "variants")


def save_evolved_variant(deck_ids, db, *, slug: str,
                         archetype_name: str, generation: int,
                         winrate, eval_games: int,
                         variants_dir: str = None,
                         date_str: str = None,
                         parent_names=None,
                         mother_deck_name: str = None,
                         base_winrate=None) -> str:
    """寫入 variants/<slug>/evolved_*.txt，回傳路徑。

    不覆蓋既有檔案：檔名 evolved_g<世代>_<日期>_<內容雜湊>.txt，
    碰撞（同日同世代同內容重跑）加 _2、_3…序號；以 "x" 模式
    開檔確保不覆寫。寫入前驗證合法 40 張，非法 raise。
    Step62：寫入後同 slug evolved_*.txt 只保留最新
    EVOLVED_VARIANT_KEEP 份（刪最舊演進產物，人工變體
    與剛寫入者不刪），整夜演進不無限累積歷史牌表。
    """
    ok, reasons = is_legal_deck(deck_ids, db)
    if not ok:
        raise ValueError("evolved 構築非法，不寫檔：" + "；".join(reasons))
    date_str = date_str or time.strftime("%Y-%m-%d")
    base_dir = variants_dir or default_variants_dir()
    slug_dir = os.path.join(base_dir, str(slug))
    os.makedirs(slug_dir, exist_ok=True)
    stem = (f"evolved_g{int(generation)}_{date_str}_"
            f"{_deck_fingerprint(deck_ids)}")
    text = format_evolved_deck_text(
        deck_ids, db, archetype_name=archetype_name,
        generation=generation, winrate=winrate,
        eval_games=eval_games, date_str=date_str,
        parent_names=parent_names,
        mother_deck_name=mother_deck_name,
        base_winrate=base_winrate)
    path = os.path.join(slug_dir, stem + ".txt")
    suffix = 2
    while True:
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(text)
            break
        except FileExistsError:
            path = os.path.join(slug_dir, f"{stem}_{suffix}.txt")
            suffix += 1
    # Step62 輪替清理：同 slug 舊演進變體超過上限刪最舊
    # （剛寫入者保護不刪；人工變體檔名非 evolved_* 不受影響）
    try:
        from io_utils import prune_pattern
        prune_pattern(slug_dir, "evolved_*.txt",
                      EVOLVED_VARIANT_KEEP, protect=path)
    except Exception:
        pass
    return path


# ------------------------------------------------------------------
# 演化主迴圈
# ------------------------------------------------------------------

def _individual(deck_ids, arch, generation, origin, parents=None):
    return {"deck_ids": list(deck_ids), "slug": arch["slug"],
            "archetype_name": arch["name"],
            "class_id": arch["class_id"],
            "generation": generation, "origin": origin,
            "parents": list(parents or []),
            "winrate": None, "eval": None}


def _seed_population(meta_pool, population: int, db,
                     rng: random.Random) -> list:
    """母體：各 archetype 代表表 + 變體輪替入選，不足以突變補。"""
    seeds = []
    for arch in meta_pool:
        seeds.append(_individual(arch["deck_ids"], arch, 0, "代表表"))
        for var in arch.get("variants") or []:
            seeds.append(_individual(
                var["deck_ids"], arch, 0,
                f"變體:{var['name']}"))
    rng.shuffle(seeds)
    # 先確保每套 archetype 至少一份代表表入選，再補其餘
    chosen, seen_slugs = [], set()
    for ind in sorted(seeds, key=lambda i: i["origin"] != "代表表"):
        if ind["slug"] not in seen_slugs and len(chosen) < population:
            chosen.append(ind)
            seen_slugs.add(ind["slug"])
    for ind in seeds:
        if len(chosen) >= population:
            break
        if ind not in chosen:
            chosen.append(ind)
    while len(chosen) < population and seeds:
        parent = rng.choice(seeds)
        arch = next(a for a in meta_pool if a["slug"] == parent["slug"])
        chosen.append(_individual(
            mutate_deck(parent["deck_ids"], db,
                        class_id=parent["class_id"], rng=rng),
            arch, 0, "母體突變", parents=[parent["origin"]]))
    return chosen[:population]


def _tournament(population: list, rng: random.Random, size: int = 3):
    contenders = [rng.choice(population)
                  for _ in range(min(size, len(population)))]
    return max(contenders,
               key=lambda i: i["winrate"] if i["winrate"] is not None
               else -1.0)


def run_evolution(generations: int = 5, population: int = 16,
                  games_per_eval: int = 26, log_callback=None,
                  db=None, seed: int = None, meta_pool: list = None,
                  archetypes_path: str = None,
                  variants_dir: str = None, save: bool = True,
                  min_winrate_to_save: float = 0.5,
                  elite_ratio: float = 0.25,
                  crossover_rate: float = 0.5,
                  policy=None, evaluator=None,
                  should_stop=None) -> dict:
    """自我演進主迴圈（供 UI 背景呼叫）。

    - generations: 世代數（>=1）；population: 每代個體數；
      games_per_eval: 每個體評估總局數（分配至各 archetype）。
    - log_callback(str): 進度逐行回報（可為 None）。
    - db 未給時載入 CardDatabase（延遲 import）；meta_pool
      未給時 load_meta_pool。seed 固定時整體可重現（評估
      快取以構築內容為鍵，同構築不重打）。
    - 每代：評估未評估個體 -> 菁英保留 -> 同 slug 錦標賽
      選親、交叉（crossover_rate）或突變產生子代補滿。
      交叉只配對同 slug（同職業），無同 slug 配偶時退突變。
    - 結束後（save=True）每 slug 取最佳個體，勝率 >=
      min_winrate_to_save 且與代表表/既有變體不完全相同時
      寫 evolved_*.txt（不覆蓋）。should_stop() 回 True 時
      於世代邊界提前結束（UI 取消鈕），已評估結果照常回報。

    回傳 {ok, generations_run, population, games_per_eval,
          best: {slug: {archetype_name, winrate, generation,
          origin, deck_ids, saved_path|None, note}},
          history: [{generation, best_winrate, mean_winrate}],
          warnings, error|None}
    主流池為空回 ok=False 與 error，不假裝演化成功。
    """
    def log(message):
        if log_callback is not None:
            log_callback(str(message))

    generations = max(1, int(generations))
    population = max(2, int(population))
    games_per_eval = max(1, int(games_per_eval))
    if db is None:
        from module_1_database import CardDatabase
        db = CardDatabase()
    warnings = []
    if meta_pool is None:
        meta_pool, warnings = load_meta_pool(db, archetypes_path)
    for warning in warnings:
        log(f"[evolution] 警告：{warning}")
    summary = {"ok": False, "generations_run": 0,
               "population": population,
               "games_per_eval": games_per_eval,
               "best": {}, "history": [], "warnings": warnings,
               "error": None}
    if not meta_pool:
        summary["error"] = "主流池為空（請先 crawl + build-meta）"
        log(f"[evolution] {summary['error']}")
        return summary

    rng = random.Random(seed)
    pol = _resolve_policy(db, policy=policy, evaluator=evaluator)
    arch_by_slug = {a["slug"]: a for a in meta_pool}
    eval_cache = {}

    def evaluate(ind):
        key = _deck_fingerprint(ind["deck_ids"]) + ":" + \
            ",".join(sorted(ind["deck_ids"]))
        if key not in eval_cache:
            eval_cache[key] = evaluate_deck_vs_meta(
                ind["deck_ids"], db, games=games_per_eval,
                meta_pool=meta_pool, seed=rng.randrange(2 ** 31),
                policy=pol)
        ind["eval"] = eval_cache[key]
        ind["winrate"] = ind["eval"]["winrate"]

    current = _seed_population(meta_pool, population, db, rng)
    log(f"[evolution] 母體 {len(current)} 副"
        f"（{len(meta_pool)} 套 archetype），"
        f"每個體評估 {games_per_eval} 局，共 {generations} 代")
    best_by_slug = {}
    for generation in range(generations):
        for ind in current:
            if ind["winrate"] is None:
                evaluate(ind)
        ranked = sorted(
            current,
            key=lambda i: i["winrate"] if i["winrate"] is not None
            else -1.0, reverse=True)
        winrates = [i["winrate"] for i in ranked
                    if i["winrate"] is not None]
        summary["history"].append({
            "generation": generation,
            "best_winrate": winrates[0] if winrates else None,
            "mean_winrate": round(sum(winrates) / len(winrates), 4)
            if winrates else None})
        summary["generations_run"] = generation + 1
        for ind in ranked:
            prev = best_by_slug.get(ind["slug"])
            if prev is None or (ind["winrate"] or -1) > \
                    (prev["winrate"] or -1):
                best_by_slug[ind["slug"]] = ind
        top = ranked[0]
        log(f"[evolution] 第 {generation} 代：最佳 "
            f"{top['archetype_name']} 勝率 "
            f"{(top['winrate'] or 0) * 100:.1f}%"
            f"（{games_per_eval} 局），平均 "
            f"{(summary['history'][-1]['mean_winrate'] or 0) * 100:.1f}%")
        if generation == generations - 1:
            break
        if should_stop is not None and should_stop():
            log("[evolution] 收到停止訊號，於世代邊界結束")
            break
        elite_n = max(1, int(round(population * elite_ratio)))
        next_gen = list(ranked[:elite_n])
        while len(next_gen) < population:
            parent = _tournament(ranked, rng)
            arch = arch_by_slug[parent["slug"]]
            mates = [i for i in ranked
                     if i["slug"] == parent["slug"] and i is not parent]
            if mates and rng.random() < crossover_rate:
                mate = _tournament(mates, rng)
                child_ids = crossover_decks(
                    parent["deck_ids"], mate["deck_ids"], db,
                    class_id=parent["class_id"], rng=rng)
                # 交叉後輕突變維持多樣性
                if rng.random() < 0.5:
                    child_ids = mutate_deck(
                        child_ids, db, class_id=parent["class_id"],
                        rng=rng, swaps=1)
                origin = "交叉"
                parents = [parent["origin"], mate["origin"]]
            else:
                child_ids = mutate_deck(
                    parent["deck_ids"], db,
                    class_id=parent["class_id"], rng=rng)
                origin = "突變"
                parents = [parent["origin"]]
            next_gen.append(_individual(
                child_ids, arch, generation + 1, origin,
                parents=parents))
        current = next_gen

    # 保留高勝率變體寫檔（每 slug 最佳一份）
    existing = {}
    for arch in meta_pool:
        fps = {_deck_fingerprint(arch["deck_ids"])}
        fps |= {_deck_fingerprint(v["deck_ids"])
                for v in arch.get("variants") or []}
        existing[arch["slug"]] = fps
    for slug, ind in sorted(best_by_slug.items()):
        entry = {"archetype_name": ind["archetype_name"],
                 "winrate": ind["winrate"],
                 "generation": ind["generation"],
                 "origin": ind["origin"],
                 "deck_ids": list(ind["deck_ids"]),
                 "saved_path": None, "note": ""}
        if not save:
            entry["note"] = "save=False，未寫檔"
        elif ind["winrate"] is None or \
                ind["winrate"] < min_winrate_to_save:
            entry["note"] = (f"勝率 {ind['winrate']} 低於保存門檻 "
                             f"{min_winrate_to_save}，未寫檔")
        elif _deck_fingerprint(ind["deck_ids"]) in existing[slug]:
            entry["note"] = "與代表表/既有變體相同，未寫檔"
        else:
            entry["saved_path"] = save_evolved_variant(
                ind["deck_ids"], db, slug=slug,
                archetype_name=ind["archetype_name"],
                generation=ind["generation"],
                winrate=ind["winrate"],
                eval_games=games_per_eval,
                variants_dir=variants_dir,
                parent_names=ind["parents"] or [ind["origin"]])
            log(f"[evolution] 已保存 {entry['saved_path']}"
                f"（勝率 {ind['winrate'] * 100:.1f}%）")
        summary["best"][slug] = entry
    summary["ok"] = True
    log("[evolution] 完成")
    return summary


# ------------------------------------------------------------------
# Step 49B：以匯入牌組為母體的變體自然演進
# ------------------------------------------------------------------

USER_EVOLVED_SLUG = "user_evolved"

EVOLUTION_HONEST_NOTE = (
    "勝率為貪婪策略自我對局 vs 主流池的相對指標"
    "（雙方同策略、同一組評估種子配對比較），非實戰勝率；"
    "局數少時噪音大，變體僅供參考、未經實戰驗證。")


def deck_diff_count(deck_a, deck_b) -> int:
    """兩副牌差異張數：換掉幾張卡（多重集差的正部總和）。

    例：換 1 張卡（移除 A 加入 B）差異 = 1；同卡張數增減
    亦逐張計。兩副皆 40 張時與負部總和相等。
    """
    counts_a = Counter(map(str, deck_a or []))
    counts_b = Counter(map(str, deck_b or []))
    return sum((counts_b - counts_a).values())


def deck_similarity(deck_a, deck_b) -> float:
    """兩副牌相似度：共同張數 / 40（0..1，完全相同 = 1）。"""
    counts_a = Counter(map(str, deck_a or []))
    counts_b = Counter(map(str, deck_b or []))
    overlap = sum((counts_a & counts_b).values())
    return overlap / DECK_SIZE


def deck_diff_detail(base_ids, variant_ids, db=None) -> dict:
    """變體相對原牌組的增減明細（供 UI 顯示換了哪些卡）。

    Step58：每條含費用、原張數->變體張數，卡名中文優先
    （name/card_name/name_ja），依費用->卡名排序。
    回傳 {added, removed, diff_count, cost_curve_before,
    cost_curve_after}；db 未給或查無時 name 為 card_id
    本身、cost 為 None，不捏造。
    """
    cards = _cards_of(db) if db is not None else {}
    base = Counter(map(str, base_ids or []))
    variant = Counter(map(str, variant_ids or []))

    def entries(diff):
        out = []
        for cid in diff:
            card = cards.get(cid) or {}
            cost = card.get("cost")
            out.append({
                "card_id": cid, "count": diff[cid],
                "base_count": base.get(cid, 0),
                "variant_count": variant.get(cid, 0),
                "cost": cost,
                "name": card.get("name") or card.get("card_name")
                or card.get("name_ja") or cid})
        out.sort(key=lambda e: (
            e["cost"] if isinstance(e["cost"], (int, float)) else 99,
            str(e["name"])))
        return out

    def curve(counter):
        buckets = {}
        for cid, n in counter.items():
            cost = (cards.get(cid) or {}).get("cost")
            if isinstance(cost, (int, float)):
                key = int(min(cost, 10))
                buckets[key] = buckets.get(key, 0) + n
        return buckets

    added = entries(variant - base)
    return {"added": added,
            "removed": entries(base - variant),
            "diff_count": sum(e["count"] for e in added),
            "cost_curve_before": curve(base),
            "cost_curve_after": curve(variant)}


EVOLUTION_EXPLAIN = (
    "變體演進是什麼：以你的牌組為母體，電腦自動嘗試"
    "「換掉 1-3 張牌」的不同組合（突變），也可能與同"
    "職業主流構築混血（交叉），每種組合都跟主流牌組"
    "模擬對打評分，留高分者再下一代繼續換牌，幾代後"
    "得到勝率較高的新構築。下方列出最佳變體實際換了"
    "哪些牌，你可以自行決定要不要照著改。")


def format_deck_diff(diff, base_name="原牌組") -> str:
    """變體換牌明細顯示（純函式，Step58）。

    diff 為 deck_diff_detail 回傳。明示移除/加入逐卡、
    張數變化（原 x -> 變體 y）與費用曲線變化。
    """
    diff = diff or {}
    added = diff.get("added") or []
    removed = diff.get("removed") or []
    if not added and not removed:
        return f"與{base_name}完全相同，沒有換牌。"
    total = diff.get("diff_count")
    if total is None:
        total = sum(e.get("count", 0) for e in added)
    lines = [f"換牌明細（共換 {total} 張）："]

    def fmt(entry, sign):
        cost = entry.get("cost")
        cost_text = f"{int(cost)}費 " if isinstance(
            cost, (int, float)) else ""
        return (f"  {sign} {cost_text}{entry.get('name')} "
                f"×{entry.get('count')}"
                f"（{base_name} {entry.get('base_count', 0)} 張"
                f" -> 變體 {entry.get('variant_count', 0)} 張）")

    if removed:
        lines.append("移除：")
        lines += [fmt(e, "-") for e in removed]
    if added:
        lines.append("加入：")
        lines += [fmt(e, "+") for e in added]
    before = diff.get("cost_curve_before") or {}
    after = diff.get("cost_curve_after") or {}
    if before or after:
        def curve_text(curve):
            return " ".join(
                f"{c}費:{curve.get(c, curve.get(str(c), 0))}"
                for c in range(0, 11)
                if curve.get(c, curve.get(str(c), 0)))
        lines.append(f"費用曲線：{base_name} [{curve_text(before)}]"
                     f" -> 變體 [{curve_text(after)}]")
    return "\n".join(lines)


def infer_deck_slug(deck_ids, db, meta_pool: list,
                    min_similarity: float = 0.5,
                    class_id: int = None) -> dict:
    """推斷匯入牌組屬於哪個主流 archetype（slug）。

    規則（不亂歸類）：先以 infer_class_id 定職業，只比對
    同職業 archetype 的代表表與各變體，取最高相似度
    （共同張數/40）；最高相似度 < min_similarity、最高分
    並列多個 slug、職業推斷為 0（全中立/未知卡）或主流池
    無同職業構築時，slug=None 並在 reason 明示原因。
    回傳 {slug, archetype_name, class_id, similarity,
          matched_name, reason}。
    """
    if class_id is None:
        class_id = infer_class_id(deck_ids, db)
    class_id = int(class_id)
    result = {"slug": None, "archetype_name": None,
              "class_id": class_id, "similarity": None,
              "matched_name": None, "reason": ""}
    if not meta_pool:
        result["reason"] = "主流池為空（尚未 build-meta），無法推斷 slug"
        return result
    if class_id == 0:
        result["reason"] = ("牌組職業推斷為 0（全中立或未知卡），"
                            "無法歸入任何主流 archetype")
        return result
    scored = []  # (similarity, arch, matched_name)
    for arch in meta_pool:
        try:
            arch_class = int(arch.get("class_id"))
        except (TypeError, ValueError):
            arch_class = infer_class_id(arch.get("deck_ids"), db)
        if arch_class != class_id:
            continue
        best_sim, best_name = -1.0, None
        candidates = [("代表表", arch.get("deck_ids"))]
        candidates += [(f"變體:{v.get('name')}", v.get("deck_ids"))
                       for v in arch.get("variants") or []]
        for label, ids in candidates:
            if not ids:
                continue
            sim = deck_similarity(deck_ids, ids)
            if sim > best_sim:
                best_sim, best_name = sim, label
        if best_name is not None:
            scored.append((best_sim, arch, best_name))
    if not scored:
        result["reason"] = (f"主流池無職業 {class_id} 的構築，"
                            "無法推斷 slug")
        return result
    scored.sort(key=lambda item: item[0], reverse=True)
    best_sim, best_arch, best_name = scored[0]
    result["similarity"] = round(best_sim, 4)
    result["matched_name"] = best_name
    if best_sim < float(min_similarity):
        result["reason"] = (
            f"與最接近的主流構築「{best_arch['name']}」相似度僅 "
            f"{best_sim:.2f}（< {float(min_similarity):.2f}），"
            "視為非主流構築，不歸類")
        return result
    tied = [arch for sim, arch, _ in scored
            if abs(sim - best_sim) < 1e-9]
    if len(tied) > 1:
        result["reason"] = (
            "與多個主流構築相似度並列（"
            + "、".join(str(a["name"]) for a in tied)
            + "），無法判定歸屬，不歸類")
        return result
    result["slug"] = best_arch["slug"]
    result["archetype_name"] = best_arch["name"]
    result["reason"] = (f"職業 {class_id} 且與「{best_arch['name']}」"
                        f"{best_name} 相似度 {best_sim:.2f}")
    return result


def _seed_population_from_deck(base_ids, arch, population: int, db,
                               rng: random.Random) -> list:
    """匯入牌組種子母體：原牌組本身 + 其 1-3 張突變體。

    第一個個體必為原牌組（origin=匯入原牌組，is_original），
    其餘為突變體（盡量與原牌組及彼此不同，卡池太小時
    允許重複，由評估快取吸收）。arch 為個體標籤用 dict
    {slug, name, class_id}（slug 可為 user_evolved）。
    """
    original = _individual(base_ids, arch, 0, "匯入原牌組")
    original["is_original"] = True
    chosen = [original]
    seen = {_deck_fingerprint(base_ids)}
    while len(chosen) < population:
        child_ids = None
        for _ in range(12):
            child_ids = mutate_deck(
                base_ids, db, class_id=arch["class_id"], rng=rng,
                swaps=rng.randint(1, 3))
            if _deck_fingerprint(child_ids) not in seen:
                break
        seen.add(_deck_fingerprint(child_ids))
        ind = _individual(child_ids, arch, 0, "原牌組突變",
                          parents=["匯入原牌組"])
        ind["is_original"] = False
        chosen.append(ind)
    return chosen


def run_evolution_from_deck(deck_ids, deck_name: str = None,
                            generations: int = 5,
                            population: int = 16,
                            games_per_eval: int = 26,
                            log_callback=None, should_stop=None,
                            seed: int = None, db=None,
                            save: bool = True,
                            meta_pool: list = None,
                            archetypes_path: str = None,
                            variants_dir: str = None,
                            class_id: int = None,
                            elite_ratio: float = 0.25,
                            crossover_rate: float = 0.5,
                            min_slug_similarity: float = 0.5,
                            policy=None, evaluator=None,
                            date_str: str = None) -> dict:
    """以匯入牌組為母體，自然演進出其變體（供 UI 背景呼叫）。

    流程：匯入牌組合法化（非法先 repair 並警告，不靜默改牌）
    -> 推斷 slug（職業 + 對主流相似度）-> 種子母體（原牌組
    納入菁英、每代保留 + 1-3 張突變體）-> 每代以
    evaluate_deck_vs_meta 對主流池評估（所有個體共用同一組
    評估種子配對比較，seed 固定時整體可重現）-> 菁英保留 +
    錦標賽選親，交叉第二親本用同 slug 主流代表表/變體或
    母體內個體（slug 推斷不出時只用母體內突變體，不借
    其他 archetype 基因），其餘突變 1-3 張。

    保留規則：最佳變體須與原牌組及既有主流代表表/變體皆
    不同；勝率 >= 原牌組勝率或 >= 0.5 時視為保留變體，
    save=True 時寫檔——slug 推斷得出存
    variants/<slug>/evolved_*.txt，推斷不出明示警告並存
    variants/user_evolved/（build-meta 會忽略未知 slug，
    不會誤歸主流），永不覆蓋既有檔案（save_evolved_variant
    檔名含日期+內容雜湊、碰撞加序號）。檔頭明示母體牌組
    名稱、世代、勝率、局數與演化產物標示。

    should_stop() 回 True 時在評估/世代邊界提前結束（原牌組
    必先評估完），已評估結果照常回報、stopped=True。

    回傳 {ok, error, deck_name, class_id, slug,
          archetype_name, slug_similarity, slug_reason,
          original: {deck_ids, winrate, games, repaired},
          original_winrate, best_variant: {deck_ids, winrate,
          games, generation, origin, diff_count,
          diff: {added, removed}, kept, saved_path, note}
          或 None, saved_path, history: [{generation,
          best_winrate, mean_winrate, original_winrate,
          best_variant_winrate, evaluated}],
          generations_run, population, games_per_eval,
          stopped, warnings, note}
    主流池為空（未 build-meta）或牌組無法合法化時 ok=False
    明示 error，不假裝演化成功。勝率為貪婪自我對局相對
    指標，非實戰勝率（見 note）。
    """
    def log(message):
        if log_callback is not None:
            log_callback(str(message))

    deck_name = str(deck_name or "匯入牌組")
    generations = max(1, int(generations))
    population = max(2, int(population))
    games_per_eval = max(1, int(games_per_eval))
    warnings = []
    summary = {
        "ok": False, "error": None, "deck_name": deck_name,
        "class_id": class_id, "slug": None, "archetype_name": None,
        "slug_similarity": None, "slug_reason": "",
        "original": {"deck_ids": [], "winrate": None, "games": 0,
                     "repaired": False},
        "original_winrate": None, "best_variant": None,
        "saved_path": None, "history": [], "generations_run": 0,
        "population": population, "games_per_eval": games_per_eval,
        "stopped": False, "warnings": warnings,
        "note": EVOLUTION_HONEST_NOTE,
    }
    raw_ids = [str(c) for c in (deck_ids or [])]
    if not raw_ids:
        summary["error"] = "匯入牌組為空，無法演進"
        log(f"[evolution-from-deck] {summary['error']}")
        return summary
    if db is None:
        try:
            from module_1_database import CardDatabase
            db = CardDatabase()
        except Exception as e:  # 卡池載入失敗明示，不假裝
            summary["error"] = f"卡池載入失敗（{e}），無法演進"
            log(f"[evolution-from-deck] {summary['error']}")
            return summary
    if class_id is None:
        class_id = infer_class_id(raw_ids, db)
    class_id = int(class_id)
    summary["class_id"] = class_id
    legal, reasons = is_legal_deck(raw_ids, db, class_id=class_id)
    try:
        base_ids = repair_deck(raw_ids, db, class_id=class_id)
    except ValueError as e:
        summary["error"] = f"匯入牌組無法合法化：{e}"
        log(f"[evolution-from-deck] {summary['error']}")
        return summary
    summary["original"]["deck_ids"] = list(base_ids)
    summary["original"]["repaired"] = not legal
    if not legal:
        warnings.append(
            "匯入牌組非法（" + "；".join(reasons)
            + "），已 repair 為合法 40 張後演進，"
            "原牌組勝率指 repair 後構築")
        log(f"[evolution-from-deck] 警告：{warnings[-1]}")

    if meta_pool is None:
        meta_pool, pool_warnings = load_meta_pool(db, archetypes_path)
        warnings.extend(pool_warnings)
    for warning in warnings:
        if "repair" not in warning:
            log(f"[evolution-from-deck] 警告：{warning}")
    if not meta_pool:
        summary["error"] = ("主流池為空（請先 crawl + build-meta "
                            "填滿 deck_ids），無法評估與演進")
        summary["slug_reason"] = "主流池為空，無法推斷 slug"
        log(f"[evolution-from-deck] {summary['error']}")
        return summary

    slug_info = infer_deck_slug(
        base_ids, db, meta_pool,
        min_similarity=min_slug_similarity, class_id=class_id)
    summary["slug"] = slug_info["slug"]
    summary["archetype_name"] = slug_info["archetype_name"]
    summary["slug_similarity"] = slug_info["similarity"]
    summary["slug_reason"] = slug_info["reason"]
    slug = slug_info["slug"]
    if slug is None:
        warnings.append(
            f"無法推斷 slug：{slug_info['reason']}；"
            + ("變體將存 variants/user_evolved/，"
               "不歸入任何主流 archetype" if save
               else "save=False，只回傳結果不寫檔"))
        log(f"[evolution-from-deck] 警告：{warnings[-1]}")
    else:
        log(f"[evolution-from-deck] slug 推斷：{slug}"
            f"（{slug_info['reason']}）")

    # 交叉第二親本池：僅同 slug 主流代表表/變體
    external_mates = []
    if slug is not None:
        for arch in meta_pool:
            if arch["slug"] == slug:
                external_mates.append(
                    (f"同slug代表表:{arch['name']}",
                     list(arch["deck_ids"])))
                external_mates += [
                    (f"同slug變體:{v['name']}", list(v["deck_ids"]))
                    for v in arch.get("variants") or []]
                break
    # 與既有構築相同者不算新變體（原牌組 + 全部主流表/變體）
    existing_fps = {_deck_fingerprint(base_ids)}
    for arch in meta_pool:
        existing_fps.add(_deck_fingerprint(arch["deck_ids"]))
        existing_fps |= {_deck_fingerprint(v["deck_ids"])
                         for v in arch.get("variants") or []}

    arch_label = {"slug": slug or USER_EVOLVED_SLUG,
                  "name": slug_info["archetype_name"] or deck_name,
                  "class_id": class_id}
    rng = random.Random(seed)
    pol = _resolve_policy(db, policy=policy, evaluator=evaluator)
    # 同一組評估種子配對比較：原牌組與變體面對相同對手序列，
    # 差異只來自構築本身（代價：可能對該種子組過擬合，見 note）
    eval_seed = rng.randrange(2 ** 31)
    eval_cache = {}

    def evaluate(ind):
        key = tuple(sorted(ind["deck_ids"]))
        if key not in eval_cache:
            eval_cache[key] = evaluate_deck_vs_meta(
                ind["deck_ids"], db, games=games_per_eval,
                meta_pool=meta_pool, seed=eval_seed, policy=pol,
                class_id=class_id)
        ind["eval"] = eval_cache[key]
        ind["winrate"] = ind["eval"]["winrate"]

    current = _seed_population_from_deck(
        base_ids, arch_label, population, db, rng)
    original_ind = current[0]
    log(f"[evolution-from-deck] 母體牌組「{deck_name}」"
        f"（職業 {class_id}），種子母體 {len(current)} 副"
        f"（原牌組 + 突變體），每個體評估 {games_per_eval} 局，"
        f"共 {generations} 代")
    best_candidate = None  # 與既有不同者中勝率最高（同分取差異小）

    def consider(ind):
        nonlocal best_candidate
        if ind["winrate"] is None:
            return
        if _deck_fingerprint(ind["deck_ids"]) in existing_fps:
            return
        diff = deck_diff_count(base_ids, ind["deck_ids"])
        if best_candidate is None or \
                ind["winrate"] > best_candidate["winrate"] or \
                (ind["winrate"] == best_candidate["winrate"]
                 and diff < deck_diff_count(
                     base_ids, best_candidate["deck_ids"])):
            best_candidate = ind

    for generation in range(generations):
        stopped_mid = False
        for ind in current:
            if ind["winrate"] is not None:
                continue
            if should_stop is not None and \
                    original_ind["winrate"] is not None and \
                    should_stop():
                stopped_mid = True
                break
            evaluate(ind)
        evaluated = [i for i in current if i["winrate"] is not None]
        for ind in evaluated:
            consider(ind)
        ranked = sorted(evaluated, key=lambda i: i["winrate"],
                        reverse=True)
        winrates = [i["winrate"] for i in ranked]
        variant_winrates = [
            i["winrate"] for i in evaluated
            if _deck_fingerprint(i["deck_ids"]) not in existing_fps]
        summary["history"].append({
            "generation": generation,
            "best_winrate": winrates[0] if winrates else None,
            "mean_winrate": round(sum(winrates) / len(winrates), 4)
            if winrates else None,
            "original_winrate": original_ind["winrate"],
            "best_variant_winrate": max(variant_winrates)
            if variant_winrates else None,
            "evaluated": len(evaluated)})
        summary["generations_run"] = generation + 1
        log(f"[evolution-from-deck] 第 {generation} 代："
            f"原牌組勝率 {(original_ind['winrate'] or 0) * 100:.1f}%，"
            f"最佳 {(winrates[0] if winrates else 0) * 100:.1f}%"
            f"（{games_per_eval} 局/個體，"
            f"已評估 {len(evaluated)}/{len(current)}）")
        if stopped_mid:
            summary["stopped"] = True
            warnings.append("收到停止訊號，於評估邊界提前結束")
            log("[evolution-from-deck] 收到停止訊號，提前結束")
            break
        if generation == generations - 1:
            break
        if should_stop is not None and should_stop():
            summary["stopped"] = True
            warnings.append("收到停止訊號，於世代邊界提前結束")
            log("[evolution-from-deck] 收到停止訊號，於世代邊界結束")
            break
        # 菁英保留（原牌組必在內）+ 錦標賽選親繁殖
        elite_n = min(population - 1,
                      max(1, int(round(population * elite_ratio))))
        next_gen = list(ranked[:elite_n])
        if original_ind not in next_gen:
            next_gen[-1] = original_ind
        seen_fps = {_deck_fingerprint(i["deck_ids"])
                    for i in next_gen}
        while len(next_gen) < population:
            child_ids = origin = parents = None
            for _ in range(6):  # 盡量產生與本代既有不同子代
                parent = _tournament(ranked, rng)
                mates = [i for i in ranked if i is not parent]
                if rng.random() < crossover_rate and \
                        (external_mates or mates):
                    if external_mates and \
                            (not mates or rng.random() < 0.5):
                        mate_label, mate_ids = rng.choice(
                            external_mates)
                        origin = "交叉（同slug主流）"
                    else:
                        mate = _tournament(mates, rng)
                        mate_label, mate_ids = mate["origin"], \
                            mate["deck_ids"]
                        origin = "交叉（母體內）"
                    child_ids = crossover_decks(
                        parent["deck_ids"], mate_ids, db,
                        class_id=class_id, rng=rng)
                    if rng.random() < 0.5:
                        child_ids = mutate_deck(
                            child_ids, db, class_id=class_id,
                            rng=rng, swaps=1)
                    parents = [parent["origin"], mate_label]
                else:
                    child_ids = mutate_deck(
                        parent["deck_ids"], db, class_id=class_id,
                        rng=rng, swaps=rng.randint(1, 3))
                    origin = "突變"
                    parents = [parent["origin"]]
                if _deck_fingerprint(child_ids) not in seen_fps:
                    break
            seen_fps.add(_deck_fingerprint(child_ids))
            child = _individual(child_ids, arch_label,
                                generation + 1, origin,
                                parents=parents)
            child["is_original"] = False
            next_gen.append(child)
        current = next_gen

    summary["original"]["winrate"] = original_ind["winrate"]
    summary["original"]["games"] = (
        original_ind["eval"]["games"] if original_ind["eval"] else 0)
    summary["original_winrate"] = original_ind["winrate"]
    summary["ok"] = original_ind["winrate"] is not None
    if not summary["ok"]:
        summary["error"] = "原牌組評估失敗（主流池評估無結果）"
        return summary

    if best_candidate is None:
        warnings.append(
            "未產生與原牌組/既有主流構築不同的變體"
            "（突變/交叉結果皆與既有相同或未及評估）")
        log(f"[evolution-from-deck] 警告：{warnings[-1]}")
        return summary

    cand = best_candidate
    kept = cand["winrate"] >= original_ind["winrate"] or \
        cand["winrate"] >= 0.5
    entry = {
        "deck_ids": list(cand["deck_ids"]),
        "winrate": cand["winrate"],
        "games": cand["eval"]["games"] if cand["eval"] else 0,
        "generation": cand["generation"],
        "origin": cand["origin"],
        "diff_count": deck_diff_count(base_ids, cand["deck_ids"]),
        "diff": deck_diff_detail(base_ids, cand["deck_ids"], db),
        "diff_text": format_deck_diff(
            deck_diff_detail(base_ids, cand["deck_ids"], db),
            base_name=deck_name),
        "kept": kept, "saved_path": None, "note": "",
    }
    if not kept:
        entry["note"] = (
            f"最佳變體勝率 {cand['winrate']:.4f} 低於原牌組 "
            f"{original_ind['winrate']:.4f} 且低於 0.5，未保留寫檔")
    elif not save:
        entry["note"] = "save=False，未寫檔"
    else:
        try:
            entry["saved_path"] = save_evolved_variant(
                cand["deck_ids"], db,
                slug=slug or USER_EVOLVED_SLUG,
                archetype_name=arch_label["name"],
                generation=cand["generation"],
                winrate=cand["winrate"],
                eval_games=entry["games"],
                variants_dir=variants_dir, date_str=date_str,
                parent_names=cand["parents"] or [cand["origin"]],
                mother_deck_name=deck_name,
                base_winrate=original_ind["winrate"])
            entry["note"] = (
                f"已存 variants/{slug}/（同 slug 主流變體目錄）"
                if slug else
                "slug 推斷不出，已存 variants/user_evolved/，"
                "未歸入任何主流 archetype")
            log(f"[evolution-from-deck] 已保存變體 "
                f"{entry['saved_path']}（勝率 "
                f"{cand['winrate'] * 100:.1f}%，與原牌組差 "
                f"{entry['diff_count']} 張）")
        except (OSError, ValueError) as e:
            entry["note"] = f"變體寫檔失敗（{e}），僅回傳結果"
            warnings.append(entry["note"])
            log(f"[evolution-from-deck] 警告：{entry['note']}")
    summary["best_variant"] = entry
    summary["saved_path"] = entry["saved_path"]
    log("[evolution-from-deck] 完成：原牌組勝率 "
        f"{original_ind['winrate'] * 100:.1f}%，最佳變體 "
        f"{cand['winrate'] * 100:.1f}%"
        f"（差 {entry['diff_count']} 張，{entry['note']}）")
    for line in entry["diff_text"].splitlines():
        log(f"[evolution-from-deck] {line}")
    log(f"[evolution-from-deck] {EVOLUTION_HONEST_NOTE}")
    return summary
