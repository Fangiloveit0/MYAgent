"""Step 43B：自我演進變體引擎（evolution）。

以現有主流構築（13 套代表表 + meta_decks/variants/ 變體，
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
- repair_deck / mutate_deck / crossover_decks / is_legal_deck
- load_meta_pool(db) / save_evolved_variant(...)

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
END_TURN_ACTION = 158
MAX_EVAL_STEPS = 600

# 貪婪策略狀態評估權重（見 _evaluate_state）
_W_HP = 1.0
_W_BOARD_ATK = 0.55
_W_BOARD_HP = 0.35
_W_WARD = 0.4
_W_HAND = 0.25
_W_DECK = 0.02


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


def deck_pool_ids(db, class_id=None) -> list:
    """可組牌 card_id 清單（同職業 + 中立），依 id 排序。"""
    cards = _cards_of(db)
    pool = []
    for cid, card in cards.items():
        if copy_cap(card) <= 0:
            continue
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
                fill_preference=None) -> list:
    """修復任意 deck_ids 為合法 40 張（交叉/突變後共用）。

    步驟：丟棄未知/衍生物/異職業卡 -> 同名截斷至上限 ->
    超過 40 張隨機（有 rng）或由尾端（無 rng，確定性）移除 ->
    不足時補齊：先用 fill_preference（交叉時傳雙親聯集）
    內尚可加的卡，再用同職業+中立全池；有 rng 時池內順序
    隨機，無 rng 時依 id 排序（確定性，同 sanitize_deck_ids）。
    卡池不足以補滿 40 張時 raise ValueError（不捏造卡片）。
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
                deck_pool_ids(db, class_id):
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
                swaps: int = None) -> list:
    """突變：換掉 1-3 張卡（swaps 未給時隨機 1..3）。

    每換一張：隨機移除一張現有卡，隨機加入一張同職業/中立
    且未達同名上限的卡（可與被移除者同名，等同無效突變，
    由呼叫端以勝率淘汰）。結果必合法 40 張（經 repair_deck
    保底）。母體不被修改。
    """
    rng = rng or random.Random()
    if class_id is None:
        class_id = infer_class_id(deck_ids, db)
    cards = _cards_of(db)
    deck = repair_deck(deck_ids, db, class_id=class_id, rng=rng)
    pool = deck_pool_ids(db, class_id)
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
    return repair_deck(deck, db, class_id=class_id, rng=rng)


def crossover_decks(deck_a, deck_b, db, class_id=None,
                    rng: random.Random = None) -> list:
    """交叉：逐卡隨機取雙親之一的張數，再修復合法性。

    雙親須同職業（class_id 未給時以 deck_a 推斷，deck_b 的
    異職業卡會在修復時被丟棄——呼叫端應只配對同 slug）。
    修復補卡優先用雙親聯集，保留親代基因。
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
                       fill_preference=union)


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
    """
    path = archetypes_path or META_ARCHETYPES_PATH
    warnings = []
    if not os.path.exists(path):
        return [], [f"找不到 {path}，請先執行 build-meta"]
    try:
        with open(path, "r", encoding="utf-8") as f:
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
        try:
            deck_ids = repair_deck(raw, db, class_id=class_id)
        except ValueError as e:
            warnings.append(f"[{name}] 合法化失敗：{e}")
            continue
        variants = []
        for var in arch.get("variants") or []:
            if not isinstance(var, dict):
                continue
            v_raw = [str(c) for c in var.get("deck_ids") or []]
            if len(v_raw) < 20:
                continue
            try:
                v_ids = repair_deck(v_raw, db, class_id=class_id)
            except ValueError:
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

def _evaluate_state(env, player: int) -> float:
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
    opp = 1 - player
    score = _W_HP * (env.hp[player] - env.hp[opp])
    for sign, p in ((1, player), (-1, opp)):
        board = env.boards[p]
        score += sign * (
            _W_BOARD_ATK * sum(f.atk for f in board)
            + _W_BOARD_HP * sum(f.hp for f in board)
            + _W_WARD * sum(1 for f in board if getattr(f, "ward", False))
            + _W_HAND * len(env.hands[p])
            + _W_DECK * len(env.decks[p]))
    return score


def make_heuristic_greedy_policy():
    """一步前瞻貪婪 policy：clone 後試每合法動作取最高分。

    policy(env, player) -> action，與 train_eval policy 介面
    相同。結束回合（158）只在無更好動作時選（其前瞻分以
    對手回合開始狀態計，天然較低）。同分取動作編號小者，
    確定性（種子可重現的前提之一）。
    """
    def policy(env, player):
        mask = env.get_legal_mask()
        legal = [i for i in range(len(mask)) if mask[i] > 0]
        if not legal:
            return END_TURN_ACTION
        best_action, best_score = END_TURN_ACTION, None
        for action in legal:
            child = env.clone()
            if not child.step(action):
                continue
            score = _evaluate_state(child, player)
            if action == END_TURN_ACTION:
                score -= 0.01  # 同分時偏好有動作而非空過
            if best_score is None or score > best_score:
                best_action, best_score = action, score
        return best_action
    return policy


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
                             parent_names=None) -> str:
    """evolved 牌表文字（檔頭相容 parse_variant_deck_text）。

    卡名優先 name_ja（與既有 variant 牌表一致，build-meta 可
    對應 card_id），缺漏退 name，再缺漏用 card_id 本身
    （parse_deck_text 支援 card_id 行，不捏造卡名）。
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
        lines.append(f"{name} x{counts[cid]}")
    return "\n".join(lines) + "\n"


def default_variants_dir() -> str:
    return resource_path("meta_decks", "variants")


def save_evolved_variant(deck_ids, db, *, slug: str,
                         archetype_name: str, generation: int,
                         winrate, eval_games: int,
                         variants_dir: str = None,
                         date_str: str = None,
                         parent_names=None) -> str:
    """寫入 variants/<slug>/evolved_*.txt，回傳路徑。

    不覆蓋既有檔案：檔名 evolved_g<世代>_<日期>_<內容雜湊>.txt，
    碰撞（同日同世代同內容重跑）加 _2、_3…序號；以 "x" 模式
    開檔確保不覆寫。寫入前驗證合法 40 張，非法 raise。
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
        parent_names=parent_names)
    path = os.path.join(slug_dir, stem + ".txt")
    suffix = 2
    while True:
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(text)
            return path
        except FileExistsError:
            path = os.path.join(slug_dir, f"{stem}_{suffix}.txt")
            suffix += 1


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
