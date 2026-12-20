"""Step 26C：訓練課程（curriculum）配對排程（純函式，無 torch 依賴）。

設計：
- 前段（預設前 60% episodes）：全牌組均勻輪替配對
  （14 套主流構築 + 使用者牌組，沿用 Step 14 系統性輪替，
  每套構築與每種對手組合長期皆會出現）。
- 後段（後 40%）：使用者牌組（examples/nai_deck.txt 證據連携
  皇家，decks[0]）加權，預設權重 x3。權重定義為「牌組槽位」
  權重：使用者牌組槽位佔比 = w / (w + 牌組數 - 1)，
  14 套、w=3 時為 3/16 = 18.75%（每套主流 1/16 = 6.25%），
  含使用者牌組的對局約佔後段 37.5%（前段均勻時約 14.3%），
  全程（60/40）約 23.6%。既強化使用者實際牌組的對局經驗，
  後段仍有 62.5% 主流構築互打，不致遺忘主流環境。
- 配對全程確定性（Bresenham 式均勻槽位序列 + 對手輪替），
  不用隨機抽樣：比例精確、可重現、無配對偏斜；使用者牌組
  的對手隨週期輪替覆蓋全部主流構築，先/後手約各半，
  且不出現同套構築自打（權重上限夾至牌組數-1，槽位佔比
  不超過 50%）。
- 進度以「本次 train 的 episodes」計（與 lr 排程相同）：
  --resume 續訓時每次執行都重跑前段均勻→後段加權，
  checkpoint 的 episode 累計與權重/optimizer 載入不受影響；
  前段輪替索引以累計 episode 連續，避免續訓重演同一批配對。
- 評估局（train_eval）使用後段加權配對排程（見
  eval_pair_indices），使退步檢定量測的分布與課程後段
  （最終強化分布）一致；加跑局以 pair_offset 延續排程，
  不重演第一階段的牌組配對。
"""
import math

DEFAULT_CURRICULUM_SPLIT = 0.6    # 前段（均勻）佔比
DEFAULT_USER_DECK_WEIGHT = 3.0    # 後段使用者牌組槽位權重
MAX_USER_DECK_WEIGHT = 20.0


def _safe_int(value, default=0):
    # 線B27：ep/num_decks/episodes 壞值（NaN/Inf/字串/bool）
    # 原使配對回傳 (nan, nan) 讓蒐集以 decks[nan] 崩潰，
    # 或 int() 直接拋錯整輪訓練中止；非有限回退預設。
    if isinstance(value, bool):
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return int(v) if math.isfinite(v) else default


def normalize_curriculum(enabled=True, split=None, weight=None) -> dict:
    """正規化課程參數（純函式）：非法/超範圍值夾回安全範圍。

    split 夾 [0, 1]（0=全程加權、1=全程均勻），weight 夾
    [1, 20]（1=等同均勻）；None/NaN/inf 用預設值。
    """
    def _finite(value, default):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return value if math.isfinite(value) else default

    split_v = _finite(DEFAULT_CURRICULUM_SPLIT if split is None
                      else split, DEFAULT_CURRICULUM_SPLIT)
    weight_v = _finite(DEFAULT_USER_DECK_WEIGHT if weight is None
                       else weight, DEFAULT_USER_DECK_WEIGHT)
    return {
        "enabled": bool(enabled),
        "split": min(1.0, max(0.0, split_v)),
        "user_deck_weight": min(MAX_USER_DECK_WEIGHT,
                                max(1.0, weight_v)),
    }


def curriculum_front_episodes(episodes: int, split: float) -> int:
    """前段（均勻）episode 數：round(split * episodes)，夾 [0, N]。"""
    episodes = max(0, _safe_int(episodes, 0))
    split = normalize_curriculum(split=split)["split"]
    return min(episodes, max(0, int(split * episodes + 0.5)))


def curriculum_phase(ep: int, episodes: int, split: float = None,
                     enabled: bool = True) -> str:
    """第 ep 個 episode（1-based，本次 train 內）的課程階段。

    回 "front"（均勻）/ "back"（使用者牌組加權）；
    課程停用時一律 "front"（即舊版均勻輪替）。
    """
    if not enabled:
        return "front"
    front = curriculum_front_episodes(
        episodes, DEFAULT_CURRICULUM_SPLIT if split is None else split)
    return "front" if _safe_int(ep, 1) <= front else "back"


def uniform_pair_indices(ep: int, num_decks: int) -> tuple:
    """均勻輪替配對（Step 14 deck_pair_indices 原邏輯，純函式）。

    以 ep（1-based）決定 (i, j)，i != j（num_decks >= 2），
    長期每套構築與每種對手組合皆會出現。
    """
    num_decks = _safe_int(num_decks, 0)
    if num_decks <= 1:
        return (0, 0)
    ep = max(1, _safe_int(ep, 1))
    i = (ep - 1) % num_decks
    offset = 1 + ((ep - 1) // num_decks) % (num_decks - 1)
    return (i, (i + offset) % num_decks)


def _coprime_step(count: int) -> int:
    """找與 count 互質的步長（優先 5），使對手輪替覆蓋全部。"""
    step = 5
    while math.gcd(step, count) != 1:
        step += 1
    return step


def weighted_pair_indices(t: int, num_decks: int,
                          user_index: int = 0,
                          weight: float = DEFAULT_USER_DECK_WEIGHT
                          ) -> tuple:
    """後段加權配對（純函式）：t 為後段內 0-based 對局序號。

    槽位序列以 Bresenham 方式均勻插入使用者牌組槽位
    （佔比 w/(w+num_decks-1)，w 夾至 num_decks-1 使佔比
    <=50%，不出現使用者牌組自打）；主流槽位以互質步長輪替，
    每個週期再整體位移，使使用者牌組對手覆蓋全部主流構築；
    奇數週期交換先/後手，使使用者牌組先手約佔其對局一半。
    num_decks <= 2 或 weight <= 1 時退回均勻輪替。
    """
    num_decks = _safe_int(num_decks, 0)
    t = max(0, _safe_int(t, 0))
    if num_decks <= 1:
        return (0, 0)
    cfg = normalize_curriculum(weight=weight)
    w = min(cfg["user_deck_weight"], float(num_decks - 1))
    user_index = _safe_int(user_index, -1)
    if num_decks <= 2 or w <= 1.0 \
            or not (0 <= user_index < num_decks):
        return uniform_pair_indices(t + 1, num_decks)
    metas = [i for i in range(num_decks) if i != user_index]
    share = w / (w + num_decks - 1)
    step = _coprime_step(len(metas))
    cycle_pairs = max(1, int((w + num_decks - 1) / 2.0 + 0.5))
    cycle = t // cycle_pairs

    def slot(s: int) -> int:
        # 使用者槽位：floor((s+1)*share) > floor(s*share)
        if math.floor((s + 1) * share) > math.floor(s * share):
            return user_index
        # 主流槽位序號 = s - (s 之前的使用者槽位數)
        k = s - math.floor(s * share)
        return metas[(k * step + cycle * step) % len(metas)]

    a, b = slot(2 * t), slot(2 * t + 1)
    if cycle % 2 == 1:
        a, b = b, a
    return (a, b)


def curriculum_pair_indices(ep: int, episodes: int, num_decks: int,
                            user_index: int = 0, enabled: bool = True,
                            split: float = None, weight: float = None,
                            base_episode: int = None) -> tuple:
    """訓練第 ep 個 episode（本次 train 內 1-based）的配對。

    前段/停用/無使用者牌組：均勻輪替，索引以 base_episode
    （累計 episode，含 --resume 前的進度）連續，預設用 ep。
    後段：weighted_pair_indices，序號自後段起點重新計，
    故每次 train（含續訓）的後段加權分布相同。
    """
    cfg = normalize_curriculum(enabled, split, weight)
    ep = max(1, _safe_int(ep, 1))
    num_decks = _safe_int(num_decks, 0)
    base = _safe_int(base_episode, 0)
    if not cfg["enabled"] or user_index is None or num_decks <= 2:
        return uniform_pair_indices(base if base >= 1 else ep,
                                    num_decks)
    front = curriculum_front_episodes(episodes, cfg["split"])
    if ep <= front:
        return uniform_pair_indices(base if base >= 1 else ep,
                                    num_decks)
    return weighted_pair_indices(ep - front - 1, num_decks,
                                 user_index=user_index,
                                 weight=cfg["user_deck_weight"])


def eval_pair_indices(game_index: int, num_decks: int,
                      user_index: int = 0, enabled: bool = True,
                      weight: float = None) -> tuple:
    """評估局配對（純函式）：與課程後段相同的加權排程。

    game_index 為評估累計序號（0-based）；退步檢定加跑時
    以第一階段局數為 offset 延續，不重演相同牌組配對。
    課程停用/無使用者牌組/權重 1 時回 None，呼叫端沿用
    舊版評估輪替（i=g%n, j=(g+1)%n）。
    """
    cfg = normalize_curriculum(enabled, weight=weight)
    num_decks = _safe_int(num_decks, 0)
    if not cfg["enabled"] or user_index is None or num_decks <= 2 \
            or cfg["user_deck_weight"] <= 1.0:
        return None
    return weighted_pair_indices(_safe_int(game_index, 0), num_decks,
                                 user_index=user_index,
                                 weight=cfg["user_deck_weight"])


def curriculum_summary(episodes: int, num_decks: int,
                       user_index: int = 0, enabled: bool = True,
                       split: float = None, weight: float = None
                       ) -> dict:
    """課程配對統計（純函式，供訓練印出與 train_eval 記錄）。

    精確計算本次 train 各階段局數與含使用者牌組對局佔比
    （以實際排程逐局計，非近似公式）。
    """
    cfg = normalize_curriculum(enabled, split, weight)
    episodes = max(0, _safe_int(episodes, 0))
    num_decks = _safe_int(num_decks, 0)
    user_index = (_safe_int(user_index, -1)
                  if user_index is not None else None)
    if user_index is not None and not (0 <= user_index < num_decks):
        user_index = None  # 線B27：越界索引原佔比恆 0 冒充統計
    front = curriculum_front_episodes(episodes, cfg["split"]) \
        if cfg["enabled"] else episodes
    summary = {
        **cfg,
        "episodes": episodes,
        "num_decks": num_decks,
        "user_index": user_index,
        "front_episodes": front,
        "back_episodes": episodes - front,
        "user_pair_fraction": None,
        "back_user_pair_fraction": None,
        "back_user_slot_fraction": None,
    }
    if episodes <= 0 or num_decks <= 0 or user_index is None:
        return summary
    pairs = [curriculum_pair_indices(
        ep, episodes, num_decks, user_index=user_index,
        enabled=cfg["enabled"], split=cfg["split"],
        weight=cfg["user_deck_weight"])
        for ep in range(1, episodes + 1)]
    summary["user_pair_fraction"] = round(
        sum(user_index in p for p in pairs) / episodes, 4)
    back_pairs = pairs[front:]
    if back_pairs:
        summary["back_user_pair_fraction"] = round(
            sum(user_index in p for p in back_pairs)
            / len(back_pairs), 4)
        summary["back_user_slot_fraction"] = round(
            sum(p.count(user_index) for p in back_pairs)
            / (2 * len(back_pairs)), 4)
    return summary


# Step135 Gemini hydrogen：PFSP 樣本權重與課程階段（純函式）
PFSP_IMPORTED_FLOOR = 0.15   # 匯入牌組保底佔比
PFSP_META_FLOOR = 0.35       # 主流代表保底佔比（每套>=2.5%）
PFSP_REST = 0.50             # 餘依高CR低勝率加權

def pfsp_deck_weights(entries) -> list:
    """PFSP 權重（正規化總和1）：entries=[{origin,cr,winrate}]。
    匯入保底15%、主流代表保底35%（類內均分），餘50%依
    exp((CR-1500)/300)*(1-WR+0.1)^1.5 分給全部（專打高CR
    低勝率）；缺類別時保底併入餘額。CR賽程不動，此權重
    用於訓練樣本保留抽樣，避免改配對破壞天梯公平性。"""
    # 線B27：entries 非 list/含非 dict 原 .get 崩潰整批抽樣
    entries = list(entries) if isinstance(
        entries, (list, tuple)) else []
    entries = [e if isinstance(e, dict) else {} for e in entries]
    n = len(entries)
    if n == 0:
        return []
    def _origin(e):
        return str(e.get("origin") or "")
    imported = [i for i, e in enumerate(entries)
                if _origin(e) == "user_imported"]
    meta = [i for i, e in enumerate(entries)
            if _origin(e) == "representative"]
    w = [0.0] * n
    rest = PFSP_REST
    if imported:
        for i in imported:
            w[i] += PFSP_IMPORTED_FLOOR / len(imported)
    else:
        rest += PFSP_IMPORTED_FLOOR
    if meta:
        for i in meta:
            w[i] += PFSP_META_FLOOR / len(meta)
    else:
        rest += PFSP_META_FLOOR
    raw = []
    for e in entries:
        try: cr = float(e.get("cr") or 1500)
        except (TypeError, ValueError): cr = 1500.0
        if isinstance(e.get("cr"), bool):
            cr = 1500.0
        if not math.isfinite(cr):
            cr = 1500.0
        cr = min(3000.0, max(0.0, cr))
        try: wr = float(e.get("winrate"))
        except (TypeError, ValueError): wr = 0.5
        if isinstance(e.get("winrate"), bool):
            wr = 0.5
        if not math.isfinite(wr):
            wr = 0.5
        wr = min(1.0, max(0.0, wr))
        raw.append(math.exp((cr - 1500.0) / 300.0)
                   * (1.0 - wr + 0.1) ** 1.5)
    total = sum(raw) or 1.0
    for i in range(n):
        w[i] += rest * raw[i] / total
    s = sum(w) or 1.0
    return [x / s for x in w]

# 線KW255-A：弱套加權採樣（純函式）。背景：主流專用
# 訓練偏科，護符主教勝率 25-31%、咒術巫師 CR953 墊底，
# 中速夜魔 76%；PFSP 權重含 exp((CR-1500)/300) 使低 CR
# 弱套樣本反而被壓低（CR953 因子約 0.16），弱套決策
# 樣本入 buffer 佔比過低，長線規劃學不到。弱套 boost
# 乘在既有 PFSP 樣本保留權重上（不動配對/CR/契約，
# buffer 無牌組標籤且 schema 凍結，加權只能在入
# buffer 前的保留抽樣層做；入 buffer 後新近加權照舊）。
DEFAULT_WEAK_DECK_WEIGHT = 2.0   # 弱套樣本保留權重倍率
MAX_WEAK_DECK_WEIGHT = 8.0       # 防呆上限，防單套淹沒
DEFAULT_WEAK_DECK_SLUGS = ("amulet_havencraft",
                           "spellboost_runecraft")
DEFAULT_WEAK_WINRATE_THRESHOLD = 0.40
DEFAULT_WEAK_MIN_GAMES = 30


def _strict_num(value):
    """bool/字串/非有限回 None（同 shared_model 嚴格型別
    慣例，設定檔損壞不捏造權重）。"""
    if isinstance(value, bool) or not isinstance(
            value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def normalize_weak_deck_config(config=None) -> dict:
    """正規化弱套加權設定（純函式）：壞值回退預設。

    config: {weight, slugs, winrate_threshold, min_games}
    皆可缺。weight 夾 [1, MAX]（1=停用加權，不做降權）；
    slugs 缺/非 list 回預設兩弱套，空 list 為合法設定
    （只依勝率判定）；winrate_threshold 夾 [0, 0.5]
    （0=停用勝率判定）；min_games 夾 [0, 100000]。
    """
    cfg = config if isinstance(config, dict) else {}
    w = _strict_num(cfg.get("weight"))
    if w is None:
        w = DEFAULT_WEAK_DECK_WEIGHT
    raw_slugs = cfg.get("slugs")
    if isinstance(raw_slugs, (list, tuple)):
        slugs = [str(x).strip() for x in raw_slugs
                 if isinstance(x, str) and x.strip()]
    else:
        slugs = list(DEFAULT_WEAK_DECK_SLUGS)
    thr = _strict_num(cfg.get("winrate_threshold"))
    if thr is None:
        thr = DEFAULT_WEAK_WINRATE_THRESHOLD
    mg = _strict_num(cfg.get("min_games"))
    return {
        "weight": min(MAX_WEAK_DECK_WEIGHT, max(1.0, w)),
        "slugs": slugs,
        "winrate_threshold": min(0.5, max(0.0, thr)),
        "min_games": (DEFAULT_WEAK_MIN_GAMES if mg is None
                      else min(100000, max(0, int(mg)))),
    }


# 弱套相對/分級加權（Nai 2026-12-20 核准共同底座）：
# 舊 40% 絕對門檻使 46.8-48.9% 四套（Fusion/Earth/
# Sephie/Ramp）吃不到樣本與搜尋加權，弱得不夠弱沒人
# 救。改以 50% 為參照分級：勝率>=50% 不加權；50%→
# winrate_threshold（預設 40%）線性升至全額 weight；
# <=門檻全額。例 weight=2：48.5%→x1.15、46.8%→x1.32、
# 40% 以下 x2.0。指定 slug 恆全額。thr=0 停用勝率判定
# （只剩 slug，舊語意保留）；weight=1 全體 1.0 停用。
WEAK_RELATIVE_REFERENCE = 0.50


def is_weak_deck(entry, config=None) -> bool:
    """牌組是否弱套（純函式）：指定 slug，或勝率低於
    50% 參照且局數達 min_games（搜尋弱標記用；樣本
    加權量級由 weak_deck_boost 分級）。thr=0 停用
    勝率判定。entry: {slug, winrate, games}，壞值不判弱。"""
    cfg = normalize_weak_deck_config(config)
    e = entry if isinstance(entry, dict) else {}
    slug = e.get("slug")
    if isinstance(slug, str) and slug in cfg["slugs"]:
        return True
    if cfg["winrate_threshold"] <= 0:
        return False
    wr = _strict_num(e.get("winrate"))
    games = _strict_num(e.get("games"))
    return bool(wr is not None and games is not None
                and games >= cfg["min_games"]
                and 0.0 <= wr < WEAK_RELATIVE_REFERENCE)


def weak_deck_boost(entry, config=None) -> float:
    """弱套樣本保留權重倍率（分級，純函式）：
    boost = 1 + (weight-1) * clip((0.50-wr)/(0.50-thr),0,1)
    指定 slug 全額 weight；樣本不足/壞值/勝率>=50% 回
    1.0；thr>=0.50 時低於 thr 即全額（退化舊行為）。"""
    cfg = normalize_weak_deck_config(config)
    e = entry if isinstance(entry, dict) else {}
    slug = e.get("slug")
    if isinstance(slug, str) and slug in cfg["slugs"]:
        return cfg["weight"]
    thr = cfg["winrate_threshold"]
    if thr <= 0 or cfg["weight"] <= 1.0:
        return 1.0
    wr = _strict_num(e.get("winrate"))
    games = _strict_num(e.get("games"))
    if (wr is None or games is None
            or games < cfg["min_games"]
            or not (0.0 <= wr < WEAK_RELATIVE_REFERENCE)):
        return 1.0
    span = WEAK_RELATIVE_REFERENCE - thr
    frac = 1.0 if span <= 0 else min(
        1.0, max(0.0, (WEAK_RELATIVE_REFERENCE - wr) / span))
    return 1.0 + (cfg["weight"] - 1.0) * frac


def build_weak_table(entries, config=None) -> dict:
    """弱套凍結表（純函式）：以共同起點勝率逐 slug 算
    一次 {slug: {boost, weak}}。同 slug 多名取最大
    boost／任一 weak。老師退場臂（Nai 2026-12-20
    核准）兩臂整段共用此表，避免各臂以自己勝率重算
    的負回饋壓縮 B-A；指定 slug 全額不變。"""
    cfg = normalize_weak_deck_config(config)
    table = {}
    for e in entries or []:
        if not isinstance(e, dict):
            continue
        slug = e.get("slug")
        if not isinstance(slug, str) or not slug:
            continue
        boost = weak_deck_boost(e, cfg)
        weak = is_weak_deck(e, cfg)
        cur = table.get(slug)
        if cur is None:
            table[slug] = {"boost": boost, "weak": bool(weak)}
        else:
            cur["boost"] = max(cur["boost"], boost)
            cur["weak"] = bool(cur["weak"] or weak)
    return table


def weak_table_lookup(table, slug, config=None):
    """查凍結表回 (boost, weak)；表缺 slug 時指定 slug
    仍全額弱標記，其餘 (1.0, False)（新 slug 不吃
    未預登記的加權）。壞表同缺表。"""
    cfg = normalize_weak_deck_config(config)
    if isinstance(slug, str) and slug in cfg["slugs"]:
        return cfg["weight"], True
    row = (table or {}).get(slug) if isinstance(table, dict) else None
    if not isinstance(row, dict):
        return 1.0, False
    boost = _strict_num(row.get("boost"))
    return (boost if boost is not None and boost >= 1.0 else 1.0,
            bool(row.get("weak")))


def sandbox_curriculum_phase(total_steps=0) -> dict:
    """課程階段（依訓練步數，對齊 guard 退火）：
    P1<=2000 搶血熱身、P2 變體、P3>=10000 實戰；
    控制牌比例上限與探索率隨階段調整。"""
    try: t = float(total_steps or 0)
    except (TypeError, ValueError): t = 0.0
    if isinstance(total_steps, bool):
        t = 0.0
    if not math.isfinite(t) or t < 0:
        t = 0.0  # 線E14：NaN 原誤判 P2、inf 誤判 P3
    if t <= 2000:
        return {"phase": "P1", "control_cap": 0.10, "explore": 0.15}
    if t >= 10000:
        return {"phase": "P3", "control_cap": 0.25, "explore": 0.05}
    return {"phase": "P2", "control_cap": 0.20, "explore": 0.10}

def validation_match_plan(meta_names, seeds=(135001, 135002)) -> list:
    """固定驗證集計畫（hydrogen）：35組配對x先後互換x2種子
    =140局，種子固定可重現。僅產生計畫，不自動暫停沙盒
    執行（無規則AI對照接線前不假裝已驗證）。"""
    # 線B27：meta_names 字串原逐字元配對、seed 壞值 int 崩潰
    names = [n for n in meta_names if isinstance(n, str) and n] \
        if isinstance(meta_names, (list, tuple)) else []
    if len(names) < 2:
        return []
    seeds = tuple(_safe_int(s, 135001 + i)
                  for i, s in enumerate(seeds)) \
        if isinstance(seeds, (list, tuple)) and seeds else (135001,)
    pairs = []
    n = len(names)
    for i in range(n):
        pairs.append((names[i], names[(i + 1) % n]))
        pairs.append((names[i], names[(i + n // 2) % n]))
    # 去重保序，取35組（14套時28組+鏡像7組補滿）
    seen, uniq = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p); uniq.append(p)
    for name in names:
        if len(uniq) >= 35:
            break
        if (name, name) not in seen:
            uniq.append((name, name))
    plan = []
    for a, b in uniq[:35]:
        for a_first in (True, False):
            for seed in seeds:
                plan.append({"deck_a": a, "deck_b": b,
                             "a_is_first": a_first, "seed": seed})
    return plan
