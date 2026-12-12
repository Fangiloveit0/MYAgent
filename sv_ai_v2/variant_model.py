"""主流構築變體不確定性模型（Step 38，純函式、無 Qt/torch 依賴）。

背景：13 套主流構築各只有一份代表牌表，但實戰同一 archetype
有大量變體（核心卡固定、彈性位互換、tech 卡增減）。舊 belief
把代表牌表當確定牌組：曝光一張不在表內的同職業卡就以 0.015
重罰、曝光表內卡則以 (張數/40)^張數 計似然，後驗過度收斂，
記牌器也把剩餘張數顯示成確定值。

本模組提供三層資料來源，優先序由高至低：

1. empirical：arch["variants"] 有多份 variant 牌表（build-meta
   由 meta_decks/variants/<slug>/*.txt 合併，或 draft 直接寫
   variants[]）。inclusion 機率與張數分布由各 variant 加權
   頻率估計，並以啟發式先驗平滑（樣本少時不假裝確定）。
2. explicit：arch["inclusion"] / arch["flex_cards"] 明示每卡
   p_include / expected_count（人工策展的彈性位）。
3. heuristic：無變體資料時以代表牌表張數推估——3 張視為
   核心（p=0.94）、2 張 p=0.80、1 張 p=0.58（彈性位）。
   這是明示的推估模型，不是實測頻率；摘要與 UI 必須標示
   「變體推估」，不得冒充真實變體統計。

似然（exposure log-likelihood）：
- 表內卡曝光 q 張：sum_{k>=q} P(構築含 k 張) * (k/40)^q。
  核心卡曝光強力支持、彈性卡曝光支持較弱、曝光張數超過
  代表表張數仍可能（變體多帶），不直接重罰。
- 表外同職業/中立卡：視為 variant tech 卡，有效似然高於舊
  0.015 罰則（不強烈排除）；表外其他職業卡不可能組入，
  似然極低（僅容辨識誤差/生成卡）。
- 全程以 log 計算，belief 正規化時減最大值，避免多曝光
  underflow。

抽樣（sample_variant_counts）：有 empirical variants 時依
權重抽一份真實 variant；否則依 inclusion/張數分布獨立抽
核心與彈性位，缺額由呼叫端以 flex 替代卡/同職業池補齊。
曝光卡一律強制保留至少已曝光張數（條件化）。
"""
import math
import random
import re
from collections import Counter

DECK_SIZE = 40
# 啟發式 inclusion（推估，非實測）：代表表張數 -> p_include
HEURISTIC_INCLUSION = {3: 0.94, 2: 0.80, 1: 0.58}
# 限制卡（上限 1）帶 1 張多半是刻意構築，inclusion 高於一般 1-of
HEURISTIC_INCLUSION_RESTRICTED = 0.82
# empirical 平滑偽計數權重（以啟發式先驗為中心）
EMPIRICAL_PRIOR_WEIGHT = 0.75
# 表外 tech 卡有效似然（曝光 q 張）：同職業/中立不強烈排除。
# q=1 為 0.017：高於舊 0.015 罰則（較不排除），但低於表內
# 彈性 1-of 曝光似然（約 0.020），使「表內有此卡」仍受支持；
# q=2/3 同理介於舊罰則與彈性卡似然之間。這是似然校準參數，
# 不是字面 inclusion 機率。
TECH_LIKELIHOOD = {1: 0.017, 2: 0.0004, 3: 0.000008}
# 表外其他職業卡：組牌規則不可能，僅容辨識誤差/生成來源
OFF_CLASS_LIKELIHOOD = {1: 0.002, 2: 0.00008, 3: 0.000004}
# 職業未知（卡或 archetype 職業不明）取中間值
UNKNOWN_CLASS_LIKELIHOOD = {1: 0.010, 2: 0.0002, 3: 0.000003}
# 曝光張數超過同名上限等不可能事件的地板（生成/複製來源）
IMPOSSIBLE_FLOOR = 0.000004
FLEX_THRESHOLD = 0.85  # p_include 低於此視為彈性位


def clamp_prob(value, default=None):
    """任意輸入 -> [0,1] 機率；無法解析回 default。"""
    try:
        p = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(p) or math.isinf(p):
        return default
    return max(0.0, min(1.0, p))


def _clamp_weight(value, default=1.0):
    try:
        w = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(w) or math.isinf(w) or w <= 0:
        return default
    return max(0.01, min(100.0, w))


def slugify_archetype_name(name) -> str:
    """構築名稱 -> variant 目錄 slug（小寫、非英數轉底線）。

    例："Combo Forestcraft" -> "combo_forestcraft"，與
    meta_decks 檔名（01_combo_forestcraft.txt 去編號）一致，
    variant 牌表放 meta_decks/variants/combo_forestcraft/*.txt。
    """
    slug = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower())
    return slug.strip("_") or "archetype"


def heuristic_inclusion(count, cap=3) -> float:
    """代表表張數 -> 啟發式 inclusion 機率（推估）。"""
    count = int(count or 0)
    if count <= 0:
        return 0.0
    if cap is not None and int(cap) <= 1:
        return HEURISTIC_INCLUSION_RESTRICTED
    return HEURISTIC_INCLUSION.get(min(count, 3), 0.94)


def _conditional_count_probs(base_count, cap=3):
    """已納入構築時張數分布（啟發式）：以代表表張數為中心，
    變體可能少帶/多帶。回傳 {k: prob}，k>=1、總和 1。"""
    cap = max(1, int(cap or 3))
    base = max(1, min(int(base_count or 1), cap))
    if cap == 1:
        return {1: 1.0}
    shapes = {
        3: {3: 0.82, 2: 0.15, 1: 0.03},
        2: {2: 0.72, 3: 0.18, 1: 0.10},
        1: {1: 0.70, 2: 0.25, 3: 0.05},
    }
    dist = {k: p for k, p in shapes[base].items() if k <= cap}
    total = sum(dist.values()) or 1.0
    return {k: p / total for k, p in dist.items()}


def _count_probs(p_include, base_count, cap=3):
    """無條件張數分布 {0..cap: prob}（含未納入機率）。"""
    p = clamp_prob(p_include, 0.0)
    dist = {0: 1.0 - p}
    for k, cond in _conditional_count_probs(base_count, cap).items():
        dist[k] = dist.get(k, 0.0) + p * cond
    return dist


def _expected_from_dist(dist) -> float:
    return sum(k * p for k, p in dist.items())


def normalize_variant_entries(arch):
    """arch -> [(deck_ids list, weight, name)] variant 清單。

    只收 deck_ids 非空的 variant；weight 來自 weight 或
    prior_share，缺漏/非法以 1 計並 clamp。代表牌表本身不
    在此列（呼叫端決定是否併入 empirical 樣本）。
    """
    entries = []
    for var in (arch or {}).get("variants") or []:
        if not isinstance(var, dict):
            continue
        deck_ids = [str(c) for c in var.get("deck_ids") or [] if c]
        if not deck_ids:
            continue
        weight = _clamp_weight(
            var.get("weight", var.get("prior_share", 1.0)))
        entries.append((deck_ids, weight,
                        str(var.get("name") or "variant")))
    return entries


def _explicit_entries(arch):
    """arch 的 inclusion / flex_cards 明示資料 -> {cid: dict}。

    inclusion 接受 {cid: p} 或 {cid: {p_include, expected_count,
    base_count/count}}；flex_cards 接受 [{card_id/id, p_include,
    expected_count/count}]。非法值忽略，不臆測。
    """
    result = {}
    inclusion = (arch or {}).get("inclusion")
    if isinstance(inclusion, dict):
        for cid, spec in inclusion.items():
            cid = str(cid)
            if isinstance(spec, dict):
                p = clamp_prob(spec.get("p_include",
                                        spec.get("p")))
                expected = spec.get("expected_count",
                                    spec.get("expected"))
                base = spec.get("base_count", spec.get("count"))
            else:
                p, expected, base = clamp_prob(spec), None, None
            if p is None and expected is None:
                continue
            result[cid] = {"p_include": p, "expected_count": expected,
                           "base_count": base}
    for entry in (arch or {}).get("flex_cards") or []:
        if not isinstance(entry, dict):
            continue
        cid = entry.get("card_id", entry.get("id"))
        if not cid:
            continue
        cid = str(cid)
        p = clamp_prob(entry.get("p_include", entry.get("p")))
        expected = entry.get("expected_count", entry.get("expected"))
        base = entry.get("base_count", entry.get("count"))
        if p is None and expected is None and base is None:
            continue
        merged = result.get(cid, {})
        if p is not None:
            merged["p_include"] = p
        if expected is not None:
            merged["expected_count"] = expected
        if base is not None:
            merged["base_count"] = base
        result[cid] = merged
    return result


def build_variant_profile(arch, card_caps=None):
    """建立 archetype 變體 profile（純函式）。

    arch 需含 deck_ids（代表牌表），可選 variants / inclusion /
    flex_cards / variant_tech_rate。card_caps: {cid: 同名上限}
    （限制卡 1），缺漏以 3 計。
    回傳 {
      "cards": {cid: {p_include, expected_count, base_count,
                      count_probs {int: float}, is_flex, source}},
      "source": "empirical"|"explicit"|"heuristic",
      "estimated": bool,          # 非 empirical 一律推估
      "variant_count": int,       # empirical variant 份數（不含代表表）
      "sample_count": int,        # empirical 樣本數（含代表表）
      "flex_slots_est": float,    # 預期被換掉的代表表張數
      "uncertain_kinds": int,     # 0.15<p<0.85 的卡種數
      "mean_inclusion": float,    # 依代表表張數加權
      "tech_likelihood": {...},   # 表外 tech 有效似然（可覆寫）
      "label": str,               # UI 標示文字
    }
    """
    arch = arch or {}
    caps = card_caps or {}
    base_counts = Counter(str(c) for c in arch.get("deck_ids") or []
                          if c)
    variants = normalize_variant_entries(arch)
    explicit = _explicit_entries(arch)

    # empirical 樣本：代表表（權重 variant_base_weight，預設 1）
    # + 各 variant。僅 1 份 variant 時樣本=2，仍以先驗平滑。
    samples = []
    if variants:
        base_weight = _clamp_weight(
            arch.get("variant_base_weight", 1.0))
        if base_counts:
            samples.append((Counter(base_counts), base_weight))
        for deck_ids, weight, _name in variants:
            samples.append((Counter(deck_ids), weight))
    total_weight = sum(w for _c, w in samples)

    all_cids = set(base_counts) | set(explicit)
    for counter, _w in samples:
        all_cids |= set(counter)

    cards = {}
    for cid in all_cids:
        cap = caps.get(cid, 3)
        try:
            cap = max(1, int(cap))
        except (TypeError, ValueError):
            cap = 3
        base_count = base_counts.get(cid, 0)
        spec = explicit.get(cid) or {}
        if spec.get("base_count") is not None and not base_count:
            try:
                base_count = max(0, min(cap, int(spec["base_count"])))
            except (TypeError, ValueError):
                pass
        heur_p = heuristic_inclusion(base_count, cap) \
            if base_count else 0.30
        source = "heuristic"
        dist = None
        if samples and total_weight > 0:
            # empirical 張數分布 + 啟發式先驗平滑
            raw = Counter()
            for counter, weight in samples:
                raw[min(counter.get(cid, 0), cap)] += weight
            prior_dist = _count_probs(
                heur_p, max(base_count, 1), cap)
            denom = total_weight + EMPIRICAL_PRIOR_WEIGHT
            dist = {}
            for k in range(cap + 1):
                dist[k] = (raw.get(k, 0.0)
                           + EMPIRICAL_PRIOR_WEIGHT
                           * prior_dist.get(k, 0.0)) / denom
            source = "empirical"
        p_include = (1.0 - dist[0]) if dist else heur_p
        expected = _expected_from_dist(dist) if dist else None
        # explicit 覆寫（策展資料優先於 empirical/啟發式）
        if spec.get("p_include") is not None:
            p_include = clamp_prob(spec["p_include"], p_include)
            source = "explicit" if not samples else source
            shape_base = base_count or max(
                1, round(spec.get("expected_count") or 1))
            dist = _count_probs(p_include, shape_base, cap)
            expected = _expected_from_dist(dist)
        if spec.get("expected_count") is not None:
            try:
                exp = float(spec["expected_count"])
            except (TypeError, ValueError):
                exp = None
            if exp is not None and not math.isnan(exp):
                expected = max(0.0, min(float(cap), exp))
                if spec.get("p_include") is None:
                    # 只給 expected：p 以 expected/條件期望反推，
                    # 夾在 (0,1]，不假裝精確。
                    cond = _expected_from_dist(
                        {k: v for k, v in _count_probs(
                            1.0, max(base_count, 1), cap).items()
                         if k > 0})
                    p_include = clamp_prob(
                        expected / cond if cond > 0 else expected,
                        heur_p)
                    dist = _count_probs(
                        p_include, max(base_count, 1), cap)
                    # 分布期望與明示 expected 對齊（縮放非零質量
                    # 不可行時保留分布，expected 欄位以明示為準）
                source = "explicit" if not samples else source
        if dist is None:
            dist = _count_probs(p_include, max(base_count, 1), cap)
            expected = _expected_from_dist(dist)
        p_include = clamp_prob(p_include, heur_p)
        # 核心卡不假裝 100%：empirical 全樣本皆有也封頂 0.99，
        # 除非 explicit 明示 1.0（策展者負責）。
        if source == "empirical":
            p_include = min(p_include, 0.99)
        cards[cid] = {
            "p_include": round(p_include, 4),
            "expected_count": round(float(expected), 4),
            "base_count": int(base_count),
            "count_probs": {int(k): float(v)
                            for k, v in dist.items()},
            "is_flex": p_include < FLEX_THRESHOLD,
            "source": source,
        }

    if samples:
        profile_source = "empirical"
    elif explicit:
        profile_source = "explicit"
    else:
        profile_source = "heuristic"
    flex_slots = sum(
        max(0.0, base_counts[cid] - cards[cid]["expected_count"])
        for cid in base_counts if cid in cards)
    uncertain = sum(1 for c in cards.values()
                    if 0.15 < c["p_include"] < 0.85)
    base_total = sum(base_counts.values())
    mean_inclusion = (
        sum(cards[cid]["p_include"] * qty
            for cid, qty in base_counts.items() if cid in cards)
        / base_total) if base_total else 0.0
    tech = dict(TECH_LIKELIHOOD)
    override = arch.get("variant_tech_rate")
    if override is not None:
        # variant_tech_rate 為 q=1 有效似然覆寫（0~0.2），
        # q=2/3 依預設比例縮放。
        rate = clamp_prob(override)
        if rate is not None and rate > 0:
            scale = min(rate, 0.2) / TECH_LIKELIHOOD[1]
            tech = {q: min(0.2, v * scale)
                    for q, v in TECH_LIKELIHOOD.items()}
    profile = {
        "cards": cards,
        "source": profile_source,
        "estimated": profile_source != "empirical",
        "variant_count": len(variants),
        "sample_count": len(samples),
        "flex_slots_est": round(float(flex_slots), 2),
        "uncertain_kinds": uncertain,
        "mean_inclusion": round(float(mean_inclusion), 4),
        "tech_likelihood": tech,
    }
    profile["label"] = variant_uncertainty_label(profile)
    return profile


def variant_uncertainty_label(profile) -> str:
    """profile -> UI 標示（明示推估/變體份數與彈性張數）。"""
    if not profile:
        return "變體推估"
    flex = profile.get("flex_slots_est", 0)
    flex_text = f"彈性約{flex:.0f}張" if flex >= 0.5 else "彈性低"
    if profile.get("source") == "empirical":
        return (f"變體{profile.get('variant_count', 0)}份"
                f"·{flex_text}")
    if profile.get("source") == "explicit":
        return f"變體策展·{flex_text}（推估）"
    return f"變體推估·{flex_text}"


def expected_remaining(entry, exposed_qty=0) -> float:
    """某卡在構築中尚未交出的期望張數（無條件）。

    sum_{k>q} P(k)*(k-q)：已曝光愈多、期望剩餘愈低；彈性卡
    即使代表表有剩餘，期望值也打折，記牌器據此顯示。
    """
    if not entry:
        return 0.0
    q = max(0, int(exposed_qty or 0))
    dist = entry.get("count_probs") or {}
    return sum(p * (int(k) - q) for k, p in dist.items()
               if int(k) > q)


def _likelihood_for_qty(table, qty):
    qty = max(1, int(qty or 1))
    if qty in table:
        return table[qty]
    # q>3（生成/複製）：以 q=3 為基準逐張打折，不歸零
    return table[3] * (0.05 ** (qty - 3))


def exposure_log_likelihood(profile, exposed, card_classes=None,
                            arch_class_id=None) -> float:
    """曝光證據在某 archetype 下的 log 似然（純函式）。

    exposed: {cid: qty}；card_classes: {cid: class_id}；
    arch_class_id: archetype 職業（unknown 聚合時逐構築傳入，
    使表外其他職業卡正確重罰、表外同職業 tech 卡輕罰）。
    """
    profile = profile or {}
    cards = profile.get("cards") or {}
    tech = profile.get("tech_likelihood") or TECH_LIKELIHOOD
    try:
        arch_cls = int(arch_class_id) \
            if arch_class_id is not None else None
    except (TypeError, ValueError):
        arch_cls = None
    log_lik = 0.0
    for cid, qty in (exposed or {}).items():
        cid = str(cid)
        try:
            qty = int(qty)
        except (TypeError, ValueError):
            continue
        if qty <= 0:
            continue
        entry = cards.get(cid)
        if entry is not None:
            dist = entry.get("count_probs") or {}
            lik = sum(p * (int(k) / DECK_SIZE) ** qty
                      for k, p in dist.items() if int(k) >= qty)
            lik = max(lik, IMPOSSIBLE_FLOOR * (0.05 ** (qty - 1)))
        else:
            card_cls = None
            if card_classes and cid in card_classes:
                try:
                    card_cls = int(card_classes[cid])
                except (TypeError, ValueError):
                    card_cls = None
            if card_cls is None or arch_cls is None:
                lik = _likelihood_for_qty(
                    UNKNOWN_CLASS_LIKELIHOOD, qty)
            elif card_cls == 0 or card_cls == arch_cls:
                lik = _likelihood_for_qty(tech, qty)
            else:
                lik = _likelihood_for_qty(
                    OFF_CLASS_LIKELIHOOD, qty)
        log_lik += math.log(max(lik, 1e-12))
    return log_lik


def _sample_count(dist, rng) -> int:
    r = rng.random()
    acc = 0.0
    for k in sorted(dist):
        acc += dist[k]
        if r < acc:
            return int(k)
    return int(max(dist)) if dist else 0


def sample_variant_counts(arch, profile=None, rng=None,
                          exposed=None, deck_size=DECK_SIZE,
                          card_caps=None):
    """抽一份 variant 構築計數（純函式），回傳 Counter。

    - empirical：依權重抽一份真實 variant（含代表表）。
    - heuristic/explicit：逐卡依張數分布獨立抽樣；總數通常
      <40（彈性位缺額），由呼叫端以 flex/同職業池補齊；
      >40 時優先移除低 inclusion 的多餘張數。
    - exposed 強制保留至少已曝光張數（條件化於觀測）。
    rng 需有 random()/choice()（random.Random 或模組）。
    """
    rng = rng or random
    arch = arch or {}
    if profile is None:
        profile = build_variant_profile(arch, card_caps=card_caps)
    exposed = Counter({str(c): int(q) for c, q
                       in (exposed or {}).items()
                       if int(q or 0) > 0})
    variants = normalize_variant_entries(arch)
    counts = Counter()
    if variants:
        options = []
        base_ids = [str(c) for c in arch.get("deck_ids") or [] if c]
        if base_ids:
            options.append((base_ids, _clamp_weight(
                arch.get("variant_base_weight", 1.0))))
        options.extend((ids, w) for ids, w, _n in variants)
        total = sum(w for _ids, w in options)
        pick = rng.random() * total
        chosen = options[-1][0]
        acc = 0.0
        for ids, weight in options:
            acc += weight
            if pick < acc:
                chosen = ids
                break
        counts = Counter(chosen)
    else:
        for cid, entry in (profile.get("cards") or {}).items():
            qty = _sample_count(entry.get("count_probs") or {}, rng)
            if qty > 0:
                counts[cid] = qty
    # 條件化：曝光卡至少保留已曝光張數
    for cid, qty in exposed.items():
        if counts[cid] < qty:
            counts[cid] = qty
    # 超額修剪：優先移除低 inclusion、且超出曝光需求的張數
    total = sum(counts.values())
    if total > deck_size:
        cards = profile.get("cards") or {}

        def removal_key(cid):
            entry = cards.get(cid) or {}
            return (entry.get("p_include", 0.30), rng.random())

        removable = [cid for cid in counts
                     if counts[cid] > exposed.get(cid, 0)]
        removable.sort(key=removal_key)
        for cid in removable:
            while total > deck_size \
                    and counts[cid] > exposed.get(cid, 0):
                counts[cid] -= 1
                total -= 1
                if counts[cid] <= 0:
                    del counts[cid]
                    break
            if total <= deck_size:
                break
    return +counts  # 去除零計數


def profile_summary(profile) -> dict:
    """profile -> 可存入 meta_archetypes.json 的摘要（不含分布）。"""
    profile = profile or {}
    return {
        "source": profile.get("source", "heuristic"),
        "estimated": bool(profile.get("estimated", True)),
        "variant_count": int(profile.get("variant_count", 0)),
        "sample_count": int(profile.get("sample_count", 0)),
        "flex_slots_est": profile.get("flex_slots_est", 0),
        "uncertain_kinds": int(profile.get("uncertain_kinds", 0)),
        "mean_inclusion": profile.get("mean_inclusion", 0),
        "label": profile.get("label") or variant_uncertainty_label(
            profile),
    }
