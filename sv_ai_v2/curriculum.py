"""Step 26C：訓練課程（curriculum）配對排程（純函式，無 torch 依賴）。

設計：
- 前段（預設前 60% episodes）：全牌組均勻輪替配對
  （13 套主流構築 + 使用者牌組，沿用 Step 14 系統性輪替，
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

DEFAULT_CURRICULUM_ENABLED = True
DEFAULT_CURRICULUM_SPLIT = 0.6    # 前段（均勻）佔比
DEFAULT_USER_DECK_WEIGHT = 3.0    # 後段使用者牌組槽位權重
MAX_USER_DECK_WEIGHT = 20.0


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
    episodes = max(0, int(episodes or 0))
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
    return "front" if int(ep) <= front else "back"


def uniform_pair_indices(ep: int, num_decks: int) -> tuple:
    """均勻輪替配對（Step 14 deck_pair_indices 原邏輯，純函式）。

    以 ep（1-based）決定 (i, j)，i != j（num_decks >= 2），
    長期每套構築與每種對手組合皆會出現。
    """
    if num_decks <= 1:
        return (0, 0)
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
    if num_decks <= 1:
        return (0, 0)
    cfg = normalize_curriculum(weight=weight)
    w = min(cfg["user_deck_weight"], float(num_decks - 1))
    if num_decks <= 2 or w <= 1.0 or user_index is None \
            or not (0 <= int(user_index) < num_decks):
        return uniform_pair_indices(int(t) + 1, num_decks)
    user_index = int(user_index)
    metas = [i for i in range(num_decks) if i != user_index]
    share = w / (w + num_decks - 1)
    step = _coprime_step(len(metas))
    cycle_pairs = max(1, int((w + num_decks - 1) / 2.0 + 0.5))
    cycle = int(t) // cycle_pairs

    def slot(s: int) -> int:
        # 使用者槽位：floor((s+1)*share) > floor(s*share)
        if math.floor((s + 1) * share) > math.floor(s * share):
            return user_index
        # 主流槽位序號 = s - (s 之前的使用者槽位數)
        k = s - math.floor(s * share)
        return metas[(k * step + cycle * step) % len(metas)]

    a, b = slot(2 * int(t)), slot(2 * int(t) + 1)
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
    if not cfg["enabled"] or user_index is None or num_decks <= 2:
        return uniform_pair_indices(
            int(base_episode) if base_episode else int(ep), num_decks)
    front = curriculum_front_episodes(episodes, cfg["split"])
    if int(ep) <= front:
        return uniform_pair_indices(
            int(base_episode) if base_episode else int(ep), num_decks)
    return weighted_pair_indices(int(ep) - front - 1, num_decks,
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
    if not cfg["enabled"] or user_index is None or num_decks <= 2 \
            or cfg["user_deck_weight"] <= 1.0:
        return None
    return weighted_pair_indices(int(game_index), num_decks,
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
    episodes = max(0, int(episodes or 0))
    front = curriculum_front_episodes(episodes, cfg["split"]) \
        if cfg["enabled"] else episodes
    summary = {
        **cfg,
        "episodes": episodes,
        "num_decks": int(num_decks),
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
