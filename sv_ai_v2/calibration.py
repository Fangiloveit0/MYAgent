"""Step 32：勝率校準（value -> 勝率機率的離線擬合與套用）。

背景：value head 輸出 v ∈ [-1, 1]，舊顯示直接以
p = (v + 1) / 2 換算勝率；模型過度自信（飽和）時會顯示
接近 0%/100% 的誤導數字（Step 24 只能標「未校準」）。
本模組以自我對局蒐集 (value, 最終勝負) 樣本，離線擬合
單調校準映射，顯示層改用校準後機率；搜尋內部 Q/value
完全不變，決策不受校準影響。

方法（純 Python，無 sklearn / numpy / torch 依賴）：
- Platt scaling：p = sigmoid(a * atanh(v) + b)。atanh(v)
  即 logit((v+1)/2) / 2，故 a=2、b=0 恰為恆等映射
  p=(v+1)/2；a<2 表示收縮過度自信。Newton 法擬合，
  對 (a-2, b) 加弱 L2 先驗防分離資料使 a 爆炸，並強制
  a >= 0 保證單調不遞減。
- Isotonic regression（PAVA）：分段單調映射，breakpoints
  為各區塊 (加權平均 value, 區塊勝率)，套用時線性內插、
  兩端夾值，保證單調。
- 模型選擇：5-fold 交叉驗證 Brier score（樣本帶 game_id
  時以局分組切分，避免同局相關樣本洩漏至訓練/驗證兩側；
  無 game_id 時依標籤分層、value 排序輪替切分）。
  Isotonic 參數多、易過擬合，須 CV Brier 優於 Platt 超過
  ISOTONIC_MARGIN 才選用，否則選 Platt（偏好簡單模型）。
  存檔的 brier_after / logloss_after 為 CV out-of-fold
  估計（非 in-sample，避免 isotonic 自我膨脹）。

樣本門檻（文件化決策）：n >= MIN_SAMPLES(200)、勝/敗
各 >= MIN_PER_CLASS(30)、樣本帶 game_id 時局數
>= MIN_GAMES(20)。同局多個取樣點共享同一勝負標籤、
彼此相關，有效獨立單位接近局數而非取樣點數，故除總
樣本外另設局數與每類下限；未達門檻或單一類別時拒絕
擬合（回 None、不寫檔），顯示維持「未校準」標示，
不以小樣本假裝已校準。預設蒐集 DEFAULT_GAMES(90) 局、
每 DEFAULT_SAMPLE_EVERY(10) 步取樣一點。Step37B：舊預設
60 局實測僅得 175 樣本（約 2.9 點/局，對局比預期短），
未達 MIN_SAMPLES(200) 被拒絕擬合；提高至 90 局預期約
260 點，留有餘裕。刻意不改小 sample_every 湊數：同局
取樣點彼此相關，加密取樣不增加有效獨立樣本。

視角約定（關鍵）：encode_structured_state 以 env.active
為「我方」，訓練 target z = +1 若 winner == 取樣時
active 玩家（見 module_4_brain.train_offline_v2）。故
蒐集時 value 為「當前行動玩家視角」，標籤 =
1 若該玩家最終獲勝。plan_turn_safe 顯示的 root value
同為玩家 0（我方）視角，映射可直接套用。

權重綁定：calibration.json 記錄擬合當下權重檔 sha256；
brain 載入時若權重已更換（重訓）或遺失，視校準失效、
退回未校準顯示，避免舊模型校準套用到新模型。手動
建立、無 weights_sha256 的校準檔不做此檢查。
"""
import hashlib
import json
import math
import os
import random
import time

# 樣本門檻（見檔頭說明）
MIN_SAMPLES = 200
MIN_PER_CLASS = 30
MIN_GAMES = 20
# 預設蒐集量（Step37B）：60 局實測 175 樣本 < MIN_SAMPLES
# 被拒，改 90 局（預期約 260 點）；main --games 預設與
# setup_all.bat 須與此一致（test_step37b 守門）。
DEFAULT_GAMES = 90
DEFAULT_SAMPLE_EVERY = 10
# isotonic 須以此幅度勝過 Platt 的 CV Brier 才選用
ISOTONIC_MARGIN = 0.002
CV_FOLDS = 5
_LOGLOSS_EPS = 1e-6
# Platt 先驗強度（對 (a-2, b) 的 L2 懲罰係數）
_PLATT_PRIOR = 1.0
_PLATT_A_MAX = 10.0


def _effective_min_samples(min_samples) -> int:
    """門檻下限固定 MIN_SAMPLES（Step33 S5 / Step35A）。

    None/無法解析退回 MIN_SAMPLES（不 crash）；較低值夾至
    MIN_SAMPLES，fit/reject/run/save/load/is_usable 一致，
    不允許以 min_samples=0 繞過樣本門檻套用弱校準。
    """
    try:
        return max(MIN_SAMPLES, int(min_samples))
    except (TypeError, ValueError):
        return MIN_SAMPLES


def _safe_pos_int(value, default, cap=1000000):
    # 線B22：sample_every/max_steps/games 壞值（NaN/Inf/字串）
    # 原 int() 崩潰；非正/無法解析回退預設。
    # 線B27：bool 原當 1、超大值（1e30）原使蒐集迴圈近乎
    # 無界；bool 回退預設、正值夾 cap。
    if isinstance(value, bool):
        return default
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(n, cap) if n > 0 else default


def default_calibration_path() -> str:
    """data/calibration.json（config.DATA_DIR 為準）。"""
    try:
        from config import DATA_DIR
        return os.path.join(DATA_DIR, "calibration.json")
    except Exception:
        return os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data", "calibration.json")


def _clip_value(value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(v):
        return 0.0
    return max(-1.0, min(1.0, v))


def raw_prob(value) -> float:
    """未校準映射 p = (v + 1) / 2 ∈ [0, 1]。"""
    return (_clip_value(value) + 1.0) / 2.0


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def brier_score(probs, labels) -> float:
    """Brier score：mean((p - y)^2)，越低越好。"""
    probs, labels = list(probs), list(labels)
    if not probs:
        return float("nan")
    return sum((float(p) - float(y)) ** 2
               for p, y in zip(probs, labels)) / len(probs)


def log_loss(probs, labels) -> float:
    """Log loss（p 夾至 [eps, 1-eps] 防 log(0)）。"""
    probs, labels = list(probs), list(labels)
    if not probs:
        return float("nan")
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(1.0 - _LOGLOSS_EPS, max(_LOGLOSS_EPS, float(p)))
        total += -(float(y) * math.log(p)
                   + (1.0 - float(y)) * math.log(1.0 - p))
    return total / len(probs)


def _normalize_samples(samples) -> list:
    """樣本正規化為 [(value, label, game_id|None), ...]。

    接受 (value, label) 或 (value, label, game_id)；
    value 夾至 [-1, 1]，label 須為 0/1（其餘丟棄），
    無法解析的樣本丟棄（不臆測）。
    """
    out = []
    for item in samples or []:
        try:
            value, label = item[0], item[1]
            game_id = item[2] if len(item) > 2 else None
            v = float(value)
            y = float(label)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if math.isnan(v) or y not in (0.0, 1.0):
            continue
        if game_id is not None:
            try:
                hash(game_id)
            except TypeError:
                # Step35A：unhashable game_id（list/dict）轉穩定
                # 字串鍵，_sample_gate/_fold_assignment 不 crash
                game_id = ("__unhashable__", repr(game_id))
        out.append((max(-1.0, min(1.0, v)), int(y), game_id))
    return out


def _sample_gate(norm, min_samples: int):
    """門檻檢查：回傳拒絕原因字串，通過回 None。"""
    n = len(norm)
    if n < int(min_samples):
        return f"樣本不足（n={n} < {int(min_samples)}）"
    pos = sum(y for _v, y, _g in norm)
    neg = n - pos
    if pos == 0 or neg == 0:
        return "單一類別（全勝或全敗），無法擬合校準"
    if pos < MIN_PER_CLASS or neg < MIN_PER_CLASS:
        return (f"每類樣本不足（勝 {pos} / 敗 {neg}，"
                f"各需 >= {MIN_PER_CLASS}）")
    game_ids = {g for _v, _y, g in norm if g is not None}
    if game_ids and len(game_ids) < MIN_GAMES:
        return (f"局數不足（{len(game_ids)} 局 < {MIN_GAMES}，"
                "同局樣本相關、有效樣本以局計）")
    return None


# ------------------------------------------------------------------
# Platt scaling
# ------------------------------------------------------------------

def fit_platt(samples):
    """擬合 p = sigmoid(a * atanh(v) + b)，回傳 {"a","b"}。

    單一類別或空樣本回 None。a 強制 >= 0（單調）；若無約束
    解 a < 0（value 與勝負反相關，異常），退回常數模型
    a=0、b=logit(勝率)，不產生遞減映射。
    """
    norm = _normalize_samples(samples)
    if not norm:
        return None
    pos = sum(y for _v, y, _g in norm)
    if pos == 0 or pos == len(norm):
        return None
    # 特徵 z = atanh(v)，v 夾至 +-0.999 防 atanh 爆炸
    zs = [math.atanh(max(-0.999, min(0.999, v)))
          for v, _y, _g in norm]
    ys = [y for _v, y, _g in norm]
    def objective(aa, bb):
        # 懲罰後負 log-likelihood（line search 判準）
        total = 0.5 * _PLATT_PRIOR * ((aa - 2.0) ** 2 + bb ** 2)
        for z, y in zip(zs, ys):
            p = min(1.0 - 1e-12,
                    max(1e-12, _sigmoid(aa * z + bb)))
            total += -(y * math.log(p)
                       + (1 - y) * math.log(1.0 - p))
        return total

    a, b = 2.0, 0.0  # 恆等映射起點
    current = objective(a, b)
    for _ in range(100):
        ga = _PLATT_PRIOR * (a - 2.0)
        gb = _PLATT_PRIOR * b
        haa = _PLATT_PRIOR
        hab = 0.0
        hbb = _PLATT_PRIOR
        for z, y in zip(zs, ys):
            p = _sigmoid(a * z + b)
            d = p - y
            w = max(p * (1.0 - p), 1e-12)
            ga += d * z
            gb += d
            haa += w * z * z
            hab += w * z
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-18:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        # Damped Newton：步長回溯保證目標下降。無此步時
        # 分離/反相關資料的 Newton 步會震盪不收斂。
        scale = 1.0
        improved = False
        for _halve in range(40):
            cand_a, cand_b = a - scale * da, b - scale * db
            cand = objective(cand_a, cand_b)
            if cand <= current:
                improved = True
                break
            scale *= 0.5
        if not improved:
            break
        step = max(abs(scale * da), abs(scale * db))
        a, b, current = cand_a, cand_b, cand
        if step < 1e-10:
            break
    if a < 0.0:
        rate = pos / len(norm)
        return {"a": 0.0,
                "b": math.log(rate / (1.0 - rate))}
    return {"a": min(a, _PLATT_A_MAX),
            "b": max(-10.0, min(10.0, b))}


def _platt_prob(value, params) -> float:
    v = max(-0.999, min(0.999, _clip_value(value)))
    return _sigmoid(float(params["a"]) * math.atanh(v)
                    + float(params["b"]))


# ------------------------------------------------------------------
# Isotonic regression (PAVA)
# ------------------------------------------------------------------

def fit_isotonic(samples):
    """PAVA 擬合，回傳 breakpoints [[value, prob], ...]。

    value 為區塊加權平均、prob 為區塊勝率；兩者皆單調
    不遞減且 value 嚴格遞增。單一類別/空樣本回 None。
    """
    norm = _normalize_samples(samples)
    if not norm:
        return None
    pos = sum(y for _v, y, _g in norm)
    if pos == 0 or pos == len(norm):
        return None
    # 相同 value 先聚合（權重=樣本數）
    agg = {}
    for v, y, _g in norm:
        slot = agg.setdefault(v, [0, 0])
        slot[0] += y
        slot[1] += 1
    points = sorted(agg.items())  # [(value, [pos, count]), ...]
    # PAVA：區塊 [value_sum, pos, count]，違反單調即合併
    blocks = []
    for v, (p_count, count) in points:
        blocks.append([v * count, float(p_count), float(count)])
        while len(blocks) >= 2:
            prev, cur = blocks[-2], blocks[-1]
            if prev[1] / prev[2] <= cur[1] / cur[2]:
                break
            blocks[-2:] = [[prev[0] + cur[0],
                            prev[1] + cur[1],
                            prev[2] + cur[2]]]
    breakpoints = []
    for value_sum, p_count, count in blocks:
        x = value_sum / count
        # Step33 S2：Laplace 平滑，3 筆全勝區塊不再給 p=1.0
        # 顯示 >99%（校準）；平滑後以累計最大值保單調。
        p = (p_count + 1.0) / (count + 2.0)
        if breakpoints:
            p = max(p, breakpoints[-1][1])
        if breakpoints and x <= breakpoints[-1][0]:
            # 理論上區塊平均嚴格遞增；浮點保險：合併同 x
            breakpoints[-1][1] = max(breakpoints[-1][1], p)
            continue
        breakpoints.append([x, p])
    return breakpoints


def _isotonic_prob(value, breakpoints) -> float:
    v = _clip_value(value)
    if v <= breakpoints[0][0]:
        return float(breakpoints[0][1])
    if v >= breakpoints[-1][0]:
        return float(breakpoints[-1][1])
    for i in range(1, len(breakpoints)):
        x1, p1 = breakpoints[i]
        if v <= x1:
            x0, p0 = breakpoints[i - 1]
            if x1 <= x0:
                return float(p1)
            t = (v - x0) / (x1 - x0)
            return float(p0 + t * (p1 - p0))
    return float(breakpoints[-1][1])


# ------------------------------------------------------------------
# 套用與驗證
# ------------------------------------------------------------------

def _valid_calibration(calib, min_samples: int = None) -> bool:
    """結構驗證：method/參數合法、單調、樣本數達門檻。"""
    if not isinstance(calib, dict):
        return False
    try:
        n = int(calib.get("n_samples", 0))
    except (TypeError, ValueError):
        return False
    # Step35A：load/is_usable 同受 MIN_SAMPLES 下限，
    # min_samples=0 不能繞過門檻（S5 一致性補齊）
    threshold = _effective_min_samples(min_samples)
    if n < threshold:
        return False
    method = calib.get("method")
    try:
        if method == "platt":
            params = calib.get("params") or {}
            a, b = float(params["a"]), float(params["b"])
            return (math.isfinite(a) and math.isfinite(b)
                    and 0.0 <= a <= _PLATT_A_MAX
                    and abs(b) <= 10.0)
        if method == "isotonic":
            bps = calib.get("breakpoints") or []
            if not bps:
                return False
            prev_x, prev_p = -2.0, -1.0
            for point in bps:
                x, p = float(point[0]), float(point[1])
                if not (math.isfinite(x) and math.isfinite(p)):
                    return False
                if x <= prev_x or p < prev_p:
                    return False
                if not (-1.0 <= x <= 1.0 and 0.0 <= p <= 1.0):
                    return False
                prev_x, prev_p = x, p
            return True
    except (TypeError, ValueError, KeyError, IndexError):
        return False
    return False


def is_usable_calibration(calib, min_samples: int = None) -> bool:
    """校準是否可套用於顯示（結構合法且樣本達門檻）。"""
    return _valid_calibration(calib, min_samples)


def apply_calibration(value, calib) -> float:
    """value -> 校準後勝率機率 [0, 1]（單調、夾值）。

    calib 為 None/不合法/樣本不足時退回未校準映射
    (v+1)/2，呼叫端以 is_usable_calibration 決定標示。
    """
    if not _valid_calibration(calib):
        return raw_prob(value)
    if calib["method"] == "platt":
        prob = _platt_prob(value, calib["params"])
    else:
        prob = _isotonic_prob(value, calib["breakpoints"])
    return max(0.0, min(1.0, float(prob)))


# ------------------------------------------------------------------
# 交叉驗證選模型 + 整體擬合
# ------------------------------------------------------------------

def _fold_assignment(norm, folds: int = CV_FOLDS) -> list:
    """每筆樣本的 fold 編號（確定性）。

    有 game_id：以局分組（同局同 fold），局依樣本數貪婪
    分配至目前最小 fold 平衡大小；無 game_id：依標籤
    分層、value 排序後輪替，使各 fold 分布相近。
    """
    folds = max(2, int(folds))
    assignment = [0] * len(norm)
    game_ids = [g for _v, _y, g in norm]
    if any(g is not None for g in game_ids):
        counts = {}
        for idx, g in enumerate(game_ids):
            # Step33 S6：game_id=None 逐筆視為獨立局，
            # 不全擠同一 fold 偏 CV 估計。
            key = g if g is not None else ("__none__", idx)
            counts[key] = counts.get(key, 0) + 1
        # 局數少於 folds 時降 fold 數，免空 fold
        folds = min(folds, len(counts))
        sizes = [0] * folds
        fold_of_game = {}
        for g, count in sorted(counts.items(),
                               key=lambda kv: (-kv[1], str(kv[0]))):
            target = min(range(folds), key=lambda i: sizes[i])
            fold_of_game[g] = target
            sizes[target] += count
        return [fold_of_game[g if g is not None
                              else ("__none__", idx)]
                for idx, g in enumerate(game_ids)]
    for label in (0, 1):
        idx = [i for i, (_v, y, _g) in enumerate(norm)
               if y == label]
        idx.sort(key=lambda i: norm[i][0])
        for rank, i in enumerate(idx):
            assignment[i] = rank % folds
    return assignment


def _cv_probs(norm, method: str, folds: int = CV_FOLDS) -> list:
    """out-of-fold 預測機率（與 norm 同序）。"""
    assignment = _fold_assignment(norm, folds)
    n_folds = max(assignment) + 1 if assignment else 0
    probs = [0.5] * len(norm)
    for fold in range(n_folds):
        train = [s for s, f in zip(norm, assignment) if f != fold]
        test_idx = [i for i, f in enumerate(assignment)
                    if f == fold]
        if not test_idx:
            continue
        if method == "platt":
            params = fit_platt(train)
            predict = (lambda v, p=params: _platt_prob(v, p)) \
                if params else None
        else:
            bps = fit_isotonic(train)
            predict = (lambda v, b=bps: _isotonic_prob(v, b)) \
                if bps else None
        if predict is None:
            # 訓練 fold 單一類別：以其勝率常數預測
            rate = (sum(y for _v, y, _g in train) / len(train)
                    if train else 0.5)
            predict = lambda v, r=rate: r
        for i in test_idx:
            probs[i] = predict(norm[i][0])
    return probs


def fit_calibration(samples, min_samples: int = MIN_SAMPLES,
                    method: str = "auto"):
    """擬合校準，回傳 calib dict；門檻未過回 None（不寫檔）。

    method: "auto"（CV Brier 選 Platt/isotonic，isotonic
    須贏超過 ISOTONIC_MARGIN）、"platt"、"isotonic"。
    brier_after/logloss_after 為 CV out-of-fold 估計；
    另存 in-sample 值供對照（*_insample）。
    """
    # Step33 S5：門檻下限固定 MIN_SAMPLES，fit/save/load 一致，
    # 不允許以較低 min_samples 擬合出存不下/顯示門檻不一致的校準。
    min_samples = _effective_min_samples(min_samples)
    norm = _normalize_samples(samples)
    if _sample_gate(norm, min_samples) is not None:
        return None
    values = [v for v, _y, _g in norm]
    labels = [y for _v, y, _g in norm]
    raw = [raw_prob(v) for v in values]

    candidates = {}
    if method in ("auto", "platt"):
        params = fit_platt(norm)
        if params is not None:
            candidates["platt"] = (
                {"params": params},
                _cv_probs(norm, "platt"),
                [_platt_prob(v, params) for v in values])
    if method in ("auto", "isotonic"):
        bps = fit_isotonic(norm)
        if bps is not None:
            candidates["isotonic"] = (
                {"breakpoints": bps},
                _cv_probs(norm, "isotonic"),
                [_isotonic_prob(v, bps) for v in values])
    if not candidates:
        return None

    if method == "auto" and len(candidates) == 2:
        platt_brier = brier_score(candidates["platt"][1], labels)
        iso_brier = brier_score(candidates["isotonic"][1], labels)
        chosen = "isotonic" if iso_brier < platt_brier \
            - ISOTONIC_MARGIN else "platt"
    else:
        chosen = next(iter(candidates))
    payload, cv_probs, insample_probs = candidates[chosen]
    game_ids = {g for _v, _y, g in norm if g is not None}
    calib = {
        "method": chosen,
        **payload,
        "n_samples": len(norm),
        "n_games": len(game_ids) if game_ids else None,
        "n_pos": sum(labels),
        "n_neg": len(labels) - sum(labels),
        "brier_before": round(brier_score(raw, labels), 6),
        "brier_after": round(brier_score(cv_probs, labels), 6),
        "brier_after_insample": round(
            brier_score(insample_probs, labels), 6),
        "logloss_before": round(log_loss(raw, labels), 6),
        "logloss_after": round(log_loss(cv_probs, labels), 6),
        "value_range": [min(values), max(values)],
        "fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "min_samples": int(min_samples),
    }
    # 候選模型 CV Brier 一併記錄，選模可稽核
    calib["cv_brier"] = {
        name: round(brier_score(data[1], labels), 6)
        for name, data in candidates.items()}
    return calib


def calibration_reject_reason(samples,
                              min_samples: int = MIN_SAMPLES):
    """擬合被拒原因（通過回 None），供 CLI 印中文提示。"""
    return _sample_gate(_normalize_samples(samples),
                        _effective_min_samples(min_samples))


# ------------------------------------------------------------------
# 存 / 讀
# ------------------------------------------------------------------

def save_calibration(calib, path: str = None):
    """存 calibration.json（原子寫入）；不合法回 None 不寫檔。"""
    if not _valid_calibration(calib):
        return None
    path = path or default_calibration_path()
    from io_utils import atomic_write_json  # Step36 共用原子寫入
    return atomic_write_json(path, calib)


def load_calibration(path: str = None,
                     min_samples: int = None):
    """讀 calibration.json；不存在/損壞/樣本不足回 None。"""
    path = path or default_calibration_path()
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            calib = json.load(f)
    except (OSError, ValueError):
        return None
    if not _valid_calibration(calib, min_samples):
        return None
    return calib


def weights_sha256(path: str = None):
    """權重檔 sha256（不存在回 None），校準綁定用。"""
    if path is None:
        try:
            from config import MODEL_WEIGHTS_PATH
            path = MODEL_WEIGHTS_PATH
        except Exception:
            return None
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def calibration_matches_weights(calib, weights_path: str = None) -> bool:
    """校準的權重綁定是否仍成立。

    無 weights_sha256（手動校準檔）視為成立；有綁定但
    權重遺失或 hash 不符（已重訓）視為失效。
    """
    if not calib:
        return False
    bound = calib.get("weights_sha256")
    if not bound:
        return True
    return weights_sha256(weights_path) == bound


# ------------------------------------------------------------------
# 自我對局蒐集（evaluator / env 可注入，stub 環境可測）
# ------------------------------------------------------------------

def _greedy_action(env, logits) -> int:
    """合法動作中 logits 最大者（同分取小索引）；無合法回 158。"""
    mask = env.get_legal_mask()
    best_action, best_score = 158, None
    for action in range(len(mask)):
        if mask[action] <= 0:
            continue
        try:
            score = float(logits[action])
        except (TypeError, ValueError, IndexError):
            continue
        if not math.isfinite(score):
            continue  # 線B22：NaN logits 原使首個合法動作恆勝
        if best_score is None or score > best_score:
            best_action, best_score = action, score
    return best_action


def collect_from_game(env, evaluator, db=None, policy=None,
                      sample_every: int = DEFAULT_SAMPLE_EVERY,
                      max_steps: int = 1000,
                      max_samples_per_game: int = None) -> list:
    """單局自我對局蒐集 [(value, label), ...]。

    每 sample_every 步（行動前）以 evaluator 評估當前
    狀態，value 為 env.active 視角；對局結束後 label =
    取樣玩家是否獲勝。和局/步數上限未分勝負整局丟棄
    （標籤未知不臆測）。policy(env, player)->action 未
    提供時以 evaluator logits 貪婪選動作（與 train_eval
    貪婪評估一致，且取樣步共用同一次評估不重複推論）。
    """
    sample_every = _safe_pos_int(
        sample_every, DEFAULT_SAMPLE_EVERY, cap=10000)
    max_steps = _safe_pos_int(max_steps, 1000, cap=10000)
    if max_samples_per_game is not None:
        max_samples_per_game = _safe_pos_int(
            max_samples_per_game, 0, cap=100000) or None
    pending = []  # [(value, player), ...]
    steps = 0
    while not env.done and steps < max_steps:
        player = env.active
        if player not in (0, 1) or isinstance(player, bool):
            return []  # 線B27：active 壞值原標籤全 0 污染校準
        sampling = (steps % sample_every == 0 and (
            max_samples_per_game is None
            or len(pending) < max_samples_per_game))
        action = None
        if sampling or policy is None:
            try:
                logits, values = evaluator(
                    [env.encode_structured_state(db)])
                _logits0, _value0 = logits[0], values[0]
            except Exception:
                return []  # 線B27：evaluator 壞回傳原崩潰整批蒐集
            if sampling:
                pending.append((_clip_value(_value0), player))
            if policy is None:
                action = _greedy_action(env, _logits0)
        if action is None:
            try:
                _a = policy(env, player)
                action = 158 if isinstance(_a, bool) else int(_a)
            except Exception:
                action = 158  # 線B27：policy 回 NaN/None/字串原崩潰
        try:
            _stepped = env.step(action)
        except Exception:
            return []
        if not _stepped:
            # 非法動作強制結束回合避免死循環（同 train_eval）
            try:
                if not env.step(158):
                    break
            except Exception:
                return []
        steps += 1
    if not env.done or env.winner not in (0, 1):
        return []
    return [(value, 1 if env.winner == player else 0)
            for value, player in pending]


def collect_self_play_samples(decks, evaluator, db=None,
                              games: int = DEFAULT_GAMES,
                              sample_every: int = DEFAULT_SAMPLE_EVERY,
                              seed: int = None,
                              env_factory=None, policy=None,
                              max_steps: int = 1000,
                              progress_fn=None) -> list:
    """多局自我對局蒐集 [(value, label, game_id), ...]。

    構築配對輪替 (i%n, (i+1)%n)、先後手逐局交替（同
    train_eval.evaluate_policies）；env_factory(deck0,
    deck1)->env 可注入假環境，預設 SVHeadlessEnv（延遲
    import，stub 測試不需 simulator/torch）。同模型雙邊
    貪婪對局，兩位玩家的視角樣本皆蒐集。
    """
    games = _safe_pos_int(games, 0, cap=100000)
    # 線B27：decks 字串原逐字元當牌組、含非序列牌組原崩潰
    decks = [list(d) for d in decks
             if isinstance(d, (list, tuple))] \
        if isinstance(decks, (list, tuple)) else []
    if not decks or games <= 0:
        return []
    if env_factory is None:
        from module_2_simulator import SVHeadlessEnv
        env_factory = lambda d0, d1: SVHeadlessEnv(  # noqa: E731
            list(d0), list(d1))
    try:
        rng = random.Random(seed)
    except Exception:
        rng = random.Random()  # 線B27：不可雜湊 seed 原崩潰
    samples = []
    for g in range(games):
        i0 = g % len(decks)
        i1 = (g + 1) % len(decks) if len(decks) > 1 else i0
        deck_first, deck_second = (decks[i0], decks[i1]) \
            if g % 2 == 0 else (decks[i1], decks[i0])
        # SVHeadlessEnv 以全域 random 洗牌；seed 固定可重現
        state = random.getstate()
        random.seed(rng.randrange(2 ** 31))
        try:
            env = env_factory(list(deck_first), list(deck_second))
        except Exception:
            continue  # 線B27：單局建立失敗原整批樣本全失
        finally:
            random.setstate(state)
        try:
            game_samples = collect_from_game(
                env, evaluator, db=db, policy=policy,
                sample_every=sample_every, max_steps=max_steps)
        except Exception:
            game_samples = []
        samples.extend((v, y, g) for v, y in game_samples)
        if progress_fn is not None:
            try:
                progress_fn(g + 1, games, len(samples))
            except Exception:
                pass  # 線B27：進度回報失敗不丟已蒐集樣本
    return samples


def _build_real_setup(db, weights_path: str = None):
    """真實環境：db / 構築 / evaluator / 權重路徑（延遲 import）。

    構築來源與 train 一致（meta_archetypes + 使用者牌組，
    不足 2 套退回隨機牌組）。無權重檔時回傳錯誤訊息：
    校準隨機初始化模型無意義且重訓後即失效，不假裝。
    回傳 (db, decks, evaluator, weights_path, error, digest)。
    digest 在載入模型當下計算（Step33 S3），蒐集期間權重檔
    被平行重訓覆寫也不會綁錯；digest 為 None 視失敗。
    Step35A：weights_path 可指定（原 run_calibration 傳入
    會被忽略、默默改用預設權重）；權重載入失敗（損壞/
    維度不符）直接中止，不校準隨機模型再綁 digest。
    """
    from config import MODEL_WEIGHTS_PATH
    weights_path = weights_path or MODEL_WEIGHTS_PATH
    if not os.path.exists(weights_path):
        return (db, None, None, weights_path,
                f"找不到模型權重 {weights_path}，"
                "請先訓練：python main.py --mode train "
                "--episodes 500，再執行校準。", None)
    if db is None:
        from module_1_database import CardDatabase
        db = CardDatabase()
    if not getattr(db, "cards", None):
        db.create_starter_seed()
    from module_4_brain import (SVAlphaNetV2, _load_weights,
                                build_random_decks,
                                load_archetype_decks, load_user_deck,
                                make_torch_evaluator)
    import torch
    decks, warnings = load_archetype_decks(db)
    for w in warnings:
        print(f"[Calibrate] 構築警告：{w}")
    user_deck, user_warns = load_user_deck(db)
    for w in user_warns:
        print(f"[Calibrate] 構築警告：{w}")
    if user_deck:
        decks = [user_deck] + decks
    if len(decks) < 2:
        decks = build_random_decks(db, num_decks=10)
        if user_deck:
            decks = [user_deck] + decks
    if not decks:
        return (db, None, None, weights_path,
                "卡池為空，無法蒐集校準樣本（請先 --mode crawl）。",
                None)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    # Step33 S3：載入前先算 sha（載入的即此檔內容）；
    # 算不出（檔案競態消失）直接失敗，不產生無綁定校準。
    digest = weights_sha256(weights_path)
    if not digest:
        return (db, None, None, weights_path,
                "模型權重讀取失敗，無法綁定校準；請確認權重檔"
                "存在且未被其他程序占用後重跑。", None)
    model = SVAlphaNetV2().to(device)
    if not _load_weights(model, weights_path, device):
        # Step35A：損壞/舊維度權重載入失敗時模型是隨機初始化，
        # 校準它再綁 digest 會產生誤導校準（日後權重修復/
        # 環境改變載入成功時被套用），必須中止不蒐集。
        return (db, None, None, weights_path,
                "模型權重載入失敗（檔案損壞或維度不符），"
                "不校準隨機模型；請重新訓練後再執行校準。", None)
    model.eval()
    return (db, decks, make_torch_evaluator(model, device),
            weights_path, None, digest)


def run_calibration(games: int = DEFAULT_GAMES,
                    sample_every: int = DEFAULT_SAMPLE_EVERY,
                    seed: int = None, path: str = None,
                    evaluator=None, db=None, decks=None,
                    env_factory=None, policy=None,
                    min_samples: int = MIN_SAMPLES,
                    weights_path: str = None,
                    print_fn=print) -> dict:
    """蒐集 -> 擬合 -> 存檔，印 Brier 前後與樣本數。

    evaluator/db/decks/env_factory/policy 可注入供測試；
    全未注入時走真實模型與構築（見 _build_real_setup）。
    回傳 {ok, reason, n_samples, n_games, calib, path}；
    樣本不足/單一類別時 ok=False 且不寫檔（既有校準檔
    保留不動）。
    """
    real_weights = weights_path
    # 注入模式：weights_path 有給就蒐集前先算 digest；
    # 算不出則中止（不存無綁定校準，Step33 S3）。
    pre_digest = weights_sha256(real_weights) \
        if real_weights else None
    if evaluator is None:
        db, real_decks, evaluator, real_weights, error, \
            pre_digest = _build_real_setup(db)
        if error:
            print_fn(f"[Calibrate] {error}")
            return {"ok": False, "reason": error,
                    "n_samples": 0, "n_games": 0,
                    "calib": None, "path": None}
        if decks is None:
            decks = real_decks

    def _progress(done, total, n):
        if done == total or done % 10 == 0:
            print_fn(f"[Calibrate] 自我對局 {done}/{total} 局，"
                     f"累計樣本 {n}")

    samples = collect_self_play_samples(
        decks, evaluator, db=db, games=games,
        sample_every=sample_every, seed=seed,
        env_factory=env_factory, policy=policy,
        progress_fn=_progress)
    norm = _normalize_samples(samples)
    n_games = len({g for _v, _y, g in norm if g is not None})
    reason = _sample_gate(norm, _effective_min_samples(min_samples))
    if reason is not None:
        print_fn(f"[Calibrate] 拒絕擬合：{reason}。"
                 "請增加 --games 後重跑；顯示維持未校準。")
        return {"ok": False, "reason": reason,
                "n_samples": len(norm), "n_games": n_games,
                "calib": None, "path": None}
    calib = fit_calibration(samples, min_samples=min_samples)
    if calib is None:
        reason = "擬合失敗（樣本分布異常）"
        print_fn(f"[Calibrate] {reason}；顯示維持未校準。")
        return {"ok": False, "reason": reason,
                "n_samples": len(norm), "n_games": n_games,
                "calib": None, "path": None}
    if real_weights:
        if not pre_digest:
            reason = ("權重 sha256 計算失敗，校準不存檔"
                      "（避免無綁定校準套用到任意權重）")
            print_fn(f"[Calibrate] {reason}。")
            return {"ok": False, "reason": reason,
                    "n_samples": len(norm), "n_games": n_games,
                    "calib": calib, "path": None}
        calib["weights_sha256"] = pre_digest
        calib["weights_path"] = os.path.basename(real_weights)
    saved = save_calibration(calib, path)
    if saved is None:
        reason = "校準存檔失敗（參數驗證未過）"
        print_fn(f"[Calibrate] {reason}。")
        return {"ok": False, "reason": reason,
                "n_samples": len(norm), "n_games": n_games,
                "calib": calib, "path": None}
    print_fn(
        f"[Calibrate] 完成：{calib['n_games']} 局、"
        f"樣本 n={calib['n_samples']}"
        f"（勝 {calib['n_pos']} / 敗 {calib['n_neg']}），"
        f"方法 {calib['method']}，"
        f"Brier {calib['brier_before']:.4f} -> "
        f"{calib['brier_after']:.4f}（CV），"
        f"logloss {calib['logloss_before']:.4f} -> "
        f"{calib['logloss_after']:.4f}（CV）")
    print_fn(f"[Calibrate] 已存 {saved}；live 顯示將標示"
             f"「校準 n={calib['n_samples']}，"
             f"自我對局{calib['n_games']}局」"
             "（重訓更換權重後校準自動失效，需重跑本模式）。")
    return {"ok": True, "reason": None,
            "n_samples": calib["n_samples"],
            "n_games": calib["n_games"],
            "calib": calib, "path": saved}
