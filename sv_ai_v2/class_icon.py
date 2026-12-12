"""Step 15：對手職業徽章模板比對框架。

模板放 data/class_icons/<class_id>.png（class_id 1-7：精靈/皇家/
巫師/龍族/夜魔/主教/超越者），由 diag 輸出的
data/opp_class_icon_crop.png 人工確認職業後改名放入。
Step 24: ROI 改框職業圓形圖示本身（對手中心約 x1295,y95；
我方 x330,y910），舊框為頭像整體。無模板時 belief 改依
曝光卡職業推斷（module_3），不依賴本模組。
無模板、信心不足或 margin 太小時一律回 "unknown"，不臆測。

比對方式：裁切與模板統一縮至 32x32 灰階後做正規化相關係數
（對亮度/對比差異不敏感）。僅用 numpy + PIL，不依賴 cv2。
"""
import os

import numpy as np

from config import DATA_DIR

CLASS_ICONS_DIR = os.path.join(DATA_DIR, "class_icons")
ICON_SIZE = 32
# 接受門檻：最佳相關係數與第二名 margin 皆須達標（待實機校準）
MATCH_MIN_SCORE = 0.85
MATCH_MIN_MARGIN = 0.05
VALID_CLASS_IDS = tuple(str(i) for i in range(1, 8))


def _to_gray32(img) -> np.ndarray:
    """numpy 影像（H,W[,C]，BGR/RGB 皆可）→ 32x32 灰階 float 向量。"""
    arr = np.asarray(img, dtype=float)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return np.zeros(ICON_SIZE * ICON_SIZE)
    # 區塊平均縮放（不依賴 cv2/PIL resize）
    ys = np.linspace(0, h, ICON_SIZE + 1).astype(int)
    xs = np.linspace(0, w, ICON_SIZE + 1).astype(int)
    out = np.zeros((ICON_SIZE, ICON_SIZE))
    for i in range(ICON_SIZE):
        for j in range(ICON_SIZE):
            block = arr[ys[i]:max(ys[i] + 1, ys[i + 1]),
                        xs[j]:max(xs[j] + 1, xs[j + 1])]
            out[i, j] = block.mean() if block.size else 0.0
    return out.ravel()


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """正規化相關係數 [-1, 1]；任一為常數圖回 0。"""
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def load_class_icon_templates(icons_dir: str = None) -> dict:
    """載入 data/class_icons/<class_id>.png 模板，回 {class_id: 向量}。

    目錄不存在或無有效模板回空 dict（呼叫端維持 unknown）。
    """
    icons_dir = icons_dir or CLASS_ICONS_DIR
    templates = {}
    if not os.path.isdir(icons_dir):
        return templates
    try:
        from PIL import Image
    except ImportError:
        return templates
    for class_id in VALID_CLASS_IDS:
        path = os.path.join(icons_dir, f"{class_id}.png")
        if not os.path.isfile(path):
            continue
        try:
            with Image.open(path) as im:
                arr = np.asarray(im.convert("RGB"))
        except Exception:
            continue
        if arr.size:
            templates[class_id] = _to_gray32(arr)
    return templates


def match_class_icon(crop, templates: dict,
                     min_score: float = MATCH_MIN_SCORE,
                     min_margin: float = MATCH_MIN_MARGIN) -> dict:
    """比對徽章裁切與模板。

    回 {opp_class_id, score, margin, candidates}；無模板/未達門檻
    opp_class_id 為 "unknown"（不臆測），candidates 供 diag 顯示。
    """
    result = {"opp_class_id": "unknown", "score": 0.0,
              "margin": 0.0, "candidates": []}
    if crop is None or getattr(crop, "size", 0) == 0 or not templates:
        return result
    vec = _to_gray32(crop)
    scored = sorted(
        ((cid, _correlation(vec, tpl)) for cid, tpl in templates.items()),
        key=lambda kv: kv[1], reverse=True)
    result["candidates"] = [(cid, round(s, 4)) for cid, s in scored]
    best_id, best = scored[0]
    second = scored[1][1] if len(scored) > 1 else -1.0
    result["score"] = round(best, 4)
    result["margin"] = round(best - second, 4)
    if best >= min_score and (best - second) >= min_margin:
        result["opp_class_id"] = best_id
    return result
