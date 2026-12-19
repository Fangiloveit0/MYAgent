# -*- coding: utf-8 -*-
"""Step357 card_id 詞彙（Nai 2026-12-19 核准契約
246/47/24+ID19）。

凍結檔 card_vocab.json：0=padding（空格）、1=unknown
（認不出／不在 vocab／被遮蔽）、其餘 append-only，
新卡只往後加、永不重編號。來源（此環境無 cards.json）：
repo 內 effect_overrides.json 的 card_ids 與其文字引用的
衍生物/相關 id、程式碼引用的官方 id（token_stats 等），
以 ^(10|11|90)\\d{6}$ 篩、排除 placeholder
10000000/90000000；實數落檔於 json 的 source_counts，
不估。cards.json 在場時 generate_vocab(cards=...) 可把
卡池 id 以 append-only 併入（既有編號不動）。
checkpoint vocab hash：vocab_hash() 對有序 id 清單取
sha256 前 16 碼，存檔/載入比對見 module_4_brain。
"""
import hashlib
import json
import os
import re

PAD_IDX = 0
UNKNOWN_IDX = 1
CARD_ID_DIM = 16
ID_SLOTS = 19  # hand9 + my_board5 + opp_board5
_ID_RE = re.compile(r"\b(?:10|11|90)\d{6}\b")
_PLACEHOLDERS = {"10000000", "90000000"}
_HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.join(_HERE, "card_vocab.json")
_cache = None


def _collect_repo_ids(base_dir=None):
    """掃 repo 內資料回 (ids set, names dict, counts dict)。"""
    base = base_dir or _HERE
    ids, names, counts = set(), {}, {}
    ov_path = os.path.join(base, "effect_overrides.json")
    try:
        with open(ov_path, encoding="utf-8") as f:
            text = f.read()
        data = json.loads(text)
    except (OSError, ValueError):
        text, data = "", {}
    for entry in data.get("overrides") or []:
        if not isinstance(entry, dict):
            continue
        entry_ids = [str(x) for x in entry.get("card_ids") or []]
        for cid in entry_ids:
            if _ID_RE.fullmatch(cid):
                ids.add(cid)
        if entry_ids and _ID_RE.fullmatch(entry_ids[0]):
            for name in entry.get("names") or []:
                if isinstance(name, str) and name.strip():
                    names.setdefault(name.strip(), entry_ids[0])
    counts["effect_overrides_card_ids"] = len(ids)
    referenced = {x for x in _ID_RE.findall(text)
                  if x not in _PLACEHOLDERS}
    counts["effect_overrides_referenced"] = len(referenced - ids)
    ids |= referenced
    py_ids = set()
    try:
        for name in sorted(os.listdir(base)):
            if name.endswith(".py") and name != "card_vocab.py":
                with open(os.path.join(base, name),
                          encoding="utf-8", errors="ignore") as f:
                    py_ids |= {x for x in _ID_RE.findall(f.read())
                               if x not in _PLACEHOLDERS}
    except OSError:
        pass
    counts["py_referenced_new"] = len(py_ids - ids)
    ids |= py_ids
    return ids, names, counts


def generate_vocab(existing=None, cards=None, base_dir=None):
    """產生/擴充 vocab dict（append-only 純函式）。

    existing 為既有 vocab dict 時其編號原樣保留，新 id
    排序後往後加；cards 為 cards.json 形狀（dict 或 list）
    時併入卡池 id（本機真卡池，含衍生物）。
    """
    ids, names, counts = _collect_repo_ids(base_dir)
    if cards:
        card_ids = set()
        items = cards.items() if isinstance(cards, dict) \
            else [(None, c) for c in cards]
        for key, card in items:
            cid = None
            if isinstance(card, dict):
                cid = card.get("id") or card.get("card_id") or key
            elif key is not None:
                cid = key
            cid = str(cid or "").strip()
            if _ID_RE.fullmatch(cid):
                card_ids.add(cid)
                if isinstance(card, dict) and card.get("name"):
                    names.setdefault(str(card["name"]).strip(), cid)
        counts["cards_json_new"] = len(card_ids - ids)
        ids |= card_ids
    mapping = {}
    if isinstance(existing, dict):
        for cid, idx in (existing.get("mapping") or {}).items():
            if isinstance(idx, int) and idx >= 2:
                mapping[str(cid)] = idx
        for name, cid in (existing.get("names") or {}).items():
            names.setdefault(name, cid)
    next_idx = max(mapping.values(), default=1) + 1
    for cid in sorted(ids - set(mapping)):
        mapping[cid] = next_idx
        next_idx += 1
    ordered = [cid for cid, _ in sorted(
        mapping.items(), key=lambda kv: kv[1])]
    return {
        "version": 1,
        "pad_idx": PAD_IDX,
        "unknown_idx": UNKNOWN_IDX,
        "vocab_size": next_idx,
        "card_count": len(mapping),
        "source_counts": counts,
        "hash": vocab_hash(ordered),
        "mapping": mapping,
        "names": {k: v for k, v in sorted(names.items())
                  if v in mapping},
    }


def vocab_hash(ordered_ids=None):
    if ordered_ids is None:
        ordered_ids = load_vocab()["ordered"]
    payload = "\n".join(str(x) for x in ordered_ids)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _cards_candidates():
    out = []
    env = (os.environ.get("SV_CARDS_JSON") or "").strip()
    if env:
        out.append(env)
    data_dir = (os.environ.get("SV_DATA_DIR") or "").strip()
    if data_dir:
        out.append(os.path.join(data_dir, "cards.json"))
    out.append(os.path.join(_HERE, "data", "cards.json"))
    return out


def expand_vocab_from_cards(cards_path=None, vocab_path=None):
    """Step358：本機 cards.json 全卡池 append-only 併入
    凍結 vocab 並落檔。Step357 vocab 只掃 repo 覆寫/
    引用（544 張），無覆寫的卡池卡全 OOV，實測
    unknown 率 9-11% 超 5% 門檻。回新增數；無卡檔/
    無新卡回 0，既有編號永不動。"""
    global _cache
    vpath = vocab_path or VOCAB_PATH
    try:
        with open(vpath, encoding="utf-8") as f:
            existing = json.load(f)
    except (OSError, ValueError):
        existing = None
    cards = None
    for cand in ([cards_path] if cards_path
                 else _cards_candidates()):
        try:
            with open(cand, encoding="utf-8") as f:
                cards = json.load(f)
            break
        except (OSError, ValueError):
            continue
    if not cards:
        return 0
    out = generate_vocab(existing=existing, cards=cards)
    before = len((existing or {}).get("mapping") or {})
    added = out["card_count"] - before
    if added <= 0:
        return 0
    tmp = vpath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, vpath)
    _cache = None
    return added


def load_vocab(path=None):
    """讀凍結檔（快取）；缺檔/損壞回最小 vocab（只 pad/
    unknown）並標 ok=False，不捏造編號。"""
    global _cache
    if path is None and _cache is not None:
        return _cache
    if path is None and not os.environ.get(
            "SV_CARD_VOCAB_NO_EXPAND"):
        try:
            expand_vocab_from_cards()
        except Exception:
            pass  # 擴充失敗用既有 vocab，unknown 率會報警
    result = {"ok": False, "mapping": {}, "names": {},
              "vocab_size": 2, "card_count": 0, "ordered": [],
              "hash": vocab_hash([])}
    try:
        with open(path or VOCAB_PATH, encoding="utf-8") as f:
            data = json.load(f)
        mapping = {str(k): int(v) for k, v in
                   (data.get("mapping") or {}).items()
                   if isinstance(v, int) and v >= 2}
        ordered = [cid for cid, _ in sorted(
            mapping.items(), key=lambda kv: kv[1])]
        result = {
            "ok": bool(mapping),
            "mapping": mapping,
            "names": {str(k): str(v) for k, v in
                      (data.get("names") or {}).items()},
            "vocab_size": max(mapping.values(), default=1) + 1,
            "card_count": len(mapping),
            "ordered": ordered,
            "hash": vocab_hash(ordered),
            "stored_hash": data.get("hash"),
        }
    except (OSError, ValueError, TypeError):
        pass
    if path is None:
        _cache = result
    return result


def card_index(card, vocab=None):
    """卡 dict -> vocab index；認不出/低信心回 UNKNOWN。

    順序：id/card_id 在 vocab -> original_card_id（進化
    形態共用本體）-> 卡名對照（token 無 id 時）。
    live 感知 id_confidence=low 一律 unknown 不猜。
    """
    if not isinstance(card, dict):
        return UNKNOWN_IDX
    if str(card.get("id_confidence") or "").strip() == "low":
        return UNKNOWN_IDX
    vocab = vocab or load_vocab()
    mapping = vocab["mapping"]
    for key in ("id", "card_id", "original_card_id"):
        cid = str(card.get(key) or "").strip()
        if cid in mapping:
            return mapping[cid]
    name = str(card.get("name") or "").strip()
    cid = vocab["names"].get(name)
    if cid in mapping:
        return mapping[cid]
    return UNKNOWN_IDX


def mask_card_ids(ids, enabled, rng=None,
                  item_dropout=0.0, sample_dropout=0.0):
    """訓練讀取遮蔽（numpy，純函式）：enabled=False 全遮
    unknown（空格 pad 不動）；enabled 時混合 dropout——
    逐樣本 sample_dropout 整批遮＋逐 item iid
    item_dropout。ids (...,19) int，回新陣列不改輸入。"""
    import numpy as np
    out = np.array(ids, dtype=np.int64, copy=True)
    present = out > 0
    if not enabled:
        out[present] = UNKNOWN_IDX
        return out
    if rng is None or (item_dropout <= 0 and sample_dropout <= 0):
        return out
    if sample_dropout > 0 and out.ndim >= 2:
        flat = out.reshape(-1, out.shape[-1])
        whole = rng.random(flat.shape[0]) < sample_dropout
        flat[whole] = np.where(flat[whole] > 0,
                                UNKNOWN_IDX, flat[whole])
        out = flat.reshape(out.shape)
        present = out > 0
    if item_dropout > 0:
        drop = (rng.random(out.shape) < item_dropout) & present
        out[drop] = UNKNOWN_IDX
    return out


def unknown_rate(ids):
    """present 槽（id>0）中 unknown 佔比；無 present 回 None。"""
    import numpy as np
    arr = np.asarray(ids)
    present = int((arr > 0).sum())
    if present == 0:
        return None
    return round(float((arr == UNKNOWN_IDX).sum()) / present, 4)


if __name__ == "__main__":
    vocab = generate_vocab()
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=1,
                  sort_keys=False)
        f.write("\n")
    print(f"card_vocab: cards={vocab['card_count']} "
          f"vocab_size={vocab['vocab_size']} "
          f"hash={vocab['hash']} counts={vocab['source_counts']}")
