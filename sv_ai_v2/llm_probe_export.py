"""LLM oracle 探針局面匯出（唯讀、零訓練語意）。

啟用：SV_LLM_PROBE_EXPORT=<jsonl 路徑>，可選
SV_LLM_PROBE_PER_STRATUM=<每層上限，預設 50>。
未設定時 maybe_export_position 直接回 False，不耗 RNG、
不改 env/pi/action。分層：near_lethal / evolve / hold /
general，優先序同列順序。公開局面給 LLM；env_pickle_b64
僅供離線 rollout 重建，不進 LLM prompt。
"""
import base64
import json
import os
import pickle

STRATA = ("near_lethal", "evolve", "hold", "general")
_counts_cache = {}


def _per_stratum():
    try:
        return max(0, int(os.environ.get(
            "SV_LLM_PROBE_PER_STRATUM", "50")))
    except ValueError:
        return 50


def _counts(path):
    if path not in _counts_cache:
        counts = {s: 0 for s in STRATA}
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        s = json.loads(line).get("stratum")
                    except Exception:
                        continue
                    if s in counts:
                        counts[s] += 1
        except OSError:
            pass
        _counts_cache[path] = counts
    return _counts_cache[path]


def classify_stratum(env, actor, legal, lethal_line=None):
    opp = 1 - actor
    board_atk = sum(max(0, int(getattr(f, "atk", 0) or 0))
                    for f in env.boards[actor][:5]
                    if getattr(f, "hp", 0) > 0)
    if lethal_line or board_atk >= int(env.hp[opp]) - 2:
        return "near_lethal"
    if any(117 <= a <= 126 for a in legal):
        return "evolve"
    for c in env.hands[actor]:
        if not isinstance(c, dict):
            continue
        eff = c.get("effects") or {}
        text = str(c.get("skill_text") or c.get("raw_text") or "")
        if (eff.get("fusion") or eff.get("spellboost")
                or "融合" in text or "增幅" in text):
            return "hold"
    return "general"


def _card_view(card):
    if not isinstance(card, dict):
        return {"name": str(card)}
    keys = ("card_id", "id", "name", "cost", "atk", "hp", "life",
            "type", "class_id", "keywords", "skill_text",
            "evo_skill_text", "raw_text", "spellboost_count")
    return {k: card[k] for k in keys if card.get(k) not in (None, "")}


def _board_view(env, side):
    out = []
    for f in env.boards[side][:5]:
        view = _card_view(getattr(f, "card_data", {}) or {})
        view.update({
            "name": getattr(f, "name", view.get("name", "")),
            "atk": int(getattr(f, "atk", 0) or 0),
            "hp": int(getattr(f, "hp", 0) or 0),
            "max_hp": int(getattr(f, "max_hp", 0) or 0),
            "ward": bool(getattr(f, "ward", False)),
            "can_attack": bool(getattr(f, "can_attack", False)),
            "can_face": bool(getattr(f, "can_face", False)),
            "evolved": bool(getattr(f, "evolved", False)),
            "super_evolved": bool(
                getattr(f, "super_evolved", False)),
            "silenced": bool(getattr(f, "silenced", False)),
        })
        out.append(view)
    return out


def _emblem_view(env, side):
    out = []
    for e in getattr(env, "emblems", [[], []])[side]:
        if isinstance(e, dict):
            out.append({k: e[k] for k in
                        ("name", "is_faith", "faith_count", "count")
                        if e.get(k) not in (None, "")})
        else:
            out.append({"name": str(e)})
    return out


def build_record(env, actor, mask, logits, pi, action,
                 lethal_line=None, meta=None):
    legal = [int(a) for a in range(len(mask)) if mask[a] > 0]
    opp = 1 - actor
    argmax = max(legal, key=lambda a: float(logits[a])) if legal else None
    actions = []
    for a in legal:
        try:
            label = env.describe_action(a).get("label", str(a))
        except Exception:
            label = str(a)
        actions.append({"action": a, "label": label,
                        "pi": float(pi[a]) if a < len(pi) else 0.0,
                        "logit": float(logits[a])})
    return {
        "schema": 1,
        "stratum": classify_stratum(env, actor, legal, lethal_line),
        "turn": int(getattr(env, "turn", 0) or 0),
        "actor": int(actor),
        "first_player": int(getattr(env, "first_player", 0) or 0),
        "hp": [int(env.hp[actor]), int(env.hp[opp])],
        "pp": [int(env.cur_pp[actor]), int(env.max_pp[actor])],
        "ep": int(env.ep[actor]), "sep": int(env.sep[actor]),
        "extra_pp_used": bool(env.extra_pp_used[actor]),
        "player_class": [int(env.player_class[actor]),
                         int(env.player_class[opp])],
        "hand": [_card_view(c) for c in env.hands[actor]],
        "opp_hand_count": len(env.hands[opp]),
        "board": _board_view(env, actor),
        "opp_board": _board_view(env, opp),
        "graveyard": [int(env.graveyard[actor]),
                      int(env.graveyard[opp])],
        "emblems": _emblem_view(env, actor),
        "opp_emblems": _emblem_view(env, opp),
        "deck_counts": [len(env.decks[actor]), len(env.decks[opp])],
        "legal_actions": actions,
        "model_argmax": argmax,
        "model_action": int(action),
        "lethal_line": list(lethal_line) if lethal_line else None,
        "meta": meta or {},
        "env_pickle_b64": base64.b64encode(
            pickle.dumps(env.clone())).decode("ascii"),
    }


def maybe_export_position(env, actor, mask, logits, pi, action,
                          lethal_line=None, meta=None):
    path = (os.environ.get("SV_LLM_PROBE_EXPORT") or "").strip()
    if not path:
        return False
    legal = [a for a in range(len(mask)) if mask[a] > 0]
    if len(legal) < 2:
        return False
    stratum = classify_stratum(env, actor, legal, lethal_line)
    counts = _counts(path)
    if counts[stratum] >= _per_stratum():
        return False
    record = build_record(env, actor, mask, logits, pi, action,
                          lethal_line=lethal_line, meta=meta)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    counts[stratum] += 1
    return True
