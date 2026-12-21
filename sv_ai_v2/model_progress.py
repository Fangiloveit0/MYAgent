# -*- coding: utf-8 -*-
"""線KO255：模型訓練進度驗證（固定 seed 基準評估）。

Nai 要求建立驗證目前模型訓練進度的方法，不要只看沙盒 CR
（對手與牌組一直在變，不可比）。本模組提供可重現的基準：

- 固定 seed（BENCH_SEED）、14 套主流牌組確定性輪替配對，
  同一配對連打兩局交換先後手，牌組強弱與先手優勢不混淆。
- 對手三種：隨機合法動作、啟發式貪婪（一步前瞻）、
  對手快照模型（預設 model_backups 最新備份，可由下拉選單
  指定任一舊模型、也可選不比；沒有備份明示跳過，可用
  freeze_snapshot 先凍結目前模型供日後比對）。被評估主體
  預設現役模型，亦可指定任一備份模型。
- 每對手局數可選（預設 200），三對手共用同一 seed 序列
  （paired 比較，洗牌/效果隨機一致）。
- Step346：collect_outcomes=True 時逐局保留 outcome＋配對鍵
  （局號/game_seed/雙方牌組索引/先後攻），供雙臂 discordant
  m 配對判讀；歷史檔不存逐局（避免 jsonl 膨脹）。
- 指標：勝-敗-和、勝率（和局計 0.5）、95% Wilson 信賴區間、
  和局率、平均回合、先攻/後攻勝率。
- 結果 append 至 data/model_progress_history.jsonl，含模型
  指紋/時間、buffer 樣本數、train_state 步數；與上次紀錄
  比對進度分（vs 隨機+vs 啟發式平均，vs 快照不入進度分，
  因快照本身會換）給判讀：進步/停滯/退步/首次基準。
- 判讀優先序：模型指紋與上次相同 -> 停滯（模型未更新）；
  有 vs 快照且 95%CI 完全在 50% 上/下 -> 進步/退步；
  否則看進度分與上次差（>=+3pp 進步、<=-3pp 退步）。

後端與 UI 分離、policy 可注入：無 torch 環境可用假模型/
隨機 policy 驗證管線（tests/test_line_ko255.py）。
契約 ACTION246/GLOBAL32/ITEM24 未動。
"""
import json
import math
import os
import random
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
    from config import data_rel as _data_rel
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    def _data_rel(*parts):
        return os.path.join("data", *parts)

BENCH_SEED = 20261215
DEFAULT_GAMES = 200


def bench_seed():
    """實際 bench seed（Step364 旋鈕 SV_BENCH_SEED）。

    固定考卷跨臂重用有 winner's curse，贏家確認須換
    新 seed 區塊重跑評估。env 未設/壞值（非整數、負數）
    回退 BENCH_SEED，預設行為與舊版逐字相同；顯式傳入
    seed 的呼叫端不受 env 影響。"""
    raw = os.environ.get("SV_BENCH_SEED")
    if raw is None or not str(raw).strip():
        return BENCH_SEED
    try:
        value = int(str(raw).strip())
    except ValueError:
        return BENCH_SEED
    return value if value >= 0 else BENCH_SEED
MAX_BENCH_STEPS = 1000
HISTORY_REL = _data_rel("model_progress_history.jsonl")
HISTORY_MAX_LINES = 1000
END_TURN = 158
OPPONENT_LABELS = {
    "random": "隨機",
    "heuristic": "啟發式貪婪",
    "snapshot": "凍結舊快照",
}
# 進度分差判讀門檻（百分點）：200 局/對手時單項勝率
# 95%CI 半寬約 7pp，綜合兩項半寬約 5pp；3pp 以下視為噪音。
VERDICT_DELTA = 0.03


def _base(base_dir=None):
    return os.path.abspath(base_dir) if base_dir else _CONFIG_BASE_DIR


def wrap_policy_env(policy, env_overrides):
    """逐決策切換 env 的 policy wrapper（A-vs-B 逐邊劑量）。

    card_id 遮蔽在模型 forward、職業身分在 encode，兩者都
    在 policy 呼叫內讀 env 且 _play_one 逐決策循序呼叫，
    故呼叫前設該邊劑量、呼叫後還原即可讓兩邊各吃自己
    訓練時的設定；env_overrides 值 None 表示移除該鍵。
    注意：env 是程序全域，訓練 thread 同程序運行時仍會
    被切換污染，呼叫端須先停訓練（與對照評估同約束）。
    """
    if policy is None or not env_overrides:
        return policy
    overrides = dict(env_overrides)

    def wrapped(env, player):
        saved = {k: os.environ.get(k) for k in overrides}
        try:
            for k, v in overrides.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(v)
            return policy(env, player)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return wrapped


def wilson_ci(wins, draws, games, z=1.96):
    """勝率（和計 0.5）的 Wilson 95% 信賴區間；無局回 (None,None)。"""
    if not games or games <= 0:
        return None, None
    p = (wins + 0.5 * draws) / games
    denom = 1.0 + z * z / games
    centre = (p + z * z / (2 * games)) / denom
    half = (z * math.sqrt(p * (1 - p) / games
                          + z * z / (4 * games * games)) / denom)
    return round(max(0.0, centre - half), 4), \
        round(min(1.0, centre + half), 4)


def benchmark_pairing(game_index, deck_count):
    """第 g 局配對（純函式）：回 (模型牌組索引, 對手牌組索引,
    模型是否先攻)。同一配對連打兩局交換先後手；配對依
    (i, i+1+offset) 輪替，2*n*(n-1) 局涵蓋全部有序配對。"""
    n = max(1, int(deck_count))
    pair = game_index // 2
    i = pair % n
    if n == 1:
        j = i
    else:
        j = (i + 1 + (pair // n) % (n - 1)) % n
    return i, j, (game_index % 2 == 0)


def _play_one(deck_model, deck_opp, model_first, model_policy,
              opp_policy, game_seed, max_steps=MAX_BENCH_STEPS):
    """單局：回 (outcome, turns) outcome 以模型視角 win/lose/draw。
    整局播種全域 random（洗牌+效果隨機），不污染呼叫端狀態。"""
    from module_2_simulator import SVHeadlessEnv
    deck_first, deck_second = (deck_model, deck_opp) if model_first \
        else (deck_opp, deck_model)
    policies = [model_policy, opp_policy] if model_first \
        else [opp_policy, model_policy]
    state = random.getstate()
    random.seed(game_seed)
    # Step359 bench 錯誤計數：fallback 不計數會把管線
    # bug 偽裝成模型弱；任一非零先查 bug 再判強弱。
    errors = {"model_forced_end": 0, "opp_forced_end": 0,
              "policy_exceptions": 0, "illegal_actions": 0}
    try:
        env = SVHeadlessEnv(list(deck_first), list(deck_second))
        steps = 0
        while not env.done and steps < max_steps:
            active = env.active
            if active not in (0, 1):
                break
            _is_model = (active == 0) == model_first
            try:
                action = policies[active](env, active)
            except Exception:
                errors["policy_exceptions"] += 1
                action = None
            _illegal_before = int(
                getattr(env, "illegal_count", 0) or 0)
            if not isinstance(action, int) or isinstance(action, bool) \
                    or not 0 <= action < 246 or not env.step(action):
                # 非法動作/例外：強制結束回合避免死循環
                #（與 train_eval 評估約定一致），並計數。
                errors["model_forced_end" if _is_model
                       else "opp_forced_end"] += 1
                errors["illegal_actions"] += max(
                    0, int(getattr(env, "illegal_count", 0)
                           or 0) - _illegal_before)
                if not env.step(END_TURN):
                    break
            steps += 1
        turns = int(getattr(env, "turn", 0) or 0)
        winner = env.winner if env.done else None
    finally:
        random.setstate(state)
    if winner not in (0, 1):
        return "draw", turns, errors
    model_won = (winner == 0) == model_first
    return ("win" if model_won else "lose"), turns, errors


def run_matchup(decks, model_policy, opp_policy_factory,
                games=DEFAULT_GAMES, seed=None,
                progress_callback=None, collect_outcomes=False):
    """模型 vs 單一對手 games 局（固定 seed、14 套輪替）。

    opp_policy_factory(game_seed) -> policy，逐局建立使隨機
    對手逐局播種可重現；model_policy 為共用 callable。
    回傳指標 dict（勝率和計 0.5，附 Wilson CI 與先後攻拆分）。
    """
    if seed is None:
        seed = bench_seed()
    decks = [list(d) for d in (decks or []) if d]
    games = int(games) if isinstance(games, int) \
        and not isinstance(games, bool) else DEFAULT_GAMES
    if not decks or games <= 0:
        return {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                "winrate": None, "ci_low": None, "ci_high": None,
                "draw_rate": None, "avg_turns": None,
                "first": {"games": 0, "winrate": None},
                "second": {"games": 0, "winrate": None}}
    rng = random.Random(seed)
    game_seeds = [rng.randrange(2 ** 31) for _ in range(games)]
    outcomes = [] if collect_outcomes else None
    wins = losses = draws = 0
    turns_total = 0
    bench_errors = {"model_forced_end": 0,
                    "opp_forced_end": 0,
                    "policy_exceptions": 0,
                    "illegal_actions": 0}
    split = {True: [0, 0, 0], False: [0, 0, 0]}  # 先攻? -> [w,l,d]
    for g in range(games):
        i, j, model_first = benchmark_pairing(g, len(decks))
        opp_policy = opp_policy_factory(game_seeds[g])
        outcome, turns, _errs = _play_one(
            decks[i], decks[j], model_first, model_policy,
            opp_policy, game_seeds[g])
        for _k in bench_errors:
            bench_errors[_k] += int(_errs.get(_k) or 0)
        turns_total += turns
        if outcomes is not None:
            outcomes.append({
                "g": g, "game_seed": game_seeds[g],
                "model_deck": i, "opp_deck": j,
                "model_first": bool(model_first),
                "outcome": outcome, "turns": turns})
        bucket = split[model_first]
        if outcome == "win":
            wins += 1
            bucket[0] += 1
        elif outcome == "lose":
            losses += 1
            bucket[1] += 1
        else:
            draws += 1
            bucket[2] += 1
        if progress_callback is not None:
            try:
                progress_callback(g + 1, games)
            except Exception:
                pass
    ci_low, ci_high = wilson_ci(wins, draws, games)

    def _split(first):
        w, l, d = split[first]
        total = w + l + d
        return {"games": total, "wins": w, "losses": l, "draws": d,
                "winrate": round((w + 0.5 * d) / total, 4)
                if total else None}

    result = {
        "games": games, "wins": wins, "losses": losses,
        "draws": draws,
        "winrate": round((wins + 0.5 * draws) / games, 4),
        "ci_low": ci_low, "ci_high": ci_high,
        "draw_rate": round(draws / games, 4),
        "avg_turns": round(turns_total / games, 2),
        "first": _split(True), "second": _split(False),
        "bench_errors": bench_errors,
    }
    _fp = getattr(model_policy, "forced_play_stats", None)
    if isinstance(_fp, dict) and _fp.get("decisions"):
        result["forced_play"] = {
            "decisions": int(_fp["decisions"]),
            "forced": int(_fp.get("forced_play") or 0),
            "rate": round(int(_fp.get("forced_play") or 0)
                          / int(_fp["decisions"]), 4),
            "end_margin_avg": round(
                float(_fp.get("end_margin_sum") or 0.0)
                / int(_fp["decisions"]), 3)}
    if outcomes is not None:
        result["outcomes"] = outcomes
    return result


def composite_score(opponents):
    """進度分：vs 隨機與 vs 啟發式勝率平均（缺一用另一，
    皆缺回 None）。vs 快照不入分（快照會換、不可跨期比）。"""
    rates = []
    for key in ("random", "heuristic"):
        entry = (opponents or {}).get(key) or {}
        rate = entry.get("winrate")
        if isinstance(rate, (int, float)) \
                and not isinstance(rate, bool) \
                and math.isfinite(rate):
            rates.append(float(rate))
    if not rates:
        return None
    return round(sum(rates) / len(rates), 4)


def verdict_for(record, previous):
    """判讀（純函式）：回 {verdict, reason, delta}。
    verdict: progress/stagnant/regress/baseline/unknown。"""
    if not isinstance(record, dict) \
            or record.get("composite") is None:
        return {"verdict": "unknown",
                "reason": "無有效評估結果，不判定", "delta": None}
    if not isinstance(previous, dict) \
            or previous.get("composite") is None:
        snap = (record.get("opponents") or {}).get("snapshot") or {}
        if snap.get("ci_low") is not None and snap["ci_low"] > 0.5:
            return {"verdict": "progress", "delta": None,
                    "reason": "首次基準；vs 凍結快照勝率 95%CI "
                              "完全高於 50%，已強於快照"}
        if snap.get("ci_high") is not None and snap["ci_high"] < 0.5:
            return {"verdict": "regress", "delta": None,
                    "reason": "首次基準；vs 凍結快照勝率 95%CI "
                              "完全低於 50%，弱於快照"}
        return {"verdict": "baseline", "delta": None,
                "reason": "首次基準已建立，下次評估起可比對進步幅度"}
    delta = round(record["composite"] - previous["composite"], 4)
    cur_fp = (record.get("model") or {}).get("fingerprint")
    prev_fp = (previous.get("model") or {}).get("fingerprint")
    if cur_fp and prev_fp and cur_fp == prev_fp:
        return {"verdict": "stagnant", "delta": delta,
                "reason": "模型指紋與上次相同（權重未更新），"
                          "勝率差異僅為噪音"}
    snap = (record.get("opponents") or {}).get("snapshot") or {}
    if snap.get("ci_low") is not None and snap["ci_low"] > 0.5:
        return {"verdict": "progress", "delta": delta,
                "reason": "vs 凍結快照勝率 95%CI 完全高於 50%，"
                          "確定強於快照"}
    if snap.get("ci_high") is not None and snap["ci_high"] < 0.5:
        return {"verdict": "regress", "delta": delta,
                "reason": "vs 凍結快照勝率 95%CI 完全低於 50%，"
                          "確定弱於快照"}
    if delta >= VERDICT_DELTA:
        return {"verdict": "progress", "delta": delta,
                "reason": f"進度分較上次 +{delta * 100:.1f}pp"}
    if delta <= -VERDICT_DELTA:
        return {"verdict": "regress", "delta": delta,
                "reason": f"進度分較上次 {delta * 100:.1f}pp"}
    return {"verdict": "stagnant", "delta": delta,
            "reason": f"進度分與上次差 {delta * 100:+.1f}pp，"
                      "在噪音範圍內（門檻 ±3pp）"}


VERDICT_LABELS = {
    "progress": "進步", "stagnant": "停滯", "regress": "退步",
    "baseline": "首次基準", "unknown": "無法判定",
}


# ---------- 歷史紀錄 ----------

def history_path(base_dir=None):
    return os.path.join(_base(base_dir), HISTORY_REL)


def load_history(base_dir=None):
    """讀歷史紀錄（舊到新）；缺檔回 []，壞行跳過不崩。"""
    path = history_path(base_dir)
    records = []
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get("opponents"):
                    records.append(rec)
    except OSError:
        return []
    return records


def append_history(record, base_dir=None):
    """append 一筆並保留最近 HISTORY_MAX_LINES 筆（原子重寫）。"""
    path = history_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    records = load_history(base_dir)
    records.append(record)
    records = records[-HISTORY_MAX_LINES:]
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


# ---------- 模型/buffer 上下文與快照 ----------

def _file_info(path):
    try:
        st = os.stat(path)
    except OSError:
        return {"exists": False, "path": path, "size_bytes": None,
                "mtime": None, "mtime_str": None}
    return {"exists": True, "path": path, "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "mtime_str": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}


def collect_context(base_dir=None, weights_path=None):
    """模型檔/buffer/train_state 現況（只讀；缺檔明示不捏造）。"""
    base = _base(base_dir)
    try:
        from shared_model import (buffer_path, load_buffer_arrays,
                                  load_train_state,
                                  weights_fingerprint, weights_path_for)
        model_path = weights_path_for(base_dir=base,
                                      weights_path=weights_path)
        fingerprint = weights_fingerprint(model_path)
        buf_path = buffer_path(base)
        buffer_samples = None
        buffer_cumulative = None
        loaded = load_buffer_arrays(base_dir=base)
        if loaded is not None:
            _arrays, meta = loaded
            buffer_samples = meta.get("samples")
            buffer_cumulative = meta.get("cumulative_added")
        train_state = load_train_state(base)
    except Exception:
        model_path = weights_path or os.path.join(
            base, _data_rel("sv_eval_model_v2.pt"))
        fingerprint = None
        buf_path = os.path.join(
            base, _data_rel("sandbox_training_buffer.npz"))
        buffer_samples = buffer_cumulative = None
        train_state = {}
    model = _file_info(model_path)
    model["fingerprint"] = fingerprint
    buffer = _file_info(buf_path)
    buffer["samples"] = buffer_samples
    buffer["cumulative_added"] = buffer_cumulative
    return {
        "model": model,
        "buffer": buffer,
        "train_total_steps": train_state.get("total_steps")
        if isinstance(train_state, dict) else None,
    }


def list_model_choices(base_dir=None):
    """線KP255：可選模型清單（現役在前、備份新到舊）。

    每筆 {label, path, is_current, size_bytes, size_mb, mtime,
    mtime_str}，label 含名稱/時間/大小供下拉選單辨識。
    來源 model_registry.list_model_options（model_backups 全部
    備份 + 舊 .bak 慣例）；無模型回 [] 不捏造。
    """
    base = _base(base_dir)
    choices = []
    try:
        from model_registry import list_model_options
        options = list_model_options(base)
    except Exception:
        options = []
    for option in options or []:
        path = option.get("path")
        if not path:
            continue
        info = _file_info(path)
        if not info["exists"]:
            continue
        choices.append({
            "label": option.get("label")
            or os.path.basename(path),
            "path": path,
            "is_current": bool(option.get("is_current")),
            "size_bytes": option.get("size_bytes",
                                     info["size_bytes"]),
            "size_mb": option.get("size_mb"),
            "mtime": option.get("mtime"),
            "mtime_str": info["mtime_str"],
        })
    return choices


def _choice_info(base, path):
    """指定模型檔資訊（label 優先用清單標籤）；缺檔回 None。"""
    if not path:
        return None
    info = _file_info(path)
    if not info["exists"] or not info["size_bytes"]:
        return None
    label = os.path.basename(path)
    is_current = False
    for choice in list_model_choices(base):
        if os.path.normcase(os.path.realpath(choice["path"])) == \
                os.path.normcase(os.path.realpath(path)):
            label = choice["label"]
            is_current = choice["is_current"]
            break
    try:
        from shared_model import weights_fingerprint
        fingerprint = weights_fingerprint(path)
    except Exception:
        fingerprint = None
    return {"path": path, "label": label,
            "is_current": is_current,
            "size_bytes": info["size_bytes"],
            "mtime_str": info["mtime_str"],
            "fingerprint": fingerprint}


def find_snapshot(base_dir=None, snapshot_path=None,
                  exclude_path=None):
    """對手快照模型資訊；回 {path, label, mtime_str, fingerprint}。

    snapshot_path 指定任一舊模型（下拉選單）優先；空字串 =
    明確不比快照回 None；未指定（None）取最新備份，排除
    exclude_path（被評估主體本身，避免預設自己打自己）。
    指定檔不存在回 None（呼叫端明示錯誤）。
    """
    base = _base(base_dir)
    if snapshot_path is not None:
        if not str(snapshot_path).strip():
            return None
        return _choice_info(base, str(snapshot_path))
    exclude = os.path.normcase(os.path.realpath(exclude_path)) \
        if exclude_path else None
    for choice in list_model_choices(base):
        if choice.get("is_current"):
            continue
        if exclude and os.path.normcase(
                os.path.realpath(choice["path"])) == exclude:
            continue
        return _choice_info(base, choice["path"])
    return None


def freeze_snapshot(base_dir=None):
    """把目前現役模型凍結為基準快照備份；回 {ok, path, error}。"""
    base = _base(base_dir)
    try:
        from model_registry import backup_model_file, \
            current_weights_path
        src = current_weights_path(base)
        if not os.path.isfile(src) or os.path.getsize(src) <= 0:
            return {"ok": False, "path": None,
                    "error": "尚無現役模型權重，無法凍結快照"}
        path = backup_model_file(src, base_dir=base,
                                 custom_name="基準快照")
        if not path:
            return {"ok": False, "path": None,
                    "error": "快照備份失敗（來源檔不可讀）"}
        return {"ok": True, "path": path, "error": None}
    except Exception as e:
        return {"ok": False, "path": None,
                "error": f"凍結快照失敗：{e}"}


def _dedupe_decks(named_decks, limit=14):
    """14 套主流輪替：同 archetype 變體（名稱含 /）只取代表，
    上限 14 套，固定順序供跨期可比。"""
    seen = set()
    decks, names = [], []
    for name, cards in named_decks or []:
        base_name = str(name).split("/")[0]
        if base_name in seen or not cards:
            continue
        seen.add(base_name)
        decks.append(list(cards))
        names.append(str(name))
        if len(decks) >= limit:
            break
    return decks, names


def _load_benchmark_decks():
    """真卡庫 14 套主流（Nai 本機）；失敗 raise 由呼叫端明示。"""
    from invariant_audit import load_meta_decks
    return _dedupe_decks(load_meta_decks())


def run_model_progress(*args, **kwargs):
    """Step342：評估不遮職業（class dropout 訓練預設 0.2，
    評估明示 0，identity 維持呼叫端設定——對照評估依臂
    切換、一般評估走主線預設啟用）。"""
    _saved = os.environ.get("SV_CLASS_DROPOUT")
    os.environ["SV_CLASS_DROPOUT"] = "0"
    try:
        return _run_model_progress_impl(*args, **kwargs)
    finally:
        if _saved is None:
            os.environ.pop("SV_CLASS_DROPOUT", None)
        else:
            os.environ["SV_CLASS_DROPOUT"] = _saved


def _run_model_progress_impl(base_dir=None, games=DEFAULT_GAMES,
                       seed=None, decks=None, deck_names=None,
                       model_policy=None, opponent_factories=None,
                       snapshot_policy=None, db=None,
                       progress_callback=None, save=True, now=None,
                       model_path=None, snapshot_path=None,
                       collect_outcomes=False,
                       model_policy_env=None,
                       snapshot_policy_env=None):
    """一鍵基準評估：模型 vs 隨機/啟發式/凍結快照。

    注入點（測試）：decks、model_policy、opponent_factories
    （dict key->factory(game_seed)->policy，取代預設對手）、
    snapshot_policy。model_path 指定被評估主體（None=現役）、
    snapshot_path 指定對手快照模型（None=最新備份、""=不比
    快照、路徑=任一舊模型）。未注入時走真卡庫 14 套 + 指定權重；
    模型載入失敗回 ok=False 明示原因，不以啟發式冒充模型。
    成功回 record dict（並 append 歷史，save=False 不寫）。
    progress_callback(done, total, label)。
    """
    base = _base(base_dir)
    if seed is None:
        seed = bench_seed()
    games = games if isinstance(games, int) \
        and not isinstance(games, bool) and games > 0 \
        else DEFAULT_GAMES
    notes = []
    # 線KP255：指定主體/對手檔先驗證存在，缺檔明示不默默換模型
    if model_path is not None and not str(model_path).strip():
        model_path = None
    if model_path is not None and _choice_info(base, model_path) \
            is None:
        return {"ok": False,
                "error": f"指定的被評估模型不存在或為空檔："
                         f"{os.path.basename(str(model_path))}",
                "notes": notes}
    if snapshot_path is not None and str(snapshot_path).strip() \
            and _choice_info(base, str(snapshot_path)) is None:
        return {"ok": False,
                "error": f"指定的對手快照模型不存在或為空檔："
                         f"{os.path.basename(str(snapshot_path))}",
                "notes": notes}
    context = collect_context(base, weights_path=model_path)
    subject_info = _choice_info(
        base, context["model"].get("path"))
    if subject_info:
        context["model"]["label"] = subject_info["label"]
        context["model"]["is_current"] = subject_info["is_current"]

    if decks is None:
        try:
            decks, deck_names = _load_benchmark_decks()
        except Exception as e:
            return {"ok": False,
                    "error": f"主流牌組載入失敗：{e}（需真卡庫 "
                             "cards.json）", "notes": notes}
    decks = [list(d) for d in decks if d]
    if not decks:
        return {"ok": False, "error": "無可用牌組，不評估",
                "notes": notes}
    deck_names = list(deck_names or
                      [f"牌組{i + 1}" for i in range(len(decks))])

    snapshot_info = find_snapshot(
        base, snapshot_path=snapshot_path,
        exclude_path=context["model"].get("path"))
    if model_policy is None:
        # 真模型路徑：載入現役權重（+快照權重）
        try:
            if db is None:
                from module_1_database import CardDatabase
                db = CardDatabase()
            from shared_model import load_shared_evaluator, \
                make_model_greedy_policy
            loaded = load_shared_evaluator(
                db, base_dir=base, weights_path=model_path)
            if not loaded.get("ok"):
                return {"ok": False,
                        "error": "模型載入失敗："
                                 + str(loaded.get("fallback_reason")
                                       or "原因未明"),
                        "notes": notes}
            model_policy = make_model_greedy_policy(
                db, loaded["evaluator"])
            if snapshot_info and snapshot_policy is None:
                snap_loaded = load_shared_evaluator(
                    db, base_dir=base,
                    weights_path=snapshot_info["path"])
                if snap_loaded.get("ok"):
                    snapshot_policy = make_model_greedy_policy(
                        db, snap_loaded["evaluator"])
                else:
                    notes.append(
                        "對手快照模型載入失敗，略過 vs 快照："
                        + str(snap_loaded.get("fallback_reason")
                              or "原因未明"))
                    snapshot_info = None
        except Exception as e:
            return {"ok": False,
                    "error": f"模型載入失敗：{e}", "notes": notes}

    # A-vs-B 逐邊劑量：主體/快照 policy 各包自己的 env
    # （card_id/identity），未傳時行為與舊版完全相同。
    model_policy = wrap_policy_env(model_policy, model_policy_env)
    snapshot_policy = wrap_policy_env(
        snapshot_policy, snapshot_policy_env)

    if opponent_factories is None:
        from evolution import make_heuristic_greedy_policy
        from train_eval import make_random_policy
        # 老師退場臂擾動考官（Nai 2026-12-20 核准）：
        # SV_EVAL_HEURISTIC_PERTURBED=1 時啟發式軸換
        # lognormal sd 擾動版（seed 定死、局數/配對
        # seed 不變），兩臂同考官。僅評估讀此 env，
        # 訓練端教師不受影響。sd 可由
        # SV_EVAL_HEURISTIC_SD 覆寫（冒煙超 +-10pp 調）。
        if os.environ.get(
                "SV_EVAL_HEURISTIC_PERTURBED") == "1":
            from evolution import (
                make_perturbed_heuristic_policy,
                perturbed_heuristic_weights)
            try:
                _sd = float(os.environ.get(
                    "SV_EVAL_HEURISTIC_SD") or 0.3)
            except ValueError:
                _sd = 0.3
            heuristic = make_perturbed_heuristic_policy(sd=_sd)
            notes.append(
                "啟發式軸為擾動考官版（lognormal sd="
                f"{_sd}，權重 "
                + ",".join(
                    f"{k}={v:.3f}" for k, v in
                    perturbed_heuristic_weights(sd=_sd).items())
                + "）；與歷次原版啟發式軸不可直接比，"
                "判準只用臂內差分。")
        else:
            heuristic = make_heuristic_greedy_policy()
        opponent_factories = {
            "random": lambda s: make_random_policy(
                random.Random(s ^ 0x5EED)),
            "heuristic": lambda s: heuristic,
        }
        if snapshot_policy is not None:
            opponent_factories["snapshot"] = \
                lambda s: snapshot_policy
    elif snapshot_policy is not None \
            and "snapshot" not in opponent_factories:
        opponent_factories = dict(opponent_factories)
        opponent_factories["snapshot"] = lambda s: snapshot_policy

    if "snapshot" not in opponent_factories:
        if snapshot_path is not None \
                and not str(snapshot_path).strip():
            notes.append("已選「不比快照」，本次只比隨機/啟發式。")
        elif snapshot_info is not None:
            notes.append(
                f"對手快照模型「{snapshot_info.get('label')}」"
                "未能載入為對手，本次只比隨機/啟發式。")
        else:
            notes.append("尚無舊模型備份（model_backups 無備份），"
                         "本次只比隨機/啟發式；可先按「凍結目前模型"
                         "為基準快照」，之後訓練再回來比對。")
    elif snapshot_info is not None and subject_info is not None \
            and snapshot_info.get("fingerprint") \
            and snapshot_info["fingerprint"] == \
            subject_info.get("fingerprint"):
        notes.append("被評估模型與對手快照為同一權重（鏡像對打），"
                     "vs 快照勝率應約 50%，僅供管線 sanity check。")

    order = [k for k in ("random", "heuristic", "snapshot")
             if k in opponent_factories]
    total_games = games * len(order)
    done_games = [0]

    def _progress(label):
        def cb(done_in_matchup, _games):
            if progress_callback is not None:
                progress_callback(
                    done_games[0] + done_in_matchup,
                    total_games, label)
        return cb

    started = time.time()
    opponents = {}
    for key in order:
        label = OPPONENT_LABELS.get(key, key)
        opponents[key] = run_matchup(
            decks, model_policy, opponent_factories[key],
            games=games, seed=seed,
            progress_callback=_progress(label),
            collect_outcomes=collect_outcomes)
        done_games[0] += games

    previous_list = load_history(base)
    previous = previous_list[-1] if previous_list else None
    record = {
        "ok": True,
        "time": time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(now if now is not None else time.time())),
        "seed": seed,
        "games_per_opponent": games,
        "deck_count": len(decks),
        "deck_names": deck_names,
        "model": context["model"],
        "buffer": context["buffer"],
        "train_total_steps": context["train_total_steps"],
        "snapshot": snapshot_info
        if "snapshot" in opponents else None,
        "opponents": opponents,
        "composite": composite_score(opponents),
        "elapsed_sec": round(time.time() - started, 1),
        "notes": notes,
    }
    record["verdict"] = verdict_for(record, previous)
    record["previous_time"] = previous.get("time") if previous \
        else None
    record["previous_composite"] = previous.get("composite") \
        if previous else None
    if save:
        try:
            # 逐局 outcome 只回傳呼叫端（雙臂落檔另走
            # parallel_eval_outcomes.jsonl），歷史檔不存，
            # 免每筆膨脹 600 列。
            history_record = dict(record)
            history_record["opponents"] = {
                k: {kk: vv for kk, vv in v.items()
                    if kk != "outcomes"}
                for k, v in opponents.items()}
            append_history(history_record, base)
        except Exception as e:
            record["notes"] = notes + [f"歷史紀錄寫入失敗：{e}"]
    return record


# ---------- 顯示格式（純函式，UI 與測試共用） ----------

def _pct(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def format_progress_record(record):
    """單次評估結果文字（表格列由 UI 另建，此為判讀摘要）。"""
    if not isinstance(record, dict) or not record.get("ok"):
        error = (record or {}).get("error") or "原因未明"
        return f"模型進度評估未執行：{error}"
    lines = []
    verdict = record.get("verdict") or {}
    label = VERDICT_LABELS.get(verdict.get("verdict"), "無法判定")
    lines.append(f"判讀：{label}——{verdict.get('reason') or ''}")
    lines.append(
        f"進度分（vs 隨機+啟發式平均，非判準複合）：{_pct(record.get('composite'))}"
        + (f"（上次 {_pct(record.get('previous_composite'))}，"
           f"{record.get('previous_time')}）"
           if record.get("previous_composite") is not None
           else "（無上次紀錄）"))
    model = record.get("model") or {}
    lines.append(
        f"被評估模型：{model.get('label') or os.path.basename(model.get('path') or '?')}，"
        f"更新 {model.get('mtime_str') or '未知'}，"
        f"指紋 {model.get('fingerprint') or '未知'}")
    buffer = record.get("buffer") or {}
    samples = buffer.get("samples")
    if samples is not None:
        buffer_text = (f"buffer 樣本：{samples} 筆（累計加入 "
                       f"{buffer.get('cumulative_added')} 筆）")
    else:
        buffer_text = "buffer 樣本：尚無/無法讀取（未跑沙盒或已隔離）"
    if record.get("train_total_steps") is not None:
        buffer_text += f"；訓練步數：{record['train_total_steps']}"
    lines.append(buffer_text)
    lines.append(
        f"基準：seed {record.get('seed')}，每對手 "
        f"{record.get('games_per_opponent')} 局，"
        f"{record.get('deck_count')} 套牌組輪替，"
        f"耗時 {record.get('elapsed_sec')} 秒")
    for key in ("random", "heuristic", "snapshot"):
        entry = (record.get("opponents") or {}).get(key)
        if not entry:
            continue
        lines.append(
            f"vs {OPPONENT_LABELS.get(key, key)}："
            f"{entry.get('wins')}勝-{entry.get('losses')}敗-"
            f"{entry.get('draws')}和，勝率 {_pct(entry.get('winrate'))}"
            f"（95%CI {_pct(entry.get('ci_low'))}–"
            f"{_pct(entry.get('ci_high'))}），"
            f"和局率 {_pct(entry.get('draw_rate'))}，"
            f"均 {entry.get('avg_turns')} 回合，"
            f"先攻 {_pct((entry.get('first') or {}).get('winrate'))} / "
            f"後攻 {_pct((entry.get('second') or {}).get('winrate'))}")
    snapshot = record.get("snapshot")
    if snapshot:
        lines.append(f"對手快照模型：{snapshot.get('label')}，"
                     f"指紋 {snapshot.get('fingerprint') or '未知'}")
    for note in record.get("notes") or []:
        lines.append(f"註：{note}")
    return "\n".join(lines)


def format_progress_history(history, recent=20):
    """歷史曲線文字：進度分與 vs 啟發式勝率趨勢（舊到新）。"""
    records = [r for r in (history or []) if isinstance(r, dict)]
    if not records:
        return ("尚無模型進度評估紀錄：按「一鍵評估模型進度」"
                "建立首次基準，之後每次訓練後再評估比對。")
    window = records[-recent:]
    lines = [f"模型進度歷史（最近 {len(window)} 筆，"
             f"共 {len(records)} 筆）："]
    for rec in window:
        verdict = (rec.get("verdict") or {}).get("verdict")
        heur = ((rec.get("opponents") or {}).get("heuristic")
                or {}).get("winrate")
        lines.append(
            f"  {rec.get('time')} 綜合 {_pct(rec.get('composite'))}"
            f"／vs啟發式 {_pct(heur)}"
            f"／{VERDICT_LABELS.get(verdict, '—')}"
            f"（每對手 {rec.get('games_per_opponent')} 局）")
    rates = [r.get("composite") for r in window]
    blocks = "▁▂▃▄▅▆▇█"
    valid = [r for r in rates if isinstance(r, (int, float))]
    if len(valid) >= 2:
        lo, hi = min(valid), max(valid)
        span = (hi - lo) or 1.0
        spark = "".join(
            blocks[min(7, int((r - lo) / span * 8))]
            if isinstance(r, (int, float)) else "·"
            for r in rates)
        lines.append(f"  進度分趨勢：{spark}"
                     f"（{_pct(valid[0])} → {_pct(valid[-1])}）")
    return "\n".join(lines)


def perturbed_examiner_smoke(games=DEFAULT_GAMES, sd=0.3,
                             model_path=None, base_dir=None):
    """擾動考官冒煙（本機一指令）：同一模型（預設現役
    =開臂 A 起點）同 seed 同局數，分別對原版與擾動版
    啟發式各打 games 局，只看 A 絕對勝率差是否在
    +-10pp 內。回 dict，印 PASS/FAIL 由 CLI。"""
    from evolution import (make_heuristic_greedy_policy,
                           make_perturbed_heuristic_policy)
    out = {"games": games, "sd": sd}
    for tag, policy in (
            ("orig", make_heuristic_greedy_policy()),
            ("perturbed",
             make_perturbed_heuristic_policy(sd=sd))):
        rec = run_model_progress(
            base_dir=base_dir, games=games, save=False,
            model_path=model_path, snapshot_path="",
            opponent_factories={
                "heuristic": lambda s, _p=policy: _p})
        if not rec.get("ok"):
            out[tag] = None
            out["error"] = rec.get("error")
            return out
        out[tag] = (rec.get("opponents") or {}).get(
            "heuristic", {}).get("winrate")
    if out.get("orig") is not None and \
            out.get("perturbed") is not None:
        out["diff_pp"] = round(
            (out["perturbed"] - out["orig"]) * 100, 2)
        out["pass"] = abs(out["diff_pp"]) <= 10.0
    return out


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(
        description="擾動考官冒煙檢查")
    _ap.add_argument("--perturbed-smoke", action="store_true")
    _ap.add_argument("--games", type=int, default=DEFAULT_GAMES)
    _ap.add_argument("--sd", type=float, default=0.3)
    _ap.add_argument("--model-path", default=None)
    _args = _ap.parse_args()
    if _args.perturbed_smoke:
        _r = perturbed_examiner_smoke(
            games=_args.games, sd=_args.sd,
            model_path=_args.model_path)
        print(f"冒煙結果：{_r}")
        if _r.get("pass"):
            print("PASS：擾動版在原版 +-10pp 內，sd 不用調")
        elif "diff_pp" in _r:
            print("FAIL：超出 +-10pp，調小 --sd 重跑，"
                  "定版 sd 寫回開臂清單與評估 env")
        else:
            print(f"FAIL：評估未完成 {_r.get('error')}")
    else:
        _ap.print_help()
