"""Step 17：ISMCTS 延遲量測（--mode bench）。

以合成中盤狀態量測單次 Alt+S 分析（plan_turn_safe，8 樹 x
sims=20、最多 7 步規劃）的耗時，拆分：
- stub evaluator：確定性偽 logits，量測搜尋機械本身
  （clone / legal mask / encode / 樹選擇回傳 / 批次堆疊），
  不含神經網路 forward。
- real model：環境有 torch 時另外以 SVAlphaNetV2（有權重檔
  則載入，否則隨機初始化，forward 耗時相同）量測含推論的
  完整延遲。無 torch 時明確標示略過，不假裝量到。

合成狀態不碰使用者牌組與權重（唯讀載入）；bench 結束依
實測 p95 推薦 sims（Step 21 S2），僅真實模型量測寫入
data/ismcts_config.json（--no-write-config 可略過、stub
不寫），live 讀取該設定自適應。
"""
import json
import math
import platform
import random
import statistics
import sys
import time

import numpy as np

from config import ACTION_SIZE
from module_1_database import CardDatabase
from module_2_simulator import SVHeadlessEnv, Follower


def synthetic_cards() -> list:
    """合成卡池：費用 1-8、從者/法術、關鍵字與 effects_v2 混合。"""
    cards = []
    specs = [
        # (cost, atk, hp, type, keywords, target)
        (1, 1, 1, "follower", ["storm"], "none"),
        (1, 1, 2, "follower", [], "none"),
        (2, 2, 2, "follower", ["rush"], "none"),
        (2, 2, 3, "follower", ["ward"], "none"),
        (2, 0, 0, "spell", [], "opp_follower"),
        (3, 3, 3, "follower", ["bane"], "none"),
        (3, 2, 4, "follower", ["drain"], "none"),
        (3, 0, 0, "spell", [], "none"),
        (4, 4, 4, "follower", ["rush"], "none"),
        (4, 3, 5, "follower", ["ward"], "none"),
        (5, 5, 5, "follower", ["storm"], "none"),
        (5, 4, 6, "follower", [], "opp_follower"),
        (6, 6, 6, "follower", ["ward", "drain"], "none"),
        (7, 7, 7, "follower", ["storm"], "none"),
        (8, 8, 8, "follower", [], "none"),
        (2, 1, 3, "follower", [], "my_follower"),
    ]
    for i, (cost, atk, hp, ctype, kw, target) in enumerate(specs):
        card = {
            "id": f"bench{i:03d}", "name": f"合成卡{i}",
            "class_id": 5, "cost": cost, "atk": atk, "hp": hp,
            "type": ctype, "target": target, "keywords": list(kw),
            "effects": {}, "phash": "",
        }
        if ctype == "spell":
            card["effects_v2"] = {
                "target_mode": target, "keywords": [],
                "is_earth_sigil": False,
                "branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "condition_threshold": 0,
                    "actions": [{"action_type": "dmg_follower",
                                 "value": 3, "secondary_value": 0,
                                 "keyword": ""}],
                }],
            }
        cards.append(card)
    return cards


def synthetic_db() -> CardDatabase:
    """記憶體合成 CardDatabase（不讀寫 data/cards.json）。"""
    db = object.__new__(CardDatabase)
    db.db_path = ""
    db.cards = {c["id"]: c for c in synthetic_cards()}
    db.hash_index = []
    return db


def synthetic_env(db: CardDatabase) -> SVHeadlessEnv:
    """合成中盤：Turn 6、我方 6 PP、手牌 6、雙方場上各 3。"""
    cards = list(db.cards.values())
    deck = [cards[i % len(cards)] for i in range(40)]
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    env.turn, env.active = 6, 0
    env.hp = [16, 14]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.ep, env.sep = [2, 2], [2, 2]
    env.extra_pp_used = [False, False]
    env.combo_count = [0, 0]
    env.earth_sigils = [0, 0]
    env.graveyard = [5, 7]
    env.has_super_evolved = [False, False]
    env.hands = [[cards[i] for i in (0, 2, 4, 5, 8, 10)],
                 [cards[i] for i in (1, 3, 6, 9, 11)]]
    env.decks = [list(deck[:24]), list(deck[:23])]
    env.boards = [
        [Follower(cards[i], summon_sick=False) for i in (3, 6, 9)],
        [Follower(cards[i], summon_sick=False) for i in (2, 7, 12)],
    ]
    env.done, env.winner = False, -1
    env.last_illegal_action, env.illegal_count = None, 0
    return env


class _StubBelief:
    """bench 用 belief stub：固定隱藏池抽樣，不碰真實構築檔。"""

    def __init__(self, db):
        self._pool = list(db.cards.values()) * 3

    def sample_hidden_pool(self):
        pool = list(self._pool)
        random.shuffle(pool)
        return pool[:40]

    def sample_hidden_pools(self, n):
        return [self.sample_hidden_pool() for _ in range(n)]

    def get_top_prediction_label(self):
        return "bench stub"


def make_stub_evaluator():
    """確定性偽 evaluator：logits 由狀態內容導出，成本近乎零。

    與真實 evaluator 同介面：states -> (logits (B,246), values (B,))。
    用狀態總和播種 sin 產生分散 logits，使樹選擇/展開路徑
    與真實推論相近（合法動作皆有正 prior）。
    """
    arange = np.arange(ACTION_SIZE, dtype=np.float64)

    def evaluator(states):
        logits = np.empty((len(states), ACTION_SIZE), dtype=np.float32)
        values = np.empty(len(states), dtype=np.float32)
        for i, (g, hm, mb, ob) in enumerate(states):
            seed = float(g.sum() + hm.sum() + mb.sum() + ob.sum())
            logits[i] = np.sin(seed + arange * 0.37).astype(np.float32)
            values[i] = np.tanh(seed * 0.05)
        return logits, values

    return evaluator


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1,
              max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def summarize_ms(samples_ms: list) -> dict:
    # 線BO255：非有限/負樣本剔除（NaN 原污染 median/min）；
    # 補 mean/p90/原始樣本，實機回報可判尾端是否單一離群。
    vals = sorted(float(v) for v in (samples_ms or [])
                  if isinstance(v, (int, float))
                  and not isinstance(v, bool)
                  and math.isfinite(float(v)) and float(v) >= 0)
    return {
        "n": len(vals),
        "mean_ms": round(statistics.fmean(vals), 2) if vals else 0.0,
        "median_ms": round(statistics.median(vals), 2) if vals else 0.0,
        "p90_ms": round(_percentile(vals, 0.90), 2),
        "p95_ms": round(_percentile(vals, 0.95), 2),
        "min_ms": round(vals[0], 2) if vals else 0.0,
        "max_ms": round(vals[-1], 2) if vals else 0.0,
        "samples_ms": [round(v, 2) for v in vals],
    }


def bench_verdict(measured) -> dict | None:
    """Alt+S 目標判定（中位數<500、p95<750）；缺量測回 None。"""
    if not measured or not measured.get("n"):
        return None
    median_ok = float(measured.get("median_ms", 1e18)) < 500.0
    p95_ok = float(measured.get("p95_ms", 1e18)) < 750.0
    return {"median_ok": median_ok, "p95_ok": p95_ok,
            "ok": bool(median_ok and p95_ok),
            "n": int(measured["n"]),
            # n<20 時最近秩 p95 近乎 max，僅供參考明示
            "p95_reliable": int(measured["n"]) >= 20}


def bench_plan(iters: int = 10, evaluator=None, seed: int = 17,
               sims: int = 20) -> dict:
    """量測 plan_turn_safe 單次分析耗時（合成狀態、8 樹）。

    sims 固定傳入（Step 18）：量測期間不觸發自適應微調，
    推薦值由 run_bench 依中位數計算。
    """
    from module_4_brain import TacticalBrainV2
    db = synthetic_db()
    belief = _StubBelief(db)
    brain = object.__new__(TacticalBrainV2)
    brain.db = db
    brain.model = None
    brain.device = None
    brain.sims = sims
    evaluator = evaluator or make_stub_evaluator()
    # warmup（快取/首次 import 成本不計入）
    random.seed(seed)
    brain.plan_turn_safe(synthetic_env(db), belief, num_trees=8,
                         evaluator=evaluator, sims=sims)
    samples, steps = [], []
    for i in range(max(1, iters)):
        random.seed(seed + i)
        env = synthetic_env(db)
        t0 = time.perf_counter()
        actions, _ = brain.plan_turn_safe(
            env, belief, num_trees=8, evaluator=evaluator, sims=sims)
        samples.append((time.perf_counter() - t0) * 1000.0)
        steps.append(len(actions))
    result = summarize_ms(samples)
    result["avg_steps"] = round(sum(steps) / len(steps), 2)
    result["sims"] = sims
    return result


def bench_micro(iters: int = 2000) -> dict:
    """熱路徑微量測：clone / legal_mask / encode / step(clone 後)。"""
    iters = max(1, int(iters)) if not isinstance(iters, bool) else 1
    db = synthetic_db()
    env = synthetic_env(db)
    out = {}

    def _time(fn):
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return round((time.perf_counter() - t0) * 1e6 / iters, 2)

    out["clone_us"] = _time(lambda: env.clone())
    out["legal_mask_us"] = _time(lambda: env.get_legal_mask())
    out["encode_us"] = _time(lambda: env.encode_structured_state(db))

    def _clone_step():
        sim = env.clone()
        sim.step(158, skip_validation=True)
    out["clone_step_us"] = _time(_clone_step)
    out["iters"] = iters
    return out


def bench_train_stub(episodes: int = 3, sims: int = 32,
                     seed: int = 28) -> dict:
    """Step28C：stub 訓練 episodes/sec 量測（合成牌組）。

    模仿 train_offline_v2 每步成本結構：每實步做 sims 次葉節點
    機械（clone + legal_mask + encode）+ 根狀態 encode +
    legal_mask + step，動作隨機合法。**不含** NN forward/
    backward、optimizer 與 checkpoint，故為完整訓練速度的
    上限參考（無 torch 環境亦可量）；完整數字以 train 進度列
    的 episodes/sec 為準。回傳 {episodes, sims, avg_steps,
    elapsed_sec, episodes_per_sec, includes_nn=False}。
    """
    db = synthetic_db()
    cards = list(db.cards.values())
    deck = [cards[i % len(cards)] for i in range(40)]
    episodes = max(1, int(episodes))
    sims = max(0, int(sims))
    total_steps = 0
    t0 = time.perf_counter()
    for ep in range(episodes):
        random.seed(seed + ep)
        env = SVHeadlessEnv(list(deck), list(deck))
        steps = 0
        while not env.done and steps < 400:
            for _ in range(sims):
                sim = env.clone()
                sim.get_legal_mask()
                sim.encode_structured_state(db)
            env.encode_structured_state(db)
            legal = np.flatnonzero(env.get_legal_mask())
            env.step(int(random.choice(legal)),
                     skip_validation=True)
            steps += 1
        total_steps += steps
    elapsed = time.perf_counter() - t0
    return {
        "episodes": episodes,
        "sims": sims,
        "avg_steps": round(total_steps / episodes, 2),
        "elapsed_sec": round(elapsed, 3),
        "episodes_per_sec": round(episodes / elapsed, 3)
        if elapsed > 0 else 0.0,
        "includes_nn": False,
    }


def bench_real_model(iters: int = 5, sims: int = 20) -> dict | None:
    """有 torch 時以真實網路量測含 forward 的完整延遲。

    無 torch / 建模失敗回 None（呼叫端標示略過）。權重檔存在
    則唯讀載入，否則隨機初始化——forward 耗時與權重內容無關。
    """
    try:
        import torch
        from module_4_brain import (SVAlphaNetV2, make_torch_evaluator,
                                    _load_weights)
        from config import MODEL_WEIGHTS_PATH
    except Exception:
        return None
    try:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        model = SVAlphaNetV2().to(device)
        loaded = _load_weights(model, MODEL_WEIGHTS_PATH, device)
        model.eval()
        evaluator = make_torch_evaluator(model, device)
        result = bench_plan(iters=iters, evaluator=evaluator, sims=sims)
        result["device"] = str(device)
        result["device_name"] = (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" else platform.processor()
            or platform.machine())
        result["torch_version"] = str(torch.__version__)
        result["weights_loaded"] = bool(loaded)
        return result
    except Exception:
        return None


def bench_recommendation(real, stub, bench_sims: int,
                         target_ms: float) -> dict:
    """sims 推薦決策（Step 21 S2，純函式）。

    - 推薦以 p95 而非中位數計算：Alt+S 體感由尾端延遲決定，
      以中位數推薦會讓約半數分析超標。
    - stub（無真實模型量測）不寫設定：stub 不含 NN forward，
      耗時系統性低估，寫入會把 sims 樂觀上調污染 live 設定；
      推薦值僅供參考顯示，write_allowed=False。
    回傳 {source, measured_ms(p95), recommended_sims,
    write_allowed}。
    """
    from ismcts_config import recommend_sims
    measured = real if real is not None else stub
    source = "bench-real" if real is not None else "bench-stub"
    # 線BW255：p95 異常（缺失/0/負/NaN/inf/bool/非數值）原
    # 仍 write_allowed=True，run_bench 會以未量測的推薦覆寫
    # 既有設定；字串 p95 更直接 ValueError 崩潰。target 異常
    # 同理不寫。異常時 measured_ms 正規化 0.0 明示未量測，
    # 推薦維持現值（recommend_sims 既有容錯）。
    _raw_p95 = (measured or {}).get("p95_ms") \
        if isinstance(measured, dict) else None
    try:
        p95 = float(_raw_p95) \
            if not isinstance(_raw_p95, bool) else 0.0
    except (TypeError, ValueError, OverflowError):
        p95 = 0.0
    if not math.isfinite(p95) or p95 <= 0:
        p95 = 0.0
    try:
        _target = float(target_ms) \
            if not isinstance(target_ms, bool) else 0.0
    except (TypeError, ValueError, OverflowError):
        _target = 0.0
    _target_ok = math.isfinite(_target) and _target > 0
    return {
        "source": source,
        "measured_ms": p95,
        "recommended_sims": recommend_sims(p95, bench_sims, target_ms),
        "write_allowed": real is not None and p95 > 0 and _target_ok,
    }


def run_bench(iters: int = 10, sims: int = None,
              write_config: bool = True,
              config_path: str = None) -> dict:
    """執行全部量測並印出報告，回傳結果 dict（供測試/報告引用）。

    Step 18/21 S2: 依實測 p95 推薦 sims 使 Alt+S < 1 秒；
    僅真實模型量測才寫入 ismcts_config.json 供 live 讀取，
    stub 量測不寫設定（不含 forward，推薦偏樂觀）。
    sims 參數為量測基準（預設讀設定檔現值）。
    """
    from ismcts_config import (clamp_sims, load_ismcts_config,
                               save_ismcts_config)
    cfg = load_ismcts_config(config_path)
    # 線BW255：--sims 超界原顯示原值，但 plan_turn_safe 內部
    # clamp 至 4..64 實際量測，報告/推薦基準與實測不一致；
    # 入口先 clamp，三者一致。
    bench_sims = clamp_sims(sims) if sims is not None \
        else cfg["sims"]
    iters = max(1, int(iters)) if not isinstance(iters, bool) else 10
    print("[Bench] 合成中盤狀態（Turn 6、手牌 6、雙方場上各 3、"
          f"8 樹 x sims={bench_sims}、最多 7 步規劃）")
    micro = bench_micro()
    print(f"[Bench] 微量測（每項 {micro['iters']} 次平均）: "
          f"clone {micro['clone_us']}us | "
          f"legal_mask {micro['legal_mask_us']}us | "
          f"encode {micro['encode_us']}us | "
          f"clone+step {micro['clone_step_us']}us")
    # Step28C：stub 訓練速度（不含 NN，完整數字見 train 進度列）
    train_stub = bench_train_stub(episodes=3, sims=bench_sims)
    print(f"[Bench] stub 訓練（sims={train_stub['sims']}、"
          f"平均 {train_stub['avg_steps']} 步/episode、不含 NN "
          f"forward/backward）: "
          f"{train_stub['episodes_per_sec']} episodes/sec")
    stub = bench_plan(iters=iters, sims=bench_sims)
    print(f"[Bench] Alt+S 分析（stub evaluator，不含 NN forward）"
          f"x{stub['n']}: 中位數 {stub['median_ms']}ms | "
          f"mean {stub.get('mean_ms', '?')}ms | "
          f"p90 {stub.get('p90_ms', '?')}ms | "
          f"p95 {stub['p95_ms']}ms | min {stub.get('min_ms', '?')}ms | "
          f"max {stub.get('max_ms', '?')}ms | "
          f"平均規劃 {stub['avg_steps']} 步")
    # 線BO255：real 原僅 iters//2（預設 5）樣本，p95=max
    # 單一離群即決定推薦；至少 10 次，n<20 仍明示不可靠。
    real = bench_real_model(iters=max(10, iters), sims=bench_sims)
    if real is None:
        print("[Bench] 真實模型量測略過（此環境無 torch 或建模失敗）；"
              "請在 Windows 實機重跑 --mode bench 取得含 forward 數字。")
    else:
        print(f"[Bench] Alt+S 分析（真實模型 {real['device']} "
              f"{real.get('device_name', '')}，torch "
              f"{real.get('torch_version', '?')}，"
              f"權重{'已載入' if real['weights_loaded'] else '隨機初始化'}）"
              f"x{real['n']}: 中位數 {real['median_ms']}ms | "
              f"mean {real.get('mean_ms', '?')}ms | "
              f"p90 {real.get('p90_ms', '?')}ms | "
              f"p95 {real['p95_ms']}ms | "
              f"min {real.get('min_ms', '?')}ms | "
              f"max {real.get('max_ms', '?')}ms | "
              f"平均規劃 {real['avg_steps']} 步")
    print("[Bench] 目標：實機單次分析中位數 < 500ms、p95 < 750ms"
          "（回合時限內可多次 Alt+S 重算）。")
    verdict = bench_verdict(real)
    if verdict is not None:
        print(f"[Bench] 判定：{'達標' if verdict['ok'] else '未達標'}"
              f"（中位數{'OK' if verdict['median_ok'] else '超標'}、"
              f"p95{'OK' if verdict['p95_ok'] else '超標'}"
              + ("" if verdict["p95_reliable"] else
                 f"；n={verdict['n']}<20，p95 近乎 max 僅供參考，"
                 "建議 --bench-iters 20 重跑") + "）")
    environment = {"python": sys.version.split()[0],
                   "platform": platform.platform()}
    print(f"[Bench] 環境：Python {environment['python']} | "
          f"{environment['platform']}")
    # Step 21 S2: sims 推薦以 p95 計算；stub 不寫設定。
    rec = bench_recommendation(real, stub, bench_sims, cfg["target_ms"])
    recommended = rec["recommended_sims"]
    print(f"[Bench] sims 推薦：目前 {bench_sims}（p95 "
          f"{rec['measured_ms']}ms，{rec['source']}）→ 建議 {recommended}"
          f"（目標 < {cfg['target_ms']:.0f}ms）")
    config_written = False
    written_path = None
    if write_config and rec["write_allowed"]:
        written_path = save_ismcts_config(
            {"sims": recommended, "target_ms": cfg["target_ms"],
             "source": rec["source"],
             "measured_ms": rec["measured_ms"]},
            path=config_path)
        config_written = True
        print(f"[Bench] 已寫入 {written_path}，live 將自動採用"
              "（--sims 可手動覆寫）。")
    elif write_config and real is not None:
        print("[Bench] 真實模型 p95/target 異常，推薦僅供參考，"
              "不寫入設定檔（避免未量測值覆寫既有設定）。")
    elif write_config:
        print("[Bench] stub 量測不含 NN forward，推薦僅供參考，"
              "不寫入設定檔（避免樂觀 sims 污染 live）；"
              "請在有 torch 的實機重跑 --mode bench。")
    result = {"micro": micro, "train_stub": train_stub,
            "stub": stub, "real": real, "verdict": verdict,
            "environment": environment,
            "recommended_sims": recommended, "bench_sims": bench_sims,
            "source": rec["source"], "measured_ms": rec["measured_ms"],
            "config_written": config_written,
            "config_path": written_path}
    # 單行 JSON 供實機整段貼回判讀（不含路徑以外的本機資訊）
    print("[Bench] BENCH_JSON " + json.dumps(
        result, ensure_ascii=False, default=str))
    return result
