"""Step48：針對性訓練（targeted training）。

同一套使用中牌組為主方，對手輪替全部主流代表+變體，
快速提升模型對該牌組各對局的預測精準度。流程：
  1. 訓練前評估：主方 vs 每位對手（代表+每份變體）各
     games_per_opponent 局（先/後攻交替），brain 貪婪策略。
  2. targeted 訓練：module_4_brain.train_offline_v2
     (targeted=True)，主方固定、對手逐一輪替。
  3. 訓練後評估：同條件重測，比較各對手勝率與整體
     綜合勝率（精準度指標）變化，存
     data/targeted_training.jsonl。

Step54 對手同步變強 + league：訓練本來就是 self-play
共用模型（反方逐 episode/逐輪跟著最新權重變強、雙方
樣本都訓練）；預設再加 league 歷史快照池
（opponent_league=True），約半數對局對手改用歷史快照
（初始錨點+定期快照），防只跟現在的自己打造成策略
循環/遺忘；歷史局只訓練主方樣本。訓練前/後評估雙方
皆用當時最新模型，故勝率變化是相對指標：對手也變強
了，勝率持平不代表模型沒進步。

誠實標示：綜合勝率為貪婪策略自我對局相對指標，
非實戰勝率；局數少時波動大，UI 顯示局數供判讀。

Step55 正反方獎勵 + 防過擬合：訓練 value target 為
零和對稱獎勵（勝+1/敗-1/和0 + 血量/場面 shaping +
回合效率，總 shaping 上限 ±0.20）；防過擬合含
weight decay、dropout（僅梯度更新）、驗證保留對手
早停（驗證勝率連續回落停並還原最佳）、對手多樣性
指標。結果顯示獎勵統計與過擬合指標（泛化差距/
驗證回落/有效對手數/風險分級）；機制降低並偵測
過擬合，不假裝絕對保證。

Step58 天梯 CR：對手依 CR 接近程度排序配對（權重
明示），訓練後評估結果記入 ladder_cr（模型與對手
構築零和增減分、段位），結果顯示 CR 變化。

Step78 共用同一 AI 閉環：沙盒高 CR 構築加入針對性
訓練對手池（評估+訓練輪替）、沙盒模型對局 buffer
樣本混入梯度更新、訓練完成後同步沙盒 CR（策略已變
向 1500 壓縮重新定位，之後沙盒以新權重批次推演）。
sandbox_feedback=False 可停用整組閉環。
"""
import json
import os
import random
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TARGETED_LOG_REL = os.path.join("data", "targeted_training.jsonl")
# Step62 保留上限：只留最近針對性訓練紀錄
TARGETED_LOG_MAX_LINES = 200
TARGETED_LOG_MAX_BYTES = 2_000_000
DEFAULT_EPISODES = 200
DEFAULT_GAMES_PER_OPPONENT = 2


def opponent_entries(db, archetypes_path=None):
    """對手清單：每套主流代表 + 每份變體各一條。

    回傳 (entries, warnings)，entries 每條
    {name, archetype, slug, deck_ids, weight}。
    """
    from evolution import load_meta_pool
    pool, warnings = load_meta_pool(db, archetypes_path)
    entries = []
    for arch in pool:
        entries.append({
            "name": arch["name"], "archetype": arch["name"],
            "slug": arch["slug"], "deck_ids": list(arch["deck_ids"]),
            "weight": 1.0})
        for var in arch.get("variants") or []:
            entries.append({
                "name": f"{arch['name']}/{var['name']}",
                "archetype": arch["name"], "slug": arch["slug"],
                "deck_ids": list(var["deck_ids"]),
                "weight": var.get("weight", 1.0)})
    return entries, warnings


def evaluate_main_vs_opponents(main_deck_ids, db, entries=None,
                               games_per_opponent=DEFAULT_GAMES_PER_OPPONENT,
                               policy=None, evaluator=None,
                               seed=None, archetypes_path=None,
                               log_callback=None,
                               should_stop=None) -> dict:
    """主方 vs 每位對手各 N 局（先/後攻交替）。

    回傳 {winrate, games, wins, losses, draws,
          per_opponent: {name: {...}}, warnings}；
    對手池為空時 winrate=None 不捏造。
    should_stop() 回 True 時在對手邊界提前結束，回傳
    stopped=True 的部分結果（已打完的對手勝率保留）。
    """
    from evolution import _play_one_game, _resolve_policy
    cards = getattr(db, "cards", db)
    warnings = []
    if entries is None:
        entries, warnings = opponent_entries(db, archetypes_path)
    result = {"winrate": None, "games": 0, "wins": 0, "losses": 0,
              "draws": 0, "per_opponent": {}, "warnings": warnings,
              "stopped": False}
    games_per = max(1, int(games_per_opponent or 1))
    if not entries:
        warnings.append("對手池為空：請先 crawl + build-meta")
        return result
    pol = _resolve_policy(db, policy=policy, evaluator=evaluator)
    rng = random.Random(seed)
    for entry in entries:
        if should_stop is not None and should_stop():
            result["stopped"] = True
            if result["games"]:
                result["winrate"] = round(
                    (result["wins"] + 0.5 * result["draws"])
                    / result["games"], 4)
            return result
        stat = {"name": entry["name"], "archetype": entry["archetype"],
                "games": 0, "wins": 0, "losses": 0, "draws": 0,
                "winrate": None}
        for g in range(games_per):
            outcome = _play_one_game(
                list(main_deck_ids), list(entry["deck_ids"]), cards,
                pol, a_is_first=(g % 2 == 0),
                seed=rng.randrange(2 ** 31))
            stat["games"] += 1
            result["games"] += 1
            key = ("wins" if outcome > 0 else
                   "losses" if outcome < 0 else "draws")
            stat[key] += 1
            result[key] += 1
        stat["winrate"] = round(
            (stat["wins"] + 0.5 * stat["draws"]) / stat["games"], 4)
        result["per_opponent"][entry["name"]] = stat
        if log_callback:
            log_callback(
                f"評估 {entry['name']}：勝率 "
                f"{stat['winrate'] * 100:.1f}%（{stat['games']} 局）")
    if result["games"]:
        result["winrate"] = round(
            (result["wins"] + 0.5 * result["draws"])
            / result["games"], 4)
    return result


def _brain_evaluator(db):
    """目前權重的 brain 貪婪 evaluator（無權重亦可，隨機模型）。"""
    from module_4_brain import TacticalBrainV2, make_torch_evaluator
    brain = TacticalBrainV2(db)
    return make_torch_evaluator(brain.model, brain.device), \
        brain.weights_loaded


def compare_evaluations(before, after) -> dict:
    """訓練前/後評估比較（純函式）：整體與各對手勝率變化。"""
    before = before or {}
    after = after or {}
    delta = None
    if before.get("winrate") is not None and \
            after.get("winrate") is not None:
        delta = round(after["winrate"] - before["winrate"], 4)
    per = {}
    names = list((after.get("per_opponent") or {}).keys()) or \
        list((before.get("per_opponent") or {}).keys())
    for name in names:
        b = (before.get("per_opponent") or {}).get(name) or {}
        a = (after.get("per_opponent") or {}).get(name) or {}
        d = None
        if b.get("winrate") is not None and a.get("winrate") is not None:
            d = round(a["winrate"] - b["winrate"], 4)
        per[name] = {"name": name, "before": b.get("winrate"),
                     "after": a.get("winrate"), "delta": d,
                     "games": a.get("games") or b.get("games") or 0}
    return {"before_winrate": before.get("winrate"),
            "after_winrate": after.get("winrate"), "delta": delta,
            "per_opponent": per}


def format_targeted_result(result: dict) -> str:
    """針對性訓練結果顯示（純函式）。"""
    result = result or {}
    if result.get("stopped"):
        lines = ["針對性訓練已停止（使用者要求停止）。"]
        before = result.get("before") or {}
        if before.get("winrate") is not None:
            lines.append(
                f"停止前訓練前評估整體勝率："
                f"{before['winrate'] * 100:.1f}%"
                f"（{before.get('games', 0)} 局）")
        stats = result.get("training_stats") or {}
        if stats.get("winrate") is not None:
            lines.append(
                f"停止前訓練中主方勝率："
                f"{stats['winrate'] * 100:.1f}%"
                f"（{stats.get('wins', 0)}勝"
                f"{stats.get('losses', 0)}敗"
                f"{stats.get('draws', 0)}和）")
        lines.append(
            "訓練後評估未執行；已完成的訓練進度以最近一次 "
            "checkpoint 為準，重新啟動會接續（resume）。")
        return "\n".join(lines)
    if not result.get("ok"):
        lines = [f"針對性訓練未完成：{result.get('error') or '原因未明'}"]
        if result.get("guidance"):
            lines.append(f"引導：{result['guidance']}")
        return "\n".join(lines)
    cmp_ = result.get("comparison") or {}
    lines = [
        f"針對性訓練完成：主方 {result.get('main_name')}，"
        f"{result.get('episodes')} episodes，"
        f"對手 {result.get('opponent_count')} 套主流+變體"]
    def pct(v):
        return "n/a" if v is None else f"{v * 100:.1f}%"
    delta = cmp_.get("delta")
    delta_text = ("n/a" if delta is None
                  else f"{delta * 100:+.1f}%")
    lines.append(
        f"整體精準度（對主流綜合勝率，貪婪自我對局）："
        f"{pct(cmp_.get('before_winrate'))} -> "
        f"{pct(cmp_.get('after_winrate'))}（{delta_text}）")
    stats = result.get("training_stats") or {}
    league = stats.get("league") or result.get("league_info")
    if league:
        from league_training import format_league_summary
        league_text = format_league_summary(league)
        if league_text:
            lines.append(league_text)
    lines.append(
        "註：訓練前/後評估雙方皆用當時最新模型（對手也同步"
        "變強），勝率變化為相對指標，持平不代表沒進步。")
    reward = stats.get("reward") or result.get("reward_info")
    if reward:
        from reward_system import format_reward_summary
        reward_text = format_reward_summary(reward)
        if reward_text:
            lines.append(reward_text)
    anti = stats.get("anti_overfit") or result.get(
        "anti_overfit_info")
    if anti:
        from anti_overfit import format_anti_overfit_summary
        anti_text = format_anti_overfit_summary(anti)
        if anti_text:
            lines.append(anti_text)
    if stats.get("winrate") is not None:
        lines.append(
            f"訓練中主方勝率：{pct(stats['winrate'])}"
            f"（{stats.get('wins', 0)}勝{stats.get('losses', 0)}敗"
            f"{stats.get('draws', 0)}和）")
    feedback = result.get("sandbox_feedback") or {}
    if feedback:
        lines.append(
            "沙盒相輔相成：高 CR 對手 "
            f"{len(feedback.get('opponents_added') or [])} 套"
            "加入訓練/評估、回饋樣本載入 "
            f"{feedback.get('loaded', 0)} 筆"
            f"（梯度抽用 {feedback.get('used_draws', 0)} 次）")
    sync = result.get("sandbox_sync") or {}
    if sync.get("reason"):
        lines.append(f"沙盒 CR 同步：{sync['reason']}")
    ladder = result.get("ladder")
    if ladder:
        from ladder_cr import format_ladder_summary
        state = result.get("ladder_state") or {}
        lines.append(format_ladder_summary(state, change=ladder))
    lines.append("各對手勝率（訓練前 -> 訓練後）：")
    for name, entry in (cmp_.get("per_opponent") or {}).items():
        d = entry.get("delta")
        d_text = "n/a" if d is None else f"{d * 100:+.1f}%"
        lines.append(
            f"  {name}：{pct(entry.get('before'))} -> "
            f"{pct(entry.get('after'))}（{d_text}，"
            f"{entry.get('games', 0)} 局）")
    for warning in result.get("warnings") or []:
        lines.append(f"警告：{warning}")
    return "\n".join(lines)


def run_targeted_training(main_deck_ids, main_name=None, db=None,
                          episodes=DEFAULT_EPISODES,
                          games_per_opponent=DEFAULT_GAMES_PER_OPPONENT,
                          base_dir=None, log_callback=None,
                          progress_callback=None, seed=None,
                          train_fn=None, evaluate_fn=None,
                          archetypes_path=None, workers=0,
                          opponent_league=True,
                          weight_decay=None, dropout_rate=None,
                          early_stopping=True, ladder=True,
                          sandbox_feedback=True,
                          sandbox_opponent_limit=14,
                          should_stop=None,
                          weights_path=None) -> dict:
    """針對性訓練完整流程：前評估 -> targeted 訓練 -> 後評估。

    train_fn/evaluate_fn 可注入（測試用）。失敗明示不假裝成功；
    成功存一筆 data/targeted_training.jsonl。
    should_stop() 回 True 時在階段邊界提前結束（前/後評估為
    對手邊界，訓練中為 episode 邊界——train_fn 接受時傳入，
    否則只在訓練前後檢查），回傳 stopped=True 的結果，
    不寫完成紀錄、不跑訓練後評估。
    """
    result = {"ok": False, "main_name": main_name or "使用中牌組",
              "episodes": int(episodes or 0), "opponent_count": 0,
              "before": None, "after": None, "comparison": None,
              "training_stats": None, "warnings": [], "error": None,
              "guidance": None, "workers": workers,
              "opponent_league": bool(opponent_league),
              "league_info": None, "reward_info": None,
              "anti_overfit_info": None,
              "episodes_per_sec": None, "ladder": None,
              "ladder_state": None, "matchmaking": None,
              "sandbox_feedback": None, "sandbox_sync": None,
              "stopped": False}
    main_ids = [str(c) for c in (main_deck_ids or [])]
    if len(main_ids) != 40:
        result["error"] = (
            f"使用中牌組為 {len(main_ids)} 張（須 40 張）")
        result["guidance"] = (
            "請先以分享連結/QR 匯入使用中牌組")
        return result
    try:
        if db is None:
            from module_1_database import CardDatabase
            db = CardDatabase()
        entries, warnings = opponent_entries(db, archetypes_path)
        result["warnings"].extend(warnings)
        # Step78：沙盒高 CR 構築加入對手池（指紋/牌表去重，
        # 與主流代表相同者不重複計）
        sandbox_entries = []
        if sandbox_feedback:
            try:
                from ladder_sandbox import (deck_fingerprint,
                                            load_state)
                from shared_model import sandbox_opponent_entries
                sandbox_state = load_state(base_dir)
                known = {deck_fingerprint(e["deck_ids"])
                         for e in entries}
                for entry in sandbox_opponent_entries(
                        sandbox_state,
                        limit=sandbox_opponent_limit):
                    fp = entry.get("fingerprint") or \
                        deck_fingerprint(entry["deck_ids"])
                    if fp in known:
                        continue
                    known.add(fp)
                    sandbox_entries.append(entry)
                entries.extend(sandbox_entries)
                if sandbox_entries and log_callback:
                    log_callback(
                        "沙盒相輔相成：高 CR 構築 "
                        f"{len(sandbox_entries)} 套加入針對性"
                        "訓練對手池（各職業冠軍優先）")
            except Exception as e:
                result["warnings"].append(
                    f"沙盒對手載入失敗（不影響訓練）：{e}")
        result["sandbox_feedback"] = {
            "enabled": bool(sandbox_feedback),
            "opponents_added": [e["name"]
                                for e in sandbox_entries],
            "loaded": 0, "used_draws": 0}
        result["opponent_count"] = len(entries)
        if not entries:
            result["error"] = "主流對手池為空"
            result["guidance"] = "請先 crawl + build-meta 後再試"
            return result
        if ladder:
            # Step58 天梯配對：CR 越接近配對權重越高，
            # 評估順序依權重（訓練輪替仍涵蓋全部對手，
            # 多樣性下限防盲區）
            from ladder_cr import (load_state, matchmaking_weights,
                                   opponent_cr, population_crs,
                                   tier_of)
            ladder_state = load_state(base_dir)
            weights = matchmaking_weights(
                ladder_state["model_cr"],
                [opponent_cr(ladder_state, e["name"])
                 for e in entries])
            for entry, weight in zip(entries, weights):
                entry["ladder_cr"] = opponent_cr(
                    ladder_state, entry["name"])
                entry["matchmaking_weight"] = weight
            entries.sort(
                key=lambda e: e["matchmaking_weight"],
                reverse=True)
            result["matchmaking"] = {
                "model_cr": ladder_state["model_cr"],
                "tier": tier_of(ladder_state["model_cr"],
                                population_crs(ladder_state)),
                "top_opponents": [
                    {"name": e["name"], "cr": e["ladder_cr"],
                     "weight": e["matchmaking_weight"]}
                    for e in entries[:5]]}
            if log_callback:
                top = "、".join(
                    f"{e['name']}(CR {e['ladder_cr']:.0f})"
                    for e in entries[:3])
                log_callback(
                    f"天梯 CR {ladder_state['model_cr']:.0f}"
                    f"（{tier_of(ladder_state['model_cr'], population_crs(ladder_state))}），"
                    f"優先配對接近段位對手：{top}")

        def evaluate():
            if evaluate_fn is not None:
                return evaluate_fn(main_ids, db, entries)
            evaluator, loaded = _brain_evaluator(db)
            if not loaded:
                result["warnings"].append(
                    "尚無訓練權重，評估以隨機模型進行（僅供對照）")
            return evaluate_main_vs_opponents(
                main_ids, db, entries=entries,
                games_per_opponent=games_per_opponent,
                evaluator=evaluator, seed=seed,
                log_callback=log_callback,
                should_stop=should_stop)

        if log_callback:
            log_callback(
                f"針對性訓練：主方 {result['main_name']}，"
                f"對手 {len(entries)} 套主流+變體，"
                "先做訓練前評估…")
        result["before"] = evaluate()
        if (result["before"] or {}).get("stopped") or (
                should_stop is not None and should_stop()):
            result["stopped"] = True
            result["error"] = "使用者停止訓練"
            return result

        # Step127：回饋訓練寫回沙盒選定模型；選中備份先備份
        try:
            from model_registry import (
                load_sandbox_selected_model,
                prepare_sandbox_training_weights)
            weights_path = weights_path or \
                load_sandbox_selected_model(base_dir)
            prepared = prepare_sandbox_training_weights(
                weights_path, base_dir=base_dir)
            result["model_weights_path"] = weights_path
            result["model_pre_backup"] = prepared["pre_backup"]
        except Exception as e:
            result["error"] = f"選定模型訓練前備份失敗：{e}"
            return result
        if train_fn is not None:
            import inspect
            params = inspect.signature(train_fn).parameters
            extra = {}
            if "workers" in params:
                extra["workers"] = workers
            if "should_stop" in params:
                extra["should_stop"] = should_stop
            if "opponent_league" in params:
                extra["opponent_league"] = bool(opponent_league)
            for _k, _v in (("weight_decay", weight_decay),
                           ("dropout_rate", dropout_rate),
                           ("early_stopping", early_stopping)):
                if _v is not None and _k in params:
                    extra[_k] = _v
            if "extra_opponent_decks" in params:
                extra["extra_opponent_decks"] = sandbox_entries
            if "sandbox_replay_buffer" in params:
                extra["sandbox_replay_buffer"] = bool(
                    sandbox_feedback)
            if "sandbox_buffer_base_dir" in params:
                extra["sandbox_buffer_base_dir"] = base_dir
            if "weights_path" in params:
                extra["weights_path"] = weights_path
            stats = train_fn(main_ids, result["main_name"],
                             result["episodes"], progress_callback,
                             **extra)
        else:
            from module_4_brain import train_offline_v2
            model = train_offline_v2(
                db, episodes=result["episodes"], resume=True,
                targeted=True, targeted_main_deck_ids=main_ids,
                targeted_main_name=result["main_name"],
                progress_callback=progress_callback, workers=workers,
                opponent_league=bool(opponent_league),
                **{k: v for k, v in (
                    ("weight_decay", weight_decay),
                    ("dropout_rate", dropout_rate))
                   if v is not None},
                early_stopping=bool(early_stopping),
                extra_opponent_decks=sandbox_entries,
                sandbox_replay_buffer=bool(sandbox_feedback),
                sandbox_buffer_base_dir=base_dir,
                should_stop=should_stop,
                weights_path=weights_path)
            stats = getattr(model, "_targeted_stats", None)
            result["league_info"] = getattr(
                model, "_league_info", None)
            result["reward_info"] = getattr(
                model, "_reward_stats", None)
            result["anti_overfit_info"] = getattr(
                model, "_anti_overfit_info", None)
            result["stopped"] = bool(
                getattr(model, "_user_stopped", False))
            parallel = getattr(model, "_parallel_info", None)
            if isinstance(parallel, dict):
                result["parallel_info"] = parallel
                result["episodes_per_sec"] = parallel.get(
                    "episodes_per_sec")
        feedback_info = None
        if isinstance(stats, dict):
            feedback_info = stats.get("sandbox_feedback")
        if feedback_info:
            result["sandbox_feedback"].update(feedback_info)
            # opponents_added 以實際加入訓練池者為準
            if feedback_info.get("extra_opponents") is not None:
                result["sandbox_feedback"]["opponents_added"] = \
                    feedback_info["extra_opponents"]
        result["training_stats"] = stats
        if result.get("stopped") or (
                should_stop is not None and should_stop()) or (
                isinstance(stats, dict) and stats.get("stopped")):
            result["stopped"] = True
            result["error"] = "使用者停止訓練"
            return result
        if isinstance(stats, dict) and stats.get("ok") is False:
            result["error"] = stats.get("error") or "針對性訓練失敗"
            return result

        if log_callback:
            log_callback("訓練完成，做訓練後評估…")
        result["after"] = evaluate()
        result["comparison"] = compare_evaluations(
            result["before"], result["after"])
        if ladder:
            try:
                from ladder_cr import (load_state, record_matches,
                                       save_state)
                ladder_state = load_state(base_dir)
                per_opp = {
                    name: {"wins": st.get("wins", 0),
                           "losses": st.get("losses", 0),
                           "draws": st.get("draws", 0)}
                    for name, st in (
                        (result["after"] or {}).get(
                            "per_opponent") or {}).items()}
                result["ladder"] = record_matches(
                    ladder_state, per_opp)
                save_state(ladder_state, base_dir)
                result["ladder_state"] = ladder_state
                if log_callback:
                    log_callback(
                        f"天梯 CR：{result['ladder']['cr_before']:.0f}"
                        f" -> {result['ladder']['cr_after']:.0f}"
                        f"（{result['ladder']['delta']:+.1f}，"
                        f"{result['ladder']['tier_after']}）")
            except Exception as e:
                result["warnings"].append(
                    f"天梯 CR 更新失敗（不影響訓練）：{e}")
        if sandbox_feedback:
            try:
                from shared_model import (
                    sync_sandbox_after_training)
                result["sandbox_sync"] = \
                    sync_sandbox_after_training(
                        base_dir=base_dir,
                        main_name=result["main_name"],
                        main_deck_ids=main_ids)
                if log_callback and result["sandbox_sync"].get(
                        "reason"):
                    log_callback(
                        "沙盒 CR 同步："
                        + result["sandbox_sync"]["reason"])
            except Exception as e:
                result["warnings"].append(
                    f"沙盒 CR 同步失敗（不影響訓練）：{e}")
        result["ok"] = True
    except Exception as e:
        result["error"] = f"針對性訓練失敗：{e}"
        return result

    # 存紀錄（失敗僅警告，不推翻訓練結果）
    try:
        base = base_dir or _CONFIG_BASE_DIR
        path = os.path.join(base, TARGETED_LOG_REL)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "main_name": result["main_name"],
            "episodes": result["episodes"],
            "opponent_count": result["opponent_count"],
            "before_winrate": result["comparison"]["before_winrate"],
            "after_winrate": result["comparison"]["after_winrate"],
            "delta": result["comparison"]["delta"],
            "per_opponent": result["comparison"]["per_opponent"],
            "opponent_league": result["opponent_league"],
            "league": (result.get("training_stats") or {}).get(
                "league"),
            "reward": (result.get("training_stats") or {}).get(
                "reward_summary") or result.get("reward_info"),
            "ladder": result.get("ladder"),
            "sandbox_feedback": result.get("sandbox_feedback"),
            "sandbox_sync": result.get("sandbox_sync"),
            "anti_overfit": (result.get("training_stats")
                             or {}).get("anti_overfit")
            or result.get("anti_overfit_info"),
        }
        from io_utils import append_text_capped
        append_text_capped(
            path, json.dumps(record, ensure_ascii=False) + "\n",
            max_lines=TARGETED_LOG_MAX_LINES,
            max_bytes=TARGETED_LOG_MAX_BYTES)
        result["log_path"] = path
    except OSError as e:
        result["warnings"].append(f"紀錄存檔失敗：{e}")
    return result
