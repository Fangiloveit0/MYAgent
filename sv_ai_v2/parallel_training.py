"""Step49A：平行自我對局蒐集（multiprocessing）。

設計（核心契約：ACTION_SIZE=246、GLOBAL_DIM=32、
hand (9,24)/board (5,24)、determinized 搜尋與 Step37 mover
視角、AlphaZero 參數皆由 module_4_brain 原路徑決定）：

- worker 只做自我對局蒐集 trajectory 樣本
  (state_tuple, pi, target)，主程序集中做 NN 梯度更新，
  避免權重同步/optimizer 競爭問題。
- 每輪蒐集 workers 局，輪與輪之間主程序以最新
  state_dict 快照（numpy dict，CPU）傳給 worker；同輪
  內各局共用同一快照（權重陳舊上限為一輪，屬已知取捨：
  換取平行吞吐；梯度更新仍逐 episode 在主程序執行）。
- Windows spawn 相容：worker 函式（collect_episode_task、
  parallel_smoke_task、init_worker）皆為模組層級可 pickle；
  本模組頂層不 import torch / module_4_brain（避免循環
  import 與 spawn 子程序重複載入重型模組的時機問題），
  需要時在函式內延遲 import。入口程式須在
  ``if __name__ == "__main__":`` 保護下呼叫
  multiprocessing.freeze_support()（main.py 已做），
  PyInstaller 打包版 spawn 才不會重跑主程式。
- 每 worker torch 執行緒限制為 1（init_worker 設定環境
  變數 + torch.set_num_threads(1)），避免 workers x
  torch 執行緒過度訂閱 CPU。
- 誠實降級：無真實 torch（stub/未安裝）或
  multiprocessing 建立/執行失敗時，明示警告並退回單程序
  蒐集，不假裝平行成功（ParallelCollector.fallback_reason
  與 log 皆可查）。
"""
import math
import multiprocessing
import os
import random
import time

import numpy as np

# worker 上限：每 worker 持有完整卡池/牌組複本與模型，
# 記憶體與 spawn 成本隨 worker 數線性成長；8 已涵蓋多數
# 桌面 CPU（UI 選項亦至 8），再多邊際收益低且易過度訂閱。
MAX_WORKERS = 16  # Step249: 8->16，多核機不浪費
# 保留給主程序（梯度更新/IO）與系統的核心數。
RESERVED_CORES = 1
# 線B22：自我對局步數上限（同 train_eval/calibration 600）；
# 原蒐集迴圈無上限且忽略非法 step（no-op），pi 異常時
# 無限迴圈且 traj 無界成長。截斷局樣本不進訓練。
MAX_SELF_PLAY_STEPS = 600

# 樣本格式契約（與單程序 buffer 完全一致）
STATE_SHAPES = ((32,), (9, 24), (5, 24), (5, 24))
try:
    from config import ACTION_SIZE as PI_SIZE
except Exception:
    PI_SIZE = 246


def _coerce_int(value):
    # 線B31：bool 原當 1（workers=True/episodes=True 捏造計數）
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def resolve_worker_count_detailed(workers, cpu_count=None) -> dict:
    """worker 數解析（純函式）：回傳含理由的詳細結果。

    語意：
    - workers None/0/1：單程序（effective=1），與舊路徑等價。
    - workers=-1：自動偵測，effective =
      clamp(cpu_count - RESERVED_CORES, 1, MAX_WORKERS)。
    - workers>1：effective = clamp(workers, 1,
      min(MAX_WORKERS, cpu_count - RESERVED_CORES))；
      cpu_count<=2 時保留 1 核後只剩 1，退回單程序。
    - workers<-1 或無法解析：視為無效，effective=1
      （不亂猜自動偵測；UI 層 parse_workers 會先擋下）。
    cpu_count=None 時以 os.cpu_count() 偵測（失敗視為 1）。
    """
    if cpu_count is None:
        cpu_count = os.cpu_count() or 1
    cpu = _coerce_int(cpu_count)
    cpu = max(1, cpu) if cpu is not None else 1
    cap = max(1, min(MAX_WORKERS, cpu - RESERVED_CORES))
    requested = _coerce_int(workers)
    auto = requested == -1
    clamped = False
    if requested is None or requested < -1:
        effective = 1
        reason = f"workers={workers!r} 無效，退回單程序"
        clamped = True
    elif auto:
        effective = cap
        clamped = effective != cpu - RESERVED_CORES
        reason = (f"自動偵測 CPU {cpu} 核，保留 {RESERVED_CORES} 核"
                  f"給主程序/系統，上限 {MAX_WORKERS}")
    elif requested <= 1:
        effective = 1
        reason = "單程序（workers 0/1 與舊路徑等價）"
    else:
        effective = min(requested, cap)
        clamped = effective != requested
        reason = (f"指定 {requested}，CPU {cpu} 核保留 "
                  f"{RESERVED_CORES} 核、上限 {MAX_WORKERS}，"
                  f"夾值為 {effective}")
    return {"requested": workers, "effective": int(effective),
            "cpu_count": cpu, "auto": bool(auto),
            "clamped": bool(clamped), "max_workers": MAX_WORKERS,
            "reserved_cores": RESERVED_CORES, "reason": reason}


def resolve_worker_count(workers, cpu_count=None) -> int:
    """有效 worker 數（純函式，見 resolve_worker_count_detailed）。"""
    return resolve_worker_count_detailed(workers, cpu_count)["effective"]


def episodes_per_second(episodes, elapsed_sec) -> float:
    """episodes/sec（純函式）；elapsed<=0 回 0.0 不除零。"""
    if isinstance(elapsed_sec, bool) or isinstance(episodes, bool):
        return 0.0  # 線B31：bool 原捏造 1 局/1 秒吞吐
    try:
        elapsed = float(elapsed_sec)
        count = float(episodes)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(elapsed) and math.isfinite(count)):
        return 0.0
    if elapsed <= 0 or count <= 0:
        return 0.0
    return count / elapsed


def format_throughput(episodes, elapsed_sec, workers=1,
                      baseline_eps_per_sec=None) -> str:
    """吞吐量顯示字串（純函式，誠實標示）。

    加速比僅在呼叫端提供實際量測的 baseline 時才顯示，
    且明示為量測值、非保證；無 baseline 不臆測加速比。
    """
    rate = episodes_per_second(episodes, elapsed_sec)
    text = (f"{rate:.3f} episodes/sec"
            f"（workers={_coerce_int(workers) or 1}，量測值）")
    try:
        baseline = float(baseline_eps_per_sec)
    except (TypeError, ValueError):
        baseline = 0.0
    if math.isfinite(baseline) and baseline > 0 and rate > 0:
        text += (f"；相對 baseline {baseline:.3f} episodes/sec "
                 f"量測加速比 x{rate / baseline:.2f}"
                 "（量測值，非保證，隨機器/牌組/sims 變動）")
    return text


def measure_throughput(collect_fn, episodes, workers=1,
                       clock=time.monotonic) -> dict:
    """量測蒐集吞吐（工具函式）。

    collect_fn(episodes) 執行蒐集；回傳 int 視為實際完成
    episodes 數，否則以 episodes 計。回傳 dict 含
    episodes/elapsed_sec/episodes_per_sec/workers 與
    format_throughput 字串。clock 可注入（測試）。
    """
    episodes = max(0, _coerce_int(episodes) or 0)
    try:
        start = float(clock())
    except Exception:
        start = 0.0
    result = collect_fn(episodes)
    try:
        elapsed = max(0.0, float(clock()) - start)
    except Exception:
        elapsed = 0.0
    if not math.isfinite(elapsed):
        elapsed = 0.0
    done = result if isinstance(result, int) and not isinstance(
        result, bool) else episodes
    done = max(0, min(done, episodes)) if episodes else max(0, done)
    return {"episodes": int(done), "elapsed_sec": elapsed,
            "episodes_per_sec": episodes_per_second(done, elapsed),
            "workers": _coerce_int(workers) or 1,
            "text": format_throughput(done, elapsed, workers)}


def plan_episode_rounds(episodes, workers) -> list:
    """把 1..episodes 切成每輪至多 workers 局（純函式）。

    每輪共用同一權重快照、輪間主程序更新權重，故輪大小
    = workers（陳舊上限一輪）；workers<=1 時每輪 1 局
    （等同單程序逐局更新節奏）。
    """
    episodes = max(0, _coerce_int(episodes) or 0)
    # 線B27：workers 超大原一輪塞入全部局共用陳舊快照，
    # 且 range list 無界；夾至 MAX_WORKERS（resolve 同上限）
    size = max(1, min(MAX_WORKERS, _coerce_int(workers) or 1))
    return [list(range(start, min(episodes, start + size - 1) + 1))
            for start in range(1, episodes + 1, size)]


def validate_episode_result(result) -> list:
    """驗證 worker 回傳格式（純函式）；回傳問題清單，空=合格。

    樣本須與單程序 buffer 格式一致：
    (state_tuple, pi, target)，state_tuple 為
    ((32,), (9,24), (5,24), (5,24)) 陣列、pi 為 (246,)
    且總和約 1（或全零異常局）、target 為 [-1, 1] 數值。
    """
    problems = []
    if not isinstance(result, dict):
        return ["result 不是 dict"]
    for key in ("episode", "winner", "steps", "samples"):
        if key not in result:
            problems.append(f"缺少欄位 {key}")
    # 線B27：episode/winner/steps 型別未驗，bool/字串原放行
    # 進統計與排序（episode 字串使彙總排序崩潰）
    # 線B31：episode 負值、winner 0.0/"0"、steps 0.0 原放行
    # 進統計/排序/梯度次數，型別與範圍一併嚴格驗證。
    if not isinstance(result.get("episode"), int) or isinstance(
            result.get("episode"), bool) \
            or result.get("episode", 0) < 1:
        problems.append("episode 不是正整數")
    if result.get("winner") is not None and (
            not isinstance(result.get("winner"), int)
            or isinstance(result.get("winner"), bool)
            or result.get("winner") not in (0, 1)):
        problems.append("winner 不是 0/1/None")
    samples = result.get("samples")
    if not isinstance(samples, list):
        problems.append("samples 不是 list")
        return problems
    if not isinstance(result.get("steps"), int) or isinstance(
            result.get("steps"), bool) \
            or result.get("steps") != len(samples):
        problems.append("steps 與 samples 長度不一致")
    for idx, sample in enumerate(samples):
        if not (isinstance(sample, (tuple, list))
                and len(sample) == 3):
            problems.append(f"samples[{idx}] 不是三元組")
            continue
        state, pi, target = sample
        if not (isinstance(state, (tuple, list))
                and len(state) == 4):
            problems.append(f"samples[{idx}] state 不是四元組")
            continue
        for part, shape in zip(state, STATE_SHAPES):
            # 線B31：bool/字串數字 state 原鑄 float 放行，
            # 與 buffer 嚴格 dtype 語意不一致；只認數值 kind。
            try:
                _kind = np.asarray(part).dtype.kind
            except (TypeError, ValueError):
                _kind = "O"  # ragged 陣列原驗證本身崩潰
            if _kind not in "fiu":
                problems.append(f"samples[{idx}] state 非數值")
                continue
            try:
                arr = np.asarray(part, dtype=np.float64)
            except (TypeError, ValueError):
                # 線B27：字串 state 原驗證本身崩潰而非回問題清單，
                # 主程序無法降級重蒐集
                problems.append(f"samples[{idx}] state 非數值")
                continue
            if arr.shape != shape:
                problems.append(
                    f"samples[{idx}] state shape "
                    f"{arr.shape} != {shape}")
            elif not np.isfinite(arr).all():
                # 線B22：NaN/Inf 狀態原放行進 buffer 污染訓練
                problems.append(
                    f"samples[{idx}] state 含非有限值")
        try:
            _pi_kind = np.asarray(pi).dtype.kind
        except (TypeError, ValueError):
            _pi_kind = "O"
        if _pi_kind not in "fiu":
            problems.append(f"samples[{idx}] pi 非數值")
            continue
        try:
            pi_arr = np.asarray(pi, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            problems.append(f"samples[{idx}] pi 非數值")
            continue
        if pi_arr.shape != (PI_SIZE,):
            problems.append(f"samples[{idx}] pi shape 不是 ({PI_SIZE},)")
        elif not np.isfinite(pi_arr).all() or (pi_arr < 0).any():
            # 線B22：負 pi（總和仍為 1）原放行，policy loss 反向
            problems.append(f"samples[{idx}] pi 含負值/非有限值")
        elif not (abs(pi_arr.sum() - 1.0) < 1e-3
                  or pi_arr.sum() == 0.0):
            problems.append(f"samples[{idx}] pi 總和不是約 1")
        # 線B31：target="0.5" 原 float() 放行進 buffer，
        # 與 B30 buffer 拒字串 target 語意不一致。
        if isinstance(target, bool) or not isinstance(
                target, (int, float, np.integer, np.floating)):
            problems.append(f"samples[{idx}] target 不是數值")
        elif not (-1.0 <= float(target) <= 1.0):
            problems.append(f"samples[{idx}] target 超出 [-1,1]")
        if len(problems) > 20:  # 避免異常時訊息爆炸
            break
    return problems


def empty_targeted_stats(opponent_names, main_name) -> dict:
    """targeted 統計初始結構（與 module_4_brain 既有格式一致）。

    Step54：附 league 統計（對手最新/歷史快照局數與勝負）。
    """
    from league_training import empty_league_stats
    from reward_system import empty_reward_stats
    return {"ok": True, "main_name": main_name, "episodes": 0,
            "league": empty_league_stats(),
            "reward": empty_reward_stats(),
            "wins": 0, "losses": 0, "draws": 0, "winrate": None,
            "per_opponent": {
                name: {"games": 0, "wins": 0, "losses": 0,
                       "draws": 0, "winrate": None}
                for name in opponent_names}}


def update_targeted_stats(stats, result) -> dict:
    """以一局結果更新 targeted 統計（就地修改並回傳）。

    result 須含 opp_name/main_is_first/winner。勝率算法與
    單程序路徑一致：(wins + 0.5*draws) / games，四捨五入
    4 位。平行蒐集完成順序不影響統計（計數可交換），
    但呼叫端仍應依 episode 排序後逐局更新，使進度回報
    的中途統計與單程序一致。
    """
    entry = stats["per_opponent"][result["opp_name"]]
    main_player = 0 if result["main_is_first"] else 1
    entry["games"] += 1
    stats["episodes"] += 1
    key = ("wins" if result["winner"] == main_player else
           "losses" if result["winner"] in (0, 1) else "draws")
    entry[key] += 1
    stats[key] += 1
    for stat in (entry, stats):
        total = stat.get("games", stat.get("episodes"))
        if total:
            stat["winrate"] = round(
                (stat["wins"] + 0.5 * stat["draws"]) / total, 4)
    # Step54：league 分源統計（舊 stats 無 league 欄位時跳過，
    # 相容既有呼叫端自建的 stats dict）。
    if isinstance(stats.get("league"), dict):
        from league_training import update_league_stats
        update_league_stats(stats["league"], result)
    # Step55：正反方獎勵統計（舊結果無 reward 時跳過）
    if isinstance(stats.get("reward"), dict):
        from reward_system import update_reward_stats
        update_reward_stats(stats["reward"], result)
    return stats


def aggregate_targeted_stats(results, opponent_names,
                             main_name) -> dict:
    """依 episode 排序彙總 targeted 統計（純函式）。

    平行 worker 完成順序任意；排序後彙總保證與單程序
    逐局統計完全一致（配對輪替由 episode 決定，見
    module_4_brain.targeted_pair_indices）。
    """
    stats = empty_targeted_stats(opponent_names, main_name)
    for result in sorted(results, key=lambda r: r["episode"]):
        update_targeted_stats(stats, result)
    return stats


def snapshot_state_dict(state_dict) -> dict:
    """把模型 state_dict 轉為可 pickle 的 CPU numpy 快照。

    主程序模型可能在 CUDA 上；轉 numpy 後 worker 以 CPU
    載入，不傳遞 CUDA tensor。複本避免主程序後續更新
    權重時污染已排入佇列的快照。
    """
    snapshot = {}
    if not isinstance(state_dict, dict):
        return snapshot  # 線B27：非 dict 原 dict() 轉換崩潰
    for key, value in state_dict.items():
        if hasattr(value, "detach"):
            # 線BK255：浮點正規化 float32 再轉 numpy
            # （同 league_training.snapshot_state_dict）。
            tensor = value.detach().cpu()
            if hasattr(tensor, "is_floating_point") \
                    and tensor.is_floating_point() \
                    and str(tensor.dtype) != "torch.float32":
                tensor = tensor.float()
            snapshot[key] = tensor.numpy().copy()
        else:
            arr = np.array(value, copy=True)
            if arr.dtype.kind == "f" \
                    and arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            snapshot[key] = arr
    return snapshot


def torch_parallel_ready():
    """檢查真實 torch 是否可用於平行 worker；回 (bool, 理由)。

    stub torch（測試假模組：無 __version__/set_num_threads）
    或未安裝時回 False，呼叫端應明示警告並退回單程序，
    不假裝平行成功。
    """
    try:
        import torch
    except Exception as e:
        return False, f"torch 無法 import（{e}）"
    missing = [name for name in ("__version__", "set_num_threads",
                                 "from_numpy", "no_grad")
               if not hasattr(torch, name)]
    if missing:
        return False, ("torch 缺少 " + "/".join(missing)
                       + "（stub 或不完整安裝）")
    return True, f"torch {torch.__version__}"


def limit_worker_threads() -> None:
    """限制本程序（worker）torch/BLAS 執行緒為 1。

    環境變數須在 BLAS 載入前設定才完全生效；spawn 子程序
    可能已因 import 主模組載入 torch，故同時呼叫
    torch.set_num_threads(1)。set_num_interop_threads
    只能呼叫一次且須在平行工作開始前，失敗忽略。
    """
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
    except Exception:
        pass  # 無 torch 時由 torch_parallel_ready 在主程序擋下


# --- worker 端（模組層級，spawn 可 pickle）---
_WORKER_CONTEXT = None
_WORKER_DB = None
_WORKER_MODEL = None
_WORKER_EVALUATOR = None
# Step54：league 歷史快照對手模型（與主模型分開載入權重，
# 凍結對手不被最新快照覆寫；逐局依 task 載入指定快照）。
_WORKER_OPPONENT_MODEL = None
_WORKER_OPPONENT_EVALUATOR = None


def init_worker(context) -> None:
    """Pool initializer：存入唯讀 context 並限制執行緒。

    context: {cards, decks, sims, dirichlet_alpha,
    dirichlet_epsilon, fpu_reduction, temp_moves, tau_init,
    tau_final}；可選 evaluator（僅供同程序測試注入，
    callable 不可 pickle，傳入 spawn pool 會使建立失敗
    並觸發降級，不會假裝平行）。
    """
    global _WORKER_CONTEXT, _WORKER_DB, _WORKER_MODEL
    global _WORKER_EVALUATOR
    global _WORKER_OPPONENT_MODEL, _WORKER_OPPONENT_EVALUATOR
    limit_worker_threads()
    _WORKER_CONTEXT = dict(context) if isinstance(
        context, dict) else {}  # 線B27：字串 context 原崩潰
    _WORKER_DB = None
    _WORKER_MODEL = None
    _WORKER_EVALUATOR = None
    _WORKER_OPPONENT_MODEL = None
    _WORKER_OPPONENT_EVALUATOR = None


def _worker_db():
    global _WORKER_DB
    if _WORKER_DB is None:
        from module_1_database import CardDatabase
        db = CardDatabase.__new__(CardDatabase)
        db.db_path = ""
        db.cards = _WORKER_CONTEXT.get("cards") or {}
        db.hash_index = []
        _WORKER_DB = db
    return _WORKER_DB


def _worker_evaluator(state_dict_snapshot):
    """以快照更新 worker 模型（快取模型物件，逐局載入權重）。"""
    global _WORKER_MODEL, _WORKER_EVALUATOR
    injected = _WORKER_CONTEXT.get("evaluator")
    if injected is not None:
        return injected
    import torch
    from module_4_brain import SVAlphaNetV2, make_torch_evaluator
    if _WORKER_MODEL is None:
        _WORKER_MODEL = SVAlphaNetV2()
        _WORKER_EVALUATOR = make_torch_evaluator(
            _WORKER_MODEL, torch.device("cpu"))
    if isinstance(state_dict_snapshot, dict) and state_dict_snapshot:
        _WORKER_MODEL.load_state_dict({
            key: torch.from_numpy(np.array(value, copy=True))
            for key, value in state_dict_snapshot.items()})
    _WORKER_MODEL.eval()
    return _WORKER_EVALUATOR


def _worker_opponent_evaluator(state_dict_snapshot):
    """league 歷史快照對手 evaluator（Step54，獨立模型物件）。

    測試注入：context opponent_evaluator 優先；只有 evaluator
    注入時共用之（stub 無法載入快照，僅供同程序測試）。
    """
    global _WORKER_OPPONENT_MODEL, _WORKER_OPPONENT_EVALUATOR
    injected = _WORKER_CONTEXT.get("opponent_evaluator")
    if injected is not None:
        return injected
    if _WORKER_CONTEXT.get("evaluator") is not None:
        return _WORKER_CONTEXT["evaluator"]
    import torch
    from module_4_brain import SVAlphaNetV2, make_torch_evaluator
    if _WORKER_OPPONENT_MODEL is None:
        _WORKER_OPPONENT_MODEL = SVAlphaNetV2()
        _WORKER_OPPONENT_EVALUATOR = make_torch_evaluator(
            _WORKER_OPPONENT_MODEL, torch.device("cpu"))
    if isinstance(state_dict_snapshot, dict) and state_dict_snapshot:
        _WORKER_OPPONENT_MODEL.load_state_dict({
            key: torch.from_numpy(np.array(value, copy=True))
            for key, value in state_dict_snapshot.items()})
    _WORKER_OPPONENT_MODEL.eval()
    return _WORKER_OPPONENT_EVALUATOR


def collect_episode_task(task) -> dict:
    """worker 任務：蒐集一局自我對局樣本（模組層級可 pickle）。

    task: {episode, i0, i1, opp_idx, opp_name, main_is_first,
    seed, state_dict, opponent_source, opponent_label,
    opponent_state_dict}。Step54 league 歷史局
    （opponent_source="league"）：對手方以
    opponent_state_dict 凍結快照決策、其樣本不進訓練
    （samples 只含主方，避免學回舊策略）；最新局雙方共用
    state_dict、雙方樣本都訓練（反方同步變強）。
    i0/i1 為 context decks 索引（先攻/
    後攻），配對邏輯由主程序決定（課程/targeted 輪替皆
    在主程序，worker 不自行配對，統計才正確）。
    seed 逐局固定：結果與被分派到哪個 worker 無關。
    回傳格式見 validate_episode_result；samples 與單程序
    buffer 格式完全一致。蒐集迴圈語意與
    module_4_brain.train_offline_v2 單程序迴圈相同
    （Dirichlet/FPU/溫度退火/pi 目標不變），等價性由
    tests/test_step49a.py 以同 seed 對照驗證。
    """
    if _WORKER_CONTEXT is None:
        raise RuntimeError(
            "worker context 未初始化（init_worker 未執行）")
    if not isinstance(task, dict):
        raise ValueError("collect_episode_task task 不是 dict")
    start = time.monotonic()
    # 線B27：seed 字串/NaN/bool 原 int() 崩潰 worker 整批降級
    # 後主程序重蒐集同樣崩潰；壞 seed 視同未指定。
    seed = task.get("seed")
    if isinstance(seed, bool):
        seed = None
    elif seed is not None:
        try:
            seed = int(seed)
        except (TypeError, ValueError, OverflowError):
            seed = None
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        try:
            import torch
            torch.manual_seed(seed % (2 ** 63))
        except Exception:
            pass
    ctx = _WORKER_CONTEXT
    db = _worker_db()
    decks = ctx.get("decks")
    if not isinstance(decks, (list, tuple)) or not decks:
        raise ValueError("worker context decks 缺失/格式錯誤")
    for _k in ("i0", "i1"):
        _idx = task.get(_k)
        if not isinstance(_idx, int) or isinstance(_idx, bool) \
                or not (0 <= _idx < len(decks)):
            raise ValueError(
                f"collect_episode_task {_k} 索引越界：{_idx!r}")
    evaluator = _worker_evaluator(task.get("state_dict"))
    opponent_source = task.get("opponent_source") or "current"
    main_side = None
    opponent_evaluator = evaluator
    if opponent_source == "league" \
            and task.get("main_is_first") is not None:
        main_side = 0 if task["main_is_first"] else 1
        opponent_evaluator = _worker_opponent_evaluator(
            task.get("opponent_state_dict"))
    from module_2_simulator import SVHeadlessEnv
    from module_4_brain import (episode_reward, reward_shaping,
                                run_single_determinized_tree,
                                sample_action_from_pi,
                                temperature_for_step)
    from reward_system import (aggression_reward,
                               aggression_snapshot,
                               fusion_adjust_for_action,
                               value_target)
    env = SVHeadlessEnv(decks[task["i0"]], decks[task["i1"]])
    traj = []
    while not env.done and len(traj) < MAX_SELF_PLAY_STEPS:
        hidden_pool = (env.hands[1 - env.active]
                       + env.decks[1 - env.active])
        active_evaluator = (
            opponent_evaluator
            if main_side is not None and env.active != main_side
            else evaluator)
        pi, _ = run_single_determinized_tree(
            env, None, db, "cpu", hidden_pool,
            sims=ctx.get("sims", 32), evaluator=active_evaluator,
            fpu_reduction=ctx.get("fpu_reduction", 0.2),
            dirichlet_alpha=ctx.get("dirichlet_alpha", 0.0),
            dirichlet_epsilon=ctx.get("dirichlet_epsilon", 0.0),
            # Step321 Gumbel completed-Q（同單程序訓練路徑）
            gumbel_target=True)
        # 線LD255 進攻性獎勵（與單程序/沙盒同公式）
        _actor = env.active
        _agg_before = aggression_snapshot(env, _actor)
        try:
            _mask = env.get_legal_mask()
            _meaningful = bool(any(
                _mask[i] > 0 for i in range(len(_mask))
                if i != 158))
        except Exception:
            _meaningful = False
        _state_tuple = env.encode_structured_state(db)
        _shaping = reward_shaping(env, _actor)
        # 線LF255：動作前戰略勢能 Φ（公開資訊+對手牌型先驗）
        from opponent_model import strategic_potential
        _prior = (decks[task["i1"]] if env.active == 0
                  else decks[task["i0"]])
        _phi_before = strategic_potential(env, env.active, _prior)
        tau = temperature_for_step(
            len(traj), temp_moves=ctx.get("temp_moves", 30),
            tau_init=ctx.get("tau_init", 1.0),
            tau_final=ctx.get("tau_final", 0.1))
        # 線ME255：pi 目標與採樣同步遮罩漏打臉結束。
        try:
            if any(_mask[127 + _i * 6] > 0 for _i in range(5)):
                pi = np.array(pi, copy=True)
                pi[158] = 0
                if pi.sum() > 0:
                    pi = pi / pi.sum()
        except Exception:
            pass
        _action = sample_action_from_pi(pi, tau)
        _fusion_adj = fusion_adjust_for_action(
            env, _actor, _action)
        if not env.step(_action):
            _agg = aggression_reward(
                _agg_before, _agg_before, 158,
                meaningful=_meaningful)
            if not env.step(158):
                traj.append((_state_tuple, pi, _actor, _shaping,
                             _agg, 0.0, 0.0))
                break
        else:
            _agg = aggression_reward(
                _agg_before,
                aggression_snapshot(env, _actor),
                _action, meaningful=_meaningful)
        from opponent_model import (strategic_bonus,
                                    strategic_potential)
        _bonus = strategic_bonus(
            _phi_before, strategic_potential(env, _actor, _prior))
        traj.append((_state_tuple, pi, _actor, _shaping,
                     _agg, _bonus, _fusion_adj))
    truncated = not env.done
    if truncated:
        traj = []  # 截斷局勝負未知，樣本不進訓練（不假裝和局目標）
    samples = []
    skipped_opponent = 0
    for _entry in traj:
        state_tuple, pi, player, shaping = _entry[:4]
        _agg = _entry[4] if len(_entry) > 4 else 0.0
        _bonus = _entry[5] if len(_entry) > 5 else 0.0
        _fusion_adj = _entry[6] if len(_entry) > 6 else 0.0
        # Step54：歷史局凍結對手樣本不訓練（pi 為舊策略）
        if main_side is not None and player != main_side:
            skipped_opponent += 1
            continue
        # Step55：零和獎勵 target（勝+1/敗-1/和0+shaping
        # +回合效率），與單程序完全一致
        target = value_target(env.winner, player, shaping,
                              env.turn, aggression=_agg,
                              strategic_bonus=_bonus,
                              fusion_adjust=_fusion_adj)
        samples.append((state_tuple, pi, target))
    return {"episode": task["episode"], "i0": task["i0"],
            "i1": task["i1"], "opp_idx": task.get("opp_idx"),
            "opp_name": task.get("opp_name"),
            "main_is_first": task.get("main_is_first"),
            "opponent_source": opponent_source,
            "opponent_label": task.get("opponent_label"),
            "samples_trained": len(samples),
            "samples_skipped_opponent": skipped_opponent,
            "winner": env.winner, "truncated": truncated,
            "steps": len(samples),
            "turn": env.turn, "reward": episode_reward(env),
            "samples": samples,
            "elapsed_sec": time.monotonic() - start,
            "pid": os.getpid()}


def parallel_smoke_task(task) -> dict:
    """spawn 健康檢查任務（模組層級可 pickle，不需 torch）。

    主程序在正式蒐集前以此驗證 pool 能建立、任務可
    pickle、worker 可回傳；失敗即降級單程序，不浪費
    一輪正式蒐集才發現。
    """
    return {"episode": task.get("episode", 0), "pid": os.getpid(),
            "ok": True}


class ParallelCollector:
    """multiprocessing 蒐集器：失敗明示警告並降級單程序。

    workers<=1 時不建立 pool，collect 直接循序執行
    （與舊路徑等價）。workers>1 時以 spawn context 建立
    pool（Windows 預設即 spawn；Linux 明示 spawn 以與
    Windows 行為一致、避免 fork 後 torch 執行緒狀態問題）。
    pool 建立或 map 失敗：記錄 fallback_reason、log 警告、
    以 fallback_fn（或 worker_fn 本身）在主程序循序重跑
    本批任務（本批結果尚未交付呼叫端，不會重複計入），
    之後批次直接循序，不反覆重試壞掉的 pool。
    """

    def __init__(self, workers, initializer=None, initargs=(),
                 log=print, pool_factory=None):
        # 線B31：workers="x"/Inf 原 int() 崩潰、workers=100
        # 直接建 100 個 pool 程序（繞過 resolve 上限）；
        # 壞值退單程序、夾至 MAX_WORKERS。initargs 字串原
        # 逐字元拆成參數，改單一參數傳遞。
        _w = _coerce_int(workers)
        self.workers = max(1, min(MAX_WORKERS, _w or 1))
        self._initializer = initializer
        self._initargs = (tuple(initargs)
                          if isinstance(initargs, (list, tuple))
                          else (initargs,))
        self._log = log or (lambda *a, **k: None)
        self._pool_factory = pool_factory
        self._pool = None
        self.fallback_reason = None
        self.parallel_used = False

    @property
    def mode(self) -> str:
        if self.parallel_used and not self.fallback_reason:
            return "parallel"
        if self.fallback_reason:
            return "fallback_single"
        return "single"

    def _warn_fallback(self, reason) -> None:
        if self.fallback_reason is None:
            self.fallback_reason = str(reason)
            self._log(
                f"[Parallel] 警告：平行蒐集失敗（{reason}），"
                "退回單程序蒐集；本次訓練不會假裝平行成功。",
                flush=True)
        self._close_pool()

    def _close_pool(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            try:
                pool.terminate()
            except Exception:
                pass
            try:
                pool.join()
            except Exception:
                pass

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
                self._pool.join()
            except Exception:
                self._close_pool()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _ensure_pool(self):
        if self._pool is not None:
            return self._pool
        if self._pool_factory is not None:
            self._pool = self._pool_factory(
                self.workers, self._initializer, self._initargs)
        else:
            ctx = multiprocessing.get_context("spawn")
            self._pool = ctx.Pool(
                processes=self.workers,
                initializer=self._initializer,
                initargs=self._initargs)
        return self._pool

    def probe(self) -> bool:
        """建立 pool 並跑 smoke 任務驗證 spawn；失敗降級回 False。"""
        if self.workers <= 1 or self.fallback_reason:
            return False
        try:
            pool = self._ensure_pool()
            results = pool.map(
                parallel_smoke_task,
                [{"episode": i} for i in range(self.workers)])
            if not all(r.get("ok") for r in results):
                raise RuntimeError("smoke 任務回傳異常")
            self.parallel_used = True
            return True
        except Exception as e:
            self._warn_fallback(f"spawn 健康檢查失敗：{e}")
            return False

    def collect(self, tasks, worker_fn, fallback_fn=None) -> list:
        """蒐集一批任務，回傳依 episode 排序的結果清單。

        平行失敗時以 fallback_fn（預設 worker_fn）在主程序
        循序執行同一批任務；循序執行本身再失敗則拋出
        （蒐集邏輯錯誤不掩蓋）。
        """
        # 線B31：tasks 為字串/dict 原逐字元/逐鍵當任務，
        # 錯誤訊息誤導且可能誤跑；明示 ValueError。
        if isinstance(tasks, (str, bytes, dict)) or tasks is None:
            raise ValueError("collect tasks 須為任務清單")
        if not callable(worker_fn):
            raise ValueError("collect worker_fn 不可呼叫")
        tasks = list(tasks)
        if not tasks:
            return []
        sequential = fallback_fn or worker_fn

        def _complete(results):
            # 模型線E2：結果 episode 集合須與任務完全一致，
            # 缺局/重局會使訓練樣本靜默遺失或重複計入。
            try:
                got = sorted(r["episode"] for r in results)
                want = sorted(t["episode"] for t in tasks)
            except Exception:
                return False
            return got == want

        def _sequential():
            results = [sequential(t) for t in tasks]
            if not _complete(results):
                raise RuntimeError(
                    "蒐集結果 episode 與任務不一致"
                    f"（任務 {[t.get('episode') for t in tasks]}、"
                    f"結果 {[r.get('episode') if isinstance(r, dict) else r for r in results]}）")
            return sorted(results, key=lambda r: r["episode"])

        if self.workers <= 1 or self.fallback_reason:
            return _sequential()
        try:
            pool = self._ensure_pool()
            results = pool.map(worker_fn, tasks)
            if not _complete(results):
                raise RuntimeError(
                    "worker 回傳 episode 與任務不一致")
            self.parallel_used = True
        except Exception as e:
            self._warn_fallback(e)
            return _sequential()
        return sorted(results, key=lambda r: r["episode"])
