# -*- coding: utf-8 -*-
"""平行雙臂訓練（Nai 2026-12-17 核准做進 UI）。

A 臂＝現行 data/，B 臂＝data_arm_b/ 子程序（SV_DATA_DIR
隔離＋旋鈕環境變數）。B 臂為 A 臂真克隆：同起點模型/
狀態/buffer，total_steps 不歸零——guard/探索率/教師糾正/
蒸餾率/entropy/shaping 全以 total_steps 退火，歸零等於
同時改第二個變量。單變量 A/B，判讀以同段步數對齊。

安全紅線：建立 B 臂只複製不刪不覆寫 A 臂；B 臂目錄已
存在明示拒絕覆蓋；停止 B 臂只停子程序。
契約 246/47/24（Step340 職業身分，Nai 核准）。
"""
import json
import math
import os
import shutil
import sys
import time

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ARM_B_DIRNAME = "data_arm_b"
MANIFEST_NAME = "parallel_arm.json"

# 改動項目下拉：(key, 顯示名, 環境變數 dict)
# A 臂維持預設（dropout 0/replay 2.0/beta 0.5，Step338）。
# beta 臂兩臂同 ratio，判讀以同段步數對齊即可。
KNOB_OPTIONS = (
    # Step347：pi mix 1.0 已併主線為預設（判讀 +4.5/−1.5pp
    # 灰區，Nai 拍板併），標籤覆蓋率升首選；mix 兩臂一致
    # 1.0，本旋鈕只改抽樣倍率，弱:強比例不變、MAX 不變。
    # 啟用兩臂 buffer 同步隔離（舊標籤混入會污染對照）。
    ("search_coverage_x2", "搜尋覆蓋率 ×2（2% → 4%）",
     {"SV_SEARCH_DISTILL_MULT": "2.0"}),
    # pi mix 回退對照（併主線後保留量測/回退路徑）。
    ("search_pi_mix_075", "搜尋 pi mix 1.0 → 0.75（回退對照）",
     {"SV_SEARCH_PI_MIX": "0.75"}),
    # 職業身分回退對照（併主線後保留量測/回退路徑）。
    ("class_identity_off", "職業身分 1 → 0（回退對照）",
     {"SV_CLASS_IDENTITY": "0", "SV_CLASS_DROPOUT": "0"}),
    ("awr_beta_1", "AWR beta 0.5 → 1.0", {"SV_AWR_BETA": "1.0"}),
    ("awr_beta_025", "AWR beta 0.5 → 0.25",
     {"SV_AWR_BETA": "0.25"}),
    ("replay1", "replay ratio 2 → 1（回退對照）",
     {"SV_REPLAY_RATIO": "1"}),
    ("dropout01", "dropout 0 → 0.10（回退對照）",
     {"SV_DROPOUT": "0.10"}),
    ("none", "無改動（同設定對照，量噪音）", {}),
)

# 建立 B 臂時自 A 臂複製的檔案（同起點真克隆，含 buffer：
# A 臂 buffer 非空、B 從空會使早期訓練分布不對稱）。
_COPY_FILES = (
    "ladder_sandbox.json",
    "ladder_sandbox_meta_only.json",
    "ladder_cr.json",
    "sandbox_selected_meta.json",
    "sandbox_selected_user_decks.json",
    "sandbox_weak_deck_weight.json",
    "meta_archetypes.json",
    "cards.json",
    "sandbox_training_buffer.npz",
)
_COPY_DIRS = ("decks", "osfp_pool")
_COPY_JSON = ("osfp_pool.json",)


def knob_by_key(key):
    for k, label, env in KNOB_OPTIONS:
        if k == key:
            return {"key": k, "label": label, "env": dict(env)}
    return None


def arm_b_dir(base_dir=None) -> str:
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    return os.path.join(base, ARM_B_DIRNAME)


def arm_a_dir(base_dir=None) -> str:
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    return os.path.join(base, "data")


def load_manifest(base_dir=None):
    path = os.path.join(arm_b_dir(base_dir), MANIFEST_NAME)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def create_arm_b(base_dir=None, knob_key="search_coverage_x2",
                 weights_path=None, now=None) -> dict:
    """建立 B 臂：複製選定模型與沙盒狀態，buffer 從空。

    B 臂目錄已存在（含 manifest 或任何檔案）明示拒絕，
    不覆蓋。A 臂只讀不寫。回 {ok, message, manifest}。
    """
    knob = knob_by_key(knob_key)
    if knob is None:
        return {"ok": False,
                "message": f"未知改動項目：{knob_key}",
                "manifest": None}
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    src_dir = arm_a_dir(base)
    dst_dir = arm_b_dir(base)
    if os.path.isdir(dst_dir) and os.listdir(dst_dir):
        return {"ok": False,
                "message": "B 臂目錄已存在，不覆蓋："
                           f"{dst_dir}（要重建請先自行改名"
                           "或刪除該目錄）",
                "manifest": load_manifest(base)}
    # 選定模型：weights_path 指定優先，否則沙盒選定/現役
    model_src = None
    if weights_path and os.path.isfile(str(weights_path)) \
            and os.path.getsize(str(weights_path)) > 0:
        model_src = os.path.abspath(str(weights_path))
    else:
        try:
            from model_registry import load_sandbox_selected_model
            candidate = load_sandbox_selected_model(base)
            if os.path.isfile(candidate) \
                    and os.path.getsize(candidate) > 0:
                model_src = candidate
        except Exception:
            model_src = None
    if model_src is None:
        return {"ok": False,
                "message": "找不到可複製的選定模型（A 臂尚無"
                           "權重），先訓練或選模型再建立 B 臂",
                "manifest": None}
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    # 模型複本放 B 臂現役位置＋model_backups 同名複本，
    # B 臂選定指向複本，訓練寫回不碰 A 臂檔。
    model_name = os.path.basename(model_src)
    dst_model = os.path.join(dst_dir, "sv_eval_model_v2.pt")
    shutil.copy2(model_src, dst_model)
    copied.append("sv_eval_model_v2.pt")
    backup_dir = os.path.join(dst_dir, "model_backups")
    os.makedirs(backup_dir, exist_ok=True)
    shutil.copy2(model_src, os.path.join(backup_dir, model_name))
    copied.append(f"model_backups/{model_name}")
    with open(os.path.join(dst_dir, "sandbox_selected_model.json"),
              "w", encoding="utf-8") as f:
        json.dump({"weights_path": os.path.join(
            ARM_B_DIRNAME, "model_backups", model_name)},
            f, ensure_ascii=False)
    for name in _COPY_FILES + _COPY_JSON:
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
            copied.append(name)
    for name in _COPY_DIRS:
        src = os.path.join(src_dir, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dst_dir, name),
                            dirs_exist_ok=True)
            copied.append(name + "/")
    # train_state：原樣複製含 total_steps。步數是退火時鐘
    # （guard/探索/教師/entropy/shaping），歸零會讓 B 臂
    # 回到熱身期設定、與 A 臂成熟期設定混雜，旋鈕效應
    # 無法歸因；同段步數判讀扣 manifest a_start_steps。
    train_state = {}
    try:
        with open(os.path.join(src_dir, "sandbox_train_state.json"),
                  encoding="utf-8-sig") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            train_state = loaded
    except (OSError, ValueError):
        pass
    start_steps = train_state.get("total_steps")
    with open(os.path.join(dst_dir, "sandbox_train_state.json"),
              "w", encoding="utf-8") as f:
        json.dump(train_state, f, ensure_ascii=False)
    copied.append("sandbox_train_state.json（步數保留）")
    manifest = {
        "knob_key": knob["key"],
        "knob_label": knob["label"],
        "env": knob["env"],
        "model_source": model_src,
        "model_name": model_name,
        "a_start_steps": start_steps,
        "created_at": time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(now if now is not None else time.time())),
        "copied": copied,
    }
    with open(os.path.join(dst_dir, MANIFEST_NAME),
              "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return {"ok": True,
            "message": f"B 臂已建立：{knob['label']}，模型複本"
                       f" {model_name}，buffer 從空開始",
            "manifest": manifest}


def arm_status(data_dir) -> dict:
    """讀一臂狀態（只讀）：步數/buffer 筆數/模型/弱標籤。

    buffer 筆數讀 npz metadata（缺檔明示 None 不捏造）；
    弱標籤取 log 尾巴最近一行搜尋蒸餾標籤前段。
    """
    status = {"data_dir": data_dir, "total_steps": None,
              "buffer_samples": None, "buffer_cumulative": None,
              "model_name": None, "weak_labels": None,
              "exists": os.path.isdir(data_dir)}
    if not status["exists"]:
        return status
    try:
        with open(os.path.join(data_dir, "sandbox_train_state.json"),
                  encoding="utf-8-sig") as f:
            state = json.load(f)
        if isinstance(state, dict):
            status["total_steps"] = state.get("total_steps")
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(data_dir,
                               "sandbox_selected_model.json"),
                  encoding="utf-8-sig") as f:
            stored = json.load(f).get("weights_path")
        if stored:
            status["model_name"] = os.path.basename(str(stored))
    except (OSError, ValueError):
        pass
    buf = os.path.join(data_dir, "sandbox_training_buffer.npz")
    if os.path.isfile(buf):
        try:
            import numpy as np
            with np.load(buf) as data:
                meta_raw = data["metadata"] \
                    if "metadata" in data.files else None
            if meta_raw is not None:
                meta = json.loads(str(meta_raw))
                status["buffer_samples"] = meta.get("samples")
                status["buffer_cumulative"] = \
                    meta.get("cumulative_added")
        except Exception:
            pass
    log_path = os.path.join(data_dir, "ladder_sandbox_log.txt")
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-200:]
        for line in reversed(lines):
            if "標籤" in line and "搜尋" in line:
                status["weak_labels"] = line.strip()[-160:]
                break
    except OSError:
        pass
    return status


def format_arm_status(a_status, b_status, manifest=None) -> str:
    def _fmt(s):
        if not s or not s.get("exists"):
            return "尚無"
        steps = s.get("total_steps")
        buf = s.get("buffer_samples")
        return (f"步數 {steps if steps is not None else '—'}"
                f"／buffer {buf if buf is not None else '—'} 筆"
                f"／模型 {s.get('model_name') or '—'}")
    knob = (manifest or {}).get("knob_label") or "未建立"
    lines = [f"A 臂（對照）：{_fmt(a_status)}",
             f"B 臂（{knob}）：{_fmt(b_status)}"]
    a_steps = (a_status or {}).get("total_steps")
    b_steps = (b_status or {}).get("total_steps")
    # 兩臂步數皆含建立前累計，扣 manifest 起點才是同段步數
    start = (manifest or {}).get("a_start_steps")
    if isinstance(a_steps, (int, float)) \
            and isinstance(start, (int, float)):
        b_delta = (int(b_steps - start)
                   if isinstance(b_steps, (int, float)) else "—")
        lines.append(
            f"同段步數：A {int(a_steps - start)}／B {b_delta}"
            "（判讀以步數對齊，不以牆鐘）")
    for tag, s in (("A", a_status), ("B", b_status)):
        if s and s.get("weak_labels"):
            lines.append(f"{tag} 弱標籤：{s['weak_labels']}")
    return "\n".join(lines)


def build_arm_b_command(base_dir=None, hours=8.0, games=6,
                        agents=10, workers=-1, policy="model",
                        sandbox_mode="meta_only",
                        copies_per_deck=10, python_exe=None):
    """B 臂子程序指令＋環境（純函式供測試）。

    直接跑 main.py --mode sandbox，不走 start_ui.bat
    自動 pull；SV_DATA_DIR/SV_ARM/旋鈕走環境變數。
    """
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    manifest = load_manifest(base) or {}
    env = dict(os.environ)
    env["SV_DATA_DIR"] = arm_b_dir(base)
    env["SV_ARM"] = "arm_b"
    env["SV_AI_NO_AUTO_UPDATE"] = "1"
    for key, value in (manifest.get("env") or {}).items():
        env[str(key)] = str(value)
    # stdout 導向 arm_b_stdout.log 檔案時 Python 預設 block
    # buffering，log 長時間 0 bytes、監控只能看
    # ladder_sandbox_log.txt。用 env 而非指令 -u：env 會傳給
    # spawn worker 子程序（-u 不傳），且 frozen exe 不會因
    # 未知參數 -u 報錯。置於旋鈕迴圈後，旋鈕不得覆寫。
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [python_exe or sys.executable,
           os.path.join(base, "main.py"),
           "--mode", "sandbox",
           "--hours", str(hours),
           "--sandbox-games", str(games),
           "--sandbox-agents", str(agents),
           "--sandbox-workers", str(workers),
           "--sandbox-policy", str(policy),
           "--sandbox-mode", str(sandbox_mode),
           "--sandbox-copies", str(copies_per_deck)]
    return cmd, env


def format_compare_eval(a_record, b_record, manifest=None) -> str:
    """兩臂對照評估結果並排（純函式）。"""
    def _side(tag, record):
        if not record or not record.get("ok", True) \
                and record.get("error"):
            return f"{tag}：評估失敗 {record.get('error') if record else '無結果'}"
        rows = []
        for key in ("heuristic", "snapshot", "random"):
            opp = (record.get("opponents") or {}).get(key)
            if not opp:
                continue
            label = {"heuristic": "啟發式", "snapshot": "快照",
                     "random": "隨機"}[key]
            wr = opp.get("winrate")
            ci = ""
            if opp.get("ci_low") is not None:
                ci = (f"（CI {opp['ci_low'] * 100:.1f}–"
                      f"{opp['ci_high'] * 100:.1f}%）")
            first = (opp.get("first") or {}).get("winrate")
            second = (opp.get("second") or {}).get("winrate")
            split = ""
            if first is not None and second is not None:
                split = (f" 先攻 {first * 100:.0f}%／"
                         f"後攻 {second * 100:.0f}%")
            rows.append(
                f"{label} {wr * 100:.1f}%{ci}{split}"
                if wr is not None else f"{label} —")
        steps = record.get("train_total_steps")
        return (f"{tag}（步數 {steps if steps is not None else '—'}）："
                + "；".join(rows))
    knob = (manifest or {}).get("knob_label") or "B 臂"
    lines = [
        "平行雙臂對照評估（每對手 200 局，步數對齊判讀）",
        _side("A 臂（對照）", a_record),
        _side(f"B 臂（{knob}）", b_record),
    ]
    # Step346：配對差＋discordant m（同 seed/配對才算，
    # 缺逐局明示無法計算，不以總勝率反推）
    lines.extend(format_discordant_lines(a_record, b_record))
    lines.append(
        "判讀看配對差 CI 與 m（非兩勝率 CI 重疊與否）；"
        "CI 跨 0 或 |z|<1.96 屬灰區，併看步數差，"
        "強結論走新 seed 確認/SPRT。")
    return "\n".join(lines)



# ---------- Step346：discordant m 配對判讀 ----------
# 對照評估兩臂同 BENCH_SEED、同 games、同快照、同牌組順序，
# run_matchup 的 pairing（牌組對/先後攻）與 game_seed 序列只
# 由局號決定，故逐局以 (對手, g) 對齊即真配對。逐局 outcome
# 缺失或配對鍵不一致時明示無法計算，不以總勝率反推 m。
_OUTCOME_SCORE = {"win": 1.0, "draw": 0.5, "lose": 0.0}
_OPP_LABELS = {"heuristic": "啟發式", "snapshot": "快照",
               "random": "隨機"}


def discordant_stats(a_record, b_record):
    """兩臂逐局配對統計（純函式）。

    回 {opponent: {n, b, c, m, draw_disc, paired_diff,
    ci_low, ci_high, z} 或 {"error": 原因}}。
    b=A勝B敗、c=A敗B勝、m=b+c（McNemar discordant）；
    draw_disc=一方和局另一方勝/敗的不一致局數；
    paired_diff=B−A 配對平均分差（勝1/和0.5/敗0），
    95%CI 以逐局分差標準誤計（配對設計，勿用兩獨立
    勝率 CI 相減）；z=(c−b)/sqrt(m) 為符號檢定近似。
    """
    a_opps = (a_record or {}).get("opponents") or {}
    b_opps = (b_record or {}).get("opponents") or {}
    stats = {}
    for key in ("heuristic", "snapshot", "random"):
        if key not in a_opps and key not in b_opps:
            continue
        a_out = (a_opps.get(key) or {}).get("outcomes")
        b_out = (b_opps.get(key) or {}).get("outcomes")
        if not a_out or not b_out:
            stats[key] = {"error": "逐局 outcome 缺失"
                          "（舊紀錄或未啟用 collect_outcomes）"}
            continue
        if len(a_out) != len(b_out):
            stats[key] = {"error": f"兩臂局數不一致"
                          f"（A {len(a_out)}／B {len(b_out)}）"}
            continue
        b_cnt = c_cnt = draw_disc = 0
        diffs = []
        misaligned = None
        for ra, rb in zip(a_out, b_out):
            pair_a = (ra.get("g"), ra.get("game_seed"),
                      ra.get("model_deck"), ra.get("opp_deck"),
                      ra.get("model_first"))
            pair_b = (rb.get("g"), rb.get("game_seed"),
                      rb.get("model_deck"), rb.get("opp_deck"),
                      rb.get("model_first"))
            if pair_a != pair_b:
                misaligned = ra.get("g")
                break
            oa, ob = ra.get("outcome"), rb.get("outcome")
            if oa not in _OUTCOME_SCORE \
                    or ob not in _OUTCOME_SCORE:
                misaligned = ra.get("g")
                break
            if oa == "win" and ob == "lose":
                b_cnt += 1
            elif oa == "lose" and ob == "win":
                c_cnt += 1
            elif oa != ob:
                draw_disc += 1
            diffs.append(_OUTCOME_SCORE[ob]
                         - _OUTCOME_SCORE[oa])
        if misaligned is not None:
            stats[key] = {"error": f"第 {misaligned} 局配對鍵"
                          "不一致（seed/牌組/先後攻不同），"
                          "非配對設計不算 m"}
            continue
        n = len(diffs)
        mean = sum(diffs) / n if n else 0.0
        if n > 1:
            var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
            se = math.sqrt(var / n)
        else:
            se = 0.0
        m = b_cnt + c_cnt
        stats[key] = {
            "n": n, "b": b_cnt, "c": c_cnt, "m": m,
            "draw_disc": draw_disc,
            "paired_diff": round(mean, 4),
            "ci_low": round(mean - 1.96 * se, 4),
            "ci_high": round(mean + 1.96 * se, 4),
            "z": round((c_cnt - b_cnt) / math.sqrt(m), 3)
            if m else None,
        }
    return stats


def format_discordant_lines(a_record, b_record):
    """discordant 顯示行（純函式，UI label wordWrap 折行）。"""
    lines = []
    for key, entry in discordant_stats(a_record,
                                       b_record).items():
        label = _OPP_LABELS.get(key, key)
        if entry.get("error"):
            lines.append(f"配對差（{label}）：discordant m "
                         f"無法計算——{entry['error']}")
            continue
        z_text = (f"，z={entry['z']:+.2f}"
                  if entry.get("z") is not None else "")
        lines.append(
            f"配對差（{label}）：B−A "
            f"{entry['paired_diff'] * 100:+.1f}pp"
            f"（95%CI {entry['ci_low'] * 100:+.1f}～"
            f"{entry['ci_high'] * 100:+.1f}pp）；"
            f"discordant m={entry['m']}"
            f"（A勝B敗 b={entry['b']}／"
            f"A敗B勝 c={entry['c']}{z_text}；"
            f"含和局不一致 {entry['draw_disc']} 局，"
            f"n={entry['n']}）")
    return lines


COMPARE_OUTCOMES_NAME = "parallel_eval_outcomes.jsonl"


def save_compare_eval_outcomes(base_dir, a_record, b_record,
                               manifest=None, now=None):
    """逐局 outcome append 落檔（data/parallel_eval_outcomes
    .jsonl，一局一列含臂別/對手/配對鍵/seed/先後攻/勝負）。

    回 (path, 列數)；無逐局資料回 (path, 0) 且不建檔，
    呼叫端明示，不假裝已落檔。跨次評估 append 以 eval_id
    （時間戳）區分，事後可離線重算 m/切片。
    """
    path = os.path.join(arm_a_dir(base_dir),
                        COMPARE_OUTCOMES_NAME)
    eval_id = time.strftime(
        "%Y-%m-%d %H:%M:%S",
        time.localtime(now if now is not None else time.time()))
    knob = (manifest or {}).get("knob_label")
    rows = []
    for arm, record in (("A", a_record), ("B", b_record)):
        if not isinstance(record, dict):
            continue
        deck_names = record.get("deck_names") or []
        for key, opp in (record.get("opponents")
                         or {}).items():
            for row in (opp or {}).get("outcomes") or []:
                def _name(idx):
                    return deck_names[idx] if isinstance(
                        idx, int) and 0 <= idx < len(
                        deck_names) else None
                rows.append({
                    "eval_id": eval_id, "arm": arm,
                    "knob_label": knob if arm == "B" else None,
                    "train_total_steps": record.get(
                        "train_total_steps"),
                    "bench_seed": record.get("seed"),
                    "opponent": key,
                    "pair_key": f"{key}:{row.get('g')}",
                    "g": row.get("g"),
                    "game_seed": row.get("game_seed"),
                    "model_deck": row.get("model_deck"),
                    "model_deck_name": _name(
                        row.get("model_deck")),
                    "opp_deck": row.get("opp_deck"),
                    "opp_deck_name": _name(
                        row.get("opp_deck")),
                    "model_first": row.get("model_first"),
                    "outcome": row.get("outcome"),
                    "turns": row.get("turns"),
                })
    if not rows:
        return path, 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path, len(rows)


COMPARE_EVAL_RESULT_NAME = "parallel_eval_last.txt"


def save_compare_eval_result(base_dir, text) -> str:
    """對照評估結果落檔（data/parallel_eval_last.txt）。

    原結果只 append 進 ⑤-2 推演 log box（排行榜下方、
    畫面外），且 sandbox_done 的 setPlainText 可整段覆寫、
    save=False 無歷史檔——跑完看不到、關 UI 即遺失。
    落檔後 UI 專用 label 顯示，刷新/重開都還在。
    """
    path = os.path.join(arm_a_dir(base_dir),
                        COMPARE_EVAL_RESULT_NAME)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(text) + "\n")
    return path


def load_compare_eval_result(base_dir):
    path = os.path.join(arm_a_dir(base_dir),
                        COMPARE_EVAL_RESULT_NAME)
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        return text or None
    except OSError:
        return None
