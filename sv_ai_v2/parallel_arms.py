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
    # Step342：職業身分已併主線（預設啟用、dropout 0.2，
    # 兩臂一致），標籤品質第一刀 pi mix 升首選；A 臂未設
    # env 維持 mix 0.75，判讀同段步數、buffer 兩臂隔離。
    ("search_pi_mix_1", "搜尋 pi mix 0.75 → 1.0",
     {"SV_SEARCH_PI_MIX": "1.0"}),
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


def create_arm_b(base_dir=None, knob_key="search_pi_mix_1",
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
    return "\n".join([
        f"平行雙臂對照評估（每對手 200 局，步數對齊判讀）",
        _side("A 臂（對照）", a_record),
        _side(f"B 臂（{knob}）", b_record),
        "200 局 CI 約 ±7pp，小差異分不清，併看步數差與"
        "弱套近期勝率，強結論走 SPRT。",
    ])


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
