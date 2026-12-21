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
    # Step363 Cross-Attention 新架構（Nai 2026-12-20
    # 核准 +33.5k）：hand×board 支路 identity start，
    # 自我 CE 判讀後開；判併則兩臂同 SV_SELF_CE_COEF=0
    # （A 啟動 env 同設），判退不帶。
    ("cross_attn",
     "Cross-Attention 新架構（hand×board，identity start）",
     {"SV_CROSS_ATTN": "1"}),
    # 自我 CE 歸零（Nai 2026-12-20 選，Step362）：B 只
    # 刪自我 pi 克隆錨（0.15->0），外部片（搜尋/教師/
    # 斬殺/重標）CE 維持 0.15；老師退場已判回退故
    # teacher_exit 不開、弱套/OSFP 不凍結（取消凍結）。
    # pi_src 旗標新欄位，開臂兩臂 buffer 同步隔離。
    ("self_ce_zero",
     "自我 CE 歸零（自我克隆錨 0.15→0，外部片不變）",
     {"SV_SELF_CE_COEF": "0"}),
    # 老師退場（Nai 2026-12-20 核准四件全照傾向）：
    # 一般蒸餾歸零、空過/打臉糾正保留、搜尋基率補量；
    # 評估啟發式軸換擾動考官、弱套表凍結、OSFP 池
    # 段內凍結（後兩者共同底座，A 臂啟動 UI 時須同
    # 設 SV_WEAK_TABLE_FREEZE/SV_OSFP_FREEZE_POOL=1，
    # 見開臂清單）。兩情境一鍵切換：
    # v2 回退選 teacher_exit（補量不縮放）；
    # v2 併主線選 teacher_exit_v2pool（meaningful v2
    # 兩臂同開＋補量乘池比 63.5/77.6=0.8183，判讀時
    # queries 實測不同先改此值再建立 B 臂）。
    ("teacher_exit",
     "老師退場（一般蒸餾歸零+搜尋補量，v2回退用）",
     {"SV_TEACHER_EXIT": "1",
      "SV_TEACHER_EXIT_SUPPLEMENT_SCALE": "1.0",
      "SV_EVAL_HEURISTIC_PERTURBED": "1",
      "SV_WEAK_TABLE_FREEZE": "1",
      "SV_OSFP_FREEZE_POOL": "1"}),
    ("teacher_exit_v2pool",
     "老師退場（v2併主線・補量池比縮放x0.8183）",
     {"SV_TEACHER_EXIT": "1",
      "SV_MEANINGFUL_V2": "1",
      "SV_TEACHER_EXIT_SUPPLEMENT_SCALE": "0.8183",
      "SV_EVAL_HEURISTIC_PERTURBED": "1",
      "SV_WEAK_TABLE_FREEZE": "1",
      "SV_OSFP_FREEZE_POOL": "1"}),
    # 翻盤能力第一刀（Nai 2026-12-19 劣勢不翻盤觀察，
    # card_id 判讀後候選首選）：僅搜尋資格門 meaningful
    # v2（法術/融合/進化計入），guard/教師定義不變；
    # 劣勢切片儀器兩臂預設都開。標籤分布變更，開臂須
    # 兩臂 buffer 同步隔離。card_id 設定兩臂一致（判讀
    # 併主線則兩臂都開、回退則都關），只測資格門。
    ("meaningful_v2",
     "資格門 meaningful v2（法術/融合/進化計入）",
     {"SV_MEANINGFUL_V2": "1"}),
    # Step357 card_id 身分（Nai 2026-12-19 核准契約
    # 246/47/24+ID19）：A 臂 SV_CARD_ID 預設 0 全遮
    # unknown、B 臂 1 開，同架構同 schema 量身分效應。
    # 進化排序重標兩臂預設都開、eps 0.1 一致、SH 關、
    # evo_mult 回 1，下一臂只測 card_id。
    ("card_id", "card_id 身分開（ID19 embedding）",
     {"SV_CARD_ID": "1"}),
    # 進化排序重標已兩臂預設開，保留回退對照。
    ("evo_order_relabel_off",
     "進化排序重標 1 → 0（回退對照）",
     {"SV_EVO_ORDER_RELABEL": "0"}),
    # Gumbel SH 最後一刀（Nai 2026-12-19 核准）：root
    # 分配 PUCT+Dirichlet → Gumbel-top-8＋分階段淘汰
    # 8/8/6+勝者1，兩樹同候選集、關 Dirichlet；
    # eps 0.1 兩臂一致、evo 回 1（進化已判回退）。
    ("gumbel_sh", "Gumbel SH root 分配（m=8）",
     {"SV_GUMBEL_SH": "1"}),
    # 進化決策搜尋覆蓋（Nai 2026-12-19 核准）：進化合法
    # 局面搜尋抽樣率 x6，資格門不變；eps 判讀後首選。
    ("search_evo_x6", "進化局面搜尋抽樣 ×6",
     {"SV_SEARCH_EVO_MULT": "6.0"}),
    # 錯斬第一刀（Nai 2026-12-19 回放錯斬）：斬殺 pi 一熱
    # 使做對時 CE 梯度恆零，eps=0.1 平滑支撐集=合法集。
    # Step355 eps 併主線預設 0.1（512步複合+0.5pp、直接
    # 對打53.0%），保留回退對照。
    ("lethal_pi_eps_0", "斬殺 pi eps 平滑 0.1 → 0（回退對照）",
     {"SV_LETHAL_PI_EPS": "0"}),
    # 探索溫度（Nai 2026-12-19 核准）：entropy 0.16 尖峰形，
    # T=1.0 實際偏離僅約 0.5%/微動作屬安慰劑劑量，
    # 首選 0.5→1.5，1.0 保留第二作劑量對照。
    ("explore_temp_15", "探索溫度 0.5 → 1.5",
     {"SV_EXPLORE_TEMPERATURE": "1.5"}),
    ("explore_temp_1", "探索溫度 0.5 → 1.0",
     {"SV_EXPLORE_TEMPERATURE": "1.0"}),
    ("none", "無改動（同設定對照，量噪音）", {}),
    # FPU root0 已判無效（512 步複合 -0.75pp、直接對打
    # 50.5%），保留複現路徑排後，勿再首選。
    ("fpu_root0", "FPU root0（root 不扣分，已判無效）",
     {"SV_FPU_MODE": "root0"}),
    ("fpu_sqrt", "FPU sqrt（扣分隨已探索質量）",
     {"SV_FPU_MODE": "sqrt"}),
    # 覆蓋率 ×2 保留量測/複現路徑（已判讀回退，勿再首選）。
    ("search_coverage_x2", "搜尋覆蓋率 ×2（2% → 4%，已回退）",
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
    # Step360 動作順序重標補齊：共同底座兩臂預設開，
    # 保留回退對照（B 關、只計事件）。
    ("order_relabel_off",
     "動作順序重標 buff/setup 1 → 0（回退對照）",
     {"SV_ORDER_RELABEL": "0"}),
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
    "weak_table_frozen.json",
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


# 老師退場共同底座（2026-12-20 16:53 巡查小修）：
# 弱套表凍結/OSFP 池凍結兩臂同吃，v2 併主線情境
# meaningful v2 亦兩臂同開。B 側由 manifest env 帶，
# A 側靠 UI 啟動 env——只活在啟動指令，段內重開 UI
# 沒帶 env 就單邊靜默失效（失效方向只咬 A，看起來
# 像 B 變強）。故 common_env 入 manifest，A 沙盒啟動
# 時 guard 核對，缺失/不一致明示拒絕，不靜默續跑。
# meaningful_v2 單獨成臂時是處置本身，不入 common。
_COMMON_ENV_KEYS = ("SV_WEAK_TABLE_FREEZE",
                    "SV_OSFP_FREEZE_POOL",
                    "SV_MEANINGFUL_V2")


def common_env_for_knob(knob):
    """該旋鈕的共同底座 env（A 側應有值）。非老師
    退場旋鈕回 {}，guard 不擋舊臂/其他臂。"""
    if not str((knob or {}).get("key") or "").startswith(
            "teacher_exit"):
        return {}
    env = (knob or {}).get("env") or {}
    return {k: str(env[k]) for k in _COMMON_ENV_KEYS
            if k in env}


def check_common_env(manifest, environ=None):
    """A 啟動 guard（純函式）：核對 manifest common_env
    與當前 env。回 {ok, problems, message}；無 manifest
    或無 common_env（舊段）ok=True 不擋。SV_MEANINGFUL_V2
    是 import 時讀取，env 在但 shared_model 已以舊值
    import 亦算不一致（事後補 env 救不回，須重啟 UI）。
    """
    common = (manifest or {}).get("common_env") or {}
    if not common:
        return {"ok": True, "problems": [], "message": ""}
    env = os.environ if environ is None else environ
    problems = []
    for key, expected in sorted(common.items()):
        actual = env.get(key)
        if actual is None:
            problems.append(f"{key} 缺失（應為 {expected}）")
        elif str(actual) != str(expected):
            problems.append(
                f"{key}={actual}（應為 {expected}）")
    if common.get("SV_MEANINGFUL_V2") == "1" \
            and env.get("SV_MEANINGFUL_V2") == "1":
        sm = sys.modules.get("shared_model")
        loaded = getattr(sm, "SEARCH_MEANINGFUL_V2", None)
        if loaded is not None and not loaded > 0:
            problems.append(
                "SV_MEANINGFUL_V2=1 但 shared_model import "
                "時未生效（該旋鈕 import 時讀取，須帶 env "
                "重啟 UI，段內補 env 無效）")
    if not problems:
        return {"ok": True, "problems": [], "message": ""}
    return {
        "ok": False, "problems": problems,
        "message": (
            "共同底座 env 不齊，拒絕啟動 A 沙盒（段內重開 "
            "UI 沒帶 env 會使 A 單邊失效、污染雙臂判讀）："
            + "；".join(problems)
            + "。請照開臂清單第 4 步同一條 env 指令重啟 "
              "UI（含調過的考官 sd），禁用 start_ui.bat。")}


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
    # 擾動考官 sd 入 manifest（16:53 小修）：冒煙 FAIL
    # 調過的 sd 原只活在 UI env，段內重開 UI 判讀時
    # 默默回 0.3。建立 B 當下把定版 sd 寫死進 manifest
    # env，評估只讀 manifest、不讀 ambient。
    if knob["env"].get("SV_EVAL_HEURISTIC_PERTURBED") == "1":
        _sd = os.environ.get("SV_EVAL_HEURISTIC_SD") or "0.3"
        try:
            if not float(_sd) > 0:
                raise ValueError
        except (TypeError, ValueError):
            return {"ok": False,
                    "message": "SV_EVAL_HEURISTIC_SD 無效："
                               f"{_sd}（須為正數，冒煙定版值）",
                    "manifest": None}
        knob["env"]["SV_EVAL_HEURISTIC_SD"] = str(_sd)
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
        "arch": ("cross_attn" if knob["key"] == "cross_attn"
                 else "base"),
        "knob_label": knob["label"],
        "env": knob["env"],
        "common_env": common_env_for_knob(knob),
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
    # Step359：UI env 殘留旋鈕不得靜默改 B 劑量。已知
    # 旋鈕鍵先清/設 A 臂預設，再由 manifest 覆寫；
    # SV_CARD_ID_MASKED 恆清（殘留=1 會使 B 身分歸零）。
    for _k in list(env):
        if _k.startswith("SV_") and _k not in (
                "SV_DATA_DIR", "SV_ARM"):
            del env[_k]
    env["SV_CARD_ID"] = "0"
    env["SV_CLASS_IDENTITY"] = "1"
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


def compare_eval_anchor_block_reason(a_weights, b_weights,
                                     snapshot_path,
                                     fingerprint_fn=None):
    """對照評估開跑前鏡像攔截（純函式，2026-12-21 實測教訓）。

    起始備份檔同時是 A 臂訓練原地覆寫的主體檔時，下拉
    預選的「起始 checkpoint」早已被訓練覆寫、不是凍結錨；
    事後警告擋不住已跑完的 600 局。開跑前先比路徑與
    fingerprint，錨與任一臂主體同檔/同權重就回攔截理由
    （含改選指示），否則回 None。fingerprint 讀不到
    （缺檔）不攔截——缺檔由評估本身明示失敗，不在此猜。
    fingerprint_fn 可注入供測試，預設 shared_model 版。
    """
    if not snapshot_path:
        return None
    snap = os.path.normcase(os.path.abspath(str(snapshot_path)))
    arms = (("A", a_weights), ("B", b_weights))
    for tag, weights in arms:
        if weights and os.path.normcase(
                os.path.abspath(str(weights))) == snap:
            return (
                f"對照評估未啟動：快照錨與 {tag} 臂主體是"
                f"同一個檔（{os.path.basename(snap)}），"
                "該檔已被訓練原地覆寫、不是凍結錨，"
                "跑下去快照軸只是鏡像/直接對打。"
                "請在「對照評估快照」下拉改選起始備份的"
                "前一個備份再跑。")
    if fingerprint_fn is None:
        try:
            from shared_model import weights_fingerprint
            fingerprint_fn = weights_fingerprint
        except Exception:
            return None
    try:
        snap_fp = fingerprint_fn(str(snapshot_path))
    except Exception:
        return None
    if not snap_fp:
        return None
    for tag, weights in arms:
        if not weights:
            continue
        try:
            fp = fingerprint_fn(str(weights))
        except Exception:
            fp = None
        if fp and fp == snap_fp:
            return (
                f"對照評估未啟動：快照錨與 {tag} 臂主體"
                f"同權重（鏡像，fp {str(snap_fp)[:12]}），"
                "快照軸量不到對凍結錨的進步。"
                "請在「對照評估快照」下拉改選起始備份的"
                "前一個備份再跑。")
    return None


def judgement_composite_lines(a_record, b_record):
    """判準複合（啟發式+錨)/2 配對差（純函式）。

    與 UI 進度分（隨機+啟發式)/2 不同名不同義，
    勿混抄。逐局 outcome 齊時以配對差平均計；
    缺逐局明示無法算配對、只給勝率差參考。"""
    stats = discordant_stats(a_record, b_record)
    diffs = []
    for key in ("heuristic", "snapshot"):
        st = stats.get(key) or {}
        if "paired_diff" in st:
            diffs.append(st["paired_diff"])
    def _wr(rec, key):
        opp = ((rec or {}).get("opponents") or {}).get(key)
        return opp.get("winrate") if opp else None
    a_vals = [_wr(a_record, k)
              for k in ("heuristic", "snapshot")]
    b_vals = [_wr(b_record, k)
              for k in ("heuristic", "snapshot")]
    if None in a_vals or None in b_vals:
        return ["判準複合（啟發式+錨)/2：缺軸無法計算"]
    a_comp = sum(a_vals) / 2.0
    b_comp = sum(b_vals) / 2.0
    if len(diffs) == 2:
        paired = sum(diffs) / 2.0
        return [
            f"判準複合（啟發式+錨)/2：A {a_comp*100:.1f}%／"
            f"B {b_comp*100:.1f}%；配對差 B-A "
            f"{paired*100:+.2f}pp（判準 >=+2pp 併／"
            "<=-2pp 回退／單軸 -5pp 否決）"]
    return [
        f"判準複合（啟發式+錨)/2：A {a_comp*100:.1f}%／"
        f"B {b_comp*100:.1f}%；逐局缺失無法算配對差，"
        f"勝率差 {(b_comp-a_comp)*100:+.2f}pp 僅參考"]


def format_compare_eval(a_record, b_record, manifest=None,
                        b_masked_record=None) -> str:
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
        # Step359 儀器行：bench 錯誤計數（非零先查 bug）
        # ＋forced-play 率（guard=1 強制改招佔比）。
        _err_tot = {}
        _fp_best = None
        for _opp in ((record.get("opponents") or {})
                     .values()):
            for _k, _v in ((_opp or {}).get(
                    "bench_errors") or {}).items():
                _err_tot[_k] = _err_tot.get(_k, 0) + int(_v or 0)
            _fp = (_opp or {}).get("forced_play")
            if _fp and (_fp_best is None or _fp.get(
                    "decisions", 0) > _fp_best.get(
                        "decisions", 0)):
                _fp_best = _fp
        if _err_tot or _fp_best:
            _e = "/".join(
                f"{_k}={_err_tot.get(_k, 0)}" for _k in (
                    "model_forced_end", "opp_forced_end",
                    "policy_exceptions", "illegal_actions"))
            _f = (f"；forced-play {_fp_best['rate'] * 100:.1f}%"
                  f"（{_fp_best['forced']}/"
                  f"{_fp_best['decisions']}，END margin avg "
                  f"{_fp_best['end_margin_avg']}）"
                  if _fp_best else "")
            rows.append(f"儀器 bench錯誤 {_e}{_f}")
        return (f"{tag}（步數 {steps if steps is not None else '—'}）："
                + "；".join(rows))
    knob = (manifest or {}).get("knob_label") or "B 臂"
    # Step364：實際 seed 入判讀截圖（SV_BENCH_SEED 旋鈕，
    # 新 seed 複驗須能核對不是固定考卷重跑）；兩臂 seed
    # 不一致明示警告，配對前提不成立。
    _seed_a = (a_record or {}).get("seed")
    _seed_b = (b_record or {}).get("seed")
    _seed_line = f"bench seed={_seed_a}"
    if _seed_b != _seed_a:
        _seed_line += (f"（警告：B 臂 seed={_seed_b} 與 A 不一致，"
                       "非配對設計）")
    lines = [
        "平行雙臂對照評估（每對手 200 局，步數對齊判讀）",
        _seed_line,
        _side("A 臂（對照）", a_record),
        _side(f"B 臂（{knob}）", b_record),
    ]
    # 快照錨身分：判讀截圖須能核對錨是哪個檔、是否與
    # A 主體同權重（鏡像）。record 的 snapshot/model 已含
    # path/fingerprint，原顯示全丟棄，notes 的鏡像警告
    # 也到不了判讀者眼前。
    def _ident(record, key):
        info = (record or {}).get(key) or {}
        path = info.get("path")
        name = os.path.basename(str(path)) if path else None
        fp = info.get("fingerprint")
        return name, (str(fp)[:12] if fp else None)
    snap_a = _ident(a_record, "snapshot")
    snap_b = _ident(b_record, "snapshot")
    if snap_a[0] or snap_b[0]:
        lines.append(
            f"快照錨：{snap_a[0] or '—'}"
            f"（fp {snap_a[1] or '—'}）")
        if snap_b != snap_a:
            lines.append(
                f"警告：兩臂快照錨不一致（B 臂 {snap_b[0] or '—'}"
                f" fp {snap_b[1] or '—'}），快照軸非配對設計。")
        for tag, record in (("A", a_record), ("B", b_record)):
            _name, model_fp = _ident(record, "model")
            if model_fp and snap_a[1] and model_fp == snap_a[1]:
                lines.append(
                    f"警告：{tag} 臂主體與快照錨同權重（鏡像），"
                    "快照軸量的是鏡像/直接對打、非對凍結錨。")
    _seen_notes = set()
    for record in (a_record, b_record, b_masked_record):
        for note in (record or {}).get("notes") or []:
            if note and note not in _seen_notes:
                _seen_notes.add(note)
                lines.append(f"註：{note}")
    # Step346：配對差＋discordant m（同 seed/配對才算，
    # 缺逐局明示無法計算，不以總勝率反推）
    lines.extend(format_discordant_lines(a_record, b_record))
    lines.extend(judgement_composite_lines(a_record, b_record))
    if b_masked_record is not None:
        # Step357 masked 三數：A / B / B-masked（遮 ID）
        # 同對手並排。Step359 讀法對齊預登記：以複合
        # 配對差為主，B-masked−A ≤-3pp 且 CI 不含 0
        # ＝特徵萎縮成立；CI 含 0 只說未證萎縮不說乾淨；
        # B-masked≈B=ID 沒被用上（劑量/學習問題）。
        lines.append(_side("B-masked（遮 ID）",
                           b_masked_record))
        for key, label in (("heuristic", "啟發式"),
                           ("snapshot", "快照")):
            def _wr(rec):
                opp = ((rec or {}).get("opponents") or {}).get(key)
                return opp.get("winrate") if opp else None
            a_wr, b_wr, m_wr = (_wr(a_record), _wr(b_record),
                                _wr(b_masked_record))
            if None not in (a_wr, b_wr, m_wr):
                lines.append(
                    f"masked 三數（{label}）：A {a_wr*100:.1f}%／"
                    f"B {b_wr*100:.1f}%／B-masked "
                    f"{m_wr*100:.1f}%（B-masked−A "
                    f"{(m_wr-a_wr)*100:+.1f}pp，B−B-masked "
                    f"{(b_wr-m_wr)*100:+.1f}pp）")
        # masked 同 seed/配對，配對差 CI/m 與主判讀同口徑；
        # 裸勝率差的 ±2/-3pp 讀法須看 m 定 SE，勿裸讀。
        lines.extend(format_discordant_lines(
            a_record, b_masked_record,
            left_label="A", right_label="B-masked"))
        lines.extend(format_discordant_lines(
            b_masked_record, b_record,
            left_label="B-masked", right_label="B"))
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


def format_discordant_lines(a_record, b_record,
                            left_label="A",
                            right_label="B"):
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
                               manifest=None, now=None,
                               b_masked_record=None):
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
    for arm, record in (("A", a_record), ("B", b_record),
                        ("B-masked", b_masked_record)):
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


# ---------- Step350：A-vs-B 直接對打＋快照錨保護 ----------
# 背景：對照評估只有 A vs 快照、B vs 快照；灰區判讀卡要求
# A-vs-B 第三軸，原 UI 無入口、B 臂權重（data_arm_b）也不在
# 快照下拉清單（只列主 data）。後端 run_model_progress 本就
# 支援任意 model_path/snapshot_path，且 opponent_factories={}
# 時只跑 snapshot 一軸——直接對打 = 主體 B、對手 A，只跑
# games 局不陪跑隨機/啟發式。配對種子/先後攻交換沿用
# run_matchup（BENCH_SEED、同一配對連打兩局交換先後手）。

def snapshot_anchor_paths(base_dir=None):
    """評估快照錨路徑清單（批量刪除保護用，純讀）。

    manifest 的 model_source＝雙臂起始 checkpoint（判讀錨，
    如 021），另含主 data/model_backups 同名檔（model_source
    可能是相對/舊路徑時以同名兜底）。無 manifest 回 []。
    """
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    manifest = load_manifest(base) or {}
    paths = []
    source = manifest.get("model_source")
    if source:
        paths.append(str(source))
    name = manifest.get("model_name")
    if name:
        paths.append(os.path.join(
            arm_a_dir(base), "model_backups", str(name)))
    seen, out = set(), []
    for path in paths:
        key = os.path.normcase(os.path.realpath(path))
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def resolve_arm_weights(base_dir=None, a_weights=None):
    """兩臂現行權重路徑 (a_path, b_path, manifest)。

    A：a_weights 指定優先，否則沙盒選定（load_sandbox_
    selected_model）。B：manifest model_name 指向
    data_arm_b/model_backups 同名檔（與 control_panel 對照
    評估同一約定），無 manifest 退 data_arm_b 現役檔。
    路徑不保證存在，呼叫端驗證並明示。
    """
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    manifest = load_manifest(base)
    a_path = a_weights
    if not a_path:
        try:
            from model_registry import \
                load_sandbox_selected_model
            a_path = load_sandbox_selected_model(base)
        except Exception:
            a_path = None
    b_dir = arm_b_dir(base)
    b_name = (manifest or {}).get("model_name")
    b_path = os.path.join(b_dir, "model_backups", b_name) \
        if b_name else os.path.join(
            b_dir, "sv_eval_model_v2.pt")
    return a_path, b_path, manifest


def _slice_stats(rows):
    wins = sum(1 for r in rows if r.get("outcome") == "win")
    losses = sum(1 for r in rows if r.get("outcome") == "lose")
    draws = sum(1 for r in rows if r.get("outcome") == "draw")
    n = wins + losses + draws
    return {"games": n, "wins": wins, "losses": losses,
            "draws": draws,
            "winrate": round((wins + 0.5 * draws) / n, 4)
            if n else None}


def head_to_head_stats(outcomes, deck_names=None,
                       weak_tokens=None):
    """B vs A 直接對打逐局統計（純函式，outcome 以 B 視角）。

    回總量（勝率和計 0.5＋Wilson CI）、先/後攻拆分、
    配對 sweep discordant（同一牌組配對連打兩局交換先後
    手：B 雙勝/A 雙勝/分勝/含和局；z 以雙勝對數符號檢定
    近似，分勝對不提供方向證據）、逐 B 牌組切片、弱套
    切片（weak_tokens 子字串命中 B 牌組名；未命中明示
    games=0 不捏造）。
    """
    rows = [r for r in (outcomes or [])
            if isinstance(r, dict)
            and r.get("outcome") in _OUTCOME_SCORE]
    names = list(deck_names or [])

    def _name(idx):
        return names[idx] if isinstance(idx, int) \
            and not isinstance(idx, bool) \
            and 0 <= idx < len(names) else f"牌組{idx}"

    total = _slice_stats(rows)
    try:
        from model_progress import wilson_ci
        ci_low, ci_high = wilson_ci(
            total["wins"], total["draws"], total["games"])
    except Exception:
        ci_low = ci_high = None
    total["ci_low"], total["ci_high"] = ci_low, ci_high
    first = _slice_stats(
        [r for r in rows if r.get("model_first")])
    second = _slice_stats(
        [r for r in rows if not r.get("model_first")])
    # 配對 sweep：g 偶/奇為同一配對（benchmark_pairing 約定）
    by_g = {r.get("g"): r for r in rows}
    b_sweep = a_sweep = split = draw_pairs = 0
    for g in sorted(k for k in by_g
                    if isinstance(k, int) and k % 2 == 0):
        pair = [by_g.get(g), by_g.get(g + 1)]
        if pair[1] is None:
            continue
        outs = [p["outcome"] for p in pair]
        if outs == ["win", "win"]:
            b_sweep += 1
        elif outs == ["lose", "lose"]:
            a_sweep += 1
        elif "draw" in outs:
            draw_pairs += 1
        else:
            split += 1
    m = b_sweep + a_sweep
    sweep = {"b_sweep": b_sweep, "a_sweep": a_sweep,
             "split": split, "draw_pairs": draw_pairs, "m": m,
             "z": round((b_sweep - a_sweep) / math.sqrt(m), 3)
             if m else None}
    per_deck = {}
    for r in rows:
        per_deck.setdefault(
            _name(r.get("model_deck")), []).append(r)
    deck_slices = {name: _slice_stats(rs)
                   for name, rs in sorted(per_deck.items())}
    tokens = [str(t).strip() for t in (weak_tokens or [])
              if str(t).strip()]
    # Step352：顯示名 "Amulet Havencraft" vs slug token
    # "amulet_havencraft" 子字串永不命中；兩邊正規化
    # （小寫、空白/連字號→底線）再比。
    def _norm(x):
        return str(x).strip().lower().replace(
            " ", "_").replace("-", "_")
    norm_tokens = [_norm(t) for t in tokens]
    weak_rows = [r for r in rows
                 if any(t in _norm(_name(r.get("model_deck")))
                        for t in norm_tokens)]
    return {"total": total, "first": first, "second": second,
            "sweep": sweep, "per_deck": deck_slices,
            "weak": _slice_stats(weak_rows),
            "weak_tokens": tokens}


def _default_weak_tokens(base_dir=None):
    """弱套切片比對 token：weak config slugs＋預設弱套中文名。

    deck_names 可能是 slug 或中文名，兩邊都比子字串；逐牌組
    切片恆輸出，token 未命中時弱套切片明示 0 局可人工對照。
    """
    tokens = ["amulet_havencraft", "spellboost_runecraft",
              "護符", "咒術"]
    try:
        path = os.path.join(
            arm_a_dir(base_dir),
            "sandbox_weak_deck_weight.json")
        with open(path, encoding="utf-8-sig") as f:
            cfg = json.load(f)
        for slug in (cfg.get("slugs") or []):
            if isinstance(slug, str) and slug.strip() \
                    and slug.strip() not in tokens:
                tokens.append(slug.strip())
    except (OSError, ValueError, AttributeError):
        pass
    return tokens


def format_head_to_head(stats, a_name=None, b_name=None,
                       games=None, seed=None) -> str:
    """直接對打結果文字（純函式，UI/CLI 共用）。"""
    def _pct(v):
        return "—" if v is None else f"{v * 100:.1f}%"

    total = (stats or {}).get("total") or {}
    lines = [
        f"A-vs-B 直接對打（B 主體 vs A 對手，{games} 局，"
        f"seed {seed}，配對交換先後手）",
        f"B（{b_name or '?'}）vs A（{a_name or '?'}）："
        f"{total.get('wins')}勝-{total.get('losses')}敗-"
        f"{total.get('draws')}和，B 勝率 "
        f"{_pct(total.get('winrate'))}"
        f"（95%CI {_pct(total.get('ci_low'))}–"
        f"{_pct(total.get('ci_high'))}），"
        f"B 先攻 {_pct(((stats or {}).get('first') or {}).get('winrate'))}"
        f"／B 後攻 {_pct(((stats or {}).get('second') or {}).get('winrate'))}",
    ]
    sweep = (stats or {}).get("sweep") or {}
    z_text = f"，z={sweep['z']:+.2f}" \
        if sweep.get("z") is not None else ""
    lines.append(
        f"配對 sweep discordant：B 雙勝 {sweep.get('b_sweep')} 對／"
        f"A 雙勝 {sweep.get('a_sweep')} 對（m={sweep.get('m')}"
        f"{z_text}）；分勝 {sweep.get('split')} 對、"
        f"含和局 {sweep.get('draw_pairs')} 對")
    weak = (stats or {}).get("weak") or {}
    if weak.get("games"):
        lines.append(
            f"弱套切片（B 用弱套，{weak['games']} 局）："
            f"{weak['wins']}勝-{weak['losses']}敗-"
            f"{weak['draws']}和，B 勝率 {_pct(weak.get('winrate'))}")
    else:
        lines.append(
            "弱套切片：token 未命中任何 B 牌組名（0 局），"
            "看下方逐牌組切片人工對照，勿當弱套無效應")
    for name, entry in ((stats or {}).get("per_deck")
                        or {}).items():
        lines.append(
            f"  B 牌組 {name}：{entry['wins']}-"
            f"{entry['losses']}-{entry['draws']}，"
            f"{_pct(entry.get('winrate'))}（{entry['games']} 局）")
    lines.append(
        "判讀：B 勝率 CI 跨 50% 且 |z|<1.96 屬灰區，"
        "併看對照評估配對差與 discordant m 再定案。")
    return "\n".join(lines)


HEAD_TO_HEAD_RESULT_NAME = "parallel_h2h_last.txt"


def run_head_to_head(base_dir=None, games=200, seed=None,
                     a_weights=None, b_weights=None,
                     weak_tokens=None,
                     progress_callback=None, save=True):
    """一鍵/一行 A-vs-B 直接對打（判讀停機時跑，勿訓練中跑）。

    回 {ok, text, stats, record, a_path, b_path, error}。
    只跑 games 局（opponent_factories={} 只留 snapshot 軸，
    主體=B、對手=A）。兩邊劑量（SV_CARD_ID／
    SV_CLASS_IDENTITY）逐決策切換：B 吃 manifest env、
    A 吃預設（card_id=0、identity=1），SV_CARD_ID_MASKED
    兩邊皆清——舊版只設 identity=1，card_id 臂的 B 會在
    預設 env 下全遮出賽（等於 B-masked vs A），或 env
    殘留 =1 時 A 吃未訓練的身分，兩種都不是 B vs A。
    覆蓋率雙臂兩邊皆 1 不受影響。
    save=True 落檔 data/parallel_h2h_last.txt＋逐局
    outcome append 進 parallel_eval_outcomes.jsonl
    （arm=B_vs_A），不覆寫對照評估結果檔。
    """
    base = os.path.abspath(base_dir) if base_dir \
        else _CONFIG_BASE_DIR
    a_path, b_path, manifest = resolve_arm_weights(
        base, a_weights=a_weights)
    if b_weights:
        b_path = b_weights
    for tag, path in (("A", a_path), ("B", b_path)):
        if not path or not os.path.isfile(str(path)) \
                or os.path.getsize(str(path)) <= 0:
            return {"ok": False,
                    "error": f"{tag} 臂權重不存在或為空檔：{path}",
                    "a_path": a_path, "b_path": b_path}
    if os.path.normcase(os.path.realpath(str(a_path))) == \
            os.path.normcase(os.path.realpath(str(b_path))):
        return {"ok": False,
                "error": "A/B 權重為同一檔案，鏡像對打無判讀意義",
                "a_path": a_path, "b_path": b_path}
    env = (manifest or {}).get("env") or {}
    b_env = {
        "SV_CARD_ID": str(env.get("SV_CARD_ID", "0")),
        "SV_CARD_ID_MASKED": None,
        "SV_CLASS_IDENTITY": str(
            env.get("SV_CLASS_IDENTITY", "1")),
    }
    a_env = {"SV_CARD_ID": "0", "SV_CARD_ID_MASKED": None,
             "SV_CLASS_IDENTITY": "1"}
    from model_progress import bench_seed, run_model_progress
    seed = bench_seed() if seed is None else seed
    record = run_model_progress(
        base_dir=base, games=games, seed=seed,
        model_path=b_path, snapshot_path=a_path,
        opponent_factories={}, save=False,
        collect_outcomes=True,
        model_policy_env=b_env,
        snapshot_policy_env=a_env,
        progress_callback=progress_callback)
    if not isinstance(record, dict) or not record.get("ok"):
        return {"ok": False,
                "error": (record or {}).get("error")
                or "直接對打未執行",
                "record": record,
                "a_path": a_path, "b_path": b_path}
    outcomes = ((record.get("opponents") or {})
                .get("snapshot") or {}).get("outcomes") or []
    stats = head_to_head_stats(
        outcomes, deck_names=record.get("deck_names"),
        weak_tokens=weak_tokens
        if weak_tokens is not None
        else _default_weak_tokens(base))
    text = format_head_to_head(
        stats, a_name=os.path.basename(str(a_path)),
        b_name=os.path.basename(str(b_path)),
        games=games, seed=seed)
    text += (f"\n劑量（逐邊切換）：B card_id="
             f"{b_env['SV_CARD_ID']} identity="
             f"{b_env['SV_CLASS_IDENTITY']}；"
             "A card_id=0 identity=1")
    if save:
        try:
            path = os.path.join(
                arm_a_dir(base), HEAD_TO_HEAD_RESULT_NAME)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            rows_path = os.path.join(
                arm_a_dir(base), COMPARE_OUTCOMES_NAME)
            eval_id = time.strftime("%Y-%m-%d %H:%M:%S")
            deck_names = record.get("deck_names") or []
            with open(rows_path, "a", encoding="utf-8") as f:
                for row in outcomes:
                    def _name(idx):
                        return deck_names[idx] if isinstance(
                            idx, int) and 0 <= idx < len(
                            deck_names) else None
                    f.write(json.dumps({
                        "eval_id": eval_id, "arm": "B_vs_A",
                        "knob_label": (manifest or {}).get(
                            "knob_label"),
                        "bench_seed": seed,
                        "opponent": "head_to_head",
                        "pair_key": f"head_to_head:{row.get('g')}",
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
                    }, ensure_ascii=False) + "\n")
            text += ("\n逐局 outcome 已落檔：data/"
                     "parallel_eval_outcomes.jsonl"
                     f"（{len(outcomes)} 列，arm=B_vs_A）")
        except Exception as e:
            text += f"\n落檔失敗：{e}"
    return {"ok": True, "text": text, "stats": stats,
            "record": record, "a_path": a_path,
            "b_path": b_path}


def _head_to_head_cli(argv=None):
    """判讀停機一行指令入口（UI 按鈕之外備援）。

    用法：python parallel_arms.py head-to-head [--games 200]
    [--seed N] [--a 路徑] [--b 路徑] [--weak token,token]
    """
    import argparse
    parser = argparse.ArgumentParser(
        description="A-vs-B 直接對打（B 主體 vs A 對手）")
    parser.add_argument("command", choices=["head-to-head"])
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--a", dest="a_weights", default=None)
    parser.add_argument("--b", dest="b_weights", default=None)
    parser.add_argument("--weak", default=None,
                        help="弱套 token 逗號分隔")
    args = parser.parse_args(argv)
    weak = [t.strip() for t in args.weak.split(",")
            if t.strip()] if args.weak else None

    def _progress(done, total, label):
        if done == total or done % 10 == 0:
            print(f"直接對打進行中：{done}/{total} 局",
                  flush=True)

    result = run_head_to_head(
        games=args.games, seed=args.seed,
        a_weights=args.a_weights, b_weights=args.b_weights,
        weak_tokens=weak, progress_callback=_progress)
    if not result.get("ok"):
        print(f"A-vs-B 直接對打未執行：{result.get('error')}")
        return 1
    print(result["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_head_to_head_cli())
