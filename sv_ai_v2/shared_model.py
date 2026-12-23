"""Step78：沙盒與針對性訓練共用同一模型。

設計目標（Nai 要求兩者相輔相成、用同一個 AI）：
- 沙盒預設不再用一步前瞻貪婪策略，改載入與針對性訓練/
  live 相同的 ``data/sv_eval_model_v2.pt`` 權重，以 policy
  logits（合法動作遮罩後 argmax）打完整族群對局。
- 多局 lockstep 批次推論：同時推進多個 env，每一步把所有
  進行中對局的狀態堆成一個 batch 呼叫 evaluator 一次；
  有 CUDA 時整批上 GPU，CPU 時也減少逐局/逐步 forward
  呼叫次數。batch 大小可調，workers 選擇映射為併發局數。
- 沙盒對局回饋訓練：模型對局的 (state, pi, value target)
  樣本抽樣存入有上限的 ``data/sandbox_training_buffer.npz``，
  針對性訓練（train_offline_v2）載入並混入梯度更新 batch；
  同時沙盒高 CR 構築會加入針對性訓練對手池（見
  targeted_training），訓練學到的正是沙盒環境的強牌組。
- 訓練成果反映沙盒 CR：權重指紋改變代表打牌策略已變，
  舊策略下量到的 CR 不再完全可比；針對性訓練完成後
  ``sync_sandbox_after_training`` 把現役 CR 向 1500 壓縮
  （保留一半偏差）並記錄新模型指紋，之後沙盒以新模型
  繼續推演，CR 重新定位而非沿用舊策略分數假裝精確。

誠實標示：
- 無權重、無真實 torch 或權重載入失敗時，明示降級回
  一步前瞻貪婪並在 summary/log 標示原因，不假裝模型
  在打。隨機初始化模型不拿來打沙盒（比貪婪更差且會
  污染 CR 與回饋樣本）。
- pi 目標為模型自身 masked softmax 分布、value target
  為實際勝負+shaping（與訓練獎勵一致）；回饋樣本主要
  強化 value 校準與高 CR 對局分布，policy 本身仍靠
  針對性訓練的 MCTS 自我對局進步，不宣稱沙盒樣本
  單獨能讓 policy 變強。
- buffer 有 schema/上限/原子寫入；規則或特徵佈局大改
  時應 bump BUFFER_SCHEMA 並由 reset 流程封存舊 buffer，
  避免舊規則樣本污染新訓練。

核心契約：ACTION_SIZE=246、GLOBAL_DIM=47（Step340 職業身分）、
hand (9,24)、board (5,24)（Step214-215）＋card_id ID19
（Step357，246/47/24+ID19）。
"""
import hashlib
import math
import json
import os
import random
import time
from numbers import Real
import uuid

import numpy as np

try:
    from config import BASE_DIR as _CONFIG_BASE_DIR
    from config import ACTION_SIZE as _ACTION_SIZE
    from config import data_rel as _data_rel
except Exception:
    _CONFIG_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    _ACTION_SIZE = 246
    def _data_rel(*parts):
        return os.path.join("data", *parts)

POLICY_MODES = ("model", "heuristic")
DEFAULT_POLICY_MODE = "model"
BUFFER_REL = _data_rel("sandbox_training_buffer.npz")
BUFFER_SCHEMA = 4  # Step357 card_id ID19 int16，舊 buffer 拒載隔離（兩臂同步隔離）
# 上限樣本數：float16 存 (32+216+120+120+246) 維約 1.5KB/樣本，
# 65536 約 92MiB，整夜運行不會無界累積（Step62 原則；
# 線KD255 Nai 核准 32768->65536，配每輪 8192 維持
# 樣本壽命約 8 輪、訓練步數打滿 64 步封頂）。
BUFFER_MAX_SAMPLES = 65536
# Step134 Gemini hydrogen 建議（已驗證採納）
SANDBOX_LR = 3e-4
# 模型線B2：lr/裁剪/損失權重單一來源。MAX_LR 為防呆上限
# （誤填 0.3/3 等數量級錯誤不至一步毀權重），正常調參
# 遠低於此。VALUE_LOSS_WEIGHT 與主訓練 MSE 權重 1.0 不同：
# 沙盒 value 用 Huber 且只作校準，0.5 為既有值不更動。
MAX_LR = 1e-2
GRAD_CLIP_NORM = 1.0
VALUE_LOSS_WEIGHT = 0.5


def _strict_float(value):
    """線F32：只認 Real 數值（涵蓋 numpy 數值、排除
    bool/np.bool_/字串數字）。原 np.bool_(True) 繞過
    isinstance(bool) 守衛：lr 變 MAX_LR、batch 變 1 使
    planned 封頂重播；字串數字（設定/狀態檔損壞）原被
    float() 解析捏造超參數（比照線B31/F25 嚴格型別）。
    非數值回 None，呼叫端各自回退預設。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        return float(value)
    except OverflowError:  # 巨大 int（如 10**400）
        return None


def sanitize_lr(lr, default=SANDBOX_LR) -> float:
    """lr 防呆：非有限/<=0/非數值回預設，過大夾 MAX_LR。"""
    # 線B25：default 本身壞值（NaN/負/過大）原原樣回傳，
    # sanitize 後仍是壞 lr 進 optimizer；default 同樣驗證，
    # 再壞回 SANDBOX_LR 並夾 MAX_LR。
    # 線F26：bool 不是 lr（True 原變 MAX_LR、33 倍沙盒 lr）
    _d = _strict_float(default)
    if _d is None or not math.isfinite(_d) or _d <= 0:
        _d = SANDBOX_LR
    _d = min(_d, MAX_LR)
    value = _strict_float(lr)
    if value is None or not math.isfinite(value) or value <= 0:
        return _d
    return min(value, MAX_LR)
SANDBOX_MIN_NEW_SAMPLES = 512  # buffer累積門檻，達標才訓練
def _env_float(name, default, lo, hi):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value != value or value in (float("inf"), float("-inf")):
        return default
    return min(hi, max(lo, value))


# 平行雙臂旋鈕：SV_REPLAY_RATIO、SV_AWR_BETA。
# Step338：replay2 雙臂判讀 inconclusive（同段 A1088/B2176
# 累計樣本對齊，啟發式 B-A +1.5pp、快照 -0.5pp）無傷害，
# 比照 dropout0 低風險併主線，預設 ratio 1→2；
# SV_REPLAY_RATIO=1 可回退對照。下一臂 AWR beta 1.0。
SANDBOX_REPLAY_RATIO = _env_float("SV_REPLAY_RATIO", 2.0, 0.25, 8.0)
SANDBOX_MAX_TRAIN_STEPS = 64
GUARD_FULL_STEPS = 2000   # 空過遮罩/pi封頂全額熱身步數
GUARD_OFF_STEPS = 10000   # 退火至下限步數
# 線KY255：原退火至0完全解除，37008步實測有牌空過率
# 約0.31至0.39（啟發式基線0.051）、費用利用約0.23至0.39、
# 平均18至21回合，模型學成拖延保留。保留下限0.25：
# 結束回合須以(1-0.25)*5=3.75 logit邊際勝過最佳有
# 意義動作才可空過，強烈保留意圖仍可空過（護控制牌），
# 弱偏好空過被遮罩。pi封頂同步0.05->0.3875。
GUARD_MIN = 0.25
# 線LH255 空過率降不下根因修法（論文見 STATUS Step292）：
# guard=0.25 只擋 end logit 未勝最佳有意義動作 3.75 者；
# Nai 截圖空過率仍 0.30 表示 end logit 邊際已 >3.75，
# 罰分（滿PP合計約 -0.08）經 target clamp 與 AWR 標準化
# 後權重比僅約 exp(0.16)=1.17，且 AWR 為正權重加權 BC，
# 勝局空過仍被強化、敗局空過權重趨近 0 但永不反向壓低。
# 修法三件：1) 真閒置（T>=4 滿PP未用且可攻擊或可鋪
# 從者/護符）條件式 action masking（Huang & Ontanon
# 2022：masking 優於罰分），法術留解不擋；2) AWR 空過
# 樣本降權；3) 有攻擊可打卻空過樣本加 unlikelihood
# （Welleck et al. 2020）直接壓低 end 機率。
IDLE_PASS_MIN_TURN = 4
PASS_AWR_DAMPEN = 0.25
PASS_UNLIKELIHOOD_COEF = 0.25
# 線LI255 論文機制再引入（Ross et al.2011 DAgger；
# AlphaStar Nature2019 模仿+KL錨）：模型已塌向空過時，
# 純BC暖啟動要重訓且有covariate shift；改在沙盒收集
# 模型自己到達的空過狀態，以機率beta查詢一步前瞻
# heuristic教師、教師非空過才糾正執行與樣本act，
# pi混入教師一熱（DAgger資料聚合，不改buffer schema）。
# beta隨訓練步退火但保留下限，防教師偏差永久主導。
# KL錨：每輪沙盒訓練以輪初權重為錨，合法支撐上
# KL(anchor||current)小權重信託域，防單輪64步漂移塌陷；
# 非AlphaStar式SL錨（無人類示範），明示為trust-region。
TEACHER_CORRECTION_START = 0.50
TEACHER_CORRECTION_FLOOR = 0.20
TEACHER_CORRECTION_DECAY_STEPS = 50000
TEACHER_PI_MIX = 0.75
# Nai 2026-12-16：模型vs啟發式貪婪僅31%，原DAgger只糾正空過太窄。
# 一般決策抽樣查教師、不一致就執行教師並強混pi，隨步退火防教師偏差封頂。
TEACHER_DISTILL_START = 0.05  # Step326：啟發式降輔助
TEACHER_DISTILL_FLOOR = 0.0  # Step326：可完全退場
TEACHER_DISTILL_DECAY_STEPS = 100000
# 老師自動退場（防弱老師封頂）：步數退火有下限、pi混
# 固定0.75，模型追上後仍永久被拉向heuristic。改以
# 本輪一般抽查中「教師 vs 模型argmax」分歧率量測追趕
# 程度：分歧>=40%全權、<=10%退場至0、其間線性降權，
# 同步縮放抽查率與pi混。樣本<50證據不足不退場（維持
# 現行行為）；分歧高（模型尚弱）時行為與Step317相同。
# 空過/打臉糾正不縮放：觸發條件本身（閒置空過）隨
# 模型學會而自然消失，屬規則糾正非一般模仿。
TEACHER_EXIT_MIN_QUERIES = 50
TEACHER_EXIT_FULL_DISAGREE = 0.40
TEACHER_EXIT_ZERO_DISAGREE = 0.10
TEACHER_AGREE_MIX_FACTOR = 0.5
KL_ANCHOR_COEF = 0.01
# 線LP255 AlphaZero 混合式（Silver et al. Nature2018）：
# 不全改（不完美資訊+隨機抽牌+246動作+沙盒吞吐，
# 每決策800 sims不可行），改抽樣狀態決定化PUCT搜尋，
# visit分布蒸餾進pi並執行搜尋動作（搜尋改進進樣本，
# 補AWR正權重永不反向學習的缺陷）。抽樣率0.5%、
# 每輪上限128次、2樹x24 sims，成本以metrics明示。
SEARCH_DISTILL_BASE_RATE = 0.02  # Step326：搜尋當主老師
# 標籤覆蓋率旋鈕（Nai 2026-12-18 核准先準備，pi mix 判讀
# 後接）：SV_SEARCH_DISTILL_MULT 使基礎率等比例縮放，
# B 臂設 2.0 時 2%→4%。search_distill_rates 對 base 齊次
# （弱 3 倍、預算份額封頂 85%、強下限 25% 皆為比例），
# 故弱/強率同步翻倍、弱:強比例不變；MAX 維持 256
# （實測 queries 53-75/block，翻倍估 106-150 仍不撞）。
# A 臂未設維持 1.0、行為逐字不變；壞值回退 1.0、夾
# [0.25,4]。僅沙盒蒸餾抽樣，live 不經此常數。
SEARCH_DISTILL_MULT = _env_float(
    "SV_SEARCH_DISTILL_MULT", 1.0, 0.25, 4.0)
SEARCH_DISTILL_RATE = SEARCH_DISTILL_BASE_RATE * SEARCH_DISTILL_MULT
SEARCH_DISTILL_MAX = 256
SEARCH_DISTILL_SIMS = 24
SEARCH_DISTILL_TREES = 2
# 標籤品質第一刀（Nai 2026-12-18 核准方向）：pi' 本身已是
# 對 prior 的 KL 正則改進（Gumbel completed-Q），再以 0.75
# 混回 training_pi（同一模型 prior）等於雙重 prior 錨定，
# KL 保留率僅約 57%（估計）。Step347 併主線：pi mix 雙臂
# 判讀同段 1408 步 B−A 啟發式 +4.5pp／快照 −1.5pp（灰區，
# 與 128 步 +3.5／−1.5 同向複現），Nai 2026-12-18 21:38
# 拍板照成效最高併，預設 0.75→1.0（標籤＝pi'，兩臂一致）；
# 旋鈕 SV_SEARCH_PI_MIX 保留回退對照（B 臂可設 0.75）。
# 壞值回退 1.0、夾 [0,1]。
# 僅沙盒搜尋蒸餾標籤；live module_4_brain 不經此常數。
SEARCH_DISTILL_MIX = _env_float("SV_SEARCH_PI_MIX", 1.0, 0.0, 1.0)
SEARCH_DISTILL_MIN_TURN = 3
# 進化決策搜尋覆蓋（Nai 2026-12-19 核准量測設計）：
# meaningful_actions 排除進化/超進化（117-126），進化
# 局面與一般局面同率抽樣（強套約 0.5%），花 EP/SEP
# 的標籤劑量極薄。SV_SEARCH_EVO_MULT 使進化合法局面
# 抽樣率乘倍（封頂 0.5），資格門形狀不變、單變量。
# 預設 1.0（A 臂逐字不變），B 臂設 6.0。壞值回退
# 1.0、夾 [1,16]。僅沙盒搜尋蒸餾，live 不經此常數。
SEARCH_EVO_MULT = _env_float("SV_SEARCH_EVO_MULT", 1.0, 1.0, 16.0)
# 翻盤能力第一刀（Nai 2026-12-19 劣勢不翻盤觀察）：
# 搜尋資格門 meaningful>=3 沿用 guard 的 meaningful 定義，
# 只算從者/護符出牌、攻擊、策動；空場手握清場法術、
# 靠融合/進化解場的劣勢翻盤型局面查詢率恆零，搜尋
# 老師從不教翻盤。SV_MEANINGFUL_V2=1 時僅搜尋資格門
# 改用 search_gate_actions v2（法術出牌/進化/超進化/
# 融合計入；+PP 157 與保留 159 仍不算），guard/結束
# 回合遮罩/閒置判定/教師查詢/pass 標記共用的
# meaningful_actions 定義逐字不變（單變量，不連帶）。
# 預設 0（A 臂逐字不變），B 臂下拉設 1。壞值回退 0、
# 夾 [0,1]。僅沙盒搜尋蒸餾資格門；live 不經此常數。
# 標籤分布變更：開 B 臂須兩臂 buffer 同步隔離（零 schema）。
SEARCH_MEANINGFUL_V2 = _env_float(
    "SV_MEANINGFUL_V2", 0.0, 0.0, 1.0)
# 進化排序事後重標（Nai 2026-12-19 必修：打完頭才
# 超進化少 3 傷）。同回合同一從者先打臉、後進化/
# 超進化時，進化意圖已被實際花費證明，唯順序錯：
# 回頭把打臉樣本 pi 改教當時合法的進化動作（斬殺
# pi 同形 eps 平滑），執行與 AWR act 不變。不強迫
# 花 EP/SEP（未進化者不重標）、不疊獎勵。Step357
# Nai 定版兩臂都開（下一臂只測 card_id），預設 1，
# SV_EVO_ORDER_RELABEL=0 可關（回退對照）。零 schema。
EVO_ORDER_RELABEL = _env_float(
    "SV_EVO_ORDER_RELABEL", 1.0, 0.0, 1.0)
# Step360 動作順序重標補齊（稽核 2026-12-19 窄版）：
# 增益前攻擊＋護符/紋章/增幅先放再觸發，共用四條件
# 框架（意圖後續證明/反事實當時合法/收益確定/其間
# 無資訊揭露），只改 pi、執行與 AWR act 不變。Nai
# 2026-12-20 定版共同底座兩臂都開（雙臂只驗
# meaningful v2），預設 1，SV_ORDER_RELABEL=0 回退
# 只計事件。標籤語意變更，開臂兩臂 buffer 同步隔離。
ORDER_RELABEL = _env_float(
    "SV_ORDER_RELABEL", 1.0, 0.0, 1.0)
# 老師退場臂（Nai 2026-12-20 核准備案，v2 判讀後開）：
# 模型對啟發式已約 50.5%，一般蒸餾標籤複製老師短視
# （信仰/護符權重零）成天花板。SV_TEACHER_EXIT=1 時
# 一般抽查蒸餾率歸零；空過/打臉糾正通道保留（防呆
# 非品味）；搜尋基率補上被移除的一般蒸餾率（以
# exit_scale=1 的上限劑量計，標籤總量不塌，見
# teacher_exit_doses）。預設 0，A 臂逐字不變；B 臂
# 下拉設 1。標籤分布變更，開臂兩臂 buffer 同步隔離。
TEACHER_EXIT_KNOB = _env_float(
    "SV_TEACHER_EXIT", 0.0, 0.0, 1.0)
# 補量池比縮放（Nai 2026-12-20 核准）：補量絕對量
# =率x搜尋資格池；meaningful v2 併主線時池擴大約
# 22%（queries 63.5->77.6），補量率乘池比
# 63.5/77.6=0.8183 維持絕對校準（下拉
# teacher_exit_v2pool）；v2 回退用 1.0（下拉
# teacher_exit）。池比以判讀時 queries 實測重算後
# 改下拉值，不寫死單一情境。
TEACHER_EXIT_SUPPLEMENT_SCALE = _env_float(
    "SV_TEACHER_EXIT_SUPPLEMENT_SCALE", 1.0, 0.0, 2.0)
# Step357 card_id 訓練遮蔽：A 臂 SV_CARD_ID=0 全遮
# unknown（buffer 存真值、讀取遮）；B 臂混合 dropout
# 逐 item iid 0.05＋逐樣本 5% 整批遮。
CARD_ID_ITEM_DROPOUT = 0.05
CARD_ID_SAMPLE_DROPOUT = 0.05
# 速度第一名（Step347，Nai 2026-12-18 核准判讀後先推）：
# threat_assessment 診斷抽樣。
# Step326 起 phi/opp_bonus 不入 target、traj 不存死欄位，
# 每決策算 threat（多回合被斬曲線 horizon 4-6、逐回合
# 超幾何）只為 metrics 平均。改系統性抽樣 1/16 決策算
# 診斷，平均仍由 opp_lethal_prob_n/opp_bonus_n 正規化；
# 不抽 RNG、不改 pi/action/樣本/標籤，訓練語意零變更。
# 回退：改回 1 即逐決策全算（舊行為）。
DIAG_THREAT_SAMPLE_EVERY = 16
# 第二波A 弱套搜尋抽樣（Step328 整晚未突破後）：搜尋蒸餾
# 是非 argmax 發現通道，弱套（增幅/融合）狀態抽樣率提高
# 至基礎 3 倍，強套相應降低使期望總抽樣率約等於基礎率
# （總預算上限 SEARCH_DISTILL_MAX 不變）。弱套判定沿用
# 既有 weak_a/weak_b（curriculum：指定 slug 或勝率<40%
# 且>=30局，ladder_sandbox 逐方傳入），不新增判定來源。
# 弱套佔比高時以預算份額上限封頂倍率，避免強套歸零；
# 強套保留基礎率 25% 下限，期望總率最多約基礎率 1.02 倍
# （弱佔比約 0.28 附近，估計；實際以 metrics 為準）。
SEARCH_DISTILL_WEAK_MULT = 3.0
SEARCH_DISTILL_WEAK_BUDGET_SHARE_MAX = 0.85
SEARCH_DISTILL_STRONG_FLOOR_FRAC = 0.25


def search_distill_rates(base_rate, weak_share):
    """弱/強套搜尋抽樣率（純函式）：回 (weak_rate, strong_rate)。

    weak_share 為弱套決策佔比估計（以對局雙方弱套標記
    平均近似，實際決策佔比受局長/歷史方/斬殺線排除影響，
    以 search_distill_weak/strong metrics 實測為準）。
    期望總率 weak_share*weak+(1-weak_share)*strong 約等於
    base_rate；壞輸入回 (0,0) 或退回基礎率，不捏造抽樣。
    """
    try:
        base = float(base_rate)
    except (TypeError, ValueError):
        return 0.0, 0.0
    if not math.isfinite(base) or base <= 0:
        return 0.0, 0.0
    base = min(1.0, base)
    try:
        w = float(weak_share)
    except (TypeError, ValueError):
        w = 0.0
    if not math.isfinite(w):
        w = 0.0
    w = min(1.0, max(0.0, w))
    if w <= 0.0:
        return min(1.0, SEARCH_DISTILL_WEAK_MULT * base), base
    if w >= 1.0:
        return base, 0.0
    weak = min(1.0, SEARCH_DISTILL_WEAK_MULT * base,
               base * SEARCH_DISTILL_WEAK_BUDGET_SHARE_MAX / w)
    strong = (base - w * weak) / (1.0 - w)
    strong = min(base, weak, max(
        SEARCH_DISTILL_STRONG_FLOOR_FRAC * base, strong))
    return weak, strong


def format_search_distill_monitor(metrics):
    """監控 log 搜尋蒸餾段（純函式）。

    注意口徑：metrics 為單一 block（model_batch*2 局），
    賽程依 CR 降序配對，第一個 block 幾乎全是高 CR
    強套，弱佔比遠低於全輪（如弱 AI 佔 14% 時第一
    block 弱佔比僅約 2%），弱查詢佔比低是排序假象、
    非傾斜失效；判讀須看弱佔比/rates 與後續 block，
    或整輪彙總。故本段必印 weak_share_est 與弱/強率，
    by_slug 印前 4 名（標籤數降序）。
    """
    m = metrics if isinstance(metrics, dict) else {}
    by_slug = m.get("search_distill_by_slug")
    if not isinstance(by_slug, dict):
        by_slug = {}
    top = sorted(
        ((str(k), int(v)) for k, v in by_slug.items()
         if isinstance(v, (int, float)) and v > 0),
        key=lambda kv: (-kv[1], kv[0]))[:4]
    top_s = ",".join(f"{k}:{v}" for k, v in top) or "無"
    by_type = m.get("search_distill_failed_by_type")
    if not isinstance(by_type, dict):
        by_type = {}
    type_s = ",".join(
        f"{k}:{int(v)}" for k, v in sorted(
            by_type.items(), key=lambda kv: (-kv[1], kv[0]))
        if isinstance(v, (int, float)) and v > 0)
    fail_s = f"失敗{m.get('search_distill_failed') or 0}"
    if type_s:
        fail_s += f"({type_s})"
    fail_s += f"空分布{m.get('search_distill_empty_pi') or 0}"
    # 翻盤儀器段（metrics-only）：門通過率/guard 遮 end
    # 依 V 分層（劣 V<-0.5／均 -0.5~0／優 >0）、搜尋
    # 標籤劣佔比、教師糾正三拆＋exit 現值，一行可讀。
    def _pct(key):
        v = m.get(key)
        if not isinstance(v, (int, float)) \
                or isinstance(v, bool) or v != v:
            return "無"
        return f"{100.0 * float(v):.1f}%"
    def _stratum(tag, label):
        return (
            f"{label}門v1={_pct(f'cb_gate_v1_rate_{tag}')}"
            f"/v2={_pct(f'cb_gate_v2_rate_{tag}')}"
            f"(n={m.get(f'cb_decisions_{tag}') or 0},"
            f"guard遮={_pct(f'cb_guard_rate_{tag}')})")
    # 進化盛行率儀器段（2026-12-21，metrics-only）：
    # 劣/均/優合法率、raw/最終進化率、門擋率（合法分母）、
    # 搜尋套用數與 spi 進化質量差均值、遮後攻佔比、老師
    # 進化率。判讀預登記見 evo-prevalence-instrument 文件。
    def _evo_stratum(tag, label):
        _diff = m.get(f"evo_inst_spi_diff_avg_{tag}")
        _diff_s = (f"{float(_diff):+.3f}"
                   if isinstance(_diff, (int, float))
                   and not isinstance(_diff, bool)
                   and _diff == _diff else "無")
        return (
            f"{label}合法={_pct(f'evo_inst_legal_rate_{tag}')}"
            f"(n={m.get(f'evo_inst_legal_{tag}') or 0},"
            f"raw進化={_pct(f'evo_inst_taken_raw_rate_{tag}')}"
            f"/最終={_pct(f'evo_inst_taken_final_rate_{tag}')},"
            f"門擋={_pct(f'evo_inst_gate_blocked_rate_{tag}')},"
            f"搜尋套用={m.get(f'evo_inst_search_applied_{tag}') or 0},"
            f"spi差={_diff_s},"
            f"遮後攻={_pct(f'evo_inst_masked_after_attack_rate_{tag}')},"
            f"老師進化={_pct(f'evo_inst_teacher_evo_rate_{tag}')}"
            f"(n={m.get(f'evo_inst_teacher_queries_{tag}') or 0}))")
    def _evo_q_s(mm):
        def _qs(tag, label):
            _pm = mm.get(f"evo_q_pi_evo_mass_avg_{tag}")
            _pm_s = (f"{float(_pm):.3f}" if isinstance(
                _pm, (int, float)) and _pm == _pm else "無")
            return (
                f"{label}opp={mm.get(f'evo_q_opp_{tag}') or 0}"
                f"(全遮={_pct(f'evo_q_fully_masked_rate_{tag}')},"
                f"進化={_pct(f'evo_q_evolved_final_rate_{tag}')},"
                f"貿易可={_pct(f'evo_q_trade_available_rate_{tag}')},"
                f"漏貿易={_pct(f'evo_q_missed_trade_rate_{tag}')},"
                f"貿易成={_pct(f'evo_q_trade_taken_rate_{tag}')},"
                f"進化打臉={_pct(f'evo_q_face_after_evolve_rate_{tag}')},"
                f"進化未攻={_pct(f'evo_q_evolved_no_attack_rate_{tag}')},"
                f"先攻後進={_pct(f'evo_q_attack_before_evolve_rate_{tag}')},"
                f"pi進化質量={_pm_s})")
        return ("進化品質" + ",".join((
            _qs("lo", "劣"), _qs("mid", "均"),
            _qs("hi", "優")))
            + f",V均={mm.get('cb_value_mean')}"
            f",V邊界佔={_pct('cb_value_boundary_share')}"
            f",cap尾>=26={_pct('cap_ge26_rate')}"
            f"/>=45={_pct('cap_ge45_rate')}"
            f"/>=58={_pct('cap_ge58_rate')}"
            f"(n={mm.get('cap_decisions') or 0})")
    def _alias_s(mm, prefix="alias_", title="別名探針n"):
        # 別名探針段：盛行率/分層加權超額Brier/null超額/
        # 分數（盛行率x超額）。護符為對照通道。判準預登記
        # 見 aggregate_alias_probe 上方註解。block 與跨
        # block 累計分開印，判閘只看累計段。
        def _ch(tag, label):
            _ex = mm.get(f"{prefix}{tag}_excess_brier")
            _nu = mm.get(f"{prefix}{tag}_null_excess_brier")
            _sc = mm.get(f"{prefix}{tag}_score")
            def _f(x):
                return (f"{float(x):+.4f}" if isinstance(
                    x, (int, float)) and x == x else "無")
            _cov = mm.get(f"{prefix}{tag}_coverage")
            _cov_s = (f"{100.0 * float(_cov):.0f}%"
                      if isinstance(_cov, (int, float))
                      else "無")
            _idr = mm.get(f"{prefix}{tag}_id_resid_max")
            return (
                f"{label}盛行={_pct(f'{prefix}{tag}_prevalence')}"
                f"(超額={_f(_ex)},null={_f(_nu)},"
                f"分={_f(_sc)},cov={_cov_s},"
                f"身分resid={_f(_idr)}"
                f"[{mm.get(f'{prefix}{tag}_id_resid_label') or '-'}"
                f" n={mm.get(f'{prefix}{tag}_id_resid_n') or 0}])")
        return (
            f"{title}={mm.get(f'{prefix}total_n') or 0}("
            + ",".join((
                _ch("entered", "入場"),
                _ch("faith", "信仰"),
                _ch("emblem", "紋章"),
                _ch("amulet", "護符對照"),
                _ch("any", "任一"))) + ")")
    def _alias_all_s(mm):
        out = _alias_s(mm)
        if "alias_cum_total_n" in mm:
            out += "," + _alias_s(
                mm, prefix="alias_cum_",
                title="別名探針累計n")
        if mm.get("alias_cum_error"):
            out += f",別名探針累計錯誤={mm['alias_cum_error']}"
        return out
    evo_s = ("進化儀器" + ",".join((
        _evo_stratum("lo", "劣"),
        _evo_stratum("mid", "均"),
        _evo_stratum("hi", "優"))))
    cb_s = (
        f"翻盤門v2={m.get('comeback_gate_v2')},"
        + ",".join((
            _stratum("lo", "劣"),
            _stratum("mid", "均"),
            _stratum("hi", "優")))
        + f",標籤劣佔={_pct('cb_search_label_lo_share')}"
        f"({m.get('cb_search_applied_lo') or 0}/"
        f"{m.get('cb_search_applied_total') or 0},"
        f"劣distinct={m.get('cb_search_root_distinct_lo')}),"
        f"劣uplift={m.get('cb_lo_uplift_pp')}pp"
        f"(新合格佔={_pct('cb_lo_v2only_share')}),"
        f"預期queries v1={m.get('cb_expected_queries_v1')}"
        f"/v2={m.get('cb_expected_queries_v2')}"
        f"(x{m.get('cb_expected_queries_ratio')},"
        f"cap_hit={m.get('cb_cap_hit')}),"
        f"教師糾正拆打臉{m.get('teacher_corrections_face') or 0}"
        f"({m.get('teacher_corrections_face_rate')})"
        f"/空過{m.get('teacher_corrections_pass') or 0}"
        f"({m.get('teacher_corrections_pass_rate')})"
        f"/一般{m.get('teacher_corrections_general') or 0}"
        f"({m.get('teacher_corrections_general_rate')})"
        f"(一般查詢={m.get('teacher_general_queries') or 0},"
        f"exit終值={m.get('teacher_exit_scale')}),"
        f"信仰局{m.get('faith_games') or 0}"
        f"(峰均{m.get('faith_peak_avg')},"
        f">=5率{_pct('faith_peak_ge5_rate')},"
        f">=10率{_pct('faith_peak_ge10_rate')},"
        f"完成{m.get('faith_completions') or 0}"
        f"/局{m.get('faith_completions_per_game')},"
        f"莉>=9打{m.get('faith_liantosi_plays_ge9') or 0}"
        f"首指己符率{_pct('faith_liantosi_first_own_amulet_rate')}),"
        f"PP浪費{m.get('pp_waste_end') or 0}"
        f"/{m.get('pp_end_turns') or 0}"
        f"({_pct('pp_waste_rate')},"
        f"均{m.get('pp_waste_avg_pp')}PP),{evo_s},"
        + _evo_q_s(m) + "," + _alias_all_s(m))
    return (
        f"搜尋蒸餾={m.get('search_distill_applied')}/"
        f"{m.get('search_distill_queries')}"
        f"(改招{m.get('search_distill_changed')},"
        f"弱{m.get('search_distill_weak_applied')}/"
        f"{m.get('search_distill_weak_queries')}"
        f"強{m.get('search_distill_strong_applied')}/"
        f"{m.get('search_distill_strong_queries')},"
        f"{m.get('search_distill_ms')}ms,"
        f"本批弱佔比={m.get('search_distill_weak_share_est')}"
        f"弱率={m.get('search_distill_weak_rate')}"
        f"強率={m.get('search_distill_strong_rate')},"
        f"mix={m.get('search_distill_mix')},"
        f"mult={m.get('search_distill_mult')},"
        f"fpu={m.get('search_distill_fpu_mode') or 'flat'},"
        f"temp={m.get('explore_temperature')},"
        f"eps={m.get('lethal_pi_eps')},"
        f"evo_mult={m.get('search_evo_mult')},"
        f"evo_order={m.get('evo_order_relabel')}"
        f"(事件{m.get('evo_order_events')},"
        f"重標{m.get('evo_order_relabeled')},"
        f"少傷{m.get('evo_order_lost_face')}),"
        f"order_relabel={m.get('order_relabel')}"
        f"(buff事件{m.get('order_buff_events')},"
        f"重標{m.get('order_buff_relabeled')},"
        f"增攻{m.get('order_buff_gain')};"
        f"setup事件{m.get('order_setup_events')},"
        f"重標{m.get('order_setup_relabeled')},"
        f"護符{m.get('order_setup_amulet_events')},"
        f"紋章{m.get('order_setup_emblem_events')},"
        f"增幅{m.get('order_setup_spellboost_events')}),"
        f"card_id={m.get('card_id_enabled')}"
        f"(unknown率{m.get('card_id_unknown_rate')},"
        f"殘差norm中位{m.get('card_id_residual_median')}),"
        f"sh={m.get('search_sh_enabled') or 0}"
        f"(m={m.get('search_sh_m')},"
        f"重疊{m.get('search_sh_overlap')},"
        f"top1={m.get('search_sh_top1_rate')},"
        f"合法{m.get('search_root_legal')},"
        f"distinct{m.get('search_root_distinct')},"
        f"maxN{m.get('search_root_max_n')},"
        f"argmaxVis{m.get('search_pi_argmax_visits')},"
        f"piH={m.get('search_pi_entropy')}),"
        f"葉批={m.get('search_leaf_batch') or 0}"
        f"(calls/q={m.get('search_eval_calls')},"
        f"states/q={m.get('search_eval_states')},"
        f"max批/q={m.get('search_eval_batch_max')}),"
        f"進化{m.get('search_distill_evo_applied')}/"
        f"{m.get('search_distill_evo_queries')}"
        f"(門擋{m.get('search_distill_evo_gate_blocked')}/"
        f"{m.get('search_distill_evo_eligible')}),"
        f"基率={m.get('search_distill_rate')},"
        f"teacher_exit={m.get('teacher_exit_knob')}"
        f"(一般率={m.get('teacher_general_rate')},"
        f"糾正率={m.get('teacher_correction_rate')},"
        f"搜尋標籤率={m.get('teacher_search_label_rate')},"
        f"補量={m.get('teacher_search_supplement')}"
        f"x{m.get('teacher_supplement_scale')}),"
        f"cross_attn={m.get('cross_attn')}"
        f"(wo_norm={m.get('cross_attn_wo_norm')},"
        f"attn_entropy={m.get('cross_attn_entropy')}),"
        f"self_ce={m.get('self_ce_coef')}"
        f"(外部片率={m.get('pi_src_ext_rate')},"
        f"ext_coef={m.get('ext_ce_coef')}),"
        f"標籤前4={top_s},{fail_s},{cb_s})")


def record_search_distill_failure(metrics, exc):
    """搜尋蒸餾失敗計數（純函式）：總數 + 例外類型分類。

    失敗不吞錯到無痕：log 必印失敗數與類型，否則
    queries-applied 的差無法歸因（2026-12-17 誤讀事件）。
    """
    metrics["search_distill_failed"] = int(
        metrics.get("search_distill_failed") or 0) + 1
    by_type = metrics.setdefault(
        "search_distill_failed_by_type", {})
    name = type(exc).__name__ if exc is not None else "Unknown"
    by_type[name] = int(by_type.get(name) or 0) + 1
    return metrics
# 線LQ255 ByteRL OSFP（Xi et al. CoG2023 Hearthstone）：
# 純 self-play 最新模型互打易策略循環/被針對性剋制
# （Haluska & Schmid ALA2024 實證 ByteRL 可被 best
# response 剋制），OSFP 以歷史策略混合為對手逼近 Nash。
# 沙盒 35% 對局一方改用歷史快照模型（池上限 8、每
# >=512 訓練步存一張、指紋去重），歷史方決策不入
# buffer（只訓當前模型面對歷史對手的樣本）；其餘
# 65% 維持當前互打。快照池 data/osfp_pool/，不改
# 契約/buffer schema；無歷史池時明示 0 不假裝。
OSFP_HISTORICAL_RATE = 0.35
OSFP_POOL_MAX = 8
OSFP_SNAPSHOT_MIN_STEPS = 512
# 線LQ255 loss 對齊（DouZero/PerfectDou 蒸餾思想）：
# 沙盒 pi 含搜尋蒸餾/DAgger 教師/斬殺一熱改進分布，
# 原 policy loss 只以 AWR 強化 act、分布資訊全丟，且
# log_softmax 對全部 246（含非法）正規化與推論遮罩
# argmax 不一致。改合法支撐（pi>0 ∪ {act}，防 float16
# 下溢）遮罩 logp，AWR 與 pi 蒸餾 CE（係數 0.15，
# 多數 pi 為自身行為分布防凍結）共用。
PI_DISTILL_COEF = 0.15
# Step362 自我 CE 歸零臂（Nai 2026-12-20 選）：pi CE
# 拆自我片/外部片。自我片=自身行為 pi（克隆錨，劑量
# 約外部片 70-100 倍）；外部片=搜尋/教師/斬殺/順序重標
# 改寫過的 pi（唯一能教未執行招的 CE 通道，係數維持
# PI_DISTILL_COEF 不動，與外部差別係數擇一不可同開）。
# SV_SELF_CE_COEF 預設 0（Step365 併主線：雙臂長段
# 複合 +3.50pp、新 seed 複驗 +1.25pp>0，checkpoint 級
# 證據）；env 可覆寫回 0.15 作回退對照。只刪自我
# 克隆錨，AWR 舊 act 探索質量與 KL anchor
# 0.01/entropy 0.005 不變（判讀邊界：非去陳舊臂）。
# 來源以 pi_src 旗標入 buffer（0 自我/1 外部，int8
# 可選欄位不 bump schema；舊 buffer 缺欄全視為自我，
# 開臂須兩臂 buffer 同步隔離使旗標全覆蓋）。
SELF_CE_COEF = _env_float("SV_SELF_CE_COEF", 0.0, 0.0, 0.5)


def pi_ce_coef_weights(pi_src, self_coef=None,
                       ext_coef=PI_DISTILL_COEF):
    """逐樣本 pi CE 係數（純函式）：外部=ext、自我=self。
    pi_src 缺失/壞值全視為自我（舊 buffer 相容）；係數
    壞值回退預設、夾 [0,0.5]。回 float64 陣列。"""
    sc = SELF_CE_COEF if self_coef is None else _strict_float(self_coef)
    if sc is None or not math.isfinite(sc):
        sc = SELF_CE_COEF
    ec = _strict_float(ext_coef)
    if ec is None or not math.isfinite(ec):
        ec = PI_DISTILL_COEF
    sc = min(0.5, max(0.0, sc)); ec = min(0.5, max(0.0, ec))
    try:
        src = np.asarray(pi_src).reshape(-1)
        if src.dtype.kind not in "iuf":
            raise ValueError
    except Exception:
        return np.full(0, sc, dtype=np.float64)
    return np.where(src > 0, ec, sc).astype(np.float64)
# 第二波B value 混 root search value（MuZero bootstrap 形狀）：
# 搜尋蒸餾狀態的 root value（search_policy 回傳、原丟棄）
# 以 alpha 混入該樣本 value target，降 outcome 標籤方差。
# 僅搜尋樣本（約基礎抽樣率量級）受影響，其餘樣本維持
# outcome-only。混入既有 target 欄位（float32、凸組合仍
# 在 [-1,1]、alpha<0.5 保證 target 正負號不翻轉，輔助
# 勝負標籤 z>0 不變），不改 BUFFER_SCHEMA、舊 buffer
# 可直接續用；但新舊樣本 target 語意漸進混合，乾淨 A/B
# 建議啟用時隔離舊 buffer（見報告判定）。
# root value 來自決定化樹（2樹x24 sims visit 加權 Q），
# 有 determinization 偏差，alpha 先小（0.25）勿高。
VALUE_MIX_ROOT_ALPHA = 0.25


def mix_value_target(outcome, root_value,
                     alpha=VALUE_MIX_ROOT_ALPHA):
    """value target 混 root（純函式）：(1-a)*outcome+a*root。

    root 缺失/壞值回 outcome 原值；root 夾 [-1,1]；
    alpha 夾 [0,0.5]（保正負號與 outcome 主導）。
    """
    try:
        z = float(outcome)
    except (TypeError, ValueError):
        return outcome
    if not math.isfinite(z):
        return outcome
    if root_value is None or isinstance(root_value, bool):
        return z
    try:
        rv = float(root_value)
        a = float(alpha)
    except (TypeError, ValueError):
        return z
    if not math.isfinite(rv) or not math.isfinite(a):
        return z
    rv = max(-1.0, min(1.0, rv))
    a = min(0.5, max(0.0, a))
    return (1.0 - a) * z + a * rv


def osfp_assignments(n_matches, pool_size, rng=None,
                     rate=OSFP_HISTORICAL_RATE):
    """OSFP 對局分配（純函式）：回傳 [(pool_idx, side)]，
    pool_idx=-1 表示當前互打，side 為歷史方 'a'/'b'。
    rng 需 random.Random 相容（random/randrange/choice）。"""
    import random as _random
    rng = rng or _random.Random(0)
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
    rate = min(1.0, max(0.0, rate)) if math.isfinite(rate) else 0.0
    out = []
    for _ in range(max(0, int(n_matches or 0))):
        if pool_size and rng.random() < rate:
            out.append((rng.randrange(int(pool_size)),
                        "a" if rng.random() < 0.5 else "b"))
        else:
            out.append((-1, None))
    return out


def osfp_pool_paths(base_dir=None):
    """歷史快照池路徑（舊到新，檔名時間戳序）。"""
    import glob as _glob
    base = base_dir or os.path.dirname(os.path.abspath(__file__))
    paths = sorted(_glob.glob(os.path.join(
        base, _data_rel("osfp_pool", "*.pt"))))
    return [p for p in paths if os.path.isfile(p)
            and os.path.getsize(p) > 0]


def osfp_maybe_snapshot(base_dir=None, weights_path=None,
                        total_steps=0):
    """訓練步距上次快照 >=512 且指紋不同才存歷史快照，
    池封頂 8 張刪最舊。回傳 {snapshotted, pool_size,
    path}；權重不存在/複製失敗明示不假裝。"""
    import shutil as _shutil
    import time as _time
    base = base_dir or os.path.dirname(os.path.abspath(__file__))
    src = weights_path_for(base_dir, weights_path)
    pool = osfp_pool_paths(base_dir)
    info = {"snapshotted": False, "pool_size": len(pool),
            "path": None}
    # 段內凍結（Nai 2026-12-20 核准，老師退場臂）：
    # SV_OSFP_FREEZE_POOL=1 時不存新快照，兩臂抽樣池
    # 維持共同起點組成；判讀後取消 env 即恢復存。
    # 選不存（非存而不抽）：實作最簡、無血統檔殘留。
    if os.environ.get("SV_OSFP_FREEZE_POOL") == "1":
        info["frozen"] = True
        return info
    if not os.path.isfile(src):
        info["error"] = "尚無權重可快照"
        return info
    meta_path = os.path.join(base, _data_rel("osfp_pool.json"))
    meta = {}
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f) or {}
    except (OSError, ValueError):
        meta = {}
    try:
        last_steps = int(meta.get("last_snapshot_steps") or 0)
    except (TypeError, ValueError):
        last_steps = 0
    steps = int(total_steps or 0)
    fp = weights_fingerprint(src)
    if pool and meta.get("last_fingerprint") == fp:
        return info
    if pool and steps - last_steps < OSFP_SNAPSHOT_MIN_STEPS:
        return info
    pool_dir = os.path.join(base, _data_rel("osfp_pool"))
    try:
        os.makedirs(pool_dir, exist_ok=True)
        stamp = _time.strftime("%Y%m%d_%H%M%S")
        dst = os.path.join(
            pool_dir, f"osfp_{stamp}_{steps}.pt")
        suffix = 0
        while os.path.exists(dst):
            suffix += 1
            dst = os.path.join(
                pool_dir, f"osfp_{stamp}_{steps}_{suffix}.pt")
        _shutil.copyfile(src, dst)
        pool = osfp_pool_paths(base_dir)
        while len(pool) > OSFP_POOL_MAX:
            os.remove(pool.pop(0))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"last_snapshot_steps": steps,
                       "last_fingerprint": fp}, f)
    except OSError as e:
        info["error"] = f"OSFP 快照失敗（{e}）"
        return info
    info.update({"snapshotted": True,
                 "pool_size": len(osfp_pool_paths(base_dir)),
                 "path": dst})
    return info
# Step135 Gemini hydrogen 三次諮詢採納（AWR 階段一）
AWR_BETA = _env_float("SV_AWR_BETA", 0.5, 0.05, 5.0)  # advantage 溫度
AWR_W_MAX = 20.0          # 權重封頂防少數樣本主導
# Step352 探索溫度旋鈕（預設 0.5 不變；B 臂 1.0 驗尾端探索）
EXPLORE_TEMPERATURE = _env_float(
    "SV_EXPLORE_TEMPERATURE", 0.5, 0.05, 4.0)
# 錯斬第一刀（Nai 2026-12-19 回放錯斬）：有斬殺線 pi
# 原一熱首招，loss 支撐集=pi>0∪{act}，做對時支撐單點、
# CE 梯度恆零（正確斬殺零學習訊號），做錯仍贏時 AWR
# 反向強化錯誤動作。eps 平滑：pi=(1-eps)一熱+eps 合法
# 集均勻，支撐集=合法集，做對也有 CE 梯度壓低非斬殺
# 動作。Step355 併主線預設 0.1（eps 臂複合+0.5pp、
# 直接對打53.0%，Nai 核准）；SV_LETHAL_PI_EPS=0 回退。零 schema
# （pi 形狀/dtype 不變、float16 存 eps/n 不下溢），壞值
# 回退預設、夾 [0,0.5]。僅沙盒收集標籤；live/回放覆寫
# 動作不經此常數。
LETHAL_PI_EPS = _env_float("SV_LETHAL_PI_EPS", 0.1, 0.0, 0.5)


def lethal_pi(legal_mask, first_action, eps=None):
    """有斬殺線 pi 標籤（純函式）：(1-eps)一熱首招 +
    eps 合法集（mask>0）均勻。eps 預設 LETHAL_PI_EPS，
    壞值/None 回退常數、夾 [0,0.5]；eps=0 與舊一熱逐字
    相同（float32）。首招不在合法集（浪費融合遮罩後
    斬殺覆蓋）仍得 1-eps，支撐集=合法集∪{首招}；
    合法集空回一熱。和=1。"""
    mask = np.asarray(legal_mask)
    pi = np.zeros(len(mask), dtype=np.float64)
    first = int(first_action)
    e = LETHAL_PI_EPS if eps is None else _strict_float(eps)
    if e is None or not math.isfinite(e):
        e = LETHAL_PI_EPS
    e = min(0.5, max(0.0, e))
    legal = mask > 0
    n = int(legal.sum())
    if e > 0 and n > 0:
        pi[legal] = e / n
        pi[first] += 1.0 - e
    else:
        pi[first] = 1.0
    return pi.astype(np.float32)


def evo_order_face_index(action):
    """打臉動作 127+i*6 回場上索引 i，否則 None。"""
    try:
        a = int(action)
    except (TypeError, ValueError):
        return None
    if 127 <= a <= 151 and (a - 127) % 6 == 0:
        return (a - 127) // 6
    return None


def record_evo_order_pending(pending, env, actor, action,
                             legal_mask, traj_index):
    """打臉時登記待重標候選：同一從者當下可進化/
    超進化才記（之後真花 EP/SEP 才重標）。pending
    以從者物件 id 為鍵（場上位移不影響身分對照），
    同回合首次打臉為準。回是否登記。壞輸入回 False。"""
    idx = evo_order_face_index(action)
    if idx is None or not isinstance(pending, dict):
        return False
    try:
        actor = int(actor)
        board = list(env.boards[actor])
        mask = np.asarray(legal_mask).reshape(-1)
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return False
    if idx >= len(board):
        return False
    legal_evo = tuple(
        a for a in (117 + idx, 122 + idx)
        if a < len(mask) and mask[a] > 0)
    if not legal_evo:
        return False
    # 跨回合/換方殘留先清，防舊候選誤配新回合進化
    for k in [k for k, v in pending.items()
              if v.get("actor") != actor
              or v.get("turn") != turn]:
        pending.pop(k, None)
    key = id(board[idx])
    if key in pending:
        return False
    pending[key] = {
        "traj_index": int(traj_index), "actor": actor,
        "turn": turn, "board_index": idx,
        "legal_evo": legal_evo,
        "support": (mask > 0).copy()}
    return True


def apply_evo_order_relabel(traj, pending, env, actor,
                            action, enabled=True,
                            traj_src=None):
    """進化/超進化時結算待重標：同回合同一從者先
    打臉後進化，把打臉樣本 pi 改教當時同型進化
    動作。回 (事件成立, 是否重標, 少傷估計)；事件
    計數與 enabled 無關（A 臂量基線），enabled=False
    不動 pi。少傷 = 進化增攻 2/超進化 3（不含效果
    增益，下界）。壞輸入回 (False, False, 0)。"""
    try:
        a = int(action)
        actor = int(actor)
    except (TypeError, ValueError):
        return (False, False, 0)
    if not 117 <= a <= 126 or not isinstance(pending, dict):
        return (False, False, 0)
    super_evo = a >= 122
    idx = a - 122 if super_evo else a - 117
    try:
        board = list(env.boards[actor])
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return (False, False, 0)
    if idx >= len(board):
        return (False, False, 0)
    rec = pending.pop(id(board[idx]), None)
    if rec is None or rec.get("actor") != actor \
            or rec.get("turn") != turn:
        return (False, False, 0)
    old_action = (122 if super_evo else 117) \
        + int(rec.get("board_index", -1))
    if old_action not in rec.get("legal_evo", ()):
        return (False, False, 0)
    lost = 3 if super_evo else 2
    if not enabled:
        return (True, False, lost)
    ti = int(rec.get("traj_index", -1))
    if not 0 <= ti < len(traj):
        return (True, False, lost)
    state_tuple, _pi, player, act = traj[ti]
    if player != actor or evo_order_face_index(act) is None:
        return (True, False, lost)
    traj[ti] = (state_tuple,
                lethal_pi(rec.get("support"), old_action),
                player, act)
    if isinstance(traj_src, list) and ti < len(traj_src):
        traj_src[ti] = 1
    return (True, True, lost)
# Step360 動作順序重標補齊：增益前攻擊＋護符/紋章/
# 增幅先放再觸發，兩窄版共用四條件框架（稽核
# action-ordering-audit-20261219）：
# 1 意圖證明：同回合後續實際打出增益/setup 卡；
# 2 反事實合法：較早樣本當下該出牌動作在 legal mask
#   內（setup 另驗 PP 合計與場位合計，交換後觸發牌
#   仍打得出）；
# 3 收益確定：純身材增益增攻>0（打臉多傷確定；貿易
#   僅增攻跨斬殺門檻且守方無謝幕/離場分支才算）、
#   setup 觸發分支無條件/無 event filter/無 choose、
#   動作全為確定非負且至少一項當下確定正收益；
# 4 無資訊揭露：其間（含較早動作本身）抽牌/隨機/
#   檢索/對手動作介入即不重標——以手牌新卡/牌庫
#   張數變化（觀測）＋動作分支揭露分類（隨機等）
#   雙重守衛。只改較早樣本 pi 教增益/setup 出牌
#   （lethal_pi eps 平滑同進化重標），執行與 AWR act
#   不變、不疊獎勵。enabled=False 只計事件（A 基線）。
# 窄版排除（收益/合法不確定，留搜尋標籤）：增益牌
# 帶抽牌/關鍵字/條件/choose/動態值、貿易非跨斬、
# setup 帶 hand_* 觸發（在手受益）、證據/土之印合併
# 護符、替代形態（結晶/激奏）、enhance 分支、需指定
# 目標的 setup、融合/策動/進化作觸發動作。增幅窄版
# 指「在場觸發給手牌增幅」的 setup 卡（spell_played/
# card_played 分支含 spellboost_hand）；增幅 payoff
# 牌先打後法術（方向相反）不在本窄版。
_ORDER_REVEAL_TYPES = frozenset({
    "draw", "draw_until", "draw_then_summon_drawn",
    "tutor", "summon_from_deck", "summon_self_from_deck",
    "copy_opp_deck_to_hand", "copy_opp_hand_to_hand",
    "swap_hands", "shuffle_hand_to_deck",
    "transform_hand_card", "transform_same_name_hand_deck",
    "banish_deck_cards", "reanimate", "copy_from_destroyed",
    "faith_random_split", "gain_random_keywords",
    "distribute_damage", "discard_hand", "banish_hand"})
_ORDER_SETUP_TRIGGERS = (
    "spell_played", "card_played", "ally_follower_entered")
_ORDER_CARD_CACHE = {}


def _order_int(value, default=0):
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _order_branches(card):
    if not isinstance(card, dict):
        return []
    v2 = card.get("effects_v2") or {}
    br = v2.get("branches") if isinstance(v2, dict) else None
    return [b for b in br if isinstance(b, dict)] \
        if isinstance(br, list) else []


def _order_card_type(card):
    raw = (card or {}).get("type", "follower")
    table = {"follower": "follower", "從者": "follower",
             "amulet": "amulet", "護符": "amulet",
             "countdown_amulet": "amulet",
             "倒數護符": "amulet", "spell": "spell",
             "法術": "spell"}
    if isinstance(raw, str):
        return table.get(raw.strip().lower(), "unknown")
    return {1: "follower", 2: "amulet", 3: "amulet",
            4: "spell"}.get(_order_int(raw, -1), "unknown")


def _order_is_emblem(card):
    if not isinstance(card, dict):
        return False
    v2 = card.get("effects_v2") or {}
    return bool(card.get("is_emblem")
                or (isinstance(v2, dict)
                    and v2.get("is_emblem")))


def _order_branch_clean(br):
    """無條件/無 event filter/無 choose 的分支。"""
    if br.get("condition_type") not in (None, "", "none"):
        return False
    if _order_int(br.get("choose_group", 0)) > 0:
        return False
    return not any(k.startswith("event_filter_") and v
                   for k, v in br.items())


def _order_action_reveals(act):
    at = str(act.get("action_type") or "")
    tgt = str(act.get("target") or "")
    return (at in _ORDER_REVEAL_TYPES or "random" in at
            or "random" in tgt)


def _order_branch_reveals(br):
    return any(isinstance(a, dict)
               and _order_action_reveals(a)
               for a in br.get("actions") or [])


def _order_card_info(card):
    """卡片順序重標解析（branches 身分快取，唯讀）。

    回 dict：type/emblem/hand_trigger/spellboost_mech/
    enhance/buff（None 或 (增攻, 是否指定我方從者)）/
    setup（trigger -> 子類或 None，僅分支形狀；當下
    收益確定性另以 context 驗）/fanfare_ok。
    """
    branches = _order_branches(card)
    _v2 = card.get("effects_v2") or {} \
        if isinstance(card, dict) else {}
    _raw = _v2.get("branches") if isinstance(_v2, dict) \
        else None
    key = id(_raw) if isinstance(_raw, list) and _raw \
        else None
    if key is not None:
        hit = _ORDER_CARD_CACHE.get(key)
        if hit is not None and hit[0] is _raw:
            if hit[1]["type"] == _order_card_type(card) \
                    and hit[1]["emblem"] == \
                    _order_is_emblem(card):
                return hit[1]
            info = dict(hit[1])
            info["setup"] = dict(info["setup"])
            info["setup_blocked"] = set(
                info["setup_blocked"])
            info["type"] = _order_card_type(card)
            info["emblem"] = _order_is_emblem(card)
            for _t, _sub in list(info["setup"].items()):
                if _sub == "amulet" and info["emblem"]:
                    info["setup"][_t] = "emblem"
                elif _sub == "emblem" and not info["emblem"]:
                    info["setup"][_t] = "amulet" \
                        if info["type"] == "amulet" else _sub
            return info
    info = {"type": _order_card_type(card),
            "emblem": _order_is_emblem(card),
            "hand_trigger": False, "spellboost_mech": False,
            "enhance": False, "buff": None, "setup": {},
            "fanfare_ok": True, "fanfare_reveals": False,
            "setup_blocked": set(),
            "reveal_triggers": frozenset(
                str(b.get("trigger") or "")
                for b in branches
                if _order_branch_reveals(b)),
            "fanfare_summon": any(
                a.get("action_type") == "summon_follower"
                for b in branches
                if b.get("trigger") == "fanfare"
                for a in b.get("actions") or []
                if isinstance(a, dict))}
    fanfare = [b for b in branches
               if b.get("trigger") == "fanfare"]
    for br in branches:
        trig = str(br.get("trigger") or "")
        if trig.startswith("hand_"):
            info["hand_trigger"] = True
        if br.get("condition_type") in ("spellboost",
                                        "enhance"):
            info["spellboost_mech"] = \
                info["spellboost_mech"] or \
                br.get("condition_type") == "spellboost"
            info["enhance"] = info["enhance"] or \
                br.get("condition_type") == "enhance"
        if "enhance" in trig:
            info["enhance"] = True
        for a in br.get("actions") or []:
            if isinstance(a, dict) and a.get(
                    "value_source") == "spellboost_count":
                info["spellboost_mech"] = True
    if any(_order_branch_reveals(b) for b in fanfare):
        info["fanfare_reveals"] = True
    # 純身材增益：fanfare 全乾淨且動作全為增益我方從者
    if branches:
        if fanfare and all(_order_branch_clean(b)
                           for b in fanfare):
            total, targeted, pure = 0, False, True
            for br in fanfare:
                acts = [a for a in br.get("actions") or []
                        if isinstance(a, dict)]
                if not acts:
                    pure = False
                    break
                for a in acts:
                    at = a.get("action_type")
                    tgt = str(a.get("target") or "")
                    if a.get("value_source") or \
                            _order_int(a.get(
                                "secondary_value", 0)) < 0:
                        pure = False
                        break
                    if at == "buff_all_ally" or (
                            at in ("buff_ally", "buff")
                            and tgt == "all_my_followers"):
                        total += max(0, _order_int(
                            a.get("value", 0)))
                    elif at in ("buff_ally", "buff") and tgt in (
                            "chosen_my_follower",
                            "chosen_any_follower", ""):
                        total += max(0, _order_int(
                            a.get("value", 0)))
                        targeted = True
                    else:
                        pure = False
                        break
                if not pure:
                    break
            if pure and total > 0:
                info["buff"] = (total, targeted)
        # setup fanfare：乾淨、非負確定動作、無指定目標
        # （指定結果隨交換前後場面變，收益不確定）
        for br in fanfare:
            if not _order_branch_clean(br):
                info["fanfare_ok"] = False
                break
            for a in br.get("actions") or []:
                if not isinstance(a, dict) or str(
                        a.get("target") or "").startswith(
                        "chosen_") or \
                        _order_setup_action(a, None) is None:
                    info["fanfare_ok"] = False
                    break
            if not info["fanfare_ok"]:
                break
        # setup 觸發分支形狀：同 trigger 全分支乾淨且
        # 動作全非負確定，才列候選子類
        for trig in _ORDER_SETUP_TRIGGERS:
            matched = [b for b in branches
                       if b.get("trigger") == trig]
            if not matched:
                continue
            if not all(_order_branch_clean(b)
                       for b in matched):
                info["setup_blocked"].add(trig)
                continue
            acts = [a for b in matched
                    for a in b.get("actions") or []
                    if isinstance(a, dict)]
            if not acts or any(
                    _order_setup_action(a, None) is None
                    for a in acts):
                info["setup_blocked"].add(trig)
                continue
            if any(a.get("action_type") in (
                    "spellboost_hand",
                    "spellboost_hand_single") for a in acts):
                info["setup"][trig] = "spellboost"
            elif info["emblem"]:
                info["setup"][trig] = "emblem"
            elif info["type"] == "amulet":
                info["setup"][trig] = "amulet"
            # 從者 setup 僅增幅子類（上方已涵蓋），
            # 法術非紋章不在場不觸發，皆不列候選
    else:
        eff = card.get("effects") or {}
        if isinstance(eff, dict):
            others = sum(abs(_order_int(eff.get(k, 0)))
                         for k in ("draw", "dmg_face",
                                   "dmg_follower", "heal",
                                   "ramp", "sevo_face"))
            if _order_int(eff.get("buff_atk", 0)) > 0 and \
                    _order_int(eff.get("buff_hp", 0)) >= 0 \
                    and others == 0:
                info["buff"] = (_order_int(
                    eff.get("buff_atk", 0)), True)
            if _order_int(eff.get("draw", 0)) > 0:
                info["fanfare_reveals"] = True
    if key is not None:
        if len(_ORDER_CARD_CACHE) >= 8192:
            _ORDER_CARD_CACHE.clear()
        _ORDER_CARD_CACHE[key] = (_raw, dict(info))
    return info


def _order_setup_action(act, ctx):
    """setup 觸發動作判定：None=不確定/負面（排除），
    False=確定非負但當下未必正收益，True=當下確定
    正收益。ctx=None 只驗形狀（正收益以 True 計）。"""
    at = str(act.get("action_type") or "")
    tgt = str(act.get("target") or "")
    if str(act.get("side") or "") in (
            "opp", "enemy", "opponent"):
        return None
    if _order_action_reveals(act) and not (
            at == "draw" and "random" not in tgt):
        return None
    if act.get("value_source"):
        return None
    val = _order_int(act.get("value", 0))
    sec = _order_int(act.get("secondary_value", 0))
    if ctx is None:
        ctx = {}
        shape_only = True
    else:
        shape_only = False

    def certain(flag):
        return True if shape_only or flag else False

    if at == "adjust_countdown":
        if val >= 0 or tgt not in ("self", ""):
            return None
        return certain(ctx.get("countdown", 0) > 0
                       and ctx.get("last_words_ok", False))
    if at in ("spellboost_hand", "spellboost_hand_single"):
        if val <= 0:
            return None
        return certain(ctx.get("spellboost_targets", 0) > 0)
    if at in ("buff_self", "buff_all_ally"):
        if val < 0 or sec < 0 or val + sec <= 0:
            return None
        if at == "buff_self":
            return certain(ctx.get("setup_follower", False))
        return certain(ctx.get("board_follower", False))
    if at == "dmg_face":
        if val <= 0 or tgt not in (
                "opp_leader", "enemy_leader", ""):
            return None
        return certain(not ctx.get("leader_barrier", False))
    if at in ("dmg_follower", "dmg_all_opp",
              "destroy_opp_follower"):
        if at != "destroy_opp_follower" and val <= 0:
            return None
        if tgt.startswith(("chosen_my", "all_my",
                           "my_", "self")):
            return None
        return certain(ctx.get("opp_board", 0) > 0)
    if at == "heal":
        if val <= 0 or tgt not in ("my_leader", ""):
            return None
        return certain(ctx.get("leader_hurt", False))
    if at == "draw":
        if val <= 0:
            return None
        return certain(ctx.get("deck", 1) > 0)
    if at in ("gain_faith", "gain_evidence",
              "add_earth_sigil", "gain_ep", "gain_combo",
              "gain_rally", "add_to_hand"):
        if at in ("add_earth_sigil", "add_to_hand"):
            return certain(True)
        if val <= 0:
            return None
        return certain(True)
    if at == "ramp":
        if val <= 0:
            return None
        return certain(ctx.get("max_pp", 0) < 10)
    if at == "summon_follower":
        return certain(ctx.get("board_space", False))
    if at in ("gain_keyword", "restore_pp",
              "cost_reduce_hand", "cost_reduce_self",
              "set_cost_hand", "gain_emblem",
              "buff_hand_follower",
              "buff_hand_follower_single",
              "gain_keyword_hand", "reduce_opp_pp",
              "gain_max_hp"):
        return False
    return None


def _order_watchers(env, side):
    """場上監視來源卡 dict 清單（從者/護符/紋章）。"""
    cards = []
    try:
        for f in list(env.boards[side]):
            if isinstance(getattr(f, "card_data", None), dict):
                cards.append(f.card_data)
    except Exception:
        pass
    try:
        for e in list(env.amulet_entities[side]):
            card = e.get("card") if isinstance(e, dict) \
                else None
            if isinstance(card, dict):
                cards.append(card)
    except Exception:
        pass
    try:
        for e in list(env.emblems[side]):
            if isinstance(e, dict):
                cards.append(e)
    except Exception:
        pass
    return cards


def _order_triggers_reveal(cards, triggers):
    return any(_order_card_info(card)["reveal_triggers"]
               & triggers for card in cards)


def _order_action_reveals_info(env, actor, action):
    """動作結算是否可能揭露資訊（抽牌/隨機/檢索等）。

    保守判定：未知動作（融合/策動無實體/保留）視為
    揭露；額外 PP 不揭露。只在有 pending 或登記候選
    時呼叫，掃描範圍限相關觸發分支。
    """
    try:
        a = int(action)
        actor = int(actor)
        hand = list(env.hands[actor])
        board = list(env.boards[actor])
        opp_board = list(env.boards[1 - actor])
    except Exception:
        return True
    if a == 157:
        return False
    if 0 <= a <= 116:
        slot = a // 13
        if slot >= len(hand) or not isinstance(
                hand[slot], dict):
            return True
        card = hand[slot]
        info = _order_card_info(card)
        if info["fanfare_reveals"]:
            return True
        trig = {"card_played", "opp_card_played"}
        if info["type"] == "spell":
            trig |= {"spell_played", "opp_spell_played"}
        if info["type"] == "follower" or \
                info["fanfare_summon"]:
            trig |= {"ally_follower_entered",
                     "opp_follower_entered"}
        if _order_triggers_reveal(
                _order_watchers(env, actor)
                + _order_watchers(env, 1 - actor), trig):
            return True
        hand_trig = {"hand_card_played"}
        if info["type"] == "spell":
            hand_trig.add("hand_spellboost")
        if info["type"] == "follower":
            hand_trig.add("hand_ally_entered")
        return _order_triggers_reveal(
            [c for c in hand if isinstance(c, dict)],
            hand_trig)
    if 127 <= a <= 156:
        idx, tgt = (a - 127) // 6, (a - 127) % 6
        if idx >= len(board):
            return True
        atk_f = board[idx]
        cards = [getattr(atk_f, "card_data", None)]
        trig = {"strike", "clash", "follower_damaged"}
        if tgt == 0:
            if _order_triggers_reveal(
                    _order_watchers(env, 1 - actor),
                    {"leader_damaged"}):
                return True
        else:
            if tgt - 1 >= len(opp_board):
                return True
            def_f = opp_board[tgt - 1]
            cards.append(getattr(def_f, "card_data", None))
            if _order_int(getattr(def_f, "hp", 0)) <= \
                    _order_int(getattr(atk_f, "atk", 0)) or \
                    _order_int(getattr(atk_f, "hp", 0)) <= \
                    _order_int(getattr(def_f, "atk", 0)):
                trig |= {"last_words", "left_field",
                         "banished", "ally_follower_destroyed",
                         "opp_follower_destroyed",
                         "ally_follower_entered",
                         "opp_follower_entered"}
                cards += _order_watchers(env, actor)
                cards += _order_watchers(env, 1 - actor)
        return _order_triggers_reveal(
            [c for c in cards if isinstance(c, dict)], trig)
    if 117 <= a <= 126:
        idx = a - 122 if a >= 122 else a - 117
        if idx >= len(board):
            return True
        trig = {"evolve" if a < 122 else "super_evolve",
                "ally_evolved", "ally_super_evolved",
                "opp_evolved", "opp_super_evolved"}
        cards = _order_watchers(env, actor) \
            + _order_watchers(env, 1 - actor) \
            + [c for c in hand if isinstance(c, dict)]
        return _order_triggers_reveal(
            cards, trig | {"hand_ally_evolved",
                           "hand_ally_super_evolved"})
    if 160 <= a <= 164:
        ents = []
        try:
            ents = list(env._board_entities(actor))
        except Exception:
            return True
        if a - 160 >= len(ents):
            return True
        kind, obj = ents[a - 160]
        card = getattr(obj, "card_data", None) \
            if kind == "follower" else (
                obj.get("card") if isinstance(obj, dict)
                else None)
        if not isinstance(card, dict):
            return True
        return _order_triggers_reveal([card], {"act"})
    return True


def _order_card_key(card):
    """手牌身分鍵：sim 增幅/減費會複製卡 dict，
    id 對照失效；以卡名+card_id+類型認同一張卡
    （同名複本互換不影響順序教訓）。"""
    if not isinstance(card, dict):
        return ("__id__", id(card))
    name = str(card.get("name") or "")
    cid = card.get("card_id", card.get("id", ""))
    if not name and cid in (None, ""):
        return ("__id__", id(card))
    return (name, str(cid), _order_card_type(card))


def _order_snapshot(env, actor):
    try:
        hand_ids = {}
        for c in env.hands[actor]:
            k = _order_card_key(c)
            hand_ids[k] = hand_ids.get(k, 0) + 1
    except Exception:
        hand_ids = {}
    try:
        decks = tuple(len(env.decks[s]) for s in (0, 1))
    except Exception:
        decks = None
    return hand_ids, decks


def _order_contaminated(env, actor, rec):
    """結算時觀測守衛：手牌出現登記時不存在的卡 id
    （抽牌/入手/回手）或任一牌庫張數變化即污染。"""
    hand_ids, decks = _order_snapshot(env, actor)
    snap = rec.get("hand_ids", {})
    if any(n > snap.get(k, 0) for k, n in hand_ids.items()):
        return True
    return decks is not None and rec.get("decks") is not None \
        and decks != rec["decks"]


def _order_cost(env, actor, card):
    fn = getattr(env, "_play_cost_preview", None)
    if callable(fn):
        try:
            return max(0, _order_int(fn(card, actor)))
        except Exception:
            pass
    return max(0, _order_int(card.get("cost", 0)))


def _order_alt_form(env, actor, card):
    fn = getattr(env, "_alt_form", None)
    if callable(fn):
        try:
            return fn(card, actor) is not None
        except Exception:
            return True
    return False


def _order_prune(pending, actor, turn):
    for k in [k for k, v in pending.items()
              if v.get("actor") != actor
              or v.get("turn") != turn]:
        pending.pop(k, None)


def record_order_pending(pending, env, actor, action,
                         legal_mask, traj_index):
    """較早動作登記待重標候選，回登記數。

    攻擊動作登記增益候選（手牌純增益牌當下合法）；
    出牌動作登記 setup 候選（手牌護符/紋章/增幅
    setup 當下合法且交換後觸發牌仍打得出）。同
    setup 卡/同增益+從者只留最早候選。較早動作
    本身揭露資訊者不登記。壞輸入回 0。
    """
    if not isinstance(pending, dict):
        return 0
    try:
        a = int(action)
        actor = int(actor)
        hand = list(env.hands[actor])[:9]
        board = list(env.boards[actor])
        opp_board = list(env.boards[1 - actor])
        mask = np.asarray(legal_mask).reshape(-1)
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return 0
    if len(mask) < 246:
        return 0
    _order_prune(pending, actor, turn)
    if not (127 <= a <= 156 or 0 <= a <= 116):
        return 0
    # 候選預檢（熱路徑）：手牌無增益/setup 形狀者
    # 免揭露掃描直接回 0
    if 127 <= a <= 156:
        _idx = (a - 127) // 6
        if _idx >= len(board) or not any(
                isinstance(c, dict)
                and _order_card_info(c)["buff"]
                and mask[slot * 13 + (
                    8 + _idx if _order_card_info(c)["buff"][1]
                    else 0)] > 0
                for slot, c in enumerate(hand)):
            return 0
    else:
        _slot = a // 13
        if _slot >= len(hand) or not isinstance(
                hand[_slot], dict):
            return 0
        _tt = _order_card_info(hand[_slot])["type"]
        _kinds = {"card_played"}
        if _tt == "spell":
            _kinds.add("spell_played")
        elif _tt == "follower":
            _kinds.add("ally_follower_entered")
        elif _tt != "amulet":
            return 0
        if not any(
                j != _slot and isinstance(c, dict)
                and _kinds & set(
                    _order_card_info(c)["setup"])
                and mask[j * 13] > 0
                for j, c in enumerate(hand)):
            return 0
    if _order_action_reveals_info(env, actor, a):
        return 0
    hand_ids, decks = _order_snapshot(env, actor)
    base = {"traj_index": int(traj_index), "actor": actor,
            "turn": turn, "support": (mask > 0).copy(),
            "hand_ids": hand_ids, "decks": decks}
    recorded = 0
    if 127 <= a <= 156:
        idx, tgt = (a - 127) // 6, (a - 127) % 6
        if idx >= len(board):
            return 0
        follower = board[idx]
        atk = _order_int(getattr(follower, "atk", 0))
        for slot, card in enumerate(hand):
            if not isinstance(card, dict):
                continue
            info = _order_card_info(card)
            if not info["buff"] or info["enhance"] or \
                    _order_alt_form(env, actor, card):
                continue
            gain_atk, targeted = info["buff"]
            play = slot * 13 + (8 + idx if targeted else 0)
            if mask[play] <= 0:
                continue
            if tgt == 0:
                try:
                    opp_hp = _order_int(env.hp[1 - actor])
                    barrier = bool(
                        env.leader_barrier[1 - actor])
                except Exception:
                    continue
                if barrier or opp_hp <= atk:
                    continue
            else:
                if tgt - 1 >= len(opp_board):
                    continue
                defender = opp_board[tgt - 1]
                def_hp = _order_int(getattr(defender, "hp", 0))
                def_atk = _order_int(
                    getattr(defender, "atk", 0))
                # 貿易窄版：增攻恰跨斬殺門檻、守方無
                # 屏障/免傷/傷害上限/謝幕離場分支、
                # 攻方實際貿易存活且無必殺先斬
                if not (atk < def_hp <= atk + gain_atk) or \
                        getattr(defender, "barrier", False) or \
                        getattr(defender, "immune_damage",
                                False) or \
                        getattr(defender, "damage_cap", None) \
                        or getattr(follower, "bane", False):
                    continue
                def_card = getattr(defender, "card_data", None)
                if isinstance(def_card, dict) and any(
                        br.get("trigger") in (
                            "last_words", "left_field",
                            "banished")
                        for br in _order_branches(def_card)):
                    continue
                survives = _order_int(
                    getattr(follower, "hp", 0)) > def_atk \
                    or getattr(follower, "barrier", False) \
                    or getattr(follower, "immune_damage",
                               False) \
                    or getattr(follower, "super_traits_active",
                               False)
                if not survives or (
                        getattr(defender, "bane", False)
                        and def_atk > 0
                        and not getattr(follower, "barrier",
                                        False)):
                    continue
            key = ("buff", _order_card_key(card),
                   id(follower))
            if key in pending:
                continue
            pending[key] = {**base, "kind": "buff",
                            "card_key": _order_card_key(card),
                            "follower_id": id(follower),
                            "teach": play, "gain": gain_atk,
                            "targeted": targeted}
            recorded += 1
        return recorded
    if 0 <= a <= 116:
        slot = a // 13
        if slot >= len(hand) or not isinstance(
                hand[slot], dict):
            return 0
        trigger_card = hand[slot]
        tinfo = _order_card_info(trigger_card)
        if tinfo["enhance"] or _order_alt_form(
                env, actor, trigger_card):
            return 0
        trig_kinds = {"card_played"}
        if tinfo["type"] == "spell":
            trig_kinds.add("spell_played")
        elif tinfo["type"] == "follower":
            trig_kinds.add("ally_follower_entered")
        elif tinfo["type"] != "amulet":
            return 0
        try:
            cur_pp = _order_int(env.cur_pp[actor], -1)
            max_pp = _order_int(env.max_pp[actor])
            leader_hurt = _order_int(env.hp[actor]) < \
                _order_int(getattr(env, "max_hp_leader",
                                   [20, 20])[actor], 20)
            leader_barrier = bool(
                env.leader_barrier[1 - actor])
        except Exception:
            return 0
        if cur_pp < 0:
            return 0
        trigger_cost = _order_cost(env, actor, trigger_card)
        trigger_occupies = tinfo["type"] in (
            "follower", "amulet") and not tinfo["emblem"]
        try:
            slots_used = len(board) + len(
                env.amulet_entities[actor])
        except Exception:
            slots_used = len(board)
        for sslot, card in enumerate(hand):
            if sslot == slot or not isinstance(card, dict):
                continue
            info = _order_card_info(card)
            subclass = next(
                (info["setup"][t] for t in _ORDER_SETUP_TRIGGERS
                 if t in trig_kinds and t in info["setup"]),
                None)
            if subclass is None or \
                    trig_kinds & info["setup_blocked"] or \
                    info["hand_trigger"] or \
                    info["enhance"] or not info["fanfare_ok"] \
                    or _order_alt_form(env, actor, card):
                continue
            if tinfo["type"] == "spell" and \
                    info["spellboost_mech"]:
                # 觸發法術先增幅 setup 本身，交換淨收益
                # 不確定
                continue
            v2 = card.get("effects_v2") or {}
            if isinstance(v2, dict) and v2.get(
                    "is_earth_sigil"):
                continue
            if "證據" in str(card.get("name") or ""):
                continue
            play = sslot * 13
            if mask[play] <= 0:
                continue
            if cur_pp < trigger_cost + _order_cost(
                    env, actor, card):
                continue
            setup_occupies = info["type"] in (
                "follower", "amulet") and not info["emblem"]
            if slots_used + int(setup_occupies) + \
                    int(trigger_occupies) > 5:
                continue
            if info["emblem"]:
                try:
                    emblems = list(env.emblems[actor])
                except Exception:
                    emblems = []
                name = str(card.get("name") or "")
                if len(emblems) >= 5 or (name and any(
                        str(e.get("name") or "") == name
                        for e in emblems
                        if isinstance(e, dict))):
                    continue
            countdown = _order_int(
                card.get("countdown",
                         (v2.get("countdown")
                          if isinstance(v2, dict) else 0)))
            last_words = [b for b in _order_branches(card)
                          if b.get("trigger") == "last_words"]
            last_words_ok = bool(last_words) and all(
                _order_branch_clean(b) and all(
                    _order_setup_action(x, None) is not None
                    for x in b.get("actions") or []
                    if isinstance(x, dict))
                for b in last_words)
            ctx = {
                "countdown": countdown,
                "last_words_ok": last_words_ok,
                "spellboost_targets": sum(
                    1 for j, c in enumerate(hand)
                    if j not in (slot, sslot)
                    and isinstance(c, dict)
                    and _order_card_info(c)["spellboost_mech"]),
                "setup_follower": info["type"] == "follower",
                "board_follower": bool(board)
                or info["type"] == "follower"
                or tinfo["type"] == "follower",
                "leader_barrier": leader_barrier,
                "opp_board": len(opp_board),
                "leader_hurt": leader_hurt,
                "deck": decks[actor] if decks else 1,
                "max_pp": max_pp,
                "board_space": slots_used
                + int(setup_occupies)
                + int(trigger_occupies) < 5}
            matched = [b for b in _order_branches(card)
                       if b.get("trigger") in trig_kinds
                       and b.get("trigger")
                       in info["setup"]]
            if not any(_order_setup_action(x, ctx) is True
                       for b in matched
                       for x in b.get("actions") or []
                       if isinstance(x, dict)):
                continue
            key = ("setup", _order_card_key(card))
            if key in pending:
                continue
            pending[key] = {**base, "kind": "setup",
                            "card_key": _order_card_key(card),
                            "subclass": subclass,
                            "teach": play, "gain": 1}
            recorded += 1
        return recorded
    return 0


def apply_order_relabel(traj, pending, env, actor, action,
                        enabled=True, traj_src=None):
    """後續動作結算待重標，回計數 dict。

    出牌動作與 pending 的增益/setup 卡身分對照（增益
    另對照目標從者身分；全體增益結算全部候選）。
    事件計數與 enabled 無關，enabled=False 不動 pi。
    污染（手牌新卡/牌庫變化）或跨回合/換方不結算。
    """
    counts = {"buff_events": 0, "buff_relabeled": 0,
              "buff_gain": 0, "setup_events": 0,
              "setup_relabeled": 0, "setup_amulet": 0,
              "setup_emblem": 0, "setup_spellboost": 0}
    if not isinstance(pending, dict) or not pending:
        return counts
    try:
        a = int(action)
        actor = int(actor)
        hand = list(env.hands[actor])
        board = list(env.boards[actor])
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return counts
    _order_prune(pending, actor, turn)
    if not 0 <= a <= 116:
        return counts
    slot, tgt = a // 13, a % 13
    if slot >= len(hand) or not isinstance(hand[slot], dict):
        return counts
    card = hand[slot]
    if _order_alt_form(env, actor, card):
        return counts
    for key in list(pending):
        rec = pending[key]
        if rec.get("card_key") != _order_card_key(card):
            continue
        pending.pop(key, None)
        if rec.get("kind") == "buff":
            if rec.get("targeted"):
                if not 8 <= tgt <= 12 or \
                        tgt - 8 >= len(board) or \
                        id(board[tgt - 8]) != rec.get(
                            "follower_id"):
                    continue
            elif tgt != 0 or not any(
                    id(f) == rec.get("follower_id")
                    for f in board):
                continue
        elif rec.get("kind") == "setup":
            if tgt != 0:
                continue
        else:
            continue
        if _order_contaminated(env, actor, rec):
            continue
        ti = _order_int(rec.get("traj_index", -1), -1)
        if not 0 <= ti < len(traj):
            continue
        state_tuple, _pi, player, act = traj[ti]
        if player != actor:
            continue
        if rec["kind"] == "buff":
            counts["buff_events"] += 1
            counts["buff_gain"] += _order_int(rec.get("gain"))
        else:
            counts["setup_events"] += 1
            sub = rec.get("subclass")
            if sub in ("amulet", "emblem", "spellboost"):
                counts[f"setup_{sub}"] += 1
        if enabled:
            traj[ti] = (state_tuple,
                        lethal_pi(rec.get("support"),
                                  _order_int(rec.get("teach"))),
                        player, act)
            if isinstance(traj_src, list) \
                    and ti < len(traj_src):
                traj_src[ti] = 1
            counts[f"{rec['kind']}_relabeled"] += 1
    return counts


def order_relabel_step(traj, pending, env, actor, action,
                       legal_mask, traj_index, enabled=True,
                       traj_src=None):
    """單決策統一入口：先結算、揭露動作清其餘
    pending、再登記新候選。回 apply 計數 dict。"""
    counts = apply_order_relabel(
        traj, pending, env, actor, action, enabled=enabled,
        traj_src=traj_src)
    if isinstance(pending, dict) and pending and \
            _order_action_reveals_info(env, actor, action):
        pending.clear()
    record_order_pending(
        pending, env, actor, action, legal_mask, traj_index)
    return counts

# 線KE255：buffer 抽樣新近加權半衰期（buffer 長度比例）。
# buffer 依時間序保存（append 保留最新），均勻抽樣使最新
# 一輪樣本只佔 batch 的 1/8（4096/32768），舊策略/舊牌效
# 樣本稀釋新訊號。半衰期 0.5 倍 buffer：最新一輪佔比
# 約 21%、有效樣本比例約 0.87，溫和偏重新樣本不丟多樣性。
RECENCY_HALF_LIFE_FRAC = 0.5


def recency_weights(n, half_life_frac=RECENCY_HALF_LIFE_FRAC):
    """時間序 buffer 的新近權重（純函式）：最新=1、往前
    每 half_life_frac*n 筆減半。n<=0 回空陣列；壞半衰期
    回退預設。回傳未正規化 float64 權重。"""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return np.zeros(0, dtype=np.float64)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    hl = _strict_float(half_life_frac)
    if hl is None or not math.isfinite(hl) or hl <= 0:
        hl = RECENCY_HALF_LIFE_FRAC
    age = (n - 1 - np.arange(n, dtype=np.float64))
    return np.power(0.5, age / (hl * n))
TRAIN_STATE_REL = _data_rel("sandbox_train_state.json")

def guard_strength(total_steps=0) -> float:
    """空過防呆退火：<=2000步=1，>=10000步=GUARD_MIN下限。"""
    t = _strict_float(total_steps)
    if t is None: t=0.0
    # 線B20：NaN 原使兩比較皆 False 回傳 NaN，guard 遮罩/
    # pi 封頂乘 NaN 全失效；非有限步數同 explore_rate 回 0 步。
    if not math.isfinite(t): t=0.0
    if t<=GUARD_FULL_STEPS: return 1.0
    if t>=GUARD_OFF_STEPS: return GUARD_MIN
    return 1.0-(1.0-GUARD_MIN)*(t-GUARD_FULL_STEPS)/(GUARD_OFF_STEPS-GUARD_FULL_STEPS)

def load_train_state(base_dir=None) -> dict:
    base=str(base_dir) if base_dir else _CONFIG_BASE_DIR
    try:
        with open(os.path.join(base,TRAIN_STATE_REL),encoding="utf-8-sig") as f:
            d=json.load(f); return d if isinstance(d,dict) else {}
    except Exception: return {}

def save_train_state(state, base_dir=None):
    # 線B25：非 dict 原寫入後 load 回 {}，total_steps/
    # last_cumulative 靜默歸零（guard 重置、重訓同批）；
    # 明示拒絕。tmp 唯一名+失敗清理（原固定名併發互踩、
    # 序列化失敗留殘檔）。
    if not isinstance(state, dict):
        raise ValueError("train state 須為 dict")
    base=str(base_dir) if base_dir else _CONFIG_BASE_DIR
    path=os.path.join(base,TRAIN_STATE_REL)
    os.makedirs(os.path.dirname(path),exist_ok=True)
    tmp=path+f".tmp{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp,"w",encoding="utf-8") as f:
            # 線F29：NaN/Inf 原寫入非法 JSON 字面，外部
            # 工具無法解析且 total_steps 靜默變 NaN；
            # allow_nan=False 明示拒絕、舊檔保留。
            json.dump(state,f,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

def planned_train_steps(new_samples, batch_size=128) -> int:
    """replay ratio控制：steps≈新樣本×ratio/batch，封頂防過擬合舊buffer。"""
    # 線E11：非有限/非數值輸入回退（原 NaN 直接 ValueError
    # 中止訓練；batch<=0 原以1計使 steps 封頂64、重播比例
    # 暴增16倍過擬合舊 buffer）。
    # 線F26：bool batch 原變 1、steps 封頂 64 重播舊 buffer
    ns = _strict_float(new_samples)
    if ns is None or not math.isfinite(ns) or ns <= 0: return 0
    _bs = _strict_float(batch_size)
    bs = int(_bs) if _bs is not None and math.isfinite(_bs) else 128
    if bs <= 0: bs = 128
    # replay ratio>1 時步數封頂同比例放大，否則封頂 64
    # 會把 ratio 2 吃掉（每 burst 樣本量大時恆打滿封頂）。
    cap = max(1, int(round(
        SANDBOX_MAX_TRAIN_STEPS * SANDBOX_REPLAY_RATIO)))
    return max(1, min(cap,
        int(round(ns * SANDBOX_REPLAY_RATIO / bs))))

def awr_weights(advantages, beta=AWR_BETA, w_max=AWR_W_MAX):
    """AWR 權重（純函式）：batch 標準化 advantage 後
    w=clip(exp(A/beta),0,w_max)；勝局/高於預期樣本權重大、
    敗招權重趨近 0，取代 pi 自我蒸餾（hydrogen 建議）。
    回傳 (weights, ess_ratio)；ESS=(Σw)²/Σw²/n 過低代表
    權重集中少數樣本，應調大 beta。"""
    # 線F26：字串/bool advantage 原崩潰或捏造權重；壞值
    # 以 0 計（同非有限值），全壞退均勻權重不中斷訓練。
    # 線D36：字串數字元素原解析捏造權重；非數值元素
    # 以 0 計（全壞退均勻，線F26 既定慣例）。
    try:
        _raw = np.asarray(advantages)
        if _raw.dtype.kind in "iuf":
            a = _raw.astype(np.float64).reshape(-1)
        elif _raw.dtype == bool:
            a = np.zeros(_raw.size, dtype=np.float64)
        else:
            a = np.array([
                float(x) if isinstance(
                    x, (int, float, np.integer, np.floating))
                and not isinstance(x, bool) else 0.0
                for x in _raw.reshape(-1)], dtype=np.float64)
    except (TypeError, ValueError):
        try:
            _n = len(list(advantages))
        except Exception:
            _n = 0
        a = np.zeros(_n, dtype=np.float64)
    if a.size == 0:
        return a, 0.0
    a = np.where(np.isfinite(a), a, 0.0)
    # 線B20：beta/w_max 壞值防呆（原 w_max=NaN 使權重全
    # NaN、負值使權重全負 policy 反向學、beta 非數值崩潰、
    # beta<=0 以 1e-6 計 exp overflow）。回退預設值。
    beta = _strict_float(beta)
    if beta is None or not math.isfinite(beta) or beta <= 0:
        beta = AWR_BETA
    w_max = _strict_float(w_max)
    if w_max is None or not math.isfinite(w_max) or w_max <= 0:
        w_max = AWR_W_MAX
    # 線D36：advantage 1e308 量級 mean/std 溢位 inf，
    # z 全 NaN、權重 NaN 進 loss；標準化對尺度不變，
    # 先除 max|a| 再算（相對權重不變）。
    _scale = float(np.abs(a).max())
    if _scale > 0:
        a = a / _scale
    std = float(a.std())
    z = (a - float(a.mean())) / std if std > 1e-8 else a - float(a.mean())
    # beta 極小時 z/beta 溢位警告；先夾 z 再除，結果等價
    w = np.clip(np.exp(np.clip(z, -50.0 * beta, 50.0 * beta)
                       / beta), 0.0, w_max)
    # 線F11 損失平衡：未正規化時 w.mean 隨 batch 組成浮動
    # 2.3~4.3（探測實測），policy 梯度尺度跟著浮動且壓過
    # value（0.5*Huber）約 8~16 倍，共用 trunk 幾乎只學
    # policy。正規化 mean=1 只改整體尺度、不改相對權重，
    # ESS 對尺度不變；policy_loss 跨輪亦可比較。
    _mean = float(w.mean())
    if _mean > 0 and math.isfinite(_mean):
        w = w / _mean
    # 線AX254：正規化會突破 w_max 封頂（極端集中時
    # beta=0.01 實測 max 127.9 > 20，封頂防主導失效）；
    # 正規化後再夾一次，ESS 以最終權重計。
    w = np.clip(w, 0.0, w_max)
    ess = float(w.sum() ** 2 / max(1e-12, float((w ** 2).sum())) / a.size)
    return w, ess

def entropy_coef(total_steps=0) -> float:
    """entropy bonus 係數退火 0.015→0.005（1 萬步）。"""
    _t = _strict_float(total_steps)
    t = max(0.0, _t) if _t is not None else 0.0
    if not math.isfinite(t): t = 0.0  # 線B20：同 guard 壞步數回 0
    return 0.015 - 0.010 * min(1.0, t / 10000.0)

def teacher_correction_rate(total_steps=0) -> float:
    """DAgger教師糾正機率beta：0.50線性退火至0.20下限
    （5萬步）。壞步數回起點值，不捏造已退火。"""
    t = _strict_float(total_steps)
    if t is None or not math.isfinite(t) or t < 0:
        t = 0.0
    frac = min(1.0, t / TEACHER_CORRECTION_DECAY_STEPS)
    return (TEACHER_CORRECTION_START
            - (TEACHER_CORRECTION_START
               - TEACHER_CORRECTION_FLOOR) * frac)

def teacher_exit_scale(disagreements=0, queries=0) -> float:
    """老師退場權重0~1（純函式）：一般抽查中教師與
    模型argmax分歧率>=40%全權、<=10%退場、其間線性；
    查詢<50或壞輸入回1.0（證據不足不退場、不捏造）。"""
    d = _strict_float(disagreements)
    q = _strict_float(queries)
    if (d is None or q is None or not math.isfinite(d)
            or not math.isfinite(q) or q < TEACHER_EXIT_MIN_QUERIES
            or d < 0 or d > q):
        return 1.0
    rate = d / q
    span = TEACHER_EXIT_FULL_DISAGREE - TEACHER_EXIT_ZERO_DISAGREE
    return max(0.0, min(1.0,
                        (rate - TEACHER_EXIT_ZERO_DISAGREE) / span))

def teacher_distill_rate(total_steps=0, exit_scale=1.0) -> float:
    """一般決策教師抽樣率：0.20退火至0.05下限（10萬步），
    再乘退場權重（模型追上老師後可降至0）。"""
    t = _strict_float(total_steps)
    if t is None or not math.isfinite(t) or t < 0:
        t = 0.0
    frac = min(1.0, t / TEACHER_DISTILL_DECAY_STEPS)
    base = (TEACHER_DISTILL_START
            - (TEACHER_DISTILL_START
               - TEACHER_DISTILL_FLOOR) * frac)
    w = _strict_float(exit_scale)
    if w is None or not math.isfinite(w):
        w = 1.0
    return base * max(0.0, min(1.0, w))

def teacher_pi_mix(exit_scale=1.0, agree=False) -> float:
    """教師pi混權重：0.75乘退場權重；一致時減半，
    防以0.75強化自身採樣動作造成自我確認/熵塌陷。"""
    w = _strict_float(exit_scale)
    if w is None or not math.isfinite(w):
        w = 1.0
    mix = TEACHER_PI_MIX * max(0.0, min(1.0, w))
    return mix * TEACHER_AGREE_MIX_FACTOR if agree else mix


def teacher_exit_doses(total_steps=0, exit_scale=1.0,
                       enabled=None,
                       search_base_rate=None,
                       supplement_scale=None) -> dict:
    """老師退場劑量三數（純函式）。

    回 {enabled, general_rate, correction_rate,
    search_rate, search_supplement}：
    - 未開：general=teacher_distill_rate(steps, exit_scale)、
      search=search_base_rate（預設 SEARCH_DISTILL_RATE）、
      supplement=0，行為與現行逐字一致。
    - 開：general=0；correction 不變（空過/打臉保留）；
      supplement=teacher_distill_rate(steps, 1.0)（被移除
      一般標籤率的上限劑量，exit_scale 動態值只會更小，
      補量不低估）；search=base+supplement。
    劑量例（steps=77584）：general 上限約 1.12%、搜尋
    基率 2.00%→3.12%（queries 約 +56%，cap 256 內；
    兩率分母母體不同——一般為 meaningful>=2 非結束
    決策、搜尋為資格門通過決策——為近似補量，實測
    以 log 三數與 queries/cap_hit 為準）。
    """
    on = (TEACHER_EXIT_KNOB > 0 if enabled is None
          else bool(enabled))
    base = SEARCH_DISTILL_RATE if search_base_rate is None \
        else search_base_rate
    b = _strict_float(base)
    if b is None or not math.isfinite(b) or b < 0:
        b = SEARCH_DISTILL_RATE
    general = teacher_distill_rate(total_steps, exit_scale)
    scale = (TEACHER_EXIT_SUPPLEMENT_SCALE
             if supplement_scale is None else supplement_scale)
    scale = _strict_float(scale)
    if scale is None or not math.isfinite(scale) or scale < 0:
        scale = 1.0
    supplement = (teacher_distill_rate(total_steps, 1.0) * scale
                  if on else 0.0)
    return {
        "enabled": int(on),
        "general_rate": 0.0 if on else general,
        "correction_rate": teacher_correction_rate(
            total_steps),
        "search_rate": b + supplement,
        "search_supplement": supplement,
        "supplement_scale": scale if on else 1.0,
    }


def extra_pp_enables_play(env, actor, legal_mask=None) -> bool:
    """後攻 +PP(157) 能啟用一張原本差 1 費的從者/護符。

    GLOBAL 只編 p==1，未編 extra_pp_used 段別；meaningful
    又排除 157，模型可帶著可用 +PP 與差1費鋪場牌直接
    結束回合，且不觸發 idle/teacher/pass 監控。此判定
    只認「+PP 立刻能多鋪一張」：不強制提早用掉 +PP
    （保留時機選擇），法術留解不算。壞輸入回 False。"""
    try:
        actor = int(actor)
        if actor == (getattr(env, "first_player", 0) or 0):
            return False
        cur = float(env.cur_pp[actor])
        hand = list(env.hands[actor])[:9]
    except Exception:
        return False
    mask = legal_mask
    if mask is None:
        try:
            mask = env.get_legal_mask()
        except Exception:
            return False
    try:
        m = np.asarray(mask, dtype=np.float64).reshape(-1)
    except Exception:
        return False
    if len(m) <= 157 or m[157] <= 0:
        return False
    for card in hand:
        if _card_type_name(card) not in ("follower", "amulet"):
            continue
        try:
            eff = env._effective_cost(card)
        except Exception:
            try:
                eff = (card or {}).get("cost", 0)
            except Exception:
                continue
        try:
            if float(eff) == cur + 1:
                return True
        except (TypeError, ValueError):
            continue
    return False


def teacher_query_state(env, actor, legal_mask=None) -> bool:
    """值得查教師的空過狀態（線ME255 全面加強）：有攻擊
    合法不分回合查（打臉免費傷害，開局漏打同樣糾正），
    或 T>=4 有可打從者/護符（鋪場閒置）。僅法術留解/
    進化/策動/融合不查，保留控制牌合法保留；壞輸入
    回False。"""
    try:
        actor = int(actor)
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return False
    mask = legal_mask
    if mask is None:
        try:
            mask = env.get_legal_mask()
        except Exception:
            return False
    try:
        m = np.asarray(mask, dtype=np.float64).reshape(-1)
    except Exception:
        return False
    if len(m) <= END_TURN_ACTION or m[END_TURN_ACTION] <= 0:
        return False
    if any(m[a] > 0 for a in range(127, min(157, len(m)))):
        return True
    if extra_pp_enables_play(env, actor, m):
        return True
    if turn < IDLE_PASS_MIN_TURN:
        return False
    try:
        hand = env.hands[actor]
    except Exception:
        return False
    for i, card in enumerate(list(hand)[:9]):
        if _card_type_name(card) not in ("follower", "amulet"):
            continue
        base = i * 13
        if any(base + t < len(m) and m[base + t] > 0
               for t in range(13)):
            return True
    return False


def blend_teacher_pi(pi, teacher_action,
                     mix=TEACHER_PI_MIX):
    """pi混入教師一熱（純函式）：(1-mix)*pi+mix*onehot，
    正規化回float32；壞輸入回原pi複本不捏造。"""
    try:
        p = np.asarray(pi, dtype=np.float64).reshape(-1).copy()
        a = int(teacher_action)
        w = float(mix)
    except Exception:
        return pi
    if (p.size == 0 or not 0 <= a < p.size
            or not math.isfinite(w)):
        return p.astype(np.float32)
    w = max(0.0, min(1.0, w))
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    if p.sum() <= 0:
        p[a] = 1.0
        return p.astype(np.float32)
    p /= p.sum()
    p *= (1.0 - w)
    p[a] += w
    return (p / p.sum()).astype(np.float32)


def explore_rate(total_steps=0) -> float:
    """課程探索率：P1(<=2000步)0.15、P2 0.10、P3(>=10000)0.05。"""
    t = _strict_float(total_steps)
    if t is None: t = 0.0
    if t != t or abs(t) == float("inf") or t < 0:
        t = 0.0  # 線E14：與課程階段一致，壞步數回 P1
    return 0.15 if t <= 2000 else 0.05 if t >= 10000 else 0.10

def training_health(metrics, value_ev=None, sandbox_mode=None) -> dict:
    """健康門檻檢查（純函式）：回 {ok, alerts}。None 不判定。
    線KY255 門檻依基線校準（synthetic 14套364局實測：
    啟發式 費用利用0.59/空過0.051/平均6.0回合、隨機
    0.64/0.015/7.5；原門檻0.75/0.05/12連啟發式都過不了
    費用利用、空過貼線，屬不可能門檻恆警戒）。校準後
    一般：費用<0.50、空過>0.10、平均>14；主流專用控制
    牌組長局低PP利用，費用<0.45、空過>0.12、平均>16。
    Nai模型實測約0.23至0.39/0.31至0.39/17.9至20.9校準後仍
    警戒（真拖延，非誤報）。滿PP空過率>0.03另警戒
    （啟發式基線0.012，真閒置指標）。"""
    # 線B25：metrics 非 dict 原 .get 崩潰（監控路徑反噬
    # 訓練）；明示警戒不假裝健康。
    if metrics is not None and not isinstance(metrics, dict):
        return {"ok": False,
                "alerts": [f"metrics 非 dict（{type(metrics).__name__}）"]}
    m = metrics or {}
    alerts = []
    def _chk(key, lo=None, hi=None, label=""):
        v = m.get(key)
        if v is None: return
        # 線F26：bool 指標原捏造健康（entropy=True=1.0 放行）
        # 線D36：字串數字同理原解析捏造健康
        _fv = _strict_float(v)
        if _fv is None:
            alerts.append(f"{label} 非數值（{type(v).__name__}）")
            return
        v = _fv
        # 線B20：NaN 比較恆 False，原健康檢查全放行（entropy/
        # ESS NaN 亦 ok=True）；非有限值本身即警戒。
        if not math.isfinite(v):
            alerts.append(f"{label} 非有限值（{v}）"); return
        if lo is not None and v < lo: alerts.append(f"{label}={v} 低於警戒{lo}")
        if hi is not None and v > hi: alerts.append(f"{label}={v} 高於警戒{hi}")
    _chk("entropy", 0.20, 1.60, "entropy")
    # 線D36：比率/ESS 值域 [0,1]，原 pp=5/pass=-1/ESS=9
    # 等不可能值全放行假健康（容差 1e-4 吸收四捨五入）
    _meta = str(sandbox_mode or "") == "meta_only"
    _chk("pp_utilization", 0.45 if _meta else 0.50, 1.0001,
         "費用利用率")
    _chk("pass_with_play_rate", -0.0001,
         0.12 if _meta else 0.10, "有牌空過率")
    _chk("full_pp_pass_rate", -0.0001, 0.03, "滿PP空過率")
    _chk("avg_end_turn", 5.0, 16.0 if _meta else 14.0,
         "平均結束回合")
    _chk("awr_ess", 0.10, 1.0001, "AWR-ESS")
    if m.get("param_delta") is not None:
        try:
            _pd = _strict_float(m["param_delta"])
            if _pd is None:
                raise ValueError("non-numeric")
            if not math.isfinite(_pd):
                alerts.append("param_delta 非有限值")
            elif _pd <= 0:
                alerts.append("param_delta=0 參數未變化")
        except (TypeError, ValueError):
            alerts.append("param_delta 非數值")
    if m.get("fingerprint_before") and \
            m.get("fingerprint_before") == m.get("fingerprint_after"):
        alerts.append("權重指紋未變化")
    if value_ev is not None:
        try:
            _ev = _strict_float(value_ev)
            if _ev is None:
                raise ValueError("non-numeric")
            if not math.isfinite(_ev):
                alerts.append("value EV 非有限值")
            elif _ev > 1.0001:
                # 線D36：EV 理論上限 1，>1 為量測損壞
                alerts.append(f"value EV={_ev:.3f} 高於上限1")
            elif _ev < 0.20:
                alerts.append(f"value EV={_ev:.3f} 低於警戒0.2")
        except (TypeError, ValueError):
            alerts.append("value EV 非數值")
    return {"ok": not alerts, "alerts": alerts}

def weighted_sample_indices(weights, k, rng=None) -> list:
    """PFSP 加權不放回抽樣索引（Efraimidis-Spirakis key=u^(1/w)）。"""
    def _w(x):
        # 線F26：bool 權重原當 1 參與 PFSP 抽樣
        _fv = _strict_float(x)
        v = _fv if _fv is not None else 0.0
        return max(1e-9, v) if v == v and abs(v) != float("inf") else 1e-9
    # 線F26：字串/dict/非 iterable weights 原逐字抽樣或崩潰
    if weights is None or isinstance(weights, (str, bytes, dict)):
        return []
    try:
        w = [_w(x) for x in weights]
    except TypeError:
        return []
    _kf = _strict_float(k)
    k = int(_kf) if _kf is not None and math.isfinite(_kf) else 0
    k = max(0, min(k, len(w)))
    if k == 0: return []
    # 線B26：rng 無 random 方法（誤傳物件）原崩潰整批抽樣
    r = rng if callable(getattr(rng, "random", None)) else random
    def _u():
        # 線F26：rng 回傳非數值原崩潰、NaN/負值使 key 排序
        # 任意化；壞值夾至 [0,1]（0=key0 不優先）。
        try:
            _raw_u = r.random()
            u = _strict_float(_raw_u)
            if u is None:
                return 0.0
        except Exception:
            return 0.0
        if not math.isfinite(u):
            return 0.0
        return max(0.0, min(1.0, u))
    keys = [(_u() ** (1.0 / wi), i) for i, wi in enumerate(w)]
    keys.sort(reverse=True)
    return sorted(i for _key, i in keys[:k])
# 每輪最多抽樣存入的樣本數（2100 局/輪全存會瞬間洗掉
# buffer 且寫檔過大；抽樣保留跨輪多樣性）。線KD255
# Nai 核准 4096->8192：planned steps 8192/128=64，
# 恰打滿 SANDBOX_MAX_TRAIN_STEPS 封頂，replay ratio
# 維持 1.0；再往上步數封頂、樣本白存。
DEFAULT_SAMPLES_PER_ROUND = 8192
MAX_MODEL_BATCH_SIZE = 128
DEFAULT_MODEL_BATCH_SIZE = 128  # Step249: 64->128 吃滿 GPU
END_TURN_ACTION = 158
MAX_MODEL_GAME_STEPS = 1000  # 線KI255：回合上限60同步

_STATE_SHAPES = ((47,), (9, 24), (5, 24), (5, 24))  # Step340


def parse_policy_mode(value, default=DEFAULT_POLICY_MODE) -> str:
    """解析沙盒策略模式；未知值明示錯誤不默默猜。"""
    if value is None:
        return default
    mode = str(value).strip().lower()
    if mode in POLICY_MODES:
        return mode
    raise ValueError(
        f"沙盒策略模式須為 {'/'.join(POLICY_MODES)}，收到 {value!r}")


def model_batch_size_for_workers(workers_effective,
                                 batch_size=None) -> int:
    """workers 選擇 -> 模型批次併發局數。

    明確 batch_size 優先（夾 1..128）；否則依同時打牌
    worker 映射：1->8、2->16、4->32、8->64、自動(-1
    解析後通常 8)->64。模型推論成本主要在 batch forward，
    併發局數放大才吃得到 GPU 批次效益。
    """
    if batch_size is not None:
        _bs = _strict_float(batch_size)
        if _bs is not None and math.isfinite(_bs):
            return max(1, min(MAX_MODEL_BATCH_SIZE, int(_bs)))
        # 線C15：壞 batch_size（設定檔字串/NaN/Inf）原
        # int() 崩潰，改落回 workers 映射不中斷訓練。
    _wf = _strict_float(workers_effective)
    workers = int(_wf) if _wf is not None \
        and math.isfinite(_wf) else 8
    return max(8, min(DEFAULT_MODEL_BATCH_SIZE, workers * 8))


def weights_path_for(base_dir=None, weights_path=None) -> str:
    if weights_path:
        return str(weights_path)
    if base_dir:
        return os.path.join(str(base_dir),
                            _data_rel("sv_eval_model_v2.pt"))
    try:
        from config import MODEL_WEIGHTS_PATH
        return MODEL_WEIGHTS_PATH
    except Exception:
        return os.path.join(_CONFIG_BASE_DIR,
                            _data_rel("sv_eval_model_v2.pt"))


def weights_fingerprint(path=None, base_dir=None):
    """權重檔指紋（sha256 前 16 碼）；缺檔回 None。"""
    target = weights_path_for(base_dir=base_dir, weights_path=path)
    try:
        digest = hashlib.sha256()
        with open(target, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]
    except OSError:
        return None


def load_shared_evaluator(db, base_dir=None, weights_path=None,
                          evaluator=None) -> dict:
    """載入共用模型 evaluator；失敗明示 fallback 原因。

    回傳 dict：{ok, evaluator, device, weights_loaded,
    weights_path, fingerprint, fallback_reason}。
    evaluator 注入（測試）視為已載入模型，不查權重檔。
    無權重/無真實 torch/載入失敗一律 ok=False，由呼叫端
    降級貪婪策略並 log，不用隨機模型打沙盒。
    """
    path = weights_path_for(base_dir=base_dir,
                            weights_path=weights_path)
    info = {"ok": False, "evaluator": None, "device": None,
            "weights_loaded": False, "weights_path": path,
            "fingerprint": weights_fingerprint(path),
            "fallback_reason": None}
    if evaluator is not None:
        info.update({"ok": True, "evaluator": evaluator,
                     "device": "injected",
                     "weights_loaded": True,
                     "fingerprint": info["fingerprint"]
                     or "injected"})
        return info
    if not os.path.exists(path):
        info["fallback_reason"] = (
            "尚無模型權重（data/sv_eval_model_v2.pt），"
            "請先跑 setup_all/針對性訓練")
        return info
    try:
        from parallel_training import torch_parallel_ready
        ready, reason = torch_parallel_ready()
    except Exception as e:
        ready, reason = False, str(e)
    if not ready:
        info["fallback_reason"] = f"無真實 torch（{reason}）"
        return info
    try:
        import torch
        from module_4_brain import (SVAlphaNetV2, _load_weights,
                                    _set_model_mode,
                                    make_torch_evaluator)
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        model = SVAlphaNetV2().to(device)
        loaded = _load_weights(model, path, device)
        if not loaded:
            info["fallback_reason"] = (
                "模型權重載入失敗（格式/維度不符），"
                "請重跑 setup_all 從零訓練")
            return info
        _set_model_mode(model, False)
        info.update({"ok": True,
                     "evaluator": make_torch_evaluator(model, device),
                     "device": str(device),
                     "weights_loaded": True,
                     "model": model})
        return info
    except Exception as e:
        info["fallback_reason"] = f"模型載入失敗（{e}）"
        return info


def _coerce_action_inputs(logits, legal_mask):
    """線D36：logits/mask 形狀型別守衛。原短於 246 或
    長度不符在 mask[158]/boolean index 崩潰整局蒐集、
    字串 logits/mask 解析捏造或 UFuncTypeError、2D 攤平
    錯位。須為等長數值向量（mask 可 bool）且涵蓋結束
    回合索引、不超過 ACTION_SIZE（舊 160 維呼叫端相容；
    兩者長度不一時缺槽 logits 填極低分、mask 填非法，
    舊模型缺策動/融合槽不誤選、也不全退結束回合），
    壞輸入回 None 由呼叫端決定明示報錯或退結束回合。"""
    def _vec(value, allow_bool):
        if value is None or isinstance(value, (str, bytes, dict)):
            return None
        try:
            arr = np.asarray(value)
        except Exception:
            return None
        if arr.dtype.kind not in ("iuf" + ("b" if allow_bool
                                           else "")):
            return None
        if arr.ndim == 2 and 1 in arr.shape:
            arr = arr.reshape(-1)
        if arr.ndim != 1 or not (0 < arr.shape[0]
                                 <= _ACTION_SIZE):
            return None
        return arr.astype(np.float64)
    scores = _vec(logits, allow_bool=False)
    mask = _vec(legal_mask, allow_bool=True)
    if scores is None or mask is None:
        return None
    n = max(scores.shape[0], mask.shape[0])
    if n <= END_TURN_ACTION:
        return None
    if scores.shape[0] < n:
        scores = np.concatenate(
            [scores, np.full(n - scores.shape[0], -1e9)])
    if mask.shape[0] < n:
        mask = np.concatenate(
            [mask, np.zeros(n - mask.shape[0])])
    return scores, mask


def masked_policy_distribution(logits, legal_mask,
                               temperature=1.0) -> np.ndarray:
    """logits 遮罩合法動作後 softmax（pi 訓練目標分布）。"""
    _coerced = _coerce_action_inputs(logits, legal_mask)
    if _coerced is None:
        raise ValueError(
            "logits 與 legal mask 須為等長數值向量"
            f"（{END_TURN_ACTION + 1}..{_ACTION_SIZE}，"
            "契約 ACTION_SIZE）")
    scores, mask = _coerced
    scores = np.where(np.isfinite(scores), scores, 0.0)
    legal = mask > 0
    if not legal.any():
        pi = np.zeros_like(scores)
        if pi.shape[0] > END_TURN_ACTION:
            pi[END_TURN_ACTION] = 1.0
        return pi.astype(np.float32)
    # 模型A2：temperature=0 為貪婪極限（原 `or 1.0`
    # 誤變回 T=1）；None/NaN 退回 1，負值夾至貪婪。
    try:
        # 線D36：bool/字串 temperature 原解析捏造
        _t = (1.0 if isinstance(temperature, bool)
              or isinstance(temperature, (str, bytes))
              else float(temperature))
    except (TypeError, ValueError):
        _t = 1.0
    if not np.isfinite(_t):
        _t = 1.0
    temp = max(1e-6, _t)
    scores = scores / temp
    scores[~legal] = -1e18
    scores -= scores[legal].max()
    exp = np.exp(scores)
    exp[~legal] = 0.0
    total = exp.sum()
    if total <= 0 or not np.isfinite(total):
        pi = legal.astype(np.float64)
        pi /= pi.sum()
        return pi.astype(np.float32)
    return (exp / total).astype(np.float32)


def _sanitize_guard(guard) -> float:
    # 線F29：guard 字串/None 原崩潰整局蒐集、bool 原
    # 捏造全開/全關。壞值回全額 guard（防空過最保守，
    # 同 guard_strength 壞步數回 1）。
    if isinstance(guard, bool) or isinstance(
            guard, (str, bytes)):
        return 1.0
    try:
        g = float(guard)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(g):
        return 1.0
    return max(0.0, min(1.0, g))


def _hand_type_names(hand):
    """手牌型別名清單（卡 dict 或型別值皆可）；壞輸入回 None。"""
    if hand is None or isinstance(hand, (str, bytes, dict)):
        return None
    try:
        items = list(hand)[:9]
    except Exception:
        return None
    out = []
    for c in items:
        if isinstance(c, dict):
            out.append(_card_type_name(c))
        elif isinstance(c, bool):
            out.append("unknown")
        elif isinstance(c, (int, float)):
            out.append({1: "follower", 2: "amulet", 3: "amulet",
                        4: "spell"}.get(int(c), "unknown"))
        else:
            out.append(_card_type_name({"type": c}))
    return out


def meaningful_actions(legal_mask, hand_types=None):
    """出牌/攻擊/策動合法動作（進化可選不算）。
    線LN255：融合（165-245）不再算 meaningful——融合
    免費消耗手牌資源，原 guard 因融合存在遮罩結束回合，
    逼模型回合1連融手牌（Nai 截圖痴迷才女融3張只剩
    自己）；僅融合可動時應可結束回合保留資源。策動
    （160-164）維持 meaningful。
    留牌合法化（Nai 核准）：傳入 hand_types 時法術出牌
    不算 meaningful——payoff 法術留待增幅/門檻是合法
    忍住，guard 不再逼提前丟；從者/護符舖場、攻擊、
    策動維持。hand_types=None（純 mask 呼叫、型別未知）
    維持舊語意出牌全算，不捏造型別。"""
    _idx = _legal_action_indices(legal_mask)
    _types = _hand_type_names(hand_types)
    def _keep(a):
        if 127 <= a <= 156 or 160 <= a <= 164:
            return True
        if a >= 117:
            return False
        if _types is None:
            return True
        slot = int(a) // 13
        return (slot < len(_types)
                and _types[slot] in ("follower", "amulet"))
    return [int(a) for a in _idx if _keep(int(a))]


def _legal_action_indices(legal_mask):
    """合法動作索引（meaningful/search 門共用 mask 守衛）。

    線F29：mask None/字串原比較崩潰；壞 mask 回空清單。
    線D36：字串數字元素原解析捏造、2D 攤平錯位、
    超過 ACTION_SIZE 的索引原冒充融合動作。
    線LS255：向量化取合法索引（原逐格 numpy 純量索引
    246 次/呼叫，沙盒每決策呼叫多次）；篩選範圍與
    回傳語意不變，NaN>0 為 False 同原版。"""
    if legal_mask is None or isinstance(
            legal_mask, (str, bytes, dict)):
        return []
    try:
        _raw = np.asarray(legal_mask)
    except Exception:
        return []
    if _raw.dtype.kind not in "biuf":
        return []
    if _raw.ndim == 2 and 1 in _raw.shape:
        _raw = _raw.reshape(-1)
    if _raw.ndim != 1:
        return []
    return [int(a) for a in
            np.flatnonzero(_raw[:_ACTION_SIZE] > 0)]


def search_gate_actions(legal_mask, hand_types=None, v2=None):
    """搜尋蒸餾資格門專用動作清單（翻盤能力第一刀）。

    v2=False（預設，SV_MEANINGFUL_V2 未開）逐字等於
    meaningful_actions。v2=True 額外計入法術出牌
    （<117 且 hand_types 明示 spell；型別未知不捏造，
    hand_types=None 時出牌本已全算）、進化/超進化
    （117-126）、融合（165-245）；+PP（157）、結束
    （158）、保留（159）仍不算。此函數只供搜尋資格門
    與翻盤儀器，絕不供 guard/閒置/教師/pass 使用——
    那些共用定義維持 meaningful_actions 不變，否則
    單變量混淆（留牌/保留融合資源的合法性不變）。
    計數口徑與 v1 相同（逐合法動作計，含目標/素材
    組合），資格門仍為 len>=3。"""
    _v2 = (SEARCH_MEANINGFUL_V2 > 0 if v2 is None
           else bool(v2))
    _base = meaningful_actions(legal_mask, hand_types)
    if not _v2:
        return _base
    _types = _hand_type_names(hand_types)
    _have = set(_base)
    _extra = []
    for a in _legal_action_indices(legal_mask):
        if a in _have:
            continue
        if 117 <= a <= 126 or 165 <= a <= 245:
            _extra.append(a)
        elif a < 117 and _types is not None:
            slot = a // 13
            if slot < len(_types) and _types[slot] == "spell":
                _extra.append(a)
    return sorted(_base + _extra)


def value_stratum(value):
    """翻盤儀器 V 分層：lo=V<-0.5、mid=-0.5~0、hi=V>0。

    V 為批次推論現成 values（actor 視角，outcome-only
    target 同口徑），零額外 forward。壞值（bool/字串/
    非有限）回 None 不計入任何層，不捏造分層。"""
    v = _strict_float(value)
    if v is None or not math.isfinite(v):
        return None
    if v < -0.5:
        return "lo"
    if v <= 0.0:
        return "mid"
    return "hi"


def record_comeback_decision(metrics, value, gate_v1_count,
                             gate_v2_count, guard_masked,
                             weak=None, turn=None):
    """翻盤儀器逐決策計數（metrics-only，純計數）。

    母體由呼叫端限定（訓練決策、turn>=搜尋門檻、非
    斬殺線）；本函數只依 V 分層累計決策數、v1/v2 門
    通過（>=3，兩口徑兩臂都記，A 臂即可預估 B 臂
    queries 變化）、guard 遮 end 數。回分層名或 None
    （V 壞值不計）。不抽 RNG、不改任何訓練語意。"""
    stratum = value_stratum(value)
    if stratum is None or not isinstance(metrics, dict):
        return None
    def _inc(key):
        metrics[key] = int(metrics.get(key) or 0) + 1
    _inc(f"cb_decisions_{stratum}")
    # Step359 巡查修：弱/強維（查詢率 3 倍，queries 預估
    # 須率加權）、回合桶（粗比標準化）、V 校準護欄
    # （均值＋邊界帶佔比，lo 分層跨臂不可比的旁證）。
    _cls = ("weak" if weak else "strong") \
        if weak is not None else None
    if _cls:
        _inc(f"cb_decisions_{stratum}_{_cls}")
    try:
        _t = int(turn)
    except (TypeError, ValueError):
        _t = None
    _bucket = (None if _t is None else
               "t35" if _t <= 5 else
               "t68" if _t <= 8 else "t9p")
    if _bucket:
        _inc(f"cb_decisions_{stratum}_{_bucket}")
    _v = _strict_float(value)
    if _v is not None and math.isfinite(_v):
        metrics["cb_value_sum"] = float(
            metrics.get("cb_value_sum") or 0.0) + _v
        _inc("cb_value_n")
        if -0.6 <= _v <= -0.4:
            _inc("cb_value_boundary_n")
    _pass = {}
    for _tag, _count in (("v1", gate_v1_count),
                         ("v2", gate_v2_count)):
        try:
            _passed = int(_count) >= 3
        except (TypeError, ValueError):
            _passed = False
        _pass[_tag] = _passed
        if _passed:
            _inc(f"cb_gate_{_tag}_pass_{stratum}")
            if _cls:
                _inc(f"cb_gate_{_tag}_pass_{stratum}_{_cls}")
            if _bucket:
                _inc(f"cb_gate_{_tag}_pass_{stratum}_{_bucket}")
    if _pass.get("v2") and not _pass.get("v1"):
        _inc(f"cb_gate_v2only_{stratum}")
        if _cls:
            _inc(f"cb_gate_v2only_{stratum}_{_cls}")
    if guard_masked:
        _k = f"cb_guard_masked_{stratum}"
        metrics[_k] = int(metrics.get(_k) or 0) + 1
    return stratum


def record_comeback_search(metrics, value, applied,
                           root_distinct=None, query=True):
    """翻盤儀器搜尋標籤分層計數（metrics-only）。

    queries 依 V 分層（query=True 時計，查詢當下呼叫）；
    applied（標籤真套用）另計並累計 root distinct
    （現成 _sinfo，無則不記；套用當下以 query=False
    呼叫不重計查詢），供「搜尋標籤 V<-0.5 佔比」與
    劣勢標籤品質判讀。"""
    stratum = value_stratum(value)
    if stratum is None or not isinstance(metrics, dict):
        return None
    if query:
        _qk = f"cb_search_queries_{stratum}"
        metrics[_qk] = int(metrics.get(_qk) or 0) + 1
    if applied:
        _ak = f"cb_search_applied_{stratum}"
        metrics[_ak] = int(metrics.get(_ak) or 0) + 1
        # Step359：三門檻敏感度（自評 V 分層跨臂不可比，
        # 結論三門檻同向才讀）。
        _vv = _strict_float(value)
        if _vv is not None and math.isfinite(_vv):
            for _thr, _tn in ((-0.4, "m04"), (-0.5, "m05"),
                              (-0.6, "m06")):
                if _vv < _thr:
                    _tk = f"cb_applied_v_lt_{_tn}"
                    metrics[_tk] = int(
                        metrics.get(_tk) or 0) + 1
        _d = _strict_float(root_distinct)
        if _d is not None and math.isfinite(_d):
            _dk = f"cb_search_root_distinct_sum_{stratum}"
            metrics[_dk] = float(metrics.get(_dk) or 0.0) + _d
            _nk = f"cb_search_root_distinct_n_{stratum}"
            metrics[_nk] = int(metrics.get(_nk) or 0) + 1
    return stratum


# 進化盛行率儀器（2026-12-21 Nai 核准停機批次）：
# 劣勢不進化解場根因量測，零語意純計數。母體與翻盤
# 儀器相同（訓練決策/非回放/非歷史/turn>=3/非斬殺，
# 呼叫端限定）；進化合法＝浪費遮罩後 mask[117:127]
# 任一 >0。判讀預登記：lo 門擋率（合法分母）>50% 且
# lo 最終進化率低 hi >10pp（兩層 legal>=200）→ 開
# 窄版資格門豁免臂；門沒擋多少但 taken 低 → 轉老師
# 計價/組成。設計見 proactivity 設計文件。
_EVO_INST_KEYS = (
    "decisions", "legal", "taken_raw", "taken_final",
    "gate_blocked", "search_applied", "masked",
    "masked_after_attack", "teacher_queries",
    "teacher_evo")


def record_evolution_instrument_decision(
        metrics, value, evo_legal, gate_count,
        raw_action, final_action, masked=0,
        masked_after_attack=0):
    """進化儀器逐決策計數（metrics-only）。回分層或 None。"""
    stratum = value_stratum(value)
    if stratum is None or not isinstance(metrics, dict):
        return None
    def _inc(key, amt=1):
        metrics[key] = int(metrics.get(key) or 0) + int(amt)
    _inc(f"evo_inst_decisions_{stratum}")
    try:
        _inc(f"evo_inst_masked_{stratum}", max(0, int(masked)))
        _inc(f"evo_inst_masked_after_attack_{stratum}",
             max(0, int(masked_after_attack)))
    except (TypeError, ValueError):
        pass
    if evo_legal:
        _inc(f"evo_inst_legal_{stratum}")
        try:
            if int(gate_count) < 3:
                _inc(f"evo_inst_gate_blocked_{stratum}")
        except (TypeError, ValueError):
            pass
        for _tag, _act in (("raw", raw_action),
                           ("final", final_action)):
            try:
                if 117 <= int(_act) <= 126:
                    _inc(f"evo_inst_taken_{_tag}_{stratum}")
            except (TypeError, ValueError):
                pass
    return stratum


def record_evolution_instrument_search(
        metrics, value, spi_evo_mass, pi_evo_mass):
    """搜尋套用時進化質量差計數（合法局面才呼叫）。"""
    stratum = value_stratum(value)
    if stratum is None or not isinstance(metrics, dict):
        return None
    _k = f"evo_inst_search_applied_{stratum}"
    metrics[_k] = int(metrics.get(_k) or 0) + 1
    _spi = _strict_float(spi_evo_mass)
    _pi = _strict_float(pi_evo_mass)
    if _spi is not None and _pi is not None \
            and math.isfinite(_spi) and math.isfinite(_pi):
        _dk = f"evo_inst_spi_diff_sum_{stratum}"
        metrics[_dk] = float(metrics.get(_dk) or 0.0) \
            + (_spi - _pi)
    return stratum


def record_evolution_instrument_teacher(
        metrics, value, teacher_action):
    """老師查詢計數：原選招（打臉覆寫前）是否進化。"""
    stratum = value_stratum(value)
    if stratum is None or not isinstance(metrics, dict):
        return None
    _k = f"evo_inst_teacher_queries_{stratum}"
    metrics[_k] = int(metrics.get(_k) or 0) + 1
    try:
        if 117 <= int(teacher_action) <= 126:
            _ek = f"evo_inst_teacher_evo_{stratum}"
            metrics[_ek] = int(metrics.get(_ek) or 0) + 1
    except (TypeError, ValueError):
        pass
    return stratum


def aggregate_evolution_instrument(metrics):
    """進化儀器彙總：原始計數＋率（無母體回 None）。"""
    out = {}
    for _s in ("lo", "mid", "hi"):
        for _k in _EVO_INST_KEYS:
            out[f"evo_inst_{_k}_{_s}"] = int(
                metrics.get(f"evo_inst_{_k}_{_s}") or 0)
        _dec = out[f"evo_inst_decisions_{_s}"]
        _legal = out[f"evo_inst_legal_{_s}"]
        _masked = out[f"evo_inst_masked_{_s}"]
        _tq = out[f"evo_inst_teacher_queries_{_s}"]
        _applied = out[f"evo_inst_search_applied_{_s}"]
        def _rate(num, den):
            return round(num / den, 4) if den else None
        out[f"evo_inst_legal_rate_{_s}"] = _rate(_legal, _dec)
        out[f"evo_inst_taken_raw_rate_{_s}"] = _rate(
            out[f"evo_inst_taken_raw_{_s}"], _legal)
        out[f"evo_inst_taken_final_rate_{_s}"] = _rate(
            out[f"evo_inst_taken_final_{_s}"], _legal)
        out[f"evo_inst_gate_blocked_rate_{_s}"] = _rate(
            out[f"evo_inst_gate_blocked_{_s}"], _legal)
        out[f"evo_inst_masked_after_attack_rate_{_s}"] = \
            _rate(out[f"evo_inst_masked_after_attack_{_s}"],
                  _masked)
        out[f"evo_inst_teacher_evo_rate_{_s}"] = _rate(
            out[f"evo_inst_teacher_evo_{_s}"], _tq)
        out[f"evo_inst_spi_diff_avg_{_s}"] = (
            round(float(metrics.get(
                f"evo_inst_spi_diff_sum_{_s}") or 0.0)
                / _applied, 4) if _applied else None)
    return out



# 進化品質儀器（2026-12-21 Nai 核准停機批次）：盛行率
# 已判不開 V-lo 豁免（劣層進化率反高於優層），改查
# 時機/對象/貿易完成。逐回合 opportunity 分母（同回合
# 重複 legal 不重複計，避免假差），遮罩前/後 legal 分
# 開報＋fully_masked，零語意 metrics-only。預登記：
# lo missed_trade 率高 hi >10pp（非貼線）→ 貿易存在
# 才給搜尋資格窄門；evolved 高但 trade_taken 低 →
# 順序重標/老師計價；不疊進化獎勵。
_EVO_Q_KEYS = (
    "opp", "opp_pre", "fully_masked", "evolved_raw",
    "evolved_final", "trade_available", "trade_taken",
    "face_after_evolve", "evolved_no_attack",
    "missed_trade", "attack_before_evolve",
    "evolve_before_attack")


def evo_trade_available(env, actor, legal_mask):
    """機會當下靜態判定：合法進化後可攻擊擊破敵從者。

    進化 +2/+2、超進化 +3/+3；已攻擊完者進化後不能
    再攻，不算貿易。損壞輸入回 False 不捏造。"""
    try:
        actor = int(actor)
        m = np.asarray(legal_mask, dtype=np.float64).reshape(-1)
        board = list(env.boards[actor])[:5]
        foes = [f for f in list(env.boards[1 - actor])[:5]
                if int(getattr(f, "hp", 0) or 0) > 0]
    except Exception:
        return False
    if not foes:
        return False
    for base, bonus in ((117, 2), (122, 3)):
        for i, f in enumerate(board):
            a = base + i
            if a >= len(m) or m[a] <= 0:
                continue
            try:
                if int(getattr(f, "attacks_used", 0) or 0) >= \
                        int(getattr(f, "attack_count", 1) or 1):
                    continue
                atk = int(getattr(f, "atk", 0) or 0) + bonus
            except Exception:
                continue
            if any(atk >= int(getattr(e, "hp", 0) or 0)
                   for e in foes):
                return True
    return False


def _evo_q_flush(metrics, st, ep_left):
    if not st or not st.get("opp"):
        return
    tag = st["stratum"]
    def _inc(k):
        key = f"evo_q_{k}_{tag}"
        metrics[key] = int(metrics.get(key) or 0) + 1
    _inc("opp")
    if st.get("pre"):
        _inc("opp_pre")
    if st.get("fully_masked"):
        _inc("fully_masked")
    if st.get("evolved_raw"):
        _inc("evolved_raw")
    if st.get("evolved_final"):
        _inc("evolved_final")
        if st.get("trade_taken"):
            _inc("trade_taken")
        elif st.get("face_after"):
            _inc("face_after_evolve")
        else:
            _inc("evolved_no_attack")
    if st.get("trade_available"):
        _inc("trade_available")
        if not st.get("evolved_final") and ep_left:
            _inc("missed_trade")
    if st.get("attack_before_evolve"):
        _inc("attack_before_evolve")
    if st.get("evolve_before_attack"):
        _inc("evolve_before_attack")
    _pm = st.get("pi_evo_mass")
    if _pm is not None:
        _k = f"evo_q_pi_evo_mass_sum_{tag}"
        metrics[_k] = float(metrics.get(_k) or 0.0) + _pm


def record_evo_quality_decision(
        metrics, state, turn, value, pre_legal, post_legal,
        trade_available, pi_evo_mass, raw_action,
        final_action, ep_left=True):
    """逐回合追蹤：state 為該局該方 dict（呼叫端持有）。

    回合切換或結束回合（158）時 flush 上一回合。
    metrics-only，不抽 RNG、不改語意。"""
    if not isinstance(metrics, dict) or not isinstance(state, dict):
        return None
    try:
        turn = int(turn); final_action = int(final_action)
        raw_action = int(raw_action)
    except (TypeError, ValueError):
        return None
    st = state.get("cur")
    if st is not None and st.get("turn") != turn:
        _evo_q_flush(metrics, st, st.get("ep_left", True))
        state["cur"] = st = None
    if st is None:
        stratum = value_stratum(value)
        if stratum is None:
            return None
        st = {"turn": turn, "stratum": stratum, "opp": False}
        state["cur"] = st
    st["ep_left"] = bool(ep_left)
    if (pre_legal or post_legal) and not st["opp"]:
        st["opp"] = True
        st["pre"] = bool(pre_legal)
        st["fully_masked"] = bool(pre_legal and not post_legal)
        st["trade_available"] = bool(trade_available)
        _pm = _strict_float(pi_evo_mass)
        st["pi_evo_mass"] = (_pm if _pm is not None
                             and math.isfinite(_pm) else None)
    if 117 <= raw_action <= 126:
        st["evolved_raw"] = True
    if 117 <= final_action <= 126:
        if st.get("attacked"):
            st["attack_before_evolve"] = True
        st["evolved_final"] = True
        st["evolved_idx"] = (final_action - 117
                             if final_action < 122
                             else final_action - 122)
    elif 127 <= final_action <= 156:
        idx, tgt = (final_action - 127) // 6, \
            (final_action - 127) % 6
        if st.get("evolved_final") and \
                idx == st.get("evolved_idx"):
            st["evolve_before_attack"] = True
            if tgt <= 4:
                st["trade_taken"] = True
            else:
                st["face_after"] = True
        st["attacked"] = True
    if final_action == END_TURN_ACTION:
        _evo_q_flush(metrics, st, ep_left)
        state["cur"] = None
    return st["stratum"]


def aggregate_evo_quality(metrics):
    """進化品質彙總：計數＋率（分母 opportunity）。"""
    out = {}
    for _s in ("lo", "mid", "hi"):
        for _k in _EVO_Q_KEYS:
            out[f"evo_q_{_k}_{_s}"] = int(
                metrics.get(f"evo_q_{_k}_{_s}") or 0)
        _opp = out[f"evo_q_opp_{_s}"]
        def _rate(num, den):
            return round(num / den, 4) if den else None
        for _k in ("fully_masked", "evolved_raw",
                   "evolved_final", "trade_available",
                   "missed_trade", "attack_before_evolve",
                   "evolve_before_attack"):
            out[f"evo_q_{_k}_rate_{_s}"] = _rate(
                out[f"evo_q_{_k}_{_s}"], _opp)
        _ev = out[f"evo_q_evolved_final_{_s}"]
        for _k in ("trade_taken", "face_after_evolve",
                   "evolved_no_attack"):
            out[f"evo_q_{_k}_rate_{_s}"] = _rate(
                out[f"evo_q_{_k}_{_s}"], _ev)
        out[f"evo_q_pi_evo_mass_avg_{_s}"] = (
            round(float(metrics.get(
                f"evo_q_pi_evo_mass_sum_{_s}") or 0.0)
                / _opp, 4) if _opp else None)
    # cap 尾巴分桶（19:23 登記）：決策回合分佈
    for _k in ("cap_decisions", "cap_ge26", "cap_ge45",
               "cap_ge58"):
        out[_k] = int(metrics.get(_k) or 0)
    _cd = out["cap_decisions"]
    for _k in ("cap_ge26", "cap_ge45", "cap_ge58"):
        out[f"{_k}_rate"] = (round(out[_k] / _cd, 4)
                             if _cd else None)
    return out


# 輸入別名探針（2026-12-21 Nai 核准照傾向：先量測
# 證明瓶頸在輸入，成立才停機打包加格）。零契約改動
# metrics-only：不改 246/47/24+ID19、不擴參數、不抽
# RNG（null 用決策序號雜湊）。量盛行率 x Q 分歧：
# Q 分歧以 V 對最終 outcome 的 Brier 超額代理（別名
# 局面模型看不見隱藏狀態，V 應系統性較不準），V
# 分層內比較再以 active 分佈加權，避開局面難度混雜。
# 通道：entered（同名進場組成不在 encode，rally 總量
# 可見）、faith（信仰身分/門檻不在 encode，信仰值
# 純量可見）、emblem（非信仰紋章身分不在 encode，
# 數量可見）、amulet 對照（身分雜湊已編碼 KW255，
# 超額應近零，驗儀器本身）。null：雜湊隨機標籤，
# 超額期望零。預登記判準：累積決策 >=20000（雙臂
# 合併、臂間異質性先查）且任一真別名通道盛行率
# >=5%、分層加權超額 Brier >=0.010、>2 倍 null 超額
# 絕對值、盛行率x超額 >=0.0005，非貼線 -> 打包加格
# B 臂（entered+信仰/紋章身分一次打包）；三真通道
# 超額皆 <0.003 -> 不加格，轉 cross-attention/hid384；
# 中間帶累積樣本再判，不貼線開臂。probe 可解碼不
# 構成否決，否決票只歸本探針。
# v2（2026-12-22 首讀後修儀器）：首讀護符對照超額與
# 真通道同量級、兩臂反號，坐實組成混雜（累積型旗標
# on 組系統性較晚、牌組組成不同），舊三層 V 分層擋
# 不住。v2 改 V 細桶（寬 0.25 八桶）x 回合桶
# （<=5/6-8/9-11/12+）標準化：超額只在有 off 對照
# 的格子內算並以 covered on 分佈重正規化，缺格不
# 再默默算零，coverage=covered/on 明印，coverage
# 低時超額只代表 covered 子母體、不得判閘。另記
# 身分分組 residual（y-p，身分x側別，n>=30 才報
# 最大絕對均值）防正負抵銷；residual 只作歸因、
# 不入判閘。v2 計數用 alias2_ 前綴，舊口徑累積不
# 混入，裝版重啟後 n 自零累積（舊 n 已混雜作廢）。
_ALIAS_CHANNELS = ("entered", "faith", "emblem",
                   "amulet", "any")


def alias_probe_flags(env, actor):
    """當下別名通道旗標 dict；損壞輸入回全 False。"""
    flags = {c: False for c in _ALIAS_CHANNELS}
    try:
        actor = int(actor)
        counts = (getattr(env, "entered_name_counts",
                          [{}, {}])[actor] or {})
        vals = [int(v or 0) for v in counts.values()]
        flags["entered"] = bool(
            vals and (max(vals) >= 2 or len(vals) >= 5))
        emblems = getattr(env, "emblems", [[], []])
        for side in (0, 1):
            for e in list(emblems[side] or []):
                if isinstance(e, dict) and e.get("is_faith"):
                    flags["faith"] = True
                elif isinstance(e, dict):
                    flags["emblem"] = True
        amulets = getattr(env, "amulet_entities", [[], []])
        flags["amulet"] = bool(
            list(amulets[0] or []) or list(amulets[1] or []))
    except Exception:
        return {c: False for c in _ALIAS_CHANNELS}
    flags["any"] = bool(flags["entered"] or flags["faith"]
                        or flags["emblem"])
    return flags


def alias_probe_identities(env, actor):
    """各通道在場身分標籤（側別:名稱），供 residual 分組。

    損壞輸入回空 dict；名稱缺失以 id/unknown 代，不捏造。
    """
    out = {c: () for c in _ALIAS_CHANNELS}
    try:
        actor = int(actor)
        counts = (getattr(env, "entered_name_counts",
                          [{}, {}])[actor] or {})
        names = sorted(str(k) for k, v in counts.items()
                       if int(v or 0) >= 2)
        if not names and len(counts) >= 5:
            names = ["distinct>=5"]
        out["entered"] = tuple(names)
        faith, emblem = [], []
        emblems = getattr(env, "emblems", [[], []])
        for side in (0, 1):
            rel = "own" if side == actor else "opp"
            for e in list(emblems[side] or []):
                if not isinstance(e, dict):
                    continue
                label = str(e.get("name")
                            or e.get("faith_source_id")
                            or "unknown")
                (faith if e.get("is_faith")
                 else emblem).append(f"{rel}:{label}")
        out["faith"] = tuple(sorted(set(faith)))
        out["emblem"] = tuple(sorted(set(emblem)))
        amulet = []
        amulets = getattr(env, "amulet_entities", [[], []])
        for side in (0, 1):
            rel = "own" if side == actor else "opp"
            for e in list(amulets[side] or []):
                card = e.get("card") if isinstance(
                    e, dict) else None
                label = "unknown"
                if isinstance(card, dict):
                    label = str(card.get("name")
                                or card.get("card_id")
                                or card.get("id")
                                or "unknown")
                amulet.append(f"{rel}:{label}")
        out["amulet"] = tuple(sorted(set(amulet)))
    except Exception:
        return {c: () for c in _ALIAS_CHANNELS}
    out["any"] = tuple(
        f"{c}:{label}" for c in ("entered", "faith", "emblem")
        for label in out[c])
    return out


def _alias_cell(value, turn):
    """標準化格子 (V 細桶 0-7, 回合桶)；回合未知回 na。"""
    vbin = max(0, min(7, int((value + 1.0) / 0.25)))
    try:
        t = int(turn)
    except (TypeError, ValueError):
        return vbin, "na"
    if t <= 5:
        return vbin, "t0"
    if t <= 8:
        return vbin, "t1"
    if t <= 11:
        return vbin, "t2"
    return vbin, "t3"


def record_alias_probe_decision(pending, env, actor, value):
    """逐決策暫存 (actor, V, 旗標)；局末 flush 對 outcome。

    pending 為該局 list（呼叫端持有）。母體與進化儀器
    相同（訓練決策/非回放/非歷史/turn>=3/非斬殺，
    呼叫端把關）。metrics-only。"""
    if not isinstance(pending, list):
        return None
    v = _strict_float(value)
    if v is None or not math.isfinite(v):
        return None
    try:
        actor = int(actor)
    except (TypeError, ValueError):
        return None
    flags = alias_probe_flags(env, actor)
    identities = alias_probe_identities(env, actor)
    pending.append((actor, max(-1.0, min(1.0, v)),
                    tuple(flags[c]
                          for c in _ALIAS_CHANNELS),
                    getattr(env, "turn", None),
                    tuple(identities[c]
                          for c in _ALIAS_CHANNELS)))
    return flags


def _alias_null_active(seq, channel_idx):
    """決策序號雜湊隨機標籤（不抽 RNG，期望超額零）。"""
    h = hashlib.md5(
        f"alias-null:{seq}:{channel_idx}".encode()).digest()
    return (h[0] & 1) == 0


def flush_alias_probe(metrics, pending, winner):
    """局末把暫存決策對最終 outcome 入帳 v2 分桶。

    winner 0/1 勝方、-1 和局（y=0.5）；截斷局整局不
    入帳。舊三元 pending（無回合/身分）回合桶 na、
    無身分 residual，仍可入帳不捏造。"""
    if not isinstance(metrics, dict) \
            or not isinstance(pending, list) or not pending:
        return 0
    try:
        winner = int(winner)
    except (TypeError, ValueError):
        return 0
    if winner not in (0, 1, -1):
        return 0
    seq0 = int(metrics.get("alias2_seq") or 0)
    n = 0
    for i, rec in enumerate(pending):
        try:
            actor, v = int(rec[0]), float(rec[1])
            flags = rec[2]
            turn = rec[3] if len(rec) > 3 else None
            identities = rec[4] if len(rec) > 4 else ()
        except Exception:
            continue
        if value_stratum(v) is None:
            continue
        y = 0.5 if winner == -1 else float(winner == actor)
        p = (max(-1.0, min(1.0, v)) + 1.0) / 2.0
        brier = (p - y) ** 2
        vbin, tbucket = _alias_cell(v, turn)
        metrics["alias2_total_n"] = int(
            metrics.get("alias2_total_n") or 0) + 1
        n += 1
        for ci, ch in enumerate(_ALIAS_CHANNELS):
            for kind, active in (
                    ("", bool(flags[ci])),
                    ("_null",
                     _alias_null_active(seq0 + i, ci))):
                side = "on" if active else "off"
                nk = (f"alias2_{ch}{kind}_{side}_n_"
                      f"{vbin}_{tbucket}")
                bk = (f"alias2_{ch}{kind}_{side}_brier_"
                      f"{vbin}_{tbucket}")
                metrics[nk] = int(metrics.get(nk) or 0) + 1
                metrics[bk] = float(
                    metrics.get(bk) or 0.0) + brier
            if flags[ci] and ci < len(identities):
                for label in identities[ci]:
                    h = hashlib.md5(
                        f"{ch}:{label}".encode()
                    ).hexdigest()[:8]
                    nk = f"alias2_id_{ch}_{h}_n"
                    metrics[nk] = int(
                        metrics.get(nk) or 0) + 1
                    rk = f"alias2_id_{ch}_{h}_resid"
                    metrics[rk] = float(
                        metrics.get(rk) or 0.0) + (y - p)
                    metrics[f"alias2_id_{ch}_{h}_label"] = label
    metrics["alias2_seq"] = seq0 + len(pending)
    return n


def aggregate_alias_probe(metrics):
    """彙總 v2：盛行率、V細桶x回合桶標準化超額、

    coverage、null 超額、身分 residual 最大組（n>=30）。
    超額以 covered on 分佈重正規化；coverage<1 時只
    代表 covered 子母體。分數=盛行率x超額。"""
    if not isinstance(metrics, dict):
        metrics = {}
    out = {"alias_total_n": int(
        metrics.get("alias2_total_n") or 0)}
    total = out["alias_total_n"]
    cells = [(vb, tb) for vb in range(8)
             for tb in ("t0", "t1", "t2", "t3", "na")]
    for ch in _ALIAS_CHANNELS:
        for kind in ("", "_null"):
            on_n = covered = 0
            acc = 0.0
            for vb, tb in cells:
                s_on = int(metrics.get(
                    f"alias2_{ch}{kind}_on_n_{vb}_{tb}")
                    or 0)
                s_off = int(metrics.get(
                    f"alias2_{ch}{kind}_off_n_{vb}_{tb}")
                    or 0)
                on_n += s_on
                if not s_on or not s_off:
                    continue
                covered += s_on
                b_on = float(metrics.get(
                    f"alias2_{ch}{kind}_on_brier_{vb}_{tb}")
                    or 0.0) / s_on
                b_off = float(metrics.get(
                    f"alias2_{ch}{kind}_off_brier_{vb}_{tb}")
                    or 0.0) / s_off
                acc += s_on * (b_on - b_off)
            excess = (round(acc / covered, 5)
                      if covered else None)
            if not kind:
                out[f"alias_{ch}_n"] = on_n
                out[f"alias_{ch}_prevalence"] = (
                    round(on_n / total, 4) if total else None)
                out[f"alias_{ch}_excess_brier"] = excess
                out[f"alias_{ch}_coverage"] = (
                    round(covered / on_n, 4)
                    if on_n else None)
                out[f"alias_{ch}_score"] = (
                    round(on_n / total * excess, 6)
                    if total and excess is not None else None)
                best = None
                prefix = f"alias2_id_{ch}_"
                for k, gn in metrics.items():
                    if not (k.startswith(prefix)
                            and k.endswith("_n")):
                        continue
                    gn = int(gn or 0)
                    if gn < 30:
                        continue
                    mean = float(metrics.get(
                        k[:-2] + "_resid") or 0.0) / gn
                    if best is None or abs(mean) > abs(
                            best[0]):
                        best = (mean, gn, metrics.get(
                            k[:-2] + "_label"))
                out[f"alias_{ch}_id_resid_max"] = (
                    round(best[0], 4) if best else None)
                out[f"alias_{ch}_id_resid_n"] = (
                    best[1] if best else 0)
                out[f"alias_{ch}_id_resid_label"] = (
                    best[2] if best else None)
            else:
                out[f"alias_{ch}_null_excess_brier"] = excess
    return out


ALIAS_PROBE_CUM_REL = _data_rel(
    "alias_probe_cumulative.json")


def alias_probe_cumulative_path(base_dir=None) -> str:
    base = str(base_dir) if base_dir else _CONFIG_BASE_DIR
    return os.path.join(base, ALIAS_PROBE_CUM_REL)


def _clean_alias_probe_metrics(raw) -> dict:
    """驗證累計檔 metrics；壞值拋 ValueError 不捏造。"""
    if not isinstance(raw, dict):
        raise ValueError("metrics 不是 dict")
    out = {}
    for key, value in raw.items():
        if not isinstance(key, str) \
                or not key.startswith("alias2_"):
            raise ValueError(f"未知 key {key!r}")
        if key.endswith("_label"):
            if not isinstance(value, str):
                raise ValueError(f"{key} 不是字串")
            out[key] = value
            continue
        if isinstance(value, bool) \
                or not isinstance(value, Real):
            raise ValueError(f"{key} 不是數字")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{key} 不是有限數字")
        if (key.endswith("_n") or key == "alias2_seq") \
                and number < 0:
            raise ValueError(f"{key} 為負數")
        out[key] = (int(number) if number.is_integer()
                    and (key.endswith("_n")
                         or key == "alias2_seq")
                    else number)
    return out


def _quarantine_alias_probe_file(path, reason, kind="corrupt"):
    stamp = time.strftime("%Y%m%d%H%M%S")
    quarantined = f"{path}.{kind}-{stamp}"
    suffix = 2
    while os.path.exists(quarantined):
        quarantined = f"{path}.{kind}-{stamp}-{suffix}"
        suffix += 1
    try:
        os.replace(path, quarantined)
        return (f"{reason}，已隔離為 "
                f"{os.path.basename(quarantined)}")
    except OSError as e:
        return f"{reason}，且隔離失敗：{e}"


def _clean_alias_probe_meta(raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("meta 不是 dict")
    out = {}
    for key in ("created_at", "updated_at"):
        if raw.get(key) is not None:
            if not isinstance(raw[key], str):
                raise ValueError(f"meta.{key} 不是字串")
            out[key] = raw[key]
    for key in ("first_total_steps", "last_total_steps"):
        if raw.get(key) is not None:
            value = raw[key]
            if isinstance(value, bool) \
                    or not isinstance(value, Real) \
                    or not math.isfinite(float(value)) \
                    or float(value) < 0:
                raise ValueError(f"meta.{key} 不是非負數字")
            out[key] = int(value)
    return out


def _load_alias_probe_cumulative_payload(base_dir=None):
    path = alias_probe_cumulative_path(base_dir)
    if not os.path.exists(path):
        return {}, None, {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            payload = json.load(f)
        if not isinstance(payload, dict) \
                or payload.get("version") != 2:
            raise ValueError("version 不是 2")
        return (_clean_alias_probe_metrics(
                    payload.get("metrics")),
                None,
                _clean_alias_probe_meta(payload.get("meta")))
    except Exception as e:
        note = _quarantine_alias_probe_file(
            path, f"累計檔損壞：{e}")
        return {}, note, {}


def load_alias_probe_cumulative(base_dir=None):
    """讀跨 block 累計；回 (metrics, error)。

    缺檔回 ({}, None)。壞檔改名隔離保留證據、回空累計
    與錯誤說明，不靜默覆寫、也不讓長跑因儀器檔壞掉停下。
    """
    metrics, error, _meta = \
        _load_alias_probe_cumulative_payload(base_dir)
    return metrics, error


def merge_alias_probe_metrics(cumulative, block) -> dict:
    """把單一 block 原始 alias2 計數併入累計（純函式）。

    seq 是 block 啟動時以累計 seq 播種後的終值，取大不
    相加，避免 null 標籤序號重複或倒退；其餘數字相加，
    身分 label 保留最新。判閘用合併後原始 cell 計數重算
    aggregate，不平均各 block 的超額。
    """
    out = _clean_alias_probe_metrics(cumulative or {})
    for key, value in _clean_alias_probe_metrics(
            block or {}).items():
        if key.endswith("_label"):
            out[key] = value
        elif key == "alias2_seq":
            out[key] = max(int(out.get(key) or 0), int(value))
        else:
            out[key] = out.get(key, 0) + value
    return out


def save_alias_probe_cumulative(metrics, base_dir=None,
                                meta=None):
    path = alias_probe_cumulative_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {"version": 2,
                 "meta": _clean_alias_probe_meta(meta),
                 "metrics": _clean_alias_probe_metrics(metrics)},
                f, ensure_ascii=False, allow_nan=False,
                sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def update_alias_probe_cumulative(block, base_dir=None,
                                  total_steps=None):
    """重讀累計檔、併入 block、原子寫回。

    回 (累計 metrics, error, meta)。total_steps 倒退代表
    換段/重置，舊累計隔離封存後自零重開，不混段。寫入
    失敗仍回記憶體合併值供 log 明示，但 error 非空代表
    未持久化，不得當成已累積成功。
    """
    cumulative, error, meta = \
        _load_alias_probe_cumulative_payload(base_dir)
    steps = None
    if isinstance(total_steps, Real) \
            and not isinstance(total_steps, bool) \
            and math.isfinite(float(total_steps)) \
            and float(total_steps) >= 0:
        steps = int(total_steps)
    last_steps = meta.get("last_total_steps")
    if steps is not None and last_steps is not None \
            and steps < last_steps:
        note = _quarantine_alias_probe_file(
            alias_probe_cumulative_path(base_dir),
            f"total_steps 由 {last_steps} 倒退至 {steps}，"
            "判定換段，舊累計封存",
            kind="segment")
        error = f"{error}；{note}" if error else note
        cumulative, meta = {}, {}
    merged = merge_alias_probe_metrics(cumulative, block)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    meta = dict(meta)
    meta.setdefault("created_at", now)
    meta["updated_at"] = now
    if steps is not None:
        meta.setdefault("first_total_steps", steps)
        meta["last_total_steps"] = max(
            int(meta.get("last_total_steps") or 0), steps)
    try:
        save_alias_probe_cumulative(merged, base_dir, meta=meta)
    except Exception as e:
        note = f"累計檔寫入失敗（本 block 未持久化）：{e}"
        error = f"{error}；{note}" if error else note
    return merged, error, meta


def record_faith_pp_decision(metrics, env, actor, action,
                             legal_mask=None):
    """Step360 信仰/PP 浪費儀器逐決策計數（metrics-only）。

    口徑：結束回合時剩 PP>0 且手上有合法出牌動作
    （a<117 合法且有效費用<=剩PP，合法 mask 已含目標
    合法性）計 pp_waste_end 一次、浪費 PP 計剩 PP；
    分母 pp_end_turns 為全部結束回合。莉安托絲打出且
    信仰>=9 計母體，第一指定槽 t=8..12 指向自己護符
    實體計命中（模型直選，不含補位）。不抽 RNG、
    不改訓練語意；壞輸入不計不捏造。"""
    if not isinstance(metrics, dict):
        return
    def _inc(key, amt=1):
        metrics[key] = metrics.get(key, 0) + amt
    try:
        actor = int(actor); action = int(action)
        cur_pp = float(env.cur_pp[actor])
        hand = list(env.hands[actor])[:9]
    except Exception:
        return
    if action == END_TURN_ACTION:
        _inc("pp_end_turns")
        if cur_pp <= 0:
            return
        m = legal_mask
        if m is None:
            try:
                m = env.get_legal_mask()
            except Exception:
                return
        try:
            m = np.asarray(m, dtype=np.float64).reshape(-1)
        except Exception:
            return
        for slot, card in enumerate(hand):
            if not isinstance(card, dict):
                continue
            base = slot * 13
            if not any(base + t < len(m) and m[base + t] > 0
                       for t in range(13)):
                continue
            try:
                cost = env._effective_cost(card)
            except Exception:
                cost = card.get("cost", 99)
            try:
                if float(cost) <= cur_pp:
                    _inc("pp_waste_end")
                    _inc("pp_waste_pp_sum", cur_pp)
                    return
            except (TypeError, ValueError):
                continue
        return
    if 0 <= action < 117:
        slot, t = action // 13, action % 13
        if slot >= len(hand) or not isinstance(hand[slot], dict):
            return
        card = hand[slot]
        cid = card.get("card_id", card.get("id"))
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            cid = None
        if cid != 10664120 and "莉安托絲" not in str(
                card.get("name") or ""):
            return
        try:
            faith = int(env.faith_count[actor])
        except Exception:
            return
        if faith < 9:
            return
        _inc("faith_liantosi_plays_ge9")
        if 8 <= t <= 12:
            try:
                ents = env._board_entities(actor)
            except Exception:
                return
            idx = t - 8
            if idx < len(ents) and ents[idx][0] == "amulet":
                _inc("faith_liantosi_first_own_amulet")


def _card_type_name(card) -> str:
    raw = (card or {}).get("type", "follower") if isinstance(
        card, dict) else "unknown"
    if isinstance(raw, bool):
        return "unknown"
    if isinstance(raw, (int, float)):
        return {1: "follower", 2: "amulet", 3: "amulet",
                4: "spell"}.get(int(raw), "unknown")
    text = str(raw or "").strip().lower()
    return {"follower": "follower", "amulet": "amulet",
            "spell": "spell", "從者卡": "follower",
            "護符卡": "amulet", "倒數護符卡": "amulet",
            "法術卡": "spell"}.get(text, text or "unknown")


def idle_pass_state(env, actor, legal_mask=None) -> bool:
    """真閒置判定（線LH255，線ME255 全面加強）：打臉攻擊
    合法不分回合即閒置（免費傷害，結束回合一律遮罩）；
    或 T>=4 滿PP未用且有攻擊/可鋪場從者/護符。僅法術
    可打（留解）、僅進化/策動/融合可動者非閒置，保留
    控制牌空間；損壞輸入回 False 不捏造遮罩。"""
    try:
        actor = int(actor)
        turn = int(getattr(env, "turn", 0) or 0)
        cur = float(env.cur_pp[actor]); mx = float(env.max_pp[actor])
    except Exception:
        return False
    if mx <= 0:
        return False
    mask = legal_mask
    if mask is None:
        try:
            mask = env.get_legal_mask()
        except Exception:
            return False
    try:
        m = np.asarray(mask, dtype=np.float64).reshape(-1)
    except Exception:
        return False
    if len(m) <= END_TURN_ACTION or m[END_TURN_ACTION] <= 0:
        return False
    # 打臉攻擊合法（無守護阻擋）卻空過：免費傷害閒置，
    # 不論回合/PP 是否已花（線ME255：截圖 T5 PP0 場上
    # 1/2+3/5 對空場結束回合；開局漏打同樣遮罩）。
    if any(127 + i * 6 < len(m) and m[127 + i * 6] > 0
           for i in range(5)):
        return True
    if extra_pp_enables_play(env, actor, m):
        return True
    if turn < IDLE_PASS_MIN_TURN or cur < mx:
        return False
    if any(m[a] > 0 for a in range(127, min(157, len(m)))):
        return True
    try:
        hand = env.hands[actor]
    except Exception:
        return False
    for i, card in enumerate(list(hand)[:9]):
        if _card_type_name(card) not in ("follower", "amulet"):
            continue
        base = i * 13
        if any(base + t < len(m) and m[base + t] > 0
               for t in range(13)):
            return True
    return False


def fusion_action_assessment(env, actor, action):
    """融合動作資源評估（線LN255）：非融合/損壞回 None。
    material_returns：素材有 hand_fused_as_material 變身
    留手分支（核類）時素材價值折減。"""
    try:
        action = int(action)
        actor = int(actor)
    except (TypeError, ValueError):
        return None
    if action < 165 or action >= _ACTION_SIZE:
        return None
    rel = action - 165
    i, j = rel // 9, rel % 9
    try:
        hand = env.hands[actor]
        target, material = hand[i], hand[j]
        board_space = 5 - len(env.boards[actor])
        cur_pp = float(env.cur_pp[actor])
        turn = int(getattr(env, "turn", 0) or 0)
    except Exception:
        return None
    mat_v2 = (material.get("effects_v2") or {}) \
        if isinstance(material, dict) else {}
    returns = any(
        isinstance(br, dict)
        and br.get("trigger") == "hand_fused_as_material"
        and any(isinstance(a, dict)
                and a.get("action_type")
                == "transform_self_in_hand"
                for a in (br.get("actions") or []))
        for br in (mat_v2.get("branches") or []))
    from reward_system import fusion_assessment
    return fusion_assessment(
        target, material, len(hand), turn, cur_pp=cur_pp,
        board_space=board_space, material_returns=returns)


def wasteful_fusion_actions(env, actor, legal_mask):
    """無收益浪費融合動作清單（線LN255 masking 對象）：
    adjust 達門檻且無即時場面收益者。斬殺線首招由呼叫
    端優先不遮（lethal line 在 masking 後仍可覆蓋）。"""
    try:
        m = np.asarray(legal_mask, dtype=np.float64).reshape(-1)
    except Exception:
        return []
    out = []
    for a in range(165, min(len(m), _ACTION_SIZE)):
        if m[a] <= 0:
            continue
        assess = fusion_action_assessment(env, actor, a)
        if assess and assess.get("wasteful"):
            out.append(a)
    return out


def mask_wasteful_fusions(env, actor, legal_mask):
    """回傳遮罩浪費融合後的 mask 複本（不改輸入）。"""
    try:
        m = np.asarray(legal_mask, dtype=np.float64).copy()
    except Exception:
        return legal_mask
    for a in wasteful_fusion_actions(env, actor, m):
        m[a] = 0.0
    return m


def _evolution_has_effect(env, actor, follower, super_evo):
    """進化是否帶即時效果/形態關鍵字/監視觸發（保守判定）。

    任一不確定或有效果即回 True 不遮罩：本體 evolve/
    super_evolve 分支、sevo_face、evo_keywords/evo_* 旗標，
    或自己場上/手牌/紋章有 ally_(super_)evolved 監視。
    """
    try:
        card = getattr(follower, "card_data", None) or {}
        if super_evo and getattr(follower, "sevo_face", 0):
            return True
        v2 = card.get("effects_v2") or {}
        if not isinstance(v2, dict):
            return True
        triggers = {"evolve", "super_evolve"} if super_evo \
            else {"evolve"}
        if any(isinstance(br, dict)
               and br.get("trigger") in triggers
               for br in (v2.get("branches") or [])):
            return True
        if v2.get("evo_keywords"):
            return True
        if any(v2.get("evo_" + flag) for flag in (
                "untargetable", "immune_damage", "cannot_attack",
                "double_attack", "cannot_be_attacked",
                "cannot_be_destroyed_by_effects",
                "must_be_targeted", "light_rune")):
            return True
        watch = {"ally_evolved", "ally_super_evolved",
                 "hand_ally_evolved", "hand_ally_super_evolved"}
        zones = []
        zones.extend(getattr(env.boards[actor], "__iter__", lambda: [])())
        for item in zones:
            data = getattr(item, "card_data", None) or {}
            branches = ((data.get("effects_v2") or {})
                        .get("branches") or [])
            if any(isinstance(br, dict)
                   and br.get("trigger") in watch
                   for br in branches):
                return True
        for card2 in list(env.hands[actor]) + list(
                getattr(env, "emblems", [[], []])[actor]):
            if not isinstance(card2, dict):
                continue
            branches = ((card2.get("effects_v2") or {})
                        .get("branches") or [])
            if any(isinstance(br, dict)
                   and br.get("trigger") in watch
                   for br in branches):
                return True
    except Exception:
        return True
    return False


def wasteful_evolution_actions(env, actor, legal_mask):
    """攻擊完才進化/超進化的浪費動作（Nai 截圖：5/5 攻完
    才超進化，+3 攻/追擊/當回合免疫全浪費，只剩身材）。

    根因：meaningful 不含進化、EP/SEP 無資源價格、老師
    一步前瞻只計身材不計進化點，攻完進化恆正分被蒸餾。
    窄遮罩：目標本回合已無攻擊次數（或 cannot_attack）、
    無進化效果/形態關鍵字/監視、非守護（守護身材有
    防守價值保留）者。未攻擊/召喚回合進化給突進者、
    有效果者一律不遮；損壞輸入回空不捏造。"""
    try:
        actor = int(actor)
        m = np.asarray(legal_mask, dtype=np.float64).reshape(-1)
        board = list(env.boards[actor])
    except Exception:
        return []
    out = []
    for base, super_evo in ((117, False), (122, True)):
        for i, follower in enumerate(board[:5]):
            a = base + i
            if a >= len(m) or m[a] <= 0:
                continue
            try:
                exhausted = (
                    int(getattr(follower, "attacks_used", 0) or 0)
                    >= int(getattr(follower, "attack_count", 1) or 1)
                    or bool(getattr(follower, "cannot_attack", False)))
            except Exception:
                continue
            if not exhausted:
                continue
            if getattr(follower, "ward", False):
                continue
            if _evolution_has_effect(env, actor, follower, super_evo):
                continue
            out.append(a)
    return out


def mask_wasteful_evolutions(env, actor, legal_mask):
    """回傳遮罩浪費進化後的 mask 複本（不改輸入）。"""
    try:
        m = np.asarray(legal_mask, dtype=np.float64).copy()
    except Exception:
        return legal_mask
    for a in wasteful_evolution_actions(env, actor, m):
        m[a] = 0.0
    return m


def pass_sample_flags(pi, act, hand=None):
    """buffer 樣本空過標記（純函式）：回 (有牌空過, 有攻空過)
    bool 陣列。pi 支撐=合法集（training_pi masked），act=158
    且支撐含 meaningful 動作為有牌空過；支撐含攻擊動作為
    有攻空過（unlikelihood 對象）。形狀損壞回空陣列。"""
    try:
        p = np.asarray(pi, dtype=np.float64)
        a = np.asarray(act).reshape(-1)
    except Exception:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    if p.ndim != 2 or p.shape[0] != a.shape[0] \
            or p.shape[1] <= END_TURN_ACTION:
        return (np.zeros(0, dtype=bool),
                np.zeros(0, dtype=bool))
    sup = p > 0
    meaningful = np.zeros((p.shape[0], p.shape[1]), dtype=bool)
    meaningful[:, :117] = True
    # 留牌合法化：有 hand 編碼（9x24，vec[3] 從者1/護符
    # 0.5/法術0.25）時，法術槽出牌不算有牌空過，AWR
    # 不再降權正確留牌樣本；無 hand 維持舊語意。
    try:
        h = np.asarray(hand, dtype=np.float64)
    except Exception:
        h = None
    if h is not None and h.ndim == 3 and h.shape[0] == p.shape[0] \
            and h.shape[1] >= 9 and h.shape[2] > 3:
        slot_ok = h[:, :9, 3] >= 0.5 - 1e-6
        meaningful[:, :117] = np.repeat(slot_ok, 13, axis=1)
    meaningful[:, 127:157] = True
    meaningful[:, 160:165] = True  # 線LN255 融合不算有牌空過
    is_end = a == END_TURN_ACTION
    return (is_end & (sup & meaningful).any(axis=1),
            is_end & sup[:, 127:157].any(axis=1))


def apply_pass_dampen(weights, pass_flags,
                      dampen=PASS_AWR_DAMPEN):
    """AWR 空過樣本降權（純函式）：勝局拖延空過不再等權
    強化。回新陣列不改輸入；壞值回原權重複本。"""
    try:
        w = np.asarray(weights, dtype=np.float64).reshape(-1).copy()
        f = np.asarray(pass_flags, dtype=bool).reshape(-1)
        d = float(dampen)
    except Exception:
        return np.asarray(weights, dtype=np.float64)
    if w.shape != f.shape or not np.isfinite(d):
        return w
    w[f] *= max(0.0, min(1.0, d))
    return w


def guard_masks_end(logits, legal_mask, guard=1.0,
                    idle_pass=False, hand_types=None,
                    meaningful_acts=None) -> bool:
    """guard 是否遮掉結束回合（choose/sample/儀器共用）。

    Step133防空過+Step134熱身退火：guard=1有可打/可攻
    遮罩結束回合；guard遞減後結束回合須以(1-guard)*5
    logit邊際勝過最佳有意義動作才可空過；guard=0完全
    解除；真閒置恆全額。meaningful 定義不變（法術/
    融合/進化不觸發 guard，留牌合法化維持）。翻盤儀器
    以此量 guard 遮 end 佔比，與執行路徑同源不漂移；
    training_pi 的 pi 封頂是另一機制，不在此計。"""
    _coerced = _coerce_action_inputs(logits, legal_mask)
    if _coerced is None:
        return False
    scores, mask = _coerced
    scores = np.where(np.isfinite(scores), scores, 0.0)
    acts = (meaningful_actions(mask, hand_types)
            if meaningful_acts is None
            else list(meaningful_acts))
    if idle_pass and not acts:
        # +PP 啟用出牌時 meaningful 為空（157 不在內），
        # idle 仍須遮罩結束，否則判定了卻放行。
        acts = [int(a) for a in np.flatnonzero(mask > 0)
                if a != END_TURN_ACTION]
    g = 1.0 if idle_pass else _sanitize_guard(guard)
    if not acts or mask[END_TURN_ACTION] <= 0 or g <= 0.0:
        return False
    if g >= 1.0:
        return True
    best = max(scores[a] for a in acts)
    return bool(
        scores[END_TURN_ACTION] < best + (1.0 - g) * 5.0)


def choose_model_action(logits, legal_mask, guard=1.0,
                        idle_pass=False, hand_types=None) -> int:
    """Step133防空過+Step134熱身退火：guard=1有可打/可攻遮罩
    結束回合；guard遞減後結束回合須以(1-guard)*5 logit邊際
    勝過最佳有意義動作才可空過；guard=0完全解除。"""
    _coerced = _coerce_action_inputs(logits, legal_mask)
    if _coerced is None:
        # 線D36：形狀/型別損壞退結束回合，不崩潰整局
        return END_TURN_ACTION
    scores, mask = _coerced
    scores = np.where(np.isfinite(scores), scores, 0.0)
    scores[mask <= 0] = -1e18
    if guard_masks_end(logits, legal_mask, guard=guard,
                       idle_pass=idle_pass,
                       hand_types=hand_types):
        scores[END_TURN_ACTION] = -1e18
    return int(np.argmax(scores)) if (mask > 0).any() else END_TURN_ACTION

def sample_model_action(logits, legal_mask, guard=1.0, rng=None,
                        explore=None, total_steps=0,
                        idle_pass=False, hand_types=None) -> int:
    """探索採樣（Step135）：(1-explore) argmax、explore 以
    T=0.5 masked softmax 採樣；guard 遮罩結束回合同
    choose_model_action，探索不重蹈空過。rng 可注入重現。"""
    r = rng or random
    try:
        # 線F29：explore=True 原恆探索、字串原解析；
        # 壞值回課程探索率。
        rate = (explore_rate(total_steps)
                if explore is None or isinstance(explore, bool)
                or isinstance(explore, (str, bytes))
                else float(explore))
    except (TypeError, ValueError):
        rate = explore_rate(total_steps)
    if not np.isfinite(rate):
        rate = explore_rate(total_steps)
    rate = max(0.0, min(1.0, rate))
    # 線F29：rng 回傳字串/NaN/拋錯原崩潰整局；壞 rng
    # 退回 argmax 不假裝探索成功。
    try:
        _u = r.random()
        if isinstance(_u, bool):
            raise ValueError("bool rng")
        _u = float(_u)
        if not math.isfinite(_u):
            raise ValueError("non-finite rng")
    except Exception:
        return choose_model_action(logits, legal_mask, guard=guard,
                                   idle_pass=idle_pass,
                                   hand_types=hand_types)
    if rate <= 0 or _u >= rate:
        return choose_model_action(logits, legal_mask, guard=guard,
                                   idle_pass=idle_pass,
                                   hand_types=hand_types)
    _coerced = _coerce_action_inputs(logits, legal_mask)
    if _coerced is None:
        return END_TURN_ACTION
    scores, mask = _coerced
    scores = np.where(np.isfinite(scores), scores, 0.0)
    if guard_masks_end(logits, legal_mask, guard=guard,
                       idle_pass=idle_pass,
                       hand_types=hand_types):
        mask = mask.copy(); mask[END_TURN_ACTION] = 0
    pi = masked_policy_distribution(
        scores, mask, temperature=EXPLORE_TEMPERATURE)
    if pi.sum() <= 0:
        return choose_model_action(logits, legal_mask, guard=guard,
                                   idle_pass=idle_pass,
                                   hand_types=hand_types)
    try:
        _act = r.choices(range(len(pi)), weights=pi.tolist())[0]
        if isinstance(_act, bool):
            raise ValueError("bool action")
        _act = int(_act)
        if not 0 <= _act < len(pi):
            raise ValueError("action out of range")
        return _act
    except Exception:
        return choose_model_action(logits, legal_mask, guard=guard,
                                   idle_pass=idle_pass,
                                   hand_types=hand_types)


def training_pi(logits, legal_mask, temperature=1.0, guard=1.0,
                idle_pass=False, hand_types=None):
    """pi目標：結束回合質量封頂隨guard退火0.05→0.50；
    真閒置封頂 0.05（線LH255，不教空過質量）。"""
    pi = masked_policy_distribution(logits, legal_mask, temperature).astype(np.float64)
    _g = 1.0 if idle_pass else _sanitize_guard(guard)
    cap = 0.05 + (1.0-_g)*0.45
    if (meaningful_actions(legal_mask, hand_types) or idle_pass) and pi[END_TURN_ACTION] > cap:
        excess = pi[END_TURN_ACTION] - cap
        pi[END_TURN_ACTION] = cap
        others = pi.copy(); others[END_TURN_ACTION] = 0
        if others.sum() > 0:
            pi += excess * others / others.sum()
        else:
            acts = meaningful_actions(legal_mask, hand_types) or [157]
            for a in acts: pi[a] += excess / len(acts)
    return (pi / pi.sum()).astype(np.float32)


def _board_value(env, player) -> float:
    # 線B21/F23：與 module_4 board_value 共用
    # reward_system.board_value_of（排除死亡、負攻夾 0、
    # 護符計入、損壞條目不崩潰），避免兩處漂移。
    # Batch B 後僅保留相容介面／診斷，不再每步算 shaping。
    from reward_system import board_value_of
    return board_value_of(
        getattr(env, "boards", None),
        getattr(env, "amulet_entities", None), player)


def _new_env(deck_ids_a, deck_ids_b, cards, a_is_first, seed):
    from module_2_simulator import SVHeadlessEnv
    deck_a = [cards[cid] for cid in deck_ids_a]
    deck_b = [cards[cid] for cid in deck_ids_b]
    first, second = (deck_a, deck_b) if a_is_first else (deck_b, deck_a)
    state = random.getstate()
    random.seed(seed)
    try:
        return SVHeadlessEnv(list(first), list(second), seed=seed)
    finally:
        random.setstate(state)


def _finite_sample_weight(value) -> float:
    try:
        w = float(value)
    except (TypeError, ValueError):
        return 1.0
    return w if w == w and abs(w) != float("inf") and w > 0 else 1.0


def play_model_games_batched(matches, cards, db, evaluator,
                             batch_size=DEFAULT_MODEL_BATCH_SIZE,
                             collect_training=False,
                             record_flags=None,
                             max_steps=MAX_MODEL_GAME_STEPS,
                             temperature=1.0, base_dir=None, explore=None,
                             search_distill_rate=SEARCH_DISTILL_RATE,
                             search_distill_max=SEARCH_DISTILL_MAX,
                             search_distill_sims=SEARCH_DISTILL_SIMS,
                             search_distill_trees=SEARCH_DISTILL_TREES,
                             opponent_evaluators=None,
                             osfp_rate=OSFP_HISTORICAL_RATE,
                             should_stop=None,
                             progress_callback=None,
                             alias_probe_persist=False) -> dict:
    """多局 lockstep 批次推論打完 matches（順序對齊回傳）。

    matches: [{deck_ids_a, deck_ids_b, a_is_first, seed,
               player_names?}]。每一步把所有進行中對局狀態
    堆成一個 batch 呼叫 evaluator 一次，動作取合法遮罩
    後 logits argmax（確定性，同種子可重現）。對局結束
    立即補入下一局維持 batch 飽和（GPU 利用率）。
    collect_training=True 時逐局收集 (state, pi, player,
    shaping) 並於終局換算 value target 樣本回傳。
    record_flags 對齊 matches，True 者同步錄逐步回放
    （冠軍精選用，格式同 sandbox_replay.record_game）。
    線KW255-A：match 可帶 sample_weight_a/b（逐方樣本
    保留權重，缺則回退 sample_weight）與 weak_a/b（逐方
    弱套標記）；樣本權重依決策方（actor）歸屬，弱套自己
    的決策加權、對手決策不連帶。回傳另含與 samples
    等長對齊的 sample_weak_flags 供呼叫端統計分布。
    回傳 {results: [(outcome, replay|None)], samples,
          sample_weights, sample_weak_flags,
          evaluator_calls, states_evaluated, avg_batch_size,
          max_batch_size}。
    線LW255：should_stop 每個 lockstep 決策檢查（原整批
    128 局打完才看停止旗標，按停止長時間無效）；停止時
    未完成局 results 留 None 不計、已完成局與其樣本照回，
    回傳另含 stopped/completed_games/abandoned_games。
    線LZ255：progress_callback 批次內即時回報（完成局數/
    進行中/決策數，節流約2秒或每8局），原只在整批256局
    打完才回 ladder，UI 長時間顯示0局/速度0（Nai截圖）。
    回報拋錯不中斷對局。
    """
    matches = list(matches or [])
    # 線C15：壞 batch_size/max_steps（NaN/Inf/字串/None）
    # 原 int() 崩潰整輪沙盒，改回退預設值。
    try:
        _bs = float(batch_size)
    except (TypeError, ValueError):
        _bs = float("nan")
    batch_size = (max(1, min(MAX_MODEL_BATCH_SIZE, int(_bs)))
                  if _bs == _bs and abs(_bs) != float("inf")
                  else DEFAULT_MODEL_BATCH_SIZE)
    try:
        _ms = float(max_steps)
    except (TypeError, ValueError):
        _ms = float("nan")
    # 線B17：max_steps<=0 原使每局開局即截斷判和、
    # 樣本全丟且無警告，改回退預設上限。
    max_steps = (int(_ms) if _ms == _ms
                 and abs(_ms) != float("inf") and _ms >= 1
                 else MAX_MODEL_GAME_STEPS)
    flags = list(record_flags or [False] * len(matches))
    results = [None] * len(matches)
    samples = []
    sample_weights = []
    sample_weak_flags = []
    stats = {"evaluator_calls": 0, "states_evaluated": 0,
             "max_batch_size": 0}
    _ts = load_train_state(base_dir)
    # 線D36：train state total_steps 字串/NaN/Inf 原 int()
    # 崩潰整輪蒐集（空 matches 亦然）、bool 捏造 1 步、
    # 負值使課程/guard 指標失真；壞值回 0 步（同
    # guard_strength/explore_rate 壞步數慣例）。
    _ts_raw = _ts.get("total_steps")
    try:
        _ts_f = (0.0 if isinstance(_ts_raw, bool)
                 or isinstance(_ts_raw, (str, bytes))
                 else float(_ts_raw or 0))
    except (TypeError, ValueError):
        _ts_f = 0.0
    total_steps = (max(0, int(_ts_f))
                   if math.isfinite(_ts_f) else 0)
    guard = guard_strength(total_steps)
    metrics = {"entropy_sum":0.0,"entropy_n":0,"pp_util_sum":0.0,
               "pp_util_n":0,"end_turns":[],"pass_with_play":0,
               "full_pp_pass":0,"aggression_sum":0.0,
               "aggression_n":0,"face_damage":0.0,
               "lethal_opportunities":0,"lethal_taken":0,
               "lethal_missed":0,"two_turn_windows":0,
               "two_turn_progress":0,"two_turn_missed":0,
               "opp_bonus_sum":0.0,"opp_bonus_n":0,"opp_lethal_prob_sum":0.0,"opp_lethal_prob_n":0,"opp_lethal_curve_sum":0.0,"idle_pass_states":0,
               "teacher_queries":0,"teacher_corrections":0,"teacher_corrections_face":0,"teacher_corrections_pass":0,"teacher_corrections_general":0,"teacher_general_queries":0,"teacher_disagreements":0,"teacher_general_disagreements":0,
               # 翻盤儀器（metrics-only，預設開、零訓練語意）：
               # V 分層 lo/mid/hi 決策/門通過/guard 遮/搜尋
               **{f"cb_{_k}_{_s}":0 for _s in ("lo","mid","hi") for _k in ("decisions","gate_v1_pass","gate_v2_pass","guard_masked","search_queries","search_applied","search_root_distinct_n")},
               **{f"cb_search_root_distinct_sum_{_s}":0.0 for _s in ("lo","mid","hi")},
               **{f"evo_inst_{_k}_{_s}":0 for _s in ("lo","mid","hi") for _k in _EVO_INST_KEYS},
               **{f"evo_inst_spi_diff_sum_{_s}":0.0 for _s in ("lo","mid","hi")},
               "value_mix_applied":0,
               "value_mix_root_abs_sum":0.0,
               "value_mix_shift_sum":0.0,
               "search_distill_queries":0,"search_distill_applied":0,
               "search_distill_changed":0,"search_distill_failed":0,
               "search_distill_sims":0,"search_distill_ms":0.0,
               "search_distill_weak_queries":0,
               "search_distill_weak_applied":0,
               "search_distill_weak_ms":0.0,
               "search_distill_strong_queries":0,
               "search_distill_strong_applied":0,
               "search_distill_strong_ms":0.0,
               "search_distill_by_slug":{},
               "search_distill_empty_pi":0,"diag_threat_n":0,
               "search_distill_evo_eligible":0,
               "search_distill_evo_gate_blocked":0,
               "search_distill_evo_queries":0,
               "search_distill_evo_applied":0,
               "search_distill_evo_changed":0,
               "search_distill_failed_by_type":{},
               "search_sh_enabled":0,"search_sh_m_sum":0.0,
               "search_sh_overlap_sum":0.0,
               "search_sh_top1_sum":0.0,
               "search_root_legal_sum":0.0,
               "search_root_distinct_sum":0.0,
               "search_root_max_n_sum":0.0,
               "search_pi_argmax_visits_sum":0.0,
               "search_pi_entropy_sum":0.0,
               "search_leaf_batch":0,
               "search_eval_calls_sum":0.0,
               "search_eval_states_sum":0.0,
               "search_eval_batch_max_sum":0.0,
               "search_instrument_n":0,
               "fusion_actions":0,"wasteful_fusions_masked":0,"wasteful_evolutions_masked":0,
               "fusion_adjust_sum":0.0,"fusion_adjust_n":0,
               "evolution_actions":0,"evolution_wasteful":0,
               "wasteful_evolutions_masked":0,
               "evolution_adjust_sum":0.0,"evolution_adjust_n":0,
               "evolution_face_gain_sum":0,"evo_order_events":0,"evo_order_relabeled":0,"evo_order_lost_face":0,
               "order_buff_events":0,"order_buff_relabeled":0,"order_buff_gain":0,"order_setup_events":0,"order_setup_relabeled":0,"order_setup_amulet_events":0,"order_setup_emblem_events":0,"order_setup_spellboost_events":0,
               "osfp_games":0,"osfp_historical_decisions":0,
               "faith_games":0,"faith_peak_sum":0,"faith_peak_ge5":0,"faith_peak_ge10":0,"faith_completions":0,"faith_liantosi_plays_ge9":0,"faith_liantosi_first_own_amulet":0,"pp_end_turns":0,"pp_waste_end":0,"pp_waste_pp_sum":0.0,
               "decisions":0,"first_decisions":0,"second_decisions":0,"extra_pp_actions":0,"extra_pp_end_unused":0,"guard":guard,"total_steps":total_steps}
    # 別名探針 metrics 原本只活在單一 block，log 最新一行
    # 不是累計、且賽程依 CR 排序使 block 是任意切片。
    # production 沙盒開啟 persist 後，原始 cell 計數跨
    # block/輪/重啟累加到本臂 data 目錄；seq 先以累計值
    # 播種，null 標籤序號不每 block 重演。測試預設關，
    # 不寫真 data 目錄。
    _alias_cum_error = None
    if alias_probe_persist and collect_training:
        _alias_cum, _alias_cum_error = \
            load_alias_probe_cumulative(base_dir)
        metrics["alias2_seq"] = int(
            _alias_cum.get("alias2_seq") or 0)
    # 第二波A：弱套決策佔比估計與弱/強抽樣率（預算中性）
    _weak_share_est = (
        sum((1.0 if m.get("weak_a") else 0.0)
            + (1.0 if m.get("weak_b") else 0.0)
            for m in matches) / (2.0 * len(matches))
        if matches else 0.0)
    _teacher_doses = teacher_exit_doses(
        total_steps, search_base_rate=search_distill_rate)
    _sd_weak_rate, _sd_strong_rate = search_distill_rates(
        _teacher_doses["search_rate"], _weak_share_est)
    if not matches:
        return {"results": results, "samples": samples,
                "sample_weights": [],
                "sample_weak_flags": [], "metrics": {},
                "stopped": False, "completed_games": 0,
                "abandoned_games": 0,
                "avg_batch_size": 0.0, **stats}

    from reward_system import training_value_target
    # 線LQ255 OSFP：歷史對手分配（種子由首局 seed 派生
    # 可重現）；回放局不分配歷史方（展示當前模型）。
    _opp_evals = list(opponent_evaluators or [])
    _osfp_rng = random.Random(
        int(matches[0].get("seed") or 0) ^ 0x05F9)
    _osfp_assign = osfp_assignments(
        len(matches), len(_opp_evals), rng=_osfp_rng,
        rate=osfp_rate if collect_training else 0.0)
    active = []  # {index, env, a_player, steps, traj, replay}
    next_index = 0
    _completed_n = [0]
    _progress_last = [0.0, -1]  # [time, completed]
    _stopped = [False]

    def _stop_requested():
        if should_stop is None:
            return False
        try:
            return bool(should_stop())
        except Exception:
            return False

    def start_game(index):
        match = matches[index]
        env = _new_env(match["deck_ids_a"], match["deck_ids_b"],
                       cards, bool(match["a_is_first"]),
                       int(match["seed"]))
        _pool_idx, _hist_side = _osfp_assign[index]
        if index < len(flags) and flags[index]:
            _pool_idx, _hist_side = -1, None
        _a_player = 0 if match["a_is_first"] else 1
        game = {"index": index, "env": env,
                "a_player": _a_player,
                # 線LQ255 OSFP 歷史方玩家索引（None=當前互打）
                "hist_player": (
                    _a_player if _hist_side == "a"
                    else 1 - _a_player if _hist_side == "b"
                    else None),
                "hist_evaluator": (
                    _opp_evals[_pool_idx]
                    if _pool_idx >= 0 else None),
                "steps": 0, "traj": [], "traj_src": [], "replay": None,
                # 第二波B：traj index -> root search value
                # （不動 traj tuple 欄位，避免索引漂移）
                "root_values": {},
                "phi_cache": None,
                "rng": random.Random(int(match["seed"]) ^ 0x5EED),
                # 線C15：NaN/Inf/負 sample_weight 原入
                # sample_weights 污染加權抽樣，改回退 1.0。
                # 線KW255-A：逐方權重缺（None）回退整局
                # 權重，壞值回退 1.0（_finite_sample_weight）。
                "sample_weight_a": _finite_sample_weight(
                    match.get("sample_weight_a")
                    if match.get("sample_weight_a")
                    is not None
                    else match.get("sample_weight")),
                "sample_weight_b": _finite_sample_weight(
                    match.get("sample_weight_b")
                    if match.get("sample_weight_b")
                    is not None
                    else match.get("sample_weight")),
                "weak_a": bool(match.get("weak_a")),
                "weak_b": bool(match.get("weak_b")),
                "slug_a": match.get("slug_a"),
                "slug_b": match.get("slug_b"),
                # 線LE255：對手牌型構築（已知套牌）供
                # 跨回合斬殺回復估計逐卡計算
                "deck_cards_a": [cards[c] for c in
                                 match.get("deck_ids_a") or []
                                 if c in cards],
                "deck_cards_b": [cards[c] for c in
                                 match.get("deck_ids_b") or []
                                 if c in cards],
                "two_turn_rewarded": set(),
                "prior_a": [cards[cid] for cid
                            in match.get("deck_ids_a") or [] if cid in cards],
                "prior_b": [cards[cid] for cid
                            in match.get("deck_ids_b") or [] if cid in cards]}
        if game["hist_player"] is not None:
            metrics["osfp_games"] += 1
        if index < len(flags) and flags[index]:
            from sandbox_replay import snapshot_env
            names = list(match.get("player_names")
                         or ["玩家1", "玩家2"])
            game["player_names"] = names
            game["replay"] = {
                "version": 1, "seed": int(match["seed"]),
                "a_is_first": bool(match["a_is_first"]),
                "player_names": names,
                "initial": snapshot_env(env), "steps": [],
                "outcome": 0, "winner_name": None,
                "turns": int(getattr(env, "turn", 1) or 1),
                "meta": dict(match.get("replay_meta") or {})}
        return game

    def finish_game(game):
        env = game["env"]
        if not env.done or env.winner not in (0, 1):
            outcome = 0
        else:
            outcome = 1 if env.winner == game["a_player"] else -1
        # OSFP 當前方 W/L（metrics-only）：歷史局中當前
        # 模型方勝/敗/和，判讀看歷史對手強度漂移。
        if game.get("hist_player") is not None:
            if env.winner in (0, 1):
                _cur = 1 - game["hist_player"]
                _k = ("osfp_current_wins"
                      if env.winner == _cur
                      else "osfp_current_losses")
                metrics[_k] = metrics.get(_k, 0) + 1
            else:
                metrics["osfp_current_draws"] = \
                    metrics.get("osfp_current_draws", 0) + 1
        replay = game["replay"]
        if replay is not None:
            names = game.get("player_names") or ["玩家1", "玩家2"]
            if env.winner in (0, 1):
                replay["winner_name"] = names[env.winner]
            replay["outcome"] = outcome
            replay["turns"] = int(getattr(env, "turn", 1) or 1)
            replay["final"] = (replay["steps"][-1]["snapshot"]
                               if replay["steps"]
                               else replay["initial"])
        metrics["end_turns"].append(int(getattr(env,"turn",0) or 0))
        # Step360 信仰儀器逐局彙總（metrics-only）：信仰套
        # 方數、峰值分布（>=5/>=10）、完成次數。母體為
        # 開局信仰實體方，峰值/完成讀 env 計數器。
        for _fs in (0, 1):
            if any(e.get("is_faith") for e in
                   getattr(env, "emblems", [[], []])[_fs]):
                metrics["faith_games"] += 1
                _pk = int((getattr(env, "faith_peak",
                                   [0, 0]) or [0, 0])[_fs] or 0)
                metrics["faith_peak_sum"] += _pk
                metrics["faith_peak_ge5"] += int(_pk >= 5)
                metrics["faith_peak_ge10"] += int(_pk >= 10)
                metrics["faith_completions"] += int(
                    (getattr(env, "faith_completions",
                             [0, 0]) or [0, 0])[_fs] or 0)
        if env.done:
            flush_alias_probe(
                metrics, game.get("alias_probe") or [],
                env.winner)
        results[game["index"]] = (outcome, replay)
        _completed_n[0] += 1
        # 模型A2：步數上限截斷局（env.done=False）無勝負，
        # 樣本不入訓練（原以和局 target 污染 value）。
        # 線KG255：真和局（env.done 且 winner=-1，回合上限
        # 同血）樣本必須入訓練，training_value_target 給雙方 -1
        # 和局懲罰；原 winner in (0,1) 條件把和局樣本全丟，
        # 沙盒模型從未學到拖和懲罰（Nai 截圖大量和局）。
        if collect_training and env.done:
            for _ti, _t in enumerate(game["traj"]):
                # 第一層 Batch B：traj 只留訓練實際用到的
                # (state, pi, player, action)；shaping/pen/
                # agg/lethal/phi/prior/bonus/fusion 死欄位
                # 已移除（target Step326 起 outcome-only）。
                state_tuple, pi, player, _act = _t
                _srcs = game.get("traj_src") or []
                _src = int(_srcs[_ti]) if _ti < len(_srcs) else 0
                # 線LQ255 OSFP：歷史方決策不入 buffer，
                # 只訓當前模型面對歷史對手的樣本
                if player == game.get("hist_player"):
                    continue
                # 線B28：樣本帶實際執行動作（探索採樣/guard
                # 遮罩後動作常 != argmax(pi)，AWR 原以
                # argmax(pi) 歸因：pi 結束回合封頂 0.05 仍
                # 可為 argmax，勝局反而強化未執行的空過）。
                _outcome = training_value_target(
                    env.winner, player)
                _root_v = (game.get("root_values") or {}).get(_ti)
                _target = mix_value_target(_outcome, _root_v)
                if _root_v is not None and _target != _outcome:
                    metrics["value_mix_applied"] += 1
                    metrics["value_mix_root_abs_sum"] += abs(
                        float(_root_v))
                    metrics["value_mix_shift_sum"] += abs(
                        _target - _outcome)
                samples.append((
                    state_tuple, pi, _target, int(_act),
                    int(_src)))
                # 線KW255-A：權重/弱套標記依決策方歸屬
                # （player 為 env 玩家索引，a_player 對照）
                _is_a = (player == game["a_player"])
                sample_weights.append(game.get(
                    "sample_weight_a" if _is_a
                    else "sample_weight_b", 1.0))
                sample_weak_flags.append(bool(game.get(
                    "weak_a" if _is_a else "weak_b")))

    _teacher_policy = [None]  # 線LI255 DAgger教師懶載入
    while next_index < len(matches) or active:
        if _stop_requested():
            _stopped[0] = True
            break
        while next_index < len(matches) \
                and len(active) < batch_size:
            active.append(start_game(next_index))
            next_index += 1
        # 已終局（理論上開局不會）或達步數上限者先結算
        still_active = []
        for game in active:
            if game["env"].done or game["steps"] >= int(max_steps):
                finish_game(game)
            else:
                still_active.append(game)
        active = still_active
        if not active:
            continue
        states = [game["env"].encode_structured_state(db)
                  for game in active]
        # 線LQ255 OSFP 分組推論：歷史方回合用歷史模型，
        # 其餘用當前模型；同組堆 batch 維持吞吐。
        _groups = {}
        for _gi, game in enumerate(active):
            _ev = (game.get("hist_evaluator")
                   if int(game["env"].active)
                   == game.get("hist_player")
                   else evaluator)
            _groups.setdefault(id(_ev), (_ev, []))[1].append(_gi)
        logits_batch = np.zeros((len(active), _ACTION_SIZE),
                                dtype=np.float64)
        _values = np.zeros(len(active), dtype=np.float64)
        for _ev, _idxs in _groups.values():
            _lg, _vl = _ev([states[i] for i in _idxs])
            _lg = np.asarray(_lg, dtype=np.float64)
            _vl = np.asarray(_vl, dtype=np.float64).reshape(-1)
            if _lg.shape != (len(_idxs), _ACTION_SIZE) \
                    or _vl.shape != (len(_idxs),):
                raise ValueError(
                    "批次推論 logits/values shape "
                    f"{_lg.shape}/{_vl.shape} != "
                    f"({len(_idxs)}, {_ACTION_SIZE})/"
                    f"({len(_idxs)},)")
            logits_batch[_idxs] = _lg
            _values[_idxs] = _vl
            stats["evaluator_calls"] += 1
        # 模型線E2：批次列數/動作維度不符時 zip 會靜默
        # 丟局（results 留 None、樣本遺失），明示報錯。
        # 線C15：values 列數原未驗（錯位被忽略），同驗。
        stats["states_evaluated"] += len(active)
        stats["max_batch_size"] = max(stats["max_batch_size"],
                                      len(active))
        survivors = []
        # _values 為批次推論現成 actor 視角 V（翻盤儀器
        # 分層用，零額外 forward；原丟棄不用）。
        for game, state_tuple, logits, _value in zip(
                active, states, logits_batch, _values):
            if _stop_requested():
                _stopped[0] = True
                break
            env = game["env"]
            actor = int(env.active)
            _is_hist = actor == game.get("hist_player")
            if _is_hist:
                metrics["osfp_historical_decisions"] += 1
            mask = np.asarray(env.get_legal_mask())
            # 線LN255：浪費融合 masking（無即時收益且素材/
            # 手牌代價高）；斬殺線覆蓋在後，關鍵融合保留。
            _wasteful = wasteful_fusion_actions(env, actor, mask)
            if _wasteful:
                mask = mask.copy()
                mask[_wasteful] = 0.0
                metrics["wasteful_fusions_masked"] = metrics.get(
                    "wasteful_fusions_masked", 0) + len(_wasteful)
            _wasteful_evo = wasteful_evolution_actions(
                env, actor, mask)
            # 進化儀器：遮罩數與其中本回合已攻擊數（序列
            # 交互量級），母體判定後才入計數。
            _evo_masked_n = len(_wasteful_evo)
            _evo_masked_after_attack_n = 0
            for _ma in _wasteful_evo:
                try:
                    _mi = _ma - 117 if _ma < 122 else _ma - 122
                    if int(getattr(
                            env.boards[actor][_mi],
                            "attacks_used", 0) or 0) > 0:
                        _evo_masked_after_attack_n += 1
                except Exception:
                    pass
            if _wasteful_evo:
                mask = mask.copy()
                mask[_wasteful_evo] = 0.0
                metrics["wasteful_evolutions_masked"] = metrics.get(
                    "wasteful_evolutions_masked", 0) + len(_wasteful_evo)
            # 線LS255：meaningful 每決策只算一次供搜尋/
            # 空過/懲罰共用（mask 此後不變，融合不算
            # meaningful 故浪費融合遮罩不影響此清單）
            try:
                _hand_types = _hand_type_names(env.hands[actor])
            except Exception:
                _hand_types = None
            _meaningful_acts = meaningful_actions(mask, _hand_types)
            _idle = idle_pass_state(env, actor, mask)
            if _idle:
                metrics["idle_pass_states"] = metrics.get(
                    "idle_pass_states", 0) + 1
            pi = training_pi(logits, mask, temperature=temperature,
                             guard=guard, idle_pass=_idle,
                             hand_types=_hand_types)
            # Step135 探索採樣；錄製回放局維持貪婪展示
            action = (choose_model_action(logits, mask, guard=guard,
                                          idle_pass=_idle,
                                          hand_types=_hand_types)
                      if game["replay"] is not None else
                      sample_model_action(logits, mask, guard=guard,
                                          rng=game["rng"], explore=explore,
                                          total_steps=total_steps,
                                          idle_pass=_idle,
                                          hand_types=_hand_types))
            _model_pi_evo_mass = float(
                np.sum(np.asarray(pi, dtype=np.float64)[117:127])) \
                if len(pi) > 126 else None
            _raw_action = action
            # 線LE255 算斬殺：估計閘門通過才跑精確搜尋。
            # 有斬殺線時 pi 一熱教首招；回放/推演局直接
            # 選斬殺首招，訓練局保留採樣動作並以把握/
            # 錯過獎勵調整學習（不覆蓋探索）。
            _opp_deck = (game.get("deck_cards_b")
                         if actor == game["a_player"]
                         else game.get("deck_cards_a"))
            try:
                from lethal import (assess_two_turn_action,
                                    lethal_estimate,
                                    maybe_lethal_line,
                                    two_turn_lethal_plan)
                _line = maybe_lethal_line(env, side=actor)
            except Exception:
                _line = None
            _pi_src = 0
            if _line:
                metrics["lethal_opportunities"] += 1
                pi = lethal_pi(mask, _line[0])
                _pi_src = 1
                if game["replay"] is not None:
                    action = _line[0]
                if collect_training:
                    if action in _line:
                        metrics["lethal_taken"] += 1
                    else:
                        metrics["lethal_missed"] += 1
            elif collect_training or game["replay"] is not None:
                # 跨回合斬殺窗口（7費打7、8費再打8型）：
                # 便宜上界閘門通過才做兩回合分配規劃，
                # 扣對手牌型預估回復；推進/錯過每回合
                # 只獎懲一次，防逐招刷分。
                try:
                    _est = lethal_estimate(env, side=actor,
                                           fast=True)
                    _board_next = sum(
                        max(0, int(f.atk)) for f in
                        env.boards[actor][:5] if f.hp > 0)
                    _hand_pot = sum(
                        max(0, int(c.get("atk", 0) or 0))
                        + max(0, int((c.get("effects") or {})
                                     .get("dmg_face", 0) or 0))
                        for c in env.hands[actor][:9]
                        if isinstance(c, dict))
                    _upper = (_est["potential"] + _board_next
                              + _hand_pot)
                    if _upper >= env.hp[1 - actor] and env.turn >= 5:
                        _plan = two_turn_lethal_plan(
                            env, side=actor,
                            opp_deck_cards=_opp_deck)
                        if _plan["feasible"]:
                            metrics["two_turn_windows"] += 1
                            _key = (int(env.turn), actor)
                            if _key not in game.get(
                                    "two_turn_rewarded", set()):
                                _assess = assess_two_turn_action(
                                    env, action, side=actor,
                                    opp_deck_cards=_opp_deck,
                                    plan=_plan)
                                if _assess["adjust"]:
                                    game.setdefault(
                                        "two_turn_rewarded",
                                        set()).add(_key)
                                    if _assess["progress"]:
                                        metrics[
                                            "two_turn_progress"
                                        ] += 1
                                    if _assess["miss"]:
                                        metrics[
                                            "two_turn_missed"
                                        ] += 1
                except Exception:
                    pass
            # LLM oracle 探針局面匯出（env 未設定時零成本
            # 直接回 False；唯讀、不耗 RNG、零訓練語意）。
            if collect_training and game["replay"] is None \
                    and not _is_hist:
                try:
                    from llm_probe_export import (
                        maybe_export_position)
                    if maybe_export_position(
                            env, actor, mask, logits, pi, action,
                            lethal_line=_line,
                            meta={"slug": game.get(
                                "slug_a" if actor
                                == game["a_player"] else "slug_b")}):
                        metrics["llm_probe_exported"] = \
                            metrics.get("llm_probe_exported", 0) + 1
                except Exception:
                    metrics["llm_probe_export_errors"] = \
                        metrics.get("llm_probe_export_errors", 0) + 1
            # 線LP255 AlphaZero混合式搜尋蒸餾：抽樣狀態跑
            # 決定化PUCT，visit分布混入pi並執行搜尋動作；
            # 斬殺線優先、回放局不搜（展示原行為）、每輪
            # 上限封頂成本，失敗明示計數不假裝搜尋成功。
            _search_applied = False
            _search_root_value = None
            _is_weak_actor = bool(game.get(
                "weak_a" if actor == game["a_player"]
                else "weak_b"))
            # 翻盤第一刀：搜尋資格門專用清單（v2 旋鈕開
            # 才含法術/進化/融合；guard/教師/pass 共用的
            # _meaningful_acts 不變）。儀器母體＝訓練決策、
            # 非回放/非歷史方、turn>=門檻、非斬殺線（搜尋
            # 查詢母體扣 RNG/上限/抽樣率），v1/v2 兩口徑
            # 通過率兩臂都記；metrics-only、不抽 RNG。
            _gate_acts = (search_gate_actions(mask, _hand_types)
                          if collect_training
                          else _meaningful_acts)
            _evo_pop = False
            if (collect_training and game["replay"] is None
                    and not _is_hist and not _line
                    and int(getattr(env, "turn", 0) or 0)
                    >= SEARCH_DISTILL_MIN_TURN):
                _evo_pop = True
                record_comeback_decision(
                    metrics, _value, len(_meaningful_acts),
                    len(_gate_acts)
                    if SEARCH_MEANINGFUL_V2 > 0 else len(
                        search_gate_actions(
                            mask, _hand_types, v2=True)),
                    guard_masks_end(
                        logits, mask, guard=guard,
                        idle_pass=_idle,
                        hand_types=_hand_types,
                        meaningful_acts=_meaningful_acts),
                    weak=_is_weak_actor,
                    turn=int(getattr(env, "turn", 0) or 0))
            # 進化/超進化合法（117-126）：量測計數兩臂都做，
            # 抽樣率乘 SEARCH_EVO_MULT（預設 1.0 不變）。
            # gate_blocked = 進化合法但資格門動作<3 被擋下。
            # Step359 更正：v2 開時不趨零（單進化只計 1、
            # 門檻 >=3，殘差＝單進化孤立局面佔比），且母體
            # 含歷史方/斬殺/turn<3，非查詢母體——只作輔助，
            # 劑量驗證看率加權預估 queries 對照實測。
            _evo_legal = bool(
                len(mask) > 126 and np.any(
                    np.asarray(mask[117:127]) > 0))
            if _evo_legal and collect_training:
                metrics["search_distill_evo_eligible"] += 1
                if len(_gate_acts) < 3:
                    metrics[
                        "search_distill_evo_gate_blocked"] += 1
            _sd_rate = (_sd_weak_rate if _is_weak_actor
                        else _sd_strong_rate)
            if _evo_legal:
                _sd_rate = min(0.5, _sd_rate * SEARCH_EVO_MULT)
            if (collect_training and game["replay"] is None
                    and not _is_hist
                    and not _line and _sd_rate > 0
                    and metrics["search_distill_queries"]
                    < max(0, int(search_distill_max or 0))
                    and int(getattr(env, "turn", 0) or 0)
                    >= SEARCH_DISTILL_MIN_TURN
                    and len(_gate_acts) >= 3
                    and game["rng"].random() < min(1.0, _sd_rate)):
                metrics["search_distill_queries"] += 1
                record_comeback_search(
                    metrics, _value, applied=False)
                if _evo_legal:
                    metrics["search_distill_evo_queries"] += 1
                metrics["search_distill_weak_queries"
                        if _is_weak_actor else
                        "search_distill_strong_queries"] += 1
                try:
                    from alphazero_search import (
                        blend_search_pi, search_policy)
                    _prior_cards = game.get(
                        "prior_b" if actor == game["a_player"]
                        else "prior_a")
                    _spi, _sval, _sinfo = search_policy(
                        env, db, evaluator,
                        prior_cards=_prior_cards,
                        sims=search_distill_sims,
                        trees=search_distill_trees,
                        rng=game["rng"],
                        action_size=_ACTION_SIZE)
                    _masked_spi = np.where(
                        mask > 0, np.asarray(_spi, dtype=np.float64),
                        0.0)
                    if _idle:
                        _masked_spi[END_TURN_ACTION] = 0.0
                    if _masked_spi.sum() > 0:
                        _masked_spi /= _masked_spi.sum()
                        _new_action = (
                            int(game["rng"].choices(
                                range(len(_masked_spi)),
                                weights=_masked_spi)[0])
                            if game["steps"] < 30 else
                            int(np.argmax(_masked_spi)))
                        _blended_pi = blend_search_pi(
                            pi, _masked_spi, mask,
                            mix=SEARCH_DISTILL_MIX)
                        if _evo_legal:
                            record_evolution_instrument_search(
                                metrics, _value,
                                float(np.sum(
                                    _masked_spi[117:127])),
                                float(np.sum(
                                    np.asarray(
                                        pi, dtype=np.float64
                                    )[117:127])))
                        if _new_action != action:
                            metrics["search_distill_changed"] += 1
                            if _evo_legal:
                                metrics[
                                    "search_distill_evo_changed"
                                ] += 1
                        action = _new_action
                        pi = _blended_pi
                        _pi_src = 1
                        _search_applied = True
                        _search_root_value = _sval
                        metrics["search_distill_applied"] += 1
                        record_comeback_search(
                            metrics, _value, applied=True,
                            root_distinct=_sinfo.get(
                                "root_distinct"),
                            query=False)
                        if _evo_legal:
                            metrics[
                                "search_distill_evo_applied"
                            ] += 1
                        metrics["search_distill_sims"] += int(
                            _sinfo.get("sims_done", 0))
                        metrics["search_distill_ms"] += float(
                            _sinfo.get("elapsed_ms", 0.0))
                        metrics["search_sh_enabled"] = int(
                            _sinfo.get("sh_enabled") or 0)
                        metrics["search_leaf_batch"] = int(
                            _sinfo.get("leaf_batch") or 0)
                        metrics["search_instrument_n"] += 1
                        for _k, _mk in (
                                ("sh_m", "search_sh_m_sum"),
                                ("sh_overlap",
                                 "search_sh_overlap_sum"),
                                ("sh_top1_rate",
                                 "search_sh_top1_sum"),
                                ("root_legal",
                                 "search_root_legal_sum"),
                                ("root_distinct",
                                 "search_root_distinct_sum"),
                                ("root_max_n",
                                 "search_root_max_n_sum"),
                                ("pi_argmax_visits",
                                 "search_pi_argmax_visits_sum"),
                                ("pi_entropy",
                                 "search_pi_entropy_sum"),
                                ("eval_calls",
                                 "search_eval_calls_sum"),
                                ("eval_states",
                                 "search_eval_states_sum"),
                                ("eval_batch_max",
                                 "search_eval_batch_max_sum")):
                            _v = _sinfo.get(_k)
                            if isinstance(_v, (int, float)):
                                metrics[_mk] += float(_v)
                        _cls = ("weak" if _is_weak_actor
                                else "strong")
                        metrics[f"search_distill_{_cls}_applied"] += 1
                        metrics[f"search_distill_{_cls}_ms"] += float(
                            _sinfo.get("elapsed_ms", 0.0))
                        _slug = game.get(
                            "slug_a" if actor == game["a_player"]
                            else "slug_b")
                        if isinstance(_slug, str) and _slug:
                            _by_slug = metrics.setdefault(
                                "search_distill_by_slug", {})
                            _by_slug[_slug] = int(
                                _by_slug.get(_slug, 0)) + 1
                    else:
                        # 搜尋分布經合法/idle 遮罩後無質量：
                        # 未套用且非例外，獨立計數不與失敗混
                        metrics["search_distill_empty_pi"] += 1
                except Exception as _sd_exc:
                    record_search_distill_failure(
                        metrics, _sd_exc)
            # 線LI255 DAgger：模型自己到達的空過狀態查
            # heuristic教師（beta退火），教師非空過才糾正
            # 執行動作與樣本act、pi混教師一熱；回放局不糾正
            # （展示模型原行為），斬殺線優先不覆蓋。
            # 線ME255 打臉教師：有合法打臉卻結束回合不抽
            # beta、必糾正，且教師若選非打臉動作改教最大
            # 攻擊打臉（免費傷害不容漏，全面進攻）。
            _face_acts = [127 + _i * 6 for _i in range(5)
                          if mask[127 + _i * 6] > 0]
            _pass_query = (
                action == END_TURN_ACTION
                and teacher_query_state(env, actor, mask)
                and (_face_acts or game["rng"].random()
                     < teacher_correction_rate(total_steps)))
            _exit_scale = teacher_exit_scale(
                metrics["teacher_general_disagreements"],
                metrics["teacher_general_queries"])
            _general_query = (
                TEACHER_EXIT_KNOB <= 0
                and action != END_TURN_ACTION
                and len(_meaningful_acts) >= 2
                and game["rng"].random()
                < teacher_distill_rate(total_steps, _exit_scale))
            if (collect_training and game["replay"] is None
                    and not _is_hist
                    and not _line and not _search_applied
                    and (_pass_query or _general_query)):
                try:
                    if _teacher_policy[0] is None:
                        from evolution import (
                            make_heuristic_greedy_policy)
                        _teacher_policy[0] = (
                            make_heuristic_greedy_policy())
                    metrics["teacher_queries"] += 1
                    if _general_query:
                        metrics["teacher_general_queries"] += 1
                    _ta = int(_teacher_policy[0](env, actor))
                    if int(getattr(env, "turn", 0) or 0) \
                            >= SEARCH_DISTILL_MIN_TURN:
                        record_evolution_instrument_teacher(
                            metrics, _value, _ta)
                    if _ta != action:
                        metrics["teacher_disagreements"] += 1
                    if _general_query:
                        _greedy = int(np.argmax(
                            np.where(mask > 0, logits, -np.inf)))
                        if _ta != _greedy:
                            metrics["teacher_general_disagreements"] += 1
                    if _face_acts and _ta not in _face_acts:
                        _ta = max(
                            _face_acts,
                            key=lambda _a: (
                                env.boards[actor][
                                    (_a - 127) // 6].atk
                                if (_a - 127) // 6 < len(
                                    env.boards[actor]) else 0,
                                -_a))
                    if (_ta != END_TURN_ACTION and _ta != action
                            and 0 <= _ta < len(mask)
                            and mask[_ta] > 0):
                        action = _ta
                        pi = blend_teacher_pi(
                            pi, _ta,
                            mix=(teacher_pi_mix(_exit_scale)
                                 if _general_query
                                 else TEACHER_PI_MIX))
                        _pi_src = 1
                        metrics["teacher_corrections"] += 1
                        # 翻盤儀器：糾正三拆（漏打臉強制／
                        # 其他空過／一般抽查；三者互斥、和
                        # =teacher_corrections，metrics-only）
                        _corr_key = (
                            "teacher_corrections_general"
                            if _general_query else
                            "teacher_corrections_face"
                            if _face_acts else
                            "teacher_corrections_pass")
                        metrics[_corr_key] = metrics.get(
                            _corr_key, 0) + 1
                    elif (_general_query and _ta == action
                            and 0 <= _ta < len(mask)
                            and mask[_ta] > 0):
                        pi = blend_teacher_pi(
                            pi, _ta,
                            mix=teacher_pi_mix(_exit_scale,
                                               agree=True))
                        _pi_src = 1
                except Exception:
                    pass
            # 進化收益診斷（Nai 攻擊完才超進化）：浪費進化
            # 已 masking，此處僅累計 metrics 監控
            # （Step326 起 adjust 不入訓練 target）。
            if collect_training and 117 <= action <= 126:
                try:
                    from lethal import evolution_assessment
                    _evo = evolution_assessment(
                        env, action, side=actor)
                except Exception:
                    _evo = None
                if _evo:
                    metrics["evolution_actions"] = metrics.get(
                        "evolution_actions", 0) + 1
                    metrics["evolution_wasteful"] = metrics.get(
                        "evolution_wasteful", 0) + int(
                            _evo["wasteful"])
                    metrics["evolution_adjust_sum"] = metrics.get(
                        "evolution_adjust_sum", 0.0) \
                        + _evo["adjust"]
                    metrics["evolution_adjust_n"] = metrics.get(
                        "evolution_adjust_n", 0) + 1
                    metrics["evolution_face_gain_sum"] = \
                        metrics.get(
                            "evolution_face_gain_sum", 0) \
                        + _evo["face_gain"]
            _p=np.asarray(pi,dtype=np.float64); _p=_p[_p>0]
            metrics['entropy_sum']+=float(-(_p*np.log(_p)).sum()); metrics['entropy_n']+=1; metrics['decisions']+=1; metrics['second_decisions' if actor==1 else 'first_decisions']+=1; metrics['extra_pp_actions']+=int(action==157); metrics['extra_pp_end_unused']+=int(action==END_TURN_ACTION and extra_pp_enables_play(env,actor,mask))
            if action==END_TURN_ACTION and _meaningful_acts:
                metrics['pass_with_play']+=1
                # 線KY255：滿PP空過（T>=4、全額PP未用仍有
                # 有意義動作）為真閒置，區別合法保留解牌/
                # 不貿易；與空過懲罰條件同口徑。
                _mxf=float((getattr(env,'max_pp',[0,0]) or [0,0])[actor] or 0); _curf=float((getattr(env,'cur_pp',[0,0]) or [0,0])[actor] or 0)
                if int(getattr(env,"turn",0) or 0)>=4 and _mxf>0 and _curf>=_mxf: metrics['full_pp_pass']+=1
            _turn_now = int(getattr(env, "turn", 0) or 0)
            metrics["cap_decisions"] = int(
                metrics.get("cap_decisions") or 0) + 1
            for _thr in (26, 45, 58):
                if _turn_now >= _thr:
                    _ck = f"cap_ge{_thr}"
                    metrics[_ck] = int(
                        metrics.get(_ck) or 0) + 1
            if _evo_pop:
                record_evo_quality_decision(
                    metrics,
                    game.setdefault(
                        "evo_q_state", {}).setdefault(
                            actor, {}),
                    _turn_now, _value,
                    bool(_evo_legal or _evo_masked_n > 0),
                    _evo_legal,
                    evo_trade_available(env, actor, mask),
                    _model_pi_evo_mass, _raw_action, action,
                    ep_left=bool(
                        (getattr(env, "ep", [0, 0])[actor]
                         or 0) > 0
                        or (getattr(env, "sep", [0, 0])[actor]
                            or 0) > 0))
                record_evolution_instrument_decision(
                    metrics, _value, _evo_legal,
                    len(_gate_acts), _raw_action, action,
                    masked=_evo_masked_n,
                    masked_after_attack=
                    _evo_masked_after_attack_n)
                record_alias_probe_decision(
                    game.setdefault("alias_probe", []),
                    env, actor, _value)
            record_faith_pp_decision(metrics, env, actor, action, mask)
            if action==END_TURN_ACTION:
                _mx=float((getattr(env,'max_pp',[0,0]) or [0,0])[actor] or 0); _cur=float((getattr(env,'cur_pp',[0,0]) or [0,0])[actor] or 0)
                if _mx>0: metrics['pp_util_sum']+=max(0.0,min(1.0,1.0-_cur/_mx)); metrics['pp_util_n']+=1
            # 線LD255 進攻性獎勵：行動前快照，step 後算
            # 逐動作 credit 入樣本 target；監控同步累計。
            from reward_system import (aggression_reward,
                                       aggression_snapshot)
            _agg_before = aggression_snapshot(env, actor)
            _meaningful = bool(_meaningful_acts)
            if collect_training:
                # 線LF255 診斷：動作前戰略勢能 Φ／對手斬殺
                # 機率累計 metrics 監控（opp_lethal_*／
                # opp_bonus_*）；Step326 起不入訓練 target，
                # traj 不再存 phi/prior/bonus 死欄位。
                from opponent_model import threat_assessment
                _prior = game.get(
                    "prior_b" if actor == game["a_player"]
                    else "prior_a")
                # Step347：診斷抽樣（見 DIAG_THREAT_SAMPLE_EVERY）
                _diag = (
                    (game["steps"] + game["index"])
                    % DIAG_THREAT_SAMPLE_EVERY == 0)
                game["_diag_sample"] = _diag
                _phi_before = None
                if _diag:
                    # 線LZ255 Φ快取：同方連續決策時，上一動作
                    # 後的 threat 即本決策前的 threat（狀態未變，
                    # 逐值等價），免每決策算兩次（原佔批次97%）。
                    _pc = game.get("phi_cache")
                    if _pc is not None and _pc[0] == actor \
                            and _pc[1] == game["steps"]:
                        _threat = _pc[2]
                    else:
                        _threat = threat_assessment(
                            env, actor, _prior)
                    _phi_before = _threat["phi"]
                    metrics["opp_lethal_prob_sum"] += _threat[
                        "opp_lethal_probability"]
                    metrics["opp_lethal_curve_sum"] += _threat.get(
                        "opp_lethal_probability_horizon", 0.0)
                    metrics["opp_lethal_prob_n"] += 1
                    metrics["diag_threat_n"] += 1
                _fassess = fusion_action_assessment(
                    env, actor, action)
                if _fassess:
                    metrics["fusion_actions"] = metrics.get(
                        "fusion_actions", 0) + 1
                    metrics["fusion_adjust_sum"] = metrics.get(
                        "fusion_adjust_sum", 0.0) + _fassess["adjust"]
                    metrics["fusion_adjust_n"] = metrics.get(
                        "fusion_adjust_n", 0) + 1
                # 第一層 Batch B：traj 只存訓練用欄位，
                # 不再每步算 state_shaping 存入後丟棄。
                game["traj"].append((
                    state_tuple, pi, actor, int(action)))
                game.setdefault("traj_src", []).append(
                    int(_pi_src))
                if _pi_src:
                    metrics["pi_src_ext_n"] = metrics.get(
                        "pi_src_ext_n", 0) + 1
                # 進化排序事後重標：打臉登記候選、進化
                # 結算（同回合同一從者）。歷史/回放不記。
                if game["replay"] is None and not _is_hist:
                    _pending = game.setdefault(
                        "_evo_order_pending", {})
                    if record_evo_order_pending(
                            _pending, env, actor, action, mask,
                            len(game["traj"]) - 1):
                        pass
                    _ev, _rel, _lost = \
                        apply_evo_order_relabel(
                            game["traj"], _pending, env, actor,
                            action,
                            enabled=EVO_ORDER_RELABEL > 0,
                            traj_src=game.get("traj_src"))
                    if _ev:
                        metrics["evo_order_events"] += 1
                        metrics["evo_order_lost_face"] += _lost
                        if _rel:
                            metrics[
                                "evo_order_relabeled"] += 1
                    # Step360 增益/setup 順序重標：結算+
                    # 揭露清 pending+登記候選（同上，
                    # 歷史/回放不記；A 臂只計數）。
                    _opending = game.setdefault(
                        "_order_relabel_pending", {})
                    _oc = order_relabel_step(
                        game["traj"], _opending, env, actor,
                        action, mask,
                        len(game["traj"]) - 1,
                        enabled=ORDER_RELABEL > 0,
                        traj_src=game.get("traj_src"))
                    metrics["order_buff_events"] += \
                        _oc["buff_events"]
                    metrics["order_buff_relabeled"] += \
                        _oc["buff_relabeled"]
                    metrics["order_buff_gain"] += \
                        _oc["buff_gain"]
                    metrics["order_setup_events"] += \
                        _oc["setup_events"]
                    metrics["order_setup_relabeled"] += \
                        _oc["setup_relabeled"]
                    metrics["order_setup_amulet_events"] += \
                        _oc["setup_amulet"]
                    metrics["order_setup_emblem_events"] += \
                        _oc["setup_emblem"]
                    metrics["order_setup_spellboost_events"] \
                        += _oc["setup_spellboost"]
                    if action == END_TURN_ACTION:
                        _pending.clear()
                        _opending.clear()
                if _search_root_value is not None:
                    game.setdefault("root_values", {})[
                        len(game["traj"]) - 1] = _search_root_value
            replay = game["replay"]
            label = None
            if replay is not None:
                from sandbox_replay import describe_replay_action
                label = describe_replay_action(env, action)

            def append_step(step_action, step_label, illegal=False):
                from sandbox_replay import snapshot_env
                names = game.get("player_names") or ["玩家1", "玩家2"]
                replay["steps"].append({
                    "index": len(replay["steps"]),
                    "turn": int(getattr(env, "turn", 1) or 1),
                    "actor": actor,
                    "actor_name": (names[actor]
                                   if actor < len(names)
                                   else f"玩家{actor + 1}"),
                    "action": int(step_action),
                    "label": step_label,
                    "illegal": bool(illegal),
                    "snapshot": snapshot_env(env)})

            if not env.step(action):
                # 線B28：非法動作未執行、實際強制結束回合，
                # 樣本動作須改記 158，否則 AWR 強化非法招。
                # 線LD255：非法招以有牌空過計進攻懲罰。
                _agg_val = aggression_reward(
                    _agg_before, _agg_before, END_TURN_ACTION,
                    meaningful=_meaningful)
                metrics["aggression_sum"] += _agg_val
                metrics["aggression_n"] += 1
                if collect_training and game["traj"]:
                    _last = game["traj"][-1]
                    game["traj"][-1] = _last[:3] + (
                        END_TURN_ACTION,)
                if replay is not None:
                    append_step(action, label + "（非法，未執行）",
                                illegal=True)
                env.step(END_TURN_ACTION)
                if replay is not None:
                    append_step(END_TURN_ACTION,
                                "強制結束回合（非法動作）")
            else:
                _agg_after = aggression_snapshot(env, actor)
                _agg_val = aggression_reward(
                    _agg_before, _agg_after, action,
                    meaningful=_meaningful)
                metrics["aggression_sum"] += _agg_val
                metrics["aggression_n"] += 1
                metrics["face_damage"] += max(
                    0.0, _agg_before.get("opp_hp", 0)
                    - _agg_after.get("opp_hp", 0))
                if replay is not None:
                    append_step(action, label)
            if collect_training and game.get("_diag_sample"):
                # 診斷續算：更新 Φ快取並累計 opp_bonus
                # metrics；不寫入 traj（Batch B 死欄位移除，
                # 原 bonus 插入 index10 使 fusion 漂移至 11）。
                # Step347：僅抽樣決策續算（_phi_before 非 None）。
                from opponent_model import (strategic_bonus,
                                            threat_assessment)
                _threat_after = threat_assessment(
                    env, actor, _prior)
                game["phi_cache"] = (
                    actor, game["steps"] + 1, _threat_after)
                _bonus = strategic_bonus(
                    _phi_before, _threat_after["phi"])
                metrics["opp_bonus_sum"] += _bonus
                metrics["opp_bonus_n"] += 1
            game["steps"] += 1
            if env.done or game["steps"] >= int(max_steps):
                finish_game(game)
            else:
                survivors.append(game)
        active = survivors
        if progress_callback is not None:
            _now = time.time()
            if (_completed_n[0] != _progress_last[1]
                    and (_completed_n[0] % 8 == 0
                         or _now - _progress_last[0] >= 2.0)) \
                    or _now - _progress_last[0] >= 5.0:
                _progress_last[0] = _now
                _progress_last[1] = _completed_n[0]
                try:
                    progress_callback({
                        "completed_games": _completed_n[0],
                        "total_games": len(matches),
                        "active_games": len(active),
                        "decisions": metrics["decisions"]})
                except Exception:
                    pass
        if _stopped[0]:
            break
    if progress_callback is not None:
        try:
            progress_callback({
                "completed_games": _completed_n[0],
                "total_games": len(matches),
                "active_games": len(active),
                "decisions": metrics["decisions"]})
        except Exception:
            pass
    avg = (stats["states_evaluated"] / stats["evaluator_calls"]
           if stats["evaluator_calls"] else 0.0)
    # Step357 card_id 劑量儀器：unknown 率以本批樣本
    # present 槽計（真值，未遮蔽）；殘差 norm 在訓練
    # info 印（train_on_sandbox_buffer）。
    try:
        from card_vocab import unknown_rate as _unk_rate
        _sample_ids = [t[0][4] for t in samples
                       if len(t[0]) > 4]
        _card_unknown = _unk_rate(
            np.stack(_sample_ids)) if _sample_ids else None
    except Exception:
        _card_unknown = None
    try:
        from config import card_id_enabled as _cid_on
        _card_enabled = 1 if _cid_on() else 0
    except Exception:
        _card_enabled = 0
    # 翻盤儀器彙總：原始計數＋分層率（率無母體回 None
    # 不捏造 0）；標籤劣佔比母體為三層 applied 總和。
    _cb_applied_total = sum(
        int(metrics.get(f"cb_search_applied_{_s}") or 0)
        for _s in ("lo", "mid", "hi"))
    _cb_mon = {"comeback_gate_v2": int(
                   SEARCH_MEANINGFUL_V2 > 0),
               "cb_search_applied_total": _cb_applied_total,
               "cb_search_label_lo_share": (
                   round(int(metrics.get(
                       "cb_search_applied_lo") or 0)
                       / _cb_applied_total, 4)
                   if _cb_applied_total else None)}
    for _s in ("lo", "mid", "hi"):
        _n = int(metrics.get(f"cb_decisions_{_s}") or 0)
        _cb_mon[f"cb_decisions_{_s}"] = _n
        for _k in ("gate_v1_pass", "gate_v2_pass",
                   "guard_masked", "search_queries",
                   "search_applied"):
            _cb_mon[f"cb_{_k}_{_s}"] = int(
                metrics.get(f"cb_{_k}_{_s}") or 0)
        for _k, _rk in (("gate_v1_pass", "cb_gate_v1_rate"),
                        ("gate_v2_pass", "cb_gate_v2_rate"),
                        ("guard_masked", "cb_guard_rate")):
            _cb_mon[f"{_rk}_{_s}"] = (
                round(_cb_mon[f"cb_{_k}_{_s}"] / _n, 4)
                if _n else None)
        _dn = int(metrics.get(
            f"cb_search_root_distinct_n_{_s}") or 0)
        _cb_mon[f"cb_search_root_distinct_{_s}"] = (
            round(float(metrics.get(
                f"cb_search_root_distinct_sum_{_s}") or 0.0)
                / _dn, 3) if _dn else None)
        for _cls in ("weak", "strong"):
            for _k in ("decisions", "gate_v1_pass",
                       "gate_v2_pass", "gate_v2only"):
                _cb_mon[f"cb_{_k}_{_s}_{_cls}"] = int(
                    metrics.get(f"cb_{_k}_{_s}_{_cls}") or 0)
        for _b in ("t35", "t68", "t9p"):
            for _k in ("decisions", "gate_v1_pass",
                       "gate_v2_pass"):
                _cb_mon[f"cb_{_k}_{_s}_{_b}"] = int(
                    metrics.get(f"cb_{_k}_{_s}_{_b}") or 0)
        _cb_mon[f"cb_gate_v2only_{_s}"] = int(
            metrics.get(f"cb_gate_v2only_{_s}") or 0)
    # Step359：配對 uplift（同決策集 v2-v1，成立判準主軸）、
    # 率加權預期 queries（弱率/強率加權通過數，防低估
    # cap 撞頂）、cap_hit 護欄、三門檻與 V 校準旁證。
    # lo 分層為自評 V，標籤劣佔比只作臂內描述不跨臂判劑量。
    _lo_n = _cb_mon.get("cb_decisions_lo") or 0
    _cb_mon["cb_lo_uplift_pp"] = (
        round(100.0 * (_cb_mon["cb_gate_v2_pass_lo"]
                       - _cb_mon["cb_gate_v1_pass_lo"])
              / _lo_n, 2) if _lo_n else None)
    _cb_mon["cb_lo_v2only_share"] = (
        round(_cb_mon["cb_gate_v2only_lo"] / _lo_n, 4)
        if _lo_n else None)
    for _tag in ("v1", "v2"):
        _exp = sum(
            _cb_mon[f"cb_gate_{_tag}_pass_{_s}_{_cls}"]
            * (_sd_weak_rate if _cls == "weak"
               else _sd_strong_rate)
            for _s in ("lo", "mid", "hi")
            for _cls in ("weak", "strong"))
        _cb_mon[f"cb_expected_queries_{_tag}"] = round(_exp, 1)
    _cb_mon["cb_expected_queries_ratio"] = (
        round(_cb_mon["cb_expected_queries_v2"]
              / _cb_mon["cb_expected_queries_v1"], 3)
        if _cb_mon["cb_expected_queries_v1"] > 0 else None)
    _cb_mon["cb_cap_hit"] = int(
        int(metrics.get("search_distill_queries") or 0)
        >= max(1, int(search_distill_max or 0)))
    for _tn in ("m04", "m05", "m06"):
        _cb_mon[f"cb_applied_v_lt_{_tn}"] = int(
            metrics.get(f"cb_applied_v_lt_{_tn}") or 0)
    _vn = int(metrics.get("cb_value_n") or 0)
    _cb_mon["cb_value_mean"] = (
        round(float(metrics.get("cb_value_sum") or 0.0)
              / _vn, 4) if _vn else None)
    _cb_mon["cb_value_boundary_share"] = (
        round(int(metrics.get("cb_value_boundary_n") or 0)
              / _vn, 4) if _vn else None)
    _cb_mon.update(aggregate_evolution_instrument(metrics))
    _cb_mon.update(aggregate_evo_quality(metrics))
    _cb_mon.update(aggregate_alias_probe(metrics))
    if alias_probe_persist and collect_training:
        _alias_block = {
            k: v for k, v in metrics.items()
            if k.startswith("alias2_")}
        _alias_cum, _update_error, _alias_meta = \
            update_alias_probe_cumulative(
                _alias_block, base_dir=base_dir,
                total_steps=total_steps)
        _cb_mon["alias_cum_first_total_steps"] = \
            _alias_meta.get("first_total_steps")
        _cb_mon["alias_cum_last_total_steps"] = \
            _alias_meta.get("last_total_steps")
        for _k, _v in aggregate_alias_probe(
                _alias_cum).items():
            _cb_mon["alias_cum_" + _k[len("alias_"):]] = _v
        _errors = [e for e in (
            _alias_cum_error, _update_error) if e]
        if _errors:
            _cb_mon["alias_cum_error"] = "；".join(_errors)
    mon = {"entropy": round(metrics["entropy_sum"]/metrics["entropy_n"],4) if metrics["entropy_n"] else None,
           "pp_utilization": round(metrics["pp_util_sum"]/metrics["pp_util_n"],4) if metrics["pp_util_n"] else None,
           "avg_end_turn": round(sum(metrics["end_turns"])/len(metrics["end_turns"]),2) if metrics["end_turns"] else None,
           "pass_with_play_rate": round(metrics["pass_with_play"]/metrics["decisions"],4) if metrics["decisions"] else None,
           "full_pp_pass_rate": round(metrics["full_pp_pass"]/metrics["decisions"],4) if metrics["decisions"] else None,
           "avg_aggression": round(metrics["aggression_sum"]/metrics["aggression_n"],4) if metrics["aggression_n"] else None,
           "face_damage_per_game": round(metrics["face_damage"]/len(metrics["end_turns"]),2) if metrics["end_turns"] else None,
           "lethal_opportunities": metrics["lethal_opportunities"],
           "lethal_taken": metrics["lethal_taken"],
           "lethal_missed": metrics["lethal_missed"],
           "two_turn_windows": metrics["two_turn_windows"],
           "two_turn_progress": metrics["two_turn_progress"],
           "two_turn_missed": metrics["two_turn_missed"],
           "opp_model_bonus_avg": round(metrics["opp_bonus_sum"]/metrics["opp_bonus_n"],5) if metrics["opp_bonus_n"] else None,
           "opp_lethal_prob_avg": round(metrics["opp_lethal_prob_sum"]/metrics["opp_lethal_prob_n"],4) if metrics.get("opp_lethal_prob_n") else None,
           "opp_lethal_curve_avg": round(metrics.get("opp_lethal_curve_sum",0.0)/metrics["opp_lethal_prob_n"],4) if metrics.get("opp_lethal_prob_n") else None,
           "idle_pass_state_rate": round(metrics.get("idle_pass_states",0)/metrics["decisions"],4) if metrics["decisions"] else None,
           "first_decisions": metrics.get("first_decisions",0),
           "second_decisions": metrics.get("second_decisions",0),
           "extra_pp_actions": metrics.get("extra_pp_actions",0),
           "extra_pp_end_unused": metrics.get("extra_pp_end_unused",0),
           "teacher_queries": metrics.get("teacher_queries",0),
           "teacher_corrections": metrics.get("teacher_corrections",0),
           "teacher_correction_rate": teacher_correction_rate(total_steps),
           "teacher_general_queries": metrics.get("teacher_general_queries",0),
           "teacher_disagreements": metrics.get("teacher_disagreements",0),
           "teacher_distill_rate": teacher_exit_doses(
               total_steps,
               teacher_exit_scale(
                   metrics.get("teacher_general_disagreements", 0),
                   metrics.get("teacher_general_queries", 0)),
               search_base_rate=search_distill_rate
               )["general_rate"],
           "teacher_exit_knob": int(TEACHER_EXIT_KNOB > 0),
           "self_ce_coef": SELF_CE_COEF,
           **__import__("module_4_brain").cross_attn_monitor_stats(),
           "ext_ce_coef": PI_DISTILL_COEF,
           "pi_src_ext_rate": round(
               metrics.get("pi_src_ext_n", 0)
               / metrics["decisions"], 4)
           if metrics.get("decisions") else None,
           "teacher_general_rate": round(teacher_exit_doses(
               total_steps,
               teacher_exit_scale(
                   metrics.get("teacher_general_disagreements", 0),
                   metrics.get("teacher_general_queries", 0)),
               search_base_rate=search_distill_rate
               )["general_rate"], 4),
           "teacher_search_label_rate": round(
               teacher_exit_doses(
                   total_steps,
                   search_base_rate=search_distill_rate
               )["search_rate"], 4),
           "teacher_search_supplement": round(
               teacher_exit_doses(
                   total_steps,
                   search_base_rate=search_distill_rate
               )["search_supplement"], 4),
           "teacher_supplement_scale": round(
               teacher_exit_doses(
                   total_steps,
                   search_base_rate=search_distill_rate
               )["supplement_scale"], 4),
           "teacher_general_disagreements": metrics.get("teacher_general_disagreements",0),
           "teacher_disagreement_rate": (
               round(metrics["teacher_general_disagreements"]
                     / metrics["teacher_general_queries"], 4)
               if metrics.get("teacher_general_queries") else None),
           "teacher_exit_scale": teacher_exit_scale(
               metrics.get("teacher_general_disagreements", 0),
               metrics.get("teacher_general_queries", 0)),
           "teacher_corrections_face": metrics.get(
               "teacher_corrections_face", 0),
           "teacher_corrections_pass": metrics.get(
               "teacher_corrections_pass", 0),
           "teacher_corrections_general": metrics.get(
               "teacher_corrections_general", 0),
           # 糾正三拆率（每決策，跨臂劑量比較口徑；
           # 512 劑量檢查與 PP 浪費跨臂比較扣此差）
           **{f"teacher_corrections_{_s}_rate": (
               round(metrics.get(
                   f"teacher_corrections_{_s}", 0)
                   / metrics["decisions"], 5)
               if metrics.get("decisions") else None)
              for _s in ("face", "pass", "general")},
           "faith_games": metrics.get("faith_games",0),
           "faith_peak_avg": (round(metrics.get("faith_peak_sum",0)/metrics["faith_games"],2) if metrics.get("faith_games") else None),
           "faith_peak_ge5_rate": (round(metrics.get("faith_peak_ge5",0)/metrics["faith_games"],4) if metrics.get("faith_games") else None),
           "faith_peak_ge10_rate": (round(metrics.get("faith_peak_ge10",0)/metrics["faith_games"],4) if metrics.get("faith_games") else None),
           "faith_completions": metrics.get("faith_completions",0),
           "faith_completions_per_game": (round(metrics.get("faith_completions",0)/metrics["faith_games"],3) if metrics.get("faith_games") else None),
           "faith_liantosi_plays_ge9": metrics.get("faith_liantosi_plays_ge9",0),
           "faith_liantosi_first_own_amulet_rate": (round(metrics.get("faith_liantosi_first_own_amulet",0)/metrics["faith_liantosi_plays_ge9"],4) if metrics.get("faith_liantosi_plays_ge9") else None),
           "pp_end_turns": metrics.get("pp_end_turns",0),
           "pp_waste_end": metrics.get("pp_waste_end",0),
           "pp_waste_rate": (round(metrics.get("pp_waste_end",0)/metrics["pp_end_turns"],4) if metrics.get("pp_end_turns") else None),
           "pp_waste_avg_pp": (round(metrics.get("pp_waste_pp_sum",0.0)/metrics["pp_waste_end"],2) if metrics.get("pp_waste_end") else None),
           **_cb_mon,
           "search_distill_queries": metrics.get("search_distill_queries",0),
           "search_distill_mix": SEARCH_DISTILL_MIX,
           "search_distill_mult": SEARCH_DISTILL_MULT,
           "search_evo_mult": SEARCH_EVO_MULT,
           "evo_order_relabel": EVO_ORDER_RELABEL,
           "evo_order_events": metrics.get("evo_order_events",0),
           "evo_order_relabeled": metrics.get("evo_order_relabeled",0),
           "evo_order_lost_face": metrics.get("evo_order_lost_face",0),
           "order_relabel": ORDER_RELABEL,
           "order_buff_events": metrics.get("order_buff_events",0),
           "order_buff_relabeled": metrics.get("order_buff_relabeled",0),
           "order_buff_gain": metrics.get("order_buff_gain",0),
           "order_setup_events": metrics.get("order_setup_events",0),
           "order_setup_relabeled": metrics.get("order_setup_relabeled",0),
           "order_setup_amulet_events": metrics.get("order_setup_amulet_events",0),
           "order_setup_emblem_events": metrics.get("order_setup_emblem_events",0),
           "order_setup_spellboost_events": metrics.get("order_setup_spellboost_events",0),
           "card_id_enabled": _card_enabled,
           "card_id_unknown_rate": _card_unknown,
           "card_id_residual_median": None,
           "search_distill_evo_eligible": metrics.get(
               "search_distill_evo_eligible",0),
           "search_distill_evo_gate_blocked": metrics.get(
               "search_distill_evo_gate_blocked",0),
           "search_distill_evo_queries": metrics.get(
               "search_distill_evo_queries",0),
           "search_distill_evo_applied": metrics.get(
               "search_distill_evo_applied",0),
           "search_distill_evo_changed": metrics.get(
               "search_distill_evo_changed",0),
           "search_distill_fpu_mode": (
               os.environ.get("SV_FPU_MODE") or "flat"),
           "search_sh_enabled": metrics.get(
               "search_sh_enabled", 0),
           "search_leaf_batch": metrics.get(
               "search_leaf_batch", 0),
           **{f"search_{_k}": (
               round(metrics.get(f"search_{_k}_sum", 0.0)
                     / metrics["search_instrument_n"], 3)
               if metrics.get("search_instrument_n") else None)
              for _k in ("sh_m", "sh_overlap", "sh_top1_rate",
                         "root_legal", "root_distinct",
                         "root_max_n", "pi_argmax_visits",
                         "pi_entropy", "eval_calls",
                         "eval_states", "eval_batch_max")},
           "explore_temperature": EXPLORE_TEMPERATURE,
           "lethal_pi_eps": LETHAL_PI_EPS,
           "search_distill_rate": round(teacher_exit_doses(
               total_steps,
               search_base_rate=search_distill_rate
           )["search_rate"], 4),
           "search_distill_applied": metrics.get("search_distill_applied",0),
           "search_distill_changed": metrics.get("search_distill_changed",0),
           "search_distill_failed": metrics.get("search_distill_failed",0),
           "search_distill_sims": metrics.get("search_distill_sims",0),
           "search_distill_ms": round(metrics.get("search_distill_ms",0.0),1),
           "search_distill_weak_queries": metrics.get("search_distill_weak_queries",0),
           "search_distill_weak_applied": metrics.get("search_distill_weak_applied",0),
           "search_distill_weak_ms": round(metrics.get("search_distill_weak_ms",0.0),1),
           "search_distill_strong_queries": metrics.get("search_distill_strong_queries",0),
           "search_distill_strong_applied": metrics.get("search_distill_strong_applied",0),
           "search_distill_strong_ms": round(metrics.get("search_distill_strong_ms",0.0),1),
           "search_distill_by_slug": dict(sorted(
               (metrics.get("search_distill_by_slug") or {}).items())),
           "search_distill_empty_pi": metrics.get("search_distill_empty_pi",0),
           "search_distill_failed_by_type": dict(sorted(
               (metrics.get("search_distill_failed_by_type") or {}).items())),
           "search_distill_weak_share_est": round(_weak_share_est,4),
           "search_distill_weak_rate": round(_sd_weak_rate,4),
           "search_distill_strong_rate": round(_sd_strong_rate,4),
           "fusion_actions": metrics.get("fusion_actions",0),
           "wasteful_fusions_masked": metrics.get(
               "wasteful_fusions_masked",0),
           "wasteful_evolutions_masked": metrics.get(
               "wasteful_evolutions_masked",0),
           "fusion_adjust_avg": round(
               metrics.get("fusion_adjust_sum",0.0)
               / metrics["fusion_adjust_n"],5)
               if metrics.get("fusion_adjust_n") else None,
           "evolution_actions": metrics.get(
               "evolution_actions",0),
           "evolution_wasteful": metrics.get(
               "evolution_wasteful",0),
           "wasteful_evolutions_masked": metrics.get(
               "wasteful_evolutions_masked",0),
           "evolution_adjust_avg": round(
               metrics.get("evolution_adjust_sum",0.0)
               / metrics["evolution_adjust_n"],5)
               if metrics.get("evolution_adjust_n") else None,
           "evolution_face_gain_avg": round(
               metrics.get("evolution_face_gain_sum",0)
               / metrics["evolution_adjust_n"],3)
               if metrics.get("evolution_adjust_n") else None,
           "osfp_games": metrics.get("osfp_games", 0),
           "osfp_historical_decisions": metrics.get(
               "osfp_historical_decisions", 0),
           "osfp_pool_size": len(_opp_evals),
           "osfp_current_wins": metrics.get(
               "osfp_current_wins", 0),
           "osfp_current_losses": metrics.get(
               "osfp_current_losses", 0),
           "osfp_current_draws": metrics.get(
               "osfp_current_draws", 0),
           "osfp_frozen": int(
               os.environ.get("SV_OSFP_FREEZE_POOL") == "1"),
           "diag_threat_n": metrics.get("diag_threat_n",0),
           "value_mix_applied": metrics.get("value_mix_applied",0),
           "value_mix_root_abs_avg": (
               round(metrics.get("value_mix_root_abs_sum",0.0)
                     / metrics["value_mix_applied"],4)
               if metrics.get("value_mix_applied") else None),
           "value_mix_shift_avg": (
               round(metrics.get("value_mix_shift_sum",0.0)
                     / metrics["value_mix_applied"],4)
               if metrics.get("value_mix_applied") else None),
           "guard": guard, "total_steps": total_steps,
           "vs_heuristic_winrate": None}  # 無現成對照局，不捏造
    _completed = sum(1 for r in results if r is not None)
    return {"results": results, "samples": samples,
            "sample_weights": sample_weights,
            "sample_weak_flags": sample_weak_flags,
            "metrics": mon, "stopped": bool(_stopped[0]),
            "completed_games": _completed,
            "abandoned_games": len(results) - _completed,
            "avg_batch_size": round(avg, 2), **stats}


def make_model_greedy_policy(db, evaluator,
                             opp_prior_cards=None):
    """單局模型貪婪 policy（現場推演展示用，batch=1）。

    線LE255：有已證明斬殺線優先選斬殺首招；否則若
    兩回合斬殺窗口存在，選推進窗口的動作（打臉/鋪場/
    直傷），其餘維持模型貪婪。
    """
    stats = {"decisions": 0, "forced_play": 0,
             "end_margin_sum": 0.0}
    def policy(env, player):
        try:
            from lethal import (assess_two_turn_action,
                                maybe_lethal_line,
                                two_turn_lethal_plan)
            line = maybe_lethal_line(env, side=player)
            if line:
                return int(line[0])
            from lethal import lethal_estimate
            _est = lethal_estimate(env, side=player, fast=True)
            _upper = (_est["potential"]
                      + sum(max(0, int(f.atk)) for f in
                            env.boards[player][:5] if f.hp > 0)
                      + sum(max(0, int(c.get("atk", 0) or 0))
                            for c in env.hands[player][:9]
                            if isinstance(c, dict)))
            plan = (two_turn_lethal_plan(env, side=player)
                    if _upper >= env.hp[1 - player]
                    else {"feasible": False})
            if plan["feasible"]:
                mask = np.asarray(env.get_legal_mask())
                best, best_key = None, None
                for a in range(len(mask)):
                    if mask[a] <= 0 or a in (158, 159):
                        continue
                    assess = assess_two_turn_action(
                        env, a, side=player, plan=plan)
                    if not assess["progress"]:
                        continue
                    key = (assess["damage_dealt"]
                           + assess["setup_gain"], -a)
                    if best_key is None or key > best_key:
                        best, best_key = a, key
                if best is not None:
                    return int(best)
        except Exception:
            pass
        # 線LM255 推演防守：被斬機率高且有動作能明顯降低
        # （解場/鋪守護/回復）時優先防守，不送斬窗口。
        try:
            from opponent_model import (
                opponent_lethal_probability)
            _risk = opponent_lethal_probability(
                env, player, opp_prior_cards)
            if _risk["probability"] >= 0.7 or _risk.get(
                    "probability_horizon", 0.0) >= 0.9:
                _mask = np.asarray(env.get_legal_mask())
                _best, _best_key = None, None
                for _a in range(len(_mask)):
                    if _mask[_a] <= 0 or _a in (158, 159):
                        continue
                    _child = env.clone()
                    if not _child.step(_a):
                        continue
                    if _child.done and _child.winner == player:
                        return int(_a)
                    _after = opponent_lethal_probability(
                        _child, player, opp_prior_cards)
                    _drop = (_risk["probability"]
                             - _after["probability"]) + 0.5 * (
                        _risk.get("probability_horizon", 0.0)
                        - _after.get("probability_horizon", 0.0))
                    _margin = (_risk["expected_damage"]
                               - _after["expected_damage"])
                    _key = (_drop, _margin, -_a)
                    if _best_key is None or _key > _best_key:
                        _best, _best_key = _a, _key
                if _best is not None and (
                        _best_key[0] >= 0.2
                        or _best_key[1] >= 3):
                    return int(_best)
        except Exception:
            pass
        mask = np.asarray(env.get_legal_mask())
        mask = mask_wasteful_evolutions(
            env, player, mask_wasteful_fusions(
                env, player, np.asarray(env.get_legal_mask())))
        logits, _ = evaluator([env.encode_structured_state(db)])
        try:
            _ht = _hand_type_names(env.hands[player])
        except Exception:
            _ht = None
        _idle = idle_pass_state(env, player, mask)
        # Step359 forced-play 儀器（metrics-only）：bench
        # guard=1 絕對遮 END，量 END 為 argmax 且勝最佳
        # meaningful >3.75（訓練 guard 0.25 會放行）卻被
        # 強制改招的佔比，判讀歸因旁證、不改選招。
        try:
            _scores = np.asarray(logits[0], dtype=np.float64)
            _acts = meaningful_actions(mask, _ht)
            stats["decisions"] += 1
            if _acts and len(mask) > END_TURN_ACTION \
                    and mask[END_TURN_ACTION] > 0:
                _margin = float(
                    _scores[END_TURN_ACTION]
                    - max(_scores[a] for a in _acts))
                stats["end_margin_sum"] += _margin
                if _margin > 3.75 and guard_masks_end(
                        logits[0], mask, guard=1.0,
                        idle_pass=_idle, hand_types=_ht):
                    stats["forced_play"] += 1
        except Exception:
            pass
        return choose_model_action(
            logits[0], mask, idle_pass=_idle,
            hand_types=_ht)
    policy.forced_play_stats = stats
    return policy


# ------------------------------------------------------------------
# 沙盒回饋訓練 buffer（有上限、原子寫入）
# ------------------------------------------------------------------

def buffer_path(base_dir=None) -> str:
    base = str(base_dir) if base_dir else _CONFIG_BASE_DIR
    return os.path.join(base, BUFFER_REL)


def _samples_to_arrays(samples):
    # 線D36：型別守衛（轉陣列後型別資訊遺失，原
    # act=1.9 截斷成 1 使 AWR 強化錯動作、act/target/
    # pi/state 的 bool 與字串數字靜默捏造入 buffer）。
    # 形狀/值域仍由 _validate_arrays 把關。
    def _num_array(value, shape, label):
        if value is None or isinstance(value, (str, bytes, dict)):
            raise ValueError(f"訓練樣本 {label} 型別不符")
        arr = np.asarray(value)
        if arr.dtype.kind not in "iuf" or arr.shape != shape:
            raise ValueError(f"訓練樣本 {label} 形狀/型別不符")
        return arr
    for s in samples:
        if not isinstance(s, (tuple, list)) or len(s) not in (3, 4, 5) \
                or not isinstance(s[0], (tuple, list)) \
                or len(s[0]) not in (4, 5):
            raise ValueError("訓練樣本結構不符")
        for _i, _shape in enumerate(_STATE_SHAPES):
            _num_array(s[0][_i], _shape, f"state[{_i}]")
        if len(s[0]) == 5:
            _ids = np.asarray(s[0][4])
            if _ids.shape != (19,) or _ids.dtype.kind not in "iu":
                raise ValueError("訓練樣本 card_ids 須為 (19,) 整數")
        _num_array(s[1], (_ACTION_SIZE,), "pi")
        if isinstance(s[2], bool) or not isinstance(
                s[2], (int, float, np.integer, np.floating)):
            raise ValueError("訓練樣本 target 型別不符")
        if len(s) > 3 and (isinstance(s[3], bool)
                           or not isinstance(
                               s[3], (int, np.integer))):
            raise ValueError("訓練樣本 act 須為整數動作索引")
        if len(s) > 4 and (isinstance(s[4], bool)
                           or not isinstance(
                               s[4], (int, np.integer))
                           or int(s[4]) not in (0, 1)):
            raise ValueError("訓練樣本 pi_src 須為 0/1")
    g = np.asarray([s[0][0] for s in samples], dtype=np.float16)
    hand = np.asarray([s[0][1] for s in samples], dtype=np.float16)
    my_b = np.asarray([s[0][2] for s in samples], dtype=np.float16)
    opp_b = np.asarray([s[0][3] for s in samples], dtype=np.float16)
    pi = np.asarray([s[1] for s in samples], dtype=np.float16)
    target = np.asarray([s[2] for s in samples], dtype=np.float32)
    # 線B28：act=實際執行動作；舊三元組樣本以 argmax(pi)
    # 合成（相容既有呼叫端/舊 buffer）。
    act = np.asarray([
        int(s[3]) if len(s) > 3 else int(np.argmax(s[1]))
        for s in samples], dtype=np.int16)
    # Step357：card_ids 19 int16 真值入 buffer；舊 4 元組
    # 樣本 present 槽合成 unknown、空格 pad。
    def _ids_of(s):
        if len(s[0]) == 5:
            return np.asarray(s[0][4], dtype=np.int16)
        ids = np.zeros(19, dtype=np.int16)
        present = np.concatenate([
            np.abs(np.asarray(s[0][1])).sum(-1) > 1e-6,
            np.abs(np.asarray(s[0][2])).sum(-1) > 1e-6,
            np.abs(np.asarray(s[0][3])).sum(-1) > 1e-6])
        ids[present] = 1
        return ids
    card_ids = np.asarray([_ids_of(s) for s in samples],
                          dtype=np.int16)
    pi_src = np.asarray([
        int(s[4]) if len(s) > 4 else 0
        for s in samples], dtype=np.int8)
    return {"g": g, "hand": hand, "my_b": my_b, "opp_b": opp_b,
            "pi": pi, "target": target, "act": act,
            "card_ids": card_ids, "pi_src": pi_src}


def _validate_arrays(arrays) -> bool:
    # 線C17 buffer 二輪：形狀須精確（target (n,1) 原放行，
    # 後續 concat/載入才爆）、n>0、值域須合生產端契約——
    # target=training_value_target ∈{-1,+1}、pi=masked softmax
    # （每列總和≈1、單值<=1；float16 存儲容差 0.02）、
    # 狀態特徵皆正規化量級（|x|<=100 寬鬆上限）。原只驗
    # 有限性，target=1e30/pi 總和 100 的損壞樣本可入
    # buffer，訓練時 value loss 爆炸整輪中止。
    try:
        n = len(arrays["target"])
        if n <= 0:
            return False
        if not (
            arrays["target"].shape == (n,)
            and arrays["g"].shape == (n,) + _STATE_SHAPES[0]
            and arrays["hand"].shape == (n,) + _STATE_SHAPES[1]
            and arrays["my_b"].shape == (n,) + _STATE_SHAPES[2]
            and arrays["opp_b"].shape == (n,) + _STATE_SHAPES[3]
            and arrays["pi"].shape == (n, _ACTION_SIZE)
            and np.asarray(arrays.get("card_ids")).shape
            == (n, 19)):
            return False
        _cids = np.asarray(arrays["card_ids"])
        if _cids.dtype.kind not in "iu" or (_cids < 0).any() \
                or (_cids >= 32767).any():
            return False
        # 線AX254：dtype 型別守衛——load 路徑原只驗值域，
        # bool/str/complex 陣列經 astype 靜默捏造（complex
        # 丟虛部、字串數字解析、bool act 變 0/1 動作），
        # 繞過線D36 寫入端型別守衛（act float64 舊檔相容
        # 線B26 dtype 正規化，整數值由下方 floor 檢查）。
        for _k in ("g", "hand", "my_b", "opp_b", "pi", "target"):
            if np.asarray(arrays[_k]).dtype.kind not in "iuf":
                return False
        if "act" in arrays and np.asarray(
                arrays["act"]).dtype.kind not in "iuf":
            return False
        if "pi_src" in arrays:
            _src = np.asarray(arrays["pi_src"])
            if _src.shape != (n,) or _src.dtype.kind not in "iu" \
                    or ((_src != 0) & (_src != 1)).any():
                return False
        # 線LS255：原全陣列 astype(float32) 複製（65536
        # 筆約 192MB、實測 validate 539ms/次，append/load
        # 每輪多次）。檢查皆可在原 dtype 進行：有限性/
        # 值域比較對 float16 值逐值相同，pi 列和以
        # dtype=float32 累加同原精度，不複製全陣列。
        f = {k: arrays[k] for k in
             ("g", "hand", "my_b", "opp_b", "pi", "target")}
        # 線B28：act（若有）須為合法動作索引且非保留槽
        # 159；pi 保留槽質量須為 0（原 pi[159]=1 可入
        # buffer，AWR 強化永遠非法的保留動作）。
        if "act" in arrays:
            _act = np.asarray(arrays["act"], dtype=np.float64)
            if _act.shape != (n,) or not np.isfinite(_act).all() \
                    or (_act != np.floor(_act)).any() \
                    or (_act < 0).any() \
                    or (_act >= _ACTION_SIZE).any() \
                    or (_act == 159).any():
                return False
        return bool(
            all(np.isfinite(v).all() for v in f.values())
            and (np.abs(f["target"]) <= 1.0001).all()
            and (f["pi"][:, 159] == 0).all()
            and (f["pi"] >= 0).all() and (f["pi"] <= 1.0001).all()
            and (np.abs(f["pi"].sum(axis=1, dtype=np.float32)
                        - 1.0) <= 0.02).all()
            and all((np.abs(f[k]) <= 100.0).all()
                    for k in ("g", "hand", "my_b", "opp_b")))
    except Exception:
        return False


def _sanitize_cumulative(value, fallback: int) -> int:
    """cumulative_added 防呆：非數值/負值/非有限回 fallback
    （現存樣本數），避免損壞 meta 使 append 拋錯卡死或
    訓練門檻永遠達不到。"""
    # 線AX254：bool/字串數字原解析捏造累積數（"999999"
    # 灌水繞過 512 門檻、True 變 1），與全檔嚴格型別
    # 慣例不一致；天文數字（1e30）亦視同損壞回 fallback。
    v = _strict_float(value)
    if v is None or not math.isfinite(v) or v < 0 \
            or v > 10 ** 15:
        return max(0, int(fallback))
    return int(v)


def load_buffer_arrays(base_dir=None, path=None):
    """讀 buffer 原始陣列+metadata；缺檔/損壞/schema 不符回 None。"""
    target = str(path) if path else buffer_path(base_dir)
    if not os.path.exists(target):
        return None
    try:
        with np.load(target, allow_pickle=False) as data:
            # 線B33：先驗 target 筆數再載大陣列——超
            # BUFFER_MAX_SAMPLES 的手改/損壞 buffer 原全量
            # 載入（違有界原則、load_training 全回傳）。
            _t = data["target"]
            if _t.ndim != 1 or not (0 < len(_t)
                                    <= BUFFER_MAX_SAMPLES):
                return None
            arrays = {key: data[key] for key in
                      ("g", "hand", "my_b", "opp_b", "pi",
                       "target", "card_ids")}
            if "act" in data.files:
                arrays["act"] = data["act"]
            if "pi_src" in data.files:
                arrays["pi_src"] = data["pi_src"]
            _meta_raw = str(data["meta"].item())
            if len(_meta_raw) > 1048576:
                return None
            meta = json.loads(_meta_raw)
        # 線B26：schema 原 int() 截斷，2.9/"2" 亦被當 schema2
        # 讀入（未來格式誤讀）；只接受整數值 BUFFER_SCHEMA。
        _schema = meta.get("schema") if isinstance(meta, dict) else None
        if not isinstance(meta, dict) or isinstance(_schema, bool) \
                or not isinstance(_schema, (int, float)) \
                or _schema != BUFFER_SCHEMA:
            return None
        if not _validate_arrays(arrays):
            return None
        # 線B26：dtype 正規化（手改/舊工具寫入 float64 時，
        # append concat 後整檔永久膨脹約 4 倍）；值域已驗證，
        # 轉 float16 不溢位。
        arrays = {k: arrays[k].astype(
            np.int8 if k == "pi_src" else
            np.int16 if k in ("act", "card_ids") else
            np.float32 if k == "target" else np.float16)
            for k in arrays}
        if "pi_src" not in arrays:
            # 舊 buffer 無來源旗標：全視為自我片（開臂
            # 隔離後新樣本全帶旗標，見 SELF_CE_COEF 註）
            arrays["pi_src"] = np.zeros(
                len(arrays["target"]), dtype=np.int8)
        # 線B28：舊 buffer 無 act，以 argmax(pi) 合成，
        # append 後新舊樣本皆有實際/推定動作欄位。
        if "act" not in arrays:
            arrays["act"] = np.argmax(
                arrays["pi"], axis=1).astype(np.int16)
        # 線C17：meta 計數欄位正規化（損壞值不傳給
        # append/train 的 int() 轉換卡死整條管線）
        meta = dict(meta)
        # 線B26：cumulative 不得小於現存樣本（原 append 後
        # 仍落後 total，門檻判定靠 train 端 max 補救不一致）
        meta["cumulative_added"] = max(
            len(arrays["target"]),
            _sanitize_cumulative(
                meta.get("cumulative_added"),
                len(arrays["target"])))
        meta["samples"] = int(len(arrays["target"]))
        return arrays, meta
    except Exception:
        return None


def append_training_samples(samples, base_dir=None, path=None,
                            metadata=None,
                            max_samples=BUFFER_MAX_SAMPLES,
                            rng=None) -> dict:
    """抽樣存入沙盒訓練樣本（保留最新 max_samples 筆）。

    samples 為 [(state_tuple, pi, target)]。呼叫端已抽樣
    至每輪上限時直接存；本函式再以 max_samples 截斷總量。
    原子寫入（tmp + os.replace），失敗回 ok=False 明示。
    """
    info = {"ok": True, "path": str(path) if path
            else buffer_path(base_dir),
            "added": 0, "total": 0, "error": None,
            "warning": None}
    if isinstance(samples, (str, bytes, dict)):
        # 線B33：字串/dict 原逐字/逐鍵當樣本，錯誤訊息
        # 誤導且 dict 值樣本靜默遺失；明示拒絕。
        info.update({"ok": False,
                     "error": "samples 須為樣本序列"})
        return info
    try:
        # 線B26：samples 非 iterable 原在 try 外崩潰呼叫端
        samples = list(samples or [])
    except Exception as e:
        info.update({"ok": False, "error": str(e)})
        return info
    if not samples:
        existing = load_buffer_arrays(base_dir, path)
        info["total"] = len(existing[0]["target"]) if existing else 0
        if existing is None and os.path.exists(info["path"]):
            # 線B26：空 append 遇損壞 buffer 原 ok 無警示，
            # 呼叫端誤以為 buffer 健康（total=0）
            info["warning"] = ("既有 buffer 無法讀取"
                               "（損壞或 schema 不符）")
        return info
    # 線B33：cap 先算（bool/字串原變 cap=1/2，整批
    # 樣本被截到剩 1 筆還回 ok）；壞值回預設。
    try:
        _cap_f = (float(BUFFER_MAX_SAMPLES)
                  if max_samples is None
                  or isinstance(max_samples, (bool, str, bytes))
                  else float(max_samples))
    except (TypeError, ValueError):
        _cap_f = float(BUFFER_MAX_SAMPLES)
    cap = (BUFFER_MAX_SAMPLES if not math.isfinite(_cap_f)
           else max(1, min(BUFFER_MAX_SAMPLES, int(_cap_f))))
    _n_offered = len(samples)
    _n_retained = min(_n_offered, cap)
    if _n_offered > cap:
        # 超 cap 的新樣本頭部注定被截斷：先截再轉陣列
        # （原全量轉換），且 added/cumulative 只計實際
        # 保留筆數（原全計，灌水繞過 512 訓練門檻）。
        samples = samples[-cap:]
        info["warning"] = (
            f"樣本 {_n_offered} 筆超過上限 {cap}，"
            f"僅保留最新 {_n_retained} 筆")
    try:
        new_arrays = _samples_to_arrays(samples)
        if not _validate_arrays(new_arrays):
            raise ValueError("訓練樣本形狀不符契約")
        existing = load_buffer_arrays(base_dir, path)
        if existing:
            old_arrays, _old_meta = existing
            arrays = {key: np.concatenate(
                [old_arrays[key], new_arrays[key]], axis=0)
                for key in new_arrays}
        else:
            arrays = new_arrays
            if os.path.exists(info["path"]):
                # 線C17：既有 buffer 損壞/schema 不符被覆寫
                # 不得靜默——明示舊樣本未保留
                info["warning"] = (
                    (info["warning"] + "；") if info["warning"]
                    else "") + ("既有 buffer 無法讀取"
                                "（損壞或 schema 不符），"
                                "舊樣本未保留")
        # cap 已於轉換前計算（線B33）；顯式 0/負值夾至 1
        # （線C17），超大值夾 BUFFER_MAX_SAMPLES（線B26）。
        if len(arrays["target"]) > cap:
            arrays = {key: value[-cap:]
                      for key, value in arrays.items()}
        # 線C17：保留欄位後寫，metadata 不得覆寫
        # schema/cumulative_added/samples（原覆寫使
        # buffer 讀不回或訓練門檻被灌水繞過）
        # 線B26：metadata 非 dict/含 set/numpy 純量/bytes key
        # 原 json.dumps 崩潰整批樣本遺失；逐欄正規化，
        # 不可序列化欄位捨棄並警示，樣本照存。
        _meta_in = {}
        _meta_bytes = 0
        if isinstance(metadata, dict):
            for _k, _v in metadata.items():
                if not isinstance(_k, str):
                    continue
                if hasattr(_v, "item") and not isinstance(
                        _v, (str, bytes)):
                    try:
                        _v = _v.item()
                    except Exception:
                        continue
                try:
                    # 線D36：NaN/Inf 原寫入非法 JSON 字面
                    # （同線F29 train state）；捨棄該欄位
                    _enc = json.dumps(_v, ensure_ascii=False,
                                      allow_nan=False)
                except (TypeError, ValueError):
                    continue
                # 線B33：metadata 無大小上限，1M 字元欄位
                # 使 buffer 膨脹 4MB（meta 以 UTF-32 存）；
                # 總量夾 64KB，超量欄位捨棄並警示。
                if _meta_bytes + len(_enc) + len(_k) > 65536:
                    continue
                _meta_bytes += len(_enc) + len(_k)
                _meta_in[_k] = _v
            if len(_meta_in) != len(metadata):
                info["warning"] = (
                    (info["warning"] + "；") if info["warning"]
                    else "") + "metadata 部分欄位不可序列化或超量已捨棄"
        elif metadata is not None:
            info["warning"] = (
                (info["warning"] + "；") if info["warning"]
                else "") + "metadata 非 dict 已忽略"
        meta = {**_meta_in,
                "schema": BUFFER_SCHEMA,
                "cumulative_added": (
                    _sanitize_cumulative(
                        _old_meta.get("cumulative_added"),
                        len(old_arrays["target"]))
                    if existing else 0) + _n_retained,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "samples": int(len(arrays["target"]))}
        _dir = os.path.dirname(os.path.abspath(info["path"]))
        os.makedirs(_dir, exist_ok=True)
        # 線C17：tmp 唯一名（原固定名，併發 append 互踩）
        tmp_path = (info["path"] + f".tmp{os.getpid()}"
                    f".{uuid.uuid4().hex[:8]}.npz")
        try:
            np.savez(
                tmp_path, meta=np.asarray(json.dumps(
                    meta, ensure_ascii=False)),
                **arrays)
            os.replace(tmp_path, info["path"])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        info["added"] = _n_retained
        info["total"] = int(len(arrays["target"]))
        return info
    except Exception as e:
        info.update({"ok": False, "error": str(e)})
        return info


def load_training_samples(base_dir=None, path=None, limit=None,
                          rng=None) -> tuple:
    """載入沙盒樣本為訓練格式 [(state_tuple, pi, target, act)]。
    線D36：act=實際執行動作（線B28），原載入端丟棄，
    下游只能以 argmax(pi) 歸因重蹈 B28 錯誤。

    limit 指定時隨機抽樣至多 limit 筆（rng 可注入）。
    回傳 (samples, info)；缺檔/損壞回 ([], info 明示)。
    """
    info = {"path": str(path) if path else buffer_path(base_dir),
            "available": 0, "loaded": 0, "metadata": None,
            "error": None}
    loaded = load_buffer_arrays(base_dir, path)
    if loaded is None:
        info["error"] = "尚無沙盒回饋樣本（先以模型策略跑沙盒）"
        return [], info
    arrays, meta = loaded
    n = len(arrays["target"])
    info["available"] = int(n)
    info["metadata"] = meta
    indices = list(range(n))
    # 線C17：limit 非數值/NaN 原 int() 拋錯未捕捉
    try:
        # 線B33：limit=True/字串原變 1/數字，靜默只載
        # 1 筆誤以為 buffer 只有 1 筆；壞值不限量。
        _limit = (None if limit is None
                  or isinstance(limit, (bool, str, bytes))
                  else int(float(limit)))
    except (TypeError, ValueError, OverflowError):
        _limit = None
    # 線B26：負 limit 原靜默載入 0 筆（誤以為無樣本）；
    # 視同壞值不限量。limit=0 仍明示載入 0 筆。
    if _limit is not None and _limit < 0:
        _limit = None
    if _limit is not None and n > _limit:
        # 線KE255：新近加權抽樣（buffer 時間序，最新樣本
        # 優先），取代均勻 shuffle 使舊策略樣本稀釋新訊號。
        # weighted_sample_indices 對壞 rng 已有防禦（無
        # random 方法回退 random 模組、壞回傳值夾值）。
        indices = weighted_sample_indices(
            recency_weights(n), max(0, _limit), rng=rng)
    samples = []
    for i in indices:
        state = (arrays["g"][i].astype(np.float32),
                 arrays["hand"][i].astype(np.float32),
                 arrays["my_b"][i].astype(np.float32),
                 arrays["opp_b"][i].astype(np.float32),
                 arrays["card_ids"][i].astype(np.int16))
        samples.append((state,
                        arrays["pi"][i].astype(np.float32),
                        float(arrays["target"][i]),
                        int(arrays["act"][i]),
                        int(arrays["pi_src"][i])))
    info["loaded"] = len(samples)
    return samples, info


def sandbox_opponent_entries(state, limit=14) -> list:
    """沙盒高 CR 構築 -> 針對性訓練對手條目（去重由呼叫端）。

    每職業先取第 1 名，再依全體 CR 補滿 limit，確保
    訓練覆蓋各職業冠軍而非只打單一職業強牌。
    線D36 守衛：原 state/agent 非 dict 崩潰、deck_ids
    字串 40 字冒充牌組、cr NaN/bool 排序與回報污染、
    class_id/limit NaN 崩潰、無 id 的 agent 因
    picked_ids={None} 第二輪補不滿。壞條目略過、
    壞數值回退（cr=1500、class_id=0、limit=14）。
    """
    if not isinstance(state, dict):
        return []
    try:
        _limit = (14 if limit is None or isinstance(limit, bool)
                  or isinstance(limit, (str, bytes))
                  else int(float(limit)))
    except (TypeError, ValueError, OverflowError):
        _limit = 14
    if _limit <= 0:
        return []

    def _cr(agent):
        v = agent.get("cr")
        if isinstance(v, bool) or isinstance(v, (str, bytes)):
            return 1500.0
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 1500.0
        return f if math.isfinite(f) else 1500.0

    def _class_id(agent):
        v = agent.get("class_id")
        if isinstance(v, bool) or isinstance(v, (str, bytes)):
            return 0
        try:
            f = float(v or 0)
        except (TypeError, ValueError):
            return 0
        return int(f) if math.isfinite(f) else 0

    def _deck_ids(agent):
        deck = agent.get("deck_ids")
        if not isinstance(deck, (list, tuple)) or len(deck) != 40:
            return None
        out = []
        for cid in deck:
            # card_id 本機格式為字串（module_1），int 亦可；
            # bool/None/容器元素為損壞條目
            if isinstance(cid, bool) or not isinstance(
                    cid, (int, np.integer, str)) \
                    or (isinstance(cid, str) and not cid.strip()):
                return None
            out.append(int(cid) if isinstance(
                cid, np.integer) else cid)
        return out

    agents = []
    raw_agents = state.get("agents")
    if not isinstance(raw_agents, (list, tuple)):
        return []
    for agent in raw_agents:
        if not isinstance(agent, dict):
            continue
        deck = _deck_ids(agent)
        if deck is None:
            continue
        agents.append((agent, deck, _cr(agent),
                       _class_id(agent)))
    if not agents:
        return []
    agents.sort(key=lambda item: item[2], reverse=True)
    picked, picked_idx = [], set()
    seen_classes = set()
    for idx, item in enumerate(agents):  # 第一輪：每職業冠軍
        if item[3] in seen_classes:
            continue
        seen_classes.add(item[3])
        picked.append(item)
        picked_idx.add(idx)
        if len(picked) >= _limit:
            break
    for idx, item in enumerate(agents):  # 第二輪：全體 CR 補滿
        if len(picked) >= _limit:
            break
        if idx in picked_idx:
            continue
        picked.append(item)
        picked_idx.add(idx)
    return [{
        "name": f"沙盒/{a.get('name')}",
        "archetype": a.get("archetype") or a.get("name"),
        "slug": a.get("slug"),
        "deck_ids": deck,
        "weight": 1.0,
        "source": "sandbox",
        "sandbox_cr": round(cr, 1),
        "class_id": cid,
        "fingerprint": a.get("fingerprint"),
    } for a, deck, cr, cid in picked]


def sync_sandbox_after_training(base_dir=None, main_name=None,
                                main_deck_ids=None,
                                cr_retention=0.5,
                                force=False) -> dict:
    """針對性訓練完成後同步沙盒 CR（策略已變，重新定位）。

    權重指紋與沙盒記錄相同且未 force 時不動 CR（避免
    同一模型重複壓縮）；不同時現役 CR 向 1500 壓縮
    （cr = 1500 + (cr-1500)*retention），記錄新指紋與
    主方牌組指紋。無沙盒狀態回 ok=False 明示，不捏造。
    """
    # 線F29：cr_retention 字串/None 原在 try 外崩潰、
    # bool 原捏造不壓縮/全重置；壞值回預設 0.5。
    try:
        _ret = 0.5 if isinstance(cr_retention, bool) \
            or isinstance(cr_retention, (str, bytes)) \
            else float(cr_retention)
    except (TypeError, ValueError):
        _ret = 0.5
    if not math.isfinite(_ret):
        _ret = 0.5
    cr_retention = max(0.0, min(1.0, _ret))
    info = {"ok": False, "synced": False, "reason": None,
            "fingerprint": weights_fingerprint(base_dir=base_dir),
            "previous_fingerprint": None, "agents": 0,
            "cr_retention": cr_retention}
    try:
        from ladder_sandbox import (deck_fingerprint, load_state,
                                    save_state)
        state = load_state(base_dir)
        if state is None or not state.get("agents"):
            info["reason"] = "尚無沙盒狀態，訓練成果待沙盒建立後反映"
            return info
        previous = (state.get("shared_model") or {}).get(
            "fingerprint")
        info["previous_fingerprint"] = previous
        info["agents"] = len(state["agents"])
        if not force and info["fingerprint"] is None:
            info.update({"ok": True,
                         "reason": "無模型權重指紋，沙盒 CR 不壓縮"})
            return info
        if not force and previous is not None \
                and previous == info["fingerprint"]:
            info.update({"ok": True,
                         "reason": "模型指紋未變，沙盒 CR 不重複壓縮"})
            return info
        retention = cr_retention
        for agent in state["agents"]:
            # 線D36：cr=bool 原壓縮成 1000.5、字串/NaN
            # 解析或傳播污染 CR；壞值回退起始分 1500
            _cr_raw = agent.get("cr")
            try:
                cr = (1500.0 if isinstance(_cr_raw, bool)
                      or isinstance(_cr_raw, (str, bytes))
                      else float(_cr_raw or 1500.0))
            except (TypeError, ValueError):
                cr = 1500.0
            if not math.isfinite(cr):
                cr = 1500.0
            agent["cr"] = round(1500.0 + (cr - 1500.0) * retention, 1)
        state["shared_model"] = {
            "fingerprint": info["fingerprint"],
            "previous_fingerprint": previous,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": "targeted_training",
            "main_name": main_name,
            "main_deck_fingerprint": (
                deck_fingerprint(main_deck_ids)
                if main_deck_ids else None),
            "cr_retention": retention,
            "note": "策略已更新，CR 向1500壓縮後以新模型重新定位",
        }
        save_state(state, base_dir)
        info.update({"ok": True, "synced": True,
                     "reason": (f"沙盒 {info['agents']} 名 CR 向 1500 "
                                f"壓縮（保留 {retention:.0%} 偏差），"
                                "以新模型重新定位")})
        return info
    except Exception as e:
        info["reason"] = f"沙盒 CR 同步失敗（不影響訓練）：{e}"
        return info


def train_on_sandbox_buffer(base_dir=None, weights_path=None,
                            steps=None, batch_size=128, lr=SANDBOX_LR,
                            seed=133, force=False) -> dict:
    """Step133 沙盒每輪真的更新權重（舊版只存buffer，
    沙盒跑再久參數不變）。回傳前後指紋/loss/參數變化。"""
    path = weights_path_for(base_dir, weights_path)
    info = {"ok": False, "steps": 0, "loss": None,
            "fingerprint_before": weights_fingerprint(path),
            "fingerprint_after": None, "param_delta": None,
            "error": None}
    loaded = load_buffer_arrays(base_dir)
    if not loaded:
        info["error"] = "尚無沙盒訓練樣本"
        return info
    arrays, _meta = loaded
    _state = load_train_state(base_dir)
    _total = len(arrays["target"])
    # 線B20：狀態/累積計數壞值（字串/NaN/Inf，狀態檔損壞
    # 或手改）原 int() 在 try 外崩潰整輪；安全解析回退。
    def _safe_int(v, default=0):
        # 線F26：bool batch/seed/計數原當 1（batch=1 每步
        # 只看 1 筆、planned 封頂重播）
        f = _strict_float(v)
        if f is None:
            return default
        return int(f) if math.isfinite(f) else default
    # 線B25：cumulative 不得小於現存樣本（損壞/手改 meta
    # 使門檻永遠達不到）；last 負值原使 new_samples 灌水
    # 繞過 512 門檻且 planned 封頂 64 步重播舊 buffer。
    _cum = max(_total,
               _safe_int(_meta.get("cumulative_added"), _total))
    _last_cum = max(0, _safe_int(
        _state.get("last_cumulative_added")))
    _total_steps0 = max(0, _safe_int(_state.get("total_steps")))
    _state["total_steps"] = _total_steps0
    batch_size = _safe_int(batch_size, 128)
    if batch_size <= 0: batch_size = 128
    # 線B25：batch 過大原以 min(batch,n) 整 buffer 一次
    # forward（65536 筆）可能 OOM；夾 1024。
    batch_size = min(batch_size, 1024)
    seed = _safe_int(seed, 133)
    if steps is not None:
        try:
            _sf = _strict_float(steps)
            if _sf is None:
                _sf = float("nan")
            # 線B25：explicit steps 原無上限（1e9 步掛死/
            # 過擬合，auto 路徑才有 SANDBOX_MAX_TRAIN_STEPS
            # 封頂）；0/負原變 1 步照訓，改明示不更新。
            steps = (min(SANDBOX_MAX_TRAIN_STEPS, int(_sf))
                     if math.isfinite(_sf) else None)
        except (TypeError, ValueError):
            steps = None
        if steps is not None and steps <= 0:
            info.update({"planned_steps": 0,
                         "error": "steps<=0，未更新權重"})
            return info
    new_samples = _cum if _cum < _last_cum else _cum-_last_cum
    lr = sanitize_lr(lr)
    info.update({"lr": lr, "new_samples": int(new_samples),
                 "total_steps": int(_state.get("total_steps") or 0),
                 "guard": guard_strength(_state.get("total_steps") or 0)})
    if not force and steps is None and new_samples < SANDBOX_MIN_NEW_SAMPLES:
        info["error"] = f"buffer累積中（新樣本{new_samples}/{SANDBOX_MIN_NEW_SAMPLES}，達門檻再訓練）"
        info["accumulating"] = True
        return info
    if steps is None:
        steps = planned_train_steps(max(new_samples, SANDBOX_MIN_NEW_SAMPLES), batch_size)
    info["planned_steps"] = int(steps)
    if len(arrays["target"]) < 8 or not os.path.exists(path):
        info["error"] = "樣本不足或尚無權重"
        return info
    try:
        import torch
        import torch.nn.functional as F
        from module_4_brain import SVAlphaNetV2, _load_weights
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        model = SVAlphaNetV2().to(device)
        if not _load_weights(model, path, device):
            info["error"] = "權重載入失敗"
            return info
        before = [p.detach().clone() for p in model.parameters()]
        # 線LI255 KL錨（AlphaStar KL正則的trust-region版）：
        # 輪初權重凍結副本，合法支撐上KL(anchor||current)
        # 小權重防單輪漂移；錨建立失敗明示降級無錨不假裝。
        _anchor = None
        try:
            import copy as _copy
            _anchor = _copy.deepcopy(model)
            _anchor.eval()
            for _ap in _anchor.parameters():
                _ap.requires_grad_(False)
        except Exception:
            _anchor = None
        opt = torch.optim.AdamW(model.parameters(), lr=lr,
                                weight_decay=1e-4)
        # 線E11：seed 固定使每輪抽到相同索引序列（buffer
        # 大小相近時反覆訓練同批樣本）；混入累積樣本數與
        # 總步數使每輪抽樣不同。
        # 線B25：seed 負值原 default_rng 拋錯整輪不訓；
        # 取模正規化（同 seed 結果不變，負 seed 可重現）。
        rng = np.random.default_rng(
            (int(seed) + int(_cum) * 1000003
             + int(_state.get("total_steps") or 0)) % (2 ** 32))
        n = len(arrays["target"]); losses = []
        # 線KE255：batch 新近加權（同 load_training_samples，
        # 最新一輪樣本佔比由均勻 1/8 提升至約 21%）。
        _rec_w = recency_weights(n)
        _rec_p = _rec_w / _rec_w.sum()
        ent_c = entropy_coef(_state.get("total_steps") or 0)
        ess_list = []; _ev_z = []; _ev_v = []; _pl = []; _vl = []; _ent = []; _aux = []; _ul = []; _pass_rate = []; _kl = []
        model.train()
        for _step_i in range(max(1, int(steps))):
            # 線E11：batch 內不放回抽樣（原 integers 放回，
            # 同一樣本單 batch 重複出現降低多樣性）。
            idx = rng.choice(n, size=min(batch_size, n),
                             replace=False, p=_rec_p)
            # 速度批次（Step349 rebase 22ccc00 修正版）：
            # 每步輸入 tensor 只建一次，KL 錨前向共用
            # （原 t() 重呼叫重做 astype+H2D）。須含
            # pi/target 全部 t() 鍵——原本地 patch 只建
            # 四個輸入鍵，t("pi") 會 KeyError 使 burst
            # 整輪失敗，不可照原樣推。
            _inp = {k: torch.tensor(
                arrays[k][idx].astype(np.float32), device=device)
                for k in ("g", "hand", "my_b", "opp_b",
                          "pi", "target")}
            t = lambda k: _inp[k]  # noqa: E731
            # Step357：A 臂全遮 unknown；B 臂混合 dropout
            # （逐 item 0.05＋逐樣本 5% 整批）。遮蔽在此
            # 讀取端做，buffer 存真值；KL 錨同批同遮。
            from card_vocab import mask_card_ids as _mask_ids
            from config import card_id_enabled as _cid_on
            _ids_np = _mask_ids(
                arrays["card_ids"][idx], _cid_on(), rng=rng,
                item_dropout=CARD_ID_ITEM_DROPOUT,
                sample_dropout=CARD_ID_SAMPLE_DROPOUT)
            _ids_t = torch.tensor(_ids_np, device=device)
            logits, v = model(t("g"), t("hand"), t("my_b"),
                              t("opp_b"), _ids_t)
            pi = t("pi"); z = t("target").reshape(-1)
            v = v.reshape(-1)
            # Step135 AWR 階段一：action=實際執行動作，
            # advantage=target-V.detach() 標準化加權，取代
            # pi 自我蒸餾；+entropy bonus+Huber value
            adv = (z - v.detach()).cpu().numpy()
            w_np, ess = awr_weights(adv)
            # 線LH255：空過樣本 AWR 降權（勝局拖延不強化）
            _pass_flags, _atk_pass_flags = pass_sample_flags(
                arrays["pi"][idx], arrays["act"][idx],
                hand=arrays.get("hand", [None] * len(idx))[idx]
                if "hand" in arrays else None)
            if len(_pass_flags) == len(w_np):
                w_np = apply_pass_dampen(w_np, _pass_flags)
                _pass_rate.append(float(_pass_flags.mean()))
            ess_list.append(ess)
            _ev_z.append(z.detach().cpu().numpy())
            _ev_v.append(v.detach().cpu().numpy())
            w = torch.tensor(w_np.astype(np.float32), device=device)
            # 線B28：AWR 強化實際執行動作，非 argmax(pi)
            # （探索/guard 下兩者常不同，見 finish_game）。
            act = torch.tensor(
                arrays["act"][idx].astype(np.int64), device=device)
            _support = pi > 0
            _support.scatter_(1, act.unsqueeze(1), True)
            logp = F.log_softmax(
                logits.masked_fill(~_support, -1e9), dim=-1)
            _pi_norm = pi / pi.sum(
                dim=-1, keepdim=True).clamp(min=1e-9)
            _pi_ce_vec = -(_pi_norm * logp).sum(-1)
            _coef_w = torch.tensor(
                pi_ce_coef_weights(
                    arrays.get("pi_src", np.zeros(
                        len(arrays["target"]),
                        dtype=np.int8))[idx]).astype(np.float32),
                device=device)
            _pi_ce = (_coef_w * _pi_ce_vec).mean()
            policy_loss = (-(w * logp.gather(
                1, act.unsqueeze(1)).squeeze(1)).mean()
                + _pi_ce)
            # 線LH255 unlikelihood：有攻擊可打卻空過的樣本
            # 直接壓低 end 機率（AWR 正權重永不反向學習）。
            _ul_loss = logits.new_zeros(())
            if len(_atk_pass_flags) == len(w_np) \
                    and _atk_pass_flags.any():
                _p_end = logp[:, END_TURN_ACTION].exp().clamp(
                    max=1.0 - 1e-6)
                _ul_mask = torch.tensor(
                    _atk_pass_flags, device=device)
                _ul_loss = -(torch.log1p(-_p_end[_ul_mask])
                             ).mean()
            _ul.append(float(_ul_loss.detach()))
            # 線F11：entropy bonus 只算 pi 支撐（合法動作，
            # pi 對非法恆 0）；舊版對全部 246 logits 攤平，
            # 系統性把機率推向非法動作且 train_entropy
            # 上限 ln246 與合法集 ln(~20) 不可比。
            _sup = _support.to(logits.dtype)
            _mlogp = logp
            entropy = -(_sup * _mlogp.exp()
                        * _mlogp).sum(-1).mean()
            _value_loss = F.huber_loss(v, z, delta=1.0)
            # 線LG255：輔助勝負預測——value 頭除 Huber 擬合
            # target 外，加小權重 BCE 直接預測最終勝負
            # （標籤由 target 正負推得，buffer schema 不變；
            # 和局 target -1 標 0 等同敗局）。逼模型學
            # 「預測怎麼贏」的方向校準，不新增 head/架構。
            from win_planning import OUTCOME_AUX_WEIGHT
            _win_label = (z > 0).to(v.dtype)
            _win_prob = ((v + 1.0) / 2.0).clamp(1e-6, 1.0 - 1e-6)
            _aux_loss = F.binary_cross_entropy(
                _win_prob, _win_label)
            _kl_loss = logits.new_zeros(())
            if _anchor is not None:
                with torch.no_grad():
                    _alogits, _av = _anchor(
                        t("g"), t("hand"), t("my_b"), t("opp_b"),
                        _ids_t)
                _sup_m = pi > 0
                _a_logp = F.log_softmax(
                    _alogits.masked_fill(~_sup_m, -1e9), dim=-1)
                _c_logp = F.log_softmax(
                    logits.masked_fill(~_sup_m, -1e9), dim=-1)
                _kl_loss = (_sup_m * _a_logp.exp()
                            * (_a_logp - _c_logp)).sum(-1).mean()
                _kl_loss = _kl_loss.clamp(min=0.0)
            _kl.append(float(_kl_loss.detach()))
            loss = (policy_loss - ent_c * entropy
                    + VALUE_LOSS_WEIGHT * _value_loss
                    + OUTCOME_AUX_WEIGHT * _aux_loss
                    + PASS_UNLIKELIHOOD_COEF * _ul_loss
                    + KL_ANCHOR_COEF * _kl_loss)
            _pl.append(float(policy_loss.detach()))
            _vl.append(float(_value_loss.detach()))
            _aux.append(float(_aux_loss.detach()))
            _ent.append(float(entropy.detach()))
            if not torch.isfinite(loss):
                info["error"] = "loss 非有限值（NaN/Inf），中止不寫入權重"
                return info
            opt.zero_grad(); loss.backward()
            _gnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP_NORM)
            if not math.isfinite(float(_gnorm)):
                info["error"] = "梯度範數非有限值（NaN/Inf），中止不寫入權重"
                return info
            opt.step(); losses.append(float(loss.detach()))
        delta = float(sum(
            (p.detach() - b).pow(2).sum().item()
            for p, b in zip(model.parameters(), before)) ** 0.5)
        # 線F29：param_delta 非有限（參數溢位）原仍寫入
        # 權重並回 ok=True，壞權重污染現役；中止不寫入。
        if not math.isfinite(delta):
            info["error"] = "參數變化非有限值，中止不寫入權重"
            return info
        # 線B25：權重 tmp 唯一名+失敗清理（原固定名，
        # 併發訓練互踩/殘檔）。
        tmp = path + f".tmp{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, path)
            from module_4_brain import write_card_vocab_sidecar
            write_card_vocab_sidecar(path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        _state.update({"total_steps": int(_state.get("total_steps") or 0)+len(losses),
                       "last_cumulative_added": int(_cum),
                       "last_lr": lr, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        # 線B28：權重已寫入後 state 存檔失敗，原整體回
        # ok=False「未更新」，與實際指紋已變矛盾且下輪
        # 重訓同批不自知；改警示欄位，ok 維持 True。
        _state_warn = None
        try:
            save_train_state(_state, base_dir)
        except Exception as _se:
            _state_warn = (f"權重已更新但 train state 存檔失敗"
                           f"（{_se}），下輪可能重訓同批樣本")
        _z_all = np.concatenate(_ev_z) if _ev_z else np.array([])
        _v_all = np.concatenate(_ev_v) if _ev_v else np.array([])
        _var = float(np.var(_z_all)) if _z_all.size else 0.0
        value_ev = (round(1.0 - float(np.var(_z_all - _v_all)) / _var, 4)
                    if _var > 1e-8 else None)
        info.update({"ok": True, "steps": len(losses),
                     "policy_loss": round(sum(_pl)/len(_pl),4) if _pl else None,
                     "value_loss": round(sum(_vl)/len(_vl),4) if _vl else None,
                     "outcome_aux_loss": round(sum(_aux)/len(_aux),4) if _aux else None,
                     "pass_unlikelihood": round(sum(_ul)/len(_ul),4) if _ul else None,
                     "pass_sample_rate": round(sum(_pass_rate)/len(_pass_rate),4) if _pass_rate else None,
                     "kl_anchor_loss": round(sum(_kl)/len(_kl),6) if _kl else None,
                     "kl_anchor_coef": KL_ANCHOR_COEF if _anchor is not None else 0.0,
                     "win_pred_brier": (round(float(np.mean(
                         ((_v_all + 1.0) / 2.0
                          - (_z_all > 0).astype(np.float64)) ** 2)), 4)
                         if _z_all.size else None),
                     "train_entropy": round(sum(_ent)/len(_ent),4) if _ent else None,
                     "total_steps": _state["total_steps"],
                     "guard": guard_strength(_state["total_steps"]),
                     "loss": round(sum(losses) / len(losses), 4),
                     "awr_ess": round(sum(ess_list) / len(ess_list), 4) if ess_list else None,
                     "entropy_coef": ent_c, "value_ev": value_ev,
                     "param_delta": round(delta, 6),
                     "card_id_enabled": (
                         1 if __import__("config").card_id_enabled()
                         else 0),
                     "card_id_unknown_rate": __import__(
                         "card_vocab").unknown_rate(
                             arrays["card_ids"]),
                     "card_id_residual_median": round(
                         model.card_residual_norm_median(), 4),
                     "evo_order_relabel": EVO_ORDER_RELABEL,
                     "order_relabel": ORDER_RELABEL,
                     "warning": _state_warn,
                     "fingerprint_after": weights_fingerprint(path)})
    except Exception as e:
        info["error"] = str(e)
    return info
