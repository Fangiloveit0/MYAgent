# -*- coding: utf-8 -*-
"""線LQ255 DouZero/MTG 式 action encoding 特徵（純 numpy）。

打牌模型設計對照（2026-12-16 查證）：
- DouZero（ICML2021）：動作以卡牌矩陣編碼輸入 Q 網路，
  不靠固定動作 ID，罕見組合可泛化。
- PerfectDou（NeurIPS2022）PTIE 特權 critic：需 privileged
  sidecar 改 buffer schema，凍結中未做（待核准）。
- Suphx（2020）oracle guiding/GRP/pMCPA：oracle 餵 actor
  再 dropout 轉換期易崩，不如 PTIE 乾淨；GRP 為多局總獎
  勵分配，單局 SV 已有 potential shaping 對應。
- ByteRL Hearthstone（CoG2023）：OSFP 歷史策略混合逼近
  Nash、防策略循環（本線第二件，見 shared_model OSFP）。
- Libratus/Pluribus/ReBeL：blueprint+depth-limited search，
  現有 ISMCTS/PUCT 蒸餾已涵蓋大半；完整 PBS/CFR 對 SV
  私有手牌組合不可行。
- Bridge NooK/MTG candidate scoring：pointer 評分綁實際
  卡牌與目標。

本模組把 246 動作映射成 (來源實體, 目標實體, 動作類型)
描述子，特徵由既有編碼矩陣（GLOBAL32/ITEM24）重算，
不擴契約、不改 buffer schema。module_4_brain 的
ActionFeatureAdapter 以 zero-init 殘差把評分加回 logits，
舊權重缺鍵允許載入、初始函數與舊模型一致。
"""
import numpy as np

ACTION_SIZE = 246
# 動作類型：play/evolve/sevo/attack/bpp/end/rsv/engage/fusion
ACTION_TYPES = 9
# 實體來源：none/hand/my_board/opp_board/opp_leader/my_leader
KIND_NONE, KIND_HAND, KIND_MY, KIND_OPP = 0, 1, 2, 3
KIND_OPP_LEADER, KIND_MY_LEADER = 4, 5
# 特徵佈局：type one-hot 9 + source item24 + target item24
# + target kind one-hot 6 + 互動 16 = 79
ACTION_FEATURE_DIM = 9 + 24 + 24 + 6 + 16


def action_descriptors():
    """246 動作的 (type, source_kind, source_idx,
    target_kind, target_idx) 映射（契約佈局單一來源）。

    play 0-116 = 手牌9 x 目標13（0無/1敵主戰者/2-6敵場/
    7我主戰者/8-12我場）；evo117-121/sevo122-126 我場；
    attack127-156 = 攻擊者5 x 目標6（0敵主戰者/1-5敵場）；
    BPP157/end158/rsv159；engage160-164 我場；
    fusion165-245 = 手牌9x9（來源卡 x 素材）。
    """
    desc = []
    for h in range(9):
        for t in range(13):
            if t == 0:
                tk, ti = KIND_NONE, 0
            elif t == 1:
                tk, ti = KIND_OPP_LEADER, 0
            elif t <= 6:
                tk, ti = KIND_OPP, t - 2
            elif t == 7:
                tk, ti = KIND_MY_LEADER, 0
            else:
                tk, ti = KIND_MY, t - 8
            desc.append((0, KIND_HAND, h, tk, ti))
    for typ, base in ((1, 117), (2, 122)):
        for i in range(5):
            desc.append((typ, KIND_MY, i, KIND_NONE, 0))
    for a in range(5):
        for t in range(6):
            if t == 0:
                tk, ti = KIND_OPP_LEADER, 0
            else:
                tk, ti = KIND_OPP, t - 1
            desc.append((3, KIND_MY, a, tk, ti))
    desc.append((4, KIND_NONE, 0, KIND_NONE, 0))   # BPP
    desc.append((5, KIND_NONE, 0, KIND_NONE, 0))   # end
    desc.append((6, KIND_NONE, 0, KIND_NONE, 0))   # rsv
    for i in range(5):
        desc.append((7, KIND_MY, i, KIND_NONE, 0))
    for fi in range(9):
        for mi in range(9):
            desc.append((8, KIND_HAND, fi, KIND_HAND, mi))
    assert len(desc) == ACTION_SIZE, len(desc)
    return desc


_DESCRIPTORS = action_descriptors()


def _entity(mat_hand, mat_my, mat_opp, kind, idx):
    if kind == KIND_HAND:
        return mat_hand[idx]
    if kind == KIND_MY:
        return mat_my[idx]
    if kind == KIND_OPP:
        return mat_opp[idx]
    return np.zeros(24, dtype=np.float32)


def build_action_features(g_vec, hand_mat, my_b_mat, opp_b_mat):
    """單狀態 -> (246, ACTION_FEATURE_DIM) float32。

    互動特徵（來源/目標 item 維0費用/10、維1攻/12、維2血/12，
    GLOBAL 維0回合/15、1我血/20、2敵血/20、3現PP/10、
    4最大PP/10、5EP/2、6SEP/2、7我手牌/9、8敵手牌/9）：
    費用-PP、PP利用比、攻-目標血、目標攻-來源血、打臉斬殺
    旗標、交換擊殺/存活旗標、來源存在、目標存在、血差、
    手牌差、回合、EP、SEP、來源費用、來源攻、目標血。
    空槽（全零列）存在旗標 0，模型可學忽略非法槽評分
    （合法遮罩仍由既有 mask 把關，adapter 不改合法性）。
    """
    g = np.asarray(g_vec, dtype=np.float32).reshape(-1)
    hand = np.asarray(hand_mat, dtype=np.float32)
    my = np.asarray(my_b_mat, dtype=np.float32)
    opp = np.asarray(opp_b_mat, dtype=np.float32)
    out = np.zeros((ACTION_SIZE, ACTION_FEATURE_DIM),
                   dtype=np.float32)
    cur_pp = float(g[3]) * 10.0 if g.size > 3 else 0.0
    my_hp = float(g[1]) * 20.0 if g.size > 1 else 0.0
    opp_hp = float(g[2]) * 20.0 if g.size > 2 else 0.0
    for a, (typ, sk, si, tk, ti) in enumerate(_DESCRIPTORS):
        row = out[a]
        row[typ] = 1.0
        src = _entity(hand, my, opp, sk, si)
        tgt = _entity(hand, my, opp, tk, ti)
        row[9:33] = src
        row[33:57] = tgt
        row[57 + tk] = 1.0
        cost = float(src[0]) * 10.0
        atk = float(src[1]) * 12.0
        hp = float(src[2]) * 12.0
        t_atk = float(tgt[1]) * 12.0
        t_hp = float(tgt[2]) * 12.0
        src_present = 1.0 if np.abs(src).sum() > 1e-6 else 0.0
        tgt_present = 1.0 if (tk in (KIND_OPP_LEADER,
                                     KIND_MY_LEADER)
                              or np.abs(tgt).sum() > 1e-6) else 0.0
        inter = row[63:79]
        inter[0] = (cost - cur_pp) / 10.0
        inter[1] = cost / max(1.0, cur_pp) if typ == 0 else 0.0
        inter[2] = (atk - t_hp) / 12.0
        inter[3] = (t_atk - hp) / 12.0
        inter[4] = 1.0 if (tk == KIND_OPP_LEADER
                           and atk + 1e-4 >= opp_hp > 0) else 0.0
        inter[5] = 1.0 if (tk == KIND_OPP and t_hp > 0
                           and atk + 1e-4 >= t_hp) else 0.0
        inter[6] = 1.0 if (tk == KIND_OPP and hp > t_atk) else 0.0
        inter[7] = src_present
        inter[8] = tgt_present
        inter[9] = (my_hp - opp_hp) / 20.0
        inter[10] = float(g[7] - g[8]) if g.size > 8 else 0.0
        inter[11] = float(g[0]) if g.size > 0 else 0.0
        inter[12] = float(g[5]) if g.size > 5 else 0.0
        inter[13] = float(g[6]) if g.size > 6 else 0.0
        inter[14] = float(src[0])
        inter[15] = float(src[1])
    return out
