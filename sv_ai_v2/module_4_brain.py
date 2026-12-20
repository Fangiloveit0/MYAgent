import copy
import os
import json
import math
import random
import shutil
import time
from numbers import Real
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (ACTION_SIZE, ITEM_DIM, GLOBAL_DIM,
                    MODEL_WEIGHTS_PATH, board_slot_boxes,
                    card_id_enabled)
from card_vocab import (CARD_ID_DIM, UNKNOWN_IDX,
                        load_vocab as _load_card_vocab,
                        vocab_hash as _card_vocab_hash)
from module_1_database import CardDatabase, deck_copy_cap, is_deck_card
from module_2_simulator import FastRNG, SVHeadlessEnv
from module_3_belief_tracker import OpponentBeliefTracker
from anti_overfit import (DEFAULT_DROPOUT_RATE,
                          DEFAULT_EARLY_STOP_MIN_DELTA,
                          DEFAULT_EARLY_STOP_PATIENCE,
                          DEFAULT_VAL_GAMES, DEFAULT_WEIGHT_DECAY,
                          EarlyStopper, clamp_dropout,
                          clamp_weight_decay,
                          format_anti_overfit_summary,
                          holdout_opponent_indices,
                          opponent_diversity, overfit_indicators,
                          validation_interval)
from reward_system import (SHAPING_CAP, empty_reward_stats,
                           episode_rewards, format_reward_summary,
                           outcome_reward, reward_stats_summary,
                           state_shaping, update_reward_stats,
                           training_value_target)


class SetEncoder(nn.Module):
    """DeepSets 置換不變集合編碼器：消除手牌與場上從者排列順序干擾。

    Step26A：輸入佈局見 config（ITEM_DIM=16 不變，board 空通道
    補齊、手牌打包）；mask 以列絕對值和判空位，hand 類型碼/
    board 存在位保證真實項目非零。佈局變更後舊權重需重訓。
    """
    def __init__(self, item_dim: int = ITEM_DIM, hidden_dim: int = 64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(item_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU())

    def encode_items(self, x: torch.Tensor):
        """逐項 embedding（Step83 slot-aware policy 用）。

        回傳 (h, mask)：h 為每 slot 的 phi 向量（空位清零），
        保留 slot 身分供 policy head 逐項打分；池化路徑
        forward 行為不變。
        """
        mask = (x.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        return self.phi(x) * mask, mask

    def pool_items(self, h, mask) -> torch.Tensor:
        """池化已編碼逐項向量（線LI255：entity adapter
        輸出須進池化，否則 trunk/value/misc（含結束回合）
        看不到跨實體關係，adapter 只影響 slot head）。"""
        mean_pool = h.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        max_pool = h.masked_fill(mask == 0, -1e9).max(dim=1)[0]
        max_pool = torch.where(mask.sum(dim=1) > 0, max_pool, torch.zeros_like(max_pool))
        return self.rho(torch.cat([mean_pool, max_pool], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, mask = self.encode_items(x)
        return self.pool_items(h, mask)


def _make_dropout(rate: float):
    """Dropout 層（Step55 防過擬合）；stub torch 無 Dropout
    時退回 GELU 佔位（測試 Sequential 忽略參數），真實
    torch 一律真 Dropout。Dropout 無參數，state_dict
    鍵名/形狀不變，舊權重可直接載入。"""
    cls = getattr(nn, "Dropout", None)
    return cls(rate) if cls is not None else nn.GELU()


class ResBlock(nn.Module):
    def __init__(self, dim: int,
                 dropout_rate: float = DEFAULT_DROPOUT_RATE):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim)
        )
        # Step55：dropout 為獨立屬性（不插入 Sequential，
        # 避免既有層索引位移使舊權重鍵名對不上）；僅
        # train mode 生效，eval（蒐集/MCTS/live）自動關閉。
        self.dropout = _make_dropout(clamp_dropout(dropout_rate))

    def forward(self, x):
        return F.gelu(x + self.dropout(self.block(x)))


class EntityAttentionAdapter(nn.Module):
    """線LH255 entity Transformer 融入（AlphaStar entity
    encoder 設計縮小版）：手牌9+我場5+敵場5 共19 token
    跨集合自注意力，補 DeepSets 三集合互不注意的缺口
    （手牌解牌 vs 敵場威脅、攻擊者 vs 守護牆關係原只能
    經池化向量間接學）。單層 4 head、dim64、type embedding
    區分來源；輸出投影 zero-init，初始為恆等殘差，舊權重
    缺 adapter 鍵時以零投影載入（_load_weights 明示允許），
    函數與舊模型完全一致、漸進學新關係，不擴契約
    246/32/24、buffer schema 不變。參數約 19k。"""

    def __init__(self, dim: int = 64, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.type_emb = nn.Embedding(3, dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, hand_items, my_items, opp_items,
                hand_mask, my_mask, opp_mask):
        tokens = torch.cat([hand_items, my_items, opp_items],
                           dim=1)  # (B,19,64)
        masks = torch.cat([hand_mask, my_mask, opp_mask],
                          dim=1)  # (B,19,1)
        types = torch.cat([
            torch.zeros(hand_items.shape[1], dtype=torch.long,
                        device=tokens.device),
            torch.ones(my_items.shape[1], dtype=torch.long,
                       device=tokens.device),
            torch.full((opp_items.shape[1],), 2,
                       dtype=torch.long, device=tokens.device)])
        x = self.norm(tokens + self.type_emb(types).unsqueeze(0))
        qkv = self.qkv(x).reshape(
            x.shape[0], x.shape[1], 3, self.heads,
            self.dim // self.heads)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(
            self.dim // self.heads)
        key_mask = masks.squeeze(-1).unsqueeze(1).unsqueeze(2)
        attn = attn.masked_fill(key_mask <= 0, -1e9)
        weights = F.softmax(attn, dim=-1) * key_mask
        weights = weights / weights.sum(
            dim=-1, keepdim=True).clamp(min=1e-9)
        ctx = torch.matmul(weights, v).transpose(1, 2).reshape(
            x.shape[0], x.shape[1], self.dim)
        residual = self.out(ctx) * masks
        n_hand = hand_items.shape[1]
        n_my = my_items.shape[1]
        return (hand_items + residual[:, :n_hand],
                my_items + residual[:, n_hand:n_hand + n_my],
                opp_items + residual[:, n_hand + n_my:])


def cross_attn_enabled_env() -> bool:
    """Step363 旋鈕：SV_CROSS_ATTN=1 開 hand×board 支路，
    預設關，A 行為逐字不變。"""
    return os.environ.get("SV_CROSS_ATTN", "0") == "1"


_CROSS_ATTN_MODEL = [None]


def _register_cross_attn_model(model):
    _CROSS_ATTN_MODEL[0] = model


def cross_attn_monitor_stats():
    m = _CROSS_ATTN_MODEL[0]
    if m is None or getattr(m, "cross_attn", None) is None:
        return {"cross_attn": int(cross_attn_enabled_env()),
                "cross_attn_wo_norm": None,
                "cross_attn_entropy": None}
    st = m.cross_attn.stats()
    return {"cross_attn": int(bool(m.cross_attn_enabled)),
            "cross_attn_wo_norm": st["wo_norm"],
            "cross_attn_entropy": st["attn_entropy"]}


class HandBoardCrossAttention(nn.Module):
    """Step363 hand(9,64) query 對 board(我5+敵5,64) key
    一層 cross-attention（4 heads）＋殘差＋FFN。輸出投影
    Wo 與 FFN 第二層 zero-init：identity start，B 初始函數
    與 A 逐字相同。既有 EntityAttentionAdapter 已做 19
    token 自注意力，本支路增量是 hand 專屬 query＋FFN。
    參數約 33.5k（Nai 2026-12-20 核准）。"""

    def __init__(self, dim: int = 64, heads: int = 4):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, dim * 2)
        self.ffn2 = nn.Linear(dim * 2, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.last_attn_entropy = 0.0
        with torch.no_grad():
            self.out.weight.zero_(); self.out.bias.zero_()
            self.ffn2.weight.zero_(); self.ffn2.bias.zero_()

    def forward(self, hand_items, board_items,
                hand_mask, board_mask):
        b = hand_items.shape[0]
        hd = self.dim // self.heads
        q = self.q(self.norm1(hand_items)).reshape(
            b, -1, self.heads, hd).transpose(1, 2)
        k = self.k(board_items).reshape(
            b, -1, self.heads, hd).transpose(1, 2)
        v = self.v(board_items).reshape(
            b, -1, self.heads, hd).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(hd)
        key_mask = board_mask.squeeze(-1).unsqueeze(1).unsqueeze(2)
        attn = attn.masked_fill(key_mask <= 0, -1e9)
        w = F.softmax(attn, dim=-1) * key_mask
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        with torch.no_grad():
            ent = -(w.clamp(min=1e-9).log() * w).sum(-1)
            valid = hand_mask.squeeze(-1) > 0
            self.last_attn_entropy = float(
                ent.mean(dim=1)[valid].mean()) if valid.any() else 0.0
        ctx = torch.matmul(w, v).transpose(1, 2).reshape(
            b, -1, self.dim)
        x = hand_items + self.out(ctx) * hand_mask
        x = x + self.ffn2(F.gelu(self.ffn1(self.norm2(x)))) * hand_mask
        return x

    def stats(self):
        with torch.no_grad():
            return {"wo_norm": round(float(self.out.weight.norm()), 6),
                    "attn_entropy": round(self.last_attn_entropy, 4)}



class ActionFeatureAdapter(nn.Module):
    """線LQ255 DouZero/MTG action-encoding 殘差頭。

    固定 246 logit 把「第幾槽打向第幾目標」當不同輸出
    位置，同一張卡換槽、同一效果換目標需重學（DouZero
    ICML2021 以動作卡牌矩陣編碼泛化罕見組合；MTG
    candidate-scoring 同理綁實際卡牌與目標）。本 adapter
    以 action_features 描述子（來源實體+目標實體+動作
    類型+互動特徵 79 維，由既有 GLOBAL32/ITEM24 重算）
    評分 246 候選，zero-init 輸出層使初始殘差恆 0，
    舊權重缺 action_adapter 鍵明示允許載入、函數不變
    漸進學；不擴契約 246/32/24、buffer schema 不變。
    參數約 3.9k。合法性仍由既有 mask 把關。"""

    def __init__(self, feature_dim: int = 79, hidden: int = 48):
        super().__init__()
        from action_features import action_descriptors
        desc = action_descriptors()

        def _bank_idx(kind, idx):
            # bank: 0=none/leader, 1-9 hand, 10-14 my, 15-19 opp
            return {0: 0, 1: 1 + idx, 2: 10 + idx,
                    3: 15 + idx, 4: 0, 5: 0}[kind]
        self.register_buffer(
            "src_idx", torch.tensor(
                [_bank_idx(d[1], d[2]) for d in desc],
                dtype=torch.long), persistent=False)
        self.register_buffer(
            "tgt_idx", torch.tensor(
                [_bank_idx(d[3], d[4]) for d in desc],
                dtype=torch.long), persistent=False)
        type_oh = torch.zeros(246, 9)
        kind_oh = torch.zeros(246, 6)
        for a, d in enumerate(desc):
            type_oh[a, d[0]] = 1.0
            kind_oh[a, d[3]] = 1.0
        self.register_buffer("type_oh", type_oh,
                             persistent=False)
        self.register_buffer("kind_oh", kind_oh,
                             persistent=False)
        self.fc1 = nn.Linear(feature_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def forward(self, g_vec, hand_mat, my_b_mat, opp_b_mat):
        b = g_vec.shape[0]
        zeros = torch.zeros(b, 1, hand_mat.shape[-1],
                            dtype=hand_mat.dtype,
                            device=hand_mat.device)
        bank = torch.cat([zeros, hand_mat, my_b_mat,
                          opp_b_mat], dim=1)  # (B,20,24)
        src = bank[:, self.src_idx]   # (B,246,24)
        tgt = bank[:, self.tgt_idx]
        g = g_vec.unsqueeze(1).expand(-1, 246, -1)
        cost = src[:, :, 0] * 10.0
        atk = src[:, :, 1] * 12.0
        hp = src[:, :, 2] * 12.0
        t_atk = tgt[:, :, 1] * 12.0
        t_hp = tgt[:, :, 2] * 12.0
        cur_pp = g[:, :, 3] * 10.0
        my_hp = g[:, :, 1] * 20.0
        opp_hp = g[:, :, 2] * 20.0
        is_play = self.type_oh[:, 0].unsqueeze(0)
        is_opp_tgt = self.kind_oh[:, 3].unsqueeze(0)
        is_leader_tgt = self.kind_oh[:, 4].unsqueeze(0)
        src_present = (src.abs().sum(-1) > 1e-6).to(src.dtype)
        tgt_present = torch.clamp(
            (tgt.abs().sum(-1) > 1e-6).to(src.dtype)
            + is_leader_tgt
            + self.kind_oh[:, 5].unsqueeze(0), max=1.0)
        inter = torch.stack([
            (cost - cur_pp) / 10.0,
            is_play * cost / torch.clamp(cur_pp, min=1.0),
            (atk - t_hp) / 12.0,
            (t_atk - hp) / 12.0,
            is_leader_tgt * (atk + 1e-4 >= opp_hp).to(src.dtype)
            * (opp_hp > 0).to(src.dtype),
            is_opp_tgt * (t_hp > 0).to(src.dtype)
            * (atk + 1e-4 >= t_hp).to(src.dtype),
            is_opp_tgt * (hp > t_atk).to(src.dtype),
            src_present, tgt_present,
            (my_hp - opp_hp) / 20.0,
            g[:, :, 7] - g[:, :, 8],
            g[:, :, 0], g[:, :, 5], g[:, :, 6],
            src[:, :, 0], src[:, :, 1],
        ], dim=-1)  # (B,246,16)
        feats = torch.cat([
            self.type_oh.unsqueeze(0).expand(b, -1, -1),
            src, tgt,
            self.kind_oh.unsqueeze(0).expand(b, -1, -1),
            inter], dim=-1)
        return self.fc2(F.gelu(self.fc1(feats))).squeeze(-1)



def _card_codebook(vocab_size, dim=CARD_ID_DIM, seed=20261219):
    """embedding init codebook 篩選（Step357）：sd=1.0
    逐列抽、與既有列 max cos>0.7 重抽（只篩正尾）。
    固定 seed 可重現；pad 列 0 恆零。"""
    gen = torch.Generator().manual_seed(seed)
    rows = [torch.zeros(dim)]
    while len(rows) < vocab_size:
        cand = torch.randn(dim, generator=gen)  # sd=1.0
        if len(rows) > 1:
            prev = torch.stack(rows[1:])
            cos = prev @ cand / (prev.norm(dim=1)
                                 * cand.norm()).clamp(min=1e-9)
            if float(cos.max()) > 0.7:
                continue
        rows.append(cand)
    return torch.stack(rows)


class SVAlphaNetV2(nn.Module):
    def __init__(self, hidden_dim: int = 256,
                 dropout_rate: float = DEFAULT_DROPOUT_RATE):
        self.dropout_rate = clamp_dropout(dropout_rate)
        super().__init__()
        # Step357 card_id：embedding d=16 sd=1.0 codebook
        # 篩選＋投影 Linear16->64 zero-init，舊權重缺兩鍵
        # 載入當下函數全等（_load_weights 明示允許）。
        _vocab = _load_card_vocab()
        self.card_vocab_size = _vocab["vocab_size"]
        self.card_vocab_hash = _vocab["hash"]
        self.card_embedding = nn.Embedding(
            self.card_vocab_size, CARD_ID_DIM, padding_idx=0)
        with torch.no_grad():
            self.card_embedding.weight.copy_(
                _card_codebook(self.card_vocab_size))
        self.card_proj = nn.Linear(CARD_ID_DIM, 64)
        with torch.no_grad():
            self.card_proj.weight.zero_()
            self.card_proj.bias.zero_()
        self.entity_adapter = EntityAttentionAdapter(64)
        self.cross_attn = HandBoardCrossAttention(64)
        self.cross_attn_enabled = cross_attn_enabled_env()
        _register_cross_attn_model(self)
        self.action_adapter = ActionFeatureAdapter()
        self.hand_enc = SetEncoder(ITEM_DIM, 64)
        self.my_board_enc = SetEncoder(ITEM_DIM, 64)
        self.opp_board_enc = SetEncoder(ITEM_DIM, 64)
        in_dim = GLOBAL_DIM + 64 * 3
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        # Step340 職業身分：stem 對 global 32-46 新欄 zero-init，
        # 載入舊權重墊零後函數與舊模型完全相同，續訓漸進學用
        # （+15x256=3840 參數，Nai 核准動契約 GLOBAL 32->47）。
        with torch.no_grad():
            self.stem[0].weight[:, 32:GLOBAL_DIM].zero_()
        self.res = nn.Sequential(ResBlock(hidden_dim, self.dropout_rate), ResBlock(hidden_dim, self.dropout_rate), ResBlock(hidden_dim, self.dropout_rate))
        # Step83 slot-aware policy head（架構級修正）：
        # 舊版 DeepSets 池化後 Linear(hidden,160)，logits 對
        # 手牌/場上 slot 置換不變，但 160 動作有 157 個是
        # slot 索引（打第 i 張手牌、進化第 i 格、攻擊者 i），
        # pi 目標在 slot 維度原理上不可學——模型分不出
        # 「打哪張牌」，只能學動作類型先驗。新版以逐項
        # embedding 與目標 embedding 配對打分，輸出仍
        # state_dict 鍵名改變，舊權重由 _load_weights
        # 明確拒載（模型線D，不部分載入），須從零重訓。
        self.ctx_proj = nn.Linear(hidden_dim, 64)
        self.play_hand_proj = nn.Linear(64, 64)
        self.play_target_proj = nn.Linear(64, 64)
        self.play_target_bias = nn.Linear(64, 13)
        self.opp_leader_proj = nn.Linear(hidden_dim, 64)
        self.my_leader_proj = nn.Linear(hidden_dim, 64)
        self.evolve_head = nn.Linear(64, 1)
        self.super_evolve_head = nn.Linear(64, 1)
        self.attacker_proj = nn.Linear(64, 64)
        self.attack_target_proj = nn.Linear(64, 64)
        self.attack_target_bias = nn.Linear(64, 6)
        self.misc_head = nn.Linear(hidden_dim, 3)
        # Step214：策動 160-164（場上5格逐項）、融合
        # 165-245（手牌9x9配對）head，輸出補齊246。
        # misc_head 含 BonusPP157/結束158/保留159。
        self.engage_head = nn.Linear(64, 1)
        self.fusion_card_proj = nn.Linear(64, 64)
        self.fusion_mat_proj = nn.Linear(64, 64)
        self.value_head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.GELU(), nn.Linear(64, 1), nn.Tanh())

    def card_residual_norm_median(self):
        """每卡殘差 norm ||W e_i + b|| 中位數（i>=2）；
        <0.1 劑量未到、0.5-1.5 正常（判讀儀器）。"""
        with torch.no_grad():
            norms = self.card_proj(
                self.card_embedding.weight[2:]).norm(dim=1)
            return float(norms.median()) if norms.numel() else 0.0

    def forward(self, g_vec, hand_mat, my_b_mat, opp_b_mat,
                card_ids=None):
        hand_items, hand_mask = self.hand_enc.encode_items(hand_mat)
        my_items, my_mask = self.my_board_enc.encode_items(my_b_mat)
        opp_items, opp_mask = self.opp_board_enc.encode_items(opp_b_mat)
        # Step357：ID 殘差加在 encode_items 後、
        # entity_adapter 前（跨實體 attention 與 slot
        # heads 都吃身分）；padding 乘 mask 防空位進池化。
        # SV_CARD_ID=0（A 臂/B-masked）present 全遮 unknown；
        # card_ids 缺席（舊 4 元組）present 全 unknown。
        _mask19 = torch.cat([hand_mask, my_mask, opp_mask],
                            dim=1).squeeze(-1)
        if card_ids is None:
            _ids = torch.where(
                _mask19 > 0,
                torch.full_like(_mask19, UNKNOWN_IDX,
                                dtype=torch.long),
                torch.zeros_like(_mask19, dtype=torch.long))
        else:
            _ids = card_ids.to(device=g_vec.device,
                               dtype=torch.long)
            _ids = torch.where(
                (_ids < 0) | (_ids >= self.card_vocab_size),
                torch.full_like(_ids, UNKNOWN_IDX), _ids)
            _ids = torch.where(_mask19 > 0, _ids,
                               torch.zeros_like(_ids))
            if not card_id_enabled():
                _ids = torch.where(
                    _mask19 > 0,
                    torch.full_like(_ids, UNKNOWN_IDX), _ids)
        _resid = self.card_proj(
            self.card_embedding(_ids)) * _mask19.unsqueeze(-1)
        hand_items = hand_items + _resid[:, :9]
        my_items = my_items + _resid[:, 9:14]
        opp_items = opp_items + _resid[:, 14:19]
        hand_items, my_items, opp_items = self.entity_adapter(
            hand_items, my_items, opp_items,
            hand_mask, my_mask, opp_mask)
        if self.cross_attn_enabled:
            hand_items = self.cross_attn(
                hand_items,
                torch.cat([my_items, opp_items], dim=1),
                hand_mask,
                torch.cat([my_mask, opp_mask], dim=1))
        # 線LI255：池化 adapter 後逐項向量（zero-init 時
        # 與舊池化恆等，舊權重函數不變；學起來後 trunk/
        # value/結束回合 logit 同享跨實體關係）
        h_hand = self.hand_enc.pool_items(hand_items, hand_mask)
        h_my_b = self.my_board_enc.pool_items(my_items, my_mask)
        h_opp_b = self.opp_board_enc.pool_items(opp_items, opp_mask)
        x = torch.cat([g_vec, h_hand, h_my_b, h_opp_b], dim=-1)
        feat = self.res(self.stem(x))
        ctx = self.ctx_proj(feat)  # (B,64) 全域脈絡
        # 出牌 117 = 手牌 9 x 目標 13（0 無目標、1 敵主戰者、
        # 2-6 敵場地、7 我主戰者、8-12 我場地，與契約一致）
        targets = torch.cat([
            ctx.unsqueeze(1),
            self.opp_leader_proj(feat).unsqueeze(1),
            opp_items,
            self.my_leader_proj(feat).unsqueeze(1),
            my_items,
        ], dim=1)  # (B,13,64)
        hand_q = self.play_hand_proj(hand_items + ctx.unsqueeze(1))
        target_q = self.play_target_proj(targets)
        play_logits = (torch.einsum("bhd,btd->bht", hand_q, target_q)
                       / 8.0
                       + self.play_target_bias(ctx).unsqueeze(1))
        play_logits = play_logits.reshape(-1, 117)
        board_ctx = my_items + ctx.unsqueeze(1)
        evolve_logits = self.evolve_head(board_ctx).squeeze(-1)
        super_logits = self.super_evolve_head(board_ctx).squeeze(-1)
        # 攻擊 30 = 攻擊者 5 x 目標 6（0 敵主戰者、1-5 敵場地）
        atk_targets = torch.cat([
            self.opp_leader_proj(feat).unsqueeze(1), opp_items,
        ], dim=1)  # (B,6,64)
        attacker_q = self.attacker_proj(board_ctx)
        atk_target_q = self.attack_target_proj(atk_targets)
        attack_logits = (torch.einsum(
            "bad,btd->bat", attacker_q, atk_target_q) / 8.0
            + self.attack_target_bias(ctx).unsqueeze(1))
        attack_logits = attack_logits.reshape(-1, 30)
        engage_logits = self.engage_head(board_ctx).squeeze(-1)
        fusion_q = self.fusion_card_proj(
            hand_items + ctx.unsqueeze(1))
        fusion_m = self.fusion_mat_proj(hand_items)
        fusion_logits = (torch.einsum(
            "bid,bjd->bij", fusion_q, fusion_m) / 8.0
        ).reshape(-1, 81)
        logits = torch.cat([
            play_logits, evolve_logits, super_logits,
            attack_logits, self.misc_head(feat),
            engage_logits, fusion_logits], dim=-1)
        # 線LQ255 action-encoding 殘差（zero-init 恆等）
        logits = logits + self.action_adapter(
            g_vec, hand_mat, my_b_mat, opp_b_mat)
        return logits, self.value_head(feat).squeeze(-1)


def _set_model_mode(model, training: bool):
    """切換 train/eval（Step55 dropout 開關，stub 相容）。

    梯度更新時 train（dropout 生效）；自我對局蒐集、
    MCTS、評估、live 推論時 eval（dropout 關閉，pi/value
    確定性，單程序與平行 worker 行為一致）。
    """
    fn = getattr(model, "train" if training else "eval", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


class MCTSNode:
    __slots__ = ("prior", "clean_prior", "visits",
                 "value_sum", "children")

    def __init__(self, prior: float = 1.0,
                 clean_prior: float = None):
        self.prior, self.visits, self.value_sum, self.children = prior, 0, 0.0, {}
        # Dirichlet 噪聲只管 PUCT 探索；completed-Q 目標
        # 用乾淨 prior（Danihelka et al.），噪聲不進標籤。
        self.clean_prior = prior if clean_prior is None \
            else clean_prior

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


# --- Step41A 演算法優化參數（預設值理由見各行）---
# PUCT 探索係數（原硬編碼 1.4，抽為常數，數值不變）。
PUCT_C = 1.4
# Dirichlet 根節點噪聲（僅訓練）：AlphaZero 慣例 alpha=0.3
# （西洋棋分支 ~35 用 0.3；本遊戲合法動作約 10-40，同量級）、
# epsilon=0.25（25% 先驗質量來自噪聲，保證低先驗動作仍被
# 探索、pi 目標不塌縮到模型既有偏好）。live 預設關
# （run_single/run_parallel 預設 alpha=epsilon=0），
# train_offline_v2 預設開。
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
# FPU reduction：未訪問子節點 Q = 父節點 Q - 0.2（KataGo
# 預設值，value 尺度同為 [-1, 1]）。舊版未訪問 Q 恆為 0：
# 落後局面（父 Q 為負）未訪問動作看似優於所有已訪問動作，
# 搜尋被迫廣度優先逐一試爛招、visits 分散；領先局面則
# 反之過度保守。0.2 在 sims 20-48、探索項
# 1.4*prior*sqrt(N) 量級下可被先驗克服，不致餓死未訪問
# 動作，屬保守值。訓練與 live 皆預設啟用（搜尋品質修正，
# 非探索噪聲）；設 0 即未訪問 Q = 父 Q（非舊版恆 0）。
FPU_REDUCTION = 0.2
# Gumbel improved-policy 目標（Danihelka et al., ICLR 2022
# "Policy improvement by planning with Gumbel"）：pi' =
# softmax(log prior + sigma(completed Q))，取代 visit-count
# 目標。低 sims 時 visit 目標粒度粗（1/N）且未訪問動作恆 0；
# completed Q 讓未訪問動作以 v_mix 計、每動作都有合理目標。
# sigma(q) = (c_visit + max visits) * c_scale * (q+1)/2，
# q 夾 [-1,1] 映射 [0,1]（不做 min-max 重縮放，避免微小
# Q 差被放大成大 logit 差）。c_visit=50 為論文值；c_scale
# 採 mctx 未正規化 Q 的 0.1（論文正規化 Q 用 1.0 過銳，
# 本專案 Q 含決定化抽樣噪聲，取保守值）。Step321
# Nai 核准第一波：訓練/沙盒搜尋路徑啟用，live 不變。
from alphazero_search import gumbel_improved_policy  # noqa: E402
# 梯度裁剪：全域範數上限 1.0（AdamW + 雙頭 loss 的慣例值），
# 防 value 目標跳變/稀有局面造成單步梯度爆炸；正常梯度
# 範數遠小於 1 時不介入。<=0 停用。
GRAD_CLIP_NORM = 1.0
# 模型線B2：主訓練損失權重單一來源（既有值不更動：
# policy CE 1.0 + value MSE 1.0；沙盒 Huber 0.5 見
# shared_model.VALUE_LOSS_WEIGHT，兩路徑刻意不同）。
DEFAULT_LR = 1e-3
MAX_LR = 1e-2
POLICY_LOSS_WEIGHT = 1.0
VALUE_LOSS_WEIGHT = 1.0


def _strict_float(value):
    """線F32：只認 Real 數值（涵蓋 numpy、排除 bool/
    np.bool_/字串數字）。原 np.bool_(True) 繞過 bool 守衛
    使 lr 變 MAX_LR、溫度/裁剪/更新次數被捏造；字串
    數字原被 float() 解析（比照線B31/F25 嚴格型別）。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        return float(value)
    except OverflowError:  # 巨大 int（如 10**400）
        return None


def sanitize_lr(lr, default=DEFAULT_LR) -> float:
    """lr 防呆：非有限/<=0/非數值回預設，過大夾 MAX_LR。"""
    # 線F26：比照 shared_model（線B25）驗證 default 本身；
    # 原 default=NaN/-1/5/True 原樣進 optimizer、字串崩潰，
    # lr=True 原變 MAX_LR。
    _d = _strict_float(default)
    if _d is None or not math.isfinite(_d) or _d <= 0:
        _d = DEFAULT_LR
    _d = min(_d, MAX_LR)
    value = _strict_float(lr)
    if value is None or not math.isfinite(value) or value <= 0:
        return _d
    return min(value, MAX_LR)
# 溫度退火（僅訓練動作採樣，pi 訓練目標不變）：episode 前
# TEMP_MOVES 步 tau=1.0（依 pi 採樣，開局多樣性），其後
# TEMP_DECAY_MOVES 步指數衰減至 tau=0.1（pi^10 近 argmax，
# 終盤貪婪使勝負 z 訊號乾淨），之後維持 0.1。
# 30 步約涵蓋雙方前 5-7 回合的關鍵開局選擇（AlphaZero
# 西洋棋同為前 30 步 tau=1）。
TEMP_MOVES = 30
TEMP_DECAY_MOVES = 30
TAU_INIT = 1.0
TAU_FINAL = 0.1
# 每 episode 梯度更新次數（auto）：traj 每 16 步 1 次、
# 上限 8 次。舊版每 episode 僅 1 次（batch 128），buffer
# 25000 中每樣本期望被用約 1.6 次即被淘汰，樣本效率低；
# auto 約 4-5 次（traj ~70-80 步）提升至約 6-8 次。
# CPU 成本：一次 batch128 前向+反向遠小於一個 episode 的
# MCTS 葉評估（traj 步 x sims 32 次 batch1 前向，約
# 2000+ 次），8 次上限對 episode 耗時影響可忽略，同時
# 避免對同一 buffer 過度重複更新造成過擬合/不穩定。
# Step83 審計量化：池 25000 在固定更新率下只增加陳舊度
# （平均樣本年齡約 192 episodes），重用率與池大小無關。
# 縮池至 8000（約 123 ep 窗口、平均年齡約 61 ep）並把
# auto 更新升至 traj 每 8 步 1 次、上限 16（65 步約 8 次），
# 新樣本更快被學、梯度成本相對 MCTS 蒐集可忽略。
REPLAY_BUFFER_CAP = 8000
TRAJ_STEPS_PER_UPDATE = 8
MAX_UPDATES_PER_EPISODE = 16
# 線B27：explicit updates 上限（同沙盒 planned steps 夾 64）；
# 原 explicit=1e9 每 episode 無界梯度更新整輪訓練卡死。
MAX_EXPLICIT_UPDATES_PER_EPISODE = 64
# 線B29：單樹 sims 上限。live clamp 64、訓練預設 32，
# 明確 --sims 可高於 live 上限做強搜尋，但 1e9/1e18
# 原使單步搜尋永不結束（整輪訓練/live 卡死）；4096
# 遠高於任何合理設定，僅防呆不改正常語意。
MAX_TREE_SIMS = 4096
# 線B29：平行樹數上限（plan_turn_safe num_trees 上限 32；
# 直接呼叫 run_parallel 原可傳入上萬 pools 無界建樹）。
MAX_PARALLEL_TREES = 64


def apply_dirichlet_noise(priors, alpha: float = DIRICHLET_ALPHA,
                          epsilon: float = DIRICHLET_EPSILON,
                          rng=None) -> np.ndarray:
    """根節點先驗混入 Dirichlet 噪聲（Step41A，純函式）。

    回傳 (1-eps)*priors + eps*Dir(alpha,...,alpha)，總和
    維持 1（priors 總和為 1 時）。alpha<=0 或 epsilon<=0
    回傳 priors 的複本（不消耗 rng，live 關閉時行為與
    隨機流皆不變）；epsilon 夾至 [0, 1]。rng 可注入
    np.random.RandomState / Generator（皆有 dirichlet），
    None 用全域 np.random（訓練以 seed 控制）。
    """
    try:
        p = np.asarray(priors, dtype=np.float64).reshape(-1).copy()
    except (TypeError, ValueError):
        return np.zeros(0, dtype=np.float64)  # 線B27：字串先驗原崩潰
    alpha = _strict_float(alpha)
    epsilon = _strict_float(epsilon)
    if alpha is None or epsilon is None:
        return p  # 線B32/F32：bool/np.bool_/字串不捏造噪聲
    # 線C14：alpha 非有限（NaN/Inf）dirichlet 會產出全 NaN
    # 先驗污染整棵樹；epsilon NaN 同樣停用噪聲（Inf 夾 1
    # 維持既有 >1 夾限語意）。
    if not math.isfinite(alpha) or math.isnan(epsilon) \
            or alpha <= 0 or epsilon <= 0 or p.size == 0:
        return p
    epsilon = min(1.0, epsilon)
    # 線B27：噪聲開啟時先驗含 NaN/Inf/負值原混出 NaN 先驗；
    # 清理重正規化（全壞退均勻），關閉時維持原樣回傳契約。
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    p = p / p.sum() if p.sum() > 0 else np.full(
        p.size, 1.0 / p.size)
    source = rng if rng is not None else np.random
    try:
        noise = np.asarray(source.dirichlet([alpha] * p.size),
                           dtype=np.float64).reshape(-1)
    except Exception:
        return p
    # 線B29：alpha 極大（1e308）dirichlet 回全零噪聲，
    # 混後先驗總和變 1-epsilon 破壞總和=1 契約（apply_leaf
    # 會重正規化，但純函式呼叫端不一定）；噪聲總和異常
    # 回原先驗，正常噪聲先重正規化再混。
    if noise.size != p.size or not np.isfinite(noise).all() \
            or noise.sum() <= 0 or (noise < 0).any():
        return p
    noise = noise / noise.sum()
    return (1.0 - epsilon) * p + epsilon * noise


def temperature_for_step(step: int, temp_moves: int = TEMP_MOVES,
                         tau_init: float = TAU_INIT,
                         tau_final: float = TAU_FINAL,
                         decay_moves: int = TEMP_DECAY_MOVES) -> float:
    """訓練採樣溫度（Step41A，純函式）：依 episode 內步數退火。

    step < temp_moves 回 tau_init；其後 decay_moves 步內
    指數內插至 tau_final；之後維持 tau_final。單調不增
    （tau_final <= tau_init 時）。tau_final<=0 表示衰減終點
    為 argmax（sample_action_from_pi 處理），內插以
    max(tau_final, 1e-3) 計算避免 log(0)，終點回傳原值。
    """
    # 線B20：壞 step/tau/decay 原 int(NaN) 崩潰或回傳 NaN
    # 溫度使採樣機率全 NaN；非有限回退預設值。
    def _f(v, default):
        v = _strict_float(v)
        if v is None:
            return float(default)
        return v if math.isfinite(v) else float(default)
    step = max(0, int(_f(step, 0)))
    temp_moves = max(0, int(_f(temp_moves, TEMP_MOVES)))
    decay_moves = _f(decay_moves, TEMP_DECAY_MOVES)
    tau_init = _f(tau_init, TAU_INIT)
    if tau_init <= 0:
        tau_init = float(TAU_INIT)  # 線B27：負起始溫度原全程 argmax
    tau_final = _f(tau_final, TAU_FINAL)
    if step < temp_moves:
        return float(tau_init)
    if decay_moves <= 0 or step >= temp_moves + decay_moves:
        return float(tau_final)
    t = (step - temp_moves) / float(decay_moves)
    lo = max(float(tau_final), 1e-3)
    return float(math.exp(
        math.log(max(float(tau_init), 1e-3)) * (1.0 - t)
        + math.log(lo) * t))


def sample_action_from_pi(pi, tau: float = 1.0, rng=None) -> int:
    """依 pi^(1/tau) 採樣動作（Step41A，純函式）。

    tau=1 等同舊版 np.random.choice(p=pi)；tau 越小越趨近
    argmax；tau<=0 直接 argmax（同分取最小索引，確定性）。
    pi 總和 <=0（無子節點等異常）回 argmax 不崩潰。
    以 log 域計算避免小 tau 時 pi^(1/tau) 下溢全零。
    rng 可注入 RandomState/Generator，None 用全域 np.random。
    注意：pi 本身不被修改——訓練目標維持 visits 分布。
    """
    if np.asarray(pi).dtype.kind == "b":
        return 158  # 線B32：bool pi 原捏造機率質量
    try:
        p = np.asarray(pi, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return 158  # 線B27：字串 pi 原崩潰整局蒐集；結束回合保底
    if p.size == 0:
        return 158
    # 線B20：pi 非有限/負值清理（原 Inf 使 scaled 全 NaN
    # 採樣崩潰）；tau 壞值回退 1.0。
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    if tau is None:
        tau = 0.0
    else:
        _tau = _strict_float(tau)
        tau = _tau if _tau is not None else 1.0
    if not math.isfinite(tau):
        tau = 1.0
    if tau <= 0 or p.sum() <= 0:
        return int(np.argmax(p))
    with np.errstate(divide="ignore"):
        log_p = np.where(p > 0, np.log(np.maximum(p, 1e-300)),
                         -np.inf)
    scaled = log_p / tau
    scaled = scaled - scaled.max()
    probs = np.exp(scaled)
    probs /= probs.sum()
    source = rng if rng is not None else np.random
    try:
        return int(source.choice(p.size, p=probs))
    except Exception:
        return int(np.argmax(p))  # 線B27：壞 rng 原崩潰整局


def unvisited_q(parent_q: float,
                fpu_reduction: float = FPU_REDUCTION) -> float:
    """未訪問子節點的 FPU Q 值（Step41A，純函式）。

    parent_q 必須已換算為「在父節點行動的玩家」視角
    （Step37 視角契約，換算在 _DeterminizedTree 選擇迴圈）。
    結果夾至 [-1, 1]：未知動作不應比必敗（-1）更差。
    """
    # 線C14：NaN 父 Q/reduction 原經 min/max 夾成 1.0，
    # 未訪問動作恆最佳、搜尋退化廣度優先；NaN 父 Q 以 0、
    # NaN reduction 以預設值計。
    parent_q = _strict_float(parent_q)
    if parent_q is None or math.isnan(parent_q):
        parent_q = 0.0
    fpu_reduction = _strict_float(fpu_reduction)
    if fpu_reduction is None:
        fpu_reduction = FPU_REDUCTION
    if math.isnan(fpu_reduction):
        fpu_reduction = FPU_REDUCTION
    return float(max(-1.0, min(1.0, parent_q - fpu_reduction)))


def gradient_updates_for_episode(
        traj_len: int, updates_per_episode: int = None) -> int:
    """每 episode 梯度更新次數（Step41A，純函式）。

    updates_per_episode 明確給定時用之（>=0，0=不更新）；
    None（auto）依 traj 長度比例：每 TRAJ_STEPS_PER_UPDATE
    步 1 次，夾至 [1, MAX_UPDATES_PER_EPISODE]。
    """
    # 線B20：壞 updates/traj 原 int(NaN/Inf/字串) 崩潰整輪
    # 訓練；壞 explicit 回退 auto、壞 traj 以 0 計（auto 下限 1）。
    if updates_per_episode is not None:
        _u = _strict_float(updates_per_episode)
        if _u is not None and math.isfinite(_u):
            return max(0, min(MAX_EXPLICIT_UPDATES_PER_EPISODE,
                              int(_u)))
    _t = _strict_float(traj_len)
    if _t is None:
        _t = 0.0
    auto = (int(_t) if math.isfinite(_t) else 0) \
        // TRAJ_STEPS_PER_UPDATE
    return max(1, min(MAX_UPDATES_PER_EPISODE, auto))


def clip_gradients(model, max_norm: float = GRAD_CLIP_NORM,
                   clip_fn=None):
    """梯度全域範數裁剪（Step41A）；回傳裁剪前範數或 None。

    max_norm None/<=0 停用（回 None，不呼叫 clip_fn）。
    clip_fn 可注入（測試）；預設 torch.nn.utils.
    clip_grad_norm_。stub 環境無 utils 時回 None 不崩潰
    （真實 torch 恆有此函式）。
    """
    if max_norm is None:
        return None
    # 線F26/F32：bool/np.bool_/字串回預設上限（顯式 0
    # 停用語意不變）。
    max_norm = _strict_float(max_norm)
    if max_norm is None:
        max_norm = GRAD_CLIP_NORM
    if not math.isfinite(max_norm):
        # NaN/Inf 傳入 clip 會使梯度全 NaN，回退預設上限
        max_norm = GRAD_CLIP_NORM
    if max_norm <= 0:
        return None
    fn = clip_fn
    if fn is None:
        fn = getattr(getattr(torch.nn, "utils", None),
                     "clip_grad_norm_", None)
    if fn is None:
        return None
    return fn(model.parameters(), max_norm)


# --- 批次葉節點評估（Step 3）---
# evaluator 介面：callable(states) -> (logits, values)
#   states: list[(g, hand, my_b, opp_b, card_ids19)]（numpy；
#   舊 4 元組相容，card_ids 缺席=present 全 unknown）
#   logits: (batch, ACTION_SIZE) numpy；values: (batch,) numpy
# 單樹路徑以 batch=1 呼叫、平行 8 樹以 batch<=8 呼叫，語意相同。

def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def evaluate_states_batch(forward, states: list, buffers: list = None) -> tuple:
    """把多個葉節點狀態堆疊成單次 forward 呼叫（純函式骨架）。

    forward 接受堆疊後的 (g, hand, my_b, opp_b, card_ids)
    numpy tuple（card_ids int64 (batch,19)），
    回傳 (logits, values)。空清單回空陣列且不呼叫 forward。

    Step 17：buffers 為可重用的堆疊緩衝（list of 4 arrays，
    由 make_torch_evaluator 持有）；形狀相符時直接寫入重用，
    免每輪 np.stack 配置。forward 同步執行、回傳後緩衝才會
    被下一輪覆寫，故重用安全。未提供 buffers 時行為不變。
    """
    if not states:
        return (np.zeros((0, ACTION_SIZE), dtype=np.float32),
                np.zeros((0,), dtype=np.float32))
    batch = len(states)
    # 線C15：先正規化為 float32 ndarray（list/int64 原在
    # buffer 重用第二輪 .shape 崩潰、torch Linear dtype
    # 不符崩潰），並驗正規形狀——舊 GLOBAL18/ITEM16
    # 狀態原被放行進 forward 才以晦澀錯誤崩潰。
    _want = ((GLOBAL_DIM,), (9, ITEM_DIM),
             (5, ITEM_DIM), (5, ITEM_DIM))
    try:
        norm = []
        for state in states:
            if len(state) not in (4, 5):
                raise ValueError("狀態須為 4 或 5 元組")
            parts = tuple(np.asarray(part, dtype=np.float32)
                          for part in state[:4])
            if len(state) == 5:
                ids = np.asarray(state[4])
                if ids.shape != (19,) or ids.dtype.kind not in "iu":
                    raise ValueError("card_ids 須為 (19,) 整數")
                ids = ids.astype(np.int64)
            else:
                ids = np.zeros(19, dtype=np.int64)
                # present 槽 unknown、空格 pad（依 item 列）
                present = np.concatenate([
                    np.abs(parts[1]).sum(-1) > 1e-6,
                    np.abs(parts[2]).sum(-1) > 1e-6,
                    np.abs(parts[3]).sum(-1) > 1e-6])
                ids[present] = UNKNOWN_IDX
            norm.append(parts + (ids,))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"批次狀態無法正規化：{exc}") from exc
    _shapes = [tuple(part.shape for part in state[:4])
               for state in norm]
    if any(sh != _want for sh in _shapes):
        raise ValueError(
            f"批次狀態形狀不一致：須為 {_want}，收到 {_shapes}")
    _reuse = isinstance(buffers, list) and len(buffers) in (4, 5)
    if _reuse and len(buffers) == 4:
        buffers.append(None)
    if _reuse and all(
            isinstance(buffers[i], np.ndarray)
            and buffers[i].dtype == (np.int64 if i == 4
                                     else np.float32)
            and buffers[i].shape == (batch,) + (
                (19,) if i == 4 else _want[i])
            for i in range(5)):
        for i in range(5):
            for j, state in enumerate(norm):
                buffers[i][j] = state[i]
        stacked = tuple(buffers)
    else:
        stacked = tuple(np.stack([st[i] for st in norm])
                        for i in range(5))
        if _reuse:
            buffers[:] = list(stacked)
    # 非有限特徵（encode 異常）清 0 不污染整批推論；
    # stacked 為堆疊複本/buffer，in-place 不動呼叫端陣列。
    for arr in stacked[:4]:
        if not np.isfinite(arr).all():
            np.nan_to_num(arr, copy=False, nan=0.0,
                          posinf=0.0, neginf=0.0)
    # 線B29：forward 回傳損壞（None/非二元組/字串 logits）
    # 原 TypeError/晦澀 ValueError 崩潰；明示 ValueError。
    try:
        logits, values = forward(stacked)
        _lg, _vl = _to_numpy(logits), _to_numpy(values)
        # 線B32：字串/bool 回傳原 astype 捏造 logits/value
        if np.asarray(_lg).dtype.kind not in "iuf" \
                or np.asarray(_vl).dtype.kind not in "iuf":
            raise ValueError("logits/values 非數值型別")
        logits = np.asarray(_lg, dtype=np.float64)
        values = np.asarray(_vl, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"批次推論回傳格式錯誤：{exc}") from exc
    # 模型線E2：回傳列數不符時呼叫端 zip/index 會靜默
    # 丟葉或錯位，明示報錯不假裝批次成功。
    if logits.shape != (batch, ACTION_SIZE) \
            or values.shape != (batch,):
        raise ValueError(
            "批次推論回傳 shape "
            f"logits{logits.shape}/values{values.shape} != "
            f"({batch}, {ACTION_SIZE})/({batch},)")
    # 線C15：模型輸出非有限原直接回傳，MCTS 先驗/value
    # 全 NaN（apply_leaf 另有防護，沙盒/評估路徑無）；
    # logits NaN/-Inf 視極低、+Inf 視極高，value
    # NaN->0 並夾 tanh 值域 [-1,1]。
    logits = np.nan_to_num(
        logits.astype(np.float64, copy=False),
        nan=-1e9, posinf=1e9, neginf=-1e9)
    values = np.clip(np.nan_to_num(
        values.astype(np.float64, copy=False),
        nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    return (logits.astype(np.float32, copy=False),
            values.astype(np.float32, copy=False))


def make_torch_forward(model, device):
    """把 SVAlphaNetV2 包成 evaluate_states_batch 的 forward。"""
    def forward(stacked):
        # Step 17：堆疊緩衝本身即 contiguous，避免 ascontiguousarray
        # 的額外檢查/複本；僅非連續時才轉換。
        tensors = [
            torch.from_numpy(
                arr if arr.flags["C_CONTIGUOUS"]
                else np.ascontiguousarray(arr)).to(device)
            for arr in stacked
        ]
        with torch.no_grad():
            logits, values = model(*tensors)
        return logits, values
    return forward


def make_torch_evaluator(model, device):
    forward = make_torch_forward(model, device)
    buffers: list = [None, None, None, None, None]
    return lambda states: evaluate_states_batch(forward, states, buffers)


def _derive_chance_rng(rng) -> FastRNG:
    """chance 專用種子流（與 determinization/Dirichlet 分離）。

    傳入 rng 時只抽一顆 64-bit 種子衍生獨立流，之後 chance
    消耗不擾動呼叫端 rng 的後續序列（僅種子抽取本身推進
    一步）；未傳入（live）以系統熵播種。
    """
    getrandbits = getattr(rng, "getrandbits", None)
    if callable(getrandbits):
        try:
            return FastRNG(int(getrandbits(64)))
        except Exception:
            pass
    rand = getattr(rng, "random", None)
    if callable(rand):
        try:
            return FastRNG(int(float(rand()) * (1 << 64)))
        except Exception:
            pass
    return FastRNG(random.getrandbits(64))


class _DeterminizedTree:
    """單一決定化平行宇宙的 MCTS，拆成 request/apply 兩段。

    request_leaf() 推進選擇階段並回傳待評估葉狀態（終局則就地
    回傳並繼續下一 sim）；apply_leaf(logits, value) 展開並回傳。
    如此多棵樹可先各自 request、合併成一批評估、再逐棵 apply，
    達成 batch_size=num_trees 的批次推論，搜尋語意與循序版相同。
    """

    def __init__(self, root_env, db, hidden_pool, sims: int = 30,
                 fpu_reduction: float = FPU_REDUCTION,
                 dirichlet_alpha: float = 0.0,
                 dirichlet_epsilon: float = 0.0, rng=None,
                 gumbel_target: bool = False):
        # Step41A：FPU 預設啟用（訓練/live 皆然，見常數註解）；
        # Dirichlet 噪聲預設關（alpha=epsilon=0），僅訓練
        # 路徑傳入開啟，live 行為與隨機流不變。
        self.db = db
        # 線C14：sims 非有限/非數值原使 done 永假且 pi 全零
        # （NaN）或直接崩潰（None/Inf）；回退預設 30、至少 1
        # （sims=1 展開根節點，pi 回退先驗見 result）。
        try:
            self.sims = 30 if isinstance(sims, bool) \
                else max(1, min(MAX_TREE_SIMS, int(sims)))
        except (TypeError, ValueError, OverflowError):
            self.sims = 30
        def _finite_or(value, default):
            if isinstance(value, bool):
                return default  # 線B32：True 原變 fpu/alpha/eps=1
            try:
                value = float(value)
            except (TypeError, ValueError):
                return default
            return default if math.isnan(value) else value
        # 線F22：fpu=±Inf 原穿過 _finite_or（僅擋 NaN），
        # 未訪問 Q 恆夾 -1/+1 搜尋退化；非有限回預設。
        _fpu = _finite_or(fpu_reduction, FPU_REDUCTION)
        self.fpu_reduction = _fpu if math.isfinite(_fpu) \
            else FPU_REDUCTION
        self.dirichlet_alpha = _finite_or(dirichlet_alpha, 0.0)
        self.dirichlet_epsilon = _finite_or(
            dirichlet_epsilon, 0.0)
        self._rng = rng
        self.gumbel_target = bool(gumbel_target)
        self.base_sim = root_env.clone()
        opp = 1 - self.base_sim.active
        # 線F22：pool=None/含非 dict 原崩潰或污染 sim；
        # pool 不足（無構築資料 fallback 空池）原把對手
        # 手牌/牌庫抹小甚至清空，encode 張數失真且抽乾
        # 判負假觸發。不足部分以原手牌+牌庫（live 為
        # 未知牌佔位）補齊，恆保留實際張數；過長截斷
        # 維持線F20 語意。
        try:
            pool = [c for c in list(hidden_pool or [])
                    if isinstance(c, dict)]
        except TypeError:
            pool = []
        # 線LT255 likelihood-weighted determinization：
        # pool 切手牌/牌庫依公開證據（對手 max_pp 費用
        # 節奏、墓地/場上已打出同名）似然加權，取代均勻
        # shuffle；只讀公開欄位，不讀對手手牌/牌庫身分。
        # pool 不足改 fill_hidden_pool 補齊（舊版以原
        # 手牌+牌庫身分補，先驗不足時偷看；live 原手牌
        # 本為 unknown_hand 佔位故行為近似不變，訓練
        # 路徑 pool 恆足量不觸發）。加權失敗退回均勻
        # shuffle＋原補齊，不讓搜尋崩潰。
        h_len = len(self.base_sim.hands[opp])
        need = h_len + len(self.base_sim.decks[opp])
        try:
            from alphazero_search import (
                determinization_weights, fill_hidden_pool,
                weighted_pool_order)
            pool = weighted_pool_order(
                pool,
                determinization_weights(
                    self.base_sim, self.base_sim.active, pool),
                self._rng if self._rng is not None else random)
            pool = fill_hidden_pool(
                pool, need, self.base_sim, self.base_sim.active)
        except Exception:
            random.shuffle(pool)
            pool = pool[:need]
            if len(pool) < need:
                original = (self.base_sim.hands[opp]
                            + self.base_sim.decks[opp])
                pool = pool + original[len(pool):need]
        self.base_sim.hands[opp] = pool[:h_len]
        self.base_sim.decks[opp] = pool[h_len:]
        # chance 修復：自己牌庫在 determinized 世界洗牌。
        # 剩餘牌庫組成是公開資訊（自己構築減已見），但順序
        # 未知；舊版保留 env 真實序，老師等於偷看自己抽牌，
        # 標籤有 chance 樂觀偏差。只洗未公開的剩餘牌庫，
        # 手牌/已打出不動；每棵樹一世界（樹內固定、樹間
        # 不同），與對手 pool 重排/likelihood weighting 分離。
        # 註：若有效果已公開牌庫頂順序（看頂/排列），此洗牌
        # 會抹掉該資訊，屬已知近似（見設計文件）。
        self._chance_rng = _derive_chance_rng(self._rng)
        self._chance_rng.shuffle(
            self.base_sim.decks[self.base_sim.active])
        self.root = MCTSNode(1.0)
        self.root_val = 0.0
        self.sims_done = 0
        # 線BC255：節點量觀測（預算稽核）。每 sim 至多展開
        # 1 節點，節點總數 <= 1 + sims x 合法動作數；
        # 計數供 deadline 降級時回報實際搜尋量。
        self.nodes_created = 1
        self._pending = None  # (sim, node, path, mask)

    @property
    def done(self) -> bool:
        return self.sims_done >= self.sims and self._pending is None

    def request_leaf(self):
        """回傳待評估的葉狀態 tuple；全部 sim 完成回 None。"""
        while self._pending is None and self.sims_done < self.sims:
            sim = self.base_sim.clone()
            # chance 修復：每 sim 對 chance RNG 重播種。舊版
            # base_sim.rng 永不推進、每 sim clone 同一狀態，
            # 隨機效果/抽牌在所有 sim 走同一序列，老師標籤
            # 把單一 chance 結果當確定事實。seed() 經
            # SplitMix 攪拌，相鄰種子序列不相關；chance 流
            # 與 determinization/Dirichlet 分離，不破壞
            # likelihood weighting。啟用屬標籤語意改版，
            # 須隔離舊 buffer。
            sim.rng.seed(self._chance_rng.getstate())
            self._chance_rng.random()
            node = self.root
            path = [(node, sim.active)]
            _illegal = False
            while node.children and not sim.done:
                # Step 17：手寫選擇迴圈取代 max+lambda（熱路徑
                # 每 sim 每層呼叫），UCB 公式與 tie-breaking
                # （先到者勝）與原 max 語意相同。
                sqrt_n = math.sqrt(node.visits + 1)
                # Step41A FPU：未訪問子節點 Q = 父 Q - reduction，
                # 取代舊版恆 0。父 Q 須換算為在父節點行動的
                # 玩家（sim.active）視角：node.value_sum 為
                # 「移動到此節點的 mover」（path[-1]，root 為
                # root active）視角（Step37A），結束回合到達
                # 時 mover != sim.active，須取負號，否則 FPU
                # 在對手回合節點方向反轉。已訪問子節點 Q 本就
                # 是 sim.active 視角，不受影響。
                parent_q = (node.q if path[-1][1] == sim.active
                            else -node.q)
                fpu_q = unvisited_q(parent_q, self.fpu_reduction)
                act, child, best_score = None, None, None
                for cand_act, cand in node.children.items():
                    score = ((cand.value_sum / cand.visits
                              if cand.visits else fpu_q)
                             + PUCT_C * cand.prior * sqrt_n
                             / (1 + cand.visits))
                    if best_score is None or score > best_score:
                        act, child, best_score = cand_act, cand, score
                # Step37A：path 記錄「採取此動作的玩家」（mover），
                # 不是到達節點後的 sim.active。節點 value_sum 恆為
                # mover 視角，父節點選擇時 child.q 才是父玩家視角；
                # 結束回合後 active 翻轉，舊版記到達後玩家使
                # end-turn 子節點 Q 變成對手視角，落後時 Q 為正
                # （對手領先）被誤判最佳，pi 教模型落後就跳過回合
                # （訓練評估新 vs 隨機 0勝30敗根因）。
                mover = sim.active
                try:
                    _stepped = sim.step(
                        act, skip_validation=True)
                except Exception:
                    # Step338 平行路徑：chance 重播種後子
                    # 節點在不同隨機未來重訪，展開時合法的
                    # 槽位動作可能指向空槽，sim.step 內部
                    # IndexError（alphazero_search 已修，
                    # 本樹同形未修）。與非法動作同路徑：
                    # 該子節點記低值、sim 丟棄，不崩整棵樹。
                    _stepped = False
                if _stepped is False:
                    self._backprop(
                        path + [(child, mover)], -0.5, mover)
                    self.sims_done += 1
                    _illegal = True
                    break
                node = child
                path.append((node, mover))
            if _illegal:
                continue
            if sim.done:
                # Step55：終局值零和對稱，勝+1/敗-1/和0
                leaf_val = outcome_reward(sim.winner, sim.active)
                # 線B32：和局雙方各 -1（非零和），原 backprop
                # 取負使 root 拿到 +0.8、搜尋偏好拖和；
                # 和局對所有節點同值回傳，不取負。
                self._backprop(
                    path, leaf_val, sim.active,
                    symmetric=sim.winner not in (0, 1)
                    or isinstance(sim.winner, bool))
                self.sims_done += 1
                continue
            mask = sim.get_legal_mask()
            # 線ME255：有合法打臉時搜尋不展開結束回合
            # （免費傷害不漏，pi 不教空過）。
            if any(127 + _i * 6 < len(mask)
                   and mask[127 + _i * 6] > 0 for _i in range(5)):
                mask = np.array(mask, copy=True)
                if len(mask) > 158:
                    mask[158] = 0
            # Step 17：pending 只存合法動作索引，apply 時僅對
            # 合法子集做 softmax（原版對 160 維全做 exp 再以
            # mask 清零重正規化，數學等價但浪費）。
            legal = np.flatnonzero(mask)
            self._pending = (sim, node, path, legal)
            return sim.encode_structured_state(self.db)
        return None

    def apply_leaf(self, logits, value: float):
        if self._pending is None:
            raise RuntimeError(
                "apply_leaf 無待評估葉節點（未 request 或重複 apply）")
        sim, node, path, legal = self._pending
        self._pending = None
        # 線C14：value 非有限原直接回傳污染 value_sum/Q/root
        # value（NaN 搜尋全程比較失效、Inf Q 無界）；NaN 以 0、
        # 其餘夾 [-1, 1]（value 尺度契約）。
        try:
            value = 0.0 if isinstance(value, (bool, str)) \
                else float(value)
        except (TypeError, ValueError):
            value = 0.0
        if math.isnan(value):
            value = 0.0
        value = max(-1.0, min(1.0, value))
        if len(legal):
            try:
                if np.asarray(logits).dtype.kind not in "iuf":
                    raise ValueError("logits 非數值型別")
                logits_arr = np.asarray(logits, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                # 線B29：dict/ragged logits 原 TypeError 崩潰
                raise ValueError(
                    f"MCTS 擴展 logits 格式錯誤：{exc}") from exc
            if logits_arr.ndim != 1 or len(logits_arr) <= int(
                    legal.max()):
                raise ValueError(
                    "MCTS 擴展 logits 維度不足："
                    f"shape{logits_arr.shape}，合法動作最大索引 "
                    f"{int(legal.max())}（ACTION_SIZE={ACTION_SIZE}）")
            # 線AR254：合法子集通常僅數十個，numpy 小陣列
            # 多次分派（isposinf/isfinite/where/exp/sum）開銷
            # 遠大於運算本身（量測約 70us vs 純 Python 24us，
            # 每 Alt+S 約 1120 葉）。改純 Python softmax，
            # 語意逐項相同：線C14 非有限處理（+Inf 動作均分
            # 質量、NaN/-Inf 質量 0、全非有限退均勻）。
            vals = [float(logits_arr[a]) for a in legal]
            n_pos_inf = sum(1 for v in vals if v == math.inf)
            if n_pos_inf:
                probs = [1.0 / n_pos_inf if v == math.inf
                         else 0.0 for v in vals]
            else:
                finite_vals = [v for v in vals
                               if math.isfinite(v)]
                if finite_vals:
                    peak = max(finite_vals)
                    exps = [math.exp(v - peak)
                            if math.isfinite(v) else 0.0
                            for v in vals]
                    total = sum(exps)
                    probs = [e / total for e in exps]
                else:
                    probs = [1.0 / len(vals)] * len(vals)
            clean_probs = list(probs)
            if node is self.root:
                # Step41A：僅根節點展開時混 Dirichlet 噪聲
                # （訓練專用，預設 alpha=epsilon=0 時
                # apply_dirichlet_noise 原樣回傳且不消耗 rng；
                # 非根節點先驗恆為模型輸出，AlphaZero 語意）。
                probs = [float(p) for p in apply_dirichlet_noise(
                    probs, self.dirichlet_alpha,
                    self.dirichlet_epsilon, rng=self._rng)]
            # 線C14：擴展不變量——先驗有限、非負、總和 1
            # （噪聲 rng 異常回傳亦不污染子節點）。
            probs = [p if math.isfinite(p) and p > 0.0 else 0.0
                     for p in probs]
            total = sum(probs)
            if total <= 0:
                probs = [1.0 / len(legal)] * len(legal)
            else:
                probs = [p / total for p in probs]
            clean_probs = [
                p if math.isfinite(p) and p > 0.0 else 0.0
                for p in clean_probs]
            _ct = sum(clean_probs)
            clean_probs = ([p / _ct for p in clean_probs]
                           if _ct > 0 else list(probs))
            for a, prob, cp in zip(legal, probs, clean_probs):
                node.children[int(a)] = MCTSNode(
                    float(prob), float(cp))
            self.nodes_created += len(legal)
        if self.sims_done == 0:
            self.root_val = value
        self._backprop(path, value, sim.active)
        self.sims_done += 1

    @staticmethod
    def _backprop(path, leaf_val: float, leaf_player: int,
                  symmetric: bool = False):
        # leaf_val 為 leaf_player（葉狀態 active）視角；path 每
        # 節點的 player 為 mover（root 為 root active），
        # value_sum 累積 mover 視角值（Step37A，見 request_leaf）。
        # symmetric=True（和局 -1 雙方同值）不取負（線B32）。
        for n, player in reversed(path):
            n.visits += 1
            n.value_sum += leaf_val if symmetric \
                or player == leaf_player else -leaf_val

    def root_action_stats(self) -> dict:
        """root 各動作 {action: (visits, q)}（Step 24 防呆依據）。"""
        return {int(a): (int(c.visits), float(c.q))
                for a, c in self.root.children.items()}

    def result(self) -> tuple:
        pi = np.zeros(ACTION_SIZE, dtype=np.float32)
        for a, c in self.root.children.items():
            pi[a] = c.visits
        # Step 24: root value 改為 root 子節點 visit 加權 Q，
        # 取代「第一次葉評估」單點值——單點 value 飽和至 -1
        # 時勝率直接顯示 0.0%，與搜尋整體評估脫節。
        total_visits = sum(c.visits for c in self.root.children.values())
        if total_visits == 0 and self.root.children:
            # 線C14：sims=1 只展開根節點、子節點未訪問，
            # pi 原全零（argmax 可能選非法動作、訓練目標
            # 無效）；回退根先驗分布。
            for a, c in self.root.children.items():
                pi[a] = max(0.0, c.clean_prior) \
                    if math.isfinite(c.clean_prior) else 0.0
            if pi.sum() <= 0:
                for a in self.root.children:
                    pi[a] = 1.0
        if total_visits > 0:
            root_val = sum(c.value_sum
                           for c in self.root.children.values()
                           ) / total_visits
            root_val = max(-1.0, min(1.0, float(root_val)))
            if self.gumbel_target and self.root.children:
                # Gumbel completed-Q 目標（預設關）：未訪問
                # 合法動作不再恆 0、低 sims 目標粒度不再
                # 受 1/N 限制；root_val 與 visits/Q 語意不變。
                # v_mix 用網路 root value（self.root_val），
                # 不用 visit 加權值（系統性樂觀灌高未訪問）。
                acts = list(self.root.children)
                probs = gumbel_improved_policy(
                    [self.root.children[a].clean_prior
                     for a in acts],
                    [self.root.children[a].visits for a in acts],
                    [self.root.children[a].q for a in acts],
                    root_value=self.root_val)
                if probs.size == len(acts) and probs.sum() > 0:
                    pi = np.zeros(ACTION_SIZE, dtype=np.float32)
                    for a, pr in zip(acts, probs):
                        pi[a] = float(pr)
        elif self.root.visits > 0 and not self.root.children:
            # 線F22：終局根節點（首 sim 即終局、無展開）
            # root_val 原恆 0，勝局顯示 50%；root.q 為
            # root active 視角終局值。
            root_val = max(-1.0, min(1.0, float(self.root.q)))
        else:
            root_val = self.root_val
        return pi / (pi.sum() + 1e-8), root_val


def _evaluator_rows(evaluator, states):
    """evaluator 回傳列數驗證（線F22）。

    自訂 evaluator 列數短原 IndexError 崩潰、多列靜默
    錯位（線F20 僅批次推論路徑有驗）；明示 ValueError。
    """
    # 線B29：evaluator 回傳 None/純量/三元組/字串 logits
    # 原 unpack TypeError 崩潰（plan_turn_safe 還會誤認
    # 簽名不符重跑一次）；統一明示 ValueError。
    try:
        logits, values = evaluator(states)
        # 線B32：字串/bool 回傳原 astype 捏造先驗/value
        if np.asarray(logits).dtype.kind not in "iuf" \
                or np.asarray(values).dtype.kind not in "iuf":
            raise ValueError("logits/values 非數值型別")
        logits = np.asarray(logits, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"MCTS evaluator 回傳格式錯誤：{exc}") from exc
    if logits.ndim != 2 or logits.shape[0] != len(states) \
            or values.shape[0] != len(states):
        raise ValueError(
            "MCTS evaluator 回傳列數不符："
            f"logits{logits.shape}/values{values.shape}，"
            f"states={len(states)}")
    return logits, values


def _valid_deadline(deadline):
    """線BC255：deadline 須為有限數值（perf_counter 絕對時刻）；
    bool/字串/NaN/Inf 一律視為無預算，不崩潰不誤截斷。"""
    if isinstance(deadline, bool):
        return None
    try:
        value = float(deadline)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _fill_budget_info(budget_info, trees, deadline_hit):
    if isinstance(budget_info, dict):
        budget_info["deadline_hit"] = bool(deadline_hit)
        budget_info["sims_done"] = [t.sims_done for t in trees]
        budget_info["sims_planned"] = [t.sims for t in trees]
        budget_info["nodes_created"] = sum(
            t.nodes_created for t in trees)


def run_single_determinized_tree(
    root_env: SVHeadlessEnv, model: SVAlphaNetV2, db: CardDatabase,
    device: torch.device, hidden_pool: list[dict], sims: int = 30,
    evaluator=None, fpu_reduction: float = FPU_REDUCTION,
    dirichlet_alpha: float = 0.0, dirichlet_epsilon: float = 0.0,
    rng=None, deadline=None, budget_info=None,
    gumbel_target: bool = False,
) -> tuple:
    """在固定一組貝葉斯抽樣對手手牌的平行宇宙中執行 MCTS（循序版）。

    Step41A：fpu_reduction 預設啟用；Dirichlet 噪聲預設關，
    僅訓練路徑傳入 alpha/epsilon 開啟。
    """
    if evaluator is None:
        evaluator = make_torch_evaluator(model, device)
    tree = _DeterminizedTree(
        root_env, db, hidden_pool, sims,
        fpu_reduction=fpu_reduction,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon, rng=rng,
        gumbel_target=gumbel_target)
    # 線BC255：逾時降級——deadline 到且已完成至少 1 sim
    # （根節點已展開、pi 至少有先驗/visits）即停，以部分
    # 搜尋結果回傳；未給 deadline（訓練路徑）語意不變。
    # 逾時上限約 1 次 evaluator 呼叫，無法中斷 evaluator
    # 本身（同步推論），此為降級粒度下限。
    deadline = _valid_deadline(deadline)
    deadline_hit = False
    while not tree.done:
        if deadline is not None and tree.sims_done >= 1 \
                and time.perf_counter() >= deadline:
            deadline_hit = True
            break
        state = tree.request_leaf()
        if state is None:
            break
        logits, values = _evaluator_rows(evaluator, [state])
        tree.apply_leaf(logits[0], float(values[0]))
    _fill_budget_info(budget_info, [tree], deadline_hit)
    return tree.result()


def run_parallel_determinized_trees(
    root_env: SVHeadlessEnv, model: SVAlphaNetV2, db: CardDatabase,
    device: torch.device, hidden_pools: list, sims: int = 20,
    evaluator=None, return_stats: bool = False,
    fpu_reduction: float = FPU_REDUCTION,
    dirichlet_alpha: float = 0.0, dirichlet_epsilon: float = 0.0,
    rng=None, deadline=None, budget_info=None,
    gumbel_target: bool = False,
) -> list:
    """多棵決定化樹平行搜尋，葉節點合併批次評估（batch<=len(pools)）。

    每輪每棵樹各 request 一個葉節點，合併為單次 evaluator 呼叫
    （實戰 num_trees=8 即 batch_size=8 的單次 PyTorch forward），
    再逐棵 apply。投票/截斷語意由呼叫端維持，與循序版等價：
    相同隨機種子與相同 evaluator 下結果一致（測試覆蓋）。
    Step41A：fpu_reduction 預設啟用（live 路徑）；Dirichlet
    噪聲預設關，live 不傳入即不啟用。rng 若提供由各樹依
    apply 順序共用（噪聲開啟時仍確定性）。
    """
    if evaluator is None:
        evaluator = make_torch_evaluator(model, device)
    # 線B29：hidden_pools=None/純量原 TypeError 崩潰、
    # 字串原逐字元建樹靜默搜尋假池、上萬 pools 無界
    # 建樹卡死；型別/數量明示 ValueError。
    if not isinstance(hidden_pools, (list, tuple)):
        raise ValueError(
            "hidden_pools 須為 list/tuple，收到 "
            f"{type(hidden_pools).__name__}")
    if len(hidden_pools) > MAX_PARALLEL_TREES:
        raise ValueError(
            f"hidden_pools 數量 {len(hidden_pools)} 超過上限 "
            f"{MAX_PARALLEL_TREES}")
    trees = [_DeterminizedTree(
        root_env, db, pool, sims, fpu_reduction=fpu_reduction,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon, rng=rng,
        gumbel_target=gumbel_target)
        for pool in hidden_pools]
    # 線BC255：逾時降級（同 run_single）。每輪開始前檢查；
    # 至少完成 1 輪（每樹根展開）才允許截斷，避免 pi 全零。
    # 原預算僅在 plan_turn_safe 步與步之間檢查，首步
    # 8 樹 x sims 葉評估可獨自超 target 數十倍（實測
    # target50ms/慢 evaluator 首步 2068ms）。
    deadline = _valid_deadline(deadline)
    deadline_hit = False
    while not all(t.done for t in trees):
        if deadline is not None and trees \
                and all(t.sims_done >= 1 for t in trees) \
                and time.perf_counter() >= deadline:
            deadline_hit = True
            break
        pending = []
        states = []
        for tree in trees:
            state = tree.request_leaf()
            if state is not None:
                pending.append(tree)
                states.append(state)
        if not states:
            break
        logits, values = _evaluator_rows(evaluator, states)
        for i, tree in enumerate(pending):
            tree.apply_leaf(logits[i], float(values[i]))
    _fill_budget_info(budget_info, trees, deadline_hit)
    if return_stats:
        # Step 24: 附 root 動作 visits/Q，供結束回合防呆判定
        # 「搜尋是否明確評估結束回合最佳」。
        return [(*t.result(), t.root_action_stats()) for t in trees]
    return [t.result() for t in trees]


# Step 24 結束回合防呆門檻：結束回合 Q 須比最佳有意義行動 Q 高
# 至少此差（value 尺度 [-1,1]）且票數佔比過半，才允許在
# 有合法行動時只建議結束回合，並附可驗證數字理由。
# Step 25C（Gemini 審查 Step24 採納 5+6）：防呆範圍由出牌
# (<117) 擴大至 meaningful = legal 扣除 {158}（含進化 117-121、
# 超進化 122-126、攻擊 127-156、額外 PP 157）；Q 證明另要求
# action_visits 最低門檻，單次葉評估 Q 不足以證明結束最佳。
END_TURN_Q_MARGIN = 0.15
END_TURN_VOTE_SHARE = 0.5
END_TURN_MIN_Q_VISITS = 3


def _action_kind(action: int) -> str:
    if action < 117:
        return "出牌"
    if 117 <= action <= 121:
        return "進化"
    if 122 <= action <= 126:
        return "超進化"
    if 127 <= action <= 156:
        return "攻擊"
    if action == 157:
        return "額外PP"
    if action == 158:
        return "結束回合"
    if 160 <= action <= 164:
        return "策動"
    if 165 <= action <= 245:
        return "融合"
    return "其他行動"


def choose_planned_action(votes, legal_mask, action_q=None,
                          action_visits=None, untrusted_actions=None) -> tuple:
    """規劃動作選擇 + 結束回合防呆（Step 24/25C 純函式）。

    回傳 (action, guard_info)。規則：
    - 只在合法動作中選票數最高者（票數全零時取第一個合法）。
    - 有 meaningful 合法行動（legal 扣除 158，含出牌/進化/
      超進化/攻擊/額外PP）而最佳為結束回合（158）時，除非
      搜尋明確證明結束回合最佳，否則改選票數最佳的
      meaningful 行動。明確證明 = 票數佔比 >=
      END_TURN_VOTE_SHARE 且結束 Q 比 meaningful 中最高 Q
      高 >= END_TURN_Q_MARGIN；若呼叫端提供 action_visits，
      結束與該最高 Q 行動的 visits 皆須 >=
      END_TURN_MIN_Q_VISITS（未提供 visits 時維持 Step24
      行為，僅 Q+票數判定；正式呼叫端 plan_turn_safe 恆傳）。
    - guard_info 含 overridden / allowed_end_turn / reason
      （附類別、票數、Q、visits 數字，可驗證）；舊欄位
      playable_actions / best_playable / best_playable_q
      保留相容（best_playable 現指最佳 meaningful 行動）。
    - Step31（Gemini 審查 Step29-30 #3）：untrusted_actions
      （未辨識手牌假卡動作）直接排除於最佳選擇之外，不再
      先選中再由呼叫端強制改 158——否則假卡票數最高時會
      蓋掉合法攻擊/已知手牌，變成空過。扣除後無可信動作
      （或僅剩結束回合且 meaningful 全為 untrusted）時才
      回 158，reason 標明手牌辨識不足。
    """
    # 線F21：票數 NaN/Inf/負值原使佔比 nan%、最佳選擇任意；
    # 非有限/負票視為 0 票，轉換失敗視為全零（不崩潰）。
    if np.asarray(votes).dtype.kind not in "iuf":
        votes = np.zeros(0, dtype=np.float64)  # 線B32 bool/字串票
    else:
        try:
            votes = np.asarray(votes, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            votes = np.zeros(0, dtype=np.float64)
    votes = np.where(np.isfinite(votes) & (votes > 0), votes, 0.0)
    _mask_arr = np.asarray(legal_mask)
    if _mask_arr.dtype.kind not in "biuf":
        mask = np.zeros(0, dtype=bool)
    else:
        try:
            _mask_f = _mask_arr.astype(np.float64).reshape(-1)
        except (TypeError, ValueError):
            _mask_f = np.zeros(0, dtype=np.float64)
        # 線B32：NaN mask 原 flatnonzero 視為合法動作
        mask = np.isfinite(_mask_f) & (_mask_f > 0)
    # Step26D：159 為保留動作，mask 誤設時亦不可選/不可
    # 計入 meaningful（防呆改選時曾可能建議 159）。
    # 模型線B：策動160-164/融合165-245亦為合法規劃動作，
    # 僅保留159排除（原 a<=158 使搜尋永不建議策動/融合）。
    legal = [int(a) for a in np.flatnonzero(mask)
             if a < len(votes) and a < ACTION_SIZE and a != 159]
    # 線B32：votes/mask 超長原可建議 246+ 越界動作
    if not legal:
        return 158, {"overridden": False, "allowed_end_turn": True,
                     "meaningful_actions": [],
                     "playable_actions": [],
                     "reason": "無合法動作，結束回合"}
    # 線B29：untrusted 字串原逐字元成集合（"0" 不排除
    # 動作 0，未辨識假卡仍可被建議）；僅接受整數動作
    # 集合，bool/字串/浮點一律忽略不誤排除。
    untrusted = set()
    if isinstance(untrusted_actions, np.ndarray):
        untrusted_actions = untrusted_actions.reshape(-1).tolist()
    if isinstance(untrusted_actions, (list, tuple, set, frozenset)):
        # 線B32：np.int64 動作原被忽略、假卡仍可被建議
        untrusted = {int(a) for a in untrusted_actions
                     if isinstance(a, (int, np.integer))
                     and not isinstance(a, (bool, np.bool_))}
    meaningful = [a for a in legal
                  if a != 158 and a not in untrusted]
    playable = [a for a in legal
                if a < 117 and a not in untrusted]
    # Step31 #3：最佳只在可信合法動作中選，untrusted 不參選
    # （含票數佔比分母，見下方 total_votes）。
    trusted_legal = [a for a in legal if a not in untrusted]
    info = {"overridden": False, "allowed_end_turn": False,
            "meaningful_actions": meaningful,
            "playable_actions": playable,
            "untrusted_actions": sorted(untrusted & set(legal)),
            "reason": None}
    if not trusted_legal:
        info["allowed_end_turn"] = True
        info["reason"] = ("手牌辨識不足，合法動作皆為未辨識手牌，"
                          "結束回合，請重按 Alt+S")
        return 158, info
    best = max(trusted_legal, key=lambda a: (votes[a], -a))
    # 線ME255：有合法打臉永不允許 Q 證明結束回合，
    # 改選票數/Q 最佳打臉（免費傷害，Alt+S 不漏打）。
    _face = [a for a in meaningful
             if 127 <= a <= 156 and (a - 127) % 6 == 0]
    if best == 158 and _face:
        _q0 = action_q or {}
        def _qv(a):
            try:
                v = float(_q0.get(a))
                return v if math.isfinite(v) else -2.0
            except Exception:
                return -2.0
        _pick = max(_face, key=lambda a: (votes[a], _qv(a), -a))
        info["overridden"] = True
        info["reason"] = ("有合法打臉攻擊，結束回合改選"
                          f"打臉動作 {_pick}（免費傷害不漏）")
        return _pick, info
    if best != 158 or not meaningful:
        info["allowed_end_turn"] = best == 158
        if best == 158 and info["untrusted_actions"]:
            # meaningful 全被 untrusted 排除才落到結束回合：
            # 明示辨識不足，而非搜尋證明結束最佳。
            info["reason"] = ("手牌辨識不足，未辨識牌不建議打出，"
                              "結束回合，請重按 Alt+S")
        return best, info
    q = action_q or {}

    def _q(a):
        # 線F21：Q NaN/Inf 原可「證明」結束回合最佳或印 nan。
        try:
            v = q.get(a)
            f = float(v) if v is not None else None
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None
        return f if f is not None and math.isfinite(f) else None

    # 改選建議：票數最佳，票數同分以 Q 高者優先
    best_play = max(
        meaningful,
        key=lambda a: (votes[a],
                       _q(a) if _q(a) is not None else -2.0, -a))
    # Step31 #3：佔比分母只計可信動作，untrusted 票數不稀釋
    total_votes = float(sum(votes[a] for a in trusted_legal)) or 1.0
    end_share = float(votes[158] / total_votes)
    end_q = _q(158)
    # Q 證明須勝過 meaningful 中最高 Q，而非僅票數最佳者
    proof_candidates = [a for a in meaningful if _q(a) is not None]
    proof_action = (max(proof_candidates, key=lambda a: _q(a))
                    if proof_candidates else None)
    proof_q = _q(proof_action) if proof_action is not None else None
    q_margin = (end_q - proof_q
                if end_q is not None and proof_q is not None
                else None)
    visits = action_visits  # None=未提供；dict=正式路徑須達門檻

    def _visits(a):
        if visits is None or a is None:
            return None
        try:
            f = float(visits.get(a, 0) or 0)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return 0.0
        return f if math.isfinite(f) and f > 0 else 0.0

    end_visits = _visits(158)
    proof_visits = _visits(proof_action)
    visits_ok = (visits is None or (
        end_visits >= END_TURN_MIN_Q_VISITS
        and proof_visits is not None
        and proof_visits >= END_TURN_MIN_Q_VISITS))
    kinds = []
    for a in meaningful:
        k = _action_kind(a)
        if k not in kinds:
            kinds.append(k)
    kind_text = "/".join(kinds)
    info.update({
        "best_meaningful": best_play, "best_playable": best_play,
        "best_meaningful_kind": _action_kind(best_play),
        "meaningful_kinds": kinds,
        "end_turn_vote_share": round(end_share, 3),
        "end_turn_q": end_q,
        "best_meaningful_q": _q(best_play),
        "best_playable_q": _q(best_play),
        "proof_action": proof_action, "proof_q": proof_q,
        "q_margin": (round(q_margin, 3)
                     if q_margin is not None else None),
        "end_turn_visits": end_visits,
        "proof_visits": proof_visits,
        "min_q_visits": END_TURN_MIN_Q_VISITS,
        "visits_ok": visits_ok})
    if (q_margin is not None and q_margin >= END_TURN_Q_MARGIN
            and end_share >= END_TURN_VOTE_SHARE and visits_ok):
        info["allowed_end_turn"] = True
        info["reason"] = (
            f"有合法{kind_text}但搜尋明確評估結束回合最佳"
            f"（Q {end_q:.2f} vs {_action_kind(proof_action)} "
            f"{proof_q:.2f}，票數佔比 {end_share:.0%}"
            + (f"，visits {int(end_visits)}/{int(proof_visits)}"
               if visits is not None else "")
            + "）")
        return 158, info
    if q_margin is None:
        why = "，行動無 Q 證據"
    elif q_margin < END_TURN_Q_MARGIN:
        why = f"，Q 差 {q_margin:.2f} < {END_TURN_Q_MARGIN}"
    elif not visits_ok:
        why = (f"，Q 證據 visits 不足"
               f"（結束 {int(end_visits or 0)}、"
               f"{_action_kind(proof_action)} "
               f"{int(proof_visits or 0)}，"
               f"需各 >={END_TURN_MIN_Q_VISITS}）")
    else:
        why = ""
    info["overridden"] = True
    info["reason"] = (
        f"有合法{kind_text}（{len(meaningful)} 個）且搜尋未明確"
        f"證明結束回合最佳（票數佔比 {end_share:.0%}{why}），"
        f"改建議{_action_kind(best_play)}")
    return best_play, info


# --- 訓練牌組與 reward shaping（Step 3）---

def sanitize_deck_ids(deck_ids, db: CardDatabase, class_id=None,
                      deck_size: int = 40, max_copies: int = 3):
    """檢查並修正一副構築的合法性，回傳 (卡片清單, 警告清單)。

    規則：未知 id 跳過；同名上限 max_copies（種子 archetypes 含
    28 張同名卡，必須截斷）；不足 deck_size 時以同職業（class_id）
    與中立卡補齊（每種上限 max_copies，依 id 排序確保確定性）；
    超過則截斷。補不滿回傳實際張數並警告，不捏造卡片。
    """
    warnings = []
    counts: dict = {}
    cards = []
    for cid in deck_ids or []:
        cid = str(cid)
        if cid not in db.cards:
            warnings.append(f"未知 card_id {cid} 已跳過")
            continue
        if not is_deck_card(db.cards[cid]):
            warnings.append(f"衍生物/不可組牌 card_id {cid} 已跳過")
            continue
        if counts.get(cid, 0) >= deck_copy_cap(db.cards[cid], max_copies):
            continue
        counts[cid] = counts.get(cid, 0) + 1
        cards.append(db.cards[cid])
    over = [cid for cid in set(map(str, deck_ids or []))
            if list(map(str, deck_ids or [])).count(cid) > max_copies]
    if over:
        warnings.append(f"同名超過 {max_copies} 張已截斷: {sorted(over)}")
    if len(cards) > deck_size:
        warnings.append(f"牌組 {len(cards)} 張超過 {deck_size}，已截斷")
        cards = cards[:deck_size]
    if len(cards) < deck_size:
        fillers = sorted(db.deck_cards(class_id=class_id),
                         key=lambda c: str(c["id"]))
        for card in fillers:
            while (len(cards) < deck_size
                   and counts.get(card["id"], 0)
                   < deck_copy_cap(card, max_copies)):
                counts[card["id"]] = counts.get(card["id"], 0) + 1
                cards.append(card)
            if len(cards) >= deck_size:
                break
        if len(cards) < deck_size:
            # 種子卡池等小卡池：同職業/中立不足時以任意卡補滿供訓練，
            # 明確警告（正式 meta 構築不應走到這裡）。
            warnings.append("同職業/中立卡不足，改以任意卡補齊（僅供訓練）")
            for card in sorted(db.deck_cards(),
                               key=lambda c: str(c["id"])):
                while (len(cards) < deck_size
                       and counts.get(card["id"], 0)
                       < deck_copy_cap(card, max_copies)):
                    counts[card["id"]] = counts.get(card["id"], 0) + 1
                    cards.append(card)
                if len(cards) >= deck_size:
                    break
        if len(cards) < deck_size:
            warnings.append(
                f"牌組僅 {len(cards)} 張，卡池不足以補滿 {deck_size}")
        else:
            warnings.append("牌組不足 40 張，已以同職業/中立卡補齊")
    return cards, warnings


def load_archetype_decks_named(db: CardDatabase, path: str = None):
    """載入 meta_archetypes.json 真實構築，回傳 (牌組清單, 警告清單)。

    檔案不存在/格式錯誤回 ([], [警告])，由呼叫端 fallback。
    每副構築經 sanitize_deck_ids 合法化（上限 3 張等）。
    Step 38：arch["variants"] 的變體構築一併載入訓練輪替。
    """
    from config import META_ARCHETYPES_PATH
    path = path or META_ARCHETYPES_PATH
    if not os.path.exists(path):
        return [], [f"找不到 {path}，訓練改用隨機牌組"]
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            archetypes = json.load(f)
    except Exception as e:
        return [], [f"meta_archetypes 讀取失敗（{e}），訓練改用隨機牌組"]
    decks, warnings = [], []
    if isinstance(archetypes, dict):
        entries = [(cls, arch) for cls, lst in archetypes.items()
                   for arch in (lst or [])]
    elif isinstance(archetypes, list):
        entries = [(arch.get("class_id"), arch) for arch in archetypes]
    else:
        return [], ["meta_archetypes 格式不符，訓練改用隨機牌組"]
    for cls, arch in entries:
        if not isinstance(arch, dict):
            continue
        try:
            class_id = int(cls) if cls is not None else None
        except (TypeError, ValueError):
            class_id = None
        name = arch.get("name", "?")
        # Step 38：代表構築 + 每份 variant 構築皆進訓練輪替，
        # 模型不只見單一代表牌表。注意 archetype 在輪替中的
        # 占比隨蒐集到的 variant 份數增加，屬已知取捨（變體
        # 多的 archetype 本就更常見於實戰分布）。
        deck_specs = [(name, arch.get("deck_ids", []))]
        for var in arch.get("variants") or []:
            if isinstance(var, dict) and var.get("deck_ids"):
                deck_specs.append((
                    f"{name}/{var.get('name', 'variant')}",
                    var.get("deck_ids", [])))
        for deck_name, deck_ids in deck_specs:
            cards, warns = sanitize_deck_ids(
                deck_ids, db, class_id=class_id)
            warnings.extend(f"[{deck_name}] {w}" for w in warns)
            if len(cards) >= 20:  # 太短的構築不具訓練價值
                decks.append((deck_name, cards))
            else:
                warnings.append(
                    f"[{deck_name}] 合法化後僅 {len(cards)} 張，略過")
    return decks, warnings


def load_archetype_decks(db: CardDatabase, path: str = None):
    """load_archetype_decks_named 的相容介面（只回牌組清單）。"""
    named, warnings = load_archetype_decks_named(db, path)
    return [cards for _name, cards in named], warnings


def targeted_pair_indices(episode: int, opponent_count: int):
    """針對性訓練配對（純函式）：主方固定 decks[0]。

    對手逐一輪替全部主流+變體，每位對手連打 2 局
    （主方先攻、後攻各一），再換下一位；episode 從 1 起。
    回傳 (i0, i1, opponent_index, main_is_first)，i0/i1 為
    decks=[主方]+對手清單 的索引（先攻方, 後攻方）。
    """
    if opponent_count <= 0:
        raise ValueError("opponent_count 須為正整數")
    ep = max(1, int(episode))
    opponent_index = ((ep - 1) // 2) % opponent_count
    main_is_first = (ep % 2 == 1)
    opp_deck_index = opponent_index + 1
    if main_is_first:
        return 0, opp_deck_index, opponent_index, True
    return opp_deck_index, 0, opponent_index, False


USER_DECK_NAME = "Nai 證據連携皇家"


def load_user_deck(db: CardDatabase, path: str = None):
    """Step 23：載入 Nai 使用牌組（examples/nai_deck.txt，日文卡名）。

    經 parse_deck_text + build-meta 日文名對照解析；檔案不存在/
    解析不完整回 (None, [警告])，訓練照常以主流構築進行，
    不臆測補卡。成功回 (cards, [])，cards 為卡片 dict 清單。
    """
    import os as _os
    if path is None:
        from config import resource_path
        path = resource_path("examples", "nai_deck.txt")
    if not _os.path.exists(path):
        return None, [f"找不到使用者牌組 {path}，訓練僅用主流構築"]
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            text = f.read()
    except Exception as e:
        return None, [f"使用者牌組讀取失敗（{e}），訓練僅用主流構築"]
    try:
        from build_meta import load_name_ja_cache
        alias = load_name_ja_cache()
    except Exception:
        alias = {}
    from module_3_belief_tracker import parse_deck_text
    result = parse_deck_text(text, db.cards, alias_index=alias)
    if not result["ok"]:
        return None, [f"使用者牌組解析未完整（{result['error']}），"
                      "訓練僅用主流構築；請先跑 build-meta"]
    cards = [db.cards[cid] for cid in result["deck_ids"]
             if cid in db.cards]
    if len(cards) < 20:
        return None, ["使用者牌組合法卡不足，訓練僅用主流構築"]
    return cards, []


def load_training_decks(db: CardDatabase, dir_path: str = None):
    """Step 43：載入 UI 新增的訓練牌組（data/training_decks/*.txt）。

    回 (牌組清單, 警告清單)；目錄不存在回 ([], [])（尚未新增
    不算警告）。解析不完整者略過並警告，不臆測補卡。
    """
    import glob as _glob
    if dir_path is None:
        from config import DATA_DIR
        dir_path = os.path.join(DATA_DIR, "training_decks")
    if not os.path.isdir(dir_path):
        return [], []
    try:
        from build_meta import load_name_ja_cache
        alias = load_name_ja_cache()
    except Exception:
        alias = {}
    from module_3_belief_tracker import parse_deck_text
    decks, warnings = [], []
    for path in sorted(_glob.glob(os.path.join(dir_path, "*.txt"))):
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                text = f.read()
        except Exception as e:
            warnings.append(f"[訓練牌組 {name}] 讀取失敗（{e}），略過")
            continue
        result = parse_deck_text(text, db.cards, alias_index=alias)
        if not result["ok"]:
            warnings.append(
                f"[訓練牌組 {name}] 解析未完整（{result['error']}），略過")
            continue
        cards = [db.cards[cid] for cid in result["deck_ids"]
                 if cid in db.cards]
        if len(cards) < 20:
            warnings.append(f"[訓練牌組 {name}] 合法卡不足，略過")
            continue
        decks.append(cards)
    return decks, warnings


def build_random_decks(db: CardDatabase, num_decks: int = 10,
                       rng: random.Random = None) -> list:
    """隨機組牌（fallback），遵守同名上限 3 張。"""
    rng = rng or random
    pool = db.deck_cards()  # 排除衍生物/不可組牌卡（Step 6）
    decks = []
    if not pool:
        return decks
    for _ in range(num_decks):
        counts: dict = {}
        deck = []
        attempts = 0
        while len(deck) < 40 and attempts < 4000:
            attempts += 1
            card = rng.choice(pool)
            if counts.get(card["id"], 0) >= deck_copy_cap(card):
                continue
            counts[card["id"]] = counts.get(card["id"], 0) + 1
            deck.append(card)
        if deck:
            decks.append(deck)
    return decks


def board_value(env: SVHeadlessEnv, side: int) -> float:
    """場面價值：從者攻防總和（護符以血量計）。

    線B21 護符計入/死亡排除；線F23 與 shared_model
    共用 reward_system.board_value_of，損壞條目不崩潰、
    兩處 shaping 不再漂移。
    """
    from reward_system import board_value_of
    return board_value_of(
        getattr(env, "boards", None),
        getattr(env, "amulet_entities", None), side)

def reward_shaping(env: SVHeadlessEnv, player: int) -> float:
    """狀態 shaping 診斷值（血量差+場面差）。

    Step55 起委派 reward_system.state_shaping（正反方
    對稱）；Step326 起訓練 target outcome-only，
    本函式僅保留相容介面／診斷，不入 target。
    """
    return state_shaping(env.hp,
                         [board_value(env, 0), board_value(env, 1)],
                         player)


def episode_reward(env: SVHeadlessEnv) -> dict:
    """一局雙方終局獎勵分解（Step55 零和對稱，統計/UI 用）。"""
    return episode_rewards(env.winner, env.hp,
                           [board_value(env, 0),
                            board_value(env, 1)],
                           env.turn)


def _state_dict_mismatch(model, state) -> str | None:
    """模型線D：載入前完整比對鍵名/形狀，維度不符回錯誤
    說明、相符回 None。先驗證再載入，避免 load_state_dict
    部分寫入後才報錯，模型混入舊權重卻假裝載入成功。

    線BB255：加 dtype 與有限值檢查——load_state_dict 的
    copy_ 會靜默轉型（float64/int/bool 權重被截斷載入），
    NaN/Inf 權重更會讓推論全滅卻假裝載入成功；兩者皆
    在載入前拒載。非張量值（list/字串/None）無 dtype，
    一併以 dtype 不符拒載。"""
    def _nonfinite_value(value) -> bool:
        """線BB255：浮點/複數張量含 NaN/Inf 回 True。

        不依賴 torch/numpy 全域（測試以假 tensor 抽段執行）：
        以 dtype.kind（numpy）或 is_floating_point/is_complex
        （torch）判浮點，tolist 攤平後以內建比較查有限值。
        整數/布林張量恆有限；無法判讀者交 dtype 檢查拒載。"""
        dtype = getattr(value, "dtype", None)
        kind = getattr(dtype, "kind", None)
        if kind is not None:
            if kind not in "fc":
                return False
        else:
            is_float = getattr(value, "is_floating_point", None)
            is_complex = getattr(value, "is_complex", None)
            try:
                floating = bool(is_float()) if callable(is_float) \
                    else False
                complex_ = bool(is_complex()) \
                    if callable(is_complex) else False
            except Exception:
                return True
            if not (floating or complex_):
                return False
        try:
            flat = value.tolist()
        except Exception:
            return True
        stack = [flat]
        inf = float("inf")
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(item)
            elif isinstance(item, complex):
                if item.real != item.real or item.imag != item.imag \
                        or item.real in (inf, -inf) \
                        or item.imag in (inf, -inf):
                    return True
            elif isinstance(item, float):
                if item != item or item in (inf, -inf):
                    return True
        return False
    if not isinstance(state, dict):
        return f"權重不是 state_dict（{type(state).__name__}）"
    current = model.state_dict()
    # 線LH255：entity adapter zero-init 恆等，舊權重缺
    # adapter 鍵可安全載入（函數不變）；其他缺鍵照拒。
    missing = sorted(
        k for k in set(current) - set(state)
        if not k.startswith(("entity_adapter.",
                             "action_adapter.",
                             "card_embedding.",
                             "card_proj.",
                             "cross_attn.")))
    unexpected = sorted(set(state) - set(current))
    common = set(current) & set(state)
    def _pad_ok(k):
        # Step358：vocab append-only 擴充後舊 embedding
        # 列數較少可墊新 init 列（既有編號不動）。
        if k == "card_embedding.weight":
            src = tuple(getattr(state[k], "shape", ()))
            dst = tuple(current[k].shape)
            return (len(src) == 2 and len(dst) == 2
                    and src[1] == dst[1] and src[0] <= dst[0])
        # Step340：舊 stem 權重 (256,224) 墊零至 (256,239)
        # 為唯一允許的形狀差（新欄 zero-init 函數不變）。
        if k != "stem.0.weight":
            return False
        src = tuple(getattr(state[k], "shape", ()))
        dst = tuple(current[k].shape)
        return (len(src) == 2 and len(dst) == 2
                and src[0] == dst[0]
                and dst[1] - src[1] == 15)
    bad_shape = sorted(
        k for k in common
        if tuple(getattr(state[k], "shape", ())) !=
        tuple(current[k].shape) and not _pad_ok(k))
    bad_dtype = sorted(
        k for k in common
        if getattr(state[k], "dtype", None) is None
        or getattr(state[k], "dtype", None) !=
        getattr(current[k], "dtype", None))
    bad_value = sorted(
        k for k in common if _nonfinite_value(state[k]))
    if missing or unexpected or bad_shape or bad_dtype \
            or bad_value:
        example = (bad_value or bad_dtype or bad_shape
                   or missing or unexpected)[:3]
        return (f"維度/架構不符（缺 {len(missing)}、多 "
                f"{len(unexpected)}、形狀不符 {len(bad_shape)}、"
                f"dtype 不符 {len(bad_dtype)}、"
                f"非有限值 {len(bad_value)}；例：{example}）")
    return None


def _coerce_weights_dtype(model, state, check_finite=True):
    """線BK255：明確轉存時將 dtype 安全轉至模型現行 dtype。

    載入路徑不呼叫本函式：dtype 不符由線BB255
    _state_dict_mismatch 直接拒載，不靜默轉型載入；
    本函式僅供明確轉存（如 save_checkpoint 存檔正規化）。

    float16→float32 為精確加寬、float64→float32 捨入，
    原 load_state_dict copy_ 靜默 cast：float16 已溢位的
    Inf、NaN、float64 超 float32 上限溢位成 Inf 皆靜默
    載入污染 live；非浮點（int/bool/字串）同形狀亦通過
    形狀檢查，載入中途才報錯可能部分寫入。改載入前逐
    張量驗證：來源須浮點、有限（check_finite 時），轉換
    後仍有限才回新 dict；任一不符回 (None, 說明) 全拒，
    模型不變。numpy 與 torch tensor 皆支援（stub 測試）。
    存檔路徑 check_finite=False 只正規化 dtype 不擋存檔。
    回 (converted, None) 或 (None, error)。
    """
    current = model.state_dict()
    converted = {}
    for key, target in current.items():
        src = state[key]
        tname = str(getattr(target, "dtype", "float32"))
        if isinstance(src, np.ndarray):
            if src.dtype.kind != "f":
                return None, (f"{key} 非浮點權重"
                              f"（{src.dtype}），拒載不捏造")
            if check_finite and not np.isfinite(src).all():
                return None, f"{key} 含 NaN/Inf，拒載污染權重"
            want = (np.float64 if "float64" in tname
                    else np.float16 if "float16" in tname
                    else np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                out = src.astype(want, copy=True)
            if check_finite and not np.isfinite(out).all():
                return None, (f"{key} 轉 {want.__name__} 溢位"
                              "成 Inf，拒載")
            converted[key] = out
        elif hasattr(src, "is_floating_point"):
            if not src.is_floating_point():
                return None, (f"{key} 非浮點權重"
                              f"（{src.dtype}），拒載不捏造")
            if check_finite and not bool(
                    torch.isfinite(src).all()):
                return None, f"{key} 含 NaN/Inf，拒載污染權重"
            out = src.to(dtype=target.dtype)
            if check_finite and not bool(
                    torch.isfinite(out).all()):
                return None, (f"{key} 轉 {target.dtype} 溢位"
                              "成 Inf，拒載")
            converted[key] = out
        else:
            return None, (f"{key} 不是張量"
                          f"（{type(src).__name__}），拒載")
    return converted, None


def _optimizer_state_mismatch(optimizer, state) -> str | None:
    """線BQ255：optimizer state 載入前驗證 dtype/形狀/超參。

    torch Optimizer.load_state_dict 只驗 param_groups 組數與
    每組參數數，state tensor 形狀不符照單全收（(1,) 對
    (n,) 甚至 step 時廣播靜默污染動量）、dtype 不符自動
    cast 截斷（float64→float32、int→float）、lr 等超參
    型別損壞要到 step 才崩。先驗證再載入，損壞整包拒載，
    避免模型已載入新權重卻配損壞動量假裝續訓成功。
    state 缺某參數條目（未 step 過）為合法，不拒。"""
    if not isinstance(state, dict) or not state:
        return "optimizer state 不是非空 dict"
    groups = state.get("param_groups")
    entries = state.get("state")
    cur_groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, list) or not isinstance(entries, dict) \
            or not isinstance(cur_groups, list) or not cur_groups:
        return "optimizer state 缺 param_groups/state 或 optimizer 異常"
    if len(groups) != len(cur_groups):
        return (f"optimizer param_groups 組數不符"
                f"（{len(groups)} != {len(cur_groups)}）")
    params = []
    for gi, (group, cur) in enumerate(zip(groups, cur_groups)):
        if not isinstance(group, dict) or not isinstance(cur, dict):
            return f"optimizer param_groups[{gi}] 不是 dict"
        saved_params = group.get("params")
        cur_params = cur.get("params")
        if not isinstance(saved_params, (list, tuple)) \
                or not isinstance(cur_params, (list, tuple)) \
                or len(saved_params) != len(cur_params):
            return f"optimizer param_groups[{gi}] 參數數不符"
        for key in ("lr", "eps", "weight_decay"):
            if key in group:
                v = group[key]
                if isinstance(v, bool) \
                        or not isinstance(v, (int, float)) \
                        or v != v or abs(v) == float("inf") \
                        or v < 0 or (key == "eps" and v == 0):
                    return f"optimizer {key} 損壞（{v!r}）"
        if "betas" in group:
            betas = group["betas"]
            if not isinstance(betas, (list, tuple)) \
                    or len(betas) != 2 or any(
                        isinstance(b, bool)
                        or not isinstance(b, (int, float))
                        or b != b or not 0 <= b < 1
                        for b in betas):
                return f"optimizer betas 損壞（{betas!r}）"
        for key in ("amsgrad", "maximize", "capturable",
                    "differentiable", "fused", "foreach"):
            if key in group and group[key] is not None \
                    and not isinstance(group[key], bool):
                return f"optimizer {key} 損壞（{group[key]!r}）"
        params.extend(cur_params)
    for idx, entry in entries.items():
        if isinstance(idx, bool) or not isinstance(idx, int) \
                or not 0 <= idx < len(params):
            return f"optimizer state 索引損壞（{idx!r}）"
        if not isinstance(entry, dict):
            return f"optimizer state[{idx}] 不是 dict"
        param = params[idx]
        p_shape = tuple(getattr(param, "shape", ()))
        p_dtype = str(getattr(param, "dtype", ""))
        for key, value in entry.items():
            if key == "step":
                shape = getattr(value, "shape", None)
                if shape is not None:
                    if tuple(shape) != ():
                        return f"optimizer step 形狀損壞（{tuple(shape)}）"
                    continue
                if isinstance(value, bool) \
                        or not isinstance(value, (int, float)) \
                        or value != value \
                        or abs(value) == float("inf") or value < 0:
                    return f"optimizer step 損壞（{value!r}）"
                continue
            shape = getattr(value, "shape", None)
            dtype = getattr(value, "dtype", None)
            if shape is None or dtype is None:
                return f"optimizer state[{idx}].{key} 不是 tensor"
            if tuple(shape) != p_shape:
                return (f"optimizer state[{idx}].{key} 形狀不符"
                        f"（{tuple(shape)} != {p_shape}）")
            if str(dtype) != p_dtype:
                return (f"optimizer state[{idx}].{key} dtype 不符"
                        f"（{dtype} != {p_dtype}）")
    return None



def card_vocab_sidecar_path(weights_path):
    return str(weights_path) + ".card_vocab.json"


def write_card_vocab_sidecar(weights_path):
    """權重旁存 vocab hash（Step357）；失敗回 False 不擋存檔。"""
    try:
        with open(card_vocab_sidecar_path(weights_path), "w",
                  encoding="utf-8") as f:
            json.dump({"card_vocab_hash": _card_vocab_hash(),
                      "card_vocab_size": _load_card_vocab()["vocab_size"]},
                      f, ensure_ascii=False)
        return True
    except OSError:
        return False


def card_vocab_hash_mismatch(weights_path):
    """sidecar hash 與現行 vocab 不符回說明、相符/無
    sidecar（舊權重）回 None。"""
    try:
        with open(card_vocab_sidecar_path(weights_path),
                  encoding="utf-8") as f:
            _side = json.load(f)
        stored = _side.get("card_vocab_hash")
        stored_size = _side.get("card_vocab_size")
    except (OSError, ValueError, AttributeError):
        return None
    current = _card_vocab_hash()
    # Step358：append-only 擴充後 hash 必變；舊 sidecar
    # 無 size（Step357）或 size<=現行視為可墊列遷移。
    if stored and stored != current and stored_size is not None \
            and int(stored_size) > _load_card_vocab()["vocab_size"]:
        return (f"card_vocab hash 不符（權重 {stored} != "
                f"現行 {current}），拒絕靜默續訓/載入")
    return None


def _pad_card_embedding(state, backup):
    """Step358：舊 embedding 列不足墊現行 init 列。"""
    emb = state.get("card_embedding.weight")
    want = backup.get("card_embedding.weight")
    if emb is None or want is None:
        return state
    if tuple(emb.shape) == tuple(want.shape):
        return state
    state = dict(state)
    padded = want.clone()
    padded[:emb.shape[0]] = emb
    state["card_embedding.weight"] = padded
    return state


def _load_weights(model, path, device) -> bool:
    """載入權重；維度不符/損壞明確拒載回 False，模型不變。

    模型線D（推翻 Step83 部分載入）：特徵/動作維度已變更
    （GLOBAL 32/ITEM 24/ACTION 246），舊權重部分載入會混入
    污染參數且呼叫端誤判已載入用於 live/沙盒。一律完整
    相符才載入，否則明示刪除舊檔從零重訓。

    線BB255：只用 weights_only=True 載入，移除 TypeError
    時退回預設 pickle 的不安全回退（舊 torch 不支援該
    參數即拒載，不以任意代碼執行換相容）；load_state_dict
    前先備份現行權重，寫入中途失敗還原備份，模型不留
    半新半舊的混雜權重。"""
    if not os.path.exists(path):
        return False
    _hash_mismatch = card_vocab_hash_mismatch(path)
    if _hash_mismatch:
        print(f"[Brain V2] 拒載權重：{_hash_mismatch}。",
              flush=True)
        return False
    try:
        state = torch.load(path, map_location=device,
                           weights_only=True)
        mismatch = _state_dict_mismatch(model, state)
        if mismatch:
            print(f"[Brain V2] 拒載舊權重：{mismatch}。"
                  "請刪除/備份舊權重後從零重訓，"
                  "不部分載入。", flush=True)
            return False
        # 線BB255 拒載為主：dtype 不符/非有限值已由上方
        # _state_dict_mismatch 拒載，載入路徑不做 BK 轉存。
        backup = copy.deepcopy(model.state_dict())
        # 線LH255：補齊缺失的 zero-init adapter 鍵（舊權重
        # 續訓，初始函數與舊模型一致）
        for _k, _v in backup.items():
            if _k.startswith(("entity_adapter.",
                              "action_adapter.",
                              "card_embedding.",
                              "card_proj.",
                              "cross_attn.")) \
                    and _k not in state:
                state = dict(state)
                state[_k] = copy.deepcopy(_v)
        # Step340：舊 stem (256,224) 右側墊 15 欄零（職業欄），
        # 載入當下函數與舊權重完全相同。
        state = _pad_card_embedding(state, backup)
        _stem = state.get("stem.0.weight")
        _want = backup["stem.0.weight"]
        if _stem is not None and tuple(_stem.shape) != tuple(
                _want.shape):
            state = dict(state)
            _padded = _want.clone()
            _padded.zero_()
            _padded[:, :_stem.shape[1]] = _stem
            state["stem.0.weight"] = _padded
        try:
            model.load_state_dict(state)
            _wo = state.get("cross_attn.out.weight")
            if _wo is not None and float(_wo.norm()) > 1e-12:
                model.cross_attn_enabled = True
        except Exception:
            try:
                model.load_state_dict(backup)
            except Exception as restore_error:
                print("[Brain V2] 警告：權重載入失敗且備份"
                      f"還原失敗（{restore_error}），模型權重"
                      "可能不一致，請重啟。", flush=True)
            raise
        return True
    except Exception as e:
        print(f"[Brain V2] 警告：權重載入失敗（{e}），改從零訓練。"
              "若為舊權重請刪除 data/sv_eval_model_v2.pt。")
        return False


def format_train_progress(ep: int, episodes: int, elapsed: float,
                          buffer_size: int, steps: int = 0) -> str:
    """訓練進度列（Step 7，純函式）：episode/耗時/平均/ETA。

    Step28C：加 episodes/sec（ep/elapsed，elapsed<=0 時 0.000，
    不除零）；ETA 維持以平均秒/episode 推估剩餘。
    """
    # 線F29：字串原崩潰、NaN/Inf/負值原印 nan/inf 進度
    # 誤導監控；壞值以 0 計、計數夾非負。
    def _count(v):
        f = _strict_float(v)
        if f is None:
            return 0
        return max(0, int(f)) if math.isfinite(f) else 0
    ep = _count(ep); episodes = _count(episodes)
    buffer_size = _count(buffer_size); steps = _count(steps)
    elapsed = _strict_float(elapsed)
    if elapsed is None:
        elapsed = 0.0
    if not math.isfinite(elapsed) or elapsed < 0:
        elapsed = 0.0
    avg = elapsed / ep if ep > 0 else 0.0
    eta = avg * max(0, episodes - ep)
    eps_per_sec = ep / elapsed if ep > 0 and elapsed > 0 else 0.0
    return (f"[Brain V2] 訓練進度 {ep}/{episodes} | "
            f"本局 {steps} 步 | 樣本池: {buffer_size} | "
            f"已耗時 {elapsed:.0f}s | 平均 {avg:.1f}s/episode | "
            f"{eps_per_sec:.3f} episodes/sec | "
            f"預估剩餘 {eta:.0f}s")


def lr_for_episode(base_lr: float, ep: int, episodes: int,
                   min_ratio: float = 0.1) -> float:
    """Step 14 學習率排程（純函式）：cosine decay 至 base*min_ratio。"""
    base_lr = sanitize_lr(base_lr)
    # 線F26/F32：min_ratio bool/np.bool_/字串回 0.1，
    # 原 True 變 1.0 使 cosine 衰減全失效。
    min_ratio = _strict_float(min_ratio)
    if min_ratio is None:
        min_ratio = 0.1
    if not math.isfinite(min_ratio):
        min_ratio = 0.1
    min_ratio = max(0.0, min(1.0, min_ratio))
    def _num(v, default):
        v = _strict_float(v)
        if v is None:
            return default
        return v if math.isfinite(v) else default
    episodes = _num(episodes, 1)
    ep = _num(ep, 1)
    if episodes <= 1:
        return float(base_lr)
    t = min(1.0, max(0.0, (ep - 1) / max(1.0, episodes - 1)))
    cos = 0.5 * (1.0 + math.cos(math.pi * t))
    return float(base_lr * (min_ratio + (1.0 - min_ratio) * cos))


def deck_pair_indices(ep: int, num_decks: int) -> tuple:
    """Step 14 對弈配對輪替（純函式）：系統性覆蓋所有構築配對。

    以 ep 決定 (i, j)，i!=j（num_decks>=2），長期每個構築與
    每種對手組合皆會出現，避免 random.choices 配對偏斜。
    Step 26C：邏輯移至 curriculum.uniform_pair_indices，
    本函式保留相容介面；課程配對見 curriculum_pair_indices。
    """
    from curriculum import uniform_pair_indices
    return uniform_pair_indices(ep, num_decks)


def checkpoint_path(weights_path: str = None) -> str:
    """checkpoint 路徑：權重檔旁的 .checkpoint.pt（含 optimizer/episode）。"""
    base = weights_path or MODEL_WEIGHTS_PATH
    return base + ".checkpoint.pt"


def save_checkpoint(model, optimizer, episode: int,
                    weights_path: str = None):
    """存 live 權重（state_dict）+ 續訓 checkpoint（Step 14）。"""
    # 線F26：episode 先驗證（bool/負/壞值原 int() 截斷或
    # 崩潰，續訓計數倒退）；兩檔先寫 tmp 再依序 replace，
    # checkpoint 序列化失敗（磁碟滿）不再留下新權重+
    # 舊 checkpoint 不一致配對；tmp 唯一名防併發互踩。
    # 線F32：字串 episode 原被解析存入、巨大 int 原
    # float() OverflowError 崩潰（非 ValueError 明示）；
    # 只認 Real 整數值且夾 episodes 上限 1e9（線B31）。
    _ep_f = _strict_float(episode)
    if _ep_f is None or not math.isfinite(_ep_f) \
            or _ep_f < 0 or _ep_f > 10 ** 9 \
            or _ep_f != int(_ep_f):
        raise ValueError("episode 須為非負整數")
    path = weights_path or MODEL_WEIGHTS_PATH
    # 線BK255：存檔正規化 float32（模型若被 half/double，
    # 不把 float16 精度損失/float64 膨脹寫回權重檔）；
    # 只轉 dtype 不擋存檔（有限性由訓練迴圈既有守衛）。
    _state, _dtype_err = _coerce_weights_dtype(
        model, model.state_dict(), check_finite=False)
    if _dtype_err:
        # 只正規化不擋存檔：非張量 buffer 等原樣存
        _state = model.state_dict()
    _state = {
        k: (v.astype(np.float32) if isinstance(v, np.ndarray)
            else v.float()
            if hasattr(v, "float")
            and str(getattr(v, "dtype", "")) != "torch.float32"
            else v)
        for k, v in _state.items()}
    payloads = (
        (path, _state),
        (checkpoint_path(path),
         {"model": _state,
          "optimizer": optimizer.state_dict()
          if optimizer else None,
          "card_vocab_hash": _card_vocab_hash(),
          "episode": int(_ep_f)}))
    tmps = []
    try:
        for target, payload in payloads:
            tmp = (target + f".tmp{os.getpid()}"
                   f".{id(payloads):x}")
            tmps.append((tmp, target))
            torch.save(payload, tmp)
        for tmp, target in tmps:
            os.replace(tmp, target)
        write_card_vocab_sidecar(path)
    finally:
        for tmp, _target in tmps:
            if os.path.exists(tmp):
                os.remove(tmp)


def load_checkpoint(model, optimizer, weights_path: str = None) -> int:
    """載入續訓 checkpoint，回傳已完成 episodes；無/損壞回 0。"""
    path = checkpoint_path(weights_path)
    if not os.path.exists(path):
        return 0
    try:
        # Step 16（Gemini 審查）：checkpoint 只含 state_dict/數值，
        # 強制 weights_only=True 阻斷 pickle 任意代碼執行；舊版
        # checkpoint 若載入失敗僅失去續訓狀態，退回權重檔。
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        mismatch = _state_dict_mismatch(
            model, ckpt.get("model") if isinstance(ckpt, dict)
            else None)
        if mismatch:
            print(f"[Brain V2] 拒載舊 checkpoint：{mismatch}，"
                  "不續訓舊權重。", flush=True)
            return 0
        _stored_hash = ckpt.get("card_vocab_hash") \
            if isinstance(ckpt, dict) else None
        if _stored_hash and _stored_hash != _card_vocab_hash():
            # Step358 append-only 遷移：列數墊齊續訓，
            # 形狀檢查已擋列數多於現行 vocab 的權重。
            print("[Brain V2] card_vocab 已 append 擴充，"
                  "checkpoint embedding 墊列續訓。",
                  flush=True)
        # 線F26：episode 先驗證再載入；原 episode="x" 在
        # model/optimizer 已載入後 int() 崩潰回 0，呼叫端
        # 改載權重檔卻留 checkpoint 的 optimizer 動量配
        # 另一組權重；負 episode 原回負值使續訓計數倒退。
        _ep = ckpt.get("episode") if isinstance(ckpt, dict) \
            else None
        _ep_f = _strict_float(_ep)
        if _ep_f is None or not math.isfinite(_ep_f) \
                or _ep_f < 0 or _ep_f > 10 ** 9 \
                or _ep_f != int(_ep_f):
            print("[Brain V2] 拒載 checkpoint：episode "
                  f"欄位損壞（{_ep!r}），不續訓。", flush=True)
            return 0
        # 線BQ255：optimizer state 先驗 dtype/形狀/超參再載入；
        # 原損壞 state（形狀廣播、dtype cast、lr 型別）被
        # torch 照單全收，空 dict 甚至被 truthiness 靜默跳過
        # 卻回傳 episode 假裝續訓。optimizer=None（存檔時無
        # optimizer）維持合法，權重+episode 續訓、動量重起。
        if optimizer is not None \
                and ckpt.get("optimizer") is not None:
            _opt_mismatch = _optimizer_state_mismatch(
                optimizer, ckpt["optimizer"])
            if _opt_mismatch:
                print(f"[Brain V2] 拒載 checkpoint："
                      f"{_opt_mismatch}，不續訓。", flush=True)
                return 0
        _backup = copy.deepcopy(model.state_dict())
        _opt_backup = None
        if optimizer is not None:
            try:
                _opt_backup = copy.deepcopy(
                    optimizer.state_dict())
            except Exception:
                _opt_backup = None
        # 線LQ255：舊 checkpoint 缺 zero-init adapter 鍵
        # （entity/action）以現行零投影補齊，同 _load_weights
        # 口徑；原 strict load 失敗靜默回 0 失去續訓。
        _model_state = _pad_card_embedding(
            dict(ckpt["model"]), _backup)
        for _k, _v in _backup.items():
            if _k.startswith(("entity_adapter.",
                              "action_adapter.",
                              "card_embedding.",
                              "card_proj.",
                              "cross_attn.")) \
                    and _k not in _model_state:
                _model_state[_k] = copy.deepcopy(_v)
        try:
            model.load_state_dict(_model_state)
            if optimizer is not None \
                    and ckpt.get("optimizer") is not None:
                optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            model.load_state_dict(_backup)
            if optimizer is not None and _opt_backup is not None:
                try:
                    optimizer.load_state_dict(_opt_backup)
                except Exception:
                    pass
            raise
        return int(_ep_f)
    except Exception as e:
        print(f"[Brain V2] 警告：checkpoint 載入失敗（{e}），改用權重檔。")
        return 0


def prev_weights_path(weights_path: str = None) -> str:
    """訓練前舊權重備份路徑（.prev.pt，Step 18）。"""
    return (weights_path or MODEL_WEIGHTS_PATH) + ".prev.pt"


def archive_rejected_weights(weights_path: str = None,
                             now=None):
    """模型線H2：拒載的舊權重日期封存（不覆寫 .prev）。

    維度不符/損壞的現役檔訓練前複製為 .bak-<stamp>.pt
    保留（重名加序號、tmp 原子改名），回封存路徑；無檔
    回 None。封存後訓練從零開始，結束評估不把隨機初始化
    誤當舊模型，退步也不還原不相容權重回現役。
    """
    path = weights_path or MODEL_WEIGHTS_PATH
    if not os.path.isfile(path):
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S",
                          time.localtime(now))
    root, ext = os.path.splitext(path)

    def candidate(seq):
        suffix = "" if seq == 1 else f"-{seq}"
        return f"{root}.bak-{stamp}{suffix}{ext}"

    # 線CT255：唯一 tmp + 原子搶名，同秒並發封存不共用
    # tmp、不覆寫先到封存（函式內 import 避免頂層耦合）。
    from io_utils import copy_file_unique
    return copy_file_unique(path, candidate,
                            copy_fn=shutil.copyfile)


def candidate_weights_path(weights_path: str = None) -> str:
    """退步時新權重候選路徑（.candidate.pt，Step 18）。"""
    return (weights_path or MODEL_WEIGHTS_PATH) + ".candidate.pt"


def handle_regression_weights(model, old_state=None,
                              weights_path: str = None,
                              save_fn=None) -> dict:
    """退步權重處置（Step 21 S3+B1）：還原優先、例外互不跳過。

    順序刻意為：先擷取新權重 state（僅擷取、不存檔）→ 還原
    正式權重檔（.prev.pt 覆寫；無備份但有 old_state 時直接
    寫入 old_state）→ model.load_state_dict(old_state) 還原
    記憶體模型（B1：回傳/後續使用的 model 不可仍是退步
    權重）→ 移除含新權重的 checkpoint → 最後才把新權重
    存為 candidate。每步獨立 try/except：candidate 存檔失敗
    （如磁碟滿）不可跳過還原，還原失敗也不可跳過其餘步驟。
    save_fn 可注入（測試用），預設 torch.save。
    回傳 {restored_file, restored_model, checkpoint_removed,
    candidate, errors}。
    """
    weights_path = weights_path or MODEL_WEIGHTS_PATH
    save = save_fn or torch.save
    result = {"restored_file": False, "restored_model": False,
              "checkpoint_removed": False, "candidate": None,
              "errors": []}
    # 先擷取新權重（還原後 model 已是舊權重，擷取須在此之前）
    new_state = None
    try:
        new_state = copy.deepcopy(model.state_dict())
    except Exception as e:
        result["errors"].append(f"擷取新權重失敗: {e}")
    # 1) 還原正式權重檔（優先於 candidate 存檔）
    backup = prev_weights_path(weights_path)
    try:
        # 模型線H2：.prev 可能是 stale/不相容舊檔，只有
        # 本次訓練前驗證載入的 old_state 存在才可還原它。
        if old_state is not None and os.path.exists(backup):
            shutil.copyfile(backup, weights_path)
            result["restored_file"] = True
        elif old_state is not None:
            save(copy.deepcopy(old_state), weights_path)
            result["restored_file"] = True
    except Exception as e:
        result["errors"].append(f"還原正式權重檔失敗: {e}")
    # 2) 還原記憶體模型（B1）
    if old_state is not None:
        try:
            model.load_state_dict(copy.deepcopy(old_state))
            result["restored_model"] = True
        except Exception as e:
            result["errors"].append(f"還原記憶體模型失敗: {e}")
    # 3) checkpoint 含新權重，移除避免 --resume 載回退步權重
    try:
        ckpt = checkpoint_path(weights_path)
        if os.path.exists(ckpt):
            os.remove(ckpt)
            result["checkpoint_removed"] = True
    except Exception as e:
        result["errors"].append(f"移除 checkpoint 失敗: {e}")
    # 4) 最後才存 candidate（失敗不影響上述還原）
    if new_state is not None:
        candidate = candidate_weights_path(weights_path)
        try:
            save(new_state, candidate)
            result["candidate"] = candidate
        except Exception as e:
            result["errors"].append(f"candidate 存檔失敗: {e}")
    for err in result["errors"]:
        print(f"[Brain V2] 警告：退步權重處置：{err}")
    return result


def _normalize_seed(seed):
    """線B31：seed 正規化（純函式）。

    原 seed="x"/1.5/NaN 在 np.random.seed(seed % 2**32)
    直接崩潰整輪訓練（且在任何明示前）；bool 原當 seed=1
    捏造可重現性。只認整數值（int/numpy 整數/整數值
    float），其餘視同未指定回 None（不假裝固定種子）。
    """
    if seed is None or isinstance(seed, bool):
        return None
    if isinstance(seed, (int, np.integer)):
        return int(seed)
    if isinstance(seed, (float, np.floating)) \
            and math.isfinite(float(seed)) \
            and float(seed).is_integer():
        return int(seed)
    return None


def _normalize_count(value, default, lo, hi):
    """線B31：計數參數正規化（純函式）。

    bool/字串/NaN/Inf/非整數 float 回 default（不捏造、
    不崩潰）；合法整數值夾至 [lo, hi]，防 eval/val
    局數或 sims 天文數字使訓練/評估永不結束。
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, np.integer)):
        return max(lo, min(hi, int(value)))
    if isinstance(value, (float, np.floating)) \
            and math.isfinite(float(value)) \
            and float(value).is_integer():
        return max(lo, min(hi, int(value)))
    return default


def _normalize_fraction(value, default=0.25, hi=0.5):
    """線B31：比例參數正規化（純函式）。

    原 sandbox_buffer_fraction=NaN 經 max/min 夾成上限
    0.5（沙盒舊樣本佔比翻倍）、True 同樣 0.5、字串在
    ingest 中途 float() 崩潰。只認有限數值夾 [0, hi]，
    其餘回 default。
    """
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        return default
    value = float(value)
    if not math.isfinite(value):
        return default
    return max(0.0, min(hi, value))


def run_train_evaluation(db: CardDatabase, decks: list, model, device,
                         old_state=None, eval_games: int = 30,
                         seed: int = None, weights_path: str = None,
                         episodes: int = 0,
                         deck_names: list = None,
                         user_deck_index: int = None,
                         curriculum: dict = None,
                         loss: float = None) -> dict:
    """訓練後評估（Step 18/21 B2，Step 26C 校準）：新 vs 舊/隨機。

    退步採兩階段檢定：第一階段 eval_games（預設 30）局勝率
    >=45% 通過；<45% 加跑至累計 120 局，總勝率 <43% 才判
    退步（二項校準數字見 train_eval 檔頭）。Step 26C：評估
    配對與訓練課程後段一致（user_deck_index + curriculum
    設定傳入 evaluate_policies，加跑以 pair_offset 延續
    排程）；curriculum 為 curriculum_summary dict 或
    normalize_curriculum dict，記錄進 train_eval.jsonl。
    退步時還原正式權重與記憶體模型為舊權重（優先於
    candidate 存檔，見 handle_regression_weights）；未退步
    保留新權重（備份 .prev.pt 仍保留供手動還原）。
    Step114 C：loss 為訓練迴圈傳入的 loss_ema（訓練診斷
    印出的同一數值），寫入 record 的 "loss" 欄位落檔
    train_eval.jsonl，供事後驗證 loss 下降；未傳入或
    訓練全程無更新時為 None（舊紀錄無此欄位是正常的，
    不回補假值）。
    結果 append data/train_eval.jsonl。回傳評估 record。
    """
    # 線B31：壞 seed/eval_games/episodes 原在評估中途或
    # record 組裝時 int()/seed+100003 崩潰，訓練成果已
    # 完成卻整段報錯；入口正規化。curriculum 非 dict 同理。
    seed = _normalize_seed(seed)
    eval_games = _normalize_count(eval_games, 30, 1, 10000)
    episodes = _normalize_count(episodes, 0, 0, 10 ** 9)
    if not isinstance(curriculum, dict):
        curriculum = None
    from curriculum import normalize_curriculum
    curr = normalize_curriculum(
        (curriculum or {}).get("enabled", True),
        (curriculum or {}).get("split"),
        (curriculum or {}).get("user_deck_weight"))
    pair_kwargs = {
        "user_deck_index": user_deck_index,
        "curriculum_enabled": curr["enabled"],
        "user_deck_weight": curr["user_deck_weight"],
    }
    from train_eval import (REGRESSION_FINAL_GAMES, append_train_eval,
                            evaluate_policies, format_eval_summary,
                            is_regression, make_greedy_policy,
                            make_random_policy, merge_eval_results,
                            needs_regression_extension,
                            regression_decision)
    weights_path = weights_path or MODEL_WEIGHTS_PATH
    model.eval()
    new_policy = make_greedy_policy(
        make_torch_evaluator(model, device), db)
    vs_old = None
    vs_old_stage1 = None
    if old_state is not None:
        old_model = SVAlphaNetV2().to(device)
        try:
            old_model.load_state_dict(copy.deepcopy(old_state))
            old_model.eval()
            old_policy = make_greedy_policy(
                make_torch_evaluator(old_model, device), db)
            vs_old = evaluate_policies(
                decks, new_policy, old_policy,
                games=eval_games, seed=seed, **pair_kwargs)
            # Step 21 B2/26C：第一階段 <45% 加跑至累計 120 局
            # 再判定；加跑用不同 seed 避免重演洗牌序列，
            # pair_offset 延續課程配對排程不重演牌組配對。
            # 加跑失敗保留第一階段結果（不判退步、不丟資料）。
            if needs_regression_extension(vs_old):
                vs_old_stage1 = dict(vs_old)
                extra = REGRESSION_FINAL_GAMES - vs_old["games"]
                print(f"[Brain V2] 第一階段勝率 "
                      f"{vs_old['winrate'] * 100:.1f}%"
                      f"（{vs_old['games']}局）<45%，"
                      f"加跑 {extra} 局至累計 "
                      f"{REGRESSION_FINAL_GAMES} 局再判定退步。",
                      flush=True)
                try:
                    more = evaluate_policies(
                        decks, new_policy, old_policy, games=extra,
                        seed=(seed + 100003) if seed is not None
                        else None,
                        pair_offset=vs_old["games"], **pair_kwargs)
                    vs_old = merge_eval_results(vs_old, more)
                except Exception as e:
                    print(f"[Brain V2] 警告：退步加跑評估失敗（{e}），"
                          "保留第一階段結果，不判退步。")
        except Exception as e:
            print(f"[Brain V2] 警告：舊權重評估失敗（{e}），略過 vs 舊。")
            vs_old = None
    vs_random = evaluate_policies(
        decks, new_policy,
        make_random_policy(random.Random(seed)),
        games=eval_games, seed=seed, **pair_kwargs)
    regression = is_regression(vs_old)
    # Step114 C：loss 落檔——只採信有限數字，否則記 None
    #（訓練全程無更新、或呼叫端未傳入時皆如此，不編造）。
    loss_value = None
    if loss is not None and not isinstance(loss, bool):
        try:
            loss_value = float(loss)
        except (TypeError, ValueError):
            loss_value = None
        if loss_value is not None and not math.isfinite(loss_value):
            loss_value = None
    record = {
        "episodes": int(episodes),
        "eval_games": int(eval_games),
        "loss": loss_value,
        "vs_old": vs_old,
        "vs_random": vs_random,
        "regression": bool(regression),
        "regression_decision": regression_decision(vs_old),
        "weights": weights_path,
        "deck_count": len(decks),
        "deck_names": deck_names or [],
        # Step 26C：課程設定與使用者牌組索引（評估配對依據）
        "curriculum": curriculum if curriculum is not None else curr,
        "user_deck_index": user_deck_index,
        "backup": prev_weights_path(weights_path)
        if os.path.exists(prev_weights_path(weights_path)) else None,
    }
    if vs_old_stage1 is not None:
        record["vs_old_stage1"] = vs_old_stage1
    if regression:
        # Step 21 S3+B1：還原（檔案+記憶體）優先於 candidate
        # 存檔，各步例外互不跳過。
        outcome = handle_regression_weights(
            model, old_state=old_state, weights_path=weights_path)
        record["restored_file"] = outcome["restored_file"]
        record["restored_model"] = outcome["restored_model"]
        if outcome["candidate"]:
            record["candidate"] = outcome["candidate"]
        if outcome["errors"]:
            record["regression_errors"] = outcome["errors"]
    print(f"[Brain V2] 訓練評估："
          f"{format_eval_summary(vs_old, vs_random, regression)}",
          flush=True)
    try:
        append_train_eval(record)
    except Exception as e:
        print(f"[Brain V2] 警告：train_eval.jsonl 寫入失敗（{e}）。")
    return record


def train_offline_v2(db: CardDatabase, episodes: int = 400,
                     archetypes_path: str = None, sims: int = 32,
                     seed: int = None, resume: bool = False,
                     checkpoint_every: int = 50, lr: float = 1e-3,
                     eval_games: int = 30,
                     curriculum: bool = True,
                     curriculum_split: float = 0.6,
                     user_deck_weight: float = 3.0,
                     dirichlet_alpha: float = DIRICHLET_ALPHA,
                     dirichlet_epsilon: float = DIRICHLET_EPSILON,
                     fpu_reduction: float = FPU_REDUCTION,
                     grad_clip_norm: float = GRAD_CLIP_NORM,
                     updates_per_episode: int = None,
                     temp_moves: int = TEMP_MOVES,
                     tau_init: float = TAU_INIT,
                     tau_final: float = TAU_FINAL,
                     targeted: bool = False,
                     targeted_main_deck_ids=None,
                     targeted_main_name: str = None,
                     progress_callback=None,
                     workers: int = 0,
                     opponent_league: bool = True,
                     league_size: int = 8,
                     league_current_ratio: float = 0.5,
                     league_snapshot_every: int = None,
                     weight_decay: float = DEFAULT_WEIGHT_DECAY,
                     dropout_rate: float = DEFAULT_DROPOUT_RATE,
                     early_stopping: bool = True,
                     val_every: int = None,
                     val_games: int = DEFAULT_VAL_GAMES,
                     early_stop_patience: int = (
                         DEFAULT_EARLY_STOP_PATIENCE),
                     early_stop_min_delta: float = (
                         DEFAULT_EARLY_STOP_MIN_DELTA),
                     validation_fn=None,
                     extra_opponent_decks=None,
                     sandbox_replay_buffer: bool = True,
                     sandbox_buffer_base_dir: str = None,
                     sandbox_buffer_max_samples: int = 16384,
                     sandbox_buffer_fraction: float = 0.25,
                     should_stop=None,
                     weights_path: str = None):
    """自我對弈訓練：優先用 meta_archetypes 真實構築，fallback 隨機。

    value target 加入 reward shaping（血量差/場面價值，±0.15）。
    契約不變：GLOBAL_DIM=18、ACTION_SIZE=160、張量 shape 不變。
    Step 18：訓練前備份舊權重（.prev.pt），結束自動評估
    新 vs 舊/隨機（eval_games<=0 略過），退步保留舊權重。
    Step 26C 課程（預設啟用）：本次 train 前 curriculum_split
    （預設 60%）episodes 全牌組均勻輪替，後段使用者牌組
    （decks[0]）槽位權重 user_deck_weight（預設 x3）；
    進度以本次 episodes 計，--resume 每次執行重跑課程、
    checkpoint 累計不受影響（見 curriculum.py）。
    無使用者牌組時課程自動退回均勻輪替。評估配對與課程
    後段一致（run_train_evaluation）。
    Step41A 演算法優化（預設值理由見模組常數註解）：
    Dirichlet 根噪聲 dirichlet_alpha=0.3/epsilon=0.25
    （僅訓練，live 預設關）；溫度退火 temp_moves=30 步
    tau_init=1.0 衰減至 tau_final=0.1（僅動作採樣，
    pi 訓練目標維持 visits 分布）；FPU reduction=0.2
    （訓練/live 皆啟用）；梯度裁剪 grad_clip_norm=1.0
    （<=0 停用）；每 episode 多次梯度更新
    updates_per_episode=None 為 auto（traj 每 16 步 1 次、
    上限 8，CPU 成本相對 MCTS 可忽略），明確給定則用之。
    Step49A 平行訓練 workers（預設 0）：0/1 維持原單程序
    路徑完全相容；>1 指定 worker 數、-1 自動偵測 CPU
    核心（保留 1 核給主程序/系統、上限 8，夾值明示於
    log）。worker 只蒐集自我對局樣本，主程序集中梯度
    更新；每輪 workers 局共用同一權重快照、輪間換新
    快照（陳舊上限一輪）。targeted 配對/統計同樣在主
    程序依 episode 排序彙總，平行下保持正確。無真實
    torch 或 multiprocessing 失敗時明示警告並退回單
    程序，不假裝平行成功；實際模式見
    model._parallel_info 與完成列 episodes/sec（量測值）。
    Step54 對手同步變強 + league（僅 targeted）：主方與
    對手本來就共用同一模型 self-play、逐 episode/逐輪
    更新，反方同步變強；opponent_league 預設啟用時，
    league_current_ratio（預設 0.5）對局對手用最新權重、
    其餘輪替歷史快照池（初始權重錨點 + 每
    league_snapshot_every 集一份、上限 league_size，
    未指定間隔依 episodes/league_size 推算），防只跟
    現在的自己打造成策略循環/遺忘舊策略。歷史局凍結
    對手樣本不進訓練（避免學回舊策略）、主方樣本照常；
    最新局雙方樣本都訓練。opponent_league=False 退回
    純最新 self-play。統計見 _targeted_stats["league"]
    與 model._league_info。非 targeted 維持雙方最新共用。
    Step55 正反方獎勵 + 防過擬合：value target =
    勝+1/敗-1/和0 + 血量/場面 shaping(±0.15) + 回合
    效率(±0.05)，clamp [-1,1]，正反方互為相反數
    （reward_system）；同歸於盡/回合上限為和局。
    防過擬合：AdamW weight_decay（預設 1e-4）、
    dropout_rate（預設 0.10，僅梯度更新 train mode
    生效，蒐集/MCTS eval 關閉）、驗證集早停
    （early_stopping 預設啟用：targeted 保留約 20%
    對手本輪不訓練、保留集依累計 episodes 輪替，
    每 val_every 集以目前模型 vs 訓練前凍結模型在
    保留集打 val_games 局貪婪驗證，勝率低於最佳
    超過 early_stop_min_delta 連續 patience 次即停
    並還原最佳快照；validation_fn(model, episode)
    可注入回傳勝率/None）；對手多樣性與過擬合指標
    見 model._anti_overfit_info / _reward_stats 與
    targeted_stats["reward"]/["anti_overfit"]。
    無真實 torch（stub）時驗證早停明示未執行。
    Step78 共用模型閉環：extra_opponent_decks（沙盒高 CR
    構築）加入 targeted 對手輪替；sandbox_replay_buffer
    載入沙盒模型對局樣本，梯度 batch 混入
    sandbox_buffer_fraction 比例（預設 25%），與 MCTS
    自我對局樣本共同更新同一權重。線KD255：載入上限
    8192->16384（配 buffer 65536/每輪 8192），轉
    Python float32 tuple 約 3KB/筆、常駐約 +24MiB，
    換針對性訓練抽樣池加倍、減少同批樣本重複。統計見
    model._sandbox_feedback_info。
    Step114 使用者停止：should_stop() 回 True 時在
    episode／平行輪邊界提前結束訓練（不還原最佳快照、
    不跑結束自動評估，權重以最近一次 checkpoint 為準），
    model._user_stopped 為 True；進度回報 payload 含
    episodes_per_sec（自訓練開始的平均速率，供 UI
    即時速度顯示）。
    線A32：episodes/checkpoint_every 非正整數在任何副作用
    （封存拒載權重、備份 .prev）前明示 ValueError；原
    episodes<=0 會空跑印「完成」且不存權重，setup_all
    誤判成功續跑 calibrate。model._train_ok/_train_error
    標示實際完成與否（空牌組/缺牌組早退為 False），
    CLI/UI 呼叫端據此回非零/失敗，不假成功。
    """
    for _name, _val in (("episodes", episodes),
                        ("checkpoint_every", checkpoint_every)):
        if isinstance(_val, bool) or not isinstance(_val, int) \
                or _val < 1:
            raise ValueError(f"{_name} 須為正整數：{_val!r}")
    # 線B31：入口參數正規化（副作用前）。原 seed 壞值
    # np.random.seed 崩潰、eval_games 壞值訓練完成後才
    # int() 崩潰、sims/val_games 天文數字永不結束、
    # sandbox fraction NaN 夾成上限 0.5、patience/min_delta
    # 壞值 EarlyStopper 崩潰或永不早停。
    seed = _normalize_seed(seed)
    eval_games = _normalize_count(eval_games, 0, 0, 10000) \
        if eval_games is not None else 0
    sims = _normalize_count(sims, 32, 1, 4096)
    val_games = _normalize_count(
        val_games, DEFAULT_VAL_GAMES, 1, 10000)
    early_stop_patience = _normalize_count(
        early_stop_patience, DEFAULT_EARLY_STOP_PATIENCE, 1, 1000)
    early_stop_min_delta = _normalize_fraction(
        early_stop_min_delta,
        default=DEFAULT_EARLY_STOP_MIN_DELTA, hi=1.0)
    sandbox_buffer_fraction = _normalize_fraction(
        sandbox_buffer_fraction)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
    # Step127：訓練更新寫回選定模型檔（預設現役）
    weights_path = weights_path or MODEL_WEIGHTS_PATH
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = sanitize_lr(lr)
    weight_decay = clamp_weight_decay(weight_decay)
    dropout_rate = clamp_dropout(dropout_rate)
    model = SVAlphaNetV2(dropout_rate=dropout_rate).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    start_episode = 0
    weights_loaded = False
    if resume:
        start_episode = load_checkpoint(
            model, optimizer, weights_path=weights_path)
        weights_loaded = bool(start_episode)
        if start_episode:
            print(f"[Brain V2] 續訓：自 checkpoint 第 "
                  f"{start_episode} episodes 後繼續。", flush=True)
    if not start_episode:
        weights_loaded = bool(
            _load_weights(model, weights_path, device))

    # Step 18: 訓練前備份舊權重並保存舊 state 供結束評估；
    # 無既有權重檔時 old_state=None（只評估 vs 隨機）。
    # 模型線H2：檔存在但拒載（舊維度/損壞）時 model 是
    # 隨機初始化，不可誤當舊模型評估/還原；舊檔日期封存
    # 保留，old_state=None 從零訓練。
    old_state = None
    if os.path.exists(weights_path) and not weights_loaded:
        try:
            archived = archive_rejected_weights(weights_path)
            print(f"[Brain V2] 拒載的舊權重已封存至 "
                  f"{archived}，本次從零訓練。", flush=True)
        except Exception as e:
            print(f"[Brain V2] 警告：拒載舊權重封存失敗"
                  f"（{e}），訓練將覆寫現役檔。")
    elif weights_loaded:
        try:
            # .prev 存實際載入的 state（resume 時 checkpoint
            # 可能比現役檔新，複製現役檔會與 old_state 不一致）
            old_state = copy.deepcopy(model.state_dict())
            _prev = prev_weights_path(weights_path)
            torch.save(old_state, _prev + ".tmp")
            os.replace(_prev + ".tmp", _prev)
            print(f"[Brain V2] 舊權重已備份至 "
                  f"{prev_weights_path(weights_path)}",
                  flush=True)
        except Exception as e:
            old_state = None
            print(f"[Brain V2] 警告：舊權重備份失敗（{e}），"
                  "結束評估將略過 vs 舊。")

    named_decks, warnings = load_archetype_decks_named(
        db, archetypes_path)
    for w in warnings:
        print(f"[Brain V2] 構築警告：{w}")
    decks = [cards for _name, cards in named_decks]
    opponent_names = [name for name, _cards in named_decks]
    # Step78：沙盒高 CR 構築加入對手池（targeted 輪替與
    # 評估皆涵蓋，訓練學沙盒環境的強牌組）。格式接受
    # {name, deck_ids} dict 或 (name, deck_ids) tuple。
    _extra_opponents_added = []
    if targeted and extra_opponent_decks:
        for entry in extra_opponent_decks:
            if isinstance(entry, dict):
                extra_name = entry.get("name") or "沙盒對手"
                extra_ids = entry.get("deck_ids") or []
            else:
                extra_name, extra_ids = entry[0], entry[1]
            extra_deck, extra_warns = sanitize_deck_ids(
                list(extra_ids), db)
            for w in extra_warns:
                print(f"[Brain V2] 構築警告：[{extra_name}] {w}")
            if len(extra_deck) < 20:
                print(f"[Brain V2] 警告：沙盒對手 {extra_name} "
                      "有效卡不足，略過不加入訓練池。")
                continue
            unique_name = str(extra_name)
            suffix = 2
            while unique_name in opponent_names:
                unique_name = f"{extra_name}#{suffix}"
                suffix += 1
            decks.append(extra_deck)
            opponent_names.append(unique_name)
            _extra_opponents_added.append(unique_name)
    source = "meta_archetypes 真實構築"
    # Step 23：Nai 使用牌組固定加入配對輪替（置首，評估輪替
    # 必含該牌組對局）；解析失敗僅警告，不阻斷訓練。
    user_deck, user_warns = load_user_deck(db)
    for w in user_warns:
        print(f"[Brain V2] 構築警告：{w}")
    targeted_stats = None
    if targeted:
        # Step48：主方固定使用中牌組（ids 指定優先），
        # 對手 = 全部主流代表+變體逐一輪替，不混入訓練池。
        main_deck = None
        main_name = targeted_main_name or "使用中牌組"
        if targeted_main_deck_ids:
            main_deck, main_warns = sanitize_deck_ids(
                list(targeted_main_deck_ids), db)
            for w in main_warns:
                print(f"[Brain V2] 構築警告：[{main_name}] {w}")
            if len(main_deck) < 20:
                main_deck = None
        if main_deck is None:
            main_deck = user_deck
            main_name = targeted_main_name or USER_DECK_NAME
        if not main_deck or not decks:
            print("[Brain V2] 針對性訓練需要使用中牌組與主流對手池，"
                  "請先以分享連結/QR 匯入並跑 build-meta。")
            model._targeted_stats = {
                "ok": False, "main_name": main_name,
                "error": "缺少使用中牌組或主流對手池",
                "per_opponent": {}, "episodes": 0}
            model._train_ok = False
            model._train_error = "缺少使用中牌組或主流對手池"
            return model
        decks = [main_deck] + decks
        source = (f"針對性訓練：{main_name} vs "
                  f"主流+變體 x{len(opponent_names)}")
        from league_training import empty_league_stats
        targeted_stats = {
            "ok": True, "main_name": main_name, "episodes": 0,
            "league": empty_league_stats(
                enabled=opponent_league,
                current_ratio=league_current_ratio),
            "wins": 0, "losses": 0, "draws": 0, "winrate": None,
            "reward": empty_reward_stats(),
            "per_opponent": {
                name: {"games": 0, "wins": 0, "losses": 0,
                       "draws": 0, "winrate": None}
                for name in opponent_names}}
        user_deck = main_deck
    else:
        if user_deck:
            decks = [user_deck] + decks
            source += f" + {USER_DECK_NAME}"
        # Step 43：UI 新增的訓練牌組加入配對輪替（解析失敗僅警告）
        training_decks, td_warns = load_training_decks(db)
        for w in td_warns:
            print(f"[Brain V2] 構築警告：{w}")
        if training_decks:
            decks = decks + training_decks
            source += f" + 訓練牌組 x{len(training_decks)}"
        if len(decks) < 2:
            decks = build_random_decks(db, num_decks=10)
            source = "隨機牌組（fallback）"
            if user_deck:  # fallback 仍保留使用者牌組配對
                decks = [user_deck] + decks
                source += f" + {USER_DECK_NAME}"
    if not decks:
        print("[Brain V2] 卡池為空，無法訓練。")
        model._train_ok = False
        model._train_error = "卡池為空，無可用訓練牌組"
        return model

    # Step54：league 快照池（僅 targeted）。初始權重為錨點
    # 快照，訓練中定期加入新快照；對手來源逐局由主程序
    # assign（單程序/平行一致，平行 fallback 不重抽）。
    _league_pool = None
    _league_every = None
    if targeted:
        from league_training import LeaguePool, snapshot_interval
        # Step321 PSRO-lite 啟用（Nai 核准第一波）：依主方
        # 對各快照勝率加權抽歷史對手，結果於 _ingest_result
        # 回報 record_result；越打不贏的快照越常遇到。
        _league_pool = LeaguePool(
            league_size=league_size,
            current_ratio=league_current_ratio,
            enabled=opponent_league, weighted=True)
        _league_every = snapshot_interval(
            episodes, league_size=league_size,
            snapshot_every=league_snapshot_every)
        if opponent_league:
            _league_pool.add("初始權重", 0, model.state_dict())
            targeted_stats["league"]["snapshots"] = \
                _league_pool.summary()["snapshots"]
            targeted_stats["league"]["pool_size"] = len(_league_pool)
    # Step55：正反方獎勵統計 + 防過擬合（驗證早停/保留集）。
    _reward_stats = empty_reward_stats()
    _episodes_done = [0]
    _early_stop_flag = [False]
    _user_stop_flag = [False]  # Step114：使用者停止（不還原最佳快照）
    _deck_pair_counts = [0] * len(decks)
    _initial_state = copy.deepcopy(model.state_dict())
    _best_state = [copy.deepcopy(_initial_state)]
    _val_every = validation_interval(episodes, val_every)
    _val_games = val_games  # 線B31 入口已正規化
    _stopper = EarlyStopper(patience=early_stop_patience,
                            min_delta=early_stop_min_delta,
                            enabled=early_stopping)
    _validation_skipped_reason = None
    _validation_active = bool(early_stopping)
    if _validation_active and validation_fn is None:
        from parallel_training import torch_parallel_ready
        _torch_ok, _torch_reason = torch_parallel_ready()
        if not _torch_ok:
            _validation_active = False
            _validation_skipped_reason = (
                f"無真實 torch（{_torch_reason}），"
                "stub 環境不跑驗證對局")
    elif not early_stopping:
        _validation_skipped_reason = "early_stopping=False 已停用"
    _holdout_indices = []
    _training_opponent_indices = None
    if targeted:
        if _validation_active:
            _holdout_indices = holdout_opponent_indices(
                len(opponent_names), offset=start_episode)
        _training_opponent_indices = [
            i for i in range(len(opponent_names))
            if i not in set(_holdout_indices)]
        if not _training_opponent_indices:
            _training_opponent_indices = list(
                range(len(opponent_names)))
            _holdout_indices = []
    _validation_model = [None]

    _last_validation_detail = [None]

    def _run_validation(ep):
        """驗證勝率：目前模型 vs 訓練前凍結模型。

        Step83 重做量測（舊版 ep125-625 恆 50.0%）：
        - 配對換座：每對同牌組、同 env seed 打兩局互換
          先後手，消除洗牌與座位變異（舊版逐局不同 seed
          且牌組索引與座位奇偶同步混淆）。
        - 溫度採樣 policy（tau=0.7）取代裸貪婪 argmax：
          從零初期 current/initial 貪婪功能等價（都傾向
          結束回合/只打臉），鏡像驗證飽和成全和局或
          座位全勝，勝率精確鎖死 50% 零判別力。
        - 回傳 (score, detail)：detail 含勝/敗/和、先後手
          拆分、平均終局回合/血量差；退化（和局率>=80%
          或座位勝率>=90%）時 score=None 不餵 EarlyStopper、
          不更新最佳快照，log 明示。
        targeted：主方牌組 vs 保留對手（無保留集時全部
        對手）；一般訓練同牌組鏡像輪替。失敗回 (None, None)
        不計早停（不假裝驗證通過）。
        """
        if validation_fn is not None:
            try:
                value = validation_fn(model, ep)
                return (None if value is None else float(value)), None
            except Exception as e:
                print(f"[Brain V2] 警告：驗證函式失敗（{e}），"
                      "本次不計早停。", flush=True)
                return None, None
        try:
            from anti_overfit import summarize_validation
            from train_eval import make_sampled_policy
            if _validation_model[0] is None:
                _vm = SVAlphaNetV2(dropout_rate=0.0).to(device)
                _vm.load_state_dict(copy.deepcopy(_initial_state))
                _set_model_mode(_vm, False)
                _validation_model[0] = _vm
            _set_model_mode(model, False)
            current_eval = make_torch_evaluator(model, device)
            initial_eval = make_torch_evaluator(
                _validation_model[0], device)
            rng = random.Random(
                (int(seed or 0) * 1000003 + ep * 7919) % (2 ** 31))
            records = []
            pairs = (_val_games + 1) // 2
            for pair in range(pairs):
                if targeted:
                    pool = _holdout_indices or list(
                        range(len(opponent_names)))
                    opp_deck = decks[pool[pair % len(pool)] + 1]
                    main_deck = decks[0]
                else:
                    main_deck = opp_deck = decks[pair % len(decks)]
                pair_seed = rng.randrange(2 ** 31)
                for seat in range(2):
                    if len(records) >= _val_games:
                        break
                    current_is_first = (seat == 0)
                    deck_first, deck_second = (
                        (main_deck, opp_deck) if current_is_first
                        else (opp_deck, main_deck))
                    # 配對同 seed：洗牌/留換/隨機效果序列相同，
                    # 只換座位與 policy 身分。
                    env = SVHeadlessEnv(list(deck_first),
                                        list(deck_second),
                                        seed=pair_seed)
                    current_policy = make_sampled_policy(
                        current_eval, db, temperature=0.7,
                        rng=random.Random(pair_seed ^ 0x5EED))
                    initial_policy = make_sampled_policy(
                        initial_eval, db, temperature=0.7,
                        rng=random.Random(pair_seed ^ 0x1A17))
                    policies = ([current_policy, initial_policy]
                                if current_is_first
                                else [initial_policy, current_policy])
                    steps = 0
                    while not env.done and steps < 1000:  # 線KI255
                        action = int(policies[env.active](
                            env, env.active))
                        if not env.step(action):
                            env.step(158)
                        steps += 1
                    current_player = 0 if current_is_first else 1
                    if env.winner == current_player:
                        result = 1
                    elif env.winner in (0, 1):
                        result = 0
                    else:
                        result = -1
                    records.append({
                        "result": result,
                        "current_is_first": current_is_first,
                        "steps": steps, "turn": env.turn,
                        "hp_diff": (env.hp[current_player]
                                    - env.hp[1 - current_player])})
            detail = summarize_validation(records)
            _last_validation_detail[0] = detail
            if detail["degenerate"]:
                return None, detail
            return detail["winrate"], detail
        except Exception as e:
            print(f"[Brain V2] 警告：驗證對局失敗（{e}），"
                  "本次不計早停。", flush=True)
            return None, None

    def _anti_overfit_info():
        if targeted and targeted_stats is not None:
            counts = [targeted_stats["per_opponent"][name]["games"]
                      for name in opponent_names]
            train_winrate = targeted_stats.get("winrate")
        else:
            counts = list(_deck_pair_counts)
            main_side = _reward_stats.get("main") or {}
            games = main_side.get("games") or 0
            train_winrate = (
                (main_side.get("wins", 0)
                 + 0.5 * main_side.get("draws", 0)) / games
                if games else None)
        diversity = opponent_diversity(counts)
        validation = _stopper.summary()
        indicators = overfit_indicators(
            train_winrate=train_winrate, validation=validation,
            diversity=diversity, shaping_cap=SHAPING_CAP)
        return {
            "weight_decay": weight_decay,
            "dropout_rate": dropout_rate,
            "shaping_cap": SHAPING_CAP,
            "early_stopping": bool(early_stopping),
            "val_every": _val_every, "val_games": _val_games,
            "holdout_opponents": [opponent_names[i]
                                  for i in _holdout_indices]
            if targeted else [],
            "validation_note": (
                "對手池過小未保留驗證集，驗證以全部對手計"
                if targeted and _validation_active
                and not _holdout_indices else None),
            "validation_skipped_reason":
                _validation_skipped_reason,
            "validation": validation,
            "last_validation_detail": _last_validation_detail[0],
            "diversity": diversity,
            "indicators": indicators,
            "episodes_done": _episodes_done[0],
            "episodes_requested": int(episodes or 0),
            "early_stopped": bool(_stopper.stopped),
        }

    buffer = []
    # Step83 訓練診斷：loss/梯度範數/pi 形狀 EMA，驗證時
    # 印出分辨「學不動」原因（loss 不降、梯度消失/爆炸、
    # pi 塌縮到結束回合），舊版完全無此輸出。
    _diag = {"loss_ema": None, "policy_loss_ema": None,
             "value_loss_ema": None, "grad_norm_ema": None,
             "pi_end_turn_ema": None, "pi_entropy_ema": None,
             "updates": 0, "skipped_nonfinite": 0}
    # Step78：載入沙盒回饋樣本（缺檔明示，不假裝有資料）
    _sandbox_samples = []
    _sandbox_feedback = {
        "enabled": bool(sandbox_replay_buffer),
        "available": 0, "loaded": 0, "used_draws": 0,
        "updates_with_sandbox": 0,
        "fraction": sandbox_buffer_fraction,
        "extra_opponents": list(_extra_opponents_added),
        "error": None}
    if sandbox_replay_buffer:
        try:
            from shared_model import load_training_samples
            _sandbox_samples, _buffer_info = load_training_samples(
                base_dir=sandbox_buffer_base_dir,
                limit=sandbox_buffer_max_samples)
            _sandbox_feedback["available"] = _buffer_info.get(
                "available", 0)
            _sandbox_feedback["loaded"] = _buffer_info.get(
                "loaded", 0)
            _sandbox_feedback["path"] = _buffer_info.get("path")
            _sandbox_feedback["metadata"] = _buffer_info.get(
                "metadata")
            if not _sandbox_samples:
                _sandbox_feedback["error"] = _buffer_info.get(
                    "error")
        except Exception as e:
            _sandbox_feedback["error"] = str(e)
    print(f"[Brain V2] 開始 DeepSets 置換不變網路自我對弈訓練 "
          f"(裝置: {device}, GLOBAL_DIM: {GLOBAL_DIM}, "
          f"牌組來源: {source} x{len(decks)})", flush=True)
    # Step 26C：課程排程統計（精確佔比）印出供使用者核對；
    # 無使用者牌組時 user_index=None，配對退回均勻輪替。
    from curriculum import (curriculum_pair_indices,
                            curriculum_summary)
    user_deck_index = 0 if user_deck else None
    curr_summary = curriculum_summary(
        episodes, len(decks), user_index=user_deck_index,
        enabled=curriculum, split=curriculum_split,
        weight=user_deck_weight)
    if targeted:
        print(f"[Brain V2] 針對性訓練：主方固定 "
              f"{targeted_stats['main_name']}，對手輪替 "
              f"{len(opponent_names)} 套主流+變體"
              "（每位先/後攻各一局）。", flush=True)
        if opponent_league:
            print(f"[Brain V2] 對手機制：反方同步變強"
                  f"（self-play 共用模型，"
                  f"{_league_pool.current_ratio * 100:.0f}% 對局"
                  f"對手用最新權重）+ league 歷史快照池"
                  f"（其餘輪替初始/歷史快照，每 {_league_every} "
                  f"episodes 新增一份、上限 "
                  f"{_league_pool.league_size} 份，防策略循環/"
                  "遺忘；歷史局只訓練主方樣本）。", flush=True)
        else:
            print("[Brain V2] 對手機制：雙方共用最新模型 "
                  "self-play（反方同步變強；league 快照池"
                  "已停用）。", flush=True)
    elif curr_summary["enabled"] and user_deck:
        print(f"[Brain V2] 訓練課程：前 {curr_summary['front_episodes']} "
              f"episodes 均勻配對，後 {curr_summary['back_episodes']} "
              f"episodes 使用者牌組權重 "
              f"x{curr_summary['user_deck_weight']:g}"
              f"（後段含使用者牌組對局 "
              f"{(curr_summary['back_user_pair_fraction'] or 0) * 100:.1f}%、"
              f"全程 {(curr_summary['user_pair_fraction'] or 0) * 100:.1f}%）",
              flush=True)
    elif curr_summary["enabled"]:
        print("[Brain V2] 訓練課程：無使用者牌組，"
              "全程均勻配對（課程加權不生效）。", flush=True)
    else:
        print("[Brain V2] 訓練課程：已停用（--no-curriculum），"
              "全程均勻配對。", flush=True)
    # Step41A：印出演算法參數供使用者核對實際生效設定
    print(f"[Brain V2] Step41A 參數：Dirichlet alpha="
          f"{dirichlet_alpha:g} eps={dirichlet_epsilon:g}（僅訓練）| "
          f"溫度 tau {tau_init:g}->{tau_final:g}"
          f"（前 {temp_moves} 步後衰減）| FPU reduction="
          f"{fpu_reduction:g} | 梯度裁剪 {grad_clip_norm} | "
          f"每 episode 更新 "
          f"{updates_per_episode if updates_per_episode is not None else 'auto(上限' + str(MAX_UPDATES_PER_EPISODE) + ')'} 次",
          flush=True)
    print(f"[Brain V2] Step55 獎勵機制：正反方零和對稱 "
          "勝+1/敗-1/和0 + 血量差 shaping(±0.10) + 場面 "
          "shaping(±0.05) + 回合效率(±0.05，越早分勝負"
          "幅度越大)，總 shaping 上限 ±0.20，value target "
          "clamp [-1,1]。", flush=True)
    print(f"[Brain V2] Step55 防過擬合：weight decay "
          f"{weight_decay:g}、dropout {dropout_rate:g}"
          "（僅梯度更新開啟，蒐集/MCTS 關閉）、"
          + (f"驗證集早停（每 {_val_every} episodes 驗證 "
             f"{_val_games} 局 vs 訓練前模型，保留對手 "
             f"{len(_holdout_indices)} 套，連續 "
             f"{_stopper.patience} 次回落即停還原最佳）"
             if _validation_active else
             f"驗證集早停未執行（{_validation_skipped_reason}）")
          + "、對手多樣性（主流+變體+league）。", flush=True)
    if sandbox_replay_buffer:
        if _sandbox_samples:
            print(f"[Brain V2] Step78 沙盒回饋：載入 "
                  f"{len(_sandbox_samples)} 筆沙盒模型對局樣本，"
                  f"梯度 batch 混入 "
                  f"{sandbox_buffer_fraction * 100:.0f}%"
                  + (f"；沙盒高 CR 對手 "
                     f"{len(_extra_opponents_added)} 套加入輪替"
                     if _extra_opponents_added else "")
                  + "。", flush=True)
        else:
            print("[Brain V2] Step78 沙盒回饋：尚無沙盒樣本"
                  f"（{_sandbox_feedback.get('error')}），"
                  "本輪僅 MCTS 自我對局訓練。", flush=True)
    if str(device) == "cpu":
        print("[Brain V2] 提示：CPU 訓練較慢，每個 episode 含多次 "
              "MCTS 搜尋，可能需數十秒至數分鐘；進度會逐 episode "
              "印出，長時間無新進度才需懷疑卡住。", flush=True)
    # Step49A：平行 worker 解析（0/1 單程序與舊路徑等價；
    # -1 自動偵測保留 1 核、上限 8；夾值/降級皆明示）。
    from parallel_training import (
        ParallelCollector, collect_episode_task, format_throughput,
        init_worker, plan_episode_rounds,
        resolve_worker_count_detailed, snapshot_state_dict,
        torch_parallel_ready, update_targeted_stats,
        validate_episode_result)
    _worker_info = resolve_worker_count_detailed(workers)
    _effective_workers = _worker_info["effective"]
    if episodes and _effective_workers > max(1, int(episodes)):
        _effective_workers = max(1, int(episodes))
    _parallel_requested = _worker_info["effective"] > 1
    _fallback_reason = None
    if _parallel_requested:
        print(f"[Brain V2] 平行訓練：workers={workers} -> "
              f"有效 {_effective_workers}（{_worker_info['reason']}）；"
              "worker 以 CPU 只蒐集樣本（每 worker torch "
              "執行緒=1），主程序集中梯度更新，每輪換權重快照。",
              flush=True)
        _torch_ok, _torch_reason = torch_parallel_ready()
        if not _torch_ok:
            _fallback_reason = f"無真實 torch：{_torch_reason}"
            print(f"[Brain V2] 警告：{_fallback_reason}，"
                  "退回單程序訓練，不假裝平行成功。", flush=True)
            _effective_workers = 1
        elif _effective_workers <= 1:
            _fallback_reason = "episodes 過少或核心不足，單程序"
            print("[Brain V2] 平行訓練有效 worker 為 1，"
                  "以單程序訓練。", flush=True)
    train_start = time.monotonic()
    # Step28C：evaluator 全程重用（原版每步 run_single_... 內
    # 新建，堆疊緩衝每葉節點重新 np.stack 配置）；緩衝在
    # forward 同步完成後才被下一葉覆寫，重用安全（Step17
    # evaluate_states_batch 契約），搜尋/訓練語意不變。
    # model 物件不變，optimizer 更新權重自動反映於後續推論。
    train_evaluator = make_torch_evaluator(model, device)
    # 進度間隔：小規模逐 episode 印，大規模約印 20 次
    progress_every = 1 if episodes <= 20 else max(1, episodes // 20)
    checkpoint_every = max(1, int(checkpoint_every or 50))

    def _pair_for_episode(ep):
        # Step 26C：課程配對（前段均勻索引以累計 episode
        # 連續，後段使用者牌組加權；停用時等同舊輪替）。
        # Step49A：配對一律在主程序決定，worker 只執行
        # 指定對局，targeted 輪替/課程統計才正確。
        if targeted:
            # Step55：保留驗證對手本輪不進訓練輪替
            _pool = _training_opponent_indices or list(
                range(len(opponent_names)))
            _i0, _i1, _slot, main_is_first = targeted_pair_indices(
                ep, len(_pool))
            opp_idx = _pool[_slot]
            if main_is_first:
                return 0, opp_idx + 1, opp_idx, \
                    opponent_names[opp_idx], True
            return opp_idx + 1, 0, opp_idx, \
                opponent_names[opp_idx], False
        i0, i1 = curriculum_pair_indices(
            ep, episodes, len(decks),
            user_index=user_deck_index,
            enabled=curr_summary["enabled"],
            split=curr_summary["split"],
            weight=curr_summary["user_deck_weight"],
            base_episode=start_episode + ep)
        return i0, i1, None, None, None

    def _assignment_for_episode(ep):
        # Step54：對手來源由主程序逐局決定（平行任務攜帶
        # assignment，fallback 重蒐集不重抽、不重複計數）。
        if _league_pool is None:
            return {"source": "current", "label": "最新權重",
                    "snapshot_episode": None, "state_dict": None,
                    "episode": ep}
        return _league_pool.assign(ep)

    _opponent_model = [None]
    _opponent_evaluator = [None]
    _opponent_loaded_label = [None]

    def _load_opponent_evaluator(assignment):
        # 歷史快照載入獨立模型（不覆寫主模型）；同 label
        # 連續使用不重載。快照為 CPU numpy，轉 tensor 複本。
        if _opponent_model[0] is None:
            _opponent_model[0] = SVAlphaNetV2().to(device)
            _opponent_evaluator[0] = make_torch_evaluator(
                _opponent_model[0], device)
        label = assignment.get("label")
        if _opponent_loaded_label[0] != label:
            snapshot = assignment.get("state_dict") or {}
            if snapshot:
                _opponent_model[0].load_state_dict({
                    key: torch.from_numpy(np.array(value, copy=True))
                    for key, value in snapshot.items()})
            _opponent_loaded_label[0] = label
        _opponent_model[0].eval()
        return _opponent_evaluator[0]

    def _collect_single(ep, i0, i1, opp_idx, opp_name, main_is_first,
                        opponent_assignment=None):
        """單程序蒐集一局（原訓練迴圈邏輯，語意不變）。"""
        d0, d1 = decks[i0], decks[i1]
        env = SVHeadlessEnv(d0, d1)
        # Step54：league 歷史局對手方用凍結快照決策
        assignment = opponent_assignment or {
            "source": "current", "label": "最新權重"}
        opponent_source = assignment.get("source") or "current"
        main_side = None
        opponent_evaluator = train_evaluator
        if opponent_source == "league" and main_is_first is not None:
            main_side = 0 if main_is_first else 1
            opponent_evaluator = _load_opponent_evaluator(assignment)
        traj = []
        last_heartbeat = time.monotonic()
        _set_model_mode(model, False)  # 蒐集關 dropout
        # 線B22：步數上限 600（同平行蒐集/train_eval）；原無
        # 上限且忽略非法 step（no-op）可無限迴圈、traj 無界。
        while not env.done and len(traj) < 600:
            hidden_pool = env.hands[1 - env.active] + env.decks[1 - env.active]
            _is_opponent_turn = (
                main_side is not None and env.active != main_side)
            pi, _ = run_single_determinized_tree(
                env,
                _opponent_model[0] if _is_opponent_turn else model,
                db, device, hidden_pool, sims=sims,
                evaluator=(opponent_evaluator if _is_opponent_turn
                           else train_evaluator),  # Step28C 重用緩衝
                # Step41A：訓練專用 Dirichlet 根噪聲 + FPU
                fpu_reduction=fpu_reduction,
                dirichlet_alpha=dirichlet_alpha,
                dirichlet_epsilon=dirichlet_epsilon,
                # Step321 Gumbel completed-Q 啟用（Nai 核准
                # 第一波）：訓練 pi 目標改 improved policy。
                gumbel_target=True)
            step_idx = len(traj)
            _actor = env.active
            _state_tuple = env.encode_structured_state(db)
            # Step41A 溫度退火：前期依 pi 採樣探索、後期近
            # argmax（見 temperature_for_step）
            tau = temperature_for_step(
                step_idx, temp_moves=temp_moves,
                tau_init=tau_init, tau_final=tau_final)
            # 線ME255：pi 目標與採樣同步遮罩漏打臉結束。
            try:
                _mask = env.get_legal_mask()
                if any(_mask[127 + _i * 6] > 0
                       for _i in range(5)):
                    pi = np.array(pi, copy=True)
                    pi[158] = 0
                    if pi.sum() > 0:
                        pi = pi / pi.sum()
            except Exception:
                pass
            _action = sample_action_from_pi(pi, tau)
            if not env.step(_action):
                if not env.step(158):
                    traj.append((_state_tuple, pi, _actor))
                    break
            # 第一層 Batch B：traj 只存訓練用欄位
            # (state, pi, player)；shaping/agg/bonus/
            # fusion 死欄位與每步 phi 計算已移除
            # （target Step326 起 outcome-only）。
            traj.append((_state_tuple, pi, _actor))
            # episode 內心跳：CPU 單局可能很久，每 15 秒報一次步數
            now = time.monotonic()
            if now - last_heartbeat >= 15.0:
                last_heartbeat = now
                print(f"[Brain V2] episode {ep}/{episodes} 進行中 | "
                      f"已走 {len(traj)} 步 | "
                      f"已耗時 {now - train_start:.0f}s", flush=True)
        truncated = not env.done
        if truncated:
            traj = []  # 線B22：截斷局勝負未知，樣本不進訓練
        samples = []
        skipped_opponent = 0
        for _entry in traj:
            state_tuple, pi, player = _entry
            # Step54：歷史局凍結對手樣本不訓練（舊策略 pi）
            if main_side is not None and player != main_side:
                skipped_opponent += 1
                continue
            # Step326：訓練 target outcome-only
            # （勝+1/敗-1/和-1），shaping 僅診斷。
            target = training_value_target(env.winner, player)
            samples.append((state_tuple, pi, target))
        return {"episode": ep, "i0": i0, "i1": i1,
                "opp_idx": opp_idx, "opp_name": opp_name,
                "main_is_first": main_is_first,
                "opponent_source": opponent_source,
                "opponent_label": assignment.get("label"),
                "samples_trained": len(samples),
                "samples_skipped_opponent": skipped_opponent,
                "winner": env.winner, "truncated": truncated,
                "steps": len(samples),
                "turn": env.turn, "reward": episode_reward(env),
                "samples": samples}

    def _collect_single_task(task):
        """平行失敗降級：以 task 逐局 seed 在主程序蒐集。"""
        task_seed = task.get("seed")
        if task_seed is not None:
            random.seed(task_seed)
            np.random.seed(int(task_seed) % (2 ** 32))
        return _collect_single(
            task["episode"], task["i0"], task["i1"],
            task.get("opp_idx"), task.get("opp_name"),
            task.get("main_is_first"),
            opponent_assignment={
                "source": task.get("opponent_source") or "current",
                "label": task.get("opponent_label"),
                "state_dict": task.get("opponent_state_dict")})

    def _ingest_result(result):
        """主程序集中處理一局：統計/buffer/梯度/checkpoint/進度。

        單程序與平行共用此路徑；平行結果依 episode 排序後
        逐局 ingest，中途 targeted 統計與單程序一致。
        """
        if _early_stop_flag[0]:
            return  # 早停後同輪剩餘結果不再訓練/計數
        ep = result["episode"]
        _episodes_done[0] = max(_episodes_done[0], ep)
        for _di in (result.get("i0"), result.get("i1")):
            if isinstance(_di, int) and 0 <= _di < len(
                    _deck_pair_counts):
                _deck_pair_counts[_di] += 1
        update_reward_stats(_reward_stats, result)
        # Step321 PSRO-lite 接線：league 局結果回報池中，
        # 供加權抽樣；截斷局勝負未知不計（不假裝和局）。
        if (_league_pool is not None
                and result.get("opponent_source") == "league"
                and result.get("main_is_first") is not None
                and not result.get("truncated")):
            _main_side = 0 if result["main_is_first"] else 1
            _winner = result.get("winner")
            _league_pool.record_result(
                result.get("opponent_label"),
                True if _winner == _main_side else
                False if _winner in (0, 1) else None)
        for group in optimizer.param_groups:
            group["lr"] = lr_for_episode(lr, ep, episodes)
        if targeted_stats is not None:
            update_targeted_stats(targeted_stats, result)
        buffer.extend(result["samples"])
        if result["samples"]:
            _pis = np.array([x[1] for x in result["samples"]],
                            dtype=np.float64)
            _end_mass = float(_pis[:, 158].mean())
            _ent = float(-(_pis * np.log(
                np.maximum(_pis, 1e-12))).sum(axis=1).mean())
            for _key, _value in (("pi_end_turn_ema", _end_mass),
                                 ("pi_entropy_ema", _ent)):
                _diag[_key] = (_value if _diag[_key] is None
                               else 0.9 * _diag[_key]
                               + 0.1 * _value)
        # Step28C 原地截斷；Step83 上限 25000->8000 降陳舊度。
        if len(buffer) > REPLAY_BUFFER_CAP:
            del buffer[:len(buffer) - REPLAY_BUFFER_CAP]
        # Step41A：每 episode 多次梯度更新（auto 依 traj
        # 長度比例、上限 8；每次重新抽 batch），取代舊版
        # 每 episode 僅 1 次。梯度裁剪在 backward 後、
        # step 前（clip_gradients，預設範數上限 1.0）。
        n_updates = gradient_updates_for_episode(
            result["steps"], updates_per_episode)
        episode_loss = None
        _set_model_mode(model, True)  # 梯度更新開 dropout
        if len(buffer) + len(_sandbox_samples) >= 128 \
                and buffer:
            for _ in range(n_updates):
                # Step78：batch 混入沙盒回饋樣本（比例夾
                # 0..0.5，避免舊策略樣本淹沒 MCTS 新樣本）
                fraction = sandbox_buffer_fraction
                n_sandbox = min(
                    len(_sandbox_samples),
                    int(round(128 * fraction)))
                n_self = 128 - n_sandbox
                if len(buffer) < n_self:
                    n_sandbox = min(len(_sandbox_samples),
                                    128 - len(buffer))
                    n_self = 128 - n_sandbox
                batch = random.sample(buffer, n_self)
                if n_sandbox:
                    batch += random.sample(
                        _sandbox_samples, n_sandbox)
                    random.shuffle(batch)
                    _sandbox_feedback["used_draws"] += n_sandbox
                    _sandbox_feedback[
                        "updates_with_sandbox"] += 1
                g_b = torch.tensor(np.array([x[0][0] for x in batch], dtype=np.float32), device=device)
                hm_b = torch.tensor(np.array([x[0][1] for x in batch], dtype=np.float32), device=device)
                mb_b = torch.tensor(np.array([x[0][2] for x in batch], dtype=np.float32), device=device)
                ob_b = torch.tensor(np.array([x[0][3] for x in batch], dtype=np.float32), device=device)
                pi_b = torch.tensor(np.array([x[1] for x in batch], dtype=np.float32), device=device)
                z_b = torch.tensor(np.array([x[2] for x in batch], dtype=np.float32), device=device)
                # Step357 card_id：同沙盒口徑遮蔽/dropout
                from card_vocab import mask_card_ids as _mask_ids
                _ids_raw = np.array([
                    x[0][4] if len(x[0]) > 4
                    else np.zeros(19, dtype=np.int16)
                    for x in batch], dtype=np.int64)
                _ids_np = _mask_ids(
                    _ids_raw, card_id_enabled(),
                    rng=np.random.default_rng(),
                    item_dropout=0.05, sample_dropout=0.05)
                ids_b = torch.tensor(_ids_np, device=device)
                logits, v_pred = model(g_b, hm_b, mb_b, ob_b,
                                       ids_b)
                _policy_loss = -(pi_b * F.log_softmax(
                    logits, dim=-1)).sum(dim=-1).mean()
                _value_loss = F.mse_loss(v_pred, z_b)
                loss = (POLICY_LOSS_WEIGHT * _policy_loss
                        + VALUE_LOSS_WEIGHT * _value_loss)
                if not math.isfinite(float(loss.detach())):
                    # loss 非有限：跳過本步不更新，避免 NaN
                    # 污染權重後被 checkpoint 存下
                    _diag["skipped_nonfinite"] = _diag.get(
                        "skipped_nonfinite", 0) + 1
                    continue
                optimizer.zero_grad()
                loss.backward()
                _gnorm = clip_gradients(model, grad_clip_norm)
                if _gnorm is not None and not math.isfinite(
                        float(_gnorm)):
                    # 梯度範數非有限：不 step，清梯度跳過
                    optimizer.zero_grad()
                    _diag["skipped_nonfinite"] = _diag.get(
                        "skipped_nonfinite", 0) + 1
                    continue
                optimizer.step()
                episode_loss = float(loss.detach())
                _diag["updates"] += 1
                # 線F11：policy/value 分項 EMA，總 loss 看不出
                # 哪一頭主導/停滯（平衡不可觀測）。
                for _key, _value in (
                        ("loss_ema", episode_loss),
                        ("policy_loss_ema",
                         float(_policy_loss.detach())),
                        ("value_loss_ema",
                         float(_value_loss.detach())),
                        ("grad_norm_ema",
                         float(_gnorm) if _gnorm is not None
                         else None)):
                    if _value is not None and math.isfinite(_value):
                        _diag[_key] = (_value if _diag[_key] is None
                                       else 0.95 * _diag[_key]
                                       + 0.05 * _value)
        _set_model_mode(model, False)
        # Step55：驗證集早停（驗證勝率連續回落停+還原最佳）
        if (_validation_active and not _early_stop_flag[0]
                and ep % _val_every == 0):
            print(f"[Brain V2] 訓練診斷 ep{ep}：loss "
                  f"{_diag['loss_ema'] if _diag['loss_ema'] is None else round(_diag['loss_ema'], 4)}、"
                  f"policy {_diag['policy_loss_ema'] if _diag['policy_loss_ema'] is None else round(_diag['policy_loss_ema'], 4)}、"
                  f"value {_diag['value_loss_ema'] if _diag['value_loss_ema'] is None else round(_diag['value_loss_ema'], 4)}、"
                  f"梯度範數 "
                  f"{_diag['grad_norm_ema'] if _diag['grad_norm_ema'] is None else round(_diag['grad_norm_ema'], 4)}、"
                  f"pi 結束回合質量 "
                  f"{_diag['pi_end_turn_ema'] if _diag['pi_end_turn_ema'] is None else round(_diag['pi_end_turn_ema'], 3)}、"
                  f"pi 熵 "
                  f"{_diag['pi_entropy_ema'] if _diag['pi_entropy_ema'] is None else round(_diag['pi_entropy_ema'], 2)}、"
                  f"累計更新 {_diag['updates']} 次、lr "
                  f"{optimizer.param_groups[0]['lr']:.2e}",
                  flush=True)
            _val, _detail = _run_validation(ep)
            from anti_overfit import format_validation_detail
            _detail_text = format_validation_detail(_detail)
            if _val is None and _detail_text:
                # Step83 退化守衛：飽和勝率不餵 EarlyStopper
                print(f"[Brain V2] 驗證 ep{ep}：{_detail_text}",
                      flush=True)
            if _val is not None:
                _decision = _stopper.update(ep, _val)
                print(f"[Brain V2] 驗證 ep{ep}：勝率 "
                      f"{_val * 100:.1f}%（最佳 "
                      f"{_stopper.best_winrate * 100:.1f}% "
                      f"@ep{_stopper.best_episode}，回落計數 "
                      f"{_stopper.bad_count}/{_stopper.patience}，"
                      f"連續未創新高 "
                      f"{_stopper.plateau_count} 次）"
                      + (f"；{_detail_text}" if _detail_text else ""),
                      flush=True)
                if _stopper.plateau_count >= 3:
                    print("[Brain V2] 警告：驗證勝率連續 "
                          f"{_stopper.plateau_count} 次未創新高，"
                          "模型可能停滯或驗證判別力不足；"
                          "請看上方勝/敗/和拆分與 loss 診斷。",
                          flush=True)
                if _decision["is_best"]:
                    _best_state[0] = copy.deepcopy(
                        model.state_dict())
                if _decision["should_stop"] and ep < episodes:
                    _early_stop_flag[0] = True
                    try:
                        model.load_state_dict(copy.deepcopy(
                            _best_state[0]))
                        save_checkpoint(
                            model, optimizer,
                            start_episode + ep,
                            weights_path=weights_path)
                        print(f"[Brain V2] 早停：驗證勝率連續 "
                              f"{_stopper.bad_count} 次回落，"
                              f"停於 ep{ep} 並還原最佳快照 "
                              f"(ep{_stopper.best_episode})。",
                              flush=True)
                    except Exception as e:
                        print(f"[Brain V2] 警告：早停還原最佳"
                              f"快照失敗（{e}）。", flush=True)
        if ep % checkpoint_every == 0 or ep == episodes:
            if not _early_stop_flag[0]:
                save_checkpoint(model, optimizer,
                                start_episode + ep,
                                weights_path=weights_path)
        # Step54：定期把目前權重加入 league 池（平行時本輪
        # assignment 已決定，下一輪起才抽得到新快照）。
        if (_league_pool is not None and opponent_league
                and _league_every and ep % _league_every == 0
                and ep < episodes):
            if _league_pool.add(f"ep{ep}", ep, model.state_dict()):
                print(f"[Brain V2] league 快照池新增 ep{ep}"
                      f"（目前 {len(_league_pool)} 份："
                      f"{'、'.join(_league_pool.labels)}）",
                      flush=True)
            if targeted_stats is not None:
                targeted_stats["league"]["snapshots"] = \
                    _league_pool.summary()["snapshots"]
                targeted_stats["league"]["pool_size"] = \
                    len(_league_pool)
        if ep % progress_every == 0 or ep == episodes:
            _elapsed = time.monotonic() - train_start
            print(format_train_progress(
                ep, episodes, _elapsed,
                len(buffer), steps=result["steps"]), flush=True)
            if progress_callback is not None:
                try:
                    progress_callback({
                        "episode": ep, "episodes": episodes,
                        "targeted": bool(targeted),
                        "loss": episode_loss,
                        "buffer": len(buffer),
                        "elapsed_sec": _elapsed,
                        "episodes_per_sec": (
                            ep / _elapsed if _elapsed > 0 else None),
                        "targeted_stats": targeted_stats,
                        "workers": _effective_workers})
                except Exception:
                    pass  # 進度回報失敗不中斷訓練

    _collector = None
    if _effective_workers > 1:
        _worker_context = {
            "cards": getattr(db, "cards", {}) or {},
            "decks": decks, "sims": sims,
            "dirichlet_alpha": dirichlet_alpha,
            "dirichlet_epsilon": dirichlet_epsilon,
            "fpu_reduction": fpu_reduction,
            "temp_moves": temp_moves, "tau_init": tau_init,
            "tau_final": tau_final}
        _collector = ParallelCollector(
            _effective_workers, initializer=init_worker,
            initargs=(_worker_context,))
        # spawn 健康檢查（含 context pickle）先行；失敗
        # 明示警告並整批退回單程序，不浪費正式蒐集。
        if not _collector.probe():
            _fallback_reason = _collector.fallback_reason
            _effective_workers = 1
            _collector.close()
            _collector = None
    try:
        if _collector is None:
            for ep in range(1, episodes + 1):
                if _early_stop_flag[0]:
                    break
                if should_stop is not None and should_stop():
                    _user_stop_flag[0] = True
                    break
                for group in optimizer.param_groups:
                    group["lr"] = lr_for_episode(lr, ep, episodes)
                _ingest_result(_collect_single(
                    ep, *_pair_for_episode(ep),
                    opponent_assignment=_assignment_for_episode(ep)))
        else:
            for _round_eps in plan_episode_rounds(
                    episodes, _effective_workers):
                if _early_stop_flag[0]:
                    break
                if should_stop is not None and should_stop():
                    _user_stop_flag[0] = True
                    break
                _round_start = time.monotonic()
                _snapshot = snapshot_state_dict(model.state_dict())
                _tasks = []
                for ep in _round_eps:
                    i0, i1, opp_idx, opp_name, main_is_first = \
                        _pair_for_episode(ep)
                    _assignment = _assignment_for_episode(ep)
                    _tasks.append({
                        "episode": ep, "i0": i0, "i1": i1,
                        "opp_idx": opp_idx, "opp_name": opp_name,
                        "main_is_first": main_is_first,
                        "seed": ((int(seed) * 1000003 + ep * 97)
                                 % (2 ** 63) if seed is not None
                                 else random.getrandbits(63)),
                        "opponent_source": _assignment["source"],
                        "opponent_label": _assignment["label"],
                        # 歷史局才傳快照（最新局共用 state_dict，
                        # 省 pickle 體積）
                        "opponent_state_dict": (
                            _assignment["state_dict"]
                            if _assignment["source"] == "league"
                            else None),
                        "state_dict": _snapshot})
                if _collector.fallback_reason:
                    print(f"[Brain V2] 單程序蒐集 episodes "
                          f"{_round_eps[0]}-{_round_eps[-1]}/{episodes}"
                          "（平行已降級，見上方警告）…", flush=True)
                else:
                    print(f"[Brain V2] 平行蒐集 episodes "
                          f"{_round_eps[0]}-{_round_eps[-1]}/{episodes}"
                          f"（workers={_effective_workers}，"
                          "本輪共用權重快照）…", flush=True)
                _results = _collector.collect(
                    _tasks, collect_episode_task,
                    fallback_fn=_collect_single_task)
                if _collector.fallback_reason and not _fallback_reason:
                    _fallback_reason = _collector.fallback_reason
                for _result in _results:
                    if _early_stop_flag[0]:
                        break
                    if _collector.mode == "parallel":
                        _problems = validate_episode_result(_result)
                        if _problems:
                            print("[Brain V2] 警告：worker 回傳格式"
                                  f"異常（{_problems[0]}），該局改以"
                                  "單程序重蒐集。", flush=True)
                            _task = next(
                                t for t in _tasks
                                if t["episode"] == _result["episode"])
                            _result = _collect_single_task(_task)
                    _ingest_result(_result)
                _elapsed = time.monotonic() - train_start
                print(f"[Brain V2] 平行輪完成：累計 "
                      f"{_round_eps[-1]}/{episodes} episodes，"
                      f"本輪 {time.monotonic() - _round_start:.0f}s，"
                      f"累計 {format_throughput(_round_eps[-1], _elapsed, _effective_workers)}",
                      flush=True)
    finally:
        if _collector is not None:
            _collector.close()
    # Step28C：完成列加 episodes/sec；Step49A 附 workers/
    # 實際模式（量測值，非保證加速比）。Step114：使用者停止
    # 時以實際完成局數計，不拿要求局數冒充。
    _train_elapsed = time.monotonic() - train_start
    # 線B31：早停同理以實際完成局數計。原早停於 ep<episodes
    # 仍回報完成 episodes 局、episodes/sec 與評估 record
    # episodes 全以要求局數冒充，checkpoint 卻只到早停點。
    _done_episodes = (_episodes_done[0]
                      if (_user_stop_flag[0]
                          or _early_stop_flag[0])
                      else episodes)
    _mode = ("parallel" if _collector is not None
             and _collector.mode == "parallel"
             else "fallback_single" if _fallback_reason
             else "single")
    model._parallel_info = {
        "requested_workers": workers,
        "effective_workers": _effective_workers,
        "cpu_count": _worker_info["cpu_count"],
        "mode": _mode, "fallback_reason": _fallback_reason,
        "episodes": _done_episodes,
        "early_stopped": bool(_early_stop_flag[0]),
        "elapsed_sec": _train_elapsed,
        "episodes_per_sec": (_done_episodes / _train_elapsed
                             if _train_elapsed > 0 else 0.0)}
    print(f"[Brain V2] 訓練"
          f"{'已停止' if _user_stop_flag[0] else '早停完成' if _early_stop_flag[0] else '完成'}："
          f"{_done_episodes} episodes，"
          f"總耗時 {_train_elapsed:.0f}s"
          f"（{format_throughput(_done_episodes, _train_elapsed, _effective_workers)}"
          f"，模式 {_mode}）"
          + (f"，權重以最近一次 checkpoint 為準"
             if _user_stop_flag[0] else
             f"，權重已存至 {weights_path}"), flush=True)
    # Step55：獎勵/防過擬合統計彙總與顯示
    _set_model_mode(model, False)
    model._reward_stats = reward_stats_summary(_reward_stats)
    model._anti_overfit_info = _anti_overfit_info()
    if targeted_stats is not None:
        targeted_stats["reward_summary"] = model._reward_stats
        targeted_stats["anti_overfit"] = model._anti_overfit_info
    _reward_text = format_reward_summary(_reward_stats)
    if _reward_text:
        print(f"[Brain V2] {_reward_text}", flush=True)
    _anti_text = format_anti_overfit_summary(
        model._anti_overfit_info)
    if _anti_text:
        print(f"[Brain V2] {_anti_text}", flush=True)
    if _league_pool is not None:
        _league_summary = _league_pool.summary()
        _league_summary["snapshot_every"] = _league_every
        model._league_info = _league_summary
        if targeted_stats is not None:
            targeted_stats["league"]["snapshots"] = \
                _league_summary["snapshots"]
            targeted_stats["league"]["pool_size"] = \
                _league_summary["pool_size"]
    else:
        model._league_info = None
    model._training_diagnostics = dict(_diag)
    model._sandbox_feedback_info = dict(_sandbox_feedback)
    if targeted_stats is not None:
        targeted_stats["sandbox_feedback"] = dict(
            _sandbox_feedback)
    model._weights_path = weights_path
    model._targeted_stats = targeted_stats
    # Step114：使用者停止時 model 帶旗標，供
    # targeted_training 判定 stopped。
    model._user_stopped = bool(_user_stop_flag[0])
    model._early_stopped = bool(_early_stop_flag[0])
    # Step 18: 結束自動評估；退步時還原舊權重（見 run_train_evaluation）
    # Step114：使用者停止時不跑結束自動評估（已要求停就停到底）。
    if eval_games > 0 and not _user_stop_flag[0]:
        try:
            run_train_evaluation(
                db, decks, model, device, old_state=old_state,
                eval_games=eval_games, seed=seed,
                episodes=start_episode + _done_episodes,
                deck_names=([USER_DECK_NAME] if user_deck else [])
                + [f"meta#{i}" for i in range(
                    len(decks) - (1 if user_deck else 0))],
                user_deck_index=user_deck_index,
                curriculum=curr_summary,
                # Step114 C：把訓練迴圈的 loss_ema 傳入評估
                # record 落檔（無更新時為 None，不編造）。
                loss=_diag["loss_ema"],
                weights_path=weights_path)
        except Exception as e:
            print(f"[Brain V2] 警告：訓練評估失敗（{e}），"
                  "權重與備份不受影響。")
    model._train_ok = bool(_done_episodes > 0
                           and not _user_stop_flag[0])
    model._train_error = (None if model._train_ok else
                          "使用者停止，未完成指定 episodes"
                          if _user_stop_flag[0] else
                          "未完成任何 episode")
    return model


def load_brain_calibration(path: str = None,
                           weights_path: str = None,
                           weights_loaded: bool = True):
    """載入顯示用勝率校準（Step 32）；不可用回 None。

    檔案不存在/損壞/樣本不足（calibration.MIN_SAMPLES）
    或權重綁定不符（重訓更換權重、權重遺失）皆回 None，
    顯示退回未校準標示，不以失效校準假裝已校準。
    """
    # Step33 S7：權重未載入（隨機模型）不套任何校準，
    # 含無綁定的手動校準檔，避免標「校準」誤導。
    if not weights_loaded:
        return None
    try:
        from calibration import (calibration_matches_weights,
                                 load_calibration)
        calib = load_calibration(path)
        if calib is None:
            return None
        if not calibration_matches_weights(calib, weights_path):
            print("[Brain V2] 勝率校準與目前權重不符"
                  "（已重訓或權重遺失），校準失效；"
                  "請重跑 python main.py --mode calibrate。")
            return None
        return calib
    except Exception:
        return None


class TacticalBrainV2:
    """實戰推論核心：8 樹獨立決定化投票 + 抽牌安全截斷（批次評估）"""
    def __init__(self, db: CardDatabase, sims: int = None,
                 target_ms: float = None, weights_path=None):
        self.db = db
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SVAlphaNetV2().to(self.device)
        self.weights_path = weights_path or MODEL_WEIGHTS_PATH
        self.weights_loaded = _load_weights(
            self.model, self.weights_path, self.device)
        self.model.eval()
        # Step 18: sims 自適應。手動 sims 覆寫 > 設定檔 > 預設 20；
        # 分析後依實測耗時微調下一次（目標 Alt+S < target_ms）。
        from ismcts_config import (adapt_sims, clamp_sims,
                                   load_ismcts_config)
        cfg = load_ismcts_config()
        self.sims = clamp_sims(sims) if sims is not None \
            else cfg["sims"]
        self.target_ms = float(target_ms) if target_ms is not None \
            else cfg["target_ms"]
        self._adapt_sims = adapt_sims
        self.last_plan_ms = None
        # Step 32：勝率校準（僅顯示層；搜尋 Q/value 不變）。
        # 載入 data/calibration.json，權重綁定不符視失效；
        # plan_turn_safe 依檔案 mtime 偵測更新（live 執行中
        # 跑完 --mode calibrate 不需重啟即可生效）。
        from calibration import default_calibration_path
        self.calibration_path = default_calibration_path()
        self.calibration = load_brain_calibration(
            self.calibration_path,
            weights_loaded=self.weights_loaded)
        self._calibration_mtime = self._calibration_file_mtime()
        self.last_win_prob_uncalibrated = False
        self.last_win_prob_calibrated = False
        self.last_calibration_n = None
        self.last_calibration_games = None

    def _calibration_file_mtime(self):
        try:
            return os.path.getmtime(self.calibration_path)
        except (OSError, AttributeError, TypeError):
            return None

    def _refresh_calibration(self):
        """calibration.json 有更新時重載（Step 32）。

        以 __new__ 建立、未經 __init__ 的測試替身無
        calibration_path 屬性時不自動載入（維持未校準，
        測試可直接設定 brain.calibration 注入）。
        """
        path = getattr(self, "calibration_path", None)
        if not path:
            return getattr(self, "calibration", None)
        mtime = self._calibration_file_mtime()
        if mtime != getattr(self, "_calibration_mtime", None):
            self._calibration_mtime = mtime
            self.calibration = load_brain_calibration(
                path, weights_loaded=getattr(
                    self, "weights_loaded", True))
        return getattr(self, "calibration", None)

    def plan_win_path(self, live_env, preset: str = "standard",
                      depth_turns: int = None,
                      simulations: int = None,
                      time_budget_ms: float = None,
                      opp_heal_estimate: float = 0.0,
                      policy=None,
                      opp_prior_cards=None) -> dict:
        """線LG255：蒙地卡羅推演預測怎麼贏（Alt+S/沙盒共用）。

        preset shallow/standard/deep 可選深度/次數/時間預算，
        個別參數可覆寫；policy 缺省用模型貪婪（權重已載入）
        否則啟發式。結果存 last_win_plan 並回傳，含候選動作
        勝率排名、關鍵因素、路徑摘要與實際耗時/截斷明示。
        """
        from win_planning import DEPTH_PRESETS, plan_win_path
        cfg = dict(DEPTH_PRESETS.get(preset)
                   or DEPTH_PRESETS["standard"])
        if depth_turns is not None:
            cfg["depth_turns"] = depth_turns
        if simulations is not None:
            cfg["simulations"] = simulations
        if time_budget_ms is not None:
            cfg["time_budget_ms"] = time_budget_ms
        if policy is None and getattr(self, "weights_loaded", False):
            try:
                from shared_model import make_model_greedy_policy
                policy = make_model_greedy_policy(
                    self.db, make_torch_evaluator(
                        self.model, self.device))
            except Exception:
                policy = None
        result = plan_win_path(
            live_env, policy=policy,
            depth_turns=cfg["depth_turns"],
            simulations=cfg["simulations"],
            time_budget_ms=cfg["time_budget_ms"],
            opp_heal_estimate=opp_heal_estimate,
            opp_prior_cards=opp_prior_cards)
        result["preset"] = preset if preset in DEPTH_PRESETS \
            else "standard"
        self.last_win_plan = result
        return result

    def plan_turn_safe(
        self, live_env: SVHeadlessEnv, belief: OpponentBeliefTracker,
        dynamic_hand_boxes: list[tuple] = None, num_trees: int = 8,
        dynamic_board_boxes=None, evaluator=None, sims: int = None,
        rollout_preset: str = None,
        opp_heal_estimate: float = 0.0,
        opp_prior_cards=None,
    ) -> tuple:
        """規劃本回合動作序列；抽牌動作截斷、8 樹投票語意不變。

        葉節點評估改走 run_parallel_determinized_trees 批次推論
        （batch_size=num_trees）；dynamic_board_boxes 串接感知層
        last_board_boxes 使 overlay 框對準實際從者（Step 3）。
        Step 18: sims 自適應（設定檔/手動覆寫/實測微調）；
        每步附解釋標籤與勝率變化（explain.annotate_action）。
        Step 24: 結束回合防呆（choose_planned_action）與
        勝率未校準標記（value 飽和時不顯示 0.0%/100%）。
        Step 32: 有可用 calibration.json 時顯示校準後勝率
        並標示校準樣本數（僅顯示層，決策不變）。
        """
        from ismcts_config import DEFAULT_SIMS, adapt_sims, clamp_sims
        # 線F21：num_trees<=0 原無樹搜尋卻照樣建議 7 步
        # （票數全零取第一合法）；壞值退回預設 8，上限 32。
        if isinstance(num_trees, bool):
            num_trees = 8
        else:
            try:
                _ntf = float(num_trees)
                num_trees = int(_ntf) if math.isfinite(_ntf) else 8
            except (TypeError, ValueError, OverflowError):
                num_trees = 8
            if num_trees < 1:
                num_trees = 8
            num_trees = min(num_trees, 32)
        plan_start = time.perf_counter()
        use_sims = clamp_sims(sims) if sims is not None else clamp_sims(
            getattr(self, "sims", DEFAULT_SIMS))
        sim_env = live_env.clone()
        # 線LM255：被斬機率標示。先驗未給時以 belief 後驗
        # 前5構築加權混合（公開曝光推斷，不讀對手手牌）。
        _opp_prior = opp_prior_cards
        if _opp_prior is None:
            try:
                _posts = belief.get_posteriors() or []
                _cards = getattr(
                    getattr(self, "db", None), "cards", {}) or {}
                _mix = []
                for _arch, _prob in sorted(
                        _posts, key=lambda x: -x[1])[:5]:
                    _deck = [_cards[cid] for cid in
                             (_arch.get("deck_ids") or [])
                             if cid in _cards]
                    if _deck and _prob > 0:
                        _mix.append((_deck, float(_prob)))
                _opp_prior = _mix or None
            except Exception:
                _opp_prior = None
        try:
            from opponent_model import (
                opponent_lethal_probability, opp_lethal_label)
            _lethal_before = opponent_lethal_probability(
                live_env, 0, _opp_prior)
        except Exception:
            _lethal_before = None
        self.last_opp_lethal = _lethal_before
        # 線F2：evaluator 跨規劃步重用（buffers 不每步重建）
        if evaluator is None:
            evaluator = make_torch_evaluator(self.model, self.device)
        self.last_plan_truncated = False
        actions_ui = []
        win_prob = 50.0
        # Step 14: 手牌框隨打出牌左移、場上框依模擬後數量重算，
        # 避免多步建議沿用過期框位（打出第1張後第2步框錯位）。
        hand_boxes = list(dynamic_hand_boxes or [])
        board_boxes = dynamic_board_boxes

        for step_idx in range(1, 8):
            if sim_env.done or sim_env.active != 0:
                break
            # 線F2：live 時間預算——已超 target_ms 且已有
            # 建議時停止後續步搜尋，先回傳部分規劃，
            # 不等 7 步全搜完才顯示（adapt 只救下一次）。
            # 手動 sims（bench）不截斷，量測完整耗時。
            _target_ms = getattr(self, "target_ms", 500.0)
            try:
                _target_ms = float(_target_ms)
            except (TypeError, ValueError, OverflowError):
                _target_ms = 500.0
            if not math.isfinite(_target_ms) or _target_ms <= 0:
                _target_ms = 500.0
            if sims is None and actions_ui and \
                    (time.perf_counter() - plan_start) * 1000.0 > \
                    _target_ms:
                self.last_plan_truncated = True
                break

            # 線LE255 算斬殺優先：有已證明斬殺線直接選
            # 首招、兩回合窗口選推進動作，跳過搜尋（更快
            # 且不被模型票數蓋掉斬殺）。未辨識手牌動作
            # 不強制（辨識不足不臆測斬殺）。
            _forced_act = None
            _forced_reason = None
            try:
                from lethal import (assess_two_turn_action,
                                    lethal_estimate,
                                    maybe_lethal_line,
                                    two_turn_lethal_plan)
                _untrusted_pre = {
                    i * 13 + t
                    for i, c in enumerate(
                        sim_env.hands[sim_env.active])
                    if str(c.get("id")) == "unknown_hand"
                    for t in range(13)}
                _line = maybe_lethal_line(
                    sim_env, side=sim_env.active)
                if _line and _line[0] not in _untrusted_pre:
                    _forced_act = int(_line[0])
                    _forced_reason = (
                        f"斬殺線（{len(_line)} 步致死）")
                else:
                    _est = lethal_estimate(
                        sim_env, side=sim_env.active,
                        fast=True)
                    _upper = (_est["potential"]
                              + sum(max(0, int(f.atk))
                                    for f in sim_env.boards[
                                        sim_env.active][:5]
                                    if f.hp > 0)
                              + sum(max(0, int(
                                  c.get("atk", 0) or 0))
                                  for c in sim_env.hands[
                                      sim_env.active][:9]
                                  if isinstance(c, dict)))
                    _plan = (two_turn_lethal_plan(
                        sim_env, side=sim_env.active)
                        if _upper >= sim_env.hp[
                            1 - sim_env.active]
                        else {"feasible": False})
                    if _plan["feasible"]:
                        _mask_pre = sim_env.get_legal_mask()
                        _best_key = None
                        for _a in range(len(_mask_pre)):
                            if _mask_pre[_a] <= 0 or _a in (
                                    158, 159) or _a in \
                                    _untrusted_pre:
                                continue
                            _assess = assess_two_turn_action(
                                sim_env, _a,
                                side=sim_env.active,
                                plan=_plan)
                            if not _assess["progress"]:
                                continue
                            _key = (_assess["damage_dealt"]
                                    + _assess["setup_gain"],
                                    -_a)
                            if _best_key is None or \
                                    _key > _best_key:
                                _best_key = _key
                                _forced_act = int(_a)
                        if _forced_act is not None:
                            _forced_reason = (
                                "兩回合斬殺規劃（本回合"
                                f"{_plan['damage_this_turn']}"
                                f"+下回合"
                                f"{_plan['damage_next_turn']}"
                                f" >= 敵血{_plan['opp_hp']}"
                                "+預估回復"
                                f"{_plan['heal_estimate']['expected']:.1f}）")
            except Exception:
                _forced_act = None
            if _forced_act is not None:
                votes = np.zeros(ACTION_SIZE, dtype=np.float32)
                votes[_forced_act] = 1.0
                vals = [1.0]
                action_q = {_forced_act: 1.0}
                visit_sum = {_forced_act: 1.0}
                self.last_search_budget = {
                    "lethal_forced": _forced_reason}
            else:
                # Step 17：批次抽池共用一次後驗計算（舊 belief 物件
                # 無此方法時退回逐池抽樣，語意相同）。
                sample_pools = getattr(belief, "sample_hidden_pools", None)
                if callable(sample_pools):
                    hidden_pools = sample_pools(num_trees)
                else:
                    hidden_pools = [belief.sample_hidden_pool()
                                    for _ in range(num_trees)]
                # 線BC255：live（sims 未手動指定）把整段規劃的
                # 剩餘時間預算傳入搜尋，首步亦可逾時降級以部分
                # 結果先顯示；手動 sims（bench 量測）不截斷。
                _budget_info = {}
                _deadline = (plan_start + _target_ms / 1000.0
                             if sims is None else None)
                try:
                    results = run_parallel_determinized_trees(
                        sim_env, self.model, self.db, self.device,
                        hidden_pools, sims=use_sims, evaluator=evaluator,
                        return_stats=True, deadline=_deadline,
                        budget_info=_budget_info)
                except TypeError:
                    # 測試替身/舊簽名不支援 return_stats 時降級
                    results = run_parallel_determinized_trees(
                        sim_env, self.model, self.db, self.device,
                        hidden_pools, sims=use_sims, evaluator=evaluator)
                if _budget_info.get("deadline_hit"):
                    self.last_plan_truncated = True
                self.last_search_budget = _budget_info
                votes = np.zeros(ACTION_SIZE, dtype=np.float32)
                vals = []
                q_sum: dict = {}
                visit_sum: dict = {}
                for result in results or []:
                    # 線F21：單樹 pi/value/Q 非有限原污染票數與
                    # 勝率（NaN 勝率曾顯示 >99%）；逐樹清理。
                    try:
                        pi_t = np.asarray(result[0], dtype=np.float64) \
                            .reshape(-1)
                    except (TypeError, ValueError, IndexError):
                        continue
                    if pi_t.size != ACTION_SIZE:
                        continue
                    votes += np.where(np.isfinite(pi_t) & (pi_t > 0),
                                      pi_t, 0.0).astype(np.float32)
                    try:
                        _v = float(result[1])
                    except (TypeError, ValueError, IndexError,
                            OverflowError):
                        _v = None
                    if _v is not None and math.isfinite(_v):
                        vals.append(max(-1.0, min(1.0, _v)))
                    stats = result[2] if len(result) > 2 else None
                    for act_id, pair in (stats or {}).items():
                        try:
                            visits, q = float(pair[0]), float(pair[1])
                        except (TypeError, ValueError, IndexError,
                                OverflowError):
                            continue
                        if not (math.isfinite(visits)
                                and math.isfinite(q)) or visits <= 0:
                            continue
                        q_sum[act_id] = q_sum.get(act_id, 0.0) + q * visits
                        visit_sum[act_id] = (visit_sum.get(act_id, 0)
                                             + visits)
                action_q = {a: q_sum[a] / visit_sum[a]
                            for a in q_sum if visit_sum[a] > 0}

            from explain import is_value_saturated, value_to_win_prob
            mean_val = float(np.mean(vals)) if vals else 0.0
            # Step 32：校準僅改顯示層勝率，搜尋 Q/value 與
            # 投票/防呆判定完全不變。有可用校準時取各樹
            # 校準機率平均（未校準映射為線性，此式恰退化
            # 為舊 value_to_win_prob(mean_val)）；無校準維持
            # Step 24/25C 飽和未校準標記。
            calib = self._refresh_calibration() \
                if hasattr(self, "_refresh_calibration") else None
            if calib is not None:
                from calibration import apply_calibration
                step_win_prob = round(
                    100.0 * sum(apply_calibration(v, calib)
                                for v in vals) / len(vals), 1) \
                    if vals else 50.0
                uncalibrated = False
                calibrated = True
                calibration_n = int(calib.get("n_samples") or 0) \
                    or None
                calibration_games = int(
                    calib.get("n_games") or 0) or None
            else:
                step_win_prob = value_to_win_prob(mean_val)
                uncalibrated = is_value_saturated(mean_val)
                calibrated = False
                calibration_n = None
                calibration_games = None
            if step_idx == 1:
                win_prob = step_win_prob
                self.last_win_prob_uncalibrated = uncalibrated
                self.last_win_prob_calibrated = calibrated
                self.last_calibration_n = calibration_n
                self.last_calibration_games = calibration_games

            # Step 24: 合法動作內選票 + 結束回合防呆（有合法
            # 出牌時不得只建議結束回合，除非 Q/票數明確證明）
            # Step30: 未辨識手牌假卡不得觸發防呆/被建議打出。
            # Step31 #3：choose_planned_action 已排除 untrusted
            # 選最佳（攻擊/已知手牌不再被假卡蓋成結束回合）；
            # 下方強制 158 僅保留作最後防線，正常路徑不觸發。
            untrusted = {
                i * 13 + t
                for i, c in enumerate(
                    sim_env.hands[sim_env.active])
                if str(c.get("id")) == "unknown_hand"
                for t in range(13)}
            best_act, guard = choose_planned_action(
                votes, sim_env.get_legal_mask(), action_q=action_q,
                action_visits=visit_sum, untrusted_actions=untrusted)
            if best_act in untrusted:
                best_act = 158
                guard = dict(
                    guard,
                    reason="手牌辨識不足，未辨識牌不建議打出，"
                           "請重按 Alt+S")
            elif _forced_reason:
                guard = dict(guard, reason=_forced_reason)
            info = sim_env.describe_action(
                best_act, hand_boxes or None,
                dynamic_board_boxes=board_boxes)
            info["step"] = step_idx
            info["label"] = f"[{step_idx}] {info['label']}"

            triggers_draw = sim_env.will_action_draw(best_act)
            if triggers_draw:
                info["label"] += " (抽牌後重算)"

            # Step 18: 解釋標籤需前後狀態，step 前先 clone 快照
            from explain import annotate_action
            env_before = sim_env.clone()
            prev_win_prob = actions_ui[-1]["win_prob"] \
                if actions_ui else None
            actions_ui.append(info)
            stepped = sim_env.step(best_act)
            annotate_action(info, env_before, best_act, sim_env,
                            step_win_prob, prev_win_prob,
                            uncalibrated=uncalibrated,
                            calibrated=calibrated,
                            calibration_n=calibration_n,
                            calibration_games=calibration_games)
            info["action"] = best_act
            info["guard"] = guard
            if guard.get("reason"):
                info["reason"] += f"；{guard['reason']}"
                if guard.get("overridden"):
                    info["label"] += "（防呆：有合法行動）"
            if not stepped:
                info["label"] += "（非法動作，已停止規劃）"
                break
            if best_act < 117:
                c_idx = best_act // 13
                if 0 <= c_idx < len(hand_boxes):
                    hand_boxes.pop(c_idx)
            board_boxes = {
                "my": board_slot_boxes(len(sim_env.boards[0]), "my"),
                "opp": board_slot_boxes(len(sim_env.boards[1]), "opp"),
            }

            if best_act == 158 or triggers_draw:
                break

        # Step 18: 依實測耗時微調下一次 sims（手動指定 sims
        # 時不微調，尊重覆寫）；bench 以 brain.sims 固定量測。
        # Step 21 S1: 傳入實際規劃步數，短規劃不上調 sims。
        self.last_plan_ms = (time.perf_counter() - plan_start) * 1000.0
        if sims is None and hasattr(self, "sims"):
            self.sims = adapt_sims(
                use_sims, self.last_plan_ms,
                getattr(self, "target_ms", 1000.0),
                planned_steps=len(actions_ui))
        # 線LG255：可選蒙地卡羅推演（rollout_preset 指定才跑，
        # 預設不增加 Alt+S 耗時）；融合勝率與路徑摘要附首步。
        self.last_win_plan = None
        if rollout_preset:
            try:
                plan = self.plan_win_path(
                    live_env, preset=rollout_preset,
                    opp_heal_estimate=opp_heal_estimate,
                    opp_prior_cards=_opp_prior)
                from win_planning import combine_win_probability
                fused = combine_win_probability(
                    model_value=win_prob / 50.0 - 1.0,
                    rollout_win_rate=plan.get("best_win_rate"),
                    heuristic_prob=plan.get("heuristic_prob"),
                    calibration=getattr(self, "calibration", None))
                plan["fused"] = fused
                self.last_win_plan = plan
                if actions_ui:
                    actions_ui[0]["win_plan"] = plan
                    actions_ui[0]["reason"] += (
                        f"；{plan['path_summary']}"
                        f"（推演勝率{plan['best_win_rate']:.0%}，"
                        f"{plan['elapsed_ms']:.0f}ms"
                        f"{'，逾時截斷' if plan['truncated'] else ''}）"
                        if plan.get("best_win_rate") is not None
                        else f"；{plan['path_summary']}")
            except Exception as exc:
                self.last_win_plan = {"error": str(exc)}
        # 線LM255：首步附被斬機率（規劃前 -> 規劃後）
        if actions_ui and _lethal_before is not None:
            try:
                from opponent_model import (
                    opponent_lethal_probability,
                    opp_lethal_label)
                _lethal_after = opponent_lethal_probability(
                    sim_env, 0, _opp_prior)
                self.last_opp_lethal = {
                    "before": _lethal_before,
                    "after": _lethal_after}
                actions_ui[0]["opp_lethal_probability"] = (
                    _lethal_before["probability"])
                actions_ui[0]["opp_lethal_after"] = (
                    _lethal_after["probability"])
                actions_ui[0]["reason"] += (
                    f"；{opp_lethal_label(_lethal_before)}"
                    f"->規劃後{_lethal_after['probability']:.0%}")
            except Exception:
                pass
        return actions_ui, win_prob
