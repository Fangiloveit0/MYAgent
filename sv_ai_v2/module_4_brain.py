import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ACTION_SIZE, ITEM_DIM, GLOBAL_DIM, MODEL_WEIGHTS_PATH
from module_1_database import CardDatabase
from module_2_simulator import SVHeadlessEnv
from module_3_belief_tracker import OpponentBeliefTracker


class SetEncoder(nn.Module):
    """DeepSets 置換不變集合編碼器：消除手牌與場上從者排列順序干擾"""
    def __init__(self, item_dim: int = ITEM_DIM, hidden_dim: int = 64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(item_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        h = self.phi(x) * mask
        mean_pool = h.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        max_pool = h.masked_fill(mask == 0, -1e9).max(dim=1)[0]
        max_pool = torch.where(mask.sum(dim=1) > 0, max_pool, torch.zeros_like(max_pool))
        return self.rho(torch.cat([mean_pool, max_pool], dim=-1))


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim)
        )

    def forward(self, x):
        return F.gelu(x + self.block(x))


class SVAlphaNetV2(nn.Module):
    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.hand_enc = SetEncoder(ITEM_DIM, 64)
        self.my_board_enc = SetEncoder(ITEM_DIM, 64)
        self.opp_board_enc = SetEncoder(ITEM_DIM, 64)
        in_dim = GLOBAL_DIM + 64 * 3
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.res = nn.Sequential(ResBlock(hidden_dim), ResBlock(hidden_dim), ResBlock(hidden_dim))
        self.policy_head = nn.Linear(hidden_dim, ACTION_SIZE)
        self.value_head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.GELU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, g_vec, hand_mat, my_b_mat, opp_b_mat):
        h_hand = self.hand_enc(hand_mat)
        h_my_b = self.my_board_enc(my_b_mat)
        h_opp_b = self.opp_board_enc(opp_b_mat)
        x = torch.cat([g_vec, h_hand, h_my_b, h_opp_b], dim=-1)
        feat = self.res(self.stem(x))
        return self.policy_head(feat), self.value_head(feat).squeeze(-1)


class MCTSNode:
    __slots__ = ("prior", "visits", "value_sum", "children")

    def __init__(self, prior: float = 1.0):
        self.prior, self.visits, self.value_sum, self.children = prior, 0, 0.0, {}

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def run_single_determinized_tree(
    root_env: SVHeadlessEnv, model: SVAlphaNetV2, db: CardDatabase,
    device: torch.device, hidden_pool: list[dict], sims: int = 30
) -> tuple[np.ndarray, float]:
    """在固定一組貝葉斯抽樣對手手牌的平行宇宙中執行 MCTS"""
    base_sim = root_env.clone()
    opp = 1 - base_sim.active
    pool = list(hidden_pool)
    random.shuffle(pool)
    h_len = len(base_sim.hands[opp])
    base_sim.hands[opp] = pool[:h_len]
    base_sim.decks[opp] = pool[h_len:]

    root = MCTSNode(1.0)
    root_val = 0.0

    for s_idx in range(sims):
        sim = base_sim.clone()
        node = root
        path = [(node, sim.active)]

        while node.children and not sim.done:
            sqrt_n = math.sqrt(node.visits + 1)
            act, child = max(
                node.children.items(),
                key=lambda kv: kv[1].q + 1.4 * kv[1].prior * sqrt_n / (1 + kv[1].visits)
            )
            sim.step(act)
            node = child
            path.append((node, sim.active))

        if not sim.done:
            mask = sim.get_legal_mask()
            g, hm, mb, ob = sim.encode_structured_state(db)
            with torch.no_grad():
                logits, val = model(
                    torch.from_numpy(g).unsqueeze(0).to(device),
                    torch.from_numpy(hm).unsqueeze(0).to(device),
                    torch.from_numpy(mb).unsqueeze(0).to(device),
                    torch.from_numpy(ob).unsqueeze(0).to(device),
                )
            probs = torch.softmax(logits.squeeze(0), dim=-1).cpu().numpy() * mask
            probs /= (probs.sum() + 1e-8)
            for a in np.where(mask > 0)[0]:
                node.children[int(a)] = MCTSNode(float(probs[a]))
            leaf_val = float(val.item())
            leaf_player = sim.active
            if s_idx == 0:
                root_val = leaf_val
        else:
            leaf_player = sim.active
            leaf_val = 1.0 if sim.winner == leaf_player else -1.0

        for n, player in reversed(path):
            n.visits += 1
            n.value_sum += leaf_val if player == leaf_player else -leaf_val

    pi = np.zeros(ACTION_SIZE, dtype=np.float32)
    for a, c in root.children.items():
        pi[a] = c.visits
    return pi / (pi.sum() + 1e-8), root_val


def train_offline_v2(db: CardDatabase, episodes: int = 400):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SVAlphaNetV2().to(device)
    if os.path.exists(MODEL_WEIGHTS_PATH):
        model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    pool = list(db.cards.values())
    decks = []
    for _ in range(10):
        d = []
        while len(d) < 40:
            c = random.choice(pool)
            d.extend([c] * min(3, 40 - len(d)))
        decks.append(d)

    buffer = []
    print(f"[Brain V2] 開始 DeepSets 置換不變網路自我對弈訓練 (裝置: {device}, GLOBAL_DIM: {GLOBAL_DIM})")
    for ep in range(1, episodes + 1):
        d0, d1 = random.sample(decks, 2)
        env = SVHeadlessEnv(d0, d1)
        traj = []
        while not env.done:
            hidden_pool = env.hands[1 - env.active] + env.decks[1 - env.active]
            pi, _ = run_single_determinized_tree(env, model, db, device, hidden_pool, sims=32)
            traj.append((env.encode_structured_state(db), pi, env.active))
            env.step(int(np.random.choice(ACTION_SIZE, p=pi)))

        for state_tuple, pi, player in traj:
            z = 1.0 if env.winner == player else -1.0
            buffer.append((state_tuple, pi, z))
        buffer = buffer[-25000:]

        if len(buffer) >= 128:
            batch = random.sample(buffer, 128)
            g_b = torch.tensor(np.array([x[0][0] for x in batch]), device=device)
            hm_b = torch.tensor(np.array([x[0][1] for x in batch]), device=device)
            mb_b = torch.tensor(np.array([x[0][2] for x in batch]), device=device)
            ob_b = torch.tensor(np.array([x[0][3] for x in batch]), device=device)
            pi_b = torch.tensor(np.array([x[1] for x in batch]), device=device)
            z_b = torch.tensor(np.array([x[2] for x in batch], dtype=np.float32), device=device)

            logits, v_pred = model(g_b, hm_b, mb_b, ob_b)
            loss = -(pi_b * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean() + F.mse_loss(v_pred, z_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if ep % 50 == 0:
            torch.save(model.state_dict(), MODEL_WEIGHTS_PATH)
            print(f"[Brain V2] 訓練進度 {ep}/{episodes} | 樣本池: {len(buffer)}")


class TacticalBrainV2:
    """實戰推論核心：8 樹獨立決定化投票 + 抽牌安全截斷"""
    def __init__(self, db: CardDatabase):
        self.db = db
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SVAlphaNetV2().to(self.device)
        if os.path.exists(MODEL_WEIGHTS_PATH):
            self.model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=self.device))
        self.model.eval()

    def plan_turn_safe(
        self, live_env: SVHeadlessEnv, belief: OpponentBeliefTracker,
        dynamic_hand_boxes: list[tuple] = None, num_trees: int = 8
    ) -> tuple[list[dict], float]:
        sim_env = live_env.clone()
        actions_ui = []
        win_prob = 50.0

        for step_idx in range(1, 8):
            if sim_env.done or sim_env.active != 0:
                break

            votes = np.zeros(ACTION_SIZE, dtype=np.float32)
            vals = []
            for _ in range(num_trees):
                hidden_pool = belief.sample_hidden_pool()
                pi_t, v_t = run_single_determinized_tree(sim_env, self.model, self.db, self.device, hidden_pool, sims=20)
                votes += pi_t
                vals.append(v_t)

            if step_idx == 1:
                win_prob = round((float(np.mean(vals)) + 1.0) * 50.0, 1)

            best_act = int(np.argmax(votes))
            info = sim_env.describe_action(best_act, dynamic_hand_boxes)
            info["step"] = step_idx
            info["label"] = f"[{step_idx}] {info['label']}"

            triggers_draw = sim_env.will_action_draw(best_act)
            if triggers_draw:
                info["label"] += " (抽牌後重算)"

            actions_ui.append(info)
            sim_env.step(best_act)

            if best_act == 158 or triggers_draw:
                break

        return actions_ui, win_prob
