"""Step54：針對性訓練對手同步變強 + league 快照池。

回答 Nai「反方是否同時變強」並補齊機制：

- 原本（Step48/49）針對性訓練本來就是 self-play：主方與
  對手共用同一個模型，逐 episode（平行時逐輪快照）更新，
  雙方 trajectory 都進訓練 buffer。所以反方確實會跟著
  最新權重同步變強，不是固定弱對手。
- 但只跟「現在的自己」打有已知風險：策略循環（打贏上一版
  的打法被下一版克制、來回震盪）與遺忘舊策略（不再遇到
  就退化）。AlphaZero/AlphaStar 的解法是 league：保留
  歷史快照池，對手一部分用最新權重、一部分輪替歷史快照。

本模組為純邏輯（只依賴 numpy，不 import torch/brain）：
LeaguePool 保存 CPU numpy state_dict 快照（初始權重錨點
永遠保留 + 最近若干份），assign(episode) 以低差異序列
（Bresenham）決定該局對手來源，比例精確且與先/後攻配對
平衡（current_ratio=0.5 時每位對手的先/後攻兩局恰一局
最新、一局歷史）。歷史局只訓練主方樣本（凍結對手的 pi
是舊策略，學它等於往回學）；最新局雙方樣本都訓練
（雙方都是目前策略）。取捨與統計由呼叫端明示。
"""
import math

import numpy as np

DEFAULT_LEAGUE_SIZE = 8
DEFAULT_CURRENT_RATIO = 0.5

SOURCE_CURRENT = "current"
SOURCE_LEAGUE = "league"


def clamp_current_ratio(ratio) -> float:
    """最新對手比例夾值 [0, 1]（純函式）；無法解析回預設。"""
    try:
        value = float(ratio)
    except (TypeError, ValueError):
        return DEFAULT_CURRENT_RATIO
    if math.isnan(value):
        return DEFAULT_CURRENT_RATIO
    return max(0.0, min(1.0, value))


def snapshot_interval(episodes, league_size=DEFAULT_LEAGUE_SIZE,
                      snapshot_every=None) -> int:
    """快照間隔（episodes，純函式）。

    明確給定 snapshot_every>0 用之；否則依 episodes/league_size
    推算，使整段訓練約產生 league_size 份快照（200 集/8 =
    每 25 集一份），下限 1。
    """
    try:
        every = int(snapshot_every) if snapshot_every else 0
    except (TypeError, ValueError):
        every = 0
    if every > 0:
        return every
    total = max(1, int(episodes or 1))
    size = max(1, int(league_size or DEFAULT_LEAGUE_SIZE))
    return max(1, math.ceil(total / size))


def is_current_episode(episode, current_ratio=DEFAULT_CURRENT_RATIO) -> bool:
    """該 episode 對手是否用最新權重（純函式，Bresenham 序列）。

    floor(ep*ratio) > floor((ep-1)*ratio) 使長期比例精確等於
    ratio 且均勻分散；ratio=0.5 時偶數局最新、奇數局歷史，
    與 targeted 每位對手先/後攻兩局配對恰好各一。
    """
    ratio = clamp_current_ratio(current_ratio)
    ep = max(1, int(episode))
    return math.floor(ep * ratio) > math.floor((ep - 1) * ratio)


def snapshot_state_dict(state_dict) -> dict:
    """state_dict 轉 CPU numpy 複本（與 parallel_training 同格式）。

    複本避免主模型後續更新污染池中快照；stub/空 dict 安全。
    """
    snapshot = {}
    for key, value in dict(state_dict or {}).items():
        if hasattr(value, "detach"):
            # 線BK255：浮點正規化 float32 再轉 numpy
            # （float16 快照精度已損、bfloat16 .numpy()
            # 直接崩潰、float64 膨脹 pickle）。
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


class LeaguePool:
    """歷史權重快照池：初始錨點 + 最近 (size-1) 份。

    assign(episode) 回傳 {source, label, snapshot_episode,
    state_dict}；source=current 時 state_dict=None（呼叫端
    用目前模型），source=league 時 state_dict 為池中快照
    （唯讀共用，呼叫端載入時自行複製）。池空時一律 current，
    不假裝有歷史對手。
    """

    def __init__(self, league_size=DEFAULT_LEAGUE_SIZE,
                 current_ratio=DEFAULT_CURRENT_RATIO, enabled=True):
        try:
            size = int(league_size)
        except (TypeError, ValueError):
            size = DEFAULT_LEAGUE_SIZE
        self.league_size = max(1, size)
        self.current_ratio = clamp_current_ratio(current_ratio)
        self.enabled = bool(enabled)
        self._entries = []  # [{label, episode, state_dict}]
        self._league_assignments = 0
        self.counts = {SOURCE_CURRENT: 0, SOURCE_LEAGUE: 0}

    def __len__(self):
        return len(self._entries)

    @property
    def labels(self):
        return [e["label"] for e in self._entries]

    def add(self, label, episode, state_dict) -> bool:
        """加入快照；同 label 重複加入回 False 不重複存。

        超過 league_size 時淘汰最舊的非錨點快照（第一份
        初始錨點永遠保留，保證永遠打得到訓練前策略，
        防遺忘的下限）。
        """
        if not self.enabled:
            return False
        label = str(label)
        if any(e["label"] == label for e in self._entries):
            return False
        self._entries.append({
            "label": label, "episode": int(episode or 0),
            "state_dict": snapshot_state_dict(state_dict)})
        while len(self._entries) > self.league_size:
            # index 0 為錨點不淘汰；size=1 時只留錨點
            del self._entries[1 if len(self._entries) > 1 else 0]
        return True

    def assign(self, episode) -> dict:
        """決定該局對手來源並計數（主程序依 episode 順序呼叫）。"""
        ep = max(1, int(episode))
        if (not self.enabled or not self._entries
                or is_current_episode(ep, self.current_ratio)):
            self.counts[SOURCE_CURRENT] += 1
            return {"source": SOURCE_CURRENT, "label": "最新權重",
                    "snapshot_episode": None, "state_dict": None,
                    "episode": ep}
        entry = self._entries[
            self._league_assignments % len(self._entries)]
        self._league_assignments += 1
        self.counts[SOURCE_LEAGUE] += 1
        return {"source": SOURCE_LEAGUE, "label": entry["label"],
                "snapshot_episode": entry["episode"],
                "state_dict": entry["state_dict"], "episode": ep}

    def summary(self) -> dict:
        """可序列化摘要（不含 state_dict 本體）。"""
        return {
            "enabled": self.enabled,
            "league_size": self.league_size,
            "current_ratio": self.current_ratio,
            "pool_size": len(self._entries),
            "snapshots": [
                {"label": e["label"], "episode": e["episode"]}
                for e in self._entries],
            "counts": dict(self.counts),
        }


def empty_league_stats(enabled=True,
                       current_ratio=DEFAULT_CURRENT_RATIO) -> dict:
    """targeted_stats 內 league 統計初始結構。"""
    return {"enabled": bool(enabled),
            "current_ratio": clamp_current_ratio(current_ratio),
            "current_games": 0, "league_games": 0,
            "current_wins": 0, "current_losses": 0,
            "current_draws": 0, "league_wins": 0,
            "league_losses": 0, "league_draws": 0,
            "snapshots": [], "pool_size": 0,
            "samples_trained": 0, "samples_skipped_opponent": 0}


def update_league_stats(stats, result) -> dict:
    """以一局結果更新 league 統計（就地修改；stats 可為 None）。

    result 須含 opponent_source（缺省視為 current，舊結果
    相容）、main_is_first、winner；samples_trained /
    samples_skipped_opponent 若有則累計。
    """
    if not isinstance(stats, dict):
        return stats
    source = (result or {}).get("opponent_source") or SOURCE_CURRENT
    prefix = "league" if source == SOURCE_LEAGUE else "current"
    main_player = 0 if result.get("main_is_first") else 1
    stats[f"{prefix}_games"] = stats.get(f"{prefix}_games", 0) + 1
    key = ("wins" if result.get("winner") == main_player else
           "losses" if result.get("winner") in (0, 1) else "draws")
    stats[f"{prefix}_{key}"] = stats.get(f"{prefix}_{key}", 0) + 1
    stats["samples_trained"] = stats.get("samples_trained", 0) + int(
        result.get("samples_trained") or 0)
    stats["samples_skipped_opponent"] = stats.get(
        "samples_skipped_opponent", 0) + int(
        result.get("samples_skipped_opponent") or 0)
    return stats


def format_league_summary(league) -> str:
    """league 機制顯示文字（純函式）；無資料回空字串不捏造。"""
    if not isinstance(league, dict) or not league:
        return ""
    if not league.get("enabled", True):
        return ("對手機制：雙方共用最新模型 self-play"
                "（反方同步變強；league 快照池已停用）")
    ratio = clamp_current_ratio(
        league.get("current_ratio", DEFAULT_CURRENT_RATIO))
    text = (f"對手機制：反方同步變強（self-play 共用模型，"
            f"{ratio * 100:.0f}% 對局對手用最新權重）"
            f"+ league 歷史快照池（{(1 - ratio) * 100:.0f}% "
            "對局輪替歷史快照，防策略循環/遺忘）")
    current = league.get("current_games")
    historical = league.get("league_games")
    if current is not None and historical is not None:
        text += f"；本輪最新對手 {current} 局、歷史快照 {historical} 局"
    snapshots = league.get("snapshots") or []
    if snapshots:
        labels = "、".join(
            str(s.get("label") if isinstance(s, dict) else s)
            for s in snapshots)
        text += f"；快照池 {len(snapshots)} 份（{labels}）"
    skipped = league.get("samples_skipped_opponent")
    if skipped:
        text += (f"；歷史局凍結對手樣本 {skipped} 步不進訓練"
                 "（避免學回舊策略），主方樣本照常訓練")
    return text
