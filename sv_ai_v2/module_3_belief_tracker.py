import os
import re
import json
import time
import threading
from collections import Counter
import httpx
import numpy as np
from PyQt6.QtWidgets import QApplication
from config import DECKS_DIR, META_ARCHETYPES_PATH
from module_1_database import CardDatabase


class PlayerDeckManager:
    """管理我方 40 張確定性牌庫：支援剪貼簿自動匯入、開局自動切換與已抽扣除"""
    def __init__(self, card_db: CardDatabase):
        self.db = card_db
        self.saved_decks: dict[str, list[str]] = {}
        self.active_deck_name: str = ""
        self.active_deck_ids: list[str] = []
        self._last_clip: str = ""
        self.load_all_saved_decks()

    def load_all_saved_decks(self):
        self.saved_decks.clear()
        for fname in os.listdir(DECKS_DIR):
            if fname.endswith(".json"):
                with open(os.path.join(DECKS_DIR, fname), "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.saved_decks[data.get("name", fname[:-5])] = data.get("deck_ids", [])
        if self.saved_decks and not self.active_deck_name:
            self.set_active_deck(next(iter(self.saved_decks)))

    def save_deck(self, name: str, card_ids: list[str]):
        safe_name = re.sub(r'[\\/*?:"<>|]', "_", name).strip() or "custom_deck"
        with open(os.path.join(DECKS_DIR, f"{safe_name}.json"), "w", encoding="utf-8") as f:
            json.dump({"name": safe_name, "deck_ids": card_ids[:40]}, f, ensure_ascii=False, indent=2)
        self.saved_decks[safe_name] = card_ids[:40]
        self.set_active_deck(safe_name)

    def set_active_deck(self, name: str):
        if name in self.saved_decks:
            self.active_deck_name = name
            self.active_deck_ids = list(self.saved_decks[name])

    def import_from_text(self, text: str) -> bool:
        url_match = re.search(r"https?://shadowverse-wb\.com/[^\s]+/deck/[^\s]+", text.strip())
        if url_match:
            try:
                resp = httpx.get(url_match.group(0), timeout=10.0, follow_redirects=True)
                found_ids = re.findall(r'"card_id"\s*:\s*"?(\d{6,10})"?', resp.text)
                if len(found_ids) >= 30:
                    self.save_deck(f"web_deck_{int(time.time()) % 10000}", found_ids[:40])
                    return True
            except Exception:
                pass
        raw_ids = [cid for cid in re.findall(r"\b\d{4,10}\b", text) if cid in self.db.cards]
        if len(raw_ids) == 40:
            self.save_deck(f"imported_{int(time.time()) % 10000}", raw_ids)
            return True
        return False

    def start_clipboard_watcher(self):
        def _watch():
            while True:
                cb = QApplication.clipboard()
                if cb:
                    cur = cb.text()
                    if cur and cur != self._last_clip:
                        self._last_clip = cur
                        if "shadowverse-wb.com" in cur and "deck" in cur:
                            self.import_from_text(cur)
                time.sleep(1.0)
        threading.Thread(target=_watch, daemon=True).start()

    def auto_match_by_hand(self, visible_card_ids: list[str]) -> list[dict]:
        obs = Counter(cid for cid in visible_card_ids if cid in self.db.cards)
        if obs and self.saved_decks:
            best_name, best_score = "", -1
            for name, deck_ids in self.saved_decks.items():
                deck_cnt = Counter(deck_ids)
                score = sum(min(qty, deck_cnt[cid]) for cid, qty in obs.items())
                if score > best_score:
                    best_score, best_name = score, name
            if best_score > 0 and best_name != self.active_deck_name:
                self.set_active_deck(best_name)
        return [self.db.cards[cid] for cid in self.active_deck_ids if cid in self.db.cards]

    def get_remaining_self_deck(self, hand_ids: list[str], seen_ids: list[str]) -> list[dict]:
        full_deck = self.auto_match_by_hand(hand_ids)
        if not full_deck:
            pool = list(self.db.cards.values())
            return (pool * 5)[:30]
        used = Counter(hand_ids + seen_ids)
        remaining = []
        for card in full_deck:
            cid = card["id"]
            if used[cid] > 0:
                used[cid] -= 1
            else:
                remaining.append(card)
        return remaining


class OpponentBeliefTracker:
    """對手有界隱藏資源帳本與貝葉斯主流構築推斷器"""
    def __init__(self, card_db: CardDatabase):
        self.db = card_db
        self.all_archetypes: dict[str, list[dict]] = {}
        self.active_class_id: str = "2"
        self.exposed_cards = Counter()
        self.known_hand_tokens: list[str] = []
        # Step 2: 上一 tick 對手場上卡計數，供曝光去重差分（見
        # observe_opponent_board 語意說明）。
        self._prev_board_counter: Counter = Counter()
        if os.path.exists(META_ARCHETYPES_PATH):
            with open(META_ARCHETYPES_PATH, "r", encoding="utf-8") as f:
                self.all_archetypes = json.load(f)

    def reset_for_new_match(self, opp_class_id: str = "2"):
        # Step 1: 接受 "unknown"（職業未辨識）並保留，不臆測、不 KeyError；
        # get_posteriors 對未知職業回空清單、sample_hidden_pool 走 fallback。
        if opp_class_id == "unknown" or opp_class_id in self.all_archetypes:
            self.active_class_id = opp_class_id
        else:
            self.active_class_id = "2"
        self.exposed_cards.clear()
        self.known_hand_tokens.clear()
        # getattr 防禦:以 __new__ 建構的舊測試物件可能缺此欄位
        prev = getattr(self, "_prev_board_counter", None)
        if prev is None:
            self._prev_board_counter = Counter()
        else:
            prev.clear()

    def record_opponent_card(self, cid: str):
        """直接記錄一張新曝光的對手卡（法術/護符等非場上持續存在者用）。

        場上從者請改用 observe_opponent_board 做差分去重，勿每 tick
        重複呼叫本方法，否則同一張從者會被灌水至上限 3。
        """
        if cid and cid in self.db.cards and self.exposed_cards[cid] < 3:
            self.exposed_cards[cid] += 1
            if cid in self.known_hand_tokens:
                self.known_hand_tokens.remove(cid)

    def observe_opponent_board(self, board_ids) -> list[str]:
        """以場上計數差分記錄新出現的對手從者，回傳本次新記錄的 id 清單。

        語意（Step 2 去重）：
        - 同一張從者持續在場：後續 tick 差分為 0，不重複記錄。
        - 同名第二張進場：計數 +1，記錄一次。
        - 離場後再進場（中間至少一 tick 觀測到不在場）：視為新的
          曝光再記錄一次。回手再打出、或辨識閃爍（單 tick 漏辨識）
          都會被視為再進場而可能多記；exposed 上限 3 為最終防線。
        - board_ids 為空清單代表觀測到空場，會重置差分基準；
          呼叫端若「未觀測」應不要呼叫本方法（與空場語意不同）。
        """
        current = Counter(
            str(cid) for cid in (board_ids or [])
            if cid and str(cid) in self.db.cards
        )
        prev = getattr(self, "_prev_board_counter", None) or Counter()
        newly = []
        for cid, qty in current.items():
            delta = qty - prev.get(cid, 0)
            for _ in range(max(0, delta)):
                before = self.exposed_cards[cid]
                self.record_opponent_card(cid)
                if self.exposed_cards[cid] > before:
                    newly.append(cid)
        self._prev_board_counter = current
        return newly

    def get_posteriors(self) -> list[tuple[dict, float]]:
        candidates = self.all_archetypes.get(self.active_class_id, [])
        if not candidates:
            return []
        weights = []
        for arch in candidates:
            deck_cnt = Counter(arch["deck_ids"])
            lik = 1.0
            for cid, obs_qty in self.exposed_cards.items():
                in_deck = deck_cnt.get(cid, 0)
                lik *= ((in_deck / 40.0) ** obs_qty) if in_deck >= obs_qty else (0.015 ** (obs_qty - in_deck))
            weights.append(arch.get("prior", 1.0) * lik)
        total = sum(weights) or 1.0
        return [(arch, w / total) for arch, w in zip(candidates, weights)]

    def get_top_prediction_label(self) -> str:
        posts = self.get_posteriors()
        if not posts:
            return "未知構築"
        top_arch, prob = max(posts, key=lambda x: x[1])
        return f"{top_arch['name']} ({round(prob * 100, 1)}%)"

    def sample_hidden_pool(self) -> list[dict]:
        posts = self.get_posteriors()
        fallback = list(self.db.cards.values()) * 4
        if not posts:
            return fallback
        archs, probs = zip(*posts)
        chosen = np.random.choice(archs, p=probs)
        rem_cnt = Counter(chosen["deck_ids"])
        for cid, qty in self.exposed_cards.items():
            if rem_cnt[cid] > 0:
                rem_cnt[cid] = max(0, rem_cnt[cid] - qty)

        pool = [self.db.cards[tid] for tid in self.known_hand_tokens if tid in self.db.cards]
        for cid, qty in rem_cnt.items():
            if cid in self.db.cards:
                pool.extend([self.db.cards[cid]] * qty)
        return pool if pool else fallback
