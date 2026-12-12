from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QPen, QColor, QFont
from PyQt6.QtWidgets import QWidget

# Step 2 記牌器側邊欄版面（像素，以 1920x1080 為基準、依視窗比例縮放）。
# 面板置於左側、狀態列下方：避開右側結束回合按鈕（x 0.845~0.955）
# 與底部手牌區（y 0.810 起）；高度上限 0.72H，列數由 tracker_panel 截斷。
# TODO: 座標/字體待實機截圖驗證後微調。
PANEL_X_RATIO = 0.008
PANEL_Y_RATIO = 0.075
PANEL_W_RATIO = 0.215  # Step 20: 加寬減少卡名截斷
PANEL_MAX_H_RATIO = 0.72
PANEL_LINE_H = 20
PANEL_PADDING = 10


def _truncate_name(name: str, max_chars: int = 13) -> str:
    name = str(name)
    return name if len(name) <= max_chars else name[:max_chars - 1] + "…"


def tracker_panel_lines(panel: dict | None) -> list[tuple[str, str]]:
    """把 tracker_panel 資料轉為 (文字, 樣式) 列清單（純函式，可測試）。

    樣式: title / header / row / muted。panel 為 None/空時回傳提示列。
    """
    lines: list[tuple[str, str]] = [("記牌器 (Alt+H 收合)", "title")]
    if not panel:
        lines.append(("尚無資料", "muted"))
        return lines
    if panel.get("waiting"):
        # Step 20: 非對局畫面不殘留上一局記牌/推斷
        lines.append(("等待對局", "header"))
        lines.append(("進入對局後自動開始", "muted"))
        return lines

    self_sec = panel.get("self") or {}
    total = self_sec.get("total_remaining", 0)
    if self_sec.get("estimated"):
        # Step 7: 未匯入牌組時剩餘為組牌池推估，必須明確標示
        lines.append((f"我方牌庫剩餘 {total} 張（推估）", "header"))
        lines.append(("未匯入牌組（顯示為推估）", "muted"))
    else:
        lines.append((f"我方牌庫剩餘 {total} 張", "header"))
        if self_sec.get("hand_observed") is False:
            lines.append(("手牌尚未辨識，剩餘未扣手牌", "muted"))
    rows = self_sec.get("rows") or []
    if not rows:
        lines.append(("（無剩餘卡片資料）", "muted"))
    for row in rows:
        prob = row.get("next_draw_prob", 0.0) * 100
        lines.append((
            f"{row.get('cost', 0):>2}費 {_truncate_name(row.get('name', '?'))}"
            f" ×{row.get('count', 0)}  {prob:4.1f}%",
            "row",
        ))
    if self_sec.get("truncated_kinds"):
        lines.append((
            f"…另有 {self_sec['truncated_kinds']} 種"
            f"（{self_sec.get('truncated_cards', 0)} 張）未列出",
            "muted",
        ))

    opp = panel.get("opponent") or {}
    lines.append(("對手構築推斷", "header"))
    confidence = opp.get("confidence")
    if confidence is None:
        lines.append((str(opp.get("archetype_name") or "未知構築"), "row"))
    else:
        # Step 20: 無曝光證據時信心僅為 prior，明確標示；
        # 顯示上限 99.9%，避免絕對化 100%。
        shown = min(confidence, 0.999) * 100
        suffix = "" if opp.get("has_evidence", True) else "（prior，未曝光）"
        lines.append((
            f"{_truncate_name(opp.get('archetype_name', '未知構築'), 16)}"
            f"  {shown:.1f}%{suffix}",
            "row",
        ))
    opp_rows = opp.get("rows") or []
    if opp_rows:
        lines.append((
            f"關鍵牌剩餘（未交出共 {opp.get('total_remaining', 0)} 張）",
            "muted",
        ))
        for row in opp_rows:
            lines.append((
                f"{row.get('cost', 0):>2}費 "
                f"{_truncate_name(row.get('name', '?'))}"
                f" ×{row.get('remaining', 0)}"
                f"（已交{row.get('exposed', 0)}）",
                "row",
            ))
        if opp.get("truncated_kinds"):
            lines.append((
                f"…另有 {opp['truncated_kinds']} 種未列出", "muted"))
    elif confidence is not None:
        lines.append(("（關鍵牌已全數交出或無資料）", "muted"))
    return lines


def mulligan_panel_lines(advice: dict | None) -> list[tuple[str, str]]:
    """把換牌建議轉為 (文字, 樣式) 列（Step 17 純函式）。

    advice 為 None（階段未確認/條件不足）回空清單，overlay
    不繪製、不臆測。樣式: title / keep / replace / muted。
    """
    if not advice:
        return []
    lines = [(advice.get("summary", "換牌建議"), "title")]
    for card in advice.get("cards") or []:
        mark = "保留" if card.get("keep") else "換掉"
        style = "keep" if card.get("keep") else "replace"
        lines.append((
            f"[{mark}] {card.get('cost', 0)}費 "
            f"{_truncate_name(card.get('name', '?'), 12)}"
            f" — {card.get('reason', '')}",
            style,
        ))
    lines.append(("規則式建議，依使用中牌組費用曲線", "muted"))
    return lines


def action_label_lines(act: dict) -> list:
    """建議框文字列（Step 18 純函式）：標籤 + 簡潔理由。

    reason 由 explain.annotate_action 產生（標籤·勝率變化）；
    無 reason 的舊資料只回標籤列，向後相容。
    """
    lines = [str(act.get("label", ""))]
    reason = act.get("reason")
    if reason:
        lines.append(str(reason))
    return lines


class TacticalOverlay(QWidget):
    """全透明且滑鼠點擊完全穿透的戰術引導覆蓋層（含 Step 2 記牌器側邊欄）"""
    def __init__(self, width: int = 1920, height: int = 1080):
        super().__init__()
        self.W, self.H = width, height
        self.actions: list[dict] = []
        self.status_text = "SV AI v2.0 待命中 | 按 Alt + S 分析當前回合"
        # Step 2: 記牌器面板資料（tracker_panel 組裝的 plain dict）與收合狀態
        self.tracker_panel: dict | None = None
        self.tracker_visible = True
        # Step 17: 換牌建議（None=不顯示，階段未確認時不臆測）
        self.mulligan_advice: dict | None = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(0, 0, self.W, self.H)

    def update_hud(self, actions: list[dict], status_text: str):
        self.actions = actions
        self.status_text = status_text
        self.update()

    def update_status_bar(self, status_text: str):
        self.status_text = status_text
        self.update()

    # --- Step 2 記牌器（僅由 Qt 主執行緒經 UIBridge signal 呼叫）---
    def update_tracker(self, panel: dict):
        self.tracker_panel = panel
        self.update()

    def toggle_tracker(self):
        self.tracker_visible = not self.tracker_visible
        self.update()

    def set_tracker_visible(self, visible: bool):
        self.tracker_visible = bool(visible)
        self.update()

    # --- Step 17 換牌建議（僅由 Qt 主執行緒經 signal 呼叫）---
    def update_mulligan(self, advice: dict | None):
        self.mulligan_advice = advice or None
        self.update()

    def _paint_mulligan_panel(self, p: QPainter):
        lines = mulligan_panel_lines(self.mulligan_advice)
        if not lines:
            return
        # 置於畫面上方中央、狀態列下方，避開左側記牌器與右側按鈕
        w = int(self.W * 0.34)
        x = int(self.W * 0.33)
        y = int(self.H * 0.075)
        h = PANEL_PADDING * 2 + PANEL_LINE_H * len(lines)
        p.setBrush(QColor(15, 23, 42, 215))
        p.setPen(QPen(QColor("#ffab00"), 1))
        p.drawRoundedRect(x, y, w, h, 8, 8)
        styles = {
            "title": (QColor("#ffab00"), 11, QFont.Weight.Bold),
            "keep": (QColor("#00e676"), 10, QFont.Weight.Normal),
            "replace": (QColor("#ff8a80"), 10, QFont.Weight.Normal),
            "muted": (QColor("#94a3b8"), 9, QFont.Weight.Normal),
        }
        text_y = y + PANEL_PADDING + 14
        for text, style in lines:
            color, size, weight = styles.get(style, styles["keep"])
            p.setPen(color)
            p.setFont(QFont("Microsoft JhengHei", size, weight))
            p.drawText(x + PANEL_PADDING, text_y, text)
            text_y += PANEL_LINE_H

    def _paint_tracker_panel(self, p: QPainter):
        if not self.tracker_visible:
            return
        lines = tracker_panel_lines(self.tracker_panel)
        x = int(self.W * PANEL_X_RATIO)
        y = int(self.H * PANEL_Y_RATIO)
        w = int(self.W * PANEL_W_RATIO)
        max_h = int(self.H * PANEL_MAX_H_RATIO)
        h = min(max_h, PANEL_PADDING * 2 + PANEL_LINE_H * len(lines))

        p.setBrush(QColor(15, 23, 42, 200))
        p.setPen(QPen(QColor("#38bdf8"), 1))
        p.drawRoundedRect(x, y, w, h, 8, 8)

        styles = {
            "title": (QColor("#38bdf8"), 11, QFont.Weight.Bold),
            "header": (QColor("#f8fafc"), 10, QFont.Weight.Bold),
            "row": (QColor("#e2e8f0"), 10, QFont.Weight.Normal),
            "muted": (QColor("#94a3b8"), 9, QFont.Weight.Normal),
        }
        text_y = y + PANEL_PADDING + 14
        for text, style in lines:
            if text_y > y + h - 4:
                break
            color, size, weight = styles.get(style, styles["row"])
            p.setPen(color)
            p.setFont(QFont("Microsoft JhengHei", size, weight))
            p.drawText(x + PANEL_PADDING, text_y, text)
            text_y += PANEL_LINE_H

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        p.setBrush(QColor(15, 23, 42, 225))
        p.setPen(QPen(QColor("#38bdf8"), 2))
        p.drawRoundedRect(20, 20, 620, 44, 8, 8)
        p.setPen(QColor("#f8fafc"))
        p.setFont(QFont("Microsoft JhengHei", 11, QFont.Weight.Bold))
        p.drawText(36, 47, self.status_text)

        self._paint_tracker_panel(p)
        self._paint_mulligan_panel(p)

        for act in self.actions:
            x1, y1, x2, y2 = act["box"]
            rect = QRect(int(x1 * self.W), int(y1 * self.H), int((x2 - x1) * self.W), int((y2 - y1) * self.H))
            color = QColor(act.get("color", "#00e676"))

            p.setPen(QPen(color, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect, 10, 10)

            # Step 18: 標籤 + 理由兩列（無理由時單列，版面同舊）
            lines = action_label_lines(act)
            label_w = max(205, max(len(s) for s in lines) * 13 + 16)
            label_h = 24 if len(lines) == 1 else 42
            p.setBrush(color)
            p.drawRoundedRect(rect.x(), rect.y() - label_h - 2,
                              label_w, label_h, 4, 4)
            p.setPen(QColor("#000000"))
            p.setFont(QFont("Microsoft JhengHei", 9, QFont.Weight.Bold))
            p.drawText(rect.x() + 6, rect.y() - label_h + 15, lines[0])
            if len(lines) > 1:
                p.setFont(QFont("Microsoft JhengHei", 8,
                                QFont.Weight.Normal))
                p.drawText(rect.x() + 6, rect.y() - 7, lines[1])

            if "target_box" in act:
                tx1, ty1, tx2, ty2 = act["target_box"]
                sx, sy = int((x1 + x2) * 0.5 * self.W), int((y1 + y2) * 0.5 * self.H)
                ex, ey = int((tx1 + tx2) * 0.5 * self.W), int((ty1 + ty2) * 0.5 * self.H)
                p.setPen(QPen(color, 4, Qt.PenStyle.DashLine))
                p.drawLine(sx, sy, ex, ey)

                mx, my = (sx + ex) // 2, (sy + ey) // 2
                p.setBrush(color)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(mx - 14, my - 14, 28, 28)
                p.setPen(QColor("#000000"))
                p.drawText(mx - 5, my + 5, str(act.get("step", 1)))
