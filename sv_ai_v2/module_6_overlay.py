from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QPen, QColor, QFont
from PyQt6.QtWidgets import QWidget


class TacticalOverlay(QWidget):
    """全透明且滑鼠點擊完全穿透的戰術引導覆蓋層"""
    def __init__(self, width: int = 1920, height: int = 1080):
        super().__init__()
        self.W, self.H = width, height
        self.actions: list[dict] = []
        self.status_text = "SV AI v2.0 待命中 | 按 Alt + S 分析當前回合"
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

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        p.setBrush(QColor(15, 23, 42, 225))
        p.setPen(QPen(QColor("#38bdf8"), 2))
        p.drawRoundedRect(20, 20, 620, 44, 8, 8)
        p.setPen(QColor("#f8fafc"))
        p.setFont(QFont("Microsoft JhengHei", 11, QFont.Weight.Bold))
        p.drawText(36, 47, self.status_text)

        for act in self.actions:
            x1, y1, x2, y2 = act["box"]
            rect = QRect(int(x1 * self.W), int(y1 * self.H), int((x2 - x1) * self.W), int((y2 - y1) * self.H))
            color = QColor(act.get("color", "#00e676"))

            p.setPen(QPen(color, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect, 10, 10)

            p.setBrush(color)
            p.drawRoundedRect(rect.x(), rect.y() - 26, 205, 24, 4, 4)
            p.setPen(QColor("#000000"))
            p.setFont(QFont("Microsoft JhengHei", 9, QFont.Weight.Bold))
            p.drawText(rect.x() + 6, rect.y() - 9, act["label"])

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
