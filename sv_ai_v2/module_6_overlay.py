import re

from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QPen, QColor, QFont
from PyQt6.QtWidgets import QWidget

from config import load_overlay_config, normalize_overlay_config

# Step 2 記牌器側邊欄版面（像素，以 1920x1080 為基準、依視窗比例縮放）。
# 面板置於左側、狀態列下方：避開右側結束回合按鈕（x 0.845~0.955）
# 與底部手牌區（y 0.764 起，hand_slot_boxes 框頂 825/1080）。
# Step 21: 寬度/透明度/字體改由 overlay 設定（config.load_overlay_config，
# data/overlay_config.json）控制；PANEL_W_RATIO 僅保留為舊預設參考值，
# 實際寬度以設定 panel_width_ratio（預設 0.20）為準。面板高度上限
# 由 0.72H 降為 0.66H，使面板底緣（0.075+0.66=0.735H）不侵入手牌區。
PANEL_X_RATIO = 0.008
PANEL_Y_RATIO = 0.075
PANEL_W_RATIO = 0.20
PANEL_MAX_H_RATIO = 0.66
PANEL_LINE_H = 20
PANEL_PADDING = 10

# Step 21 建議框避讓保護區（正規化座標）：
# - 手牌區：y >= 0.76（手牌框頂 825/1080≈0.764，略提前）
# - 場上中央：x 0.32~0.68、y 0.20~0.76（雙方場上中央格 +
#   主戰者/EP/SEP 條帶）；建議標籤盡量不落入，改上移/靠側。
HAND_ZONE_TOP_RATIO = 0.76
BOARD_CENTER_ZONE = (0.32, 0.20, 0.68, 0.76)


def _truncate_name(name: str, max_chars: int = 13) -> str:
    name = str(name)
    max_chars = max(2, int(max_chars))
    return name if len(name) <= max_chars else name[:max_chars - 1] + "…"


def panel_max_name_chars(panel_width_px: float, font_size: float) -> int:
    """依面板寬度與字體換算卡名可顯示字數（Step 21 純函式）。

    列格式約「 3費 <卡名> ×3  12.3%」：非卡名部分約佔
    8 個全形字寬 + 左右 padding；全形字寬以 font_size*1.4px
    估（10pt≈14px）。結果夾在 8~20 字：面板加寬/字體縮小
    時截斷減少，反之自動縮短避免溢出面板。
    """
    try:
        width = float(panel_width_px)
        size = float(font_size)
    except (TypeError, ValueError):
        return 13
    if width <= 0 or size <= 0:
        return 13
    char_w = size * 1.4
    chars = int((width - PANEL_PADDING * 2) / char_w) - 8
    return max(8, min(20, chars))


def tracker_panel_lines(panel: dict | None,
                        max_name_chars: int = 13) -> list[tuple[str, str]]:
    """把 tracker_panel 資料轉為 (文字, 樣式) 列清單（純函式，可測試）。

    樣式: title / header / row / muted。panel 為 None/空時回傳提示列。
    max_name_chars 為卡名截斷字數（Step 21 由面板寬度/字體換算）。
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
        if self_sec.get("unknown_deduction"):
            lines.append((f"含{self_sec['unknown_deduction']}張未辨識/牌組外已扣總數", "muted"))
        else:
            lines.append(("未匯入牌組（顯示為推估）", "muted"))
    else:
        lines.append((f"我方牌庫剩餘 {total} 張", "header"))
        if self_sec.get("hand_observed") is False:
            lines.append(("手牌尚未辨識，剩餘未扣手牌", "muted"))
    # Step 24: 單人/特殊模式差異標示（牌庫顯示 45、記牌以
    # 40 張計），不誤扣也不放大剩餘總數。
    if self_sec.get("mode_note"):
        lines.append((str(self_sec["mode_note"]), "muted"))
    rows = self_sec.get("rows") or []
    if not rows:
        lines.append(("（無剩餘卡片資料）", "muted"))
    for row in rows:
        prob = row.get("next_draw_prob", 0.0) * 100
        lines.append((
            f"{row.get('cost', 0):>2}費 "
            f"{_truncate_name(row.get('name', '?'), max_name_chars)}"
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
    if self_sec.get("opp_unidentified"):
        lines.append((f"對手場上{self_sec['opp_unidentified']}張未辨識，推斷未含", "muted"))
    # Step 24: 對手職業與來源（徽章/曝光卡推斷、不確定標記）
    if opp.get("class_label"):
        lines.append((str(opp["class_label"]), "muted"))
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
    # Step 38：變體不確定性標示（推估/變體份數/彈性張數），
    # 後驗與剩餘張數皆為變體分布期望，非確定牌表。
    if opp.get("variant_label"):
        lines.append((str(opp["variant_label"]), "muted"))
    opp_rows = opp.get("rows") or []
    if opp_rows:
        expected_total = opp.get("expected_total_remaining")
        if expected_total is not None:
            lines.append((
                f"關鍵牌期望剩餘（共約 {expected_total:.0f} 張，"
                "變體推估）",
                "muted",
            ))
        else:
            lines.append((
                f"關鍵牌剩餘（未交出共 {opp.get('total_remaining', 0)} 張）",
                "muted",
            ))
        for row in opp_rows:
            flex_suffix = ""
            if row.get("is_flex") \
                    and row.get("inclusion_prob") is not None:
                flex_suffix = (
                    f"·彈性{row['inclusion_prob'] * 100:.0f}%")
            lines.append((
                f"{row.get('cost', 0):>2}費 "
                f"{_truncate_name(row.get('name', '?'), max_name_chars)}"
                f" ×{row.get('remaining', 0)}"
                f"（已交{row.get('exposed', 0)}）{flex_suffix}",
                "row",
            ))
        if opp.get("truncated_kinds"):
            lines.append((
                f"…另有 {opp['truncated_kinds']} 種未列出", "muted"))
    elif confidence is not None:
        lines.append(("（關鍵牌已全數交出或無資料）", "muted"))
    return lines


def mulligan_panel_lines(advice: dict | None) -> list[tuple[str, str]]:
    """把換牌建議轉為 (文字, 樣式) 列（Step 17/28B 純函式）。

    advice 為 None（階段未確認/完全無辨識/無牌組）回空清單，
    overlay 不繪製。部分建議（partial）在標題下加不確定
    警告列（缺/多張、低信心、僅供參考）；低信心/未辨識卡
    keep=None 顯示 [不確定] 不給確定標記。樣式: title / keep / replace /
    uncertain / muted。
    """
    if not advice:
        return []
    lines = [(advice.get("summary", "換牌建議"), "title")]
    if advice.get("partial"):
        notes = []
        if advice.get("missing_count"):
            notes.append(
                f"缺{advice['missing_count']}張未辨識")
        if advice.get("excess_count"):
            notes.append(f"多{advice['excess_count']}張")
        if advice.get("uncertain_count"):
            notes.append(
                f"{advice['uncertain_count']}張不確定")
        lines.append((
            "⚠ 部分建議（不確定）"
            + ("：" + "、".join(notes) if notes else "")
            + "，僅供參考",
            "uncertain",
        ))
    for card in advice.get("cards") or []:
        keep = card.get("keep")
        if keep is None:
            mark, style = "不確定", "uncertain"
        else:
            mark = "保留" if keep else "換掉"
            style = "keep" if keep else "replace"
        cost = card.get("cost")
        cost_text = f"{cost}費" if cost is not None else "?費"
        lines.append((
            f"[{mark}] {cost_text} "
            f"{_truncate_name(card.get('name', '?'), 12)}"
            f" — {card.get('reason', '')}",
            style,
        ))
    lines.append(("規則式建議，依使用中牌組費用曲線", "muted"))
    return lines


# Step 27: 換牌卡位標記顏色（保留綠/換掉紅）與標籤尺寸
# Step 28B: 不確定（低信心/未辨識）琥珀色、虛線框
MULLIGAN_KEEP_COLOR = "#00e676"
MULLIGAN_REPLACE_COLOR = "#ff5252"
MULLIGAN_UNCERTAIN_COLOR = "#ffab00"


def mulligan_mark_label(mark: dict) -> list:
    """卡位標記文字兩列（Step 27/28B 純函式）：保留/換掉/
    不確定+費用、理由（截斷至 13 字，格寬 210px 內可讀）。"""
    keep = mark.get("keep")
    label = mark.get("label") or (
        "不確定" if keep is None
        else "保留" if keep else "換掉")
    cost = mark.get("cost")
    cost_text = f"{cost}費" if cost is not None else "?費"
    return [f"{label} {cost_text}",
            _truncate_name(mark.get("reason", ""), 13)]


def mulligan_panel_rect(width: int, height: int, line_count: int,
                        cfg: dict | None) -> tuple:
    """換牌建議面板矩形 (x, y, w, h) px（Step 27 純函式）。

    舊版置於畫面上方中央（x0.33W），正好遮住 CHANGE 區
    卡片；改置左欄（與記牌器同位置，換牌時記牌器不繪製），
    寬 320px 不侵入第一格卡片（x340 起，1920 基準等比）。
    """
    cfg = normalize_overlay_config(cfg)
    x = int(width * PANEL_X_RATIO)
    y = int(height * PANEL_Y_RATIO)
    w = int(min(320 * width / 1920, width * 0.24))
    h = PANEL_PADDING * 2 + overlay_line_height(cfg) \
        * max(0, line_count)
    return x, y, w, h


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


# ---------------------------------------------------------------------------
# Step 21: overlay 設定衍生量（純函式，可測試；cfg 一律先正規化）
# ---------------------------------------------------------------------------

def overlay_font_sizes(cfg: dict | None) -> dict:
    """由基準 font_size 衍生各元素字體大小（pt）。

    基準 10 時與舊版一致：title/status 11、header/row 10、
    muted/action 9、reason 8。次要文字下限 7pt 保證可讀。
    """
    base = normalize_overlay_config(cfg)["font_size"]
    return {
        "title": base + 1,
        "header": base,
        "row": base,
        "muted": max(7, base - 1),
        "status": base + 1,
        "action": max(7, base - 1),
        "reason": max(7, base - 2),
    }


def overlay_line_height(cfg: dict | None) -> int:
    """面板行距（px）：基準字體的 1.9 倍（10pt→19px，略緊於舊版
    20px，面板總高縮小）；字體放大時等比增加避免文字重疊。"""
    base = normalize_overlay_config(cfg)["font_size"]
    return max(15, int(round(base * 1.9)))


def overlay_panel_alpha(cfg: dict | None) -> int:
    """面板底色 alpha（0~255）：panel_opacity 換算（預設 0.80→204）。"""
    opacity = normalize_overlay_config(cfg)["panel_opacity"]
    return max(0, min(255, int(round(opacity * 255))))


def tracker_panel_rect(width: int, height: int, line_count: int,
                       cfg: dict | None) -> tuple:
    """記牌器面板矩形 (x, y, w, h) px（Step 21 純函式）。

    寬度依 panel_width_ratio；高度依行數×行距，上限
    PANEL_MAX_H_RATIO 使底緣不侵入手牌區。
    """
    cfg = normalize_overlay_config(cfg)
    x = int(width * PANEL_X_RATIO)
    y = int(height * PANEL_Y_RATIO)
    w = int(width * cfg["panel_width_ratio"])
    max_h = int(height * PANEL_MAX_H_RATIO)
    h = min(max_h,
            PANEL_PADDING * 2 + overlay_line_height(cfg) * max(0, line_count))
    return x, y, w, h


def _estimate_text_width(text: str, font_size: float) -> float:
    """粗估文字像素寬：全形字（CJK/假名/全形標點）約 1.4×pt、
    半形字約 0.75×pt（Microsoft JhengHei 11pt 全形約 15px）。"""
    width = 0.0
    for ch in str(text):
        width += font_size * (1.4 if ord(ch) > 0x2E7F else 0.75)
    return width


def status_bar_rect(text: str, width: int, height: int,
                    cfg: dict | None) -> tuple:
    """狀態列矩形 (x, y, w, h) px（Step 21 純函式）。

    舊版固定 620×44 佔左上大面積；改依文字長度與字體縮放，
    精簡模式文字短、框自動變窄。上限 0.45W（精簡）/
    0.55W（完整），下限 200px，高度隨字體。
    """
    cfg = normalize_overlay_config(cfg)
    size = overlay_font_sizes(cfg)["status"]
    max_w = int(width * (0.45 if cfg["status_compact"] else 0.55))
    w = int(min(max_w, max(200, _estimate_text_width(text, size) + 36)))
    h = int(round(size * 2.0)) + 20
    return 20, 20, w, h


_OPP_SEGMENT_RE = re.compile(r"^(對手\s*[:：]\s*)(.*?)(\s*\(.*\))?\s*$")


def _compact_opponent_segment(segment: str) -> str:
    """對手段精簡：構築名截斷至 12 字，保留 top1 信心括號
    （含 prior/未曝光標示，不丟失證據語意）。"""
    match = _OPP_SEGMENT_RE.match(segment)
    if not match:
        return segment
    prefix, name, suffix = match.groups()
    return f"{prefix}{_truncate_name(name.strip(), 12)}{suffix or ''}"


def compact_status_text(text: str, compact: bool = True) -> str:
    """狀態列精簡（Step 21 純函式）。

    compact=False 回原文。compact=True 時只保留
    「對局 #N / Turn N / 計數 …（推估）/ 對手: <top1> (信心%)」段，丟棄
    牌組/預估勝率/建議步驟/耗時/sims 等次要資訊。
    例外：等待/失敗/推演中等瞬態訊息（含無 '|' 的單句）
    完整保留，避免精簡掉重要提示。
    """
    text = str(text or "")
    if not compact or "|" not in text:
        return text
    segments = [s.strip() for s in text.split("|") if s.strip()]
    # Step 27: 換牌狀態（含扣留理由）完整保留，精簡會只剩
    # 「對局 #N」而看不到建議/扣留原因。
    if any(any(k in s for k in ("等待", "失敗", "推演", "未偵測",
                                "換牌"))
           for s in segments):
        return text
    kept = []
    for segment in segments:
        if segment.startswith("對局") or segment.startswith("Turn") \
                or segment.startswith("計數") or segment.startswith("證"):
            kept.append(segment)
        elif segment.startswith("對手"):
            kept.append(_compact_opponent_segment(segment))
    return " | ".join(kept) if kept else text


def _rect_overlap_area(a: tuple, b: tuple) -> float:
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return x * y


def action_label_position(box: tuple, label_w: float, label_h: float,
                          width: int, height: int) -> tuple:
    """建議標籤位置 (x, y) px（Step 21 純函式）。

    box 為動作框正規化座標 (x1, y1, x2, y2)。舊版標籤一律
    貼在框正上方：手牌動作的標籤壓在主戰者/場上中央條帶，
    場上動作的標籤壓在對側場上中央。改以候選位置評分：
    與動作框自身/手牌區重疊權重最高、場上中央次之、出界最重，
    並以距動作框距離為次要成本（同等避讓時選較近者，
    維持標籤與框的視覺關聯）。候選含上方、上方靠左/靠右
    （右緣/左緣切齊中央區邊界）、左右側、下方、以及
    手牌區上方靠側。回傳座標夾在畫面內。
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    rx, ry = x1 * width, y1 * height
    rw, rh = (x2 - x1) * width, (y2 - y1) * height
    label_w = max(1.0, float(label_w))
    label_h = max(1.0, float(label_h))
    gap = 2.0
    center_left = BOARD_CENTER_ZONE[0] * width
    center_right = BOARD_CENTER_ZONE[2] * width
    hand_top = HAND_ZONE_TOP_RATIO * height

    candidates = [
        (rx, ry - label_h - gap),                       # 上方（舊版）
        (center_left - label_w, ry - label_h - gap),    # 上方靠左
        (center_right, ry - label_h - gap),             # 上方靠右
        (rx - label_w - gap, ry),                       # 左側
        (rx + rw + gap, ry),                            # 右側
        (rx, ry + rh + gap),                            # 下方
        (center_left - label_w, hand_top - label_h - 8),  # 手牌上方靠左
        (center_right, hand_top - label_h - 8),           # 手牌上方靠右
    ]
    hand_zone = (0.0, hand_top, float(width), float(height))
    center_zone = (BOARD_CENTER_ZONE[0] * width,
                   BOARD_CENTER_ZONE[1] * height,
                   BOARD_CENTER_ZONE[2] * width,
                   BOARD_CENTER_ZONE[3] * height)
    rect_cx, rect_cy = rx + rw / 2, ry + rh / 2

    best = None
    for idx, (cx, cy) in enumerate(candidates):
        # 夾回畫面內後再評分，確保評分對象與實際繪製一致
        cx = max(4.0, min(width - label_w - 4.0, cx))
        cy = max(4.0, min(height - label_h - 4.0, cy))
        label_rect = (cx, cy, cx + label_w, cy + label_h)
        out_of_bounds = label_w * label_h - _rect_overlap_area(
            label_rect, (0.0, 0.0, float(width), float(height)))
        distance = ((cx + label_w / 2 - rect_cx) ** 2
                    + (cy + label_h / 2 - rect_cy) ** 2) ** 0.5
        cost = (out_of_bounds * 10.0
                + _rect_overlap_area(
                    label_rect, (rx, ry, rx + rw, ry + rh)) * 5.0
                + _rect_overlap_area(label_rect, hand_zone) * 3.0
                + _rect_overlap_area(label_rect, center_zone) * 2.0
                + distance * 8.0
                + idx)  # 同成本時偏好較前候選（上方優先）
        if best is None or cost < best[0]:
            best = (cost, cx, cy)
    return int(round(best[1])), int(round(best[2]))


def action_label_size(lines: list, cfg: dict | None) -> tuple:
    """建議標籤尺寸 (w, h) px（Step 21 純函式，依字體縮放）。

    基準 10 時單列高 24、雙列高 42（與舊版一致）；
    寬度依最長列估寬，下限 205px。
    """
    sizes = overlay_font_sizes(cfg)
    text_w = max((_estimate_text_width(s, sizes["action"])
                  for s in lines), default=0.0)
    w = int(max(205, text_w + 16))
    line_h = overlay_line_height(cfg)
    h = line_h + 5 if len(lines) <= 1 else line_h * 2 + 4
    return w, int(h)


class TacticalOverlay(QWidget):
    """全透明且滑鼠點擊完全穿透的戰術引導覆蓋層（含 Step 2 記牌器側邊欄）"""
    def __init__(self, width: int = 1920, height: int = 1080,
                 overlay_config: dict | None = None):
        super().__init__()
        self.W, self.H = width, height
        self.actions: list[dict] = []
        self.status_text = "SV AI v2.0 待命中 | 按 Alt + S 分析當前回合"
        # Step 21: overlay 視覺設定（None=讀 data/overlay_config.json，
        # 缺失/損壞回預設；dict 傳入時正規化 clamp）
        self.overlay_config = (load_overlay_config()
                               if overlay_config is None
                               else normalize_overlay_config(overlay_config))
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

    # --- Step 21 設定 ---
    def set_overlay_config(self, cfg: dict | None):
        self.overlay_config = normalize_overlay_config(cfg)
        self.update()

    def display_status_text(self) -> str:
        """實際繪製的狀態列文字（精簡模式套用後）。"""
        return compact_status_text(
            self.status_text, self.overlay_config["status_compact"])

    def update_hud(self, actions: list[dict], status_text: str):
        self.actions = actions
        self.status_text = status_text
        self.update()

    def update_status_bar(self, status_text: str):
        # Step36：文字未變不重繪全螢幕透明視窗（每 tick emit）
        if status_text == getattr(self, "status_text", None):
            return
        self.status_text = status_text
        self.update()

    # --- Step 2 記牌器（僅由 Qt 主執行緒經 UIBridge signal 呼叫）---
    def update_tracker(self, panel: dict):
        if panel == getattr(self, "tracker_panel", None):
            return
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

    def _panel_brush(self) -> QColor:
        return QColor(15, 23, 42, overlay_panel_alpha(self.overlay_config))

    def _paint_mulligan_marks(self, p: QPainter):
        """Step 27/28B: 在每張卡格位畫保留（綠）/換掉（紅）/
        不確定（琥珀）框與標籤（格底內側，不遮卡名橫幅）；
        不確定卡用虛線框明示未確認。無 marks
        （legacy 建議）不畫，僅面板列示。"""
        marks = (self.mulligan_advice or {}).get("marks") or []
        sizes = overlay_font_sizes(self.overlay_config)
        for mark in marks:
            box = mark.get("box")
            if not box or len(box) != 4:
                continue
            x1, y1, x2, y2 = box
            rect = QRect(int(x1 * self.W), int(y1 * self.H),
                         int((x2 - x1) * self.W),
                         int((y2 - y1) * self.H))
            keep = mark.get("keep")
            color = QColor(
                MULLIGAN_UNCERTAIN_COLOR if keep is None
                else MULLIGAN_KEEP_COLOR if keep
                else MULLIGAN_REPLACE_COLOR)
            if keep is None:
                p.setPen(QPen(color, 4, Qt.PenStyle.DashLine))
            else:
                p.setPen(QPen(color, 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect, 10, 10)
            lines = mulligan_mark_label(mark)
            chip_h = 42
            chip_y = rect.y() + rect.height() - chip_h - 4
            p.setBrush(color)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect.x() + 4, chip_y,
                              rect.width() - 8, chip_h, 6, 6)
            p.setPen(QColor("#000000"))
            p.setFont(QFont("Microsoft JhengHei", sizes["action"],
                            QFont.Weight.Bold))
            p.drawText(rect.x() + 10, chip_y + 17, lines[0])
            p.setFont(QFont("Microsoft JhengHei", sizes["reason"],
                            QFont.Weight.Normal))
            p.drawText(rect.x() + 10, chip_y + 35, lines[1])

    def _paint_mulligan_panel(self, p: QPainter):
        lines = mulligan_panel_lines(self.mulligan_advice)
        if not lines:
            return
        sizes = overlay_font_sizes(self.overlay_config)
        line_h = overlay_line_height(self.overlay_config)
        # Step 27: 左欄位置（舊版上方中央遮住 CHANGE 區卡片）
        x, y, w, h = mulligan_panel_rect(
            self.W, self.H, len(lines), self.overlay_config)
        p.setBrush(self._panel_brush())
        p.setPen(QPen(QColor("#ffab00"), 1))
        p.drawRoundedRect(x, y, w, h, 8, 8)
        styles = {
            "title": (QColor("#ffab00"), sizes["title"], QFont.Weight.Bold),
            "keep": (QColor("#00e676"), sizes["row"], QFont.Weight.Normal),
            "replace": (QColor("#ff8a80"), sizes["row"], QFont.Weight.Normal),
            "uncertain": (QColor("#ffab00"), sizes["row"], QFont.Weight.Bold),
            "muted": (QColor("#94a3b8"), sizes["muted"], QFont.Weight.Normal),
        }
        text_y = y + PANEL_PADDING + sizes["title"] + 3
        for text, style in lines:
            color, size, weight = styles.get(style, styles["keep"])
            p.setPen(color)
            p.setFont(QFont("Microsoft JhengHei", size, weight))
            # 左欄寬 320px：長列截斷（完整理由見卡位標籤）
            max_chars = max(10, int(
                (w - PANEL_PADDING * 2) / (size * 1.4)))
            p.drawText(x + PANEL_PADDING, text_y,
                       _truncate_name(text, max_chars))
            text_y += line_h

    def _paint_tracker_panel(self, p: QPainter):
        if not self.tracker_visible:
            return
        cfg = self.overlay_config
        sizes = overlay_font_sizes(cfg)
        line_h = overlay_line_height(cfg)
        panel_w = int(self.W * cfg["panel_width_ratio"])
        lines = tracker_panel_lines(
            self.tracker_panel,
            max_name_chars=panel_max_name_chars(panel_w, cfg["font_size"]))
        x, y, w, h = tracker_panel_rect(self.W, self.H, len(lines), cfg)

        p.setBrush(self._panel_brush())
        p.setPen(QPen(QColor("#38bdf8"), 1))
        p.drawRoundedRect(x, y, w, h, 8, 8)

        styles = {
            "title": (QColor("#38bdf8"), sizes["title"], QFont.Weight.Bold),
            "header": (QColor("#f8fafc"), sizes["header"], QFont.Weight.Bold),
            "row": (QColor("#e2e8f0"), sizes["row"], QFont.Weight.Normal),
            "muted": (QColor("#94a3b8"), sizes["muted"], QFont.Weight.Normal),
        }
        text_y = y + PANEL_PADDING + sizes["title"] + 3
        for text, style in lines:
            if text_y > y + h - 4:
                break
            color, size, weight = styles.get(style, styles["row"])
            p.setPen(color)
            p.setFont(QFont("Microsoft JhengHei", size, weight))
            p.drawText(x + PANEL_PADDING, text_y, text)
            text_y += line_h

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cfg = self.overlay_config
        sizes = overlay_font_sizes(cfg)

        # Step 21: 狀態列精簡 + 依文字長度縮放寬度（不再固定 620px）
        status = self.display_status_text()
        sx, sy, sw, sh = status_bar_rect(status, self.W, self.H, cfg)
        p.setBrush(self._panel_brush())
        p.setPen(QPen(QColor("#38bdf8"), 2))
        p.drawRoundedRect(sx, sy, sw, sh, 8, 8)
        p.setPen(QColor("#f8fafc"))
        p.setFont(QFont("Microsoft JhengHei", sizes["status"],
                        QFont.Weight.Bold))
        p.drawText(sx + 16, sy + sh // 2 + sizes["status"] // 2, status)

        # Step 27: 換牌建議顯示時不畫記牌器（同佔左欄，且
        # 換牌階段記牌資訊無意義）；卡位標記直接標在卡上。
        if self.mulligan_advice:
            self._paint_mulligan_marks(p)
            self._paint_mulligan_panel(p)
        else:
            self._paint_tracker_panel(p)

        for act in self.actions:
            x1, y1, x2, y2 = act["box"]
            rect = QRect(int(x1 * self.W), int(y1 * self.H), int((x2 - x1) * self.W), int((y2 - y1) * self.H))
            color = QColor(act.get("color", "#00e676"))

            p.setPen(QPen(color, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect, 10, 10)

            # Step 18: 標籤 + 理由兩列（無理由時單列）
            # Step 21: 標籤位置避開手牌區與場上中央（上移/靠側）
            lines = action_label_lines(act)
            label_w, label_h = action_label_size(lines, cfg)
            label_x, label_y = action_label_position(
                (x1, y1, x2, y2), label_w, label_h, self.W, self.H)
            p.setBrush(color)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(label_x, label_y, label_w, label_h, 4, 4)
            p.setPen(QColor("#000000"))
            p.setFont(QFont("Microsoft JhengHei", sizes["action"],
                            QFont.Weight.Bold))
            p.drawText(label_x + 6, label_y + sizes["action"] + 6, lines[0])
            if len(lines) > 1:
                p.setFont(QFont("Microsoft JhengHei", sizes["reason"],
                                QFont.Weight.Normal))
                p.drawText(label_x + 6, label_y + label_h - 7, lines[1])

            if "target_box" in act:
                tx1, ty1, tx2, ty2 = act["target_box"]
                sx2, sy2 = int((x1 + x2) * 0.5 * self.W), int((y1 + y2) * 0.5 * self.H)
                ex, ey = int((tx1 + tx2) * 0.5 * self.W), int((ty1 + ty2) * 0.5 * self.H)
                p.setPen(QPen(color, 4, Qt.PenStyle.DashLine))
                p.drawLine(sx2, sy2, ex, ey)

                mx, my = (sx2 + ex) // 2, (sy2 + ey) // 2
                p.setBrush(color)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(mx - 14, my - 14, 28, 28)
                p.setPen(QColor("#000000"))
                p.drawText(mx - 5, my + 5, str(act.get("step", 1)))
