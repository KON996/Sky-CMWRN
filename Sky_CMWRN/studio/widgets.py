from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import Qt, QSize, QRectF, QPointF, Signal
from PySide6.QtGui import (QColor, QPainter, QIcon, QPixmap, QPen, QFont, QPainterPath,
                           QLinearGradient, QPolygonF)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QWidget, QFrame, QLabel, QHBoxLayout, QVBoxLayout, QPushButton,
                               QComboBox, QDialog, QTableWidget, QHeaderView, QAbstractItemView,
                               QTableWidgetItem, QSizePolicy, QButtonGroup)
from .engine import ARCH, NETWORK, SKY, RAIN, LIGHT, percentage, score_text, timestamp, SUFFIXES

BLUE = "#2364df"
INK = "#18283b"
MUTED = "#60738a"
MINT = "#0b907a"
AMBER = "#cc7b15"
ICON_DIR = Path(__file__).parent / "icons"


@lru_cache(maxsize=160)
def icon(name, color=MUTED):
    svg = (ICON_DIR / (name + ".svg")).read_bytes().replace(b"currentColor", color.encode())
    renderer = QSvgRenderer(svg)
    surface = QPixmap(72, 72)
    surface.fill(Qt.transparent)
    painter = QPainter(surface)
    renderer.render(painter)
    painter.end()
    return QIcon(surface)


def box(vertical=False, parent=None, gap=10, margins=(0, 0, 0, 0)):
    layout = (QVBoxLayout if vertical else QHBoxLayout)(parent)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return layout


def panel(vertical=True, gap=12, pad=18):
    w = QFrame()
    w.setObjectName("panel")
    return w, box(vertical, w, gap, (pad,) * 4)


def label(text, size=14, color=INK, bold=False):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setStyleSheet("background: transparent; border: none; color: %s; font-size: %dpx; font-weight: %s;"
                       % (color, size, "600" if bold else "400"))
    return item


def glyph(name, color=MUTED, size=18):
    item = QLabel()
    item.setFixedSize(size, size)
    item.setPixmap(icon(name, color).pixmap(size, size))
    return item


def ssbi_phenomenon(value):
    if value < -0.8:
        return "乌云覆盖超过 80%，云层较厚、接近黑色，天空明显偏暗。"
    if value < -0.6:
        return "乌云覆盖超过 80%，云层较厚、呈深灰色，天空偏暗。"
    if value < -0.5:
        return "乌云覆盖超过 80%，云层较厚、呈灰色，天空偏暗。"
    if value < -0.4:
        return "乌云覆盖约 20%～80%，天空稍暗。"
    if value < -0.3:
        return "乌云覆盖约 20%～80%，天空稍亮。"
    if value < -0.2:
        return "乌云覆盖低于 20%，天空稍亮。"
    if value < -0.1:
        return "白云覆盖整个可见天空，天空稍亮。"
    if value < 0:
        return "白云覆盖超过 80%，天空稍亮。"
    if value < 0.1:
        return "蓝天约占 20%～50%，太阳不可见，天空明亮或可见明显直射形成的阴影。"
    if value < 0.2:
        return "蓝天约占 50%～80%，太阳不可见，天空明亮或可见明显直射形成的阴影。"
    if value < 0.3:
        return "蓝天超过 80%，太阳不可见，天空明亮或可见明显直射形成的阴影。"
    if value < 0.5:
        return "太阳局部可见，天空明亮或可见明显直射形成的阴影。"
    if value < 0.7:
        return "太阳完整可见，蓝天约占 20%～50%。"
    if value < 0.9:
        return "太阳完整可见，蓝天约占 50%～80%。"
    return "太阳完整可见，蓝天超过 80%。"


def rain_phenomenon(value):
    return {
        "无雨": "未见雨滴、雨线或雨滴激起的水花、波纹等正在降雨的证据。",
        "中小雨": "可见稀疏雨滴、较少雨线或轻微的落地溅水、水面波纹，景物轮廓通常仍可辨认。",
        "大雨": "通常可见较密的雨线或较明显的溅水、波纹，降雨作用下远景轮廓可能明显变模糊。",
    }.get(value, "根据画面中的降雨现象进行分级。")


def lighting_phenomenon(value):
    return {
        "日照明显": "具有可辨识的太阳直射线索，如边缘清晰且方向较一致的投影、明确的向阳受光面，或与其相符的明暗分界。",
        "无直射、非灰暗": "缺少明显直射线索，画面整体仍较明亮，建筑和道路细节可辨，阴影较弱或边界较柔和。",
        "场景灰暗": "缺少明显直射线索，画面整体明显偏灰或偏暗，常伴随受光差异较弱、色彩饱和度较低。",
    }.get(value, "根据可见地物的受光情况、投影和整体明暗进行判断。")


def button(title, name, action, kind="plain", tip=None):
    btn = QPushButton(title)
    btn.setObjectName(kind)
    if name:
        btn.setIcon(icon(name, "#ffffff" if kind == "primary" else BLUE if kind == "link" else "#455c76"))
        btn.setIconSize(QSize(17, 17))
    if tip or title:
        btn.setAccessibleName(tip or title)
    if tip:
        btn.setToolTip(tip)
    if not title:
        btn.setFixedWidth(36)
    btn.setCursor(Qt.PointingHandCursor)
    btn.clicked.connect(lambda _=False: action())
    return btn


def line():
    w = QFrame()
    w.setFixedHeight(1)
    w.setStyleSheet("background:#e7ecf2;border:none;")
    return w


def combo(items):
    obj = QComboBox()
    for text, value in items:
        obj.addItem(text, value)
    obj.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    return obj


class ArchSwitch(QFrame):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("segment")
        row = box(False, self, 2, (3, 3, 3, 3))
        self.options = QButtonGroup(self)
        for i, (arch, text) in enumerate(ARCH.items()):
            b = button(text, ("server", "cpu")[i], self.changed.emit, "segmentBtn")
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.options.addButton(b, i)
            row.addWidget(b)

    def arch(self):
        return tuple(ARCH)[self.options.checkedId()]


class Preview(QWidget):
    dropped = Signal(str)
    expanded = Signal()

    def __init__(self, placeholder="选择图像", allow_drop=False):
        super().__init__()
        self.setMinimumSize(140, 105)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setAcceptDrops(allow_drop)
        self.placeholder = placeholder
        self.image = QPixmap()
        self.hovering = False

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return max(220, min(480, int(width * 0.56)))

    def sizeHint(self):
        return QSize(640, 360)

    def set_image(self, pix):
        self.image = pix
        self.update()

    def mouseDoubleClickEvent(self, event):
        if not self.image.isNull():
            self.expanded.emit()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(Path(u.toLocalFile()).suffix.lower() in SUFFIXES
                                               for u in event.mimeData().urls()):
            self.hovering = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.hovering = False
        self.update()

    def dropEvent(self, event):
        self.hovering = False
        self.update()
        for url in event.mimeData().urls():
            if Path(url.toLocalFile()).suffix.lower() in SUFFIXES:
                self.dropped.emit(url.toLocalFile())
                event.acceptProposedAction()
                break

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 6, 6)
        p.setClipPath(path)
        p.fillRect(self.rect(), QColor("#e5f0ff" if self.hovering else "#eff3f8"))
        if self.image.isNull():
            name = "video" if "视频" in self.placeholder else "images"
            p.drawPixmap(self.width()//2-20, self.height()//2-36, icon(name, "#839bb6").pixmap(40, 40))
            p.setPen(QColor(MUTED))
            p.drawText(self.rect().adjusted(0, 55, 0, 0), Qt.AlignCenter, self.placeholder)
        else:
            size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            target = QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                            size.width(), size.height())
            p.drawPixmap(target, self.image, QRectF(self.image.rect()))
        p.end()

    def enlarge(self):
        if self.image.isNull():
            return
        popup = QDialog(self)
        popup.setWindowTitle("图像预览")
        area = popup.screen().availableGeometry()
        popup.resize(int(area.width()*.82), int(area.height()*.83))
        layout = box(True, popup)
        pic = Preview()
        pic.set_image(self.image)
        pic.expanded.connect(popup.accept)
        layout.addWidget(pic)
        popup.exec()


class Ruler(QWidget):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.setFixedHeight(65)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x, w = 7, self.width()-14
        g = QLinearGradient(x, 0, x+w, 0)
        for stop, c in [(0, "#566e93"), (.48, "#b2d7e0"), (1, "#f6ac34")]:
            g.setColorAt(stop, QColor(c))
        p.setBrush(g)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(x, 12, w, 8), 4, 4)
        for i in range(21):
            px = x+i*w/20
            p.setPen(QPen(QColor("#9aabbe" if i%5 == 0 else "#d3dde8"), 1))
            p.drawLine(QPointF(px,24), QPointF(px,31 if i%5 == 0 else 27))
        pos = x + (1+min(1, max(-1, self.value)))*w/2
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.setBrush(QColor(INK))
        p.drawRoundedRect(QRectF(pos-4, 5, 8, 21), 4, 4)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(0, 31, w+14, 24), Qt.AlignLeft|Qt.AlignVCenter, "−1  偏阴")
        p.drawText(QRectF(0, 31, w+14, 24), Qt.AlignRight|Qt.AlignVCenter, "偏晴  +1")
        p.drawText(QRectF(0, 31, w+14, 24), Qt.AlignCenter, "0")
        p.end()


def clear_layout(layout):
    while layout.count():
        obj = layout.takeAt(0)
        if obj.widget():
            obj.widget().hide()
            obj.widget().deleteLater()
        elif obj.layout():
            clear_layout(obj.layout())


class Results(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.body = box(True, self, 9, (20, 16, 20, 15))
        self.show_row(None)

    def show_row(self, record, msg="等待识别"):
        l = self.body
        clear_layout(l)
        head = box()
        head.addWidget(label("识别结果", 17, INK, True))
        head.addStretch()
        if record:
            t = label(f"{record['latency']:.2f} ms", 13, MUTED)
            t.setToolTip("本次级联推理时延，不含加载、读图、预处理和界面刷新")
            head.addWidget(glyph("timer", MUTED, 16))
            head.addWidget(t)
        l.addLayout(head)
        l.addWidget(line())
        if not record:
            l.addStretch()
            l.addWidget(glyph("scan-line", "#96abc4", 38), 0, Qt.AlignCenter)
            empty = label(msg, 14, MUTED)
            empty.setWordWrap(True)
            empty.setAlignment(Qt.AlignCenter)
            l.addWidget(empty)
            l.addStretch()
            return
        self.heading("cloud", "天空判别", record["sky_label"], BLUE)
        self.note("对应视觉现象：能将天空与建筑、树冠等遮挡物区分开，并能从可见区域辨认蓝天、云层或天空亮度等特征。"
                  if record["has_sky"] else
                  "对应视觉现象：画面完全没有天空，或天空仅在边缘和遮挡物缝隙中零星出现，无法辨认其外观。")
        l.addSpacing(12)
        l.addWidget(line())
        if record["has_sky"]:
            v = record["ssbi"]
            self.heading("cloud-sun", "晴阴偏向 · SSBI", f"{v:+.4f}", AMBER if v>0 else "#506890")
            l.addWidget(Ruler(v))
            self.note("典型视觉现象：" + ssbi_phenomenon(v))
        else:
            self.heading("sun", "场景光照", record["nosky_label"], AMBER)
            self.note("典型视觉现象：" + lighting_phenomenon(record["nosky_label"]))
        l.addSpacing(12)
        l.addWidget(line())
        self.heading("cloud-rain", "降雨强度", record["rain_label"], MINT)
        self.note("典型视觉现象：" + rain_phenomenon(record["rain_label"]))
        l.addSpacing(12)
        l.addWidget(line())
        bottom = box()
        bottom.addWidget(glyph("cpu", MUTED, 15))
        bottom.addWidget(label(NETWORK[record["arch"]], 12, MUTED))
        bottom.addStretch()
        bottom.addWidget(label(f"{record['params']:.2f} M 参数", 12, MUTED))
        l.addLayout(bottom)

    def heading(self, name, title, value, color):
        l = box(gap=7)
        l.addWidget(glyph(name, color, 20))
        l.addWidget(label(title, 14, INK, True))
        l.addStretch()
        l.addWidget(label(value, 17, color, True))
        self.body.addLayout(l)

    def note(self, text):
        item = label(text, 11, MUTED)
        item.setWordWrap(True)
        item.setContentsMargins(27, 0, 0, 0)
        self.body.addWidget(item)

    def bars(self, keys, probs, color):
        for key, v in zip(keys, probs):
            l = box(gap=8)
            text = label(key, 12, MUTED)
            text.setFixedWidth(90 if keys == LIGHT else 48)
            l.addWidget(text)
            l.addWidget(Bar(v, color if v == max(probs) else "#a6b9cb"), 1)
            n = label(percentage(v), 13, INK)
            n.setFixedWidth(55)
            n.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            l.addWidget(n)
            self.body.addLayout(l)


class Bar(QWidget):
    def __init__(self, ratio, color):
        super().__init__()
        self.ratio, self.color = ratio, color
        self.setFixedHeight(8)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for frac, c in [(1, "#eaf0f6"), (self.ratio, self.color)]:
            p.setBrush(QColor(c))
            p.drawRoundedRect(QRectF(0, 1, self.width()*frac, 6), 3, 3)
        p.end()


def table(headers, stretch=0, multi=False):
    w = QTableWidget(0, len(headers))
    w.setHorizontalHeaderLabels(headers)
    w.setShowGrid(False)
    w.setWordWrap(False)
    w.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    w.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    w.verticalHeader().hide()
    w.verticalHeader().setDefaultSectionSize(40)
    w.setEditTriggers(QAbstractItemView.NoEditTriggers)
    w.setSelectionMode(QAbstractItemView.ExtendedSelection if multi else QAbstractItemView.SingleSelection)
    w.setSelectionBehavior(QAbstractItemView.SelectRows)
    h = w.horizontalHeader()
    h.setMinimumSectionSize(62)
    h.setDefaultSectionSize(91)
    h.setFixedHeight(38)
    h.setSectionResizeMode(stretch, QHeaderView.Stretch)
    return w


def fill_row(w, i, values):
    for col, v in enumerate(values):
        cell = QTableWidgetItem(str(v))
        cell.setTextAlignment(Qt.AlignCenter)
        cell.setToolTip(str(v))
        w.setItem(i, col, cell)


def row_values(r):
    return [ARCH[r["arch"]], r["sky_label"], score_text(r), r["nosky_label"] or "—",
            r["rain_label"], f"{r['latency']:.2f}"]


class Trend(QWidget):
    """One shared time axis; no line connects SSBI observations across missing frames."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.setMinimumHeight(158)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_rows(self, rows):
        self.rows = rows
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor(MUTED))
        if not self.rows:
            p.drawText(self.rect(), Qt.AlignCenter, "暂无视频采样记录")
            p.end()
            return
        left, right, h = 71, self.width()-35, (self.height()-62)/2
        first, last = self.rows[0]["second"], self.rows[-1]["second"]
        span = max(1, last-first)
        p.setFont(QFont("Microsoft YaHei UI", 8))
        for offset, names, title, color in [(14, ["+1", "0", "−1"], "SSBI", BLUE),
                                             (h+40, ["大雨", "中小雨", "无雨"], "降雨", MINT)]:
            p.setPen(QColor(color))
            p.drawText(1, int(offset+h/2+4), title)
            for j, name in enumerate(names):
                y = offset + h*j/2
                p.setPen(QColor(MUTED))
                p.drawText(QRectF(23, y-10, 41, 20), Qt.AlignVCenter|Qt.AlignRight, name)
                p.setPen(QPen(QColor("#dce4ee"), 1, Qt.DashLine))
                p.drawLine(QPointF(left,y), QPointF(right,y))
            prev = None
            for row in self.rows:
                v = row["ssbi"] if title == "SSBI" else RAIN.index(row["rain_label"])-1
                if v is None:
                    prev = None
                    continue
                x = left+(right-left)*(row["second"]-first)/span
                cur = QPointF(x, offset+h*(1-max(-1,min(v,1)))/2)
                p.setPen(QPen(QColor(color), 2))
                if prev is not None:
                    if title == "降雨":
                        corner = QPointF(cur.x(), prev.y())
                        p.drawLine(prev, corner)
                        p.drawLine(corner, cur)
                    else:
                        p.drawLine(prev, cur)
                if len(self.rows) <= 100 or prev is None:
                    p.setBrush(QColor(color))
                    p.drawEllipse(cur, 2, 2)
                prev = cur
        p.setPen(QColor(MUTED))
        count = max(1,min(5, int(span), int((right-left)/85)))
        for j in range(count+1 if last > first else 1):
            x = left+(right-left)*j/count
            p.drawText(QRectF(x-34, self.height()-18, 68, 18), Qt.AlignCenter, timestamp(first+span*j/count))
        p.end()
