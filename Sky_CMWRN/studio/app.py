"""Main window and task orchestration for the local weather studio."""
from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from .engine import ARCH, DEVICE, Engine, Job, Records, read_sample_frame, timestamp
from .pages import Batch, ImagePage, Video
from .records import Analytics, History
from .widgets import Results, Preview, box, glyph, icon, label, panel


class WeatherStudio(QMainWindow):
    """A local desktop shell around the existing cascade inference pipeline."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于视觉线索的细粒度天气识别系统")
        self.resize(1280, 820)
        self.setMinimumSize(1080, 700)
        self.directory = str(Path.home())
        self.engine = Engine()
        self.store = Records()
        self.job = None
        self.owner = None
        self.pages = {}
        self._build()
        self._set_status("就绪")

    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(210)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(14, 18, 14, 16)
        side.setSpacing(8)
        brand = QFrame()
        brand.setObjectName("brand")
        brand_layout = QHBoxLayout(brand)
        brand_layout.setContentsMargins(8, 6, 8, 16)
        brand_layout.setSpacing(10)
        brand_layout.addWidget(glyph("cloud-sun", "#2364df", 28))
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Sky Weather")
        title.setObjectName("brandTitle")
        subtitle = QLabel("识别与分析工作台")
        subtitle.setObjectName("brandSub")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        brand_layout.addLayout(titles)
        side.addWidget(brand)
        section = QLabel("工作区")
        section.setObjectName("sectionLabel")
        side.addWidget(section)

        self.nav = QFrame()
        self.nav.setObjectName("nav")
        nav_layout = QVBoxLayout(self.nav)
        nav_layout.setContentsMargins(0, 8, 0, 8)
        nav_layout.setSpacing(7)
        self.nav_buttons = []
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        entries = [
            ("single", "单张图像识别", "image"),
            ("compare", "双架构对比", "columns-2"),
            ("batch", "批量图像识别", "images"),
            ("video", "视频 / 摄像头", "video"),
            ("analytics", "统计分析", "chart-column"),
            ("history", "历史记录", "history"),
        ]
        for index, (key, text, glyph_name) in enumerate(entries):
            item = QPushButton(text)
            item.setObjectName("navButton")
            item.setIcon(icon(glyph_name, "#60738a"))
            item.setIconSize(QSize(18, 18))
            item.setFixedHeight(42)
            item.setCheckable(True)
            item.setCursor(Qt.PointingHandCursor)
            item.setToolTip(text)
            item.setProperty("pageKey", key)
            self.nav_group.addButton(item, index)
            self.nav_buttons.append(item)
            nav_layout.addWidget(item)
        nav_layout.addStretch()
        self.nav_group.idClicked.connect(self._switch_page)
        side.addWidget(self.nav, 1)

        note = QLabel("本地推理 · 双架构 · 结果留存")
        note.setObjectName("brandSub")
        side.addWidget(note)
        layout.addWidget(sidebar)

        main = QWidget()
        main.setObjectName("pageHost")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        topbar = QFrame()
        topbar.setObjectName("topbar")
        top = QHBoxLayout(topbar)
        top.setContentsMargins(24, 11, 24, 11)
        self.page_hint = QLabel("")
        self.page_hint.setObjectName("pageHint")
        top.addWidget(self.page_hint)
        top.addStretch()
        self.state = QLabel()
        self.state.setObjectName("statusDot")
        top.addWidget(glyph("circle-check", "#0b907a", 16))
        top.addWidget(self.state)
        main_layout.addWidget(topbar)

        self.stack = QStackedWidget()
        self._add_page("single", ImagePage(self, False), "单张图像识别")
        self._add_page("compare", ImagePage(self, True), "双架构对比")
        self._add_page("batch", Batch(self), "批量图像识别")
        self._add_page("video", Video(self), "视频 / 摄像头")
        self._add_page("analytics", Analytics(self), "统计分析")
        self._add_page("history", History(self), "历史记录")
        main_layout.addWidget(self.stack, 1)
        layout.addWidget(main, 1)
        self.nav_buttons[0].setChecked(True)
        self._switch_page(0)
        self.statusBar().showMessage(f"运行设备：{DEVICE}")

    def _add_page(self, key, page, title):
        self.pages[key] = page
        page.page_title = title
        self.stack.addWidget(page)

    def _switch_page(self, row):
        if row < 0:
            return
        key = self.nav_buttons[row].property("pageKey")
        page = self.pages[key]
        self.stack.setCurrentWidget(page)
        self.page_hint.setText(page.page_title)
        if key == "history":
            page.refresh()
        elif key == "analytics":
            page.refresh()

    def available(self):
        if self.job is not None and self.job.isRunning():
            self.alert("任务进行中", "当前任务尚未完成，请先停止或等待任务结束。")
            return False
        return True

    def launch(self, owner, mode, items, arches, interval=1, demo=False):
        if not self.available():
            return
        self.owner = owner
        owner.busy(True)
        self.job = Job(self.engine, mode, items, arches, interval, demo)
        if isinstance(owner, Video):
            self.job.frame.connect(owner.show_frame)
        self.job.result.connect(self._result)
        self.job.failed.connect(self._failed)
        self.job.notice.connect(lambda message: self._set_status(message))
        self.job.finished.connect(self._finished)
        self._set_status("正在识别")
        self.job.start()

    def _result(self, row):
        self.store.add(row)
        if self.owner is not None and hasattr(self.owner, "received"):
            self.owner.received(row)
        self.statusBar().showMessage(
            f"已完成：{Path(row['source']).name} · {ARCH[row['arch']]} · {row['latency']:.2f} ms",
            5000,
        )

    def _failed(self, source, message):
        if self.owner is not None and hasattr(self.owner, "failed"):
            self.owner.failed(source, message)

    def _finished(self):
        job, owner = self.job, self.owner
        if owner is not None and hasattr(owner, "done"):
            owner.done(job)
        self.job = None
        self.owner = None
        self._set_status("就绪")
        self._refresh_data_pages()

    def _refresh_data_pages(self):
        for key in ("history", "analytics"):
            page = self.pages.get(key)
            if page is not None:
                page.refresh()

    def set_state(self, text):
        self._set_status(text)

    def _set_status(self, text):
        self.state.setText(f"{text}  ·  {DEVICE}")
        self.statusBar().showMessage(text)

    def alert(self, title, message):
        QMessageBox.warning(self, title, message)

    def detail(self, row, source):
        if row is None:
            self.alert("暂无结果", "该图像尚未完成识别。")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("识别结果详情")
        dialog.resize(930, 650)
        body = QHBoxLayout(dialog)
        body.setContentsMargins(18, 18, 18, 18)
        if row["mode"] == "视频":
            second = row.get("second")
            if second is not None:
                dialog.setWindowTitle(f"识别结果详情 · {Path(source).name} · {timestamp(second)}")
            preview = Preview("无法读取该采样帧")
            if Path(source).is_file():
                frame = read_sample_frame(source, second)
                if frame is not None:
                    preview.set_image(QPixmap.fromImage(frame))
            else:
                preview.placeholder = "未找到原视频，请检查文件路径"
        else:
            preview = Preview("无法预览图像")
            preview.set_image(QPixmap(str(source)))
        body.addWidget(preview, 1)
        result = Results()
        result.show_row(row)
        body.addWidget(result, 1)
        dialog.exec()


__all__ = ["WeatherStudio"]
