from collections import Counter
from datetime import date
from pathlib import Path
import statistics

import cv2
from PySide6.QtCore import Qt, QDate
from PySide6.QtGui import QPixmap, QImage, QColor
from PySide6.QtWidgets import (QWidget, QFrame, QVBoxLayout, QHBoxLayout, QLabel, QFileDialog,
    QMessageBox, QHeaderView, QGridLayout, QProgressBar, QSpinBox, QDialog,
    QLineEdit, QDateEdit, QCheckBox, QAbstractItemView, QSizePolicy, QScrollArea,
    QStyledItemDelegate, QStyle)

from .engine import (ARCH, NETWORK, SKY, RAIN, LIGHT, SUFFIXES, timestamp,
                     score_text, percentage, export_rows)
from .widgets import (ArchSwitch, Results, Preview, Trend, Bar, BLUE, MINT, AMBER, INK, MUTED,
                      panel, box, label, line, button, glyph, table, fill_row, row_values, combo, clear_layout)

IMAGES = "图像文件 (*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp)"
VIDEO = "视频文件 (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.webm)"
COLUMNS = ["架构", "天空判别", "SSBI", "光照状态", "降雨强度", "时延 (ms)"]


def export(owner, rows):
    if not rows:
        QMessageBox.information(owner, "导出结果", "暂无可导出的记录。")
        return
    path, fmt = QFileDialog.getSaveFileName(owner, "导出识别结果", "天气识别结果",
                                            "Excel 工作簿 (*.xlsx);;CSV 文件 (*.csv)")
    if not path:
        return
    path = Path(path)
    if path.suffix.lower() not in (".xlsx", ".csv"):
        path = Path(str(path) + (".csv" if "csv" in fmt else ".xlsx"))
        if path.exists() and QMessageBox.question(owner, "覆盖文件", f"是否覆盖 {path.name}？") != QMessageBox.Yes:
            return
    try:
        export_rows(path, rows)
        owner.window().statusBar().showMessage(f"已导出 {len(rows)} 条记录至 {path}", 8000)
    except Exception as exc:
        QMessageBox.warning(owner, "导出失败", str(exc))


class Page(QWidget):
    def __init__(self, app, title, has_switch=True):
        super().__init__()
        self.app = app
        self.root = box(True, self, 18, (24, 21, 24, 20))
        self.header = box(gap=10)
        self.header.addWidget(label(title, 23, INK, True))
        self.header.addStretch()
        self.root.addLayout(self.header)
        self.inputs = []
        self.rows = []
        if has_switch:
            self.switch = ArchSwitch()
            self.header.addWidget(self.switch)
            self.inputs.append(self.switch)

    def action(self, title, name, slot, kind="plain", tip=None):
        b = button(title, name, slot, kind, tip)
        self.header.addWidget(b)
        self.inputs.append(b)
        return b

    def add_export(self):
        self.export_btn = button("", "download", lambda: export(self, self.rows), tip="导出识别结果")
        self.header.addWidget(self.export_btn)
        self.export_btn.setEnabled(False)

    def start(self, mode, items, demo=False):
        arches = list(ARCH) if mode == "对比" else [self.switch.arch()]
        self.app.launch(self, mode, items, arches, demo=demo)

    def busy(self, value):
        for w in self.inputs:
            w.setEnabled(not value)

    def failed(self, source, msg):
        self.app.alert("识别失败", f"{Path(source).name}\n{msg}")

    def done(self, _):
        self.busy(False)
        self.export_btn.setEnabled(bool(self.rows))


class ImagePage(Page):
    def __init__(self, app, compare=False):
        super().__init__(app, "双架构对比" if compare else "单张图像识别", not compare)
        self.compare = compare
        self.path = None
        self.action("选择图像", "folder-open", self.choose)
        self.run = self.action("开始对比" if compare else "开始识别", "scan-line", self.recognize, "primary")
        self.add_export()
        main = box(gap=18)
        self.root.addLayout(main, 1)
        left = box(True, gap=16)
        main.addLayout(left, 11)
        image, area = panel(gap=10, pad=14)
        left.addWidget(image)
        self.preview = Preview("选择或拖入一张图像", True)
        self.preview.dropped.connect(self.select)
        self.preview.expanded.connect(self.preview.enlarge)
        area.addWidget(self.preview, 1)
        meta = box(gap=8)
        meta.addWidget(glyph("image", MUTED, 17))
        self.name = label("未选择图像", 13, INK, True)
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        meta.addWidget(self.name, 1)
        self.size_text = label("", 12, MUTED)
        meta.addWidget(self.size_text)
        meta.addWidget(button("", "expand", self.preview.enlarge, "flat", "放大预览"))
        area.addLayout(meta)
        if compare:
            right, contents = panel(gap=10, pad=16)
            main.addWidget(right, 10)
            right.setMinimumWidth(420)
            top = box()
            top.addWidget(label("结果对比", 17, INK, True))
            top.addStretch()
            self.compare_state = label("等待对比", 12, MUTED)
            top.addWidget(self.compare_state)
            contents.addLayout(top)
            self.compare_grid = QGridLayout()
            self.compare_grid.setHorizontalSpacing(6)
            self.compare_grid.setVerticalSpacing(9)
            self.cells = {}
            for col, arch in enumerate(ARCH, 1):
                text = label(ARCH[arch], 15, BLUE if col==1 else MINT, True)
                self.compare_grid.addWidget(text, 0, col, Qt.AlignCenter)
                self.compare_grid.addWidget(label(NETWORK[arch], 11, MUTED), 1, col, Qt.AlignCenter)
                self.compare_grid.setColumnStretch(col, 1)
            for n, key in enumerate(["天空判别", "判别置信度", "SSBI", "场景光照", "光照置信度", "降雨强度",
                                      "降雨置信度", "级联时延", "整套参数量"], 2):
                self.compare_grid.addWidget(label(key, 13, MUTED), 2*n-1, 0)
                self.compare_grid.addWidget(line(),2*n-2,0,1,3)
                self.compare_grid.setRowStretch(2*n-1, 1)
                for col, arch in enumerate(ARCH, 1):
                    cell = label("—", 13, INK, True)
                    self.cells[arch, key] = cell
                    self.compare_grid.addWidget(cell, 2*n-1, col, Qt.AlignCenter)
            contents.addLayout(self.compare_grid, 1)
            self.diff = label("", 12, MUTED)
            self.diff.setWordWrap(True)
            contents.addWidget(self.diff)
        else:
            self.results = Results()
            self.results.setMinimumWidth(316)
            main.addWidget(self.results, 6)
            self.switch.changed.connect(self.reset_results)
    def choose(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择图像", self.app.directory, IMAGES)
        if file:
            self.select(file)

    def select(self, file):
        if self.app.owner is self:
            return
        pix = QPixmap(file)
        if pix.isNull():
            self.app.alert("读取失败","无法读取该图像，请确认格式和文件完整性。")
            return
        self.path = Path(file)
        self.app.directory = str(self.path.parent)
        self.preview.set_image(pix)
        self.name.setText(self.path.name)
        self.name.setToolTip(str(self.path))
        self.size_text.setText(f"{pix.width()} × {pix.height()} px")
        self.reset_results()

    def reset_results(self):
        self.rows.clear()
        self.export_btn.setEnabled(False)
        if self.compare:
            for cell in self.cells.values():
                cell.setText("—")
            self.compare_state.setText("等待对比")
            self.diff.setText("")
        else:
            self.results.show_row(None)

    def recognize(self, demo=False):
        if self.path is None:
            self.choose()
        if self.path is None or not self.app.available():
            return
        self.reset_results()
        if self.compare:
            self.compare_state.setText("正在对比")
        else:
            self.results.show_row(None, "正在识别…")
        self.start("对比" if self.compare else "单图", [self.path], demo=demo)

    def received(self, r):
        self.rows.append(r)
        if not self.compare:
            self.results.show_row(r)
            return
        fields = {"天空判别": r["sky_label"], "判别置信度": percentage(r["sky_confidence"]),
                  "SSBI": score_text(r), "场景光照":r["nosky_label"] or "—",
                  "光照置信度":percentage(r["nosky_confidence"]), "降雨强度":r["rain_label"],
                  "降雨置信度":percentage(r["rain_confidence"]), "级联时延":f"{r['latency']:.2f} ms",
                  "整套参数量":f"{r['params']:.2f} M"}
        for key, value in fields.items():
            self.cells[r["arch"],key].setText(value)
        if len(self.rows)==2:
            a,b = self.rows
            info = ["天空判别" + ("一致" if a["has_sky"]==b["has_sky"] else "不同"),
                    "降雨分级" + ("一致" if a["rain_label"]==b["rain_label"] else "不同")]
            if a["has_sky"] and b["has_sky"]:
                info.append(f"SSBI 相差 {abs(a['ssbi']-b['ssbi']):.4f}")
            elif not (a["has_sky"] or b["has_sky"]):
                info.append("光照分类" + ("一致" if a["nosky_label"]==b["nosky_label"] else "不同"))
            self.diff.setText("   ·   ".join(info))

    def done(self, job):
        super().done(job)
        if self.compare:
            self.compare_state.setText("对比完成" if job.success==2 else "对比未完成")
        elif not self.rows:
            self.results.show_row(None, "识别失败")


class QueuePage(Page):
    def controls(self, parent, title):
        self.go = button(title, "play", self.begin, "primary")
        self.pause = button("", "pause", self.toggle, tip="暂停任务")
        self.stop = button("", "square", self.stop_job, tip="停止任务")
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        for b in (self.go, self.pause, self.stop):
            parent.addWidget(b)
        self.inputs.append(self.go)

    def toggle(self):
        job = self.app.job
        if self.app.owner is not self:
            return
        if job.paused.is_set():
            job.paused.clear()
            self.app.set_state("运行中")
            self.pause.setIcon(glyph_icon("pause"))
            self.pause.setToolTip("暂停任务")
        else:
            job.paused.set()
            self.app.set_state("已暂停")
            self.pause.setIcon(glyph_icon("play"))
            self.pause.setToolTip("继续任务")

    def stop_job(self):
        if self.app.owner is self:
            self.app.job.stop_flag.set()
            self.stop.setEnabled(False)
            self.pause.setEnabled(False)
            self.app.set_state("正在停止")

    def busy(self, flag):
        super().busy(flag)
        self.pause.setEnabled(flag)
        self.stop.setEnabled(flag)
        self.pause.setIcon(glyph_icon("pause"))
        self.pause.setToolTip("暂停任务")
        self.export_btn.setEnabled(not flag and bool(self.rows))


def glyph_icon(name):
    from .widgets import icon
    return icon(name, "#455c76")


class BatchRowDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        # Keep row selection and keyboard navigation without a cell focus frame.
        option.state &= ~QStyle.StateFlag.State_HasFocus


class Batch(QueuePage):
    def __init__(self, app):
        super().__init__(app, "批量图像识别")
        self.action("添加图像","images",self.files)
        self.action("导入文件夹","folder-plus",self.folder)
        self.add_export()
        surface, l = panel(pad=16)
        self.root.addWidget(surface,1)
        self.paths = []
        self.indices = {}
        bar = box()
        self.count = label("图像队列 · 0",16,INK,True)
        bar.addWidget(self.count)
        bar.addStretch()
        self.clear = button("清空","trash-2",self.reset,"flat")
        bar.addWidget(self.clear)
        self.inputs.append(self.clear)
        self.controls(bar,"开始识别")
        l.addLayout(bar)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setRange(0,1)
        self.bar.setValue(0)
        l.addWidget(self.bar)
        self.list = table(["图像名称"]+COLUMNS+["状态"])
        self.list.setItemDelegate(BatchRowDelegate(self.list))
        self.list.horizontalHeader().setMinimumSectionSize(58)
        for col,width in enumerate((150,65,83,78,120,80,90,78)):
            self.list.setColumnWidth(col,width)
        self.list.cellDoubleClicked.connect(self.inspect)
        l.addWidget(self.list,1)
        self.info = label("暂无任务",13,MUTED)
        l.addWidget(self.info)

    def files(self):
        values,_ = QFileDialog.getOpenFileNames(self, "添加图像", self.app.directory, IMAGES)
        self.add([Path(v) for v in values])

    def folder(self):
        name = QFileDialog.getExistingDirectory(self,"导入文件夹",self.app.directory)
        if name:
            files = sorted(p for p in Path(name).rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
            if not files:
                self.app.alert("文件夹为空", "没有找到支持的图像。")
            self.add(files)

    def add(self, items):
        if not items:
            return
        self.app.directory = str(items[0].parent)
        self.paths = list(dict.fromkeys(self.paths+items))
        self.prepare()

    def reset(self):
        self.paths = []
        self.prepare()

    def prepare(self):
        self.rows.clear()
        self.indices = {str(p):i for i,p in enumerate(self.paths)}
        self.list.setRowCount(len(self.paths))
        self.export_btn.setEnabled(False)
        for i,path in enumerate(self.paths):
            fill_row(self.list,i,[path.name]+["—"]*6+["待识别"])
            self.list.item(i,0).setToolTip(str(path))
        self.bar.setRange(0,max(1,len(self.paths)))
        self.bar.setValue(0)
        self.info.setText("等待开始" if self.paths else "暂无任务")
        self.count.setText(f"图像队列 · {len(self.paths)}")

    def begin(self):
        if not self.app.available():
            return
        if not self.paths:
            self.files()
        if self.paths:
            self.prepare()
            self.start("批量", self.paths.copy())

    def inspect(self, i, _):
        file = self.paths[i]
        row = next((r for r in self.rows if r["source"]==str(file)), None)
        self.app.detail(row, str(file))

    def progress(self):
        self.bar.setValue(self.bar.value()+1)
        self.info.setText(f"已处理 {self.bar.value()} / {len(self.paths)}     成功 {len(self.rows)}     失败 {self.bar.value()-len(self.rows)}")

    def received(self, r):
        self.rows.append(r)
        i = self.indices[r["source"]]
        fill_row(self.list,i,[self.paths[i].name]+row_values(r)+["完成"])
        self.list.item(i,0).setToolTip(r["source"])
        self.list.item(i,7).setForeground(QColor(MINT))
        self.list.scrollToItem(self.list.item(i,0))
        self.progress()

    def failed(self, source, msg):
        cell = self.list.item(self.indices[source],7)
        cell.setText("失败")
        cell.setToolTip(msg)
        cell.setForeground(QColor("#c54536"))
        self.progress()

    def done(self, job):
        super().done(job)
        if job.stop_flag.is_set():
            for i in range(self.bar.value(),len(self.paths)):
                self.list.item(i,7).setText("已停止")
            self.info.setText("已停止    "+self.info.text())


class Video(QueuePage):
    def __init__(self, app):
        super().__init__(app, "视频天气识别")
        self.action("打开视频", "folder-open", self.open_file)
        self.action("摄像头","camera",self.camera)
        self.add_export()
        self.source = None
        content = box(gap=16)
        self.root.addLayout(content,1)
        left = box(True,gap=12)
        content.addLayout(left, 10)
        frame, area = panel(gap=8,pad=12)
        self.preview = Preview("未选择视频源")
        area.addWidget(self.preview,1)
        left.addWidget(frame, 3)
        info = box()
        self.file_label = label("视频源",13,INK,True)
        self.file_label.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        info.addWidget(self.file_label,1)
        self.time = label("00:00:00",12,MUTED)
        info.addWidget(self.time)
        area.addLayout(info)
        bar = box(gap=6)
        bar.addWidget(label("采样间隔",13,MUTED))
        self.interval = QSpinBox()
        self.interval.setRange(1,600)
        self.interval.setSuffix(" 秒")
        self.interval.setValue(3)
        bar.addWidget(self.interval)
        self.inputs.append(self.interval)
        bar.addStretch()
        self.controls(bar, "播放识别")
        area.addLayout(bar)
        chart, chart_l = panel(pad=12,gap=4)
        self.amount = label("采样趋势 · 0 帧",14,INK,True)
        chart_l.addWidget(self.amount)
        self.trend = Trend()
        chart_l.addWidget(self.trend,1)
        left.addWidget(chart,2)
        self.results = Results()
        self.results.setMinimumWidth(315)
        content.addWidget(self.results,6)

    def open_file(self):
        name,_ = QFileDialog.getOpenFileName(self,"打开视频",self.app.directory,VIDEO)
        if name:
            self.app.directory = str(Path(name).parent)
            self.set_video(name)

    def set_video(self,name):
        cap = cv2.VideoCapture(str(name))
        try:
            ok, image = cap.read()
        finally:
            cap.release()
        if not ok:
            self.app.alert("打开失败", "无法读取视频，请检查文件或编码格式。")
            return
        self.source = str(name)
        self.reset()
        self.preview.set_image(QPixmap.fromImage(QImage(image.data,image.shape[1],image.shape[0],
                                                     image.strides[0],QImage.Format_BGR888).copy()))
        self.file_label.setText(Path(name).name)
        self.file_label.setToolTip(str(name))

    def camera(self):
        from PySide6.QtWidgets import QInputDialog
        n,ok=QInputDialog.getInt(self,"选择摄像头","设备编号",0,0,32)
        if ok:
            self.source = n
            self.reset()
            self.file_label.setText(f"摄像头 {n}")
            self.preview.set_image(QPixmap())
            self.preview.placeholder = "摄像头待启动"

    def reset(self):
        self.rows.clear()
        self.amount.setText("采样趋势 · 0 帧")
        self.trend.set_rows([])
        self.results.show_row(None)
        self.export_btn.setEnabled(False)
        self.time.setText("00:00:00")

    def begin(self):
        if not self.app.available():
            return
        if self.source is None:
            self.open_file()
        if self.source is not None:
            self.reset()
            mode = "摄像头" if isinstance(self.source,int) else "视频"
            self.app.launch(self,mode,[self.source],[self.switch.arch()],interval=self.interval.value())

    def show_frame(self,image,t,total):
        self.preview.set_image(QPixmap.fromImage(image))
        self.time.setText(timestamp(t) + (f" / {timestamp(total)}" if total>0 else ""))

    def received(self,r):
        self.rows.append(r)
        self.results.show_row(r)
        self.amount.setText(f"采样趋势 · {len(self.rows)} 帧")
        self.trend.set_rows(self.rows[-120:])
