from collections import Counter
from pathlib import Path
from statistics import mean

from PySide6.QtCore import Qt, QDate, QTimer
from PySide6.QtWidgets import (QCheckBox, QDateEdit, QGridLayout, QLineEdit, QMessageBox,
                               QHeaderView, QWidget, QScrollArea)
from .engine import ARCH, RAIN, SKY, LIGHT, timestamp
from .pages import COLUMNS, Page, export
from .widgets import (BLUE, MINT, AMBER, MUTED, INK, Trend, Bar, label, combo, table,
                      fill_row, row_values, button, box, panel, line, clear_layout)


def choice(title, values):
    return combo([(title,None)]+[(item,item) for item in values])


def session_name(entry):
    _,mode,created,source,count = entry
    suffix = Path(source).name if mode != "批量" else f"{count} 张"
    return f"{created[5:]}  ·  {mode}  ·  {suffix[:20]}"


class History(Page):
    def __init__(self, app):
        super().__init__(app,"历史记录",False)
        self.delete = self.action("删除所选","trash-2",self.remove)
        self.action("导出筛选结果","download",lambda: export(self,self.rows),"primary")
        surface, area = panel(pad=16)
        self.root.addWidget(surface,1)
        filters = box(gap=8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索文件名或路径")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(125)
        filters.addWidget(self.search,1)
        self.filters = {
            "mode":choice("全部任务",["单图","对比","批量","视频","摄像头"]),
            "arch":combo([("全部架构",None)]+[(v,k) for k,v in ARCH.items()]),
            "sky":choice("全部场景",SKY),
            "rain":choice("全部降雨",RAIN)}
        for obj in self.filters.values():
            filters.addWidget(obj)
            obj.currentIndexChanged.connect(self.refresh)
        filters.addWidget(button("","refresh-cw",self.reset,"plain","重置筛选"))
        area.addLayout(filters)
        datebar=box(gap=8)
        self.use_date=QCheckBox("按日期")
        datebar.addWidget(self.use_date)
        today=QDate.currentDate()
        self.start_date=QDateEdit(today.addDays(-6))
        self.end_date=QDateEdit(today)
        for ctl in (self.start_date,self.end_date):
            ctl.setCalendarPopup(True)
            ctl.setDisplayFormat("yyyy-MM-dd")
            ctl.setEnabled(False)
            self.use_date.toggled.connect(ctl.setEnabled)
            ctl.dateChanged.connect(self.refresh)
            datebar.addWidget(ctl)
            if ctl==self.start_date:
                datebar.addWidget(label("至",13,MUTED))
        self.use_date.toggled.connect(self.refresh)
        datebar.addStretch()
        self.detail_btn=button("查看详情","expand",self.view)
        datebar.addWidget(self.detail_btn)
        area.addLayout(datebar)
        self.list=table(["识别时间","来源","类型"]+COLUMNS,1,True)
        for i,width in enumerate((151,145,68,64,79,72,117,77,87)):
            self.list.setColumnWidth(i,width)
        self.list.cellDoubleClicked.connect(lambda *_:self.view())
        self.list.itemSelectionChanged.connect(self.selection)
        area.addWidget(self.list,1)
        nav=box()
        self.count=label("",13,MUTED)
        nav.addWidget(self.count)
        nav.addStretch()
        self.prev=button("","chevron-left",lambda:self.turn(-1),tip="上一页")
        self.next=button("","chevron-right",lambda:self.turn(1),tip="下一页")
        self.counter=label("")
        for obj in (self.prev,self.counter,self.next):
            nav.addWidget(obj)
        area.addLayout(nav)
        self.timer=QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        self.search.textChanged.connect(lambda _:self.timer.start(220))
        self.page=0
        self.refresh()

    def reset(self):
        self.search.clear()
        for ctl in self.filters.values():
            ctl.setCurrentIndex(0)
        self.use_date.setChecked(False)
        self.refresh()

    def refresh(self):
        args={k:v.currentData() for k,v in self.filters.items()}
        if self.use_date.isChecked():
            args.update({"from":self.start_date.date().toString(Qt.ISODate),
                         "to":self.end_date.date().toString(Qt.ISODate)})
        self.rows=self.app.store.read(args,self.search.text().strip())
        self.page=0
        self.turn(0)

    def turn(self,delta):
        n=max(1,(len(self.rows)+99)//100)
        self.page=min(n-1,max(0,self.page+delta))
        self.visible=self.rows[self.page*100:self.page*100+100]
        self.list.clearSelection()
        self.list.setRowCount(len(self.visible))
        for i,row in enumerate(self.visible):
            src=Path(row["source"]).name
            if row["second"] is not None:
                src+=" · "+timestamp(row["second"])
            fill_row(self.list,i,[row["created"],src,row["mode"]]+row_values(row))
            self.list.item(i,1).setToolTip(row["source"])
        self.list.scrollToTop()
        self.prev.setEnabled(self.page>0)
        self.next.setEnabled(self.page<n-1)
        self.counter.setText(f"{self.page+1} / {n}")
        self.selection()

    def selection(self):
        num=len(self.list.selectionModel().selectedRows())
        self.count.setText(f"共 {len(self.rows)} 条记录    已选择 {num} 条")
        self.delete.setEnabled(num>0)
        self.detail_btn.setEnabled(num==1)

    def view(self):
        if self.list.selectionModel().selectedRows():
            r=self.visible[self.list.currentRow()]
            self.app.detail(r,r["source"])

    def remove(self):
        ids=[self.visible[index.row()]["id"] for index in self.list.selectionModel().selectedRows()]
        if ids and QMessageBox.question(self,"删除识别记录",f"确认删除这 {len(ids)} 条记录？原始文件将保留。",
                                        QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes:
            self.app.store.remove(ids)
            self.refresh()


class Analytics(Page):
    def __init__(self,app):
        super().__init__(app,"统计分析",False)
        self.scope=combo([("全部任务",None)])
        self.scope.setMaximumWidth(345)
        self.arch=combo([("全部架构",None)]+[(v,k) for k,v in ARCH.items()])
        self.header.addWidget(self.scope)
        self.header.addWidget(self.arch)
        self.action("","refresh-cw",self.refresh,tip="刷新统计")
        self.add_export()
        self.scroll=QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.sheet=QWidget()
        self.sheet.setObjectName("sheet")
        self.scroll.setWidget(self.sheet)
        self.content=box(True,self.sheet,gap=14)
        self.root.addWidget(self.scroll,1)
        self.scope.currentIndexChanged.connect(self.draw)
        self.arch.currentIndexChanged.connect(self.draw)
        self.refresh()

    def refresh(self):
        selected=self.scope.currentData()
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.addItem("全部任务",None)
        for entry in self.app.store.sessions():
            self.scope.addItem(session_name(entry),entry[0])
        self.scope.setCurrentIndex(max(0,self.scope.findData(selected)) if selected else 0)
        self.scope.blockSignals(False)
        self.draw()

    def draw(self):
        self.rows=self.app.store.read({"session":self.scope.currentData(),"arch":self.arch.currentData()})[::-1]
        self.export_btn.setEnabled(bool(self.rows))
        clear_layout(self.content)
        if not self.rows:
            self.content.addStretch()
            self.content.addWidget(label("暂无符合条件的识别记录",16,MUTED),0,Qt.AlignCenter)
            self.content.addStretch()
            return
        sky_count=sum(r["has_sky"] for r in self.rows)
        summary,l=panel(False,gap=18,pad=16)
        for title,value,color in [
            ("识别记录",str(len(self.rows)),INK),("有天空",str(sky_count),BLUE),
            ("无天空",str(len(self.rows)-sky_count),MUTED),
            ("平均级联时延",f"{mean(r['latency'] for r in self.rows):.2f} ms",MINT)]:
            item=box(True,gap=4)
            item.addWidget(label(title,13,MUTED))
            item.addWidget(label(value,21,color,True))
            l.addLayout(item,1)
        self.content.addWidget(summary)
        if self.scope.currentData() and self.rows[0]["second"] is not None:
            section,area=panel(pad=14,gap=4)
            area.addWidget(label("SSBI 与降雨强度变化",15,INK,True))
            trend=Trend()
            trend.set_rows(self.rows)
            area.addWidget(trend)
            self.content.addWidget(section)
        grid=QGridLayout()
        grid.setSpacing(14)
        self.content.addLayout(grid)
        for idx,(key,title,categories,color) in enumerate([
                ("sky_label","天空可见性",SKY,BLUE),("rain_label","降雨强度",RAIN,MINT),
                ("ssbi","SSBI 分布",None,"#6079b5"),("nosky_label","无天空场景光照",LIGHT,AMBER)]):
            values=[r[key] for r in self.rows if r[key] is not None]
            if key=="ssbi":
                from bisect import bisect_right
                categories=["[−1, −0.6)","[−0.6, −0.3)","[−0.3, 0)","[0, 0.3)","[0.3, 0.6)","[0.6, 1]"]
                def bucket(v):
                    if v < -1 or v > 1:
                        return "超出标注范围"
                    return categories[bisect_right([-.6,-.3,0,.3,.6],v)]
                values=[bucket(v) for v in values]
                if "超出标注范围" in values:
                    categories.append("超出标注范围")
            counts=Counter(values)
            chart,body=panel(gap=11,pad=16)
            head=box()
            head.addWidget(label(title,15,INK,True))
            head.addStretch()
            head.addWidget(label(f"{len(values)} 条",12,MUTED))
            body.addLayout(head)
            body.addWidget(line())
            for category in categories:
                amount=counts[category]
                ratio=amount/max(1,len(values))
                row=box(gap=7)
                key_label=label(category,12,MUTED)
                key_label.setFixedWidth(97)
                row.addWidget(key_label)
                row.addWidget(Bar(ratio,color),1)
                count=label(f"{amount}  ·  {ratio:.1%}",12,INK)
                count.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
                count.setFixedWidth(103)
                row.addWidget(count)
                body.addLayout(row)
            body.addStretch()
            grid.addWidget(chart,idx//2,idx%2)
        self.content.addStretch()
