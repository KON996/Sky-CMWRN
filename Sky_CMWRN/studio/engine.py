"""Local inference, cancellable jobs and session storage for the desktop client."""
import csv
import json
import math
import os
import sqlite3
import threading
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import cv2
import torch
from PIL import Image
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

try:
    from .. import weather_recognition_system as original
except ImportError:
    import weather_recognition_system as original

ARCH = {"efficientnetv2": "服务端", "mobilenetv3": "边缘端"}
NETWORK = {"efficientnetv2": "EfficientNetV2-S", "mobilenetv3": "MobileNetV3-S"}
RAIN = tuple(original.RAIN_LABELS.values())
LIGHT = tuple(original.NOSKY_LABELS.values())
SKY = tuple(original.SKY_LABELS.values())
DEVICE = original.DEVICE
DATA = Path(os.environ.get("SKY_STUDIO_HOME") or Path.home() / "AppData/Local/SkyWeatherStudio")
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SAMPLES = Path(os.environ.get(
    "SKY_CMWRN_SAMPLE_ROOT",
    Path(__file__).resolve().parents[3] / "data" / "test",
))
EXAMPLES = [p for p in [
    SAMPLES / "WCID/sunny_07643.jpg", SAMPLES / "WCID/rainy_00195.jpg",
    SAMPLES / "WCID/cloudy29.jpg", SAMPLES / "WCID/sunny_05299.jpg",
    SAMPLES / "NSLSD/rainy_07016.jpg", SAMPLES / "WCID/sunny_00177.jpg",
] if p.is_file()]


def timestamp(seconds):
    minutes, s = divmod(int(seconds), 60)
    hours, m = divmod(minutes, 60)
    return f"{hours:02}:{m:02}:{s:02}"


def video_fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if math.isfinite(fps) and 1 <= fps <= 240 else 25


def read_sample_frame(source, second):
    if second is None or not math.isfinite(second) or second < 0:
        return None
    cap = cv2.VideoCapture()
    try:
        if not cap.open(str(source)):
            return None
        # Job.play stores index / fps, not the whole seconds shown in history.
        index = round(second * video_fps(cap))
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            return None
        ok, frame = cap.read()
        if not ok:
            return None
        return QImage(frame.data, frame.shape[1], frame.shape[0],
                      frame.strides[0], QImage.Format_BGR888).copy()
    except cv2.error:
        return None
    finally:
        cap.release()


def percentage(score):
    return f"{score * 100:.1f}%" if score is not None else "—"


def score_text(row):
    return f"{row['ssbi']:.4f}" if row["ssbi"] is not None else "—"


class Records:
    def __init__(self, directory=DATA):
        directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(directory / "records.sqlite")
        self.db.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY, session TEXT, created TEXT, mode TEXT, arch TEXT,
            sky TEXT, rain TEXT, source TEXT, payload TEXT NOT NULL)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS session_idx ON predictions(session)")
        self.db.commit()

    def add(self, row):
        with self.db:
            cur = self.db.execute("INSERT INTO predictions VALUES(NULL,?,?,?,?,?,?,?,?)", (
                row["session"], row["created"], row["mode"], row["arch"], row["sky_label"],
                row["rain_label"], row["source"], json.dumps(row, ensure_ascii=False)))
        row["id"] = cur.lastrowid

    def read(self, filters=None, search=""):
        clauses, args = [], []
        for key in ("session", "mode", "arch", "rain", "sky"):
            value = (filters or {}).get(key)
            if value is not None:
                clauses.append(key + "=?")
                args.append(value)
        for op, key in ((">=", "from"), ("<=", "to")):
            if (filters or {}).get(key):
                clauses.append("substr(created,1,10)" + op + "?")
                args.append(filters[key])
        if search:
            clauses.append("instr(lower(source),lower(?))>0")
            args.append(search)
        sql = "SELECT id,payload FROM predictions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        return [dict(json.loads(text), id=i) for i, text in self.db.execute(sql + " ORDER BY id DESC", args)]

    def sessions(self):
        return self.db.execute("""SELECT session,mode,min(created),source,count(*) FROM predictions
            GROUP BY session ORDER BY max(id) DESC""").fetchall()

    def remove(self, ids):
        with self.db:
            self.db.executemany("DELETE FROM predictions WHERE id=?", [(i,) for i in ids])


def export_rows(path, rows):
    import xlsxwriter
    columns = ["识别时间", "任务类型", "图像或视频来源", "视频时间 (s)", "架构", "主干网络",
               "天空判别", "天空判别置信度", "SSBI", "场景光照状态", "光照置信度", "降雨强度",
               "降雨置信度", "级联推理 (ms)", "整套参数量 (M)", "任务编号"]
    def values(r):
        return [r["created"], r["mode"], r["source"], r["second"], ARCH[r["arch"]],
                NETWORK[r["arch"]], r["sky_label"], r["sky_confidence"], r["ssbi"],
                r["nosky_label"], r["nosky_confidence"], r["rain_label"], r["rain_confidence"],
                r["latency"], r["params"], r["session"]]
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            out = csv.writer(handle)
            out.writerow(columns)
            for row in rows:
                out.writerow(["'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                              else v for v in values(row)])
        return
    with xlsxwriter.Workbook(str(path), {"strings_to_formulas": False, "strings_to_urls": False}) as book:
        sheet = book.add_worksheet("天气识别结果")
        head = book.add_format({"bold": True, "bg_color": "#2156BD", "font_color": "white", "valign": "vcenter"})
        sheet.write_row(0, 0, columns, head)
        sheet.set_row(0, 26)
        sheet.freeze_panes(1, 2)
        sheet.autofilter(0, 0, len(rows), len(columns) - 1)
        for i, width in enumerate([23, 14, 50, 17, 12, 21, 13, 20, 13, 21, 16, 14, 15, 18, 19, 36]):
            fmt = "0.00%" if i in (7, 10, 12) else "0.0000" if i == 8 else "0.00" if i in (3, 13, 14) else None
            sheet.set_column(i, i, width, book.add_format({"num_format": fmt}) if fmt else None)
        for i, row in enumerate(rows, 1):
            sheet.write_row(i, 0, values(row))


class Engine:
    def __init__(self):
        self.pipeline = original.WeatherPipeline()
        self.params = {}
        self.warmed = set()

    def infer(self, source, arch):
        bundle = self.pipeline.get_bundle(arch)
        if arch not in self.params:
            self.params[arch] = sum(p.numel() for model in bundle.values()
                                    for p in model.parameters()) / 1e6
        # PIL accepts seekable streams. Keep captured frames in memory and use the original path pipeline.
        if isinstance(source, Image.Image):
            stream = BytesIO()
            source.save(stream, format="BMP")
            stream.seek(0)
            source = stream
        if arch not in self.warmed:
            self.pipeline.predict(source, arch)
            self.warmed.add(arch)
            if hasattr(source, "seek"):
                source.seek(0)

        def sync():
            if DEVICE.type == "cuda":
                torch.cuda.synchronize(DEVICE)

        def start_timer(*_):
            nonlocal start
            sync()
            start = time.perf_counter()

        start = None
        hook = bundle["sky"].register_forward_pre_hook(start_timer)
        try:
            result = self.pipeline.predict(source, arch)
            sync()
            elapsed = (time.perf_counter() - start) * 1000
        finally:
            hook.remove()
        result.update(latency=elapsed, params=self.params[arch])
        return result


class Job(QThread):
    result = Signal(dict)
    failed = Signal(str, str)
    frame = Signal(QImage, float, float)
    notice = Signal(str)

    def __init__(self, engine, mode, sources, arches, interval=1, demo=False):
        super().__init__()
        self.engine, self.mode, self.sources, self.arches = engine, mode, sources, arches
        self.interval, self.demo = interval, demo
        self.session = uuid4().hex
        self.stop_flag = threading.Event()
        self.paused = threading.Event()
        self.success = self.errors = 0

    def wait_if_paused(self):
        while self.paused.is_set() and not self.stop_flag.wait(.06):
            pass
        return self.stop_flag.is_set()

    def predict(self, image, name, arch, second=None):
        data = self.engine.infer(image, arch)
        data.update(mode=self.mode, created=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    source=str(name), session=self.session, second=second)
        self.success += 1
        self.result.emit(data)

    def run(self):
        if self.mode in ("视频", "摄像头"):
            try:
                self.play()
            except Exception as exc:
                self.errors += 1
                self.failed.emit(str(self.sources[0]), str(exc))
            return
        for source in self.sources:
            for arch in self.arches:
                if self.wait_if_paused():
                    return
                try:
                    self.notice.emit(f"{ARCH[arch]} · {Path(source).name}")
                    self.predict(source, source, arch)
                except Exception as exc:
                    self.errors += 1
                    self.failed.emit(str(source), str(exc))

    def play(self):
        camera = self.mode == "摄像头"
        source = self.sources[0]
        cap = cv2.VideoCapture(source if camera else str(source))
        try:
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头，请检查设备与访问权限。" if camera else "无法打开视频，请检查文件或编码格式。")
            fps = video_fps(cap)
            total = 0 if camera else max(0, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)
            index, next_sample, last_draw = 0, 0, -1
            origin = deadline = time.monotonic()
            while not self.stop_flag.is_set():
                if self.paused.is_set():
                    if self.wait_if_paused():
                        break
                    deadline = time.monotonic()
                ok, bgr = cap.read()
                if not ok:
                    if not index or camera:
                        raise RuntimeError("未能读取画面，请检查输入源。")
                    break
                t = time.monotonic() - origin if camera else index / fps
                sample = t + 1e-6 >= next_sample
                if sample or t - last_draw >= 1 / 30:
                    height, width = bgr.shape[:2]
                    if width > 1100:
                        bgr_small = cv2.resize(bgr, (1100, round(height * 1100 / width)))
                    else:
                        bgr_small = bgr
                    view = QImage(bgr_small.data, bgr_small.shape[1], bgr_small.shape[0],
                                  bgr_small.strides[0], QImage.Format_BGR888)
                    self.frame.emit(view.copy(), t, total)
                    last_draw = t
                if sample:
                    frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    self.predict(frame, f"摄像头 {source}" if camera else source, self.arches[0], t)
                    next_sample = (int((t + 1e-6) / self.interval) + 1) * self.interval
                index += 1
                if not camera:
                    deadline = max(deadline + 1 / fps, time.monotonic())
                    self.stop_flag.wait(max(0, deadline - time.monotonic()))
        finally:
            cap.release()
