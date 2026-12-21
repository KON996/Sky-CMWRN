import importlib.util
import sys
import threading
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import ttk

import torch
import torchvision
from PIL import Image, ImageOps, ImageTk
from torchvision import transforms


APP_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RECOMMENDED_PYTHON = r"D:\Software\Anaconda\envs\efficientnet\python.exe"

ARCHITECTURES = {
    "efficientnetv2": {
        "label": "EfficientNetV2 高性能服务端架构",
        "description": "精度优先的服务端组合模型，适合高性能识别场景。",
        "sky_dir": APP_DIR / "efficientnetv2" / "sky",
        "weather_dir": APP_DIR / "efficientnetv2" / "weather",
        "nosky_dir": APP_DIR / "efficientnetv2" / "nosky_weather",
        "sky_weight": APP_DIR / "efficientnetv2" / "sky" / "sky_best_model.pth",
        "weather_reg_weight": APP_DIR / "efficientnetv2" / "weather" / "best_regression_model.pth",
        "weather_cls_weight": APP_DIR / "efficientnetv2" / "weather" / "best_classification_model.pth",
        "nosky_weight": APP_DIR / "efficientnetv2" / "nosky_weather" / "efficientnetv2_cbam_best.pth",
    },
    "mobilenetv3": {
        "label": "MobileNetV3 轻量边缘设备架构",
        "description": "参数量更低的轻量组合模型，适合边缘设备部署。",
        "sky_dir": APP_DIR / "mobilenetv3" / "sky",
        "weather_dir": APP_DIR / "mobilenetv3" / "weather",
        "nosky_dir": APP_DIR / "mobilenetv3" / "nosky_weather",
        "sky_weight": APP_DIR / "mobilenetv3" / "sky" / "sky_best_model.pth",
        "weather_weight": APP_DIR / "mobilenetv3" / "weather" / "sunandrainy_best_model.pth",
        "nosky_weight": APP_DIR / "mobilenetv3" / "nosky_weather" / "mobilenetv3_cbam_best.pth",
    },
}

SKY_LABELS = {
    0: "无天空",
    1: "有天空",
}

RAIN_LABELS = {
    0: "无雨",
    1: "中小雨",
    2: "大雨",
}

NOSKY_LABELS = {
    0: "日照明显",
    1: "无直射、非灰暗",
    2: "场景灰暗",
}

SKY_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4652, 0.4709, 0.4592], std=[0.2219, 0.2152, 0.2203]),
])

WEATHER_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@contextmanager
def temporary_sys_path(path):
    path = str(path)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        try:
            sys.path.remove(path)
        except ValueError:
            pass


def import_module_from_path(module_name, file_path):
    file_path = Path(file_path)
    with temporary_sys_path(file_path.parent):
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def load_state_dict(model, weight_path):
    weight_path = Path(weight_path)
    if not weight_path.exists():
        raise FileNotFoundError(f"权重文件不存在：{weight_path}")

    checkpoint = torch.load(str(weight_path), map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()


def softmax_prediction(logits):
    probs = torch.softmax(logits, dim=1)[0]
    pred = int(torch.argmax(probs).item())
    conf = float(probs[pred].item())
    return pred, conf, [float(x) for x in probs.detach().cpu().tolist()]


def image_tensor(image, transform):
    return transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)


class WeatherPipeline:
    def __init__(self):
        self.cache = {}

    def get_bundle(self, arch):
        if arch not in self.cache:
            self.cache[arch] = self._load_bundle(arch)
        return self.cache[arch]

    def _load_bundle(self, arch):
        cfg = ARCHITECTURES[arch]
        with redirect_stdout(StringIO()):
            if arch == "efficientnetv2":
                sky_module = import_module_from_path(
                    "efficient_sky_model",
                    cfg["sky_dir"] / "sky_Efficientnetv2_net.py",
                )
                weather_module = import_module_from_path(
                    "efficient_weather_model",
                    cfg["weather_dir"] / "EfficientNetV2Withattention.py",
                )
                nosky_module = import_module_from_path(
                    "efficient_nosky_model",
                    cfg["nosky_dir"] / "EfficientNetV2_CBAM.py",
                )

                sky_model = sky_module.EfficientNetV2SkyClassifier(pretrained=False)
                reg_model = weather_module.EfficientNetV2RegressionWithAttention(pretrained=False)
                rain_model = weather_module.EfficientNetV2ClassificationWithAttention(
                    num_classes=3,
                    pretrained=False,
                )
                nosky_model = nosky_module.get_model(pretrained=False)

                load_state_dict(sky_model, cfg["sky_weight"])
                load_state_dict(reg_model, cfg["weather_reg_weight"])
                load_state_dict(rain_model, cfg["weather_cls_weight"])
                load_state_dict(nosky_model, cfg["nosky_weight"])

                return {
                    "sky": sky_model,
                    "ssbi": reg_model,
                    "rain": rain_model,
                    "nosky": nosky_model,
                }

            sky_module = import_module_from_path(
                "mobile_sky_model",
                cfg["sky_dir"] / "sky_Mobilenet_net.py",
            )
            weather_module = import_module_from_path(
                "mobile_weather_model",
                cfg["weather_dir"] / "Moretask_Mobile.py",
            )
            nosky_module = import_module_from_path(
                "mobile_nosky_model",
                cfg["nosky_dir"] / "MobileNetV3_CBAM.py",
            )

            sky_model = sky_module.MobileNetV3SkyClassifier(pretrained=False)
            weather_model = weather_module.WeatherMobileNetV3(pretrained=False, num_unshared_blocks=3)
            nosky_model = nosky_module.get_model(pretrained=False)

            load_state_dict(sky_model, cfg["sky_weight"])
            load_state_dict(weather_model, cfg["weather_weight"])
            load_state_dict(nosky_model, cfg["nosky_weight"])

            return {
                "sky": sky_model,
                "weather": weather_model,
                "nosky": nosky_model,
            }

    def predict(self, image_path, arch):
        bundle = self.get_bundle(arch)
        image = Image.open(image_path).convert("RGB")
        sky_input = image_tensor(image, SKY_TRANSFORM)
        weather_input = image_tensor(image, WEATHER_TRANSFORM)

        with torch.no_grad():
            sky_logits = bundle["sky"](sky_input)
            sky_pred, sky_conf, sky_probs = softmax_prediction(sky_logits)
            has_sky = sky_pred == 1

            result = {
                "arch": arch,
                "has_sky": has_sky,
                "sky_label": SKY_LABELS[sky_pred],
                "sky_confidence": sky_conf,
                "sky_probs": sky_probs,
                "ssbi": None,
                "rain_label": None,
                "rain_confidence": None,
                "rain_probs": None,
                "nosky_label": None,
                "nosky_confidence": None,
                "nosky_probs": None,
            }

            if arch == "efficientnetv2":
                rain_logits = bundle["rain"](weather_input)
                rain_pred, rain_conf, rain_probs = softmax_prediction(rain_logits)
                result.update({
                    "rain_label": RAIN_LABELS[rain_pred],
                    "rain_confidence": rain_conf,
                    "rain_probs": rain_probs,
                })

                if has_sky:
                    ssbi = bundle["ssbi"](weather_input)
                    result["ssbi"] = float(ssbi.detach().cpu().reshape(-1)[0].item())
                else:
                    nosky_logits = bundle["nosky"](weather_input)
                    nosky_pred, nosky_conf, nosky_probs = softmax_prediction(nosky_logits)
                    result.update({
                        "nosky_label": NOSKY_LABELS[nosky_pred],
                        "nosky_confidence": nosky_conf,
                        "nosky_probs": nosky_probs,
                    })
                return result

            sunny_out, rain_logits = bundle["weather"](weather_input, run_sunny=has_sky)
            rain_pred, rain_conf, rain_probs = softmax_prediction(rain_logits)
            result.update({
                "rain_label": RAIN_LABELS[rain_pred],
                "rain_confidence": rain_conf,
                "rain_probs": rain_probs,
            })

            if has_sky:
                result["ssbi"] = float(sunny_out.detach().cpu().reshape(-1)[0].item())
            else:
                nosky_logits = bundle["nosky"](weather_input)
                nosky_pred, nosky_conf, nosky_probs = softmax_prediction(nosky_logits)
                result.update({
                    "nosky_label": NOSKY_LABELS[nosky_pred],
                    "nosky_confidence": nosky_conf,
                    "nosky_probs": nosky_probs,
                })
            return result


class WeatherRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("基于视觉线索的细粒度天气识别系统")
        self.geometry("1360x800")
        self.minsize(1180, 720)

        self.pipeline = WeatherPipeline()
        self.image_path = None
        self.preview_image = None
        self.preview_width = 540
        self.preview_height = 540
        self.arch_var = tk.StringVar(value="efficientnetv2")
        self.status_var = tk.StringVar(value=f"就绪 · 运行设备：{DEVICE}")

        self._configure_style()
        self._build_layout()
        self._set_arch_description()

    def _configure_style(self):
        self.configure(bg="#eef2f7")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Root.TFrame", background="#eef2f7")
        style.configure("Card.TFrame", background="#ffffff", relief="flat")
        style.configure("Title.TLabel", background="#eef2f7", foreground="#0f172a", font=("Microsoft YaHei UI", 20, "bold"))
        style.configure("Subtitle.TLabel", background="#eef2f7", foreground="#475569", font=("Microsoft YaHei UI", 10))
        style.configure("CardTitle.TLabel", background="#ffffff", foreground="#111827", font=("Microsoft YaHei UI", 12, "bold"))
        style.configure("Body.TLabel", background="#ffffff", foreground="#334155", font=("Microsoft YaHei UI", 10))
        style.configure("Metric.TLabel", background="#ffffff", foreground="#0f172a", font=("Microsoft YaHei UI", 14, "bold"))
        style.configure("Muted.TLabel", background="#ffffff", foreground="#64748b", font=("Microsoft YaHei UI", 9))
        style.configure("ResultHint.TLabel", background="#ffffff", foreground="#64748b", font=("Microsoft YaHei UI", 9))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=(16, 8))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=(12, 7))
        style.configure("TRadiobutton", background="#ffffff", foreground="#334155", font=("Microsoft YaHei UI", 10))
        style.configure("Horizontal.TProgressbar", troughcolor="#e2e8f0", background="#2563eb", thickness=9)

    def _build_layout(self):
        header = ttk.Frame(self, style="Root.TFrame")
        header.pack(fill="x", padx=28, pady=(24, 16))

        ttk.Label(header, text="基于视觉线索的细粒度天气识别系统", style="Title.TLabel").pack(anchor="w")

        main = ttk.Frame(self, style="Root.TFrame")
        main.pack(fill="both", expand=True, padx=28, pady=(0, 20))
        main.columnconfigure(0, weight=5, minsize=600)
        main.columnconfigure(1, weight=7, minsize=580)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main, style="Card.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        ttk.Label(left, text="图像输入", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", padx=22, pady=(20, 10))
        self.preview_canvas = tk.Canvas(
            left,
            width=self.preview_width,
            height=self.preview_height,
            bg="#f8fafc",
            highlightthickness=0,
        )
        self.preview_canvas.grid(row=1, column=0, sticky="n", padx=22, pady=(0, 14))
        self.preview_canvas.create_text(
            self.preview_width // 2,
            self.preview_height // 2,
            text="请选择一张待识别图片",
            fill="#64748b",
            font=("Microsoft YaHei UI", 12),
        )

        image_actions = ttk.Frame(left, style="Card.TFrame")
        image_actions.grid(row=2, column=0, sticky="ew", padx=22, pady=(0, 22))
        image_actions.columnconfigure(0, weight=1)
        ttk.Button(image_actions, text="上传图片", style="Accent.TButton", command=self.choose_image).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(image_actions, text="开始识别", style="Accent.TButton", command=self.run_prediction).grid(row=0, column=1, sticky="ew")

        right = ttk.Frame(main, style="Root.TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        arch_card = ttk.Frame(right, style="Card.TFrame")
        arch_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        arch_card.columnconfigure(0, weight=1)
        ttk.Label(arch_card, text="模型架构", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", padx=22, pady=(18, 8))

        ttk.Radiobutton(
            arch_card,
            text="EfficientNetV2 高性能服务端架构",
            value="efficientnetv2",
            variable=self.arch_var,
            command=self._set_arch_description,
        ).grid(row=1, column=0, sticky="w", padx=22, pady=(2, 2))
        ttk.Radiobutton(
            arch_card,
            text="MobileNetV3 轻量边缘设备架构",
            value="mobilenetv3",
            variable=self.arch_var,
            command=self._set_arch_description,
        ).grid(row=2, column=0, sticky="w", padx=22, pady=(2, 8))
        self.arch_desc = ttk.Label(arch_card, text="", style="Muted.TLabel", wraplength=500)
        self.arch_desc.grid(row=3, column=0, sticky="ew", padx=22, pady=(0, 18))

        result_card = ttk.Frame(right, style="Card.TFrame")
        result_card.grid(row=1, column=0, sticky="nsew")
        result_card.columnconfigure(0, weight=1)

        ttk.Label(result_card, text="识别结果", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", padx=22, pady=(18, 8))
        self.result_canvas = tk.Canvas(result_card, bg="#ffffff", highlightthickness=0)
        self.result_scrollbar = ttk.Scrollbar(result_card, orient="vertical", command=self.result_canvas.yview)
        self.result_canvas.configure(yscrollcommand=self.result_scrollbar.set)
        self.result_canvas.grid(row=1, column=0, sticky="nsew", padx=(22, 0), pady=(0, 18))
        self.result_scrollbar.grid(row=1, column=1, sticky="ns", padx=(6, 18), pady=(0, 18))
        self.result_frame = ttk.Frame(self.result_canvas, style="Card.TFrame")
        self.result_window = self.result_canvas.create_window((0, 0), window=self.result_frame, anchor="nw")
        self.result_frame.bind(
            "<Configure>",
            lambda event: self.result_canvas.configure(scrollregion=self.result_canvas.bbox("all")),
        )
        self.result_canvas.bind(
            "<Configure>",
            lambda event: self.result_canvas.itemconfigure(self.result_window, width=event.width),
        )
        result_card.rowconfigure(1, weight=1)
        self._show_empty_result()

        status = ttk.Frame(self, style="Root.TFrame")
        status.pack(fill="x", padx=28, pady=(0, 18))
        ttk.Label(status, textvariable=self.status_var, style="Subtitle.TLabel").pack(side="left", anchor="w")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=240)

    def _set_arch_description(self):
        cfg = ARCHITECTURES[self.arch_var.get()]
        self.arch_desc.configure(text=cfg["description"])

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="选择待识别图片",
            filetypes=[
                ("Image Files", "*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        self.image_path = Path(path)
        self._show_preview(self.image_path)
        self.status_var.set(f"已选择图片：{self.image_path}")
        self._show_empty_result()

    def _show_preview(self, path):
        with Image.open(path) as image:
            preview = ImageOps.fit(
                image.convert("RGB"),
                (self.preview_width, self.preview_height),
                method=Image.Resampling.LANCZOS,
            )
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(
            self.preview_width // 2,
            self.preview_height // 2,
            image=self.preview_image,
            anchor="center",
        )

    def run_prediction(self):
        if self.image_path is None:
            messagebox.showwarning("缺少图片", "请先上传一张图片。")
            return

        self.status_var.set("正在加载模型并识别，请稍候...")
        self._set_busy_state(True)
        thread = threading.Thread(target=self._predict_in_thread, daemon=True)
        thread.start()

    def _predict_in_thread(self):
        try:
            result = self.pipeline.predict(self.image_path, self.arch_var.get())
        except Exception as exc:
            self.after(0, lambda error=exc: self._handle_error(error))
            return
        self.after(0, lambda prediction=result: self._render_result(prediction))

    def _handle_error(self, exc):
        self._set_busy_state(False)
        self.status_var.set("识别失败")
        detail = str(exc)
        if "efficientnet_v2_s" in detail or "Weights" in detail:
            detail = (
                f"{detail}\n\n"
                "当前 Python 环境的 torch/torchvision 版本不兼容这些模型。\n"
                f"当前 torchvision 版本：{torchvision.__version__}\n"
                f"建议在 IDEA 运行配置中把 Python interpreter 改为：\n{RECOMMENDED_PYTHON}"
            )
        messagebox.showerror("识别失败", detail)

    def _set_busy_state(self, busy):
        cursor = "watch" if busy else ""
        self.configure(cursor=cursor)
        for child in self.winfo_children():
            child.configure(cursor=cursor)
        if busy:
            self.progress.pack(side="right", padx=(16, 0))
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.pack_forget()

    def _clear_result_frame(self):
        for child in self.result_frame.winfo_children():
            child.destroy()

    def _show_empty_result(self):
        self._clear_result_frame()
        empty = tk.Frame(self.result_frame, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1, bd=0)
        empty.pack(fill="x", pady=(0, 12))
        tk.Label(
            empty,
            text="等待识别",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Microsoft YaHei UI", 15, "bold"),
        ).pack(anchor="w", padx=16, pady=(16, 4))
        tk.Label(
            empty,
            text="上传图片并点击“开始识别”后，这里会展示天空判别、降雨强度及 SSBI 或场景光照状态。",
            bg="#f8fafc",
            fg="#64748b",
            font=("Microsoft YaHei UI", 10),
            wraplength=500,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 16))
        self.result_canvas.yview_moveto(0)

    def _render_result(self, result):
        self._set_busy_state(False)
        self._clear_result_frame()

        self._add_metric(
            "天空判别",
            result["sky_label"],
            f"最高概率 {result['sky_confidence'] * 100:.2f}%",
            rows=[
                ("无天空", result["sky_probs"][0]),
                ("有天空", result["sky_probs"][1]),
            ],
        )

        if result["has_sky"]:
            self._add_metric(
                "SSBI 指标",
                f"{result['ssbi']:.4f}",
                "仅在判定有天空时运行 SSBI 回归分支。",
                accent="#7c3aed",
            )
        else:
            self._add_metric(
                "场景光照状态",
                result["nosky_label"],
                f"最高概率 {result['nosky_confidence'] * 100:.2f}%",
                rows=[
                    (label, result["nosky_probs"][index])
                    for index, label in NOSKY_LABELS.items()
                ],
                accent="#0891b2",
            )

        self._add_metric(
            "降雨强度",
            result["rain_label"],
            f"最高概率 {result['rain_confidence'] * 100:.2f}%",
            rows=[
                ("无雨", result["rain_probs"][0]),
                ("中小雨", result["rain_probs"][1]),
                ("大雨", result["rain_probs"][2]),
            ],
            accent="#2563eb",
        )

        self.result_canvas.update_idletasks()
        self.result_canvas.yview_moveto(0)
        self.status_var.set("识别完成")

    def _add_metric(self, title, value, detail, rows=None, accent="#2563eb"):
        block = tk.Frame(
            self.result_frame,
            bg="#f8fafc",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            bd=0,
        )
        block.pack(fill="x", pady=(0, 12))
        block.columnconfigure(1, weight=1)

        tk.Frame(block, bg=accent, width=4).grid(row=0, column=0, rowspan=4, sticky="nsw")

        tk.Label(
            block,
            text=title,
            bg="#f8fafc",
            fg=accent,
            font=("Microsoft YaHei UI", 12, "bold"),
        ).grid(row=0, column=1, sticky="w", padx=(14, 14), pady=(14, 4))

        tk.Label(
            block,
            text=value,
            bg="#f8fafc",
            fg="#0f172a",
            font=("Microsoft YaHei UI", 16, "bold"),
            wraplength=460,
            justify="left",
        ).grid(row=1, column=1, sticky="w", padx=(14, 14), pady=(0, 4))

        tk.Label(
            block,
            text=detail,
            bg="#f8fafc",
            fg="#475569",
            font=("Microsoft YaHei UI", 9),
            wraplength=460,
            justify="left",
        ).grid(row=2, column=1, sticky="w", padx=(14, 14), pady=(0, 10))

        if rows:
            row_container = tk.Frame(block, bg="#f8fafc")
            row_container.grid(row=3, column=1, sticky="ew", padx=(14, 14), pady=(0, 14))
            row_container.columnconfigure(0, weight=1)
            for idx, (label, prob) in enumerate(rows):
                self._add_probability_row(row_container, idx, label, prob, accent)

    def _add_probability_row(self, parent, row, label, prob, accent):
        line = tk.Frame(parent, bg="#f8fafc")
        line.grid(row=row, column=0, sticky="ew", pady=(4, 0))
        line.columnconfigure(1, weight=1)

        tk.Label(
            line,
            text=label,
            bg="#f8fafc",
            fg="#334155",
            font=("Microsoft YaHei UI", 9),
            width=18,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        bar = tk.Canvas(line, height=8, bg="#e2e8f0", highlightthickness=0)
        bar.grid(row=0, column=1, sticky="ew", padx=(8, 8))

        percent = max(0.0, min(1.0, float(prob)))

        def draw_bar(event, canvas=bar, value=percent):
            canvas.delete("all")
            width = max(event.width, 1)
            canvas.create_rectangle(0, 0, width, 8, fill="#e2e8f0", outline="")
            canvas.create_rectangle(0, 0, int(width * value), 8, fill=accent, outline="")

        bar.bind("<Configure>", draw_bar)

        tk.Label(
            line,
            text=f"{percent * 100:.2f}%",
            bg="#f8fafc",
            fg="#334155",
            font=("Microsoft YaHei UI", 9),
            width=8,
            anchor="e",
        ).grid(row=0, column=2, sticky="e")


def main():
    app = WeatherRecognitionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
