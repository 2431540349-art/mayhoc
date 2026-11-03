"""Desktop AASIST: upload, record, replay and analyze (python app_gui.py)."""
from io import BytesIO
from pathlib import Path
import json
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter import font as tkfont

import numpy as np
import soundfile as sf
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from aasist_web_core import (
    SAMPLE_RATE, WINDOW_SECONDS, MAX_BYTES, read_audio, prepare_window,
    default_checkpoint, resolve_path, load_aasist, predict,
)
from desktop_audio import AudioController

ROOT = Path(__file__).resolve().parent
BG, CARD, INK, MUTED, BLUE = "#f1f5fb", "#ffffff", "#142d4e", "#62748c", "#2563eb"


class ModernAASISTApp:
    def __init__(self, root, audio_controller=None):
        self.root = root
        root.title("AASIST Studio • Desktop 2.1")
        root.geometry("1180x900")
        root.minsize(1000, 820)
        root.configure(bg=BG)
        self.audio = None
        self.metadata = {}
        self.name = ""
        self.recording = False
        self.playing = False
        self.busy = False
        self.closed = False
        self.result = None
        self.loaded = None
        self.jobs = queue.Queue()
        self.controller = audio_controller
        self.audio_error = None
        if self.controller is None:
            try:
                self.controller = AudioController()
            except Exception as error:
                self.audio_error = str(error)
        self.config_text = None
        self.config = {}
        try:
            self.config_text = (ROOT / "config/AASIST.conf").read_text(encoding="utf-8")
            self.config = json.loads(self.config_text)
            if not isinstance(self.config.get("model_config"), dict):
                raise ValueError("Thiếu model_config")
        except Exception:
            self.config = {}
            self.config_text = None
        self.language = tk.StringVar(value="Tiếng Anh")
        self.checkpoint = tk.StringVar(value=str(default_checkpoint(ROOT, self.config, "en")))
        self.profile = tk.StringVar(value="EN: repeat padding")
        self.position = tk.DoubleVar(value=0)
        self.status = tk.StringVar(value="Sẵn sàng · Chọn file hoặc thu âm để bắt đầu")
        self.output_choices = self.controller.output_choices() if self.controller else {}
        self.output_name = tk.StringVar(value=next(iter(self.output_choices), "Không có bộ phát"))
        self.build_ui()
        self.checkpoint.trace_add("write", lambda *_: self.invalidate())
        self.profile.trace_add("write", lambda *_: self.invalidate())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_controls()
        root.after(100, self.poll)

    def build_ui(self):
        families = {name.lower() for name in tkfont.families(self.root)}
        self.ui_font = next((name for name in ("Segoe UI", "DejaVu Sans", "Helvetica")
                             if name.lower() in families), "TkDefaultFont")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=CARD, foreground=INK, font=(self.ui_font, 10))
        style.configure("TButton", font=(self.ui_font, 10), padding=(12, 8))
        style.configure("Accent.TButton", background=BLUE, foreground="white", borderwidth=0)
        style.map("Accent.TButton", background=[("active", "#1d4ed8"), ("disabled", "#a5b4d0")])
        style.configure("Horizontal.TProgressbar", background=BLUE, troughcolor="#e4ecf7", borderwidth=0)
        header = tk.Frame(self.root, bg="#122d50", padx=28, pady=18)
        header.pack(fill="x")
        tk.Label(header, text="AASIST STUDIO  /  DESKTOP 2.1", bg="#122d50", fg="#87b8ff",
                 font=(self.ui_font, 10, "bold")).pack(anchor="w")
        tk.Label(header, text="Kiểm tra giọng nói giả mạo", bg="#122d50", fg="white",
                 font=(self.ui_font, 23, "bold")).pack(anchor="w", pady=(4, 0))
        tk.Label(header, text="01  Chuẩn bị âm thanh   →   02  Nghe lại bản ghi   →   03  Chọn mô hình   →   04  Phân tích   →   05  Xem kết quả",
                 bg="#122d50", fg="#bdd0e8", font=(self.ui_font, 10), wraplength=1050, justify="left").pack(anchor="w", pady=(4, 0))
        main = ttk.Frame(self.root, padding=18)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(1, weight=1)
        config = ttk.Frame(main, style="Card.TFrame", padding=12)
        config.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        config.columnconfigure(3, weight=1)
        ttk.Label(config, text="Mô hình").grid(row=0, column=0, padx=(0, 8))
        self.lang_box = ttk.Combobox(config, textvariable=self.language, values=["Tiếng Anh", "Tiếng Việt"],
                                    state="readonly", width=12)
        self.lang_box.grid(row=0, column=1, padx=(0, 16))
        self.lang_box.bind("<<ComboboxSelected>>", self.change_language)
        ttk.Label(config, text="Checkpoint").grid(row=0, column=2, padx=(0, 8))
        self.path_entry = ttk.Entry(config, textvariable=self.checkpoint)
        self.path_entry.grid(row=0, column=3, sticky="ew")
        self.path_btn = ttk.Button(config, text="Chọn…", command=self.browse_checkpoint)
        self.path_btn.grid(row=0, column=4, padx=(8, 0))
        ttk.Label(config, text="Tiền xử lý").grid(row=1, column=0, pady=(8, 0))
        self.profile_box = ttk.Combobox(config, textvariable=self.profile,
            values=["EN: repeat padding", "VN: peak 0.9 + zero padding"], width=30, state="readonly")
        self.profile_box.grid(row=1, column=1, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(config, text="Mono · 16 kHz · 64.600 mẫu/đoạn", foreground=MUTED).grid(row=1, column=3, sticky="e", pady=(8, 0))

        left = ttk.Frame(main, style="Card.TFrame", padding=16)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(7, weight=1)
        ttk.Label(left, text="01   ÂM THANH ĐẦU VÀO", font=(self.ui_font, 12, "bold")).grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(left, style="Card.TFrame")
        actions.grid(row=1, column=0, sticky="ew", pady=12)
        self.upload_btn = ttk.Button(actions, text="Chọn WAV / FLAC", command=self.choose_file)
        self.upload_btn.pack(side="left", padx=(0, 8))
        self.record_btn = ttk.Button(actions, text="●  Thu âm", command=self.start_recording)
        self.record_btn.pack(side="left", padx=(0, 8))
        self.stop_record_btn = ttk.Button(actions, text="■  Dừng thu", command=self.stop_recording)
        self.stop_record_btn.pack(side="left")
        self.filename_label = ttk.Label(left, text="Chưa có âm thanh", foreground=MUTED, wraplength=520)
        self.filename_label.grid(row=2, column=0, sticky="w")
        self.meta_label = ttk.Label(left, text="Tối đa 120 giây · 25 MB", foreground=MUTED)
        self.meta_label.grid(row=3, column=0, sticky="w", pady=(5, 10))
        player = ttk.Frame(left, style="Card.TFrame")
        player.grid(row=4, column=0, sticky="ew")
        buttons = ttk.Frame(player, style="Card.TFrame")
        buttons.pack(fill="x")
        self.play_btn = ttk.Button(buttons, text="▶  Phát lại", command=self.play_audio)
        self.play_btn.pack(side="left", padx=(0, 8))
        self.stop_play_btn = ttk.Button(buttons, text="■  Dừng phát", command=self.stop_playback)
        self.stop_play_btn.pack(side="left", padx=(0, 8))
        self.save_audio_btn = ttk.Button(buttons, text="Lưu WAV", command=self.save_audio)
        self.save_audio_btn.pack(side="left")
        self.test_btn = ttk.Button(buttons, text="Thử loa", command=self.test_output)
        self.test_btn.pack(side="left", padx=(8, 0))
        speaker_row = ttk.Frame(player, style="Card.TFrame")
        speaker_row.pack(fill="x", pady=(10, 0))
        ttk.Label(speaker_row, text="Phát qua:", foreground=MUTED).pack(side="left", padx=(0, 8))
        self.speaker_box = ttk.Combobox(speaker_row, textvariable=self.output_name,
                                      values=list(self.output_choices), state="readonly", width=38)
        self.speaker_box.pack(side="left", fill="x", expand=True)
        self.speaker_box.bind("<<ComboboxSelected>>", self.change_output)
        self.reload_outputs_btn = ttk.Button(speaker_row, text="Làm mới", command=self.refresh_outputs)
        self.reload_outputs_btn.pack(side="left", padx=(6, 0))
        self.play_progress = ttk.Progressbar(left, maximum=100)
        self.play_progress.grid(row=5, column=0, sticky="ew", pady=(10, 12))
        segment = ttk.Frame(left, style="Card.TFrame")
        segment.grid(row=6, column=0, sticky="ew")
        self.segment_label = ttk.Label(segment, text="Đoạn phân tích: —", foreground=MUTED)
        self.segment_label.pack(anchor="w")
        self.segment_scale = ttk.Scale(segment, from_=0, to=1, variable=self.position, command=self.change_segment)
        self.segment_scale.pack(fill="x", pady=(4, 8))
        self.figure = Figure(figsize=(6, 3.5), dpi=90, facecolor=CARD, constrained_layout=True)
        self.axes = self.figure.subplots(2, 1)
        self.canvas = FigureCanvasTkAgg(self.figure, master=left)
        self.canvas.get_tk_widget().grid(row=7, column=0, sticky="nsew")
        self.draw_charts()

        right = ttk.Frame(main, style="Card.TFrame", padding=20)
        right.grid(row=1, column=1, sticky="nsew")
        ttk.Label(right, text="02   KẾT QUẢ PHÂN TÍCH", font=(self.ui_font, 12, "bold")).pack(anchor="w")
        self.result_label = ttk.Label(right, text="Chờ phân tích", font=(self.ui_font, 23, "bold"), wraplength=350)
        self.result_label.pack(anchor="w", pady=(28, 8))
        self.conf_label = ttk.Label(right, text="Chọn âm thanh rồi bấm Phân tích.", foreground=MUTED, wraplength=330)
        self.conf_label.pack(anchor="w", pady=(0, 24))
        self.prob_labels = {}
        self.prob_bars = {}
        for key, title in [("bonafide", "BONAFIDE · Giọng thật"), ("spoof", "SPOOF · Giả mạo")]:
            self.prob_labels[key] = ttk.Label(right, text=f"{title}: —")
            self.prob_labels[key].pack(anchor="w", pady=(8, 6))
            bar = ttk.Progressbar(right, maximum=100)
            bar.pack(fill="x", pady=(0, 12))
            self.prob_bars[key] = bar
        self.analyze_btn = ttk.Button(right, text="Phân tích âm thanh", style="Accent.TButton", command=self.analyze_audio)
        self.analyze_btn.pack(fill="x", pady=(18, 10))
        self.save_result_btn = ttk.Button(right, text="Xuất kết quả JSON", command=self.save_result)
        self.save_result_btn.pack(fill="x")
        self.model_label = ttk.Label(right, text="", wraplength=330, foreground=MUTED)
        self.model_label.pack(anchor="w", pady=(20, 12))
        ttk.Label(right, text="Điểm softmax chưa hiệu chuẩn. Kết quả chỉ áp dụng đoạn khoảng 4 giây được chọn.",
                  wraplength=330, foreground=MUTED).pack(anchor="w")
        ttk.Label(right, text="Thu âm xong có thể nghe lại và lưu WAV trước khi phân tích.",
                  wraplength=330, foreground=MUTED).pack(anchor="w", pady=16)
        tk.Label(self.root, textvariable=self.status, bg="#e4ecf7", fg=INK,
                 anchor="w", padx=20, pady=9, font=(self.ui_font, 10)).pack(fill="x")

    def refresh_controls(self):
        idle = not self.busy and not self.recording
        loaded = self.audio is not None
        for widget in [self.upload_btn, self.path_btn, self.path_entry]:
            widget.configure(state="normal" if idle else "disabled")
        for widget in [self.lang_box, self.profile_box]:
            widget.configure(state="readonly" if idle else "disabled")
        self.record_btn.configure(state="normal" if idle and self.controller and self.controller.can_record else "disabled")
        self.test_btn.configure(state="normal" if idle and self.controller else "disabled")
        self.speaker_box.configure(state="readonly" if idle and self.controller else "disabled")
        self.reload_outputs_btn.configure(state="normal" if idle and self.controller else "disabled")
        self.stop_record_btn.configure(state="normal" if self.recording else "disabled")
        self.play_btn.configure(state="normal" if idle and loaded and self.controller else "disabled")
        self.stop_play_btn.configure(state="normal" if self.playing else "disabled")
        self.save_audio_btn.configure(state="normal" if idle and loaded else "disabled")
        ready = self.config_text and resolve_path(ROOT, self.checkpoint.get()).is_file()
        self.analyze_btn.configure(state="normal" if idle and loaded and ready else "disabled")
        self.save_result_btn.configure(state="normal" if idle and self.result else "disabled")
        self.segment_scale.configure(state="normal" if idle and loaded and len(self.audio)/SAMPLE_RATE > WINDOW_SECONDS else "disabled")
        if not self.config_text:
            model_info = "Chưa đọc được config/AASIST.conf."
        elif not ready:
            model_info = "Chưa có checkpoint tương ứng. Thêm trọng số sau khi train xong."
        else:
            model_info = f"Checkpoint: {Path(self.checkpoint.get()).name}"
        if self.controller and not self.controller.can_record:
            model_info += "\nThu âm cần: python -m pip install sounddevice"
        if self.audio_error:
            model_info += "\nMicro/loa chưa sẵn sàng: cài sounddevice rồi mở lại app."
        self.model_label.configure(text=model_info)

    def invalidate(self):
        self.result = None
        self.result_label.configure(text="Chờ phân tích", foreground=INK)
        self.conf_label.configure(text="Chọn âm thanh rồi bấm Phân tích.")
        for key, title in [("bonafide", "BONAFIDE · Giọng thật"), ("spoof", "SPOOF · Giả mạo")]:
            self.prob_labels[key].configure(text=f"{title}: —")
            self.prob_bars[key]["value"] = 0
        self.refresh_controls()

    def change_language(self, _event=None):
        language = "vn" if self.language.get() == "Tiếng Việt" else "en"
        self.checkpoint.set(str(default_checkpoint(ROOT, self.config, language)))
        self.profile.set("VN: peak 0.9 + zero padding" if language == "vn" else "EN: repeat padding")

    def browse_checkpoint(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch checkpoint", "*.pth *.pt"), ("All", "*.*")])
        if path:
            self.checkpoint.set(path)

    def submit(self, task, work):
        self.busy = True
        self.refresh_controls()
        def worker():
            try:
                self.jobs.put((task, work(), None))
            except Exception as error:
                self.jobs.put((task, None, str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def choose_file(self):
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.flac")])
        if not path:
            return
        self.stop_playback()
        self.invalidate()
        self.status.set("Đang đọc âm thanh…")
        def work():
            if Path(path).stat().st_size > MAX_BYTES:
                raise ValueError("File tối đa 25 MB.")
            audio, meta = read_audio(Path(path).read_bytes())
            return audio, meta, Path(path).name
        self.submit("audio", work)

    def accept_audio(self, audio, meta, name):
        self.stop_playback()
        self.audio, self.metadata, self.name = audio, meta, name
        self.position.set(0)
        self.segment_scale.configure(to=max(.001, len(audio)/SAMPLE_RATE - WINDOW_SECONDS))
        self.filename_label.configure(text=name)
        self.meta_label.configure(text=f"{len(audio)/SAMPLE_RATE:.2f} giây · {meta['original_sample_rate']:,} Hz gốc · {meta['channels']} kênh → mono 16 kHz")
        self.invalidate()
        self.change_segment()
        self.draw_charts()
        self.status.set("Âm thanh đã sẵn sàng · Có thể nghe lại hoặc phân tích")

    def start_recording(self):
        if self.busy or self.recording or not self.controller:
            return
        try:
            self.stop_playback()
            self.controller.start_recording()
            self.recording = True
            self.invalidate()
            self.status.set("● Đang thu âm · Bấm Dừng thu khi nói xong")
            self.refresh_controls()
        except Exception as error:
            messagebox.showerror("Không mở được microphone", f"{error}\nKiểm tra microphone mặc định và quyền truy cập micro trên Windows.")

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False
        try:
            captured, rate = self.controller.stop_recording()
            warning = self.controller.warning
            if len(captured) < rate * .2:
                raise ValueError("Bản ghi quá ngắn. Hãy thu ít nhất 0,2 giây.")
            self.status.set("Đang xử lý bản ghi…")
            def work():
                import librosa
                normalized_rate_audio = librosa.resample(captured, orig_sr=rate, target_sr=SAMPLE_RATE) if rate != SAMPLE_RATE else captured
                buffer = BytesIO()
                sf.write(buffer, normalized_rate_audio, SAMPLE_RATE, format="WAV", subtype="FLOAT")
                audio, meta = read_audio(buffer.getvalue())
                meta["original_sample_rate"] = rate
                return audio, meta, "Thu âm " + time.strftime("%H-%M-%S") + ".wav"
            self.submit("audio", work)
            if warning:
                messagebox.showwarning("Chất lượng thu âm", f"Thiết bị báo: {warning}. Hãy nghe lại; có thể cần thu lại.")
        except Exception as error:
            self.status.set("Thu âm chưa thành công")
            messagebox.showerror("Thu âm", str(error))
            self.refresh_controls()

    def refresh_outputs(self):
        if not self.controller:
            return
        self.stop_playback()
        self.output_choices = self.controller.output_choices()
        self.speaker_box.configure(values=list(self.output_choices))
        if self.output_name.get() not in self.output_choices:
            self.output_name.set(next(iter(self.output_choices), "Không có bộ phát"))
        self.change_output()

    def change_output(self, _event=None):
        self.stop_playback()
        if self.controller:
            self.controller.output_device = self.output_choices.get(self.output_name.get())
        self.status.set("Đầu ra: " + self.output_name.get())

    def begin_playback(self, data, is_test=False):
        try:
            self.controller.output_device = self.output_choices.get(self.output_name.get())
            self.controller.play(data, SAMPLE_RATE)
            self.playing = True
            self.play_started = time.monotonic()
            self.play_duration = len(data) / SAMPLE_RATE
            self.is_test_playback = is_test
            self.status.set(("Đang thử loa · " if is_test else "Đang phát toàn bộ bản ghi · ") + self.output_name.get())
            self.refresh_controls()
        except Exception as error:
            self.playing = False
            self.status.set("Chưa phát được âm thanh · Kiểm tra thiết bị đầu ra")
            self.refresh_controls()
            messagebox.showerror("Không phát được âm thanh", f"{error}\n\nChọn loa/tai nghe tại mục Phát qua rồi bấm Thử loa.\nTrên Windows, thử Windows · loa/tai nghe mặc định và kiểm tra Volume mixer.")

    def play_audio(self):
        if self.audio is None or self.recording or self.busy or not self.controller:
            return
        self.begin_playback(self.audio)

    def test_output(self):
        if self.recording or self.busy or not self.controller:
            return
        t = np.arange(SAMPLE_RATE // 2) / SAMPLE_RATE
        tone = (.15 * np.sin(2*np.pi*660*t) * np.sin(np.pi*np.arange(len(t))/len(t))**2).astype("float32")
        self.begin_playback(tone, is_test=True)

    def stop_playback(self):
        if self.controller:
            self.controller.stop_playback()
        self.playing = False
        self.play_progress["value"] = 0
        self.refresh_controls()

    def change_segment(self, _value=None):
        if self.audio is None:
            return
        self.invalidate()
        start = self.position.get()
        end = min(start + WINDOW_SECONDS, len(self.audio)/SAMPLE_RATE)
        self.segment_label.configure(text=f"Đoạn phân tích: {start:.2f}–{end:.2f} giây · Kéo để chọn vị trí")

    def draw_charts(self):
        for ax in self.axes:
            ax.clear()
            ax.set_facecolor("#f6f8fc")
            ax.tick_params(labelsize=8, colors=MUTED)
            for spine in ax.spines.values():
                spine.set_color("#dce5f0")
        if self.audio is not None:
            step = max(1, len(self.audio)//18000)
            self.axes[0].plot(np.arange(0, len(self.audio), step)/SAMPLE_RATE, self.audio[::step], color=BLUE, linewidth=.7)
            nfft = min(512, len(self.audio))
            if nfft >= 2:
                self.axes[1].specgram(self.audio, Fs=SAMPLE_RATE, NFFT=nfft, noverlap=nfft//2, cmap="magma")
        else:
            for ax in self.axes:
                ax.text(.5, .5, "Chọn file hoặc thu âm để xem tín hiệu", ha="center", va="center", transform=ax.transAxes, color=MUTED, fontsize=9)
        self.axes[0].set_title("Waveform · toàn bộ bản ghi", fontsize=10, loc="left", color=INK)
        self.axes[1].set_title("Spectrogram · toàn bộ bản ghi", fontsize=10, loc="left", color=INK)
        self.axes[1].set_xlabel("Thời gian (s)", fontsize=8)
        self.canvas.draw_idle()

    def analyze_audio(self):
        if self.audio is None or self.busy or self.recording:
            return
        if float(np.max(np.abs(self.audio))) < 1e-6:
            messagebox.showwarning("Không có tín hiệu", "Âm thanh im lặng. Hãy thu lại hoặc chọn file khác.")
            return
        self.stop_playback()
        self.invalidate()
        path = resolve_path(ROOT, self.checkpoint.get())
        start = self.position.get()
        profile = "vn" if self.profile.get().startswith("VN") else "en"
        # Capture all UI values here; background work never accesses Tk variables.
        language, config_text = self.language.get(), self.config_text
        audio, meta, name = self.audio.copy(), self.metadata.copy(), self.name
        self.status.set("Đang nạp mô hình và phân tích…")
        def work():
            stat = path.stat()
            signature = (str(path), stat.st_mtime_ns, stat.st_size, config_text)
            if self.loaded is None or self.loaded[0] != signature:
                self.loaded = (signature, *load_aasist(config_text, str(path)))
            _, model, device = self.loaded
            window = prepare_window(audio, start, profile)
            began = time.perf_counter()
            probs = predict(model, device, window)
            return {"file": name, "language": language, **probs,
                    "label": "BONAFIDE" if probs['bonafide'] >= probs['spoof'] else "SPOOF",
                    "segment_start_seconds": start, "segment_end_seconds": min(start + WINDOW_SECONDS, len(audio)/SAMPLE_RATE),
                    "checkpoint": path.name, "checkpoint_mtime_ns": stat.st_mtime_ns,
                    "device": str(device), "inference_seconds": time.perf_counter()-began,
                    "profile": profile, "confidence_type": "uncalibrated_softmax", **meta}
        self.submit("analysis", work)

    def show_result(self, result):
        self.result = result
        label = result['label']
        self.result_label.configure(text=label, foreground="#16845c" if label == "BONAFIDE" else "#d94158")
        self.conf_label.configure(text=f"Mô hình dự đoán {'giọng thật' if label == 'BONAFIDE' else 'giả mạo'}\nĐiểm tin cậy: {max(result['spoof'],result['bonafide']):.2%}")
        for key, title in [("bonafide", "BONAFIDE · Giọng thật"), ("spoof", "SPOOF · Giả mạo")]:
            self.prob_labels[key].configure(text=f"{title}: {result[key]:.2%}")
            self.prob_bars[key]["value"] = result[key]*100
        self.status.set(f"Phân tích xong · {result['checkpoint']} · {result['device']} · {result['inference_seconds']:.3f} s")

    def save_audio(self):
        if self.audio is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile=Path(self.name).stem+".wav", filetypes=[("WAV", "*.wav")])
        if path:
            try:
                sf.write(path, self.audio, SAMPLE_RATE)
                self.status.set(f"Đã lưu WAV mono 16 kHz: {Path(path).name}")
            except Exception as error:
                messagebox.showerror("Không lưu được WAV", str(error))

    def save_result(self):
        if not self.result:
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="aasist_result.json", filetypes=[("JSON", "*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(self.result, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as error:
                messagebox.showerror("Không lưu được kết quả", str(error))

    def poll(self):
        if self.closed:
            return
        try:
            while True:
                task, data, error = self.jobs.get_nowait()
                self.busy = False
                if error:
                    self.status.set("Thao tác chưa thành công")
                    messagebox.showerror("AASIST", error)
                elif task == "audio":
                    self.accept_audio(*data)
                elif task == "analysis":
                    self.show_result(data)
                self.refresh_controls()
        except queue.Empty:
            pass
        if self.recording:
            seconds = self.controller.recorded_seconds
            self.status.set(f"● Đang thu âm · {seconds:.1f} / 120 giây · Bấm Dừng thu khi nói xong")
            if self.controller.finished.is_set():
                self.stop_recording()
        if self.playing:
            elapsed = time.monotonic() - self.play_started
            self.play_progress["value"] = min(100, elapsed/self.play_duration*100)
            if not self.controller.playback_active():
                self.stop_playback()
                self.status.set("Đã kết thúc âm thử · Nếu chưa nghe thấy, chọn đầu ra khác rồi thử lại" if self.is_test_playback else "Đã kết thúc lượt phát")
                self.refresh_controls()
        self.root.after(100, self.poll)

    def close(self):
        self.closed = True
        if self.controller:
            try:
                self.controller.close()
            except Exception:
                pass
        self.figure.clear()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    app = ModernAASISTApp(window)
    window.mainloop()
