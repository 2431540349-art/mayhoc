import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import soundfile as sf
import torch

from models.AASIST import Model


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "AASIST.conf"


def load_model():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(config["model_config"]).to(device)
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()
    return model, device


def read_audio(file_path):
    audio, sample_rate = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sample_rate


def prepare_audio(audio):
    target_length = 64600
    if len(audio) >= target_length:
        audio = audio[:target_length]
    else:
        audio = np.tile(audio, target_length // len(audio) + 1)[:target_length]
    return torch.from_numpy(audio).unsqueeze(0)


def signal_metrics(audio, sample_rate):
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.999))
    return {
        "sample_rate": f"{sample_rate:,} Hz",
        "duration": f"{len(audio) / sample_rate:.2f} giây",
        "rms": f"{rms:.5f}",
        "peak": f"{peak:.5f}",
        "clipping": f"{clipping_ratio:.2%}",
    }


def analyze():
    file_path = filedialog.askopenfilename(
        title="Chọn file âm thanh",
        filetypes=[("Audio files", "*.wav *.flac"), ("All files", "*.*")],
    )
    if not file_path:
        return

    try:
        model, device = load_model()
        audio, sample_rate = read_audio(file_path)
        if len(audio) == 0:
            raise ValueError("File âm thanh không có dữ liệu.")
        waveform = prepare_audio(audio).to(device)
        with torch.inference_mode():
            _, logits = model(waveform)
            probabilities = torch.softmax(logits, dim=1)[0]
        spoof_probability = float(probabilities[0])
        bonafide_probability = float(probabilities[1])
        predicted_probability = max(spoof_probability, bonafide_probability)
        margin = abs(bonafide_probability - spoof_probability)
        predicted_class = "BONAFIDE" if bonafide_probability >= spoof_probability else "SPOOF"
        result_color = "#198754" if predicted_class == "BONAFIDE" else "#c0392b"
        confidence = (
            "Cao" if predicted_probability >= 0.90
            else "Trung bình" if predicted_probability >= 0.70
            else "Thấp"
        )
        metrics = signal_metrics(audio, sample_rate)
        warning = []
        if len(audio) / sample_rate < 1:
            warning.append("File ngắn hơn 1 giây; kết quả có thể kém ổn định.")
        if float(metrics["clipping"].strip("%")) > 1:
            warning.append("Tín hiệu có clipping trên 1% mẫu.")

        if bonafide_probability >= spoof_probability:
            result = f"BONAFIDE\nĐộ tin cậy: {bonafide_probability:.2%}"
        else:
            result = f"SPOOF\nĐộ tin cậy: {spoof_probability:.2%}"
        result_label.config(text=result, fg=result_color)
        file_label.config(text=Path(file_path).name)
        probability_label.config(
            text=(
                f"SPOOF: {spoof_probability:.2%}    |    "
                f"BONAFIDE: {bonafide_probability:.2%}"
            )
        )
        decision_label.config(
            text=(
                f"Độ tin cậy: {confidence}    |    "
                f"Độ chênh xác suất: {margin:.2%}    |    "
                f"Ngưỡng quyết định: 50%"
            )
        )
        logit_label.config(
            text=f"Logit SPOOF: {float(logits[0, 0]):.4f}    |    "
                 f"Logit BONAFIDE: {float(logits[0, 1]):.4f}"
        )
        audio_label.config(
            text=(
                f"Sample rate: {metrics['sample_rate']}    |    "
                f"Thời lượng: {metrics['duration']}\n"
                f"RMS: {metrics['rms']}    |    Peak: {metrics['peak']}    |    "
                f"Clipping: {metrics['clipping']}"
            )
        )
        warning_label.config(
            text="\n".join(warning) if warning else "Chất lượng tín hiệu: không phát hiện cảnh báo.",
            fg="#b26a00" if warning else "#198754",
        )
        device_label.config(text=f"Model: AASIST | Thiết bị: {device}")
    except Exception as error:
        messagebox.showerror("Lỗi phân tích", str(error))


window = tk.Tk()
window.title("AASIST Audio Detector")
window.geometry("700x570")
window.resizable(False, False)

tk.Label(window, text="AASIST Audio Detector", font=("Segoe UI", 20, "bold")).pack(pady=(22, 6))
tk.Label(window, text="Phân tích âm thanh giả mạo bằng mô hình pretrained").pack()
tk.Button(window, text="Chọn file WAV / FLAC", command=analyze, width=24, height=2).pack(pady=18)
file_label = tk.Label(window, text="Chưa chọn file", fg="#666666", wraplength=640)
file_label.pack(pady=(0, 12))
result_label = tk.Label(window, text="", font=("Segoe UI", 18, "bold"))
result_label.pack(pady=(4, 10))
probability_label = tk.Label(window, text="Xác suất sẽ hiển thị sau khi phân tích", font=("Segoe UI", 11, "bold"))
probability_label.pack(pady=4)
decision_label = tk.Label(window, text="", fg="#444444")
decision_label.pack(pady=4)
logit_label = tk.Label(window, text="", fg="#444444")
logit_label.pack(pady=4)
tk.Label(window, text="Chỉ số tín hiệu", font=("Segoe UI", 11, "bold")).pack(pady=(16, 4))
audio_label = tk.Label(window, text="", fg="#444444", justify="center")
audio_label.pack(pady=4)
warning_label = tk.Label(window, text="", fg="#444444", wraplength=640)
warning_label.pack(pady=12)
device_label = tk.Label(window, text="Model: AASIST", fg="#666666")
device_label.pack(pady=4)

window.mainloop()