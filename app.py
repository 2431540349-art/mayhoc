from io import BytesIO
import hashlib
import html
import json
import math
import mimetypes
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from time import perf_counter

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from aasist_web_core import SAMPLE_RATE, WINDOW_SAMPLES, WINDOW_SECONDS, prepare_window, read_audio
from models.AASIST import Model

# ============================================================
# 1. CẤU HÌNH
# ============================================================

st.set_page_config(
    page_title="AASIST Studio",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
CONFIG_PATH = ROOT / "config" / "AASIST.conf"
DB_PATH = ROOT / "analysis_history.sqlite3"

VN_MODELS = {
    "Stage 3 — Fine-tune (Mặc định)": {
        "path": CHECKPOINT_DIR / "aasist_vn_finetuned_best.pt",
        "threshold": None,
        "language": "vn",
    },
    "Stage 2 — Fine-tune": {
        "path": CHECKPOINT_DIR / "aasist_vn_best.pt",
        "threshold": None,
        "language": "vn",
    },
}

EN_MODEL = {
    "name": "AASIST Tiếng Anh (Pretrained)",
    "path": ROOT / "models" / "weights" / "AASIST.pth",
    "threshold": 0.0,
    "language": "en",
}

GPT_ENGINE_MODEL = "gemini-3.8-flash"


# ============================================================
# 2. CSS GIAO DIỆN SÁNG, NAM TÍNH, VIỀN KHÔNG BO
# ============================================================

st.markdown("""
<style>
:root {
    --bg-main: #f1f4f8;
    --bg-card: #ffffff;
    --bg-subtle: #f8fafc;
    --border-line: #cbd5e1;
    --border-strong: #1e293b;
    --text-main: #0f172a;
    --text-muted: #475569;
    --accent-navy: #1e3a8a;
    --accent-navy-hover: #172554;
}

html, body, [class*="css"] {
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-main);
}

.stApp {
    background-color: var(--bg-main);
}

[data-testid="stDecoration"] {
    display: none;
}

header[data-testid="stHeader"] {
    background-color: transparent;
}

.block-container {
    max-width: 1620px;
    padding: 1.25rem 2.25rem 3rem;
}

/* Ép viền vuông góc (không bo) cho toàn bộ khối, nút, ô nhập */
.topbar,
.verdict-box,
.status-row,
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMetric"],
[data-testid="stExpander"],
[data-testid="stAlert"],
[data-testid="stDataFrame"],
[data-testid="stFileUploaderDropzone"],
[data-testid="stAudioInput"],
[data-testid="stProgress"] > div,
[data-testid="stProgress"] > div > div,
[data-testid="stProgress"] > div > div > div,
[data-testid="stProgress"] > div > div > div > div,
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
.stButton > button,
.stDownloadButton > button,
audio {
    border-radius: 0 !important;
}

/* Sidebar sáng, sắc nét */
[data-testid="stSidebar"] {
    background-color: var(--bg-card);
    border-right: 1px solid var(--border-line);
}

[data-testid="stSidebar"] * {
    color: var(--text-main);
}

/* Header một hàng gọn, chuẩn quốc tế */
.topbar {
    background-color: var(--bg-card);
    border: 1px solid var(--border-line);
    border-left: 6px solid var(--accent-navy);
    padding: 15px 24px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
}

.topbar-main {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}

.topbar-brand,
.topbar-title,
.topbar-modes {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    line-height: 1.25;
    text-transform: uppercase;
}

.topbar-brand {
    color: var(--accent-navy);
}

.topbar-sep {
    width: 2px;
    height: 20px;
    background-color: var(--border-line);
}

.topbar-title {
    color: var(--text-main);
}

.topbar-modes {
    color: var(--text-muted);
    font-weight: 600;
}

.spec-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    padding: 6px 0;
    border-bottom: 1px solid #e2e8f0;
    font-size: 0.83rem;
}

.spec-row:last-child {
    border-bottom: none;
}

.spec-key {
    color: var(--text-muted);
    font-weight: 600;
    white-space: nowrap;
}

.spec-val {
    color: var(--text-main);
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    text-align: right;
    word-break: break-word;
}

.section-label {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-main);
    border-bottom: 2px solid var(--border-line);
    padding-bottom: 10px;
    margin-bottom: 18px;
}

/* Khung container có viền */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-card);
    border: 1px solid var(--border-line) !important;
    border-top: 3px solid var(--border-strong) !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    padding: 22px 26px !important;
}

/* Nút bấm sắc nét */
.stButton > button,
.stDownloadButton > button {
    min-height: 48px;
    font-weight: 600;
    font-size: 0.95rem;
    letter-spacing: 0.01em;
    box-shadow: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

.stButton > button[kind="primary"] {
    background-color: var(--accent-navy);
    border: 1px solid var(--accent-navy);
    color: #ffffff;
}

.stButton > button[kind="primary"]:hover {
    background-color: var(--accent-navy-hover);
    border-color: var(--accent-navy-hover);
    color: #ffffff;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: var(--bg-card);
    border: 1px solid var(--border-strong);
    color: var(--text-main);
}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    background-color: #e2e8f0;
    border-color: var(--text-main);
    color: var(--text-main);
}

.stButton > button:disabled {
    background-color: #f8fafc !important;
    border: 1px solid var(--border-line) !important;
    color: #94a3b8 !important;
}

/* Thẻ kết quả */
.verdict-box {
    padding: 18px 22px;
    margin: 16px 0 18px;
    border: 1px solid var(--border-line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}

.verdict-real {
    background-color: #f0fdf4;
    border-color: #bbf7d0;
    border-left: 6px solid #15803d;
    color: #14532d;
}

.verdict-fake {
    background-color: #fef2f2;
    border-color: #fecaca;
    border-left: 6px solid #b91c1c;
    color: #7f1d1d;
}

.verdict-warn {
    background-color: #fffbeb;
    border-color: #fde68a;
    border-left: 6px solid #b45309;
    color: #78350f;
}

.verdict-tag {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.85;
    margin-bottom: 4px;
}

.verdict-title {
    font-size: 1.6rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    margin: 0;
}

.verdict-sub {
    font-size: 0.94rem;
    margin: 4px 0 0;
}

.verdict-badge {
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 8px 14px;
    border: 1px solid currentColor;
    background-color: rgba(255, 255, 255, 0.75);
    font-variant-numeric: tabular-nums;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-line);
    border-left: 3px solid var(--accent-navy);
    padding: 14px 16px;
}

[data-testid="stMetricDelta"] svg {
    display: none;
}

[data-testid="stMetricLabel"] {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

[data-testid="stMetricValue"] {
    font-size: 1.65rem;
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    color: var(--text-main);
}

/* Progress bar */
[data-testid="stProgress"] > div > div > div > div {
    background-color: var(--accent-navy);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid var(--border-line);
}

.stTabs [data-baseweb="tab"] {
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-line);
    border-bottom: none;
    padding: 8px 18px;
    font-weight: 600;
    color: var(--text-muted);
}

.stTabs [aria-selected="true"] {
    background-color: var(--bg-card) !important;
    color: var(--accent-navy) !important;
    border-top: 3px solid var(--accent-navy) !important;
}

/* Trạng thái trong sidebar */
.status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 10px;
    margin-bottom: 6px;
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-line);
    font-size: 0.84rem;
}

.status-ok {
    color: #15803d;
    font-weight: 700;
}

.status-miss {
    color: #b91c1c;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LỊCH SỬ SQLITE
# ============================================================

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                model_name TEXT NOT NULL,
                checkpoint TEXT NOT NULL,
                label TEXT NOT NULL,
                bonafide_score REAL NOT NULL,
                spoof_score REAL NOT NULL,
                threshold REAL,
                segment_start REAL NOT NULL,
                inference_time REAL NOT NULL,
                result_json TEXT NOT NULL
            )
        """)


def save_history(result):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO analysis_history (
                created_at, filename, file_hash,
                model_name, checkpoint, label,
                bonafide_score, spoof_score,
                threshold, segment_start,
                inference_time, result_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result["created_at"],
            result["filename"],
            result["file_hash"],
            result["model_name"],
            result["checkpoint"],
            result["label"],
            result["bonafide"],
            result["spoof"],
            result["threshold"],
            result["segment_start"],
            result["inference_time"],
            json.dumps(result, ensure_ascii=False),
        ))


def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT
                id AS "ID",
                created_at AS "Thời gian",
                filename AS "Tệp",
                model_name AS "Chế độ",
                label AS "Kết quả",
                ROUND(bonafide_score * 100, 1) AS "Thật (%)",
                ROUND(spoof_score * 100, 1) AS "Giả (%)",
                ROUND(inference_time, 2) AS "Xử lý (s)"
            FROM analysis_history
            ORDER BY id DESC
        """, conn)


def clear_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM analysis_history")


def _canonical_model_label(model_name, checkpoint):
    ckpt = str(checkpoint or "")
    if ckpt == "aasist_vn_finetuned_best.pt":
        return "Tiếng Việt · Stage 3"
    if ckpt == "aasist_vn_best.pt":
        return "Tiếng Việt · Stage 2"
    if ckpt == "AASIST.pth":
        return "Tiếng Anh · Pretrained"
    if model_name == "GPT" or ckpt == "GPT":
        return "GPT"
    return str(model_name)


def get_history_files():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT file_hash, filename, MAX(id) AS last_id
            FROM analysis_history
            GROUP BY file_hash
            ORDER BY last_id DESC
        """).fetchall()
    result = []
    for file_hash, filename, _ in rows:
        runs = get_runs_for_file(file_hash)
        if runs:
            result.append((file_hash, filename, len(runs)))
    return result


def get_runs_for_file(file_hash):
    if not file_hash:
        return []
    with sqlite3.connect(DB_PATH) as conn:
        records = conn.execute("""
            SELECT model_name, checkpoint, label, bonafide_score, spoof_score, threshold, inference_time, result_json
            FROM analysis_history
            WHERE file_hash = ?
            ORDER BY id DESC
        """, (file_hash,)).fetchall()

    seen = {}
    for model_name, checkpoint, label, bona, spoof, thr, inf_t, raw_json in records:
        canon = _canonical_model_label(model_name, checkpoint)
        if canon in seen:
            continue
        conf = None
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed.get("confidence"), (int, float)):
                conf = float(parsed["confidence"])
        except Exception:
            conf = None

        if conf is None and canon != "GPT":
            conf = abs(float(bona) - float(spoof))

        if canon == "GPT" and label in {"UNCERTAIN", "CHƯA CẤU HÌNH", "LỖI"}:
            bona_pct, spoof_pct = None, None
        else:
            bona_pct = round(float(bona) * 100.0, 2)
            spoof_pct = round(float(spoof) * 100.0, 2)

        seen[canon] = {
            "Mô hình": canon,
            "Kết quả": label,
            "Tin cậy (%)": round(conf * 100.0, 2) if conf is not None else None,
            "BONAFIDE (%)": bona_pct,
            "SPOOF (%)": spoof_pct,
            "Thời gian (s)": round(float(inf_t), 3),
        }

    order = ["Tiếng Việt · Stage 3", "Tiếng Việt · Stage 2", "Tiếng Anh · Pretrained", "GPT"]
    ordered = [seen[name] for name in order if name in seen]
    for name, row in seen.items():
        if name not in order:
            ordered.append(row)
    return ordered


init_db()


# ============================================================
# 4. NẠP MÔ HÌNH AASIST
# ============================================================

def get_model_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy config: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["model_config"]


def safe_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def extract_weights(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint không hợp lệ.")
    for key in ("model", "model_state_dict", "state_dict"):
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]
    if checkpoint and all(isinstance(k, str) for k in checkpoint):
        return checkpoint
    raise ValueError("Không tìm thấy trọng số mô hình.")


@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_model(path_string, version):
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")

    checkpoint = safe_load(path)
    config = checkpoint.get("model_config") if isinstance(checkpoint, dict) else None
    if config is None:
        config = get_model_config()

    model = Model(config)
    weights = {
        k.removeprefix("module."): v
        for k, v in extract_weights(checkpoint).items()
    }
    model.load_state_dict(weights, strict=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    return model, device, checkpoint


def checkpoint_version(path):
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


# ============================================================
# 5. SUY LUẬN AASIST, ĐỘ TIN CẬY ĐA YẾU TỐ & GPT
# ============================================================

CALIBRATION_TEMP = 3.0


@st.cache_data(show_spinner=False, max_entries=16)
def cached_read_audio(payload):
    return read_audio(payload)


def assess_signal_quality(audio):
    x = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    active_thr = max(0.004, 0.08 * peak)
    active_ratio = float(np.mean(np.abs(x) > active_thr)) if len(x) else 0.0
    clip_ratio = float(np.mean(np.abs(x) >= 0.985)) if len(x) else 0.0

    # Hệ số năng lượng hiệu dụng (tránh suy giảm giả tạo do tín hiệu quá nhỏ)
    rms_factor = min(1.0, max(0.60, (rms / 0.015) ** 0.35)) if rms < 0.015 else 1.0
    # Hệ số tỷ lệ có tiếng nói (nhiều khoảng lặng kéo dài làm giảm bằng chứng âm học)
    speech_factor = min(1.0, max(0.65, 0.55 + 0.45 * (active_ratio / 0.35))) if active_ratio < 0.35 else 1.0
    # Hệ số méo bão hòa (clipping phá vỡ chi tiết hài âm cao tần)
    clip_factor = max(0.65, 1.0 - 4.0 * max(0.0, clip_ratio - 0.005))

    signal_factor = float(min(1.0, max(0.55, rms_factor * speech_factor * clip_factor)))
    unique_seconds = min(len(x) / SAMPLE_RATE, WINDOW_SECONDS)
    duration_factor = float(min(1.0, 0.65 + 0.35 * (unique_seconds / WINDOW_SECONDS)))

    return {
        "rms": rms,
        "peak": peak,
        "active_ratio": active_ratio,
        "clip_ratio": clip_ratio,
        "signal_factor": signal_factor,
        "duration_factor": duration_factor,
    }


def select_analysis_windows(audio, profile, segment_mode="auto", segment_start=0.0):
    if segment_mode == "manual" or len(audio) <= WINDOW_SAMPLES:
        start = segment_start if segment_mode == "manual" else None
        return [prepare_window(audio, start_seconds=start, profile=profile)]

    max_start_sec = (len(audio) - WINDOW_SAMPLES) / SAMPLE_RATE
    if max_start_sec < 0.5:
        return [prepare_window(audio, start_seconds=None, profile=profile)]

    starts = [0.0, max_start_sec / 2.0, max_start_sec]
    if max_start_sec < 1.5:
        starts = [0.0, max_start_sec]
    return [prepare_window(audio, start_seconds=s, profile=profile) for s in starts]


def _binary_entropy_certainty(prob):
    p = min(1.0 - 1e-9, max(1e-9, float(prob)))
    entropy = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    return max(0.0, 1.0 - entropy)


def predict_audio(model, device, windows, threshold, signal_info):
    batch = np.stack([np.ascontiguousarray(w, dtype=np.float32) for w in windows], axis=0)
    tensor = torch.from_numpy(batch).to(device)

    with torch.inference_mode():
        output = model(tensor)
        logits = output[1] if isinstance(output, (tuple, list)) else output
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Logits không hợp lệ: {tuple(logits.shape)}")

        probs_all = torch.softmax(logits, dim=1).detach().cpu().numpy()
        scores = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy().astype(float)

    eff_threshold = float(threshold) if threshold is not None else 0.0
    margins = scores - eff_threshold
    mean_score = float(np.mean(scores))
    mean_margin = float(np.mean(margins))
    raw_spoof = float(np.mean(probs_all[:, 0]))
    raw_bonafide = float(np.mean(probs_all[:, 1]))

    # Hiệu chỉnh xác suất hậu nghiệm theo ngưỡng EER & nhiệt độ T=3.0 (tránh bão hòa 100%)
    scaled_logit = max(-12.0, min(12.0, mean_margin / CALIBRATION_TEMP))
    cal_bonafide = 1.0 / (1.0 + math.exp(-scaled_logit))
    cal_spoof = 1.0 - cal_bonafide

    if threshold is None:
        label = "CHƯA HIỆU CHỈNH"
    else:
        label = "BONAFIDE" if mean_score >= threshold else "SPOOF"

    # Thành phần 1: Độ mạnh phân tách mô hình (kết hợp biên hiệu chỉnh & entropy Shannon)
    margin_certainty = abs(cal_bonafide - cal_spoof)
    entropy_certainty = _binary_entropy_certainty(cal_bonafide)
    model_certainty = 0.65 * margin_certainty + 0.35 * entropy_certainty

    # Thành phần 2: Độ nhất quán giữa các đoạn thời gian (nếu âm thanh dài > 4.04s)
    num_windows = len(scores)
    if num_windows > 1:
        win_labels = ["BONAFIDE" if s >= eff_threshold else "SPOOF" for s in scores]
        majority_label = "BONAFIDE" if mean_score >= eff_threshold else "SPOOF"
        agreement = sum(1 for lb in win_labels if lb == majority_label) / num_windows
        margin_std = float(np.std(margins))
        consistency_factor = float(
            min(1.0, max(0.50, agreement * math.exp(-0.08 * max(0.0, margin_std - 1.5))))
        )
    else:
        agreement = 1.0
        margin_std = 0.0
        consistency_factor = 1.0

    # Tổng hợp độ tin cậy gốc rễ: không bao giờ chạm 100% giả tạo
    signal_factor = signal_info["signal_factor"]
    duration_factor = signal_info["duration_factor"]
    confidence = float(
        min(0.99, max(0.01, model_certainty * consistency_factor * signal_factor * duration_factor))
    )

    return {
        "label": label,
        "bonafide": cal_bonafide,
        "spoof": cal_spoof,
        "raw_bonafide": raw_bonafide,
        "raw_spoof": raw_spoof,
        "score": mean_score,
        "margin": mean_margin,
        "confidence": confidence,
        "threshold": threshold,
        "num_windows": num_windows,
        "window_agreement": agreement,
        "margin_std": margin_std,
        "model_certainty": model_certainty,
        "consistency_factor": consistency_factor,
        "signal_factor": signal_factor,
        "duration_factor": duration_factor,
        "active_ratio": signal_info["active_ratio"],
        "rms": signal_info["rms"],
    }


def run_aasist(model_name, info, audio, segment_mode="auto", segment_start=0.0):
    path = info["path"]
    model, device, checkpoint = load_model(str(path), checkpoint_version(path))

    threshold = info.get("threshold")
    if threshold is None and isinstance(checkpoint, dict):
        ckpt_thr = checkpoint.get("threshold")
        if isinstance(ckpt_thr, (int, float)):
            threshold = float(ckpt_thr)

    windows = select_analysis_windows(
        audio,
        profile=info["language"],
        segment_mode=segment_mode,
        segment_start=segment_start,
    )
    signal_info = assess_signal_quality(audio)

    t0 = perf_counter()
    result = predict_audio(model, device, windows, threshold, signal_info)
    result.update({
        "inference_time": perf_counter() - t0,
        "device": str(device),
        "checkpoint": path.name,
        "model_name": model_name,
        "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
    })
    return result


def run_gpt(payload, filename, response_language="Tiếng Việt"):
    t0 = perf_counter()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "label": "CHƯA CẤU HÌNH",
            "confidence": None,
            "bonafide_probability": 0.5,
            "spoof_probability": 0.5,
            "reason": "Chưa cấu hình API key cho GPT.",
            "model": "GPT",
            "inference_time": perf_counter() - t0,
        }

    try:
        from google import genai
        from google.genai import types

        mime_type = mimetypes.guess_type(filename)[0] or "audio/wav"
        language_instruction = (
            "Hãy viết toàn bộ nội dung trong trường reason bằng tiếng Việt."
            if response_language == "Tiếng Việt"
            else "Write all content in the reason field in English."
        )
        prompt = (
            "Analyze this audio recording and determine whether it is most likely "
            "a BONAFIDE human voice or a SPOOF/synthesized/deepfake voice. "
            "Do not base the decision only on the spoken content or language. "
            "Return only valid JSON, without Markdown. "
            'The JSON schema is {"label":"BONAFIDE","confidence":0.75,'
            '"bonafide_probability":0.75,"spoof_probability":0.25,"reason":"short explanation"}. '
            "label must be BONAFIDE, SPOOF, or UNCERTAIN. "
            "confidence, bonafide_probability, and spoof_probability must be numbers in [0, 1]. "
            "bonafide_probability plus spoof_probability must equal 1. "
            "UNCERTAIN may use 0.5 for both probabilities and confidence. "
            f"{language_instruction}"
        )

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GPT_ENGINE_MODEL,
            contents=[
                prompt,
                types.Part.from_bytes(data=payload, mime_type=mime_type),
            ],
        )

        text = (response.text or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        data = json.loads(text)

        label = str(data.get("label", "UNCERTAIN")).upper()
        if label not in {"BONAFIDE", "SPOOF", "UNCERTAIN"}:
            label = "UNCERTAIN"

        confidence = data.get("confidence")
        try:
            confidence = min(1.0, max(0.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = None

        bonafide_probability = data.get("bonafide_probability")
        spoof_probability = data.get("spoof_probability")
        try:
            bonafide_probability = min(1.0, max(0.0, float(bonafide_probability)))
            spoof_probability = min(1.0, max(0.0, float(spoof_probability)))
        except (TypeError, ValueError):
            if label == "BONAFIDE" and confidence is not None:
                bonafide_probability = confidence
                spoof_probability = 1.0 - confidence
            elif label == "SPOOF" and confidence is not None:
                spoof_probability = confidence
                bonafide_probability = 1.0 - confidence
            else:
                bonafide_probability = 0.5
                spoof_probability = 0.5

        probability_sum = bonafide_probability + spoof_probability
        if probability_sum <= 0:
            bonafide_probability = 0.5
            spoof_probability = 0.5
        else:
            bonafide_probability /= probability_sum
            spoof_probability /= probability_sum

        return {
            "label": label,
            "confidence": confidence,
            "bonafide_probability": bonafide_probability,
            "spoof_probability": spoof_probability,
            "reason": str(data.get("reason", "Không có mô tả."))[:500],
            "model": "GPT",
            "inference_time": perf_counter() - t0,
        }
    except Exception as exc:
        return {
            "label": "LỖI",
            "confidence": None,
            "bonafide_probability": 0.5,
            "spoof_probability": 0.5,
            "reason": f"{type(exc).__name__}: {exc}",
            "model": "GPT",
            "inference_time": perf_counter() - t0,
        }


# ============================================================
# 6. BIỂU ĐỒ ÂM THANH & XÁC SUẤT
# ============================================================

@st.cache_data(show_spinner=False, max_entries=8)
def render_audio_plots_png(file_hash, audio):
    fig = Figure(figsize=(9.5, 4.4), dpi=120, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    axes = fig.subplots(2, 1)

    step = max(1, len(audio) // 16000)
    times = np.arange(0, len(audio), step) / SAMPLE_RATE

    axes[0].plot(times, audio[::step], linewidth=0.8, color="#1e3a8a")
    axes[0].set_title("Waveform", fontsize=10.5, fontweight="bold", loc="left", color="#0f172a")
    axes[0].set_ylabel("Biên độ", fontsize=9.5)
    axes[0].grid(alpha=0.25, linestyle="--")

    axes[1].specgram(audio, NFFT=512, Fs=SAMPLE_RATE, noverlap=256, cmap="cividis")
    axes[1].set_title("Spectrogram", fontsize=10.5, fontweight="bold", loc="left", color="#0f172a")
    axes[1].set_xlabel("Thời gian (giây)", fontsize=9.5)
    axes[1].set_ylabel("Tần số (Hz)", fontsize=9.5)

    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="#ffffff")
    return buf.getvalue()


def show_probability_chart(pred_conf, conf_lvl, bonafide, spoof):
    series = [
        (f"Độ tin cậy ({conf_lvl})", pred_conf * 100.0, "#2563eb", "--", "D", 5),
        ("Xác suất BONAFIDE", bonafide * 100.0, "#15803d", "-", "o", 4),
        ("Xác suất SPOOF", spoof * 100.0, "#dc2626", "-", "s", 4),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=180, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.axhline(50.0, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
    ax.grid(axis="y", color="#e2e8f0", linestyle="-", linewidth=0.75, zorder=0)
    ax.grid(axis="x", color="#f1f5f9", linestyle="-", linewidth=0.75, zorder=0)

    end_positions = []
    for label_txt, val, color, ls, marker, z in series:
        ax.plot(
            [0.0, 1.0],
            [0.0, val],
            color=color,
            linewidth=2.4,
            linestyle=ls,
            marker=marker,
            markersize=7.2,
            markeredgecolor="#ffffff",
            markeredgewidth=1.4,
            label=f"{label_txt}: {val:.1f}%",
            zorder=z,
        )
        end_positions.append([val, color, f"{val:.1f}%"])

    end_positions.sort(key=lambda item: item[0])
    placed_y = []
    for val, color, txt in end_positions:
        y_txt = val
        for prev_y in placed_y:
            if abs(y_txt - prev_y) < 9.5:
                y_txt = min(104.0, prev_y + 9.5)
        placed_y.append(y_txt)
        ax.text(
            1.025,
            y_txt,
            txt,
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )

    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["Gốc (0%)", "Giá trị đánh giá (%)"], fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.set_xlim(-0.04, 1.16)
    ax.set_ylim(-2, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8, color="#475569")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")

    ax.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6)

    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _short_model_tick(label):
    mapping = {
        "Tiếng Việt · Stage 3": "VN\nStage 3",
        "Tiếng Việt · Stage 2": "VN\nStage 2",
        "Tiếng Anh · Pretrained": "EN\nPretrained",
        "GPT": "GPT",
    }
    return mapping.get(label, label.replace(" · ", "\n"))


def show_comparison_line_chart(rows):
    labels = ["Gốc\n(0%)"] + [_short_model_tick(row["Mô hình"]) for row in rows]
    bonafide_vals = [0.0] + [
        float(row["BONAFIDE (%)"]) if row["BONAFIDE (%)"] is not None else np.nan
        for row in rows
    ]
    spoof_vals = [0.0] + [
        float(row["SPOOF (%)"]) if row["SPOOF (%)"] is not None else np.nan
        for row in rows
    ]
    conf_vals = [0.0] + [
        float(row["Tin cậy (%)"]) if row["Tin cậy (%)"] is not None else np.nan
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(3.9, 2.25), dpi=180, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    x = np.arange(len(labels))
    ax.axhline(50.0, color="#64748b", linestyle=":", linewidth=0.85, alpha=0.65, zorder=1)
    ax.grid(axis="y", color="#e2e8f0", linestyle="-", linewidth=0.65, zorder=0)
    ax.grid(axis="x", color="#f1f5f9", linestyle="-", linewidth=0.65, zorder=0)

    ax.plot(
        x,
        conf_vals,
        color="#2563eb",
        linewidth=2.0,
        linestyle="--",
        marker="D",
        markersize=5.0,
        markeredgecolor="#ffffff",
        markeredgewidth=1.1,
        label="Tin cậy",
        zorder=5,
    )
    ax.plot(
        x,
        bonafide_vals,
        color="#15803d",
        linewidth=2.0,
        marker="o",
        markersize=5.4,
        markeredgecolor="#ffffff",
        markeredgewidth=1.1,
        label="BONAFIDE",
        zorder=4,
    )
    ax.plot(
        x,
        spoof_vals,
        color="#dc2626",
        linewidth=2.0,
        marker="s",
        markersize=5.0,
        markeredgecolor="#ffffff",
        markeredgewidth=1.1,
        label="SPOOF",
        zorder=4,
    )

    for xi, b_val, s_val in zip(x[1:], bonafide_vals[1:], spoof_vals[1:]):
        if np.isfinite(b_val):
            offset = 7.0 if b_val <= 87.0 else -10.5
            ax.text(xi, b_val + offset, f"{b_val:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#14532d")
        if np.isfinite(s_val):
            offset = -10.0 if (np.isfinite(b_val) and abs(s_val - b_val) < 15 and s_val <= b_val) else (7.0 if s_val <= 87.0 else -10.5)
            ax.text(xi, s_val + offset, f"{s_val:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#7f1d1d")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, fontweight="bold", color="#0f172a")
    ax.set_xlim(-0.22, len(labels) - 0.72)
    ax.set_ylim(-3, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.3, color="#475569")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False, fontsize=7.5)

    st.pyplot(fig, width="stretch")
    plt.close(fig)


def show_gpt_confidence_chart(confidence, label, conf_lvl):
    val = confidence * 100.0
    color = "#15803d" if label == "BONAFIDE" else ("#b91c1c" if label == "SPOOF" else "#b45309")

    fig, ax = plt.subplots(figsize=(7.6, 1.35), dpi=180, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    y = np.array([0])
    ax.barh(y, [100.0], height=0.48, color="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8, zorder=1)
    ax.barh(y, [val], height=0.48, color=[color], edgecolor="none", zorder=3)
    ax.axvline(50.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    ax.text(
        min(val + 1.8, 102.0),
        0,
        f"{val:.1f}%",
        va="center",
        ha="left",
        fontsize=10,
        fontweight="bold",
        color="#0f172a",
    )

    ax.set_yticks(y)
    ax.set_yticklabels([f"Độ tin cậy GPT ({conf_lvl})"], fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8, color="#475569")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(axis="y", length=0, pad=8)

    st.pyplot(fig, width="stretch")
    plt.close(fig)


def confidence_level(value):
    if value >= 0.78:
        return "Cao"
    if value >= 0.45:
        return "Trung bình"
    return "Thấp"


def render_verdict_banner(tag, label, subtext, badge_text=None):
    if label == "BONAFIDE":
        css_class = "verdict-real"
    elif label == "SPOOF":
        css_class = "verdict-fake"
    else:
        css_class = "verdict-warn"

    badge_html = (
        f'<div class="verdict-badge">{html.escape(str(badge_text))}</div>'
        if badge_text
        else ""
    )
    st.markdown(f"""
    <div class="verdict-box {css_class}">
        <div>
            <div class="verdict-tag">{html.escape(str(tag))}</div>
            <div class="verdict-title">{html.escape(str(label))}</div>
            <div class="verdict-sub">{html.escape(str(subtext))}</div>
        </div>
        {badge_html}
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 7. HEADER
# ============================================================

st.markdown("""
<div class="topbar">
    <div class="topbar-main">
        <span class="topbar-brand">AASIST STUDIO</span>
        <span class="topbar-sep"></span>
        <span class="topbar-title">NHẬN DIỆN GIỌNG NÓI THẬT / GIẢ</span>
    </div>
    <div class="topbar-modes">TIẾNG VIỆT · TIẾNG ANH · GPT</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('<div class="section-label">Cấu hình mô hình</div>', unsafe_allow_html=True)

    selected_vn_key = st.selectbox(
        "Phiên bản Tiếng Việt",
        list(VN_MODELS.keys()),
        index=0,
    )
    gpt_response_language = st.selectbox(
        "Ngôn ngữ phân tích GPT",
        ["Tiếng Việt", "English"],
        index=0,
    )
    vn_info = VN_MODELS[selected_vn_key]
    en_ready = EN_MODEL["path"].exists()
    vn_ready = vn_info["path"].exists()
    gpt_ready = bool(os.getenv("GEMINI_API_KEY"))

    st.markdown('<div class="section-label" style="margin-top:16px;">Trạng thái hệ thống</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="status-row"><span>Mô hình Tiếng Việt</span>'
        f'<span class="{"status-ok" if vn_ready else "status-miss"}">{"Sẵn sàng" if vn_ready else "Thiếu file"}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="status-row"><span>Mô hình Tiếng Anh</span>'
        f'<span class="{"status-ok" if en_ready else "status-miss"}">{"Sẵn sàng" if en_ready else "Thiếu file"}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="status-row"><span>Kết nối GPT</span>'
        f'<span class="{"status-ok" if gpt_ready else "status-miss"}">{"Sẵn sàng" if gpt_ready else "Chưa cấu hình"}</span></div>',
        unsafe_allow_html=True,
    )

    sidebar_params_slot = st.container()


# ============================================================
# 9. KHÔNG GIAN LÀM VIỆC HỢP NHẤT (4 KHUNG)
# ============================================================

# --- KHUNG 01 & KHUNG 02: ĐẦU VÀO & NHẬN DIỆN ---
col_left, col_right = st.columns([1.0, 1.15], gap="large")

audio = None
metadata = None
payload = None
file_hash = None
filename = None
segment_start = 0.0
segment_mode = "auto"

with col_left:
    with st.container(border=True):
        st.markdown('<div class="section-label">01 · Âm thanh đầu vào</div>', unsafe_allow_html=True)

        source = st.radio(
            "Nguồn âm thanh",
            ["Tải file", "Thu âm"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if source == "Tải file":
            uploaded = st.file_uploader("Chọn tệp WAV hoặc FLAC", type=["wav", "flac"])
        else:
            uploaded = st.audio_input("Ghi âm trực tiếp", sample_rate=SAMPLE_RATE)

        if uploaded is not None:
            payload = uploaded.getvalue()
            file_hash = hashlib.sha256(payload).hexdigest()
            filename = getattr(uploaded, "name", "recorded_audio.wav")
            try:
                audio, metadata = cached_read_audio(payload)
                st.audio(payload)
                st.caption(
                    f"Tệp: {filename}  |  Thời lượng: {metadata['duration_seconds']:.2f}s  |  "
                    f"Tần số gốc: {metadata['original_sample_rate']} Hz"
                )

                if np.max(np.abs(audio)) < 1e-6:
                    st.warning("Tín hiệu âm thanh quá nhỏ hoặc im lặng.")
                    audio = None

                if audio is not None:
                    max_start = max(0.0, len(audio) / SAMPLE_RATE - WINDOW_SECONDS)
                    mode = st.radio(
                        "Đoạn phân tích",
                        ["Tự động (đa đoạn)", "Thủ công"],
                        horizontal=True,
                    )
                    if mode == "Thủ công" and max_start > 0:
                        segment_mode = "manual"
                        segment_start = st.slider(
                            "Bắt đầu (giây)",
                            min_value=0.0,
                            max_value=float(max_start),
                            value=0.0,
                        )
                    else:
                        segment_start = max_start / 2

                    segment_end = min(segment_start + WINDOW_SECONDS, len(audio) / SAMPLE_RATE)
                    if segment_mode == "auto" and max_start >= 0.5:
                        st.caption(f"Phân tích tổng hợp đa đoạn quanh {segment_start:.2f}s – {segment_end:.2f}s")
                    else:
                        st.caption(f"Đoạn chọn: {segment_start:.2f}s – {segment_end:.2f}s")

                    with st.expander("Biểu đồ Waveform & Spectrogram"):
                        st.image(render_audio_plots_png(file_hash, audio), width="stretch")

            except Exception as exc:
                st.error(f"Lỗi đọc tệp: {type(exc).__name__}: {exc}")
                audio = None
        else:
            st.caption("Chưa có dữ liệu âm thanh.")

with col_right:
    with st.container(border=True):
        st.markdown('<div class="section-label">02 · Nhận diện & Kết quả</div>', unsafe_allow_html=True)

        aasist_key = (file_hash, segment_mode, round(segment_start, 4)) if file_hash is not None else None

        btn_col1, btn_col2, btn_col3 = st.columns(3, gap="small")
        with btn_col1:
            run_vn = st.button(
                "Nhận diện Tiếng Việt",
                key="btn_vn",
                type="primary",
                width="stretch",
                disabled=(audio is None or not vn_ready),
            )
        with btn_col2:
            run_en = st.button(
                "Nhận diện Tiếng Anh",
                key="btn_en",
                type="primary",
                width="stretch",
                disabled=(audio is None or not en_ready),
            )
        with btn_col3:
            run_gpt_btn = st.button(
                "Nhận diện GPT",
                key="btn_gpt",
                type="primary",
                width="stretch",
                disabled=(payload is None),
            )

        if run_vn and audio is not None:
            try:
                with st.spinner("Đang nhận diện Tiếng Việt..."):
                    res = run_aasist(
                        "AASIST Tiếng Việt",
                        vn_info,
                        audio,
                        segment_mode=segment_mode,
                        segment_start=segment_start,
                    )
                res.update({
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "filename": filename,
                    "file_hash": file_hash,
                    "segment_start": segment_start,
                    "segment_mode": segment_mode,
                })
                st.session_state["last_aasist"] = {"key": aasist_key, "data": res}
                save_history(res)
            except Exception as exc:
                st.error(f"Lỗi suy luận Tiếng Việt: {type(exc).__name__}: {exc}")

        if run_en and audio is not None:
            try:
                with st.spinner("Đang nhận diện Tiếng Anh..."):
                    res = run_aasist(
                        EN_MODEL["name"],
                        EN_MODEL,
                        audio,
                        segment_mode=segment_mode,
                        segment_start=segment_start,
                    )
                res.update({
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "filename": filename,
                    "file_hash": file_hash,
                    "segment_start": segment_start,
                    "segment_mode": segment_mode,
                })
                st.session_state["last_aasist"] = {"key": aasist_key, "data": res}
                save_history(res)
            except Exception as exc:
                st.error(f"Lỗi suy luận Tiếng Anh: {type(exc).__name__}: {exc}")

        if run_gpt_btn and payload is not None:
            with st.spinner("Đang nhận diện bằng GPT..."):
                gpt_res = run_gpt(payload, filename, gpt_response_language)

            gpt_label = gpt_res["label"]
            conf = gpt_res["confidence"]
            bonafide_v = gpt_res["bonafide_probability"]
            spoof_v = gpt_res["spoof_probability"]

            history_entry = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "filename": filename,
                "file_hash": file_hash,
                "model_name": "GPT",
                "checkpoint": "GPT",
                "label": gpt_label,
                "bonafide": bonafide_v,
                "spoof": spoof_v,
                "threshold": None,
                "segment_start": 0.0,
                "inference_time": gpt_res["inference_time"],
                "reason": gpt_res["reason"],
            }
            st.session_state["last_gpt"] = {"key": file_hash, "data": gpt_res}
            if gpt_label in {"BONAFIDE", "SPOOF", "UNCERTAIN"}:
                save_history(history_entry)

        saved_aasist = st.session_state.get("last_aasist")
        saved_gpt = st.session_state.get("last_gpt")
        has_aasist = saved_aasist is not None and saved_aasist["key"] == aasist_key
        has_gpt = saved_gpt is not None and saved_gpt["key"] == file_hash

        if has_aasist:
            r = saved_aasist["data"]
            pred_conf = r.get("confidence", abs(r["bonafide"] - r["spoof"]))
            conf_lvl = confidence_level(pred_conf)
            sub = "Giọng nói thật" if r["label"] == "BONAFIDE" else "Giọng nói giả mạo / tổng hợp"
            render_verdict_banner(r["model_name"], r["label"], sub, badge_text=f"Tin cậy {pred_conf:.1%} · {conf_lvl}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Tin cậy ({conf_lvl})", f"{pred_conf:.1%}")
            m2.metric("Giọng thật", f"{r['bonafide']:.1%}")
            m3.metric("Giọng giả", f"{r['spoof']:.1%}")
            m4.metric("Thời gian", f"{r['inference_time']:.2f}s")

            if "model_certainty" in r:
                st.caption(
                    f"Cấu thành độ tin cậy — Phân tách mô hình: {r['model_certainty']:.0%} · "
                    f"Nhất quán ({r.get('num_windows', 1)} đoạn): {r.get('consistency_factor', 1.0):.0%} · "
                    f"Tín hiệu: {r.get('signal_factor', 1.0):.0%} · "
                    f"Thời lượng hiệu dụng: {r.get('duration_factor', 1.0):.0%}"
                )

            show_probability_chart(pred_conf, conf_lvl, r["bonafide"], r["spoof"])

            st.download_button(
                "Xuất kết quả JSON",
                data=json.dumps({**r, "confidence_level": conf_lvl}, ensure_ascii=False, indent=2),
                file_name="aasist_result.json",
                mime="application/json",
            )

        if has_gpt:
            g = saved_gpt["data"]
            if g["label"] == "BONAFIDE":
                g_sub = "Đánh giá của GPT: Giọng thật"
            elif g["label"] == "SPOOF":
                g_sub = "Đánh giá của GPT: Giọng giả mạo / tổng hợp"
            elif g["label"] == "UNCERTAIN":
                g_sub = "Đánh giá của GPT: Chưa đủ cơ sở kết luận"
            else:
                g_sub = "Không thể hoàn tất phân tích GPT"

            g_badge = f"Tin cậy {g['confidence']:.1%}" if g["confidence"] is not None else None
            render_verdict_banner("NHẬN DIỆN GPT", g["label"], g_sub, badge_text=g_badge)

            if g["confidence"] is not None:
                g_lvl = confidence_level(g["confidence"])
                gc1, gc2, gc3, gc4 = st.columns(4)
                gc1.metric(f"Tin cậy ({g_lvl})", f"{g['confidence']:.1%}")
                gc2.metric("Giọng thật", f"{g['bonafide_probability']:.1%}")
                gc3.metric("Giọng giả", f"{g['spoof_probability']:.1%}")
                gc4.metric("Thời gian", f"{g['inference_time']:.2f}s")
                show_gpt_confidence_chart(g["confidence"], g["label"], g_lvl)

            st.write(g["reason"])

        if not has_aasist and not has_gpt:
            st.caption("Chọn một phương thức nhận diện ở trên để xem kết quả.")


# --- CẬP NHẬT THÔNG SỐ PHÂN TÍCH Ở SIDEBAR TRÁI ---
def _spec_row(k, v):
    return (
        f'<div class="spec-row">'
        f'<span class="spec-key">{html.escape(str(k))}</span>'
        f'<span class="spec-val">{html.escape(str(v))}</span>'
        f'</div>'
    )


with sidebar_params_slot:
    st.markdown('<div class="section-label" style="margin-top:18px;">Thông số phân tích</div>', unsafe_allow_html=True)

    spec_rows = []
    if metadata is not None and filename is not None:
        seg_end = min(segment_start + WINDOW_SECONDS, metadata["duration_seconds"])
        spec_rows.extend([
            ("Tệp", filename),
            ("Thời lượng", f"{metadata['duration_seconds']:.2f} s"),
            ("Tần số gốc", f"{metadata['original_sample_rate']} Hz"),
            ("Chuẩn đầu vào", "Mono · 16 kHz · 64.600 mẫu"),
            ("Đoạn cắt", f"{segment_start:.2f}s – {seg_end:.2f}s"),
        ])

    if has_aasist:
        r = saved_aasist["data"]
        pred_conf = r.get("confidence", abs(r["bonafide"] - r["spoof"]))
        margin_val = r.get("margin")
        spec_rows.extend([
            ("Chế độ AASIST", r["model_name"]),
            ("Độ tin cậy", f"{pred_conf:.1%} ({confidence_level(pred_conf)})"),
            ("Số đoạn đánh giá", f"{r.get('num_windows', 1)} đoạn"),
            ("Nhất quán đa đoạn", f"{r.get('consistency_factor', 1.0):.1%}"),
            ("Chất lượng tín hiệu", f"{r.get('signal_factor', 1.0):.1%}"),
            ("Checkpoint", r["checkpoint"]),
            ("Epoch", r["epoch"] if r["epoch"] is not None else "—"),
            ("Thiết bị", str(r["device"]).upper()),
            ("Ngưỡng", f"{r['threshold']:.6f}" if r["threshold"] is not None else "—"),
            ("Score (B - S)", f"{r['score']:.6f}"),
            ("Margin (Score - Thr)", f"{margin_val:+.6f}" if margin_val is not None else "—"),
            ("Xử lý AASIST", f"{r['inference_time']:.3f} s"),
        ])

    if has_gpt:
        g = saved_gpt["data"]
        conf_txt = f"{g['confidence']:.1%}" if g["confidence"] is not None else "—"
        spec_rows.extend([
            ("Kết quả GPT", g["label"]),
            ("Độ tin cậy GPT", conf_txt),
            ("Xử lý GPT", f"{g['inference_time']:.3f} s"),
        ])

    if spec_rows:
        st.markdown("".join(_spec_row(k, v) for k, v in spec_rows), unsafe_allow_html=True)
    else:
        st.caption("Tải tệp và chạy nhận diện để xem thông số chi tiết.")


# --- KHUNG 03: SO SÁNH MÔ HÌNH ---
st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="section-label">03 · So sánh mô hình đã chạy</div>', unsafe_allow_html=True)

    history_files = get_history_files()
    file_choices = []
    if file_hash is not None:
        for h_hash, h_name, run_count in history_files:
            if h_hash == file_hash:
                file_choices.append((h_hash, h_name, f"{h_name} — {run_count} mô hình (Đang mở)"))
                break
    for h_hash, h_name, run_count in history_files:
        if h_hash != file_hash:
            file_choices.append((h_hash, h_name, f"{h_name} — {run_count} mô hình"))

    cmp_sel_col, cmp_btn_col = st.columns([2.4, 1.0], gap="medium")
    with cmp_sel_col:
        if file_choices:
            selected_compare_idx = st.selectbox(
                "Chọn tệp âm thanh đã chạy để so sánh",
                options=range(len(file_choices)),
                format_func=lambda idx: file_choices[idx][2],
                label_visibility="collapsed",
            )
            target_hash, target_filename, _ = file_choices[selected_compare_idx]
        else:
            target_hash, target_filename = None, None
            st.caption("Chưa có bản ghi âm nào đã chạy qua mô hình để so sánh.")
    with cmp_btn_col:
        compare_btn = st.button(
            "So sánh mô hình",
            key="btn_compare",
            type="primary",
            width="stretch",
            disabled=(target_hash is None),
        )

    if compare_btn and target_hash is not None:
        st.session_state["compared_file"] = {
            "file_hash": target_hash,
            "filename": target_filename,
        }

    compared_target = st.session_state.get("compared_file")
    if compared_target is not None:
        cmp_hash = compared_target["file_hash"]
        cmp_name = compared_target["filename"]
        filtered_rows = get_runs_for_file(cmp_hash)

        if not filtered_rows:
            st.session_state.pop("compared_file", None)
        else:
            run_models_txt = ", ".join(row["Mô hình"] for row in filtered_rows)
            st.markdown(
                f'<div class="status-row" style="margin-top:8px; margin-bottom:14px;">'
                f'<span>Đang so sánh bản ghi âm: <strong>{html.escape(str(cmp_name))}</strong> '
                f'<span style="color:#475569; font-weight:400;">({html.escape(run_models_txt)})</span></span>'
                f'<span class="status-ok">Đã chạy {len(filtered_rows)} mô hình</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            cmp_left, cmp_right = st.columns([2.35, 1.0], gap="medium")
            with cmp_left:
                st.dataframe(
                    pd.DataFrame(filtered_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Tin cậy (%)": st.column_config.ProgressColumn(
                            "Tin cậy (%)",
                            format="%.2f%%",
                            min_value=0.0,
                            max_value=100.0,
                        ),
                        "BONAFIDE (%)": st.column_config.ProgressColumn(
                            "BONAFIDE (%)",
                            format="%.2f%%",
                            min_value=0.0,
                            max_value=100.0,
                        ),
                        "SPOOF (%)": st.column_config.ProgressColumn(
                            "SPOOF (%)",
                            format="%.2f%%",
                            min_value=0.0,
                            max_value=100.0,
                        ),
                        "Thời gian (s)": st.column_config.NumberColumn("Thời gian (s)", format="%.3f s"),
                    },
                )
            with cmp_right:
                st.caption("Biểu đồ đối chiếu")
                show_comparison_line_chart(filtered_rows)


# --- KHUNG 04: LỊCH SỬ PHÂN TÍCH ---
st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="section-label">04 · Lịch sử phân tích</div>', unsafe_allow_html=True)

    history = get_history()
    if history.empty:
        st.caption("Chưa có dữ liệu.")
    else:
        total_runs = len(history)
        bonafide_runs = int((history["Kết quả"] == "BONAFIDE").sum())
        spoof_runs = int((history["Kết quả"] == "SPOOF").sum())

        hk1, hk2, hk3 = st.columns(3, gap="medium")
        hk1.metric("Tổng số lượt", total_runs)
        hk2.metric("BONAFIDE", bonafide_runs)
        hk3.metric("SPOOF", spoof_runs)

        st.dataframe(
            history,
            width="stretch",
            hide_index=True,
            column_config={
                "Thật (%)": st.column_config.ProgressColumn(
                    "Thật (%)",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Giả (%)": st.column_config.ProgressColumn(
                    "Giả (%)",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Xử lý (s)": st.column_config.NumberColumn("Xử lý (s)", format="%.2f s"),
            },
        )

        act1, act2 = st.columns([1, 3], gap="medium")
        with act1:
            st.download_button(
                "Xuất CSV",
                data=history.to_csv(index=False).encode("utf-8-sig"),
                file_name="aasist_history.csv",
                mime="text/csv",
                width="stretch",
            )
        with act2:
            with st.expander("Xóa dữ liệu lịch sử"):
                confirm = st.checkbox("Xác nhận xóa toàn bộ")
                if st.button("Xóa lịch sử", disabled=not confirm):
                    clear_history()
                    st.session_state.pop("compared_file", None)
                    st.rerun()
