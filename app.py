
import json
import sqlite3
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt

from models.AASIST import Model
from aasist_web_core import (
    predict,
    read_audio,
    prepare_window,
    SAMPLE_RATE,
    WINDOW_SECONDS,
)

# ============================================================
# 1. CẤU HÌNH
# ============================================================

st.set_page_config(
    page_title="AASIST Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
CONFIG_PATH = ROOT / "config" / "AASIST.conf"
DB_PATH = ROOT / "analysis_history.sqlite3"

MODEL_OPTIONS = {
    "Stage 4 — Đa ngôn ngữ": {
        "path": CHECKPOINT_DIR / "aasist_stage4_best.pt",
        "threshold": None,
        "description": "Mô hình đa ngôn ngữ, best epoch 2",
        "stage4": True,
    },
    "Stage 3 — Fine-tuning tiếng Việt": {
        "path": CHECKPOINT_DIR / "stage3_finetuning_best.pt",
        "threshold": 0.3241255283355713,
        "description": "Checkpoint tiếng Việt trước Stage 4",
    },
    "Stage 2 — Thích nghi tiếng Việt": {
        "path": CHECKPOINT_DIR / "stage2_adaptation_best.pt",
        "threshold": 0.28905153274536133,
        "description": "Mô hình sau giai đoạn thích nghi",
    },
    "Checkpoint aasist_vn_best": {
        "path": CHECKPOINT_DIR / "aasist_vn_best.pt",
        "threshold": None,
        "description": "Cần xác minh phiên bản và ngưỡng trước khi phân loại",
    },
    "AASIST gốc — Pretrained": {
        "path": ROOT / "models" / "weights" / "AASIST.pth",
        "threshold": None,
        "description": "Trọng số gốc của project",
    },
}

# ============================================================
# 2. CSS GIAO DIỆN
# ============================================================

st.markdown("""
<style>
.stApp {
    background: #f5f7fc;
}
.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
}
[data-testid="stSidebar"] {
    background: #10294b;
}
[data-testid="stSidebar"] * {
    color: #f0f5ff;
}
[data-testid="stSidebar"] input {
    color: #172c49;
}
.hero {
    background: linear-gradient(115deg, #10294b, #2462a5);
    border-radius: 22px;
    padding: 30px 35px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 {
    color: white;
    margin: 0 0 10px;
    font-size: 2.1rem;
}
.hero p {
    color: #c8dbf4;
    margin: 0;
}
.small-title {
    font-size: 12px;
    letter-spacing: 1.5px;
    font-weight: 700;
    color: #4779b7;
}
.result-real {
    background: #e7f6ed;
    color: #12643b;
    border: 1px solid #bce5c9;
    border-radius: 16px;
    padding: 22px;
}
.result-fake {
    background: #fff0ed;
    color: #a52c25;
    border: 1px solid #f4c3bb;
    border-radius: 16px;
    padding: 22px;
}
.result-real h2, .result-fake h2 {
    margin: 0;
}
[data-testid="stMetric"] {
    background: #edf3fb;
    border: 1px solid #dfe8f5;
    padding: 14px;
    border-radius: 13px;
}
.stButton > button[kind="primary"] {
    background: #2563eb;
    border-radius: 12px;
    min-height: 45px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LƯU LỊCH SỬ VĨNH VIỄN BẰNG SQLITE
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
                id,
                created_at,
                filename,
                model_name,
                label,
                bonafide_score,
                spoof_score,
                inference_time
            FROM analysis_history
            ORDER BY id DESC
        """, conn)


def clear_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM analysis_history")


init_db()


# ============================================================
# 4. LOAD CHECKPOINT
# ============================================================

def get_model_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy config: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    return config["model_config"]


def safe_load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def extract_weights(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint không phải dictionary.")

    for key in ("model", "model_state_dict", "state_dict"):
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]

    # Một số checkpoint gốc lưu trực tiếp state_dict.
    if checkpoint and all(
        isinstance(key, str) for key in checkpoint
    ):
        return checkpoint

    raise ValueError("Không tìm thấy trọng số mô hình.")


@st.cache_resource(show_spinner="Đang tải AASIST...")
def load_model(path_string, version):
    path = Path(path_string)

    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {path}"
        )

    checkpoint = safe_load(path)

    if isinstance(checkpoint, dict):
        config = checkpoint.get("model_config")
    else:
        config = None

    if config is None:
        config = get_model_config()

    model = Model(config)

    weights = extract_weights(checkpoint)

    weights = {
        key.removeprefix("module."): value
        for key, value in weights.items()
    }

    model.load_state_dict(weights, strict=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)
    model.eval()

    return model, device, checkpoint


def checkpoint_version(path):
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


# ============================================================
# 5. SUY LUẬN
# ============================================================

def decision_settings(info, checkpoint, profile):
    if info.get("stage4"):
        if checkpoint.get("score_type") != "logit_margin" or checkpoint.get("label_map") != {"spoof": 0, "bonafide": 1}:
            raise ValueError("Metadata Stage 4 không hợp lệ")
        key = {"Đa ngôn ngữ": "pooled_threshold", "Tiếng Anh": "en_threshold", "Tiếng Việt": "vi_threshold"}[profile]
        return float(checkpoint["dev_metrics"][key]), "logit_margin"
    return info["threshold"], "bonafide_softmax_probability"


def run_model(model_name, window, profile="Đa ngôn ngữ"):
    info = MODEL_OPTIONS[model_name]
    path = info["path"]

    model, device, checkpoint = load_model(
        str(path),
        checkpoint_version(path),
    )

    start_time = perf_counter()

    threshold, score_type = decision_settings(info, checkpoint, profile)
    result = predict(model, device, window, threshold, score_type)
    result["threshold_profile"] = profile if info.get("stage4") else "legacy"

    result["inference_time"] = (
        perf_counter() - start_time
    )
    result["device"] = str(device)
    result["checkpoint"] = path.name
    result["model_name"] = model_name

    if isinstance(checkpoint, dict):
        result["epoch"] = checkpoint.get("epoch")
    else:
        result["epoch"] = None

    return result


# ============================================================
# 6. BIỂU ĐỒ ÂM THANH
# ============================================================

def show_audio_plots(audio):
    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 5),
        constrained_layout=True,
    )

    step = max(1, len(audio) // 20000)

    times = (
        np.arange(0, len(audio), step) / SAMPLE_RATE
    )

    axes[0].plot(
        times,
        audio[::step],
        linewidth=0.7,
        color="#2563eb",
    )

    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Thời gian (giây)")
    axes[0].set_ylabel("Biên độ")
    axes[0].grid(alpha=0.2)

    axes[1].specgram(
        audio,
        NFFT=512,
        Fs=SAMPLE_RATE,
        noverlap=256,
        cmap="magma",
    )

    axes[1].set_title("Spectrogram")
    axes[1].set_xlabel("Thời gian (giây)")
    axes[1].set_ylabel("Tần số (Hz)")

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 7. HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div style="font-size:12px;letter-spacing:2px;
                color:#a5ccff;font-weight:bold">
        AASIST STUDIO · VOICE ANTI-SPOOFING
    </div>
    <h1>🎙️ AI Voice Deepfake Detector</h1>
    <p>
        Phát hiện giọng nói thật và giọng nói giả bằng
        mô hình AASIST. Hỗ trợ phân tích âm thanh,
        so sánh checkpoint và theo dõi lịch sử.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🧠 AASIST Studio")
    st.caption("Không gian nghiên cứu và phân tích")

    st.divider()

    st.subheader("Mô hình phân tích")

    selected_model = st.selectbox(
        "Chọn phiên bản",
        list(MODEL_OPTIONS.keys()),
        index=0,
    )

    profile = st.selectbox("Ngưỡng Stage 4", ["Đa ngôn ngữ", "Tiếng Anh", "Tiếng Việt"])
    model_info = MODEL_OPTIONS[selected_model]

    st.caption(model_info["description"])

    if model_info["path"].exists():
        st.success("Checkpoint đã sẵn sàng")
    else:
        st.error("Chưa tìm thấy checkpoint")

    with st.expander("Thông tin kỹ thuật"):
        st.write("Checkpoint:")
        st.code(str(model_info["path"]))

        st.write("Sample rate: 16 kHz")
        st.write("Input: 64.600 samples")
        st.write("Nhãn: 0=SPOOF, 1=BONAFIDE")

        if model_info.get("stage4"):
            try:
                _, _, ckpt = load_model(str(model_info["path"]), checkpoint_version(model_info["path"]))
                threshold, _ = decision_settings(model_info, ckpt, profile)
                st.write("Logit margin threshold:", round(threshold, 6))
            except Exception as exc:
                st.error(str(exc))
        elif model_info["threshold"] is None:
            st.warning(
                "Checkpoint chưa có threshold "
                "được hiệu chỉnh trên Dev."
            )
        else:
            st.write(
                "Threshold Bonafide:",
                round(model_info["threshold"], 6),
            )

    st.divider()

    st.info(
        "AASIST phân tích tín hiệu âm thanh, "
        "không cần nhận dạng nội dung hoặc "
        "tự xác định ngôn ngữ."
    )


# ============================================================
# 9. TABS
# ============================================================

tab_analyze, tab_compare, tab_history = st.tabs([
    "🎙️ Phân tích âm thanh",
    "📊 So sánh mô hình",
    "🕘 Lịch sử phân tích",
])


# ============================================================
# 10. INPUT DÙNG CHUNG
# ============================================================

with tab_analyze:
    col_left, col_right = st.columns(
        [1.1, 1],
        gap="large",
    )

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="small-title">'
                'BƯỚC 01 · AUDIO INPUT</div>',
                unsafe_allow_html=True,
            )

            st.subheader("Âm thanh đầu vào")

            source = st.radio(
                "Nguồn âm thanh",
                ["Tải file", "Thu âm"],
                horizontal=True,
            )

            if source == "Tải file":
                uploaded = st.file_uploader(
                    "Chọn file WAV hoặc FLAC",
                    type=["wav", "flac"],
                )
            else:
                uploaded = st.audio_input(
                    "Ghi âm bằng micro",
                    sample_rate=SAMPLE_RATE,
                )

            audio = None
            metadata = None
            window = None
            payload = None
            segment_start = 0.0

            if uploaded is not None:
                payload = uploaded.getvalue()

                try:
                    audio, metadata = read_audio(payload)

                    st.audio(
                        audio,
                        sample_rate=SAMPLE_RATE,
                    )

                    st.caption(
                        f"Thời lượng: "
                        f"{metadata['duration_seconds']:.2f}s"
                        f" · Sample rate: "
                        f"{metadata['original_sample_rate']} Hz"
                    )

                    if np.max(np.abs(audio)) < 1e-6:
                        st.warning(
                            "Âm thanh gần như im lặng."
                        )
                        audio = None

                    if audio is not None:
                        st.markdown("#### Chọn đoạn phân tích")

                        mode = st.radio(
                            "Chế độ",
                            [
                                "Tự động — Cắt giữa",
                                "Thủ công — Chọn thời điểm",
                            ],
                            horizontal=True,
                        )

                        max_start = max(
                            0.0,
                            len(audio) / SAMPLE_RATE
                            - WINDOW_SECONDS,
                        )

                        if (
                            mode.startswith("Thủ công")
                            and max_start > 0
                        ):
                            segment_start = st.slider(
                                "Bắt đầu từ (giây)",
                                min_value=0.0,
                                max_value=float(max_start),
                                value=0.0,
                            )

                            window = prepare_window(
                                audio,
                                start_seconds=segment_start,
                                profile="vn",
                            )

                        else:
                            segment_start = max_start / 2

                            window = prepare_window(
                                audio,
                                start_seconds=None,
                                profile="vn",
                            )

                        segment_end = min(
                            segment_start + WINDOW_SECONDS,
                            len(audio) / SAMPLE_RATE,
                        )

                        st.caption(
                            f"Đang chọn đoạn "
                            f"{segment_start:.2f}–"
                            f"{segment_end:.2f} giây."
                        )

                        with st.expander(
                            "〰️ Waveform & Spectrogram"
                        ):
                            show_audio_plots(audio)

                except Exception as exc:
                    st.error(
                        f"Lỗi đọc audio: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    audio = None
                    window = None

            else:
                st.info(
                    "Tải file hoặc ghi âm "
                    "để bắt đầu phân tích."
                )

    # ========================================================
    # 11. KẾT QUẢ
    # ========================================================

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="small-title">'
                'BƯỚC 02 · AI INFERENCE</div>',
                unsafe_allow_html=True,
            )

            st.subheader("Kết quả nhận diện")

            run = st.button(
                "🔎 Phân tích âm thanh",
                type="primary",
                use_container_width=True,
                disabled=(
                    window is None
                    or not model_info["path"].exists()
                ),
            )

            signature = None

            if payload is not None:
                signature = (
                    hashlib.sha256(payload).hexdigest(),
                    selected_model,
                    profile,
                    round(segment_start, 4),
                )

            if run:
                try:
                    with st.spinner(
                        "AASIST đang phân tích..."
                    ):
                        result = run_model(
                            selected_model,
                            window,
                            profile,
                        )

                    result.update({
                        "created_at": (
                            datetime.now().isoformat(
                                timespec="seconds"
                            )
                        ),
                        "filename": uploaded.name,
                        "file_hash": signature[0],
                        "segment_start": segment_start,
                    })

                    st.session_state["last_result"] = {
                        "signature": signature,
                        "data": result,
                    }

                    save_history(result)

                except Exception as exc:
                    st.error(
                        f"Lỗi suy luận: "
                        f"{type(exc).__name__}: {exc}"
                    )

            saved = st.session_state.get(
                "last_result"
            )

            if (
                saved is not None
                and saved["signature"] == signature
            ):
                result = saved["data"]

                if result["label"] == "BONAFIDE":
                    st.markdown("""
                    <div class="result-real">
                        <h2>✓ BONAFIDE</h2>
                        <p>Giọng thật — dự đoán của AI</p>
                    </div>
                    """, unsafe_allow_html=True)

                elif result["label"] == "SPOOF":
                    st.markdown("""
                    <div class="result-fake">
                        <h2>⚠ SPOOF</h2>
                        <p>Giọng giả — dự đoán của AI</p>
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    st.warning(
                        "Checkpoint chưa có ngưỡng "
                        "phân loại được hiệu chỉnh. "
                        "Chỉ hiển thị điểm hai lớp."
                    )

                a, b, c = st.columns(3)

                a.metric(
                    "Giọng thật",
                    f"{result['bonafide']:.1%}",
                )
                b.metric(
                    "Giọng giả",
                    f"{result['spoof']:.1%}",
                )
                c.metric(
                    "Suy luận",
                    f"{result['inference_time']:.2f}s",
                )

                st.write("**Điểm BONAFIDE**")
                st.progress(result["bonafide"])

                st.write("**Điểm SPOOF**")
                st.progress(result["spoof"])

                st.caption(
                    "Điểm softmax chưa được hiệu chuẩn, "
                    "không phải xác suất chắc chắn "
                    "giọng thật hoặc giả."
                )

                with st.expander(
                    "🔧 Chi tiết kỹ thuật"
                ):
                    st.write(
                        "Checkpoint:",
                        result["checkpoint"],
                    )
                    st.write(
                        "Epoch:",
                        result["epoch"],
                    )
                    st.write(
                        "Thiết bị:",
                        result["device"],
                    )
                    st.write(
                        "Threshold:",
                        result["threshold"],
                    )

                st.write("Score type:", result.get("score_type"))
                st.write("Logit margin:", result.get("score"))
                st.write("Threshold profile:", result.get("threshold_profile"))

                st.download_button(
                    "📥 Xuất kết quả JSON",
                    data=json.dumps(
                        result,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    file_name="aasist_result.json",
                    mime="application/json",
                )

            else:
                st.info(
                    "Kết quả sẽ hiển thị sau "
                    "khi nhấn Phân tích âm thanh."
                )


# ============================================================
# 12. SO SÁNH MÔ HÌNH
# ============================================================

with tab_compare:
    st.subheader("📊 So sánh các checkpoint AASIST")

    st.write(
        "Sử dụng cùng một đoạn âm thanh "
        "để kiểm tra sự khác biệt giữa "
        "các giai đoạn huấn luyện."
    )

    st.info(
        "AASIST gốc được giữ lại để đối chứng. "
        "Nếu chưa có ngưỡng Dev tương ứng, "
        "hệ thống chỉ hiển thị điểm hai lớp."
    )

    compare_button = st.button(
        "▶️ Chạy so sánh mô hình",
        disabled=window is None,
        use_container_width=True,
    )

    if compare_button:
        rows = []

        with st.spinner(
            "Đang chạy các checkpoint..."
        ):
            for name, info in MODEL_OPTIONS.items():
                if not info["path"].exists():
                    rows.append({
                        "Mô hình": name,
                        "BONAFIDE": None,
                        "SPOOF": None,
                        "Dự đoán": "Thiếu checkpoint",
                    })
                    continue

                try:
                    output = run_model(name, window, profile)

                    rows.append({
                        "Mô hình": name,
                        "BONAFIDE": round(
                            output["bonafide"] * 100, 2
                        ),
                        "SPOOF": round(
                            output["spoof"] * 100, 2
                        ),
                        "Dự đoán": output["label"],
                    })

                except Exception as exc:
                    rows.append({
                        "Mô hình": name,
                        "BONAFIDE": None,
                        "SPOOF": None,
                        "Dự đoán": (
                            f"Lỗi: {type(exc).__name__}: {exc}"
                        ),
                    })

        st.session_state["comparison"] = {
            "signature": (
                hashlib.sha256(payload).hexdigest(),
                round(segment_start, 4),
                profile,
            ),
            "rows": rows,
        }

    comparison = st.session_state.get("comparison")

    if comparison is not None and payload is not None:
        compare_signature = (
            hashlib.sha256(payload).hexdigest(),
            round(segment_start, 4),
            profile,
        )

        if comparison["signature"] == compare_signature:
            df_compare = pd.DataFrame(
                comparison["rows"]
            )

            st.dataframe(
                df_compare,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Stage 4 dùng logit margin và ngưỡng Dev theo chế độ đã chọn. "
                "Stage 2–3 giữ ngưỡng softmax cũ; checkpoint chưa xác minh ngưỡng chỉ hiển thị điểm."
            )


# ============================================================
# 13. LỊCH SỬ PHÂN TÍCH
# ============================================================

with tab_history:
    st.subheader("🕘 Lịch sử phân tích")

    st.caption(
        "Lịch sử được lưu vào SQLite "
        "và vẫn tồn tại sau khi đóng Streamlit."
    )

    history = get_history()

    if history.empty:
        st.info("Chưa có lượt phân tích nào.")

    else:
        st.metric(
            "Tổng số lượt phân tích",
            len(history),
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "📥 Xuất lịch sử CSV",
            data=history.to_csv(index=False).encode(
                "utf-8-sig"
            ),
            file_name="aasist_history.csv",
            mime="text/csv",
        )

        with st.expander("Quản lý lịch sử"):
            confirm = st.checkbox(
                "Tôi xác nhận muốn xóa lịch sử"
            )

            if st.button(
                "🗑️ Xóa toàn bộ lịch sử",
                disabled=not confirm,
            ):
                clear_history()
                st.rerun()


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "AASIST Studio · Voice Anti-Spoofing Research · "
    "Kết quả thực nghiệm, chưa bảo đảm nhận diện "
    "chính xác trên mọi nguồn deepfake."
)
