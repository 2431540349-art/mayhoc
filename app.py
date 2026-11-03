"""Run from the existing AASIST project: python -m streamlit run app.py."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from aasist_web_core import (
    SAMPLE_RATE, WINDOW_SECONDS, default_checkpoint, load_aasist,
    predict, prepare_window, read_audio, resolve_path,
)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "AASIST.conf"


@st.cache_resource(max_entries=2)
def cached_model(config_text, checkpoint_path, version):
    # version=(mtime_ns, size) invalidates cache when a trained file is replaced.
    return load_aasist(config_text, checkpoint_path)


@st.cache_data(max_entries=4, ttl=600, show_spinner=False)
def decoded_audio(payload):
    return read_audio(payload)


def audio_charts(audio):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.5), constrained_layout=True)
    step = max(1, len(audio) // 24000)
    axes[0].plot(np.arange(0, len(audio), step) / SAMPLE_RATE, audio[::step],
                 color="#2563eb", linewidth=0.6)
    axes[0].set(title="Waveform — toàn bộ bản ghi", xlabel="Thời gian (s)", ylabel="Biên độ")
    axes[0].grid(alpha=0.15)
    nfft = min(512, len(audio))
    if nfft >= 2:
        axes[1].specgram(audio, NFFT=nfft, Fs=SAMPLE_RATE,
                         noverlap=nfft // 2, cmap="magma")
    axes[1].set(title="Spectrogram — toàn bộ bản ghi", xlabel="Thời gian (s)", ylabel="Tần số (Hz)")
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.set_page_config(page_title="AASIST • Voice Detector", page_icon="🎙️", layout="wide")
    st.markdown("""<style>
    :root {--ink:#142d4e;--muted:#64748b;--blue:#2563eb;--line:#e3eaf4}
    .stApp {background:#f3f6fc;color:var(--ink)}
    .block-container {max-width:1360px;padding-top:2rem;padding-bottom:3rem}
    [data-testid="stHeader"] {background:transparent}
    [data-testid="stSidebar"] {background:#112b4d}
    [data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,[data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#e2ebf8}
    [data-testid="stSidebar"] [data-testid="stAlert"] p {color:#142d4e}
    [data-testid="stSidebar"] [data-baseweb="select"] {color:#142d4e}
    h1,h2,h3 {color:var(--ink);letter-spacing:-.035em}
    h3 {font-size:1.15rem!important;font-weight:750!important}
    .st-key-audio_panel,.st-key-result_panel {border:1px solid var(--line)!important;
      background:white;border-radius:20px!important;padding:1.5rem!important;
      box-shadow:0 5px 22px #17335b05}
    [data-testid="stMetric"] {background:#f3f7fd;padding:14px;border:1px solid #e7edf6;border-radius:12px}
    [data-testid="stMetricLabel"] {font-size:.78rem;color:var(--muted)}
    [data-testid="stMetricValue"] {font-size:1.45rem;font-weight:750}
    [data-testid="stFileUploader"] {background:#f7faff;border-radius:14px;padding:.25rem}
    [data-testid="stBaseButton-primary"] {background:#2563eb;border:0;border-radius:12px;
      min-height:48px;box-shadow:0 5px 14px #2563eb25}
    [data-testid="stBaseButton-secondary"] {border-radius:10px;border-color:#dce5f2}
    [data-testid="stAudio"] {margin:12px 0}
    .brand-line {display:flex;align-items:center;justify-content:space-between;margin-bottom:20px;
      color:#61748f;font-size:11px;font-weight:750;letter-spacing:2px;gap:10px;flex-wrap:wrap}
    .brand {color:#15345b;font-size:14px;letter-spacing:1px}
    .brand b {display:inline-block;background:#2563eb;color:white;border-radius:9px;
      padding:7px 10px;margin-right:9px;letter-spacing:0}
    .hero {position:relative;overflow:hidden;border-radius:24px;background:linear-gradient(120deg,#10294b,#19447a);
      padding:36px 40px;color:white;display:flex;justify-content:space-between;align-items:center;gap:24px}
    .hero h1 {font-size:clamp(28px,3.2vw,42px);line-height:1.16!important;color:white;
      margin:10px 0 14px;padding:0!important;font-weight:800;letter-spacing:-1.3px}
    .hero p {color:#b9cce7;margin:0;max-width:560px;font-size:14px;line-height:1.7}
    .eyebrow {font-size:10px;letter-spacing:2.4px;color:#95bfff;font-weight:750}
    .hero-art {min-width:220px;border:1px solid #ffffff20;border-radius:18px;padding:26px;
      background:#ffffff08;display:flex;flex-direction:column;align-items:center}
    .hero-wave {height:64px;display:flex;align-items:center;gap:5px}
    .hero-wave i {display:block;width:5px;border-radius:8px;background:linear-gradient(#6bd9e9,#81a8ff)}
    .hero-art small {font-size:9px;letter-spacing:2px;color:#abc7eb;margin-top:14px}
    .steps {display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:20px 0 24px}
    .step {padding:13px;background:#ffffff;border:1px solid #e1e9f4;border-radius:12px;
      font-size:12px;color:#586b85;display:flex;align-items:center;gap:9px}
    .step b {background:#edf3ff;color:#2563eb;border-radius:8px;font-size:11px;padding:5px 7px}
    .empty-result {text-align:center;border:1px dashed #d7e2f0;border-radius:16px;
      padding:35px 20px;background:#f9fbff;margin:14px 0}
    .empty-result .orb {display:inline-grid;place-items:center;width:65px;height:65px;
      border-radius:50%;background:#eaf1ff;color:#2563eb;font-size:27px;margin-bottom:16px}
    .empty-result h4 {color:#193a65;font-size:17px;margin:0 0 8px}
    .empty-result p {color:#73849b;font-size:13px;line-height:1.7;margin:0}
    .section-note {font-size:12px;color:#71829a;margin-bottom:12px}
    .footer-note {color:#7c8ca3;font-size:11px;text-align:center;margin-top:20px}
    @media(max-width:700px){.hero{padding:26px}.hero-art{display:none}
      .steps{grid-template-columns:repeat(2,1fr)}.brand-line{letter-spacing:1px}
      .st-key-audio_panel,.st-key-result_panel{padding:1rem!important}}
    </style>""", unsafe_allow_html=True)
    st.markdown("""<div class="brand-line"><div class="brand"><b>◉</b>AASIST STUDIO</div>
    <span>VOICE ANTI-SPOOFING · EN / VI</span></div>
    <div class="hero"><div><div class="eyebrow">PHÂN TÍCH ÂM THANH BẰNG AI</div>
    <h1>Kiểm tra giọng nói giả mạo.</h1>
    <p>Tải bản ghi hoặc thu âm trực tiếp, nghe lại và phân tích với mô hình AASIST dành cho tiếng Anh hoặc tiếng Việt.</p></div>
    <div class="hero-art" aria-hidden="true"><div class="hero-wave">
    <i style="height:12px"></i><i style="height:25px"></i><i style="height:43px"></i>
    <i style="height:29px"></i><i style="height:60px"></i><i style="height:46px"></i>
    <i style="height:34px"></i><i style="height:64px"></i><i style="height:41px"></i>
    <i style="height:53px"></i><i style="height:30px"></i><i style="height:45px"></i>
    <i style="height:22px"></i><i style="height:13px"></i></div><small>AUDIO SIGNAL / AASIST</small></div></div>
    <div class="steps"><div class="step"><b>01</b>Chuẩn bị âm thanh</div>
    <div class="step"><b>02</b>Nghe lại bản ghi</div><div class="step"><b>03</b>Chọn mô hình</div>
    <div class="step"><b>04</b>Phân tích tín hiệu</div><div class="step"><b>05</b>Xem kết quả</div></div>
    """, unsafe_allow_html=True)
    config_text = None
    config = {}
    config_error = None
    try:
        config_text = CONFIG_PATH.read_text(encoding="utf-8")
        config = json.loads(config_text)
        if not isinstance(config.get("model_config"), dict):
            raise ValueError("Thiếu model_config trong cấu hình.")
    except (OSError, ValueError, AttributeError) as error:
        config_error = str(error)
        config = {}

    with st.sidebar:
        st.markdown("### Không gian phân tích")
        st.caption("Chọn mô hình phù hợp với bản ghi của bạn.")
        st.divider()
        language_label = st.selectbox("Ngôn ngữ đầu vào", ["Tiếng Việt", "Tiếng Anh"])
        language = "vn" if language_label == "Tiếng Việt" else "en"
        st.caption("Chọn ngôn ngữ để dùng checkpoint tương ứng; ứng dụng không tự nhận diện ngôn ngữ.")
        if language == "vn":
            vn_choice = st.selectbox(
                "Phiên bản AASIST tiếng Việt",
                ["Fine-tuned Epoch 2 (khuyến nghị)", "Epoch 6 (đối chứng)"],
                help="Fine-tuned Epoch 2 kế thừa trọng số từ Epoch 6; không cần nạp hai mô hình cùng lúc."
            )
            default = ROOT / "checkpoints" / (
                "aasist_vn_finetuned_best.pt"
                if vn_choice.startswith("Fine-tuned") else "aasist_vn_best.pt"
            )
        else:
            default = default_checkpoint(ROOT, config, language)
        checkpoint_text = st.text_input(
            "Đường dẫn checkpoint", value=str(default), key=f"path_{language}_{default.name}"
        )
        checkpoint = resolve_path(ROOT, checkpoint_text)
        ready = config_error is None and checkpoint.is_file()
        if config_error:
            st.warning("Chưa đọc được config/AASIST.conf. Cần chạy trong project AASIST hiện tại.")
        elif not checkpoint.is_file():
            st.warning("Không tìm thấy checkpoint tiếng Việt đã chọn trong thư mục checkpoints."
                       if language == "vn" else "Chưa tìm thấy checkpoint tiếng Anh.")
        else:
            st.success(f"Đã tìm thấy file: {checkpoint.name}")
        profile_label = st.selectbox("Tiền xử lý theo lúc train",
                                    ["VN: Kaggle Eval (repeat padding)", "EN: repeat padding"],
                                    index=0 if language == "vn" else 1, key=f"profile_{language}")
        profile = "vn" if profile_label.startswith("VN") else "en"
        st.caption("Tiền xử lý: mono, resample 16 kHz, repeat padding, cắt giữa nếu dài hơn 64.600 mẫu.")
        with st.expander("Thông tin kỹ thuật"):
            st.write("Mono · 16.000 Hz · 64.600 mẫu/đoạn")
            st.write("Nhãn 0: SPOOF · Nhãn 1: BONAFIDE")
            st.write("Sử dụng logits gốc, không cộng điểm bù.")
            if config_error:
                st.code(config_error)

    left, right = st.columns([1.15, 1], gap="large")
    with left, st.container(border=False, key="audio_panel"):
        st.subheader("01 / Âm thanh đầu vào")
        st.markdown('<div class="section-note">Chọn một nguồn âm thanh để bắt đầu phiên phân tích.</div>', unsafe_allow_html=True)
        source = st.radio("Nguồn âm thanh", ["Tải file", "Microphone"], horizontal=True)
        if source == "Tải file":
            selected = st.file_uploader("Chọn WAV hoặc FLAC · tối đa 25 MB / 120 giây", type=["wav", "flac"])
        else:
            selected = st.audio_input("Bấm thu âm, nói rồi bấm dừng", sample_rate=SAMPLE_RATE)
            st.caption("Cho phép trình duyệt truy cập micro. Dùng localhost hoặc HTTPS. Phân tích sau khi dừng thu.")
        payload = selected.getvalue() if selected is not None else None
        name = (getattr(selected, "name", "recording.wav") if source == "Tải file" else "microphone.wav")
        audio = None
        metadata = None
        start = 0.0
        crop_mode = st.radio("Cách chọn đoạn phân tích", ["Kaggle Eval (cắt giữa)", "Chọn đoạn thủ công"], horizontal=True)
        if payload is not None:
            try:
                audio, metadata = decoded_audio(payload)
                st.audio(audio, sample_rate=SAMPLE_RATE)
                a, b, c = st.columns(3)
                a.metric("Thời lượng", f"{metadata['duration_seconds']:.2f} s")
                b.metric("Tần số gốc", f"{metadata['original_sample_rate']:,} Hz")
                c.metric("Số kênh gốc", metadata["channels"])
                if float(np.max(np.abs(audio))) < 1e-6:
                    st.warning("Bản ghi im lặng hoặc âm lượng quá nhỏ. Hãy chọn bản ghi khác.")
                    audio = None
                elif metadata["duration_seconds"] > WINDOW_SECONDS and crop_mode == "Chọn đoạn thủ công":
                    start = st.slider("Bắt đầu đoạn phân tích (giây)", 0.0,
                                      float(metadata["duration_seconds"] - WINDOW_SECONDS), 0.0,
                                      key=hashlib.sha256(payload).hexdigest())
                if audio is not None:
                    if crop_mode == "Kaggle Eval (cắt giữa)" and len(audio) > 64600:
                        start = (len(audio) - 64600) // 2 / SAMPLE_RATE
                    end = min(start + WINDOW_SECONDS, metadata["duration_seconds"])
                    st.caption(f"Kết quả chỉ áp dụng đoạn {start:.2f}–{end:.2f} giây được chọn.")
                    with st.expander("Xem waveform & spectrogram"):
                        audio_charts(audio)
            except Exception as error:
                st.error(f"Không đọc được âm thanh: {error}")
                audio = None
        else:
            st.info("Chọn file hoặc thu âm để bắt đầu. Có thể nghe lại và xem biểu đồ khi chưa có model.")

    # Bind the result to the precise input, language, checkpoint version and segment.
    stamp = None
    if checkpoint.is_file():
        stat = checkpoint.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
    signature = (hashlib.sha256(payload).hexdigest() if payload else None,
                 language, str(checkpoint), stamp, profile, crop_mode, start, config_text)
    with right, st.container(border=False, key="result_panel"):
        st.subheader("02 / Kết quả phân tích")
        st.markdown('<div class="section-note">BONAFIDE · Giọng thật &nbsp; / &nbsp; SPOOF · Giả mạo</div>', unsafe_allow_html=True)
        clicked = st.button("Phân tích âm thanh", type="primary",
                            disabled=audio is None or not ready, width="stretch")
        if clicked:
            # A failed rerun must never keep a previous successful result visible.
            st.session_state.pop("analysis", None)
            try:
                with st.spinner("Đang nạp AASIST và phân tích…"):
                    model, device, model_info = cached_model(config_text, str(checkpoint), stamp)
                    window = prepare_window(audio, None if crop_mode == "Kaggle Eval (cắt giữa)" else start, profile)
                    began = perf_counter()
                    probabilities = predict(model, device, window, threshold=model_info["threshold"])
                    elapsed = perf_counter() - began
                label = probabilities["label"]
                record = {"time_utc": datetime.now(timezone.utc).isoformat(), "file": name,
                          "language": language_label, **probabilities,
                           "epoch": model_info["epoch"], "threshold_source": model_info["threshold_source"],
                          "crop_mode": crop_mode, "segment_start_seconds": start,
                          "segment_end_seconds": min(start + WINDOW_SECONDS, metadata["duration_seconds"]),
                          "checkpoint": checkpoint.name, "checkpoint_mtime_ns": stamp[0],
                          "audio_sha256": signature[0], "profile": profile,
                          "device": str(device), "inference_seconds": elapsed,
                          "confidence_type": "uncalibrated_softmax", **metadata}
                st.session_state["analysis"] = {"signature": signature, "record": record}
                st.session_state["history"] = ([record] + st.session_state.get("history", []))[:20]
            except Exception as error:
                st.error(f"Không thể phân tích: {error}")
                st.info("Kiểm tra checkpoint đúng kiến trúc AASIST và thư mục models/AASIST.py; "
                        "chỉ dùng trọng số từ nguồn tin cậy.")
        result = st.session_state.get("analysis")
        if result and result["signature"] == signature:
            record = result["record"]
            if record["label"] == "BONAFIDE":
                st.success("BONAFIDE · Mô hình dự đoán giọng thật")
            else:
                st.error("SPOOF · Mô hình dự đoán giọng giả mạo")
            st.metric("Điểm softmax cao nhất (chưa hiệu chuẩn)", f"{max(record['spoof'], record['bonafide']):.2%}")
            st.caption(f"Score (logit thật − giả): {record['score']:.4f} · Ngưỡng: {record['threshold']:.4f} · Epoch: {record['epoch'] or 'model gốc'}")
            for title, key in [("BONAFIDE — giọng thật", "bonafide"), ("SPOOF — giả mạo", "spoof")]:
                st.write(f"{title}: **{record[key]:.2%}**")
                st.progress(min(1.0, max(0.0, record[key])))
            st.caption(f"{record['checkpoint']} · {record['device']} · suy luận {record['inference_seconds']:.3f} s")
            st.caption("Điểm softmax chưa được hiệu chuẩn; không phải xác suất chắc chắn bản ghi thật/giả.")
            st.download_button("Tải kết quả JSON", json.dumps(record, ensure_ascii=False, indent=2),
                               file_name="aasist_result.json", mime="application/json")
        else:
            st.markdown("""<div class="empty-result"><div class="orb">◎</div>
            <h4>Sẵn sàng kiểm tra bản ghi</h4><p>Chuẩn bị âm thanh và chọn checkpoint.<br>
            Bấm Phân tích để xem dự đoán cùng điểm tin cậy của mô hình.</p></div>""", unsafe_allow_html=True)
    st.markdown('<div class="footer-note">AASIST STUDIO · Phân tích theo đoạn · Mono 16 kHz · Trọng số Anh / Việt riêng biệt</div>', unsafe_allow_html=True)
    with st.expander("Lịch sử phân tích trong phiên (tối đa 20 lượt)"):
        history = st.session_state.get("history", [])
        if history:
            st.dataframe([{k: r[k] for k in ("file", "language", "label", "spoof", "bonafide", "checkpoint")}
                          for r in history], width="stretch")
            if st.button("Xóa lịch sử"):
                st.session_state.pop("history", None)
                st.session_state.pop("analysis", None)
                st.rerun()
        else:
            st.caption("Chưa có lượt phân tích. Lịch sử không lưu âm thanh và mất khi phiên kết thúc.")


if __name__ == "__main__":
    main()
