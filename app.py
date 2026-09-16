import json
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st
import torch

from models.AASIST import Model


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "AASIST.conf"


@st.cache_resource
def load_model():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(config["model_config"]).to(device)
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()
    return model, device


def prepare_audio(audio_bytes: bytes) -> torch.Tensor:
    audio, _ = sf.read(audio_bytes, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    target_length = 64600
    if len(audio) >= target_length:
        audio = audio[:target_length]
    else:
        repeats = target_length // len(audio) + 1
        audio = np.tile(audio, repeats)[:target_length]
    return torch.from_numpy(audio).unsqueeze(0)


st.set_page_config(page_title="AASIST Audio Detector", page_icon="🎙️")
st.title("AASIST Audio Detector")
st.write("Tải lên một file âm thanh để kiểm tra khả năng là âm thanh giả mạo.")

uploaded_file = st.file_uploader("Chọn file WAV hoặc FLAC", type=["wav", "flac"])

if uploaded_file is not None:
    st.audio(uploaded_file)
    if st.button("Phân tích", type="primary"):
        try:
            model, device = load_model()
            waveform = prepare_audio(uploaded_file).to(device)
            with torch.inference_mode():
                _, logits = model(waveform)
                probabilities = torch.softmax(logits, dim=1)[0]

            spoof_probability = float(probabilities[0])
            bonafide_probability = float(probabilities[1])
            if bonafide_probability >= spoof_probability:
                st.success(f"Kết quả: BONAFIDE ({bonafide_probability:.2%})")
            else:
                st.error(f"Kết quả: SPOOF ({spoof_probability:.2%})")
            st.caption(f"Thiết bị: {device} | Model: AASIST")
        except Exception as error:
            st.error(f"Không thể phân tích file: {error}")