"""AASIST audio preprocessing and inference. Labels: 0=SPOOF, 1=BONAFIDE."""
from io import BytesIO
from pathlib import Path
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE
MAX_SECONDS = 120
MAX_BYTES = 25 * 1024 * 1024


def read_audio(payload):
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError('Chọn file không rỗng và nhỏ hơn 25 MB.')
    with sf.SoundFile(BytesIO(payload)) as source:
        if source.frames == 0 or source.samplerate <= 0:
            raise ValueError('File âm thanh không hợp lệ.')
        if source.frames / source.samplerate > MAX_SECONDS:
            raise ValueError('Âm thanh tối đa 120 giây.')
        original_rate, channels = source.samplerate, source.channels
        audio = source.read(dtype='float32', always_2d=True).mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError('Âm thanh chứa giá trị không hợp lệ.')
    if original_rate != SAMPLE_RATE:
        factor = gcd(original_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // factor, original_rate // factor)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if len(audio) == 0:
        raise ValueError('Âm thanh rỗng.')
    return audio, {'original_sample_rate': original_rate, 'channels': channels,
                   'duration_seconds': len(audio) / SAMPLE_RATE, 'sample_rate': SAMPLE_RATE}


def prepare_window(audio, start_seconds=None, profile='vn'):
    """Match Kaggle Eval when start_seconds=None; manual crop otherwise."""
    if profile not in ('vn', 'en'):
        raise ValueError('Profile phải là vn hoặc en.')
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError('Âm thanh mono không hợp lệ.')
    if len(audio) < WINDOW_SAMPLES:
        repeats = (WINDOW_SAMPLES + len(audio) - 1) // len(audio)
        window = np.tile(audio, repeats)[:WINDOW_SAMPLES]
    elif len(audio) > WINDOW_SAMPLES:
        if start_seconds is None:
            start = (len(audio) - WINDOW_SAMPLES) // 2
        else:
            if not np.isfinite(start_seconds) or start_seconds < 0:
                raise ValueError('Vị trí bắt đầu không hợp lệ.')
            start = int(round(start_seconds * SAMPLE_RATE))
            start = min(start, len(audio) - WINDOW_SAMPLES)
        window = audio[start:start + WINDOW_SAMPLES]
    else:
        window = audio
    return np.ascontiguousarray(window, dtype=np.float32)


def resolve_path(root, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def default_checkpoint(root, config, language):
    if language == 'en':
        return resolve_path(root, config.get('model_path', 'models/weights/AASIST.pth'))
    return Path(root) / 'checkpoints' / 'aasist_vn_finetuned_best.pt'


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError('Checkpoint không phải dict hợp lệ.')
    for key in ('model_state_dict', 'state_dict', 'model'):
        if isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
            break
    if not checkpoint or not all(isinstance(k, str) for k in checkpoint):
        raise ValueError('Checkpoint thiếu trọng số AASIST.')
    return {k.removeprefix('module.'): v for k, v in checkpoint.items()}


def load_aasist(config_text, checkpoint_path):
    import torch
    from models.AASIST import Model
    config = json.loads(config_text)
    # weights_only=True avoids arbitrary object deserialization; use trusted checkpoints.
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model_config = ckpt.get('model_config', config['model_config']) if isinstance(ckpt, dict) else config['model_config']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model(model_config).to(device)
    model.load_state_dict(extract_state_dict(ckpt), strict=True)
    model.eval()
    is_finetuned = isinstance(ckpt, dict) and 'threshold' in ckpt and 'model' in ckpt
    threshold = float(ckpt['threshold']) if is_finetuned else 0.0
    if not np.isfinite(threshold):
        raise ValueError('Threshold không hợp lệ.')
    info = {'threshold': threshold, 'epoch': int(ckpt['epoch']) if is_finetuned and 'epoch' in ckpt else None,
            'threshold_source': 'dev_checkpoint' if is_finetuned else 'zero_default'}
    return model, device, info


def predict(model, device, window, threshold=0.0):
    import torch
    with torch.inference_mode():
        _, logits = model(torch.from_numpy(window).unsqueeze(0).to(device))
        if tuple(logits.shape) != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError('Mô hình phải trả về logits [SPOOF, BONAFIDE].')
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
        score = (logits[0, 1] - logits[0, 0]).item()
    return {'spoof': float(probs[0]), 'bonafide': float(probs[1]),
            'score': float(score), 'threshold': float(threshold),
            'label': 'BONAFIDE' if score >= threshold else 'SPOOF'}
