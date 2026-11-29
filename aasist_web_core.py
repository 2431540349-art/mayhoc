"""Audio I/O and AASIST inference. Label convention: 0=SPOOF, 1=BONAFIDE.

Legacy probability thresholds and Stage 4 logit-margin thresholds are distinct.
"""
from io import BytesIO
from pathlib import Path
from math import gcd
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE
MAX_SECONDS = 120
MAX_BYTES = 25 * 1024 * 1024


def read_audio(payload):
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError('File phải khác rỗng và không quá 25 MB.')
    with sf.SoundFile(BytesIO(payload)) as source:
        if source.frames <= 0 or source.samplerate <= 0:
            raise ValueError('File âm thanh không hợp lệ.')
        if source.frames / source.samplerate > MAX_SECONDS:
            raise ValueError('Âm thanh không được dài hơn 120 giây.')
        rate, channels = source.samplerate, source.channels
        audio = source.read(dtype='float32', always_2d=True).mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError('Âm thanh chứa giá trị không hợp lệ.')
    if rate != SAMPLE_RATE:
        g = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if not len(audio):
        raise ValueError('Âm thanh rỗng.')
    return audio, {'original_sample_rate': rate, 'channels': channels,
                   'duration_seconds': len(audio) / SAMPLE_RATE, 'sample_rate': SAMPLE_RATE}


def prepare_window(audio, start_seconds=None, profile='vn'):
    if profile not in ('vn', 'en'):
        raise ValueError('Profile phải là vn hoặc en.')
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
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
            start = min(int(round(start_seconds * SAMPLE_RATE)), len(audio) - WINDOW_SAMPLES)
        window = audio[start:start + WINDOW_SAMPLES]
    else:
        window = audio
    return np.ascontiguousarray(window, dtype=np.float32)


def resolve_path(root, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def default_checkpoint(root, config, language='vn'):
    if language == 'en':
        return resolve_path(root, config.get('model_path', 'models/weights/AASIST.pth'))
    return Path(root) / 'checkpoints' / 'stage3_finetuning_best.pt'


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError('Checkpoint không phải dict.')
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
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model_config = ckpt.get('model_config', config['model_config']) if isinstance(ckpt, dict) else config['model_config']
    model = Model(model_config)
    model.load_state_dict(extract_state_dict(ckpt), strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    info = {'epoch': ckpt.get('epoch') if isinstance(ckpt, dict) else None,
            'stage': ckpt.get('stage') if isinstance(ckpt, dict) else None,
            'score_type': ckpt.get('score_type') if isinstance(ckpt, dict) else None,
            'threshold_raw': ckpt.get('threshold') if isinstance(ckpt, dict) else None}
    return model, device, info


def predict(model, device, window, threshold=0.5, score_type="bonafide_softmax_probability"):
    import torch
    threshold = None if threshold is None else float(threshold)
    if score_type not in ("logit_margin", "bonafide_softmax_probability"):
        raise ValueError("Unknown score type")
    if threshold is not None and (not np.isfinite(threshold) or (score_type != "logit_margin" and not 0 <= threshold <= 1)):
        raise ValueError('Ngưỡng xác suất Bonafide phải nằm trong [0, 1].')
    x = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(x)
        logits = output[1] if isinstance(output, (tuple, list)) else output
        if tuple(logits.shape) != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError('Mô hình phải trả về logits [1, 2].')
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        score = (logits[0, 1] - logits[0, 0]).item()
    return {'spoof': float(probs[0]), 'bonafide': float(probs[1]),
            'score': float(score), 'threshold': threshold,
            'score_type': score_type,
            'label': ('CHƯA HIỆU CHỈNH NGƯỠNG' if threshold is None else
                      'BONAFIDE' if (score if score_type == 'logit_margin' else float(probs[1])) >= threshold else 'SPOOF')}
