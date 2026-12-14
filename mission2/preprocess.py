"""Mission 2 전처리 (학습 노트북과 동일한 규칙)

규정: Mission 2의 입력은 발화 조각 하나이며, 조각의 기준은 라벨링 데이터의 startAt, endAt이다.
이 파일은 JSON에서 startAt, endAt만 읽고, 그 외 annotation(text, speaker 등)은 읽지 않는다.
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import binary_closing, binary_dilation, binary_opening
from scipy.signal import resample_poly, stft

SR = 8000
MAX_SEC = 4.0
MIN_SEC = 1.0

TONE_CFG = dict(
    n_fft=512,
    hop=128,
    f_lo=600, f_hi=720,
    peak_half=2,
    tonal_th=0.9,
    min_run=5,
    dilate=2,
)
MASKED_RATIO_TH = 0.8


def read_utterances(json_path):
    d = json.loads(Path(json_path).read_text(encoding='utf-8'))
    return [(u['startAt'], u['endAt']) for u in d.get('utterances', [])]


def to_sec(v):
    return float(v) * 0.001


def read_raw(wav_path, s_sec, e_sec):
    w, _ = sf.read(str(wav_path), start=max(0, int(s_sec * SR)), stop=int(e_sec * SR), dtype='float32')
    return w.mean(axis=1) if w.ndim > 1 else w


def to_model_input(w):
    if len(w) > int(MAX_SEC * SR):
        c, h = len(w) // 2, int(MAX_SEC * SR) // 2
        w = w[c - h:c + h]
    if len(w) < int(MIN_SEC * SR):
        w = np.pad(w, (0, int(MIN_SEC * SR) - len(w)))
    return resample_poly(np.ascontiguousarray(w), 2, 1).astype(np.float32)


def masked_ratio(w, sr=SR, cfg=TONE_CFG):
    w = np.asarray(w, dtype=np.float32)
    n_fft, hop = cfg['n_fft'], cfg['hop']
    if len(w) < n_fft:
        return 0.0
    freqs, _, Z = stft(w, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    P = np.abs(Z) ** 2
    band = (freqs >= 100) & (freqs <= sr / 2 - 100)
    total = P[band].sum(0) + 1e-12
    search = np.where((freqs >= cfg['f_lo']) & (freqs <= cfg['f_hi']))[0]
    peak = search[np.argmax(P[search], axis=0)]
    idx = np.clip(peak[None, :] + np.arange(-cfg['peak_half'], cfg['peak_half'] + 1)[:, None], 0, P.shape[0] - 1)
    tonal = np.take_along_axis(P, idx, 0).sum(0) / total
    loud = total > np.percentile(total, 20) * 0.5 + 1e-10
    cand = (tonal > cfg['tonal_th']) & loud
    cand = binary_closing(cand, np.ones(3))
    cand = binary_opening(cand, np.ones(cfg['min_run']))
    if not cand.any():
        return 0.0
    frames = binary_dilation(cand, np.ones(2 * cfg['dilate'] + 1))
    return float(frames.mean())
