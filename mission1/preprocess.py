"""Mission 1 전처리: 학습 노트북의 셀 4(구간 분할)와 셀 5(멜 계산)를 그대로 옮긴 것.

규정: Mission 1에서 JSON 중 입력 구성에 쓸 수 있는 필드는 startAt, endAt, speaker 뿐이다.
이 파일은 그 세 필드 외의 어떤 annotation도 읽지 않는다 (gender 포함).
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import resample_poly

ALLOWED_UTT_FIELDS = ('startAt', 'endAt', 'speaker')   # Mission 1 허용 필드 (그 외 접근 금지)
REQUIRED_CFG_KEYS = ('sr', 'win_sec', 'hop_sec', 'min_sec', 'n_fft', 'hop_length',
                     'n_mels', 'fmin', 'fmax', 'top_db')


def read_utterances(json_path):
    """JSON에서 발화별 (startAt, endAt, speaker)만 꺼낸다. 파일이 없거나 깨졌으면 None."""
    if json_path is None or not Path(json_path).exists():
        return None
    d = None
    for enc in ('utf-8', 'utf-8-sig'):
        try:
            d = json.loads(Path(json_path).read_text(encoding=enc))
            break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    if not isinstance(d, dict) or not isinstance(d.get('utterances'), list):
        return None
    utts = []
    for u in d['utterances']:
        if not isinstance(u, dict):
            continue
        try:
            s, e, spk = (int(u[k]) for k in ALLOWED_UTT_FIELDS)
        except (KeyError, TypeError, ValueError):
            continue                       # 학습 때와 동일: 형식이 잘못된 발화는 건너뜀
        if e <= s:
            continue
        utts.append((s, e, spk))
    return utts


def subtract_overlap(spk1, spk0):
    """신고자(speaker=1) 구간에서 상담원(speaker=0) 구간과 겹치는 부분을 잘라낸다. 단위 ms."""
    out = []
    for s, e in spk1:
        pieces = [(s, e)]
        for os_, oe in spk0:
            new = []
            for ps, pe in pieces:
                if oe <= ps or os_ >= pe:
                    new.append((ps, pe))
                    continue
                if ps < os_:
                    new.append((ps, os_))
                if pe > oe:
                    new.append((oe, pe))
            pieces = new
        out.extend(pieces)
    return out


def caller_windows(utts, cfg):
    """발화 목록 -> 신고자 구간을 win_sec 길이로 자른 [(start_ms, end_ms), ...]"""
    win_ms, hop_ms, min_ms = (int(cfg[k] * 1000) for k in ('win_sec', 'hop_sec', 'min_sec'))
    spk1 = [(s, e) for s, e, k in utts if k == 1]
    spk0 = [(s, e) for s, e, k in utts if k == 0]
    clean = [(s, e) for s, e in subtract_overlap(spk1, spk0) if e - s >= min_ms]
    wins = []
    for s, e in clean:
        pos = s
        while pos < e:
            end = min(pos + win_ms, e)
            if end - pos >= min_ms:
                wins.append((pos, end))
            pos += hop_ms
    wins.sort()                            # 학습 캐시와 같은 순서(시작 시각 순)
    return wins


def mel_basis(cfg):
    return librosa.filters.mel(sr=cfg['sr'], n_fft=cfg['n_fft'], n_mels=cfg['n_mels'],
                               fmin=cfg['fmin'], fmax=cfg['fmax'])


def pad_or_trim(y, n):
    """길이를 n으로 맞춘다. 짧으면 반복해서 채우고, 길면 자른다."""
    if len(y) == 0:
        y = np.zeros(1, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    return np.tile(y, int(np.ceil(n / len(y))))[:n]


def to_logmel(y, cfg, basis):
    """2초 오디오 -> (n_mels, frames), 0~1 범위. 학습 캐시와 같게 float16을 거쳐 float32로 돌려준다."""
    y = pad_or_trim(y, int(cfg['win_sec'] * cfg['sr']))
    S = np.abs(librosa.stft(y, n_fft=cfg['n_fft'], hop_length=cfg['hop_length'], center=True)) ** 2
    db = librosa.power_to_db(basis @ S, ref=np.max, top_db=cfg['top_db'])
    x = np.clip((db + cfg['top_db']) / cfg['top_db'], 0.0, 1.0)
    return x.astype(np.float16).astype(np.float32)


def load_audio(wav_path, target_sr):
    y, sr = sf.read(str(wav_path), dtype='float32', always_2d=True)
    y = y.mean(axis=1) if y.shape[1] > 1 else y[:, 0]
    if sr != target_sr:                    # 제공 데이터는 전부 8kHz이지만 안전장치로 둠
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    return y, sr


def extract_call(wav_path, json_path, cfg, basis):
    """한 통화 -> (멜 배열 (n, n_mels, frames) float32, 상태 문자열)"""
    utts = read_utterances(json_path)
    if utts is None:
        return None, 'json_missing_or_invalid'
    wins = caller_windows(utts, cfg)
    if not wins:
        return None, 'no_caller_segment'
    y, sr = load_audio(wav_path, cfg['sr'])
    mels = []
    for s_ms, e_ms in wins:
        a = int(s_ms / 1000 * sr)
        b = min(int(e_ms / 1000 * sr), len(y))
        mels.append(to_logmel(y[a:b], cfg, basis))
    return np.stack(mels), 'ok'


def ecapa_segments(y, sr, wins, ecapa_sr=16000):
    """ECAPA 입력: 통화 전체를 16kHz로 한 번 업샘플한 뒤 같은 조각을 자른다 (학습 노트북 셀 14와 동일).
    짧은 조각은 반복 패딩하지 않고 길이 그대로 둔다(추론 때 wav_lens로 마스킹)."""
    assert ecapa_sr % sr == 0, f'{sr}Hz -> {ecapa_sr}Hz 정수배 업샘플만 지원'
    y16 = resample_poly(y, ecapa_sr // sr, 1).astype(np.float32)
    out = []
    for s_ms, e_ms in wins:
        a, b = int(s_ms / 1000 * ecapa_sr), min(int(e_ms / 1000 * ecapa_sr), len(y16))
        seg = y16[a:b] if b > a else np.zeros(160, np.float32)
        out.append(seg if len(seg) >= 160 else np.pad(seg, (0, 160 - len(seg))))
    return out


def extract_call_both(wav_path, json_path, cfg, basis, ecapa_sr=None):
    """CNN 멜 배열과 (필요하면) ECAPA용 16kHz 조각 리스트를 함께 만든다."""
    utts = read_utterances(json_path)
    if utts is None:
        return None, None, 'json_missing_or_invalid'
    wins = caller_windows(utts, cfg)
    if not wins:
        return None, None, 'no_caller_segment'
    y, sr = load_audio(wav_path, cfg['sr'])
    mels = []
    for s_ms, e_ms in wins:
        a = int(s_ms / 1000 * sr)
        b = min(int(e_ms / 1000 * sr), len(y))
        mels.append(to_logmel(y[a:b], cfg, basis))
    segs16 = ecapa_segments(y, sr, wins, ecapa_sr) if ecapa_sr else None
    return np.stack(mels), segs16, 'ok'
