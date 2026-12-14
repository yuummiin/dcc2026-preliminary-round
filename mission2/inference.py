"""Mission 2 추론: 발화 화자 분류 (신고자 1 / 119대원 0)

실행:
  python inference.py --audio_dir {wav 폴더} --label_dir {json 폴더} \
                      --ckpt_path checkpoints/mission2_ensemble.pt --output ./outputs/mission2.csv

처리 순서 (학습 노트북과 동일):
  1) JSON에서 발화별 startAt, endAt만 읽는다 (text, speaker 등 다른 annotation은 읽지 않음)
  2) 발화 조각(startAt~endAt)의 오디오만 사용한다
  3) 비식별 처리음 검출: 조각 오디오의 STFT에서 656Hz 부근 순음 프레임 비율이 0.8 이상이면 비식별 구간
     (라벨이 아닌 오디오 신호만으로 판단하며 모든 발화에 같은 규칙을 적용)
  4) 비식별 구간: wavlm_full 모델의 풀링 특징(256차원) -> 로지스틱 회귀 -> 신고자 확률
     음성 구간:   음성 구간 모델들의 확률 가중 평균 (가중치는 checkpoints/mission2_ensemble.pt)
                  wavlm_voice, wavlm_whisper_voice, unispeech_voice, xlsr_voice
  5) 확률 >= 0.5 -> 1(신고자), 아니면 0(119대원)  (threshold 0.5 고정)

출력 CSV (헤더 없음): [audio file name], [startAt], [endAt], [speaker]
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preprocess as pp
from model import WavLMWhisperFusion, WhisperFront, build_classifier

SEED = 42
FALLBACK_SPEAKER = 1


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def nfc(s):
    return unicodedata.normalize('NFC', s)


def collect(audio_dir, label_dir):
    wavs = {}
    for p in sorted(Path(audio_dir).rglob('*.wav')):
        if not p.name.startswith('._'):
            wavs.setdefault(nfc(p.stem), p)
    jsons = [p for p in sorted(Path(label_dir).rglob('*.json')) if not p.name.startswith('._')]
    rows = []
    for jp in jsons:
        wp = wavs.get(nfc(jp.stem))
        name = wp.name if wp is not None else jp.stem + '.wav'
        for s_raw, e_raw in pp.read_utterances(jp):
            rows.append((wp, name, s_raw, e_raw, pp.to_sec(s_raw), pp.to_sec(e_raw)))
    return rows, len(wavs), len(jsons)


# ---------- 1) 비식별 처리음 검출 (멀티프로세스, 통화 단위로 분배) ----------
def _ratio_task(task):
    wav_path, spans = task
    return [pp.masked_ratio(pp.read_raw(wav_path, s, e)) for s, e in spans]


def detect_masked(rows, workers):
    groups = {}
    for i, r in enumerate(rows):
        if r[0] is not None:
            groups.setdefault(r[0], []).append(i)
    tasks = [(str(w), [(rows[i][4], rows[i][5]) for i in idx]) for w, idx in groups.items()]
    ratio = np.zeros(len(rows))
    if workers > 0:
        with mp.get_context('fork').Pool(workers) as pool:
            results = pool.map(_ratio_task, tasks, chunksize=8)
    else:
        results = [_ratio_task(t) for t in tasks]
    for (w, idx), res in zip(groups.items(), results):
        ratio[idx] = res
    return ratio


# ---------- 2) 모델 입력 ----------
class SegDS(Dataset):
    def __init__(self, rows, idx):
        self.rows, self.idx = rows, idx
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        r = self.rows[self.idx[i]]
        w = pp.read_raw(r[0], r[4], r[5]) if r[0] is not None else np.zeros(0, np.float32)
        return pp.to_model_input(w)


def make_loader(rows, idx, fe, bs, workers):
    def collate(ws):
        return fe(list(ws), sampling_rate=16000, return_tensors='pt', padding=True, return_attention_mask=True)
    return DataLoader(SegDS(rows, idx), batch_size=bs, shuffle=False, num_workers=workers, collate_fn=collate)


@torch.no_grad()
def run_classifier(model, loader, device, want_feat=False):
    """신고자 확률 (B,). want_feat=True면 분류층 입력(풀링 특징 256차원)도 반환"""
    model.eval(); probs, feats = [], []
    hook = model.classifier.register_forward_hook(lambda m, i, o: feats.append(i[0].float().cpu().numpy())) if want_feat else None
    for bt in loader:
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            lo = model(**{k: v.to(device) for k, v in bt.items()}).logits
        probs.append(torch.softmax(lo.float(), -1)[:, 1].cpu().numpy())
    if hook is not None:
        hook.remove()
    return np.concatenate(probs), (np.concatenate(feats) if want_feat else None)


@torch.no_grad()
def run_fusion(model, front, loader, device):
    model.eval(); probs = []
    for bt in loader:
        iv, am = bt['input_values'].to(device), bt['attention_mask'].to(device)
        wh, wm = front(iv, am.sum(1))
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            lo = model(iv, am, wh, wm)
        probs.append(torch.softmax(lo.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser(description='Mission 2: 발화 화자 분류')
    ap.add_argument('--audio_dir', required=True)
    ap.add_argument('--label_dir', required=True)
    ap.add_argument('--ckpt_path', required=True, help='checkpoints/mission2_ensemble.pt')
    ap.add_argument('--output', default='./outputs/mission2.csv')
    ap.add_argument('--batch_size', type=int, default=None, help='기본: 체크포인트 값(96, 학습 노트북 평가와 동일)')
    ap.add_argument('--num_workers', type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    ap.add_argument('--dump_dir', default=None, help='모델별 확률 저장 폴더 (검증용, 선택)')
    args = ap.parse_args()

    t_start = time.time()
    seed_everything(SEED)
    for p, name in [(args.audio_dir, '--audio_dir'), (args.label_dir, '--label_dir'), (args.ckpt_path, '--ckpt_path')]:
        if not Path(p).exists():
            sys.exit(f'[오류] {name} 경로가 없습니다: {p}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[Mission 2] device={device}' + (f' ({torch.cuda.get_device_name(0)})' if device.type == 'cuda' else ''))

    ck = torch.load(args.ckpt_path, map_location='cpu', weights_only=False)
    bs = args.batch_size or int(ck['batch_size'])
    M = {k: {kk: (HERE / vv if kk in ('cfg_dir', 'state') else vv) for kk, vv in v.items()} for k, v in ck['models'].items()}

    rows, n_wav, n_json = collect(args.audio_dir, args.label_dir)
    n = len(rows)
    has_wav = np.array([r[0] is not None for r in rows])
    print(f'  json {n_json:,}개 / wav {n_wav:,}개 / 발화 {n:,}개 / wav 없는 발화 {int((~has_wav).sum()):,}개')
    all_idx = np.where(has_wav)[0]

    # 1) 비식별 구간 검출
    t = time.time()
    ratio = detect_masked(rows, args.num_workers)
    masked = (ratio >= ck['masked_ratio_th']) & has_wav
    print(f'  [1] 비식별 구간 검출: {int(masked.sum()):,}개 ({time.time()-t:.1f}초)')

    probs, total_params = {}, 0

    # 2) 음성 구간 모델 (학습 노트북 평가와 같은 순서·배치로 전체 발화에 대해 계산)
    for key in ck['voice_weights']:
        t = time.time()
        fe = AutoFeatureExtractor.from_pretrained(M[key]['cfg_dir'], local_files_only=True)
        loader = make_loader(rows, all_idx, fe, bs, args.num_workers)
        p_all = np.full(n, np.nan)
        if key == 'wavlm_whisper_voice':                       # WavLM + Whisper 융합 모델
            front = WhisperFront(HERE / ck['whisper_dir'], layer=ck['whisper_layer'], device=device)
            m = WavLMWhisperFusion(M[key]['cfg_dir'])
            m.load_state_dict(torch.load(M[key]['state'], map_location='cpu'))
            m.to(device)
            n_p = n_params(m) + front.num_params()
            p_all[all_idx] = run_fusion(m, front, loader, device)
            del front
        else:                                                   # WavLM / UniSpeech-SAT / XLS-R 분류 모델
            m = build_classifier(M[key]['cfg_dir'])
            m.load_state_dict(torch.load(M[key]['state'], map_location='cpu'))
            m.to(device)
            n_p = n_params(m)
            p_all[all_idx], _ = run_classifier(m, loader, device)
        probs[key] = p_all
        total_params += n_p
        print(f'  [2] {key}: 파라미터 {n_p:,} ({time.time()-t:.1f}초)')
        del m; torch.cuda.empty_cache()

    # 3) 비식별 구간 분류기: wavlm_full 풀링 특징 -> 로지스틱 회귀
    t = time.time()
    key = 'wavlm_full'
    fe = AutoFeatureExtractor.from_pretrained(M[key]['cfg_dir'], local_files_only=True)
    m = build_classifier(M[key]['cfg_dir'])
    m.load_state_dict(torch.load(M[key]['state'], map_location='cpu'))
    m.to(device)
    total_params += n_params(m)
    m_idx = np.where(masked)[0]
    p_mask = np.full(n, np.nan)
    if len(m_idx):
        _, feat = run_classifier(m, make_loader(rows, m_idx, fe, bs, args.num_workers), device, want_feat=True)
        h = ck['masked_head']
        z = ((feat.astype(np.float64) - h['mean']) / h['scale']) @ h['coef'] + h['intercept']
        p_mask[m_idx] = 1.0 / (1.0 + np.exp(-z))
    probs['masked_head'] = p_mask
    print(f'  [3] {key} + 비식별 구간 분류기: 파라미터 {n_params(m):,} ({time.time()-t:.1f}초)')
    del m; torch.cuda.empty_cache()

    # 4) 결합 + threshold 0.5
    W = ck['voice_weights']
    final = sum(w * probs[k] for k, w in W.items())
    final[masked] = p_mask[masked]
    final[~has_wav] = float(FALLBACK_SPEAKER)
    pred = (final >= ck['threshold']).astype(int)

    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        for r, y in zip(rows, pred):
            wr.writerow([r[1], r[2], r[3], int(y)])

    if args.dump_dir:
        d = Path(args.dump_dir); d.mkdir(parents=True, exist_ok=True)
        np.savez(d / 'mission2_probs.npz', ratio=ratio, masked=masked, final=final, **probs)

    el = time.time() - t_start
    print(f'  예측 분포: 신고자(1) {int(pred.sum()):,} / 119대원(0) {int((pred == 0).sum()):,}')
    print(f'  총 파라미터 {total_params:,} / batch {bs} / 총 소요 {el:.1f}초 (발화당 {el / max(n, 1) * 1000:.2f} ms)')
    print(f'  저장: {out}')


if __name__ == '__main__':
    main()
