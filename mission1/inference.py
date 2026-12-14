"""Mission 1 추론: 신고자 성별 분류 (F/M)

실행:
  python inference.py --audio_dir {wav 폴더} --label_dir {json 폴더} \
                      --ckpt_path {checkpoints/mission1_ens_fused3.pt} --output ./outputs/mission1.csv

처리 순서 (학습 노트북과 동일):
  1) JSON에서 startAt, endAt, speaker만 읽어 신고자(speaker=1) 구간을 만들고 상담원 구간과 겹치는 부분 제거
  2) 2초 단위 조각으로 자름
  3) [CNN]   조각별 로그 멜(64x126) -> 시드 3개 CNN 확률 평균 -> 로짓 -> 통화별 로짓 평균
     [ECAPA] 같은 조각을 16kHz로 -> ECAPA 임베딩 -> 통화별 평균+표준편차 -> 로지스틱 회귀 로짓
     [WavLM] 같은 16kHz 조각을 2초로 0 패딩 -> fine-tuning된 WavLM 로짓 -> 통화별 로짓 평균
  4) 세 로짓을 각자 고정 스케일로 나눈 뒤 체크포인트의 가중치로 가중합, 0 이상이면 F (= 확률 0.5 이상이면 F, threshold 0.5 고정)
  5) 신고자 음성이 한 조각도 없는 통화는 Training 다수 클래스(F)로 예측 (Training 통화 성별 비율은 학습 노트북 셀 30)
  * 정밀도: bf16을 지원하는 GPU(A100 등)는 bf16 autocast, 그 외 GPU·CPU 또는 --no_amp는 fp32
  * 체크포인트에 'wavlm' 항목이 없으면 CNN+ECAPA 2모델, 'fusion' 항목이 없으면 CNN만 사용
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import GenderCNN, WavLMGender        # noqa: E402
import preprocess as pp                         # noqa: E402

# ---- 출력 형식 (필요하면 여기만 바꾸면 됨) ----
LABEL_NAMES = {1: 'F', 0: 'M'}       # 모델 1 = F(여성), 0 = M(남성)
FALLBACK_GENDER = 'F'                # 신고자 음성이 없을 때: Training 다수 클래스
INCLUDE_WAV_EXT = True               # 파일명에 .wav 포함 여부
WRITE_HEADER = False                 # CSV 헤더 행 여부
SEED = 42
EC_CALLS_PER_BATCH = 24              # 16kHz 모델(ECAPA, WavLM) 처리 단위 = 통화 24개
USE_AMP = False                      # main()에서 결정: bf16 지원 GPU일 때만 True


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def nfc(s):
    return unicodedata.normalize('NFC', s)


def index_files(root, ext):
    """폴더(하위 폴더 포함)의 파일을 stem 기준으로 찾는다. 중복 stem은 첫 번째 사용."""
    out, dup = {}, 0
    for p in sorted(Path(root).rglob('*')):
        if p.is_file() and p.suffix.lower() == ext and not p.name.startswith('._'):
            k = nfc(p.stem)
            if k in out:
                dup += 1
                continue
            out[k] = p
    return out, dup


# ---- 멀티프로세스 전처리 ----
_W = {}


def _init_worker(cfg, ecapa_sr):
    _W['cfg'], _W['ecapa_sr'] = cfg, ecapa_sr
    _W['basis'] = pp.mel_basis(cfg)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _work(task):
    i, wav_path, json_path = task
    try:
        mels, segs16, status = pp.extract_call_both(wav_path, json_path, _W['cfg'], _W['basis'], _W['ecapa_sr'])
    except Exception as e:                      # 깨진 wav 등: 해당 통화만 fallback
        mels, segs16, status = None, None, f'error:{type(e).__name__}'
    return i, mels, segs16, status


def load_bundle(ckpt_path, device):
    try:
        b = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    except TypeError:                           # 구버전 torch
        b = torch.load(ckpt_path, map_location='cpu')
    for k in ('cfg', 'arch', 'states'):
        assert k in b, f'체크포인트에 {k}가 없습니다: {ckpt_path}'
    missing = [k for k in pp.REQUIRED_CFG_KEYS if k not in b['cfg']]
    assert not missing, f'체크포인트 cfg에 {missing}가 없습니다'
    models = []
    for st in b['states']:
        m = GenderCNN(**b['arch'])
        m.load_state_dict(st)
        models.append(m.to(device).eval())
    return b, models


def load_ecapa(local_dir, device):
    """제출 폴더에 포함된 ECAPA(speechbrain/spkrec-ecapa-voxceleb 복사본)를 네트워크 없이 불러온다."""
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy, FetchConfig
    local_dir = Path(local_dir)
    for f in ('hyperparams.yaml', 'embedding_model.ckpt'):
        if not (local_dir / f).exists():
            sys.exit(f'[오류] ECAPA 파일이 없습니다: {local_dir / f}')
    m = EncoderClassifier.from_hparams(
        source=str(local_dir), savedir=str(local_dir), local_strategy=LocalStrategy.NO_LINK,
        fetch_config=FetchConfig(allow_network=False), run_opts={'device': str(device)})
    m.eval()
    return m


@torch.no_grad()
def cnn_logit(models, x, device):
    """조각 배치 -> 시드별 확률 평균 -> 로짓 (학습 노트북의 ens_logit과 동일)"""
    xb = torch.from_numpy(x).unsqueeze(1).to(device, non_blocking=True)
    ps = []
    for m in models:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
            z = m(xb)
        ps.append(torch.sigmoid(z.float()).double().cpu().numpy())
    p = np.clip(np.mean(ps, axis=0), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


@torch.no_grad()
def ecapa_embed(ecapa, segs, pad_len, chunk):
    """16kHz 조각 리스트 -> (n, emb_dim).
    모든 조각을 pad_len(=2초) 길이로 0 패딩하고 wav_lens로 마스킹한다. 학습 때(통화 24개 배치) 배치의 최장 조각이
    거의 항상 꽉 찬 2초였으므로 입력 조건이 같다. chunk개씩 나눠 돌려서 GPU 메모리 사용량을 일정하게 제한한다."""
    out = []
    for a in range(0, len(segs), chunk):
        part = segs[a:a + chunk]
        L = max(pad_len, max(len(s) for s in part))
        x = torch.zeros(len(part), L)
        for j, s in enumerate(part):
            x[j, :len(s)] = torch.from_numpy(s)
        lens = torch.tensor([len(s) / L for s in part])
        out.append(ecapa.encode_batch(x, lens).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def load_wavlm(cfg_dir, state_path, device):
    """제출 폴더의 WavLM 설정(config.json)으로 구조만 만들고 fine-tuning 가중치를 불러온다 (네트워크 미사용)."""
    for p in (Path(cfg_dir) / 'config.json', Path(state_path)):
        if not p.exists():
            sys.exit(f'[오류] WavLM 파일이 없습니다: {p}')
    m = WavLMGender(cfg_dir, pretrained=False)
    m.load_state_dict(torch.load(state_path, map_location='cpu'))
    return m.to(device).eval()


@torch.no_grad()
def wavlm_logit(model, segs, pad_len, normalize, chunk, device):
    """16kHz 조각 리스트 -> 조각별 로짓. 모든 조각을 pad_len(=2초)로 0 패딩하므로 배치 구성과 무관하다 (학습 셀 22와 동일)."""
    out = []
    for a in range(0, len(segs), chunk):
        part = segs[a:a + chunk]
        x = np.zeros((len(part), pad_len), np.float32)
        lens = np.zeros(len(part), np.int64)
        for j, s in enumerate(part):
            s = s[:pad_len]
            if normalize:
                s = (s - s.mean()) / np.sqrt(s.var() + 1e-7)
            x[j, :len(s)] = s
            lens[j] = len(s)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
            z = model(torch.from_numpy(x).to(device), torch.from_numpy(lens).to(device))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description='Mission 1: 신고자 성별 분류')
    ap.add_argument('--audio_dir', required=True)
    ap.add_argument('--label_dir', required=True)
    ap.add_argument('--ckpt_path', required=True)
    ap.add_argument('--output', default='./outputs/mission1.csv')
    ap.add_argument('--batch_size', type=int, default=1024, help='CNN 조각 배치 크기')
    ap.add_argument('--num_workers', type=int, default=max(1, min(os.cpu_count() or 1, 16)),
                    help='전처리 프로세스 수 (0이면 단일 프로세스)')
    ap.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    ap.add_argument('--ecapa_dir', default=None, help='ECAPA 로컬 폴더 (기본: 체크포인트에 기록된 inference.py 기준 상대 경로)')
    ap.add_argument('--no_ecapa', action='store_true', help='ECAPA 결합 없이 CNN만 사용')
    ap.add_argument('--ecapa_chunk', type=int, default=128, help='ECAPA 한 번에 넣는 조각 수 (GPU 메모리가 작으면 줄이기)')
    ap.add_argument('--no_wavlm', action='store_true', help='WavLM 없이 CNN+ECAPA만 사용')
    ap.add_argument('--wavlm_chunk', type=int, default=64, help='WavLM 한 번에 넣는 조각 수 (GPU 메모리가 작으면 줄이기)')
    ap.add_argument('--no_amp', action='store_true', help='bf16 autocast를 끄고 fp32로 추론')
    args = ap.parse_args()
    global USE_AMP

    t_start = time.time()
    seed_everything(SEED)
    for p, name in [(args.audio_dir, '--audio_dir'), (args.label_dir, '--label_dir'), (args.ckpt_path, '--ckpt_path')]:
        if not Path(p).exists():
            sys.exit(f'[오류] {name} 경로가 없습니다: {p}')
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            sys.exit('[오류] CUDA를 사용할 수 없습니다. --device cpu 또는 auto를 쓰세요.')
    USE_AMP = device.type == 'cuda' and torch.cuda.is_bf16_supported() and not args.no_amp
    print(f'[Mission 1] device={device}' + (f' ({torch.cuda.get_device_name(0)})' if device.type == 'cuda' else '')
          + f' / 정밀도 {"bf16" if USE_AMP else "fp32"}')

    bundle, models = load_bundle(args.ckpt_path, device)
    cfg = bundle['cfg']
    fu = None if args.no_ecapa else bundle.get('fusion')
    n_param = sum(p.numel() for p in models[0].parameters())
    print(f'  CNN {len(models)}개 (시드 {bundle.get("seeds")}), 모델당 파라미터 {n_param:,} / 합계 {n_param*len(models):,}')
    ecapa = None
    if fu is not None:
        ec_dir = Path(args.ecapa_dir) if args.ecapa_dir else HERE / fu['ecapa_dir']
        ecapa = load_ecapa(ec_dir, device)
        n_ec = sum(p.numel() for p in ecapa.mods.embedding_model.parameters())
        mu, sd = fu['scaler_mean'].numpy(), fu['scaler_scale'].numpy()
        coef, icpt = fu['lr_coef'].numpy(), float(fu['lr_intercept'])
        print(f'  ECAPA 결합 사용: w={fu["w"]}, 스케일 CNN {fu["scale_cnn"]:.3f} / ECAPA {fu["scale_ecapa"]:.3f}, ECAPA 파라미터 {n_ec:,}')
    else:
        print('  ECAPA 결합 사용 안 함 (CNN만)')
    wv, wvc = None, None
    if fu is not None and not args.no_wavlm and 'wavlm' in fu:
        wvc = fu['wavlm']
        wv = load_wavlm(HERE / wvc['config_dir'], HERE / wvc['state_path'], device)
        print(f'  WavLM 결합 사용: 가중치 {wvc["w3"]}, 스케일 WavLM {wvc["scale_wv"]:.3f}, '
              f'WavLM 파라미터 {sum(p.numel() for p in wv.parameters()):,}')

    wavs, dup_w = index_files(args.audio_dir, '.wav')
    jsons, dup_j = index_files(args.label_dir, '.json')
    if not wavs:
        sys.exit(f'[오류] wav 파일이 없습니다: {args.audio_dir}')
    no_json = [k for k in wavs if k not in jsons]
    print(f'  wav {len(wavs):,}개 / json {len(jsons):,}개 / json 없는 wav {len(no_json)}개'
          + (f' / 중복 stem wav {dup_w} json {dup_j}' if dup_w or dup_j else ''))

    stems = list(wavs.keys())
    tasks = [(i, str(wavs[s]), str(jsons[s]) if s in jsons else None) for i, s in enumerate(stems)]
    z_sum = np.zeros(len(stems))
    z_cnt = np.zeros(len(stems), dtype=np.int64)
    z_ec = np.full(len(stems), np.nan)
    z_wv = np.full(len(stems), np.nan)
    status = [''] * len(stems)

    cnn_x, cnn_i = [], []
    ec_calls = []                                   # [(통화 번호, [16kHz 조각...]), ...]

    def flush_cnn():
        if not cnn_x:
            return
        x, owners = np.concatenate(cnn_x), np.concatenate(cnn_i)
        for a in range(0, len(x), args.batch_size):
            z = cnn_logit(models, x[a:a + args.batch_size], device)
            np.add.at(z_sum, owners[a:a + args.batch_size], z)
            np.add.at(z_cnt, owners[a:a + args.batch_size], 1)
        cnn_x.clear()
        cnn_i.clear()

    def flush_ecapa():
        if not ec_calls:
            return
        segs = [s for _, ss in ec_calls for s in ss]
        emb = ecapa_embed(ecapa, segs, int(cfg['win_sec'] * fu['ecapa_sr']), args.ecapa_chunk)
        zw = wavlm_logit(wv, segs, int(wvc['pad_len']), bool(wvc['normalize']), args.wavlm_chunk, device) if wv is not None else None
        k = 0
        for i, ss in ec_calls:
            e = emb[k:k + len(ss)].astype(np.float64)
            feat = np.concatenate([e.mean(0), e.std(0)])            # 통화 특징 (학습 셀 15와 동일)
            z_ec[i] = ((feat - mu) / sd) @ coef + icpt
            if zw is not None:
                z_wv[i] = zw[k:k + len(ss)].mean()                  # WavLM 통화 로짓 = 조각 로짓 평균
            k += len(ss)
        ec_calls.clear()

    def consume(results):
        n_buf = 0
        for k, (i, mels, segs16, st) in enumerate(results, 1):
            status[i] = st
            if mels is not None and len(mels):
                cnn_x.append(mels)
                cnn_i.append(np.full(len(mels), i, dtype=np.int64))
                n_buf += len(mels)
                if ecapa is not None:
                    ec_calls.append((i, segs16))
                    if len(ec_calls) == EC_CALLS_PER_BATCH:
                        flush_ecapa()
            if n_buf >= args.batch_size * 4:
                flush_cnn()
                n_buf = 0
            if k % 1000 == 0:
                print(f'    {k:,}/{len(tasks):,} 통화 처리 ({time.time()-t_start:.0f}초)')
        flush_cnn()
        if ecapa is not None:
            flush_ecapa()

    print('  전처리 + 추론 시작')
    ec_sr = int(fu['ecapa_sr']) if fu is not None else None
    if args.num_workers > 0:
        ctx = mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn')
        with ctx.Pool(args.num_workers, initializer=_init_worker, initargs=(cfg, ec_sr)) as pool:
            consume(pool.imap(_work, tasks, chunksize=4))
    else:
        _init_worker(cfg, ec_sr)
        consume(map(_work, tasks))

    # ---- 통화 단위 판정 ----
    rows, n_fb = [], 0
    for i, s in enumerate(stems):
        if z_cnt[i] > 0:
            z = z_sum[i] / z_cnt[i]
            if wv is not None:
                w3 = wvc['w3']
                z = (w3['cnn'] * z / fu['scale_cnn'] + w3['ec'] * z_ec[i] / fu['scale_ecapa']
                     + w3['wv'] * z_wv[i] / wvc['scale_wv'])
            elif fu is not None:
                z = (1 - fu['w']) * z / fu['scale_cnn'] + fu['w'] * z_ec[i] / fu['scale_ecapa']
            g = LABEL_NAMES[int(z >= 0)]                 # 확률 0.5 이상 -> F (공지 Threshold Q1)
        else:
            g = FALLBACK_GENDER
            n_fb += 1
        name = wavs[s].name if INCLUDE_WAV_EXT else wavs[s].stem
        rows.append((name, g))
    rows.sort()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if WRITE_HEADER:
            w.writerow(['audio', 'gender'])
        w.writerows(rows)

    st_cnt = Counter(st for st in status if st != 'ok')
    el = time.time() - t_start
    print(f'  완료: {len(rows):,}통화 / 조각 {int(z_cnt.sum()):,}개 / fallback {n_fb}통화 {dict(st_cnt) if st_cnt else ""}')
    print(f'  예측 분포 F {sum(g == "F" for _, g in rows):,} / M {sum(g == "M" for _, g in rows):,}')
    print(f'  총 소요 {el:.1f}초 (통화당 {el/len(rows)*1000:.1f} ms, CNN batch {args.batch_size}, ECAPA 조각 {args.ecapa_chunk}개씩, WavLM 조각 {args.wavlm_chunk}개씩, workers {args.num_workers})')
    print(f'  저장: {out}')


if __name__ == '__main__':
    main()
