"""
Mission 3 (환자 증상 인식) 추론 스크립트

실행 (출제문제 11쪽 실행규칙):
    python inference.py --audio_dir {wav folder} --label_dir {json folder} \
                        --ckpt_path checkpoints/ensemble.json --output ./outputs/mission3.csv

동작
1. label_dir 아래 모든 json에서 utterances[].text만 읽음 (symptom 정답은 읽지 않음, audio_dir는 사용하지 않음)
2. ensemble.json에 적힌 6개 모델(3계열 x seed 2개)로 증상별 확률 계산
   - 구조 / tokenizer: pretrained/<백본>/,  학습된 가중치: checkpoints/<모델>/model.pt
3. 모델별 가중치로 확률 가중 평균 -> threshold 0.5 고정으로 증상 결정 (0~9개)
4. CSV 저장: [label file name], [symptom]  (symptom 예: "['구토', '복통']")

--ckpt_path에는 checkpoints/ensemble.json을 주면 된다. checkpoints 폴더, 제출 폴더, checkpoints 안의 model.pt를
줘도 ensemble.json을 자동으로 찾아 6개 모델 앙상블로 추론한다. (checkpoints/<모델> 폴더 하나를 주면 그 모델만 사용)
GPU 메모리가 부족하면 batch를 절반씩 줄여 자동으로 다시 시도한다.
필요한 파일이 모두 제출 폴더 안에 있어 인터넷 연결이 필요 없다.
"""
import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')           # 허브 접속 없이 로컬 파일만 사용
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # 같은 폴더의 preprocess.py / model.py import

import numpy as np
import torch

from preprocess import (TARGETS, DECISION_THRESHOLD, find_jsons, load_json, load_records, build_text_cls,
                        encode_records, probs_to_labels, format_symptoms)
from model import load_member, predict_probs, predict_probs_cls, count_params

CLS_BATCH = 64       # [CLS] 모델: 한 번에 64통화
CHUNK_BATCH = 16     # chunk 모델: 한 번에 16통화 (통화당 최대 16 chunk)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_ensemble_json(ckpt_path):
    """--ckpt_path로 무엇을 받아도 앙상블 설정 파일(ensemble.json)을 찾음
    - ensemble.json 파일 / checkpoints 폴더 / 제출 폴더 / checkpoints 안의 model.pt 등 어느 쪽이든 허용
    - 경로가 없으면 이 스크립트 옆의 checkpoints/ensemble.json 사용"""
    p = os.path.abspath(ckpt_path) if ckpt_path else ''
    if os.path.isfile(p) and p.endswith('.json'):
        return p
    base = p if os.path.isdir(p) else os.path.dirname(p)
    cands = [os.path.join(base, 'ensemble.json'), os.path.join(base, 'checkpoints', 'ensemble.json'),
             os.path.join(os.path.dirname(base), 'ensemble.json'),
             os.path.join(SCRIPT_DIR, 'checkpoints', 'ensemble.json')]
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f'ensemble.json을 찾을 수 없습니다: --ckpt_path {ckpt_path}')


def load_members(ckpt_path):
    """-> ([{path, weight}], pretrained 폴더 경로)
    checkpoints/<모델> 폴더 하나(meta.json 있음)를 주면 그 모델 하나로만 추론, 그 외에는 ensemble.json의 6개 모델"""
    p = os.path.abspath(ckpt_path) if ckpt_path else ''
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, 'meta.json')):
        ckpt_dir = os.path.dirname(p.rstrip('/\\'))
        members = [{'path': p, 'weight': 1.0}]
        print(f'단일 모델 추론: {p}')
    else:
        ens_path = find_ensemble_json(ckpt_path)
        ckpt_dir = os.path.dirname(ens_path)                                # checkpoints/
        cfg = json.load(open(ens_path, encoding='utf-8'))
        members = [dict(m, path=os.path.join(ckpt_dir, m['path'])) for m in cfg['members']]
        print(f'앙상블 설정: {ens_path}')
    pretrained_root = os.path.join(os.path.dirname(ckpt_dir), 'pretrained')   # checkpoints/와 같은 위치의 pretrained/
    return members, pretrained_root


def with_oom_retry(fn, batch, name):
    """GPU 메모리가 부족하면 batch를 절반으로 줄여 다시 시도 (정상 환경에서는 그대로 1번 실행)"""
    while True:
        try:
            return fn(batch), batch
        except torch.cuda.OutOfMemoryError:
            if batch <= 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f'  {name}: GPU 메모리 부족 -> batch {batch}로 다시 시도')


def run_inference(label_dir, ckpt_path, output_path, batch=CHUNK_BATCH):
    t_start = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp = None

    members, pretrained_root = load_members(ckpt_path)
    paths = find_jsons(label_dir)
    recs = load_records(paths, with_label=False)           # 정답(symptom)은 읽지 않음
    print(f'json {len(recs)}개 | 모델 {len(members)}개 | device {device}')

    P = np.zeros((len(recs), len(TARGETS)), dtype=np.float64)
    wsum = 0.0
    n_params = 0
    used_batch = {'cls': CLS_BATCH, 'chunk': batch}       # 실제로 사용한 batch (메모리 부족 시 줄어듦)
    cls_texts = None
    for m in members:
        t0 = time.time()
        model, tok, meta = load_member(m['path'], pretrained_root, device)
        if meta['type'] == 'cls':
            # [CLS] 모델: 앞 512토큰, 익명화 표기 제거 전처리
            if cls_texts is None:
                cls_texts = [build_text_cls(load_json(r['path'])) for r in recs]
            p, used = with_oom_retry(lambda b: predict_probs_cls(model, tok, cls_texts, meta['max_len'], device,
                                                                 batch_size=b), CLS_BATCH, os.path.basename(m['path']))
            used_batch['cls'] = min(used_batch['cls'], used)
        else:
            # chunk + mean pooling 모델: 512토큰 chunk(128 겹침) -> 통화별 max
            chunks = encode_records(recs, tok, meta['max_len'], meta['overlap'])
            p, used = with_oom_retry(lambda b: predict_probs(model, chunks, tok.pad_token_id, device, calls_per_batch=b,
                                                             max_chunks=meta['eval_chunks'], amp_dtype=amp),
                                     batch, os.path.basename(m['path']))
            used_batch['chunk'] = min(used_batch['chunk'], used)
        n_params += count_params(model)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        P += m['weight'] * p.astype(np.float64)               # 확률 가중 평균
        wsum += m['weight']
        print(f"  {os.path.basename(m['path'].rstrip('/'))}: weight {m['weight']:.3f} ({time.time() - t0:.1f}s)")
    P /= wsum

    # threshold 0.5 고정 (예측이 0개여도 따로 채우지 않음)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label file name', 'symptom'])
        for r, row in zip(recs, P):
            w.writerow([r['file'], format_symptoms(probs_to_labels(row, DECISION_THRESHOLD))])
    print(f'저장 완료: {output_path} ({len(recs)}행)')

    # 계산 효율 정보 (출제문제 권장 항목)
    elapsed = time.time() - t_start
    env = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    print(f'[계산 효율] 파라미터 Total {n_params / 1e6:,.1f}M / Active {n_params / 1e6:,.1f}M (모든 파라미터 사용) | '
          f"환경 {env} | batch [CLS] {used_batch['cls']}통화, chunk {used_batch['chunk']}통화(통화당 최대 16 chunk) | "
          f'전체 {elapsed:.1f}초 ({len(recs)}통화, 모델 로딩 포함), 통화당 {elapsed / max(len(recs), 1):.3f}초')
    return paths, P


def main():
    ap = argparse.ArgumentParser(description='Mission 3 환자 증상 인식 추론')
    ap.add_argument('--audio_dir', default=None, help='wav 폴더 (Mission 3에서는 사용하지 않음)')
    ap.add_argument('--label_dir', required=True, help='라벨링데이터 json 폴더')
    ap.add_argument('--ckpt_path', default='checkpoints/ensemble.json',
                    help='checkpoints/ensemble.json (checkpoints 폴더나 제출 폴더를 줘도 됨) 또는 checkpoints/<모델> 폴더 하나')
    ap.add_argument('--output', default='./outputs/mission3.csv', help='결과 csv 경로')
    args = ap.parse_args()
    run_inference(args.label_dir, args.ckpt_path, args.output)


if __name__ == '__main__':
    main()
