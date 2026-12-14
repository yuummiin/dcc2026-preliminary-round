"""
Mission 3 (환자 증상 인식) 전처리 / 평가 코드
- json 로딩, 입력 텍스트 구성, 토큰 chunk 분할, 라벨(9개 증상) multi-hot 변환, Macro F1, 결과 문자열 변환
- 학습 노트북(Mission3_EDA.ipynb, Mission3_train.ipynb)과 inference.py가 같은 파일을 함께 사용한다.

대회 규정 반영
- 입력은 utterances[].text 만 사용 (speaker, startAt/endAt 등 다른 필드는 사용하지 않음)
- 발화 순서는 json에 저장된 순서를 그대로 사용
- symptom 중 9개 대상 증상만 남기고 나머지 라벨만 제거 (샘플은 유지)
- 확률 -> 라벨 변환 threshold는 모든 증상 0.5 고정
"""
import os
import re
import json
import glob
import pickle
import random

import numpy as np

# 라벨 순서 (고정): multi-hot 벡터의 인덱스와 1:1 대응
TARGETS = ['고열', '구토', '두통', '복통', '어지러움', '열상', '오심', '전신쇠약', '호흡곤란']
T2I = {t: i for i, t in enumerate(TARGETS)}
DECISION_THRESHOLD = 0.5   # 대회 규정: 모든 클래스 0.5 고정


# ----------------------------------------------------------------------------
# 파일 탐색 / train·val 구분
# ----------------------------------------------------------------------------
_VAL_PAT = re.compile(r'(valid|validation|/vl[_/]|^vl_|검증)', re.IGNORECASE)


def infer_split(path):
    """경로에 Validation / VL / 검증이 들어 있으면 'val', 아니면 'train'"""
    return 'val' if _VAL_PAT.search(path.replace('\\', '/')) else 'train'


def find_jsons(root):
    """root 아래의 모든 json 경로 (정렬된 순서)"""
    return sorted(glob.glob(os.path.join(root, '**', '*.json'), recursive=True))


# ----------------------------------------------------------------------------
# json 로딩 / 라벨
# ----------------------------------------------------------------------------
_WS = re.compile(r'\s+')


def load_json(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


def normalize_text(t):
    """공백 정리만 수행 (모든 샘플에 동일 적용)"""
    return _WS.sub(' ', t).strip()


def get_utterance_texts(d):
    """전사 텍스트 리스트 (json에 저장된 발화 순서 그대로)"""
    out = []
    for u in d.get('utterances') or []:
        t = u.get('text') if isinstance(u, dict) else None
        if t is None:
            continue
        t = normalize_text(str(t))
        if t:
            out.append(t)
    return out


def get_target_symptoms(d):
    """[학습/평가 전용] symptom 중 9개 대상 증상만 남김"""
    s = d.get('symptom')
    if s is None:
        return []
    if isinstance(s, str):
        s = [s]
    out = []
    for x in s:
        x = str(x).strip()
        if x in T2I and x not in out:
            out.append(x)
    return out


def to_multihot(symptoms):
    y = np.zeros(len(TARGETS), dtype=np.float32)
    for s in symptoms:
        y[T2I[s]] = 1.0
    return y


def load_records(paths, with_label=True):
    """json 경로 리스트 -> [{file, path, utts, (y)}]. 추론 시에는 with_label=False로 정답을 읽지 않음"""
    recs = []
    for p in paths:
        d = load_json(p)
        r = {'file': os.path.basename(p), 'path': p, 'utts': get_utterance_texts(d)}
        if with_label:
            r['y'] = to_multihot(get_target_symptoms(d))
        recs.append(r)
    return recs


def load_split(data_root, cache_path=None):
    """data_root 아래 json을 읽어 train/val로 나눔 (cache_path가 있으면 pickle 재사용)"""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    paths = find_jsons(data_root)
    out = {'train': load_records([p for p in paths if infer_split(p) == 'train']),
           'val': load_records([p for p in paths if infer_split(p) == 'val'])}
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(out, f)
    return out


# ----------------------------------------------------------------------------
# 입력 텍스트 ① [CLS] 모델: 발화를 공백으로 이어 붙이고 익명화 표기 제거, 앞 512토큰만 사용
# ----------------------------------------------------------------------------
_MASK_RE = re.compile(r"\[개인정보\]|\[확인불가\]|\*+")


def clean_text(s):
    """익명화 / 인식불가 표기 제거 (모든 샘플에 동일 적용)"""
    s = _MASK_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_text_cls(call):
    """통화 json 하나 -> [CLS] 모델 입력 문자열 (utterances[].text만, json의 발화 순서 그대로)"""
    text = " ".join(u.get("text", "") for u in call.get("utterances", []) if u.get("text"))
    return clean_text(text)


# ----------------------------------------------------------------------------
# 입력 텍스트 ② chunk 모델: 발화 사이에 [SEP]를 넣어 이어 붙이고, 512토큰 chunk(128 겹침)로 분할
# ----------------------------------------------------------------------------
def build_text(utts, tokenizer):
    """발화 사이에 [SEP] 경계만 넣어 이어 붙임 (화자 정보는 넣지 않음)"""
    sep = f" {tokenizer.sep_token} " if tokenizer.sep_token else " "
    return sep.join(utts)


def make_chunks(ids, tokenizer, max_len=512, overlap=128):
    """토큰 id 리스트 -> [CLS] ... [SEP] 형태의 chunk 리스트 (overlap 토큰만큼 겹치게)"""
    cls = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    body = max_len - 2
    step = max(body - overlap, 1)
    if len(ids) <= body:
        spans = [ids]
    else:
        spans = [ids[s:s + body] for s in range(0, len(ids) - overlap, step)]
        if len(spans[-1]) < body:                 # 마지막 창은 통화 끝에 맞춰 꽉 채움
            spans[-1] = ids[-body:]
    return [[cls] + list(s) + [sep] for s in spans]


def select_chunks(chunks, k, train, rng=random):
    """chunk가 k개보다 많을 때: 학습은 처음·끝 + 무작위 중간, 평가는 균등 간격으로 k개 선택"""
    n = len(chunks)
    if k is None or n <= k:
        return chunks
    if train:
        idx = [0] + sorted(rng.sample(range(1, n - 1), k - 2)) + [n - 1]
    else:
        idx = sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))
    return [chunks[i] for i in idx]


def encode_records(recs, tokenizer, max_len, overlap):
    """records(utts 포함) -> 통화별 chunk 리스트"""
    texts = [build_text(r['utts'], tokenizer) for r in recs]
    enc = tokenizer(texts, add_special_tokens=False)['input_ids']
    return [make_chunks(ids, tokenizer, max_len, overlap) for ids in enc]


# ----------------------------------------------------------------------------
# 평가 (출제문제 10쪽 방식: 클래스별 F1 -> 9개 단순 평균)
# ----------------------------------------------------------------------------
def macro_f1(y_true, y_prob, thr=DECISION_THRESHOLD, verbose=False):
    """반환: (Macro F1, 클래스별 F1 리스트). verbose=True면 클래스별 TP/FP/FN 표 출력"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= thr).astype(int)
    f1s, rows = [], []
    for j, name in enumerate(TARGETS):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f)
        rows.append((name, int(y_true[:, j].sum()), tp, fp, fn, p, r, f))
    m = float(np.mean(f1s))
    if verbose:
        print(f"{'class':8s} {'n_pos':>6s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'P':>6s} {'R':>6s} {'F1':>6s}")
        for name, n, tp, fp, fn, p, r, f in rows:
            print(f"{name:8s} {n:6d} {tp:5d} {fp:5d} {fn:5d} {p:6.3f} {r:6.3f} {f:6.3f}")
        print(f"Macro F1 = {m:.4f}")
    return m, f1s


# ----------------------------------------------------------------------------
# 출력 변환
# ----------------------------------------------------------------------------
def probs_to_labels(prob_row, thr=DECISION_THRESHOLD):
    """확률 (9,) -> 0.5 이상인 증상 이름 리스트 (0개일 수도 있음)"""
    return [TARGETS[j] for j in range(len(TARGETS)) if prob_row[j] >= thr]


def format_symptoms(labels):
    """['두통', '복통'] -> "['두통', '복통']" (출제문제 9쪽 예시와 같은 string 형식)"""
    return str(labels)
