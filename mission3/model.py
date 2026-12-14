"""
Mission 3 (환자 증상 인식) 모델 코드

모델 ① chunk + mean pooling 분류기 (KcELECTRA, DAPT RoBERTa-large 계열) - SymptomClassifier
  - 사전학습 인코더 -> 토큰 표현 평균(mean pooling) -> Dropout -> Linear(9)
  - 긴 통화는 512토큰 chunk(128 겹침)로 나눠 chunk별 logit을 구한 뒤 통화 단위 최댓값(max pooling)
    (증상은 통화 어딘가에서 한 번만 언급돼도 양성이므로 max pooling 사용)
모델 ② [CLS] 분류기 (RoBERTa-large 계열) - ClsClassifier
  - 앞 512토큰 -> 인코더 -> [CLS] 벡터 -> Dropout -> Linear(9)
  - chunk 모델과 대화를 요약하는 방식이 달라 오류 패턴이 달라짐 -> 앙상블에서 보완

두 모델 모두 logit을 반환하고, 확률은 sigmoid로 계산한다.
사전학습 가중치 / config / tokenizer는 제출 폴더의 pretrained/<백본 이름>/ 에서 읽는다 (인터넷 불필요).
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from preprocess import select_chunks

N_LABELS = 9


# ----------------------------------------------------------------------------
# 모델 ① chunk + mean pooling
# ----------------------------------------------------------------------------
class SymptomClassifier(nn.Module):
    def __init__(self, pretrained_dir, n_labels=N_LABELS, dropout=0.1, from_config=False):
        """from_config=True: config로 구조만 만들고 가중치는 학습된 model.pt에서 불러옴 (추론 시)"""
        super().__init__()
        cfg = AutoConfig.from_pretrained(pretrained_dir)
        self.encoder = AutoModel.from_config(cfg) if from_config else AutoModel.from_pretrained(pretrained_dir)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(cfg.hidden_size, n_labels)
        self.n_labels = n_labels

    def forward(self, input_ids, attention_mask, chunk2call, n_calls):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        emb = (h * m).sum(1) / m.sum(1).clamp(min=1.0)              # mean pooling   [n_chunk, H]
        logits = self.head(self.drop(emb)).float()                    # chunk별 logit  [n_chunk, 9]
        idx = chunk2call.unsqueeze(1).expand(-1, self.n_labels)
        out = torch.full((n_calls, self.n_labels), -1e4, device=logits.device, dtype=logits.dtype)
        return out.scatter_reduce(0, idx, logits, reduce='amax', include_self=True)   # 통화별 max [n_call, 9]


class CallDataset(torch.utils.data.Dataset):
    """통화별 chunk 리스트 데이터셋 (chunk가 많은 통화는 select_chunks로 개수 제한)"""
    def __init__(self, chunk_lists, labels=None, max_chunks=None, train=False):
        self.c, self.y, self.k, self.train = chunk_lists, labels, max_chunks, train

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        ch = select_chunks(self.c[i], self.k, self.train)
        return ch, (None if self.y is None else self.y[i])


def make_collate(pad_id):
    """통화 여러 개의 chunk를 한 배치로 펼치고, chunk가 어느 통화 것인지(chunk2call) 기록"""
    def collate(batch):
        ids, c2c, ys = [], [], []
        for ci, (chunks, y) in enumerate(batch):
            for c in chunks:
                ids.append(c)
                c2c.append(ci)
            ys.append(y)
        L = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        y = None if ys[0] is None else torch.tensor(np.stack(ys), dtype=torch.float32)
        return input_ids, mask, torch.tensor(c2c, dtype=torch.long), len(batch), y
    return collate


@torch.no_grad()
def predict_probs(model, chunk_lists, pad_id, device, calls_per_batch=16, max_chunks=16, amp_dtype=None):
    """chunk 모델 통화별 확률 (N, 9). 길이순으로 묶어 padding을 줄인 뒤 원래 순서로 되돌림"""
    model.eval()
    order = np.argsort([sum(len(c) for c in cl) for cl in chunk_lists])
    ds = CallDataset([chunk_lists[i] for i in order], None, max_chunks, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=calls_per_batch, shuffle=False, collate_fn=make_collate(pad_id))
    out = []
    for input_ids, mask, c2c, n, _ in dl:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            lg = model(input_ids.to(device), mask.to(device), c2c.to(device), n)
        out.append(torch.sigmoid(lg.float()).cpu().numpy())
    P = np.concatenate(out)
    res = np.zeros_like(P)
    res[order] = P
    return res


# ----------------------------------------------------------------------------
# 모델 ② [CLS]
# ----------------------------------------------------------------------------
class ClsClassifier(nn.Module):
    def __init__(self, pretrained_dir, n_labels=N_LABELS, dropout=0.1, from_config=False):
        """from_config=True: config로 구조만 만들고 가중치는 학습된 model.pt에서 불러옴 (추론 시)"""
        super().__init__()
        cfg = AutoConfig.from_pretrained(pretrained_dir)
        self.enc = AutoModel.from_config(cfg) if from_config else AutoModel.from_pretrained(pretrained_dir)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.config.hidden_size, n_labels)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.head(self.drop(h))


@torch.no_grad()
def predict_probs_cls(model, tok, texts, max_len, device, batch_size=64):
    """[CLS] 모델 확률 (N, 9). 길이순 정렬로 padding을 줄인 뒤 원래 순서로 되돌림"""
    enc = tok(texts, truncation=True, max_length=max_len, return_token_type_ids=False)
    order = np.argsort([len(x) for x in enc["input_ids"]])
    probs = np.zeros((len(texts), N_LABELS), dtype=np.float32)
    use_amp = device.type == "cuda"
    model.eval()
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        feats = tok.pad([{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]} for i in idx],
                        return_tensors="pt")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(feats["input_ids"].to(device), feats["attention_mask"].to(device))
        probs[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


# ----------------------------------------------------------------------------
# Loss: BCE + 증상별 pos_weight = sqrt(neg/pos)
# ----------------------------------------------------------------------------
class PosWeightBCE(nn.Module):
    """희귀 증상의 양성 오차에 더 큰 가중치. 원비율(neg/pos) 대신 제곱근으로 완만하게 (1~10 범위로 제한)"""
    def __init__(self, Ytrain):
        super().__init__()
        pos = Ytrain.sum(0)
        neg = len(Ytrain) - pos
        pw = np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1.0, 10.0)
        self.register_buffer('pw', torch.tensor(pw, dtype=torch.float32))
        print('pos_weight:', np.round(pw, 2))

    def forward(self, logits, y):
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pw)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# 학습 완료 모델 불러오기 (학습 노트북 확인용 / inference.py 공통)
# ----------------------------------------------------------------------------
def load_member(ckpt_dir, pretrained_root, device):
    """checkpoints/<모델>/ (model.pt + meta.json) -> (model, tokenizer, meta)
    구조·tokenizer는 pretrained/<meta['backbone']>/ 에서 만들고, 가중치는 model.pt로 덮어씀"""
    meta = json.load(open(os.path.join(ckpt_dir, 'meta.json'), encoding='utf-8'))
    pdir = os.path.join(pretrained_root, meta['backbone'])
    tok = AutoTokenizer.from_pretrained(pdir)
    if meta['type'] == 'cls':
        model = ClsClassifier(pdir, dropout=meta.get('dropout', 0.1), from_config=True)
    else:
        model = SymptomClassifier(pdir, dropout=meta.get('dropout', 0.1), from_config=True)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, 'model.pt'), map_location='cpu'), strict=True)
    return model.to(device), tok, meta
