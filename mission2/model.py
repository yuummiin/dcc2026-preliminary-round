"""Mission 2 모델 코드

- build_classifier: 음성 사전학습 모델(WavLM, UniSpeech-SAT, XLS-R) + 분류 헤드 (Hugging Face 구조)
- WavLMWhisperFusion: WavLM 분류 모델에 Whisper 인코더 특징을 더한 융합 모델
  · WavLM 예측(로짓)에 [WavLM 풀링 특징 256 + Whisper 가지 특징 512]로 계산한 보정값을 더함
  · 보정 층의 마지막 층을 0으로 초기화해 학습 시작 시 WavLM과 같은 예측에서 출발
"""
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForAudioClassification


def build_classifier(cfg_dir):
    cfg = AutoConfig.from_pretrained(cfg_dir, num_labels=2, local_files_only=True)
    return AutoModelForAudioClassification.from_config(cfg)


class WhisperFront:
    def __init__(self, path, layer=1, device='cuda', dtype=torch.bfloat16):
        from transformers import WhisperFeatureExtractor, WhisperModel
        fe = WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)
        try:
            m = WhisperModel.from_pretrained(path, dtype=dtype, attn_implementation='sdpa', local_files_only=True)
        except TypeError:
            m = WhisperModel.from_pretrained(path, torch_dtype=dtype, attn_implementation='sdpa', local_files_only=True)
        enc = m.get_encoder()
        self.final_ln = enc.layer_norm if layer == len(enc.layers) else None
        enc.layers = enc.layers[:layer]
        self.enc = enc.to(device, dtype).eval(); del m
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.dtype = dtype
        self.mel_fb = torch.tensor(fe.mel_filters, dtype=torch.float32, device=device).T
        self.window = torch.hann_window(fe.n_fft, device=device)
        self.n_fft, self.hop = fe.n_fft, fe.hop_length
        self.dim = enc.conv2.out_channels
        params = inspect.signature(enc.layers[0].forward).parameters
        self.layer_kw = {k: None for k in ('attention_mask', 'layer_head_mask') if k in params}

    def log_mel(self, x):
        spec = torch.stft(x, self.n_fft, self.hop, window=self.window, return_complex=True)
        mel = self.mel_fb @ (spec[..., :-1].abs() ** 2)
        log = torch.clamp(mel, min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0

    @torch.no_grad()
    def __call__(self, x, valid):
        with torch.autocast('cuda', enabled=False):
            h = F.gelu(self.enc.conv1(self.log_mel(x.float()).to(self.dtype)))
            h = F.gelu(self.enc.conv2(h)).permute(0, 2, 1)
            T = h.shape[1]
            h = h + self.enc.embed_positions.weight[:T]
            for layer in self.enc.layers:
                o = layer(h, **self.layer_kw)
                h = o[0] if isinstance(o, (tuple, list)) else o
            if self.final_ln is not None:
                h = self.final_ln(h)
        n_valid = torch.clamp(torch.ceil(valid.float() / (self.hop * 2)), 1, T)
        return h.float(), torch.arange(T, device=x.device)[None] < n_valid[:, None]

    def num_params(self):
        return sum(p.numel() for p in self.enc.parameters())


def masked_mean_std(h, m):
    w = m.unsqueeze(-1).float(); n = w.sum(1).clamp(min=1)
    mu = (h * w).sum(1) / n
    sd = (((h - mu[:, None]) ** 2 * w).sum(1) / n).clamp(min=1e-6).sqrt()
    return torch.cat([mu, sd], -1)


class WhisperBranch(nn.Module):
    def __init__(self, D=512, C=256, dilations=(1, 2, 4, 8), p=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.inp = nn.Conv1d(D, C, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(C, C, 3, padding=d, dilation=d),
                                                   nn.BatchNorm1d(C), nn.GELU(), nn.Dropout(p)) for d in dilations])

    def forward(self, h, m):
        mf = m[:, None].float()
        x = self.inp(self.norm(h).transpose(1, 2)) * mf
        for b in self.blocks:
            x = (x + b(x)) * mf
        return masked_mean_std(x.transpose(1, 2), m)


class WavLMWhisperFusion(nn.Module):
    def __init__(self, wavlm_cfg_dir):
        super().__init__()
        self.wc = build_classifier(wavlm_cfg_dir)
        self.enc_name = self.wc.base_model_prefix
        self.wb = WhisperBranch()
        self.fuse = nn.Sequential(nn.Linear(256 + 512, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, input_values, attention_mask, wh, wm):
        out = getattr(self.wc, self.enc_name)(input_values, attention_mask=attention_mask)
        h = self.wc.projector(out.last_hidden_state)
        pm = self.wc._get_feature_vector_attention_mask(h.shape[1], attention_mask).unsqueeze(-1).to(h.dtype)
        pooled = (h * pm).sum(1) / pm.sum(1).clamp(min=1)
        base = self.wc.classifier(pooled)
        return base + self.fuse(torch.cat([pooled.float(), self.wb(wh, wm).float()], 1))
