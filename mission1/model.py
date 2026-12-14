"""Mission 1 모델 코드
- GenderCNN:   로그 멜 조각 (B, 1, 64, 126) -> 로짓 (B,), 클수록 F
- WavLMGender: 16kHz 2초 조각 (B, 32000) -> 로짓 (B,), 클수록 F
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """(Conv -> BN -> ReLU) x 2 -> MaxPool"""
    def __init__(self, cin, cout, pool=(2, 2)):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(cout)
        self.pool  = nn.MaxPool2d(pool)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.pool(x)


class GenderCNN(nn.Module):
    def __init__(self, base=32, dropout=0.3):
        super().__init__()
        self.b1 = ConvBlock(1,        base)       # 64x126 -> 32x63
        self.b2 = ConvBlock(base,     base * 2)   #        -> 16x31
        self.b3 = ConvBlock(base * 2, base * 4)   #        ->  8x15
        self.b4 = ConvBlock(base * 4, base * 8)   #        ->  4x7
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(base * 8 * 2, 1)

    def forward(self, x):
        x = self.b4(self.b3(self.b2(self.b1(x))))
        x = x.mean(dim=2)                                              # 주파수축 평균
        x = torch.cat([x.mean(dim=2), x.max(dim=2).values], dim=1)     # 시간축 평균 + 최대
        return self.fc(self.drop(x)).squeeze(1)


class WavLMGender(nn.Module):
    """WavLM 프레임 출력 -> 유효 프레임 평균 풀링 -> 로짓 1개 (학습 노트북 셀 22와 같은 구조)
    pretrained=True: 사전학습 가중치로 시작 (학습용) / False: 설정만으로 구조 생성 (추론용, 이후 가중치 로드)"""
    def __init__(self, path, pretrained=True):
        super().__init__()
        from transformers import WavLMConfig, WavLMModel
        if pretrained:
            self.backbone = WavLMModel.from_pretrained(path)
        else:
            self.backbone = WavLMModel(WavLMConfig.from_pretrained(path, local_files_only=True))
        self.use_mask = self.backbone.config.feat_extract_norm == 'layer'
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, x, lens):
        mask = (torch.arange(x.shape[1], device=x.device)[None] < lens[:, None]).long()
        hs = self.backbone(x, attention_mask=mask if self.use_mask else None).last_hidden_state
        flen = self.backbone._get_feat_extract_output_lengths(lens)
        fm = (torch.arange(hs.shape[1], device=x.device)[None] < flen[:, None]).to(hs.dtype)
        pooled = (hs * fm[..., None]).sum(1) / fm.sum(1, keepdim=True).clamp(min=1)
        return self.head(self.drop(pooled)).squeeze(1)
