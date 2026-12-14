# Mission 1: 신고자 성별 분류 (F/M)

119 신고 통화 음성에서 신고자(speaker=1)의 성별을 예측합니다.
Validation 3,640통화 기준 Accuracy **0.9879** (오답 44)

## 실행 방법

```bash
pip install -r requirements.txt
python inference.py \
  --audio_dir {wav 폴더} \
  --label_dir {json 폴더} \
  --ckpt_path checkpoints/mission1_ens_fused3.pt \
  --output ./outputs/mission1.csv
```

- 인터넷 연결 없이 실행됩니다. 사전학습 모델의 설정과 가중치는 모두 `pretrained/`, `checkpoints/`에 들어 있습니다.
- GPU가 없으면 자동으로 CPU에서 실행됩니다. `--device cpu`로 지정할 수도 있습니다.
- GPU 메모리가 부족하면 `--ecapa_chunk`, `--wavlm_chunk` 값을 줄이세요 (기본값은 128, 64).
- torch, torchaudio는 실행 환경의 CUDA 버전에 맞는 빌드로 설치하세요 (requirements.txt 주석 참고).

## 출력 형식

CSV 파일, 헤더 없음, 한 줄에 한 통화씩 적습니다.

```
{파일명}.wav,F
{파일명}.wav,M
```

## 입력 사용 범위 (대회 규정)

- JSON에서는 발화별 `startAt`, `endAt`, `speaker`만 읽습니다 (`preprocess.py`의 `ALLOWED_UTT_FIELDS`).
- `gender`를 비롯한 다른 필드는 추론에 쓰지 않습니다.
- 판정 기준: 세 모델의 결합 로짓이 0 이상이면 F입니다. 확률 0.5 이상과 같습니다 (threshold 0.5 고정).

## 폴더 구조

```
mission1/
├── inference.py          # 실행 파일 (전처리 → 3모델 추론 → 결합 → CSV 저장)
├── preprocess.py         # 신고자 구간 추출, 2초 조각화, log-mel 계산
├── model.py              # GenderCNN, WavLMGender 구조
├── requirements.txt
├── checkpoints/
│   ├── mission1_ens_fused3.pt   # CNN 3시드 가중치 + ECAPA 분류기 + 결합 가중치
│   └── wavlm_ft.pt              # WavLM fine-tuning 가중치
├── pretrained/
│   ├── ecapa/                   # speechbrain/spkrec-ecapa-voxceleb
│   └── wavlm-base-plus/         # microsoft/wavlm-base-plus 설정 파일
├── Mission1_train.ipynb         # 학습 과정과 실험 결과 (출력 포함)
└── Mission1_EDA.ipynb           # 데이터 분석과 최종 모델 오류 분석 (출력 포함)
```

## 처리 과정

1. JSON의 발화 구간 정보로 신고자(speaker=1) 구간을 만들고, 상담원(speaker=0)과 겹친 부분을 잘라냅니다.
2. 신고자 구간을 2초 조각으로 자르고, 0.5초 미만 조각은 버립니다.
3. 조각마다 세 모델의 점수(로짓)를 계산하고, 통화별로 모읍니다.
   - Log-Mel CNN (8kHz, 3시드)
   - ECAPA-TDNN 화자 임베딩 + 로지스틱 회귀 (16kHz)
   - WavLM-base-plus fine-tuning (16kHz)
4. 모델별 점수를 Validation 로짓 크기의 중앙값으로 나눈 뒤 0.40 : 0.15 : 0.45로 더합니다.
5. 신고자 음성이 한 조각도 없는 통화는 Training 다수 클래스(F, 53.2%)로 예측합니다.

## 계산 효율

| 항목 | 값 |
|---|---|
| Total 파라미터 | 118,669,716 (CNN 3,519,459 / ECAPA 20,767,552 / WavLM 94,382,705) |
| Active 파라미터 | 118,669,716 (Total과 같음, 모든 모델을 매 통화에 사용) |
| 컴퓨팅 환경 | Google Colab, NVIDIA A100-SXM4-40GB (학습·추론 동일) |
| Validation 추론 batch size | 조각 단위로 CNN 1,024 / ECAPA 128 / WavLM 64 |
| Validation 전체 추론 시간 | 163.0초, 통화당 44.8ms (bf16, 전처리 포함) |
| 참고 | fp32 126.7초 (통화당 34.8ms), CPU는 통화당 약 4.5초 (20통화 표본) |

## 실행 환경

- Python 3.13, PyTorch 2.11.0, SpeechBrain 1.1.1, Transformers 5.18.0 (전체 버전은 requirements.txt 참고)
- 검증: 사전학습 모델 캐시를 지우고 오프라인 모드로 실행했을 때 Validation 결과가 같았습니다 (오답 44, F 1,953 / M 1,687). `Mission1_train.ipynb` 셀 30 참고.
