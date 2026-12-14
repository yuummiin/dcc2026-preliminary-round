# Mission 2: 발화 화자 분류 (신고자 1 / 119대원 0)

## 실행 방법
    pip install -r requirements.txt
    python inference.py --audio_dir {wav 폴더} --label_dir {json 폴더} --ckpt_path checkpoints/mission2_ensemble.pt --output ./outputs/mission2.csv

- 출력 CSV (헤더 없음): [audio file name], [startAt], [endAt], [speaker]
- 사전학습 모델은 pretrained/에 포함 (인터넷 다운로드 없음)

## 폴더 구조
| 경로 | 내용 |
|---|---|
| inference.py | 추론 실행 파일 |
| preprocess.py | 발화 조각 읽기, 모델 입력 변환, 비식별 처리음 검출 |
| model.py | 분류 모델 생성, WavLM + Whisper 융합 모델 |
| requirements.txt | 실행 환경 |
| checkpoints/ | 학습된 가중치, 결합 설정(mission2_ensemble.pt) |
| pretrained/ | wavlm-base-plus, unispeech-sat-base-plus, wav2vec2-xls-r-300m, whisper-base |
| 00_EDA ~ 08_submission.ipynb | 데이터 분석, 학습(학습 로그 포함), 제출 파일 생성·검증 |

## 처리 순서
1. JSON에서 발화별 startAt, endAt만 읽어 발화 조각을 자름 (text, speaker 등 다른 annotation 미사용)
2. 비식별 처리음 검출: 조각 오디오의 STFT에서 656Hz 부근 순음 프레임 비율이 0.8 이상이면 비식별 구간 (라벨 없이 오디오만으로 판단, 모든 발화에 같은 규칙)
3. 비식별 구간: wavlm_full 풀링 특징(256차원) -> 로지스틱 회귀 -> 신고자 확률
4. 음성 구간: wavlm_whisper_voice 0.3 + unispeech_voice 0.4 + xlsr_voice 0.3 (확률 가중 평균)
5. 확률 >= 0.5 -> 1(신고자), 아니면 0(119대원)

## 규정 준수
- 입력: 발화 조각(startAt~endAt) 하나의 오디오만 사용 (발화 순서, 다른 발화, 구간 밖 오디오 미사용)
- Validation: 학습에 미사용. 평가, epoch 선택, 결합 가중치·규제 강도 선택에만 사용 (공지 Q3)
- Decision Threshold: 0.5 고정 (prediction >= 0.5 -> 1), 클래스별 조정 없음
- 비식별 구간: 멘토링 답변(비프음은 파이프라인 차원에서 일괄 처리 가능)에 따라 오디오 기반 검출 후 분리 처리
- 사전학습 모델: Hugging Face 공개 모델을 로컬에서 사용 (상용 API 미사용)

## 계산 효율 (Validation 111,947개 발화 실측)
| 항목 | 값 |
|---|---|
| Total 파라미터 | 605,379,818 |
| Active 파라미터 | 605,379,818 (추론 시 전체 사용, Whisper는 인코더 앞단만 사용) |
| 추론 환경 | NVIDIA A100-SXM4-40GB (Google Colab) |
| 학습 환경 | NVIDIA A100 (Google Colab Pro+) |
| Validation batch size | 96 |
| Validation 전체 추론 시간 | 653.2초 (발화당 5.84 ms, 모델 로딩·비식별 구간 검출 포함) |

## 성능
- Validation Accuracy: 0.9346

## 노트북 (실행 순서)
| 노트북 | 결과물 |
|---|---|
| 00_EDA | 데이터 분석 (규모, 클래스 비율, 발화 길이, 오디오 스펙, 비식별 처리음) |
| 01_prepare | preprocess.py, model.py, pretrained/, 발화 목록, 비식별 구간 검출 |
| 02_wavlm_full | wavlm_full.pt (WavLM-base-plus, 전체 발화 2 epoch), masked_head.pt (비식별 구간 분류기) |
| 03_wavlm_voice | wavlm_voice.pt (음성 구간 2 epoch + 이어 학습) |
| 04_whisper_tcn_voice | Whisper-base + TCN (음성 구간 20 epoch, 체크포인트 평균) -> 05의 Whisper 가지 시작값 |
| 05_wavlm_whisper_voice | wavlm_whisper_voice.pt (WavLM + Whisper 융합) |
| 06_unispeech_voice | unispeech_voice.pt (UniSpeech-SAT-base-plus, 음성 구간) |
| 07_xlsr_voice | xlsr_voice.pt (wav2vec2-XLS-R-300M, 음성 구간) |
| 08_submission | 결합 가중치, inference.py, 검증, README |
