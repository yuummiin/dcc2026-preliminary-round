# Mission 3 환자 증상 인식 - 제출 파일 (팀 데이터 파수꾼)

## 파일 구성
| 파일 / 폴더 | 내용 |
|---|---|
| `inference.py` | 추론 스크립트 (출제문제 11쪽 실행규칙) |
| `model.py` | 모델 코드: chunk + mean pooling 분류기, [CLS] 분류기, Loss, 추론 함수 |
| `preprocess.py` | 전처리 / 평가: json 로딩, 입력 텍스트·chunk 구성, 라벨 처리, Macro F1, 출력 형식 |
| `requirements.txt` | 필요 패키지 |
| `Mission3_EDA.ipynb` | 데이터 분석 (모델 설계 근거) |
| `Mission3_train.ipynb` | 학습 노트북 (학습 로그 포함): 후보 6개 계열 학습 -> DAPT -> 계열 앙상블 비율 선택 (최종 Val 0.6631) |
| `Mission3_package.ipynb` | 학습된 최종 6개 모델을 이 폴더 구조로 정리 + `inference.py`로 Validation 재현 확인 (0.6631) |
| `pretrained/<백본>/` | 사전학습 백본: config.json, model.safetensors, tokenizer |
| `checkpoints/<모델>/` | 학습 완료 가중치 `model.pt` + 설정 `meta.json` |
| `checkpoints/ensemble.json` | 앙상블 구성 (모델 6개와 가중치) |
| `outputs/mission3.csv` | Validation 추론 결과 |

## 실행
```
pip install -r requirements.txt
python inference.py --audio_dir {wav folder} --label_dir {json folder} \
                    --ckpt_path checkpoints/ensemble.json --output ./outputs/mission3.csv
```
- `--audio_dir`는 형식만 받고 사용하지 않음 (입력은 json의 `utterances[].text`만 사용)
- 출력 CSV: `label file name`, `symptom` (예: `['구토', '복통']`, 증상이 없으면 `[]`)
- threshold 0.5 고정, 인터넷 연결 불필요 (구조·tokenizer는 `pretrained/`, 가중치는 `checkpoints/`에서 읽음)
- GPU가 있으면 자동으로 사용, 없으면 CPU로 동작 (CPU는 느림)

## 최종 모델
3계열 x seed 2개 = 6개 모델의 확률 가중 평균 (후보 6개 계열 중 Validation으로 비율 선택, 최종 0.2 / 0.3 / 0.5)

`model.py`의 두 분류기는 학습 노트북의 모델 코드와 같은 구조(가중치 key 동일)이며, `checkpoints/<모델>/meta.json`의 `source`에 원래 학습 폴더 이름을 적어 두었다.

| 계열 | 백본 (`pretrained/`) | 입력 / 헤드 | 모델 (`checkpoints/`) |
|---|---|---|---|
| [CLS] RoBERTa-large | klue-roberta-large | 앞 512토큰 / [CLS] | cls_large_s42, cls_large_s43 |
| KcELECTRA | KcELECTRA-base-v2022 | 512 chunk / mean pooling + max | kcelectra_s42, kcelectra_s7 |
| DAPT RoBERTa-large | dapt-roberta-large (klue/roberta-large + 119 대화 MLM 추가학습) | 512 chunk / mean pooling + max | dapt_s42, dapt_s7 |

## 계산 효율 (Validation 3,640통화 기준)
| 항목 | 값 |
|---|---|
| 파라미터 | [CLS] RoBERTa-large 336.7M x 2, KcELECTRA 127.2M x 2, DAPT RoBERTa-large 336.7M x 2 = Total 1,601.0M / Active 1,601.0M (모든 파라미터 사용) |
| 학습·추론 환경 | Google Colab, NVIDIA A100 40GB (학습은 bf16/fp16 혼합정밀도) |
| 추론 batch size | [CLS] 모델 64통화, chunk 모델 16통화 (통화당 최대 16 chunk) |
| 추론 시간 | 6개 모델 전체 158.5초 (드라이브에서 모델 로딩 포함), 통화당 0.044초 - `Mission3_package.ipynb` 실측 |

`inference.py`는 실행이 끝나면 위 항목(파라미터 수, 환경, batch size, 전체/통화당 시간)을 `[계산 효율]` 줄로 출력한다.
