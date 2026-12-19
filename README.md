# Tekken 8 Hit-Level Classification

철권 8 공격 기술 영상에서 공격 캐릭터의 관절을 뽑아, 기술의 **판정 높이(상단 High / 중단 Middle / 하단 Low)** 를 분류하는 프로젝트입니다.

## 연구 질문
철권의 기술 모션은 직관적으로 설계되어 있는가?
플레이어는 화면을 보고 막을 높이를 정합니다. 화면에 보이는 공격 모션만으로 판정 높이를 맞힐 수 있는지, 어디서 어긋나는지를 봅니다.

## 데이터
| 클래스 | 정답 기준 | 학습 영상 |
|---|---|---|
| High (상단) | 모든 타가 상단 판정인 기술 | 30 |
| Middle (중단) | 모든 타가 중단 판정인 기술 | 30 |
| Low (하단) | 모든 타가 하단 판정인 기술 | 30 |

- 출처: YouTube 채널 ToniToniVersus 의 "Tekken 8 - <캐릭터> Full Move List (Launch Version)" 영상을 기술 단위로 직접 잘라 썼습니다. 연습 모드, 마네킹 상대, 공격 캐릭터가 왼쪽에서 시작합니다.
- 캐릭터 11명: Asuka, Bryan, Claudio, Dragunov, Hwoarang, Jun, Kazuya, King, Lars, Paul, Reina
- 판정은 공식 기술표 기준입니다. 타마다 판정이 다른 기술과 잡기는 넣지 않았습니다.
- 영상(파일) 이름(예: `Law_OneTwo`)은 분류하기 쉽게 붙인 별칭으로, 공식 기술명과 다를 수 있습니다. 판정(라벨)은 공식 기술표 기준입니다.
- 영상은 저장소에 올리지 않고, 뽑아낸 관절 좌표만 올립니다.
  - `data/raw_keypoints/` : YOLO 골격 (최종 모델용)
  - `data/raw_keypoints_mediapipe/` : MediaPipe 골격 (비교 실험 E0~T1 용)
  - `data/test_keypoints/` : 테스트 영상의 YOLO 골격

## 1. 환경과 설치
- Python 3.12.10 (Windows)
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
- YOLO 포즈 모델(`models/yolo11x-pose.pt`)은 추출을 처음 실행할 때 자동으로 받아집니다. 자동으로 안 되면 아래 주소에서 받아 `models` 폴더에 넣습니다.
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-pose.pt
- MediaPipe 비교 실험의 추출을 다시 할 때만 `models/pose_landmarker_heavy.task` 가 필요합니다.
```
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task" -OutFile ".\models\pose_landmarker_heavy.task"
```

## 2. 재실행 순서
저장소에 관절 좌표가 들어 있으므로 1단계(추출)는 건너뛰고 2단계부터 실행해도 됩니다.

| 단계 | 명령 | 결과 |
|---|---|---|
| 1. 관절 추출 (YOLO) | `python scripts/p1_create_raw_keypoints_tekken_yolo.py` | `data/raw_keypoints`, `data/test_keypoints` |
| 1'. 관절 추출 (MediaPipe, 비교용) | `python scripts/p1_create_raw_keypoints_tekken_v4.py` | `data/raw_keypoints_mediapipe` |
| 2. 초기 실험 E0~E3c (영상 89개 전체, 탐색용) | `python scripts/p3_tekken_experiments.py` | `results/experiments.json` |
| 3. 비교 실험 E0·E1·E3c·F1·F2 (품질 기준 통과 83개, 아래 결과표) | `python scripts/p3_contact_experiments.py` | `results/contact_experiments.json` |
| 4. 비교 실험 G1~T3 | `python scripts/p3_final_experiments.py` | `results/final_experiments.json` |
| 5. T3 반응 기준값 고르기 | `python scripts/p3_react_threshold.py` | `results/react_threshold.json` |
| 5-1. T4 시도 (부위·순간을 모델이 고르기) | `python scripts/p3_limb_attention.py` | `results/exp_t4.json` |
| 6. **최종 모델 학습** | `python scripts/p3_train_final.py` | `checkpoints/final_model.pth`, `results/time_weights.png` |
| 7. 테스트 평가 (한 번만) | `python scripts/p4_predict_tekken.py` | `results/test_predictions.csv`, `results/test_results.json`, `results/confusion_matrix.png` |
| 8. 데모 영상 | `python scripts/p5_demo_overlay.py` | `demo/demo_all.mp4` |
| 9. 보고서 그림 | `python scripts/p6_report_figures.py` | `results/fig_*.png` |
| 참고. 교차검증 영상별 예측 | `python scripts/p3_cv_predictions.py` | `results/cv_predictions_T3.csv` |
| 참고. 카메라 움직임 확인 | `python scripts/check_camera.py` | `results/camera_check.json` |

- 1단계와 8단계는 원본 영상(`data/raw_videos`, `data/test_videos`)이 있어야 합니다.
- 테스트 영상은 `data/test_videos/High`, `Middle`, `Low` 에 `캐릭터_기술이름.mp4` 로 넣습니다. 캐릭터가 학습 영상에 있으면 known(아는 캐릭터의 새 기술), 없으면 unknown(처음 보는 캐릭터)으로 따로 채점합니다.
- 교수님 제공 베이스라인 코드(`p2_create_dataset.py`, `p3_train_mlp.py`)는 그대로 두었고, 같은 방식의 베이스라인 결과는 2단계의 E0 입니다.

## 3. 최종 모델 (T3)
```
입력 (B, 15, 12, 2)  마네킹이 맞고 반응하기 시작한 순간을 가운데 둔 0.5초(15프레임) × 관절 12개 × 마네킹 기준 (x, y)
 → (B, 15, 24)  프레임마다 펴기
 → (B, 15)      프레임마다 같은 Linear(24→1): 장면별 높이 점수
 → (B, 1)       시간 가중치 15개(softmax)로 합치기
 → (B, 3)       커트라인 2개 + 시그모이드: [상단, 중단, 하단] 확률
```
- 마네킹 기준 좌표: 공격 전 서 있는 마네킹의 발 = 0, 머리 = 1 (높이), 마네킹 몸의 앞선 = 0 (깊이)
- 학습할 숫자 42개 (Linear 25 + 시간 가중치 15 + 커트라인 2). 손실: 정답 확률의 -log. Adam, 학습률 0.05, weight decay 0.001, 300에폭(전체 한 번에), 입력 표준화
- 관절 추출: YOLO11x-pose (Ultralytics), 입력 크기 960, 30fps 로 맞춤, 위쪽 22%(HUD) 자름

## 4. 결과 요약 (영상 단위 정확도, 찍기 33%)
교차검증: 5겹(클래스 비율 유지) × 시드 3개 평균 / 캐릭터 하나씩 빼기 × 시드 3개 평균.
골격 비교를 공정하게 하려고 MediaPipe 품질 기준을 통과한 같은 영상 83개로 쟀습니다.

| 실험 | 바꾼 것 | 5겹 | 캐릭터 빼기 | 상/중/하 (5겹) |
|---|---|---|---|---|
| E0 베이스라인 | MediaPipe 3D 30프레임, MLP 128-64 | 36.9% | 37.8% | |
| E1 | 공격 순간 0.5초만 | 41.4% | 45.8% | |
| E3c | 공격자 몸 기준 특징 7개 | 39.0% | 37.3% | |
| F1 | 마네킹 기준 높이 특징 18개 | 47.4% | 44.6% | |
| F2 | 마네킹 기준 0.5초 (B, 360), MLP | 49.8% | 54.2% | |
| G1 | 닿는 순간 규칙 개선 (높이 하나 커트라인, 확인용) | 62.2% | 60.2% | 63/48/77% |
| G2 | [닿은 높이, 발 여부] 순서형 로지스틱 | 59.8% | 56.6% | 82/39/58% |
| T1 | 시간축 입력 (B, 15, 12, 2) + 시간축 순서형 모델 | 54.2% | 58.2% | 63/48/52% |
| T2 | T1 + 골격을 YOLO 로 | 67.5% | 60.2% | 74/65/63% |
| **T3** | T2 + 닿는 순간 = 마네킹 반응 시작 | **69.5%** | **63.9%** | 71/70/67% |
| T4 (시도) | 공격 부위·순간을 모델이 동작에서 고름 (앞뒤 1초) | 64.3% | 63.1% | 68/49/77% |

- T3, YOLO 품질 기준을 통과한 90개 전체: 5겹 64.4%, 캐릭터 빼기 67.8%
- 테스트 영상: 학습에 없는 캐릭터 2명(Lili, Law)의 기술 30개 (상단 9 · 중단 11 · 하단 10), 최종 모델로 한 번만 평가
  - 정확도 **63.3%** (19/30), 상단 67% · 중단 45% · 하단 80%
  - Law_OneTwo 는 처음에 다른 기술 구간이 잘못 잘려 있어 올바른 원투 영상으로 교체한 뒤 같은 모델로 다시 예측함 (모델은 바꾸지 않음)
  - 영상별 예측: `results/test_predictions.csv`, 혼동 행렬: `results/confusion_matrix.png`
