# Tekken 8 Hit-Level Classification

철권 8 공격 기술 영상에서 공격 캐릭터의 3D 관절 좌표(MediaPipe)를 뽑아, 기술의 **판정 높이(상단 High / 중단 Middle / 하단 Low)** 를 분류하는 프로젝트입니다.

> 작업 중인 버전입니다. 테스트 영상 평가, 학습된 모델, 데모는 아직 포함되어 있지 않습니다.

## 연구 질문
철권의 기술 모션은 판정 높이를 직관적으로 드러내도록 설계되어 있는가?
(예: 손 공격인데 하단, 발차기인데 상단인 기술)

## 클래스
| 클래스 | 기준 | 학습 영상 수 |
|---|---|---|
| High (상단) | 첫 번째 타격의 판정이 상단 | 15 |
| Middle (중단) | 첫 번째 타격의 판정이 중단 | 15 |
| Low (하단) | 첫 번째 타격의 판정이 하단 | 15 |

- 캐릭터 6명(Asuka, Bryan, Dragunov, Hwoarang, Lars, Reina)의 연습 모드 기술 시연 장면을 사용했습니다.
- 판정 높이는 프레임 데이터 사이트(TekkenDocs 등)에서 확인했습니다.
- 영상은 저장소에 올리지 않고, 뽑아낸 관절 좌표(`data/raw_keypoints`)만 올립니다.

## 환경
- Python 3.12.10
- 설치:
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
- 포즈 모델 파일(`models/pose_landmarker_heavy.task`)은 용량 때문에 저장소에 없습니다. 아래 명령으로 받습니다(PowerShell).
```
New-Item -ItemType Directory -Force -Path ".\models"
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task" -OutFile ".\models\pose_landmarker_heavy.task"
```

## 실행 순서
1. 관절 좌표 추출 (영상 → `data/raw_keypoints/<클래스>/*.npz`)
   영상을 `data/raw_videos/High`, `Middle`, `Low` 에 넣은 뒤:
```
python scripts/p1_create_raw_keypoints_tekken_v4.py
```
   저장소에는 추출 결과가 이미 들어 있으므로 이 단계는 건너뛰어도 됩니다.

2. 실험 (베이스라인과 개선안 비교, 결과는 `results/experiments.json`)
```
python scripts/p3_tekken_experiments.py
```

3. 베이스라인(제공 코드) 단독 실행
```
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
```

4. 테스트 영상 예측과 데모: 준비 중

## 전처리 (추출 단계)
| 문제 | 해결 |
|---|---|
| 한 명만 추적해서 상대(마네킹)로 넘어감 | 두 명 동시 인식 (PoseLandmarker, num_poses=2) |
| 점프·카메라 이동 때 공격 캐릭터와 마네킹이 뒤바뀜 | 위치 + 옷 색 히스토그램으로 구분 |
| 화면 밖으로 날아간 마네킹 일부를 사람으로 인식 | 관절 대부분이 화면 밖인 골격 제외 |
| 공격 순간에 공격 캐릭터를 못 찾음 | 직전 위치 주변을 잘라 확대해서 다시 찾기 |
| 화면 위쪽 HUD를 사람으로 인식 | 위쪽 22% 자르기 |

## 결과 요약 (중간)
영상(클립) 단위 정확도. 찍었을 때 33%.

| 실험 | 내용 | 5겹 교차검증 | 처음 보는 캐릭터 |
|---|---|---|---|
| E0 | 베이스라인 MLP (전체 구간) | 31% | 41% |
| E1 | 공격 순간 30프레임만 | 42% | 55% |
| E2 | E1 + 몸 크기 정규화 | 39% | 54% |
| E3a | E1 + 드롭아웃 | 42% | 51% |
| E3b | E1 + 입력 줄이기 | 36% | 41% |
| E3c | 공격 순간 특징 7개 | 51% | 51% |

- 5겹 교차검증: 클래스별로 고르게 나눈 5묶음을 돌아가며 평가, 3번 반복 평균
- 처음 보는 캐릭터: 캐릭터 한 명의 영상을 모두 빼고 학습한 뒤 그 캐릭터를 평가

## 폴더 구성
```
scripts/
  p1_create_raw_keypoints_tekken_v4.py   관절 좌표 추출 (최종)
  p3_tekken_experiments.py               실험 E0~E3c
  p2_create_dataset.py, p3_train_mlp.py, p4_predict.py   제공된 베이스라인 코드
  p1_test_two_person*.py                 두 명 인식 시험 버전
data/raw_keypoints/High, Middle, Low     추출된 관절 좌표 (.npz)
results/experiments.json                 실험 결과
```
