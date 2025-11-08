# 보행 기반 질병 예측 시스템

MediaPipe와 Bi-LSTM을 활용한 보행 영상 분석을 통해 정상, 파킨슨병, 관절염을 분류하는 딥러닝 시스템

## 시스템 개요

- 입력: 보행 영상 (10초, 전신 촬영)
- 출력: 질병 분류 확률 (정상 / 파킨슨 / 관절염)
- 주요 기술: MediaPipe Pose, PyTorch Bi-LSTM

## 설치 및 환경 설정

### 필수 라이브러리 (버전은 개인 pc환경에 따라 변경)

```bash
pip install opencv-python==4.8.1.78
pip install mediapipe==0.10.9
pip install torch==2.1.0
pip install torchvision==0.16.0
pip install pandas==2.1.3
pip install numpy==1.24.3
pip install scikit-learn==1.3.2
pip install tqdm==4.66.1
```

또는 한 번에 설치:

```bash
pip install opencv-python==4.8.1.78 mediapipe==0.10.9 torch==2.1.0 torchvision==0.16.0 pandas==2.1.3 numpy==1.24.3 scikit-learn==1.3.2 tqdm==4.66.1
```

### GPU 사용 (선택사항)

CUDA 지원 PyTorch 설치 시 GPU 가속 가능

```bash
pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

## 데이터셋

출처: [Mendeley Data - Gait Dataset](https://data.mendeley.com/datasets/44pfnysy89/1)

구조:
```
dataset/
└── videos/
    ├── NM/   (정상)
    ├── PD/   (파킨슨병)
    └── KOA/  (관절염)
```

## 사용 방법

### 1. 데이터 전처리

데이터셋의 모든 영상에서 키포인트를 추출하고 특징 벡터로 변환

```bash
python data.py
```

- 소요 시간: 약 1-2시간 (200개 영상 기준)
- 출력: preprocessed_data/ 폴더에 키포인트 및 특징 저장

### 2. 모델 학습

전처리된 데이터로 Bi-LSTM 모델 학습

```bash
python train.py
```

- 소요 시간: GPU 기준 30분~1시간
- 출력: best_gait_model.pth (학습된 모델)

### 3. 영상 녹화

새로운 보행 영상 녹화

```bash
python record.py
```

- 웹캠 앞 2-3m 거리에서 전신이 보이도록 촬영
- 10초간 자연스럽게 걷기

### 4. 질병 예측

녹화된 영상으로 질병 예측

```bash
python predict.py recorded_videos/gait_20250108_143000.mp4
```

## 시스템 구조

```
원본 영상 (.mp4)
    ↓
[MediaPipe Pose] 스켈레톤 키포인트 추출 (33개 관절)
    ↓
[전처리] 주요 관절 선택 (13개) + 정규화 + 특징 추출
    ↓
[Bi-LSTM 모델] 시계열 패턴 학습
    ↓
질병 분류 (정상 / 파킨슨 / 관절염)
```

## 전처리 과정

### 1. 키포인트 추출

MediaPipe Pose로 각 프레임에서 33개 관절 좌표 (x, y, z) 추출

### 2. 주요 관절 선택

보행 분석에 필요한 13개 관절만 선택:
- 상체: 코, 어깨, 팔꿈치, 손목
- 하체: 골반, 무릎, 발목

### 3. 정규화

- 골반 중심을 원점으로 이동
- 어깨 너비로 스케일 조정
- 사람마다 다른 키/체형 보정

### 4. 특징 추출

- 관절 좌표 (13개 × 3차원 = 39차원)
- 관절 이동 속도 (13차원)
- 최종 특징 벡터: 52차원

## 모델 구조

Bi-LSTM (Bidirectional Long Short-Term Memory)

```
입력: (시퀀스 길이 300, 특징 52차원)
    ↓
Bi-LSTM (128 hidden units, 2 layers)
    ↓
Fully Connected (64 units)
    ↓
Output (3 classes)
```

- 양방향 LSTM으로 앞뒤 문맥 모두 고려
- Dropout (0.3)으로 과적합 방지
- 총 파라미터: 약 60만 개

## 주의사항

### 데이터 수집 시

1. 카메라 거리: 2-3m 떨어져서 전신이 화면에 다 나오도록
2. 촬영 각도: 정면 또는 측면에서 촬영
3. 조명: 충분히 밝은 환경
4. 배경: 복잡하지 않은 배경 권장

### 모델 정확도

- 현재 모델은 소규모 데이터셋(~200개)으로 학습된 baseline
- 실용적 사용을 위해서는:
  - 더 많은 데이터 필요 (클래스당 수백~수천 개)
  - 학습 데이터와 유사한 환경에서 촬영 필요
  - 클래스 불균형 문제 해결 필요

### 제한사항

- 실시간 처리 불가 (녹화 후 분석 방식)
- MediaPipe 감지율에 의존 (빠른 움직임/복잡한 포즈 시 감지 실패 가능)
- 의료 진단 목적 불가 (연구/교육용)

## 파일 구조

```
project/
├── data.py              # 데이터셋 전처리
├── train.py             # 모델 학습
├── predict.py           # 질병 예측
├── record.py            # 영상 녹화
├── dataset/             # 원본 데이터셋
│   └── videos/
├── preprocessed_data/   # 전처리 결과
│   ├── keypoints/
│   ├── features/
│   └── processed_list.csv
├── recorded_videos/     # 녹화된 영상
└── best_gait_model.pth  # 학습된 모델
```

## 문제 해결

### MediaPipe 감지율이 낮을 때

- 조명 개선
- 카메라와 거리 조절
- 배경 단순화
- 천천히 걷기

### 전처리 중단 시

data.py는 이어서 처리 지원. 중단 후 다시 실행하면 이미 처리된 영상은 자동 스킵

### GPU 메모리 부족 시

train.py의 batch_size를 8 → 4로 줄이기

## 라이센스

교육 및 연구 목적으로만 사용 가능

## 참고

- MediaPipe: https://google.github.io/mediapipe/
- PyTorch: https://pytorch.org/
- 데이터셋: https://data.mendeley.com/datasets/44pfnysy89/1
