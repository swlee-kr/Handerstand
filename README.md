# Handerstand — AI 양방향 수어 번역기

웹캠으로 입력된 수어를 텍스트로 인식하고, 입력한 한국어 단어를 수어 영상으로 보여주는 캡스톤 프로젝트입니다. 프론트엔드, 추론 API, 특징 추출·KNN 학습 코드를 하나의 저장소에 정리했습니다.

## 실행 화면

| 수어 → 텍스트 | 텍스트 → 수어 |
|---|---|
| ![웹캠에 비친 수어를 "나"로 인식한 화면](docs/sign-to-text.png) | ![입력한 단어를 수어 영상으로 보여주는 화면](docs/text-to-sign.png) |

## 핵심 기능

- **수어 → 텍스트**: 브라우저 카메라 프레임을 FastAPI로 전송하고 MediaPipe 손 랜드마크를 분석합니다.
- **45차원 특징 벡터**: 왼손 15개, 오른손 15개, 양손 관계 15개의 각도 특징을 생성합니다.
- **KNN 분류**: 학습 데이터와의 유클리드 거리를 이용해 수어를 분류하고 거리 기반 신뢰도를 반환합니다.
- **텍스트 → 수어**: `labels.txt`의 단어-영상 매핑을 읽어 해당 수어 영상을 재생합니다.
- **실시간 조절**: 인식 신뢰도 임계값과 중복 처리 방식을 화면에서 변경할 수 있습니다.

## 동작 구조

```mermaid
flowchart LR
    A[웹캠] --> B[React / Vite]
    B -->|Base64 프레임| C[FastAPI]
    C --> D[MediaPipe Hands]
    D --> E[45차원 각도 특징]
    E --> F[KNN 분류]
    F -->|텍스트 + 신뢰도| B

    G[한국어 단어] --> H[labels.txt 매핑]
    H --> I[NIA 수어 영상]
```

## 기술 스택

| 영역 | 기술 |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS |
| Backend | Python 3.11, FastAPI, Uvicorn |
| Vision | MediaPipe Hands, OpenCV |
| ML | NumPy, Pandas, scikit-learn KNN |

## 저장소 구조

```text
Handerstand/
├── frontend/           # 웹 UI와 카메라 입력, 수어 영상 재생
│   ├── src/
│   └── public/
│       ├── labels.txt
│       └── F_only/     # 라이선스를 확보한 원본 영상 배치 위치
├── backend/            # FastAPI 실시간 추론 서버
│   ├── backend.py
│   └── knn_angles_dataset_45_final.csv
└── model/              # 데이터 수집, 학습, 실시간 검증 코드와 모델 산출물
```

## 실행 방법

### 1. 백엔드

Python 3.11 환경을 권장합니다.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend:app --reload --host 0.0.0.0 --port 8000
```

정상 기동 여부는 `http://127.0.0.1:8000/health`에서 확인할 수 있습니다.

### 2. 프론트엔드

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

브라우저에서 안내되는 로컬 주소로 접속한 뒤 카메라 권한을 허용합니다. 프론트엔드와 API 주소가 다르면 `.env`의 `VITE_API_URL`을 수정합니다.

### 3. 텍스트 → 수어 영상 준비

원본 NIA/AI Hub 수어 영상은 약 2.1GB이며 재배포 조건 확인이 필요하므로 GitHub에 포함하지 않았습니다. 합법적으로 확보한 `.mp4` 파일을 `frontend/public/F_only/`에 배치해야 이 기능이 동작합니다. 자세한 규칙은 [영상 데이터 안내](frontend/public/F_only/README.md)를 참고하세요.

## 모델 학습과 검증

`model/`에는 한 손·두 손 데이터를 수집하고 KNN 모델을 학습하는 코드가 있습니다.

```bash
cd model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python realtime_predict.py
```

학습 결과로 생성한 혼동행렬도 저장소에 포함했습니다.

| 한 손 수어 | 두 손 수어 |
|---|---|
| ![한 손 혼동행렬](model/confusion_matrix_onehand.png) | ![두 손 혼동행렬](model/confusion_matrix_twohand.png) |

## 구현 시 해결한 문제

- 카메라 화면은 사용자에게 자연스러운 거울 모드로 표시하되, 추론 서버에는 좌우가 뒤집히지 않은 원본 프레임을 전송했습니다.
- 한 손만 검출된 경우에도 고정 길이 특징 벡터를 만들 수 있도록 누락된 손 좌표를 0으로 보정했습니다.
- 단순 분류 결과만 반환하지 않고 최근접 데이터와의 거리를 신뢰도로 변환해 낮은 확률의 오인식을 화면에서 걸러낼 수 있게 했습니다.
- 로컬 컴퓨터에 고정된 CSV 절대경로를 제거하고 실행 파일 기준 상대경로로 변경해 이식성을 높였습니다.

## 데이터 및 한계

- 수어 영상은 NIA/AI Hub 자료를 기반으로 준비했으며, 원본 파일의 이용·재배포는 해당 데이터 제공처의 약관을 따라야 합니다.
- 현재 인식 모델은 제한된 학습 샘플과 정적인 손 각도 특징을 사용하므로 연속 수어 문장, 얼굴 표정, 상체 움직임까지 해석하는 모델은 아닙니다.
- 실제 정확도는 카메라 각도, 조명, 손 가림, 사용자별 동작 차이에 영향을 받습니다.

## 향후 개선

- 동작의 시간 흐름을 반영하는 시계열 모델 적용
- 학습·검증 데이터 확대와 정량 평가 자동화
- 문장 단위 토큰화 및 여러 수어 영상의 연속 재생
- CORS 허용 도메인과 배포 환경 설정 분리
