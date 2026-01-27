경청 (Listening) – CNN 기반 음성 분류 서비스
<div align="center"> </div>

경청은 음성 데이터를 입력으로 받아 CNN 모델을 통해 분류 결과를 제공하는 FastAPI 기반 AI 서비스입니다.
업로드된 음성 파일을 Mel-spectrogram 이미지로 변환한 뒤, PyTorch 기반 CNN 분류 모델을 통해 추론을 수행합니다.

Preview
<img width="4959" height="7016" alt="preview" src="https://github.com/user-attachments/assets/38d82a6f-c280-4f17-a67e-775384586fa2" />
Members
<table width="50%" align="center"> <tr> <td align="center">FE</td> <td align="center">BE</td> <td align="center">Whisper</td> <td align="center">STT</td> </tr> <tr> <td align="center"> <img src="https://github.com/user-attachments/assets/b95eea07-c69a-4bbf-9a8f-eccda41c410e" style="width:220px; object-fit:cover;" /> </td> <td align="center"> <img src="https://github.com/user-attachments/assets/b72c8c11-6cd0-4569-aa9c-9caced8f6892" style="width:220px; object-fit:cover;" /> </td> <td align="center"> <img src="https://github.com/user-attachments/assets/b02c39a0-532e-4f40-8943-9f3f197a8ce5" style="width:220px; object-fit:cover;" /> </td> <td align="center"> <img src="https://github.com/user-attachments/assets/74c2f1a2-0cd1-4ed1-8dd1-1a5b44a7e43b" style="width:220px; object-fit:cover;" /> </td> </tr> <tr> <td align="center"> <a href="https://github.com/nyun-nye">윤예진</a> </td> <td align="center"> <a href="https://github.com/Lee-Han-Jun">이한준</a> </td> <td align="center"> <a href="https://github.com/hoya04">신정호</a> </td> <td align="center"> <a href="https://github.com/fhhdjsjs">최준희</a> </td> </tr> </table>
Tech Stack
Core Framework

FastAPI 0.118.2

Python 3.10+

Uvicorn 0.37.0

python-multipart 0.0.20

python-dotenv 1.1.0

AI & Deep Learning

PyTorch 2.8.0

TorchVision 0.21.0

TorchAudio 2.8.0

scikit-learn 1.7.2

Data Processing

NumPy 2.3.3

Pillow 12.0.0

Librosa 0.11.0

SoundFile 0.13.1

Getting Started
Prerequisites

Python 3.10+

FFmpeg

Installation
git clone https://github.com/YOUR_REPO/listening.git
cd listening

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

Run
python app.py


또는

uvicorn app:app --host 0.0.0.0 --port 8001 --reload


접속 주소:

API: http://localhost:8001

Health Check: http://localhost:8001/health

API Docs: http://localhost:8001/docs

Project Structure
.
├── app.py                     # FastAPI 메인 애플리케이션
├── train.py                   # CNN 모델 학습 실행
├── requirements.txt           # Python 의존성
├── services/
│   ├── __init__.py
│   └── cnn_service.py         # CNN 분류 추론 서비스
└── src/
    ├── __init__.py
    ├── config.py              # 설정 관리
    ├── data.py                # 데이터 로딩 및 전처리
    ├── exceptions.py          # 커스텀 예외 정의
    ├── model.py               # CNN 모델 정의
    ├── paht.py                # 프로젝트 경로 관리
    ├── training.py            # CNN 학습 및 검증 로직
    └── utils.py               # 공통 유틸 함수

Key Features
1. 음성 파일 업로드 기반 CNN 분류 API

FastAPI 기반 REST API 제공

multipart/form-data 방식 음성 파일 업로드 지원

전처리부터 CNN 추론까지 단일 요청에서 처리

Swagger UI를 통한 API 테스트 가능

2. FFmpeg 기반 오디오 포맷 처리

업로드된 m4a 파일을 wav 포맷으로 변환

FFmpeg 미설치 시 명확한 예외 처리

서버 환경 의존성 문제를 빠르게 식별 가능

3. Mel-Spectrogram 전처리 파이프라인

Librosa를 사용한 Mel-spectrogram 생성

dB 스케일 정규화 후 이미지 형태로 변환

CNN 입력에 적합한 2D 데이터 구성

4. PyTorch CNN 분류 모델

SimpleCNN 구조 기반 분류 모델 사용

학습된 체크포인트 로드 후 추론 전용 실행

CPU 및 CUDA 환경 자동 감지

모델 로딩 및 추론 오류에 대한 예외 처리

5. 학습과 추론 코드 분리

train.py에서 학습 전용 실행

src/training.py에서 학습 및 검증 루프 관리

services/cnn_service.py에서 추론 전용 처리

학습 코드와 API 코드의 명확한 분리

6. 설정 중심 구조

src/config.py에서 모델 및 학습 설정 관리

코드 수정 없이 설정 값 변경 가능

실험 재현성 확보에 유리한 구조

7. 커스텀 예외 처리

모델 미로딩, FFmpeg 오류, 추론 실패 등 상황별 예외 정의

FastAPI 레벨에서 일관된 JSON 에러 응답 제공

API Usage
분류 요청 예시
curl -X POST "http://localhost:8001/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "audio=@sample.m4a"

응답 예시
{
  "success": true,
  "prediction": "class_name"
}

Model Training
python train.py


src/data.py에서 데이터 로딩 및 전처리

src/training.py에서 학습 및 검증 수행

학습된 모델 체크포인트를 추론에 사용

License

이 프로젝트는 한성대학교 산학협력 프로젝트로 진행되었습니다.
