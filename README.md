# Project Title
Capstone RAG Chatbot (`rag-service`)

로컬 FAISS 인덱스를 로드하고 OpenAI를 통해 교육용 힌트 중심 응답을 반환하는 FastAPI 기반 Retrieval-Augmented Generation(RAG) 서비스입니다.

## Overview
이 저장소에는 `rag-service/` 아래 단일 실행 서비스가 포함되어 있습니다.
- API 서버: `rag-service/main.py`
- 로컬 FAISS 인덱스 파일: `rag-service/paper_rag_index/`
- 시작 스크립트: `rag-service/start.sh`, `rag-service/run.sh`, `rag-service/restart.txt`
- 데이터셋 생성/평가 스크립트: `rag-service/generation_dataset/`

API 제공 엔드포인트:
- `POST /rag`: RAG 검색 + OpenAI 생성, 직접 정답 요청 시 “힌트 전용” 가드레일 모드 적용
- `POST /chat`: `/rag` 별칭
- `GET /health`: 헬스 체크

## Features
- FastAPI REST API (`/rag`, `/chat`, `/health`) (`rag-service/main.py`)
- 로컬 디렉토리에서 FAISS 인덱스 로드 (`RAG_INDEX_DIR`, 기본값 `./paper_rag_index`)
- SentenceTransformer 기반 로컬 임베딩 (`RAG_EMBED_MODEL`, 기본값 `intfloat/e5-large-v2`)
- 직접 정답 요청 감지 및 힌트 중심 가드레일 동작
- 모든 origin/method/header 허용 CORS 설정
- 보조 스크립트 제공:
  - 자동 재시작 루프 (`run.sh`)
  - 단일 실행 시작 (`start.sh`)
  - 프로세스 재시작 명령 모음 (`restart.txt`)
  - 벤치마크/데이터 생성 (`generation_dataset/*.py`)

## Tech Stack
- Python
- FastAPI
- Uvicorn
- FAISS (`faiss-cpu`)
- OpenAI Python SDK
- LangChain community/core
- SentenceTransformers
- Pydantic
- python-dotenv
- Anthropic SDK (데이터셋 평가 스크립트)

주요 의존성 파일:
- `rag-service/requirements.txt`

참고:
- `requirements.txt`에는 아래만 명시되어 있습니다.
  - `fastapi==0.104.1`
  - `uvicorn==0.24.0`
  - `faiss-cpu==1.7.4`
  - `openai==0.28.1`
  - `python-multipart==0.0.6`
- 코드에서 실제 사용하는 추가 패키지(예: `python-dotenv`, `langchain_community`, `langchain_core`, `sentence_transformers`, `anthropic`, `tqdm`, `tenacity`, `numpy`, `pydantic`)는 해당 파일에 고정 버전으로 포함되어 있지 않습니다.

## Project Structure
```text
capstone_rag_chatbot/
├── rag-service/
│   ├── main.py
│   ├── requirements.txt
│   ├── start.sh
│   ├── run.sh
│   ├── restart.txt
│   ├── app.log
│   ├── generation_dataset/
│   │   ├── build_benchmark.py
│   │   ├── check_tasks.py
│   │   ├── create_eval_questions_hard.py
│   │   ├── final_dataset.jsonl
│   │   └── tasks.judged.nocot.jsonl
│   └── paper_rag_index/
│       ├── index.faiss
│       └── index.pkl
└── .git/
```

## Installation
1. 서비스 디렉토리로 이동:
```bash
cd rag-service
```

2. Python 가상환경 생성 및 활성화:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. 저장소에 명시된 의존성 설치:
```bash
pip install -r requirements.txt
```

4. 소스 코드 import 기준 추가 패키지 설치:
```bash
pip install python-dotenv langchain-community langchain-core sentence-transformers numpy pydantic tqdm tenacity anthropic
```

## Environment Variables
이 저장소에는 `.env` 또는 `.env.example` 파일이 없습니다. `run.sh`는 `rag-service/` 경로의 `.env` 파일을 기대합니다.

| Name | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | 예 (API/데이터 생성 스크립트) | 없음 | `main.py`, `generation_dataset/build_benchmark.py`, `generation_dataset/create_eval_questions_hard.py`에서 OpenAI 호출에 사용 |
| `RAG_INDEX_DIR` | 아니오 | `./paper_rag_index` | `main.py` 및 `generation_dataset/create_eval_questions_hard.py`에서 사용하는 FAISS 인덱스 디렉토리 경로 |
| `RAG_EMBED_MODEL` | 아니오 | `intfloat/e5-large-v2` | `main.py`에서 질의/문서 임베딩에 사용하는 SentenceTransformer 모델 |
| `EVAL_Q_MODEL` | 아니오 | `gpt-4o-mini` | `generation_dataset/create_eval_questions_hard.py`에서 사용하는 OpenAI 모델 |
| `ANTHROPIC_API_KEY` | 예 (평가 스크립트) | 없음 | `generation_dataset/check_tasks.py` 실행 시 필수 |
| `JUDGE_MODEL` | 아니오 | `claude-3-7-sonnet-latest` | `generation_dataset/check_tasks.py` 기본 모델 |

## Usage
실행 위치: `rag-service/`

옵션 A: 스크립트로 직접 시작
```bash
./start.sh
```

옵션 B: 직접 uvicorn 실행 (코드/스크립트 기준)
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

옵션 C: 자동 재시작 루프 실행 (`run.sh`)
```bash
./run.sh
```

옵션 D: 백그라운드 실행 (`restart.txt` 기준)
```bash
nohup ./run.sh &
```

데이터셋 유틸리티:
```bash
python generation_dataset/build_benchmark.py
python generation_dataset/create_eval_questions_hard.py --help
python generation_dataset/check_tasks.py --help
```

## API Reference (if exists)
로컬 기본 URL: `http://localhost:8000`

| Method | Path | Description | Auth |
|---|---|---|---|
| `GET` | `/health` | 서버 상태 확인 | 없음 |
| `POST` | `/rag` | 가드레일 + 컨텍스트 검색 기반 메인 RAG 엔드포인트 | HTTP 인증 없음 (서버 측 `OPENAI_API_KEY` 필요) |
| `POST` | `/chat` | `/rag` 로직을 재사용하는 별칭 엔드포인트 | HTTP 인증 없음 (서버 측 `OPENAI_API_KEY` 필요) |

요청 모델 (`/rag`, `/chat`, `main.py`의 `QueryRequest`):
- `query` (string, 필수)
- `k` (integer, 선택, 기본값 `3`)
- `problem_id` (string, 선택, 현재 엔드포인트 로직에서 미사용)

응답 모델 (`QueryResponse`):
- `answer` (string)
- `context` (string)
- `references` (string 배열)

## Examples
1. 헬스 체크
```bash
curl -X GET "http://localhost:8000/health"
```

2. RAG 질의
```bash
curl -X POST "http://localhost:8000/rag" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "이 문서 기준으로 deadlock 진단 순서를 힌트로 알려줘",
    "k": 3
  }'
```

3. Chat 별칭 질의
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "정답 말고 단계별 힌트를 줘",
    "k": 2,
    "problem_id": "sample-001"
  }'
```

## Testing
자동화 테스트 스위트는 존재하지 않습니다 (`tests/` 디렉토리 및 테스트 러너 설정 없음).

TBD:
- 단위/통합 테스트 명령 (테스트 파일 및 CI 설정 누락)

현재 가능한 스모크 테스트:
- `curl http://localhost:8000/health`
- 샘플 질의로 `/rag` 또는 `/chat`에 `curl` POST 요청


## Troubleshooting
- `OPENAI_API_KEY` 누락:
  - 증상: 런타임 OpenAI 호출 실패
  - 해결: 셸 환경 변수 또는 `run.sh`/`load_dotenv`가 참조하는 `.env`에 `OPENAI_API_KEY` 설정

- `generation_dataset/check_tasks.py` 실행 시 `ANTHROPIC_API_KEY not set`:
  - 증상: 스크립트 즉시 종료
  - 해결: 실행 전 `ANTHROPIC_API_KEY` export

- `인덱스 디렉토리 없음` 또는 FAISS 로드 오류:
  - 증상: `/rag` 호출 시 HTTP 500
  - 해결: `RAG_INDEX_DIR`와 필수 파일 존재 여부 확인
    - `paper_rag_index/index.faiss`
    - `paper_rag_index/index.pkl`

- Import/module 오류 (예: `ModuleNotFoundError`):
  - 증상: `requirements.txt` 미포함 패키지로 서버 시작 실패
  - 해결: `python-dotenv`, `langchain-community`, `langchain-core`, `sentence-transformers`, `numpy`, `tqdm`, `tenacity`, `anthropic`, `pydantic` 등 누락 패키지 설치

- `run.sh`에서 API 프로세스가 반복 재시작:
  - 증상: `app.log`에 재시작 로그가 반복 기록
  - 해결: `app.log`의 최초 traceback 확인 후 환경 변수/의존성 점검
