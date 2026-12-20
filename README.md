# 🍀 four-leaf-AI

Four-Leaf의 AI 서비스 저장소입니다. 경북대학교 컴퓨터학부 공지사항과 강의계획서를 검색해서 학생 질문에 답하는 **AI 튜터**와, 학생 질문 기록을 분석해 주는 교수자용 **AI 어드바이저** API를 제공합니다.

- **AI 튜터** (`POST /api/v1/tutor/chat`): 질문에서 학기·학번·졸업 시기를 해석하고, 벡터 검색(BGE-M3)과 키워드 검색(BM25)을 합쳐 기준 학기 공지를 찾습니다. 답변은 Modal에서 vLLM으로 서빙하는 Llama 3.1 8B + RAFT LoRA가 만듭니다. 학기나 분반이 애매하면 선택지(`options`)와 함께 되묻습니다. `POST /api/v1/tutor/chat/stream`은 같은 답변을 생성되는 대로 NDJSON(`delta`/`done`/`error`)으로 보냅니다. `GET /api/v1/tutor/warmup`은 Modal GPU 서버를 깨우고 준비됐는지(`ready`)를 알려줍니다. 채팅 화면이 열릴 때 불러 첫 질문의 대기 시간을 줄입니다.
- **AI 어드바이저** (`POST /api/v1/advisor/ask`): 최근 4개월 학생 질문(PostgreSQL `chat_logs`)을 Claude가 묶고 분석해서 교수자 질문에 답합니다. 많이 나온 질문, 어려워하는 부분, 리포트, 퀴즈·시험문제를 만들 수 있습니다.

```text
학생 질문 ─▶ 학기 해석 ─▶ 벡터 + BM25 검색(RRF) ─▶ 학기 필터 ─▶ vLLM(Llama 3.1 8B + LoRA, Modal) ─▶ 답변 + 출처
                                                                                   │
                                                                          chat_logs(PostgreSQL)
                                                                                   ▼
교수자 질문 ────────────────────────────────────────────────────────────▶ Claude 분석 ─▶ 답변
```

## 목차
1. [로컬에서 실행하기](#1-로컬에서-실행하기)
2. [폴더 구조](#2-폴더-구조)
3. [검색 데이터 만들기](#3-검색-데이터-만들기)
4. [학습·평가·배포](#4-학습평가배포)
5. [테스트](#5-테스트)
6. [문제 해결](#6-문제-해결)

## 1. 로컬에서 실행하기

### 1-1. 준비물

| 항목 | 설명 |
| --- | --- |
| Python 3.12 | 서버 컨테이너(`Dockerfile`)와 같은 버전 |
| Docker | 로컬 PostgreSQL용. 서버는 시작할 때 DB에 연결하므로 **DB 없이는 뜨지 않습니다.** |
| 벡터DB | `knowledge/vectorstores/` 아래 공지·강의계획서 ChromaDB. Git에 없으니 S3나 팀원에게 받습니다(1-3). |
| LLM 서버 | Modal에 배포된 vLLM 주소 또는 GPU가 있는 로컬 vLLM |
| `ANTHROPIC_API_KEY` | 어드바이저를 쓸 때만 필요합니다. 튜터는 없어도 동작합니다. |

### 1-2. 설치

```bash
cd four-leaf-AI
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 서버 실행만 할 때 (Dockerfile과 같은 구성)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-runtime.txt

# 테스트·평가·학습 스크립트까지 쓸 때
pip install -r requirements.txt
```

### 1-3. 벡터DB 받기

배포 서버가 쓰는 색인은 S3에 있습니다. 경로는 infra 저장소 secret `AI_RAG_S3_URI`와 같으니 팀에 물어보세요.

```bash
aws s3 sync <AI_RAG_S3_URI> knowledge/vectorstores
# 결과: knowledge/vectorstores/knu_notice_bge_m3/, knowledge/vectorstores/knu_syllabi_bge_m3/
```

AWS 권한이 없으면 팀원에게 두 폴더를 통째로 받아도 됩니다. `chroma.sqlite3`만이 아니라 하위 폴더까지 모두 필요합니다. 직접 만들려면 [3장](#3-검색-데이터-만들기)을 따르세요.

임베딩 모델(BGE-M3, 약 2.3GB)은 서버를 처음 시작할 때 `.cache/embedding_models/`로 자동으로 내려받습니다.

### 1-4. PostgreSQL 실행

```bash
docker run -d --name fourleaf-db -p 5432:5432 \
  -e POSTGRES_DB=fourleaf_dev -e POSTGRES_USER=fourleaf -e POSTGRES_PASSWORD=devpassword \
  postgres:16-alpine
```

`chat_logs` 테이블은 서버가 시작할 때 만듭니다.

### 1-5. 환경 변수

```bash
cp .env.example .env
```

`.env`에서 최소한 아래를 채웁니다.

| 변수 | 값 |
| --- | --- |
| `VLLM_BASE_URL` | Modal 주소(`modal deploy modal_app.py` 출력의 URL, `/v1` 제외) 또는 `http://localhost:8001` |
| `VLLM_DEFAULT_MODEL` | `student-lora`(RAFT LoRA + RAG) 또는 빈 값(기본 모델 + RAG) |
| `VLLM_PROXY_KEY`, `VLLM_PROXY_SECRET` | Modal 프록시 인증을 켠 경우에만 |
| `ANTHROPIC_API_KEY` | 어드바이저용 |
| `DB_*` | 1-4에서 띄운 DB와 같게 (기본값 그대로면 수정 불필요) |

GPU가 있는 리눅스 머신이면 Modal 대신 `four-leaf-infra`에서 `docker compose -f docker-compose.dev.yml --profile gpu up -d vllm`으로 vLLM을 띄우고 `VLLM_BASE_URL=http://localhost:8001`을 씁니다.

### 1-6. 서버 실행과 확인

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- API 문서: <http://127.0.0.1:8000/docs>
- 상태 확인: <http://127.0.0.1:8000/health>

```bash
# AI 튜터
curl -X POST http://127.0.0.1:8000/api/v1/tutor/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "2023학번 심컴 졸업학점 몇 학점이야?"}'

# AI 어드바이저
curl -X POST http://127.0.0.1:8000/api/v1/advisor/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "컴퓨터구조 관련 학생들 질문은 뭐가 많았어?"}'
```

튜터 응답은 `answer`, `sources`(`content`·`source`·`category` 객체 배열), `session_id`, `options`(되물을 때의 선택지)입니다. 이어서 질문할 때는 받은 `session_id`를 같이 보냅니다.

Modal은 요청이 없으면 GPU를 내려 두기 때문에, 한동안 쓰지 않았다면 첫 질문이 꽤 오래 걸릴 수 있습니다.

어드바이저를 시연하려면 예시 학생 질문을 넣어 둘 수 있습니다.

```bash
python scripts/seed_chat_logs.py          # 시연용 질문 추가 (model_name='seed')
python scripts/seed_chat_logs.py --clear  # 시연용 질문만 삭제
```

### 1-7. 프런트엔드·백엔드까지 한 번에 실행

`four-leaf-AI`, `four-leaf-backend`, `four-leaf-frontend`, `four-leaf-infra`를 같은 폴더에 클론한 뒤 infra에서 실행합니다.

```bash
cd four-leaf-infra
cp .env.dev.example .env.dev      # DB 비밀번호, ANTHROPIC_API_KEY, VLLM_BASE_URL 등 입력
docker compose -f docker-compose.dev.yml up -d --build
```

<http://localhost>로 접속합니다. Nginx가 `/`는 프런트엔드, `/api/`는 백엔드, `/ai/`는 이 서버로 보냅니다. AI 컨테이너는 이 폴더를 그대로 마운트하므로, 1-3의 벡터DB가 이 폴더에 있어야 합니다.

## 2. 폴더 구조

```text
four-leaf-AI/
├── app/                          # FastAPI 서버
│   ├── main.py
│   ├── api/v1/chat.py            # AI 튜터 (되묻기·멀티턴 포함)
│   ├── api/v1/advisor.py         # AI 어드바이저 (Claude)
│   ├── chains/rag_chain.py       # 검색(벡터+BM25, 학기 필터) + vLLM 답변
│   ├── chains/semester.py        # 질문·공지 제목의 학기·학번·졸업 시기 해석
│   ├── chains/lexical.py         # BM25 색인
│   ├── storage/chat_logs.py      # 학생 질문 기록(PostgreSQL)
│   └── core/config.py            # 환경 변수
├── knowledge/                    # 검색 데이터
│   ├── crawlers/                 # 공지·강의계획서·에브리타임 수집
│   ├── preprocessing/            # 전처리·청킹
│   ├── ocr_overrides/            # OCR이 깨진 공지를 사람이 옮겨 적은 텍스트
│   ├── embeddings/               # BGE-M3 임베딩·ChromaDB 색인
│   └── vectorstores/             # ChromaDB (Git 제외)
├── train/                        # RAFT 학습 데이터 생성과 LoRA 학습
├── eval/                         # 답변 생성·평가 스크립트와 결과
├── scripts/                      # 합성 QA 생성, 시연 데이터 등
├── data/                         # 학습용 QA 데이터
├── modal_app.py                  # Modal vLLM 서빙
├── run.sh, run_embed.sh          # GPU 서버(SLURM) 학습·임베딩 작업
└── tests/
```

## 3. 검색 데이터 만들기

배포된 색인을 받아 쓰면(1-3) 이 단계는 필요 없습니다. 공지를 새로 반영할 때만 실행합니다. 크롤링·OCR에는 `requests`, `beautifulsoup4`, `pytesseract`, `pypdf`, `pymupdf`, `olefile`, `selenium`과 Tesseract(한국어·영어 데이터)가 필요합니다.

### 3-1. 통합 파이프라인 (`run_pipeline.py`)

공지사항·강의계획서를 `crawl → preprocess → chunk → check → embed` 순서로 한 번에 처리합니다. 에브리타임은 포함하지 않습니다.

- 모든 결과는 `knowledge/pipeline_runs/<실행ID>/`(작업 폴더)와 `knowledge/vectorstores/.staging/`(임시 DB)에만 씁니다. **운영 원본·처리 결과·VectorDB는 `--promote`를 붙였을 때만** 바뀝니다.
- 각 단계 뒤에 결과를 검증합니다(JSONL 손상, 빈 결과, 중복 ID, 필수 메타데이터, 기존 데이터 누락). 하나라도 실패하면 바로 멈추고 다시 실행할 명령을 알려 줍니다.
- 강의계획서는 학기별로 누적합니다. 운영 VectorDB에서 검색되던 공지·강좌·학기 데이터가 새 입력에 없으면(원본 없이 색인된 데이터 포함) 색인하지 않고 멈춥니다.
- 입력 청크와 임베딩 설정이 운영 DB와 같으면 재색인을 건너뜁니다.
- `--promote`는 운영 DB를 `knowledge/backups/<실행ID>/`로 옮기고 검증된 임시 DB로 바꿉니다. 원본·처리 결과도 백업 후 교체하며, 중간에 실패하거나 중단하면 모두 롤백합니다. **AI 서버를 먼저 끄세요**(Windows는 열린 DB 폴더를 옮길 수 없습니다).
- 아직 실제 사이트·모델로 검증하지 않아 `run_pipeline.py`의 `REAL_EXECUTION_ENABLED = False`로 실제 실행을 막아 두었습니다. 지금은 `--dry-run`(계획만 출력, 파일·네트워크·모델 사용 없음)만 동작합니다.

```powershell
# Windows PowerShell (프로젝트 루트)
.\.venv312\Scripts\python.exe run_pipeline.py --year 2026 --semester 2학기 --dry-run   # 계획 확인
.\.venv312\Scripts\python.exe run_pipeline.py --year 2026 --semester 2학기              # 첫 실행: 임시 DB까지
.\.venv312\Scripts\python.exe run_pipeline.py --resume 20261221-153000 --promote        # 결과 확인 후 운영 반영
```

```bash
# Linux / macOS
python run_pipeline.py --year 2026 --semester 2학기 --dry-run
python run_pipeline.py --year 2026 --semester 2학기
python run_pipeline.py --resume 20261221-153000 --promote
```

| 상황 | 명령 |
| --- | --- |
| 첫 실행(운영 원본이 없으면 새로 수집) | `python run_pipeline.py --year 2026 --semester 2학기 --min-date 2022-01-01` |
| 정기 갱신(신규·수정 공지 + 이번 학기 강의계획서) | `python run_pipeline.py --year 2026 --semester 2학기` 확인 후 `--resume <실행ID> --promote` |
| 한 번에 반영까지 | `python run_pipeline.py --year 2026 --semester 2학기 --promote` |
| 공지만 / 강의계획서만 | `--corpus notices` / `--corpus syllabi --year 2026 --semester 1학기` |
| 크롤링 없이 운영 원본으로 다시 처리 | `python run_pipeline.py --skip-crawl` |
| 색인 전 검사까지만 | `--check-only` |
| 임베딩 장치 지정(기본 자동: CUDA면 배치 64, 아니면 CPU 배치 8) | `--device cuda` 또는 `--device cpu`, 모델이 캐시에 있으면 `--offline` |
| 실패·중단 후 이어서 실행(운영 반영 없음) | 실패 메시지의 명령, 예: `python run_pipeline.py --resume <실행ID> --from-stage embed` |
| 이어서 실행하고 운영 반영까지 | `python run_pipeline.py --resume <실행ID> --from-stage embed --promote` |

- `--resume`은 같은 실행의 옵션을 그대로 쓰고, `state.json`에 기록된 입력·출력 해시가 그대로인 완료 작업만 재사용합니다. `--from-stage`를 주면 그 단계부터 다시 실행합니다.
- **`--promote`만은 물려받지 않습니다.** 처음에 `--promote`로 실행했더라도 `--resume <실행ID>`만 입력하면 임시 DB까지만 만들고 운영 데이터는 바꾸지 않습니다. 운영에 반영하려면 매번 `--resume <실행ID> --promote`처럼 직접 붙여야 합니다. 실패 시 안내하는 재실행 명령도 운영 데이터를 바꾸지 않는 명령이며, 반영용 명령은 별도 줄에 따로 보여 줍니다.
- 동시에 두 파이프라인을 돌리면 `knowledge/pipeline_runs/.lock` 때문에 두 번째 실행이 멈춥니다. 비정상 종료로 잠금이 남았으면 실행 중인 것이 없는지 확인하고 그 파일을 지우세요.
- 반영 후 문제가 있으면 AI 서버를 끄고 `knowledge/backups/<실행ID>/`의 `vectorstores/`·`files/` 아래 경로를 원래 위치로 되돌립니다.
- 작업 폴더·임시 DB·백업은 자동으로 지우지 않습니다. 디스크가 부족하면 오래된 것부터 지우세요.

### 3-2. 단계별 개별 실행

```bash
# 공지사항: 수집 → 전처리 → 청킹 → 색인
python knowledge/crawlers/crawl_knu_notices.py --min-date 2022-01-01
python knowledge/preprocessing/preprocess_notices.py
python knowledge/preprocessing/chunk_notices.py
python knowledge/embeddings/embed_notices.py check
python knowledge/embeddings/embed_notices.py index

# 강의계획서
python knowledge/crawlers/crawl_knu_syllabi.py
python knowledge/preprocessing/preprocess_syllabi.py --overwrite
python knowledge/preprocessing/chunk_notices.py \
  --input knowledge/processed/syllabi/knu_syllabus_documents.jsonl \
  --output knowledge/processed/syllabi/knu_syllabus_chunks.jsonl
python knowledge/embeddings/embed_notices.py index --corpus syllabi

# 검색만 확인 (LLM 호출 없음)
python knowledge/embeddings/embed_notices.py search "수강정정 신청 방법은?"
```

- 크롤러의 `--full`은 기존 원본과 첨부파일을 **지우고** 다시 수집합니다. 필요할 때만 백업 후 쓰세요.
- `index`는 바뀐 청크만 새로 임베딩하고, 입력에서 사라진 청크는 비활성으로 남깁니다. 서버를 끈 상태에서 실행하세요.
- 이미지 공지의 OCR이 깨졌으면 `knowledge/ocr_overrides/<게시글번호>.md`에 텍스트를 옮겨 적고 전처리부터 다시 돌립니다.
- 색인을 바꾼 뒤 배포 서버에 반영하려면 `aws s3 sync knowledge/vectorstores/knu_notice_bge_m3 <AI_RAG_S3_URI>/knu_notice_bge_m3 --delete`로 올리고 Deploy AI를 다시 실행합니다.
- 에브리타임 강의평은 수집·임베딩 코드만 있고 튜터 검색에는 쓰지 않습니다. [사용법](knowledge/crawlers/everytime/README.md)

## 4. 학습·평가·배포

GPU 서버에서 실행합니다. 로컬 실행에는 필요 없습니다.

```bash
# 1) RAFT 학습 데이터: 질문마다 실제 검색 결과(정답 공지 + 방해 공지)를 넣어 data/rag_sft_{train,val}.jsonl 생성
python train/build_rag_sft.py --p-oracle 0.9 \
  --generated data/syllabus_qa.jsonl data/notice_qa_handwritten.jsonl data/out_of_scope_qa.jsonl

# 2) LoRA 학습 (SLURM이면 sbatch run.sh, 같은 인자를 넘길 수 있음)
python train/finetune.py --epochs 3 --adapter-dir ./adapter_student_llama

# 3) 평가용 답변 생성 (Base+RAG와 LoRA+RAG를 같은 검색 결과로 비교)
STUDENT_LORA_PATH=./adapter_student_llama \
python eval/generate_answers.py --backend transformers-rag --dataset eval/student_eval_dataset.json --mode all

# 4) Modal에 어댑터 올리고 배포
modal volume put four-leaf-adapters ./adapter_student_llama /adapter_student_llama --force
modal deploy modal_app.py
```

- `--p-oracle 0.9`는 학습 예시의 약 10%를 "자료에 답이 없음" 예시로 만듭니다. 이 비율을 높이면 답할 수 있는 질문도 거절하는 경향이 커집니다.
- LoRA rank는 Modal vLLM의 `--max-lora-rank`(16)를 넘으면 서빙할 수 없습니다.
- Modal은 15분 동안 요청이 없으면 꺼지고, 다음 첫 질문은 서버가 켜질 때까지 약 4분(GPU가 부족하면 그 이상) 걸립니다. 채팅 화면을 열면 서버를 미리 깨웁니다. GPU 메모리 스냅샷은 시험해 봤지만 콜드 스타트가 줄지 않아(243초 → 251초) 쓰지 않습니다. 시연처럼 바로 답해야 할 때는 `MODAL_MIN_CONTAINERS=1 modal deploy modal_app.py`로 한 대를 계속 켜 두고, 끝나면 `modal deploy modal_app.py`로 되돌리세요. 켜 두는 동안 GPU 요금이 계속 나갑니다.
- 평가 방법과 결과는 [eval/README.md](eval/README.md)에 있습니다.

## 5. 테스트

```bash
APP_ENV=test pytest
ruff check . && ruff format --check .
```

CI(GitHub Actions)도 같은 명령을 실행하고, main에 머지되면 Docker 이미지를 빌드해 infra 저장소의 EC2 배포를 호출합니다.

## 6. 문제 해결

| 증상 | 확인할 것 |
| --- | --- |
| 서버가 시작하자마자 종료 | PostgreSQL이 떠 있는지, `.env`의 `DB_*` |
| `RAG 준비` 단계 오류 | `knowledge/vectorstores/` 아래 두 폴더가 통째로 있는지, `EMBEDDING_MODEL_REVISION`이 기본값인지 |
| 첫 질문이 오래 걸림 | Modal GPU가 켜지는 중(약 4분, `/api/v1/tutor/warmup`이 `ready: true`가 될 때까지), 또는 처음 시작 시 BGE-M3 다운로드 |
| `vLLM에 등록되지 않은 모델` | 요청 `model_name`·`VLLM_DEFAULT_MODEL`이 `VLLM_LORA_ADAPTERS`에 있는지 |
| 어드바이저 오류 | `ANTHROPIC_API_KEY`, `chat_logs`에 최근 4개월 질문이 있는지 |
| 팀원과 검색 결과가 다름 | 같은 색인(S3 버전)과 같은 임베딩 모델 revision인지 |
