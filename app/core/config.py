"""환경변수(.env)로 바꿀 수 있는 AI 서버 설정."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """AI 서버 전체 설정. 같은 이름의 환경변수가 있으면 그 값을 쓴다.

    Attributes:
        ANTHROPIC_API_KEY: 교수자 어드바이저(Claude) API 키.
        ADVISOR_MODEL: 어드바이저가 쓰는 Claude 모델.
        ADVISOR_MAX_QUESTIONS: 교수자 질문 하나에 Claude로 보낼 최근 학생 질문의 최대 개수.
            많을수록 분류가 느려지고 실패가 잦아 100개로 둔다.
        VLLM_BASE_URL: vLLM OpenAI 호환 서버 주소. ``/v1``은 붙이지 않는다.
        VLLM_BASE_MODEL: 기반 모델 이름. LoRA 없이 RAG만 쓸 때의 모델이기도 하다.
        VLLM_LORA_ADAPTERS: 서빙 중인 LoRA 어댑터 이름(JSON 객체의 키).
        VLLM_DEFAULT_MODEL: 요청에 ``model_name``이 없을 때 쓸 모델. 비우면 기반 모델.
        VLLM_API_KEY: vLLM API 키. 인증이 없으면 아무 값이나 된다.
        VLLM_PROXY_KEY: Modal 프록시 인증 키. ``VLLM_PROXY_SECRET``과 함께 설정한다.
        VLLM_PROXY_SECRET: Modal 프록시 인증 비밀값.
        VLLM_MAX_TOKENS: 답변 최대 토큰 수.
        VLLM_FREQUENCY_PENALTY: 생성한 토큰에만 거는 반복 벌점. 같은 문장 반복을 막는다.
            ``repetition_penalty``는 검색 자료의 날짜·이름 인용까지 막아 쓰지 않는다.
        VLLM_TIMEOUT_S: LLM 요청 제한 시간(초).
        VLLM_COLD_START_WAIT_S: Modal이 켜지는 동안 다시 시도할 최대 시간(초).
            nginx ``/api/`` 대기 시간(60초)보다 짧아야 한다.
        VLLM_COLD_START_RETRY_INTERVAL_S: 콜드 스타트 재시도 간격(초).
        ALLOWED_ORIGINS: CORS 허용 출처.
        CHROMA_PERSIST_DIR: 공지 벡터 DB 경로.
        CHROMA_COLLECTION_NAME: 공지 컬렉션 이름.
        CHROMA_SYLLABI_PERSIST_DIR: 강의계획서 벡터 DB 경로. 없으면 공지만 검색한다.
        CHROMA_SYLLABI_COLLECTION_NAME: 강의계획서 컬렉션 이름.
        EMBEDDING_MODEL_NAME: 임베딩 모델(Hugging Face 저장소 이름).
        EMBEDDING_MODEL_REVISION: 고정한 임베딩 모델 커밋. 벡터 DB 메타데이터와 같아야 한다.
        EMBEDDING_MODEL_CACHE_DIR: 임베딩 모델을 받아 둘 폴더.
        EMBEDDING_DEVICE: 임베딩 연산 장치(``cpu``, ``cuda``).
        EMBEDDING_CPU_THREADS: CPU 임베딩 스레드 수.
        RAG_TOP_K: 답변 생성에 넣을 검색 청크 수.
        CHAT_LOG_RETENTION_MONTHS: 학생 질문 기록 보관 기간(개월). 지난 기록은 자동 삭제한다.
        DB_HOST: PostgreSQL 호스트.
        DB_PORT: PostgreSQL 포트.
        DB_NAME: 데이터베이스 이름.
        DB_USER: DB 사용자.
        DB_PASSWORD: DB 비밀번호.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 교수자 어드바이저(Claude)
    ANTHROPIC_API_KEY: str = ""
    ADVISOR_MODEL: str = "claude-opus-5-5"
    ADVISOR_MAX_QUESTIONS: int = 100

    # 답변 생성: vLLM OpenAI 호환 서버 (Modal, temperature 0)
    VLLM_BASE_URL: str = "http://localhost:8001"
    VLLM_BASE_MODEL: str = "meta-llama/Llama-3.1-8B-Instruct"
    VLLM_LORA_ADAPTERS: str = '{"student-lora":"student-lora"}'
    VLLM_DEFAULT_MODEL: str = ""
    VLLM_API_KEY: str = "EMPTY"
    VLLM_PROXY_KEY: str = ""
    VLLM_PROXY_SECRET: str = ""
    VLLM_MAX_TOKENS: int = 768
    VLLM_FREQUENCY_PENALTY: float = 0.3
    VLLM_TIMEOUT_S: float = 180.0
    VLLM_COLD_START_WAIT_S: float = 40.0
    VLLM_COLD_START_RETRY_INTERVAL_S: float = 5.0

    ALLOWED_ORIGINS: list[str] = ["http://localhost", "http://localhost:3000"]

    # 벡터 DB(ChromaDB)와 임베딩
    CHROMA_PERSIST_DIR: str = "./knowledge/vectorstores/knu_notice_bge_m3"
    CHROMA_COLLECTION_NAME: str = "knu_notices_bge_m3_v1"
    CHROMA_SYLLABI_PERSIST_DIR: str = "./knowledge/vectorstores/knu_syllabi_bge_m3"
    CHROMA_SYLLABI_COLLECTION_NAME: str = "knu_syllabi_bge_m3_v1"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    EMBEDDING_MODEL_REVISION: str = "5617a9f61b028005a4858fdac845db406aefb181"
    EMBEDDING_MODEL_CACHE_DIR: str = "./.cache/embedding_models"
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_CPU_THREADS: int = 4
    RAG_TOP_K: int = 5

    # PostgreSQL: 학생 질문·응답 기록(chat_logs)
    CHAT_LOG_RETENTION_MONTHS: int = 4
    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_NAME: str = "fourleaf_dev"
    DB_USER: str = "fourleaf"
    DB_PASSWORD: str = "devpassword"


settings = Settings()
