"""FastAPI 앱 진입점. 튜터·어드바이저·헬스체크 라우터를 묶는다."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import advisor, chat, health
from app.core.config import settings
from app.storage.chat_logs import initialize_chat_log_store


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """서버가 요청을 받기 전에 대화 기록 테이블과 검색 색인을 준비한다.

    Args:
        app: 실행 중인 FastAPI 앱.

    Yields:
        준비가 끝나면 한 번 넘겨주고, 서버가 멈출 때 돌아온다.
    """
    initialize_chat_log_store()
    # 임베딩 모델(torch)을 import 시점이 아니라 서버 시작 시점에 불러온다.
    from app.chains.rag_chain import init_vectorstore

    await init_vectorstore()
    yield


app = FastAPI(
    title="Four-Leaf AI Tutor",
    description="대학생활 및 진로 상담 AI 튜터 서비스 (BGE-M3 RAG + vLLM Llama 3.1 LoRA)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["health"])
app.include_router(chat.router, prefix="/api/v1/tutor", tags=["tutor"])
app.include_router(advisor.router, prefix="/api/v1/advisor", tags=["advisor"])
