"""학생용 AI 튜터 채팅 API."""

import logging
import re
import time
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException

from app.chains.clarify import (
    clarify,
    clarify_question,
    is_clarify_reply,
    is_requirement_question,
)
from app.chains.rag_chain import (
    NoticeRagChain,
    Retrieval,
    build_rag_chain,
    is_refusal,
    resolve_model_name,
    retrieve,
)
from app.chains.semester import parse_question
from app.core.config import settings
from app.models.schemas import ChatRequest, ChatResponse, SourceDocument
from app.storage.chat_logs import (
    CLARIFY_MODEL,
    complete_chat_log,
    create_chat_log,
    fail_chat_log,
    pending_clarification,
)

logger = logging.getLogger(__name__)
router = APIRouter()

COLD_START_DETAIL = "AI 모델을 준비하고 있어요. 1~2분 후 다시 질문해 주세요."
# 분반을 되물은 데 대한 답: 강좌번호, N분반, 교수 이름
_SECTION_REPLY = re.compile(r"[A-Z]{4}\d{4}-\d{3}|\d+\s*분반|교수")


def _quietly(action: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """기록 저장처럼 실패해도 답변은 돌려줘야 하는 작업을 실행한다. 실패하면 로그만 남긴다."""
    try:
        return func(*args, **kwargs)
    except Exception:
        logger.exception("%s 실패", action)
        return None


def _with_previous_question(request: ChatRequest) -> str:
    """이번 메시지가 직전에 되물은 데 대한 답이면 직전 질문과 합친다.

    Args:
        request: 채팅 요청.

    Returns:
        "{직전 질문} {이번 메시지}", 또는 되물음에 대한 답이 아니면 이번 메시지 그대로.
    """
    message = request.message.strip()
    if not request.session_id:
        return message
    looks_like_reply = (
        parse_question(message) is not None
        or _SECTION_REPLY.search(message)
        or is_clarify_reply(message)
    )
    if not looks_like_reply:
        return message
    previous = _quietly("직전 대화 조회", pending_clarification, request.session_id)
    return f"{previous} {message}" if previous else message


def _is_cold_start(exc: Exception) -> bool:
    """Modal 서버가 켜지는 중이라 요청을 받을 컨테이너가 없는 오류인지 확인한다."""
    text = str(exc).lower()
    return "no upstreams available" in text or "no healthy upstream" in text


def _invoke_waiting_for_cold_start(
    chain: NoticeRagChain, question: str, model_name: str | None, retrieval: Retrieval
) -> dict[str, Any]:
    """답변을 생성한다. 첫 요청이 Modal 컨테이너를 깨우므로 켜질 때까지 잠시 다시 시도한다."""
    deadline = time.monotonic() + settings.VLLM_COLD_START_WAIT_S
    while True:
        try:
            return chain.invoke({"query": question, "model_name": model_name}, retrieval)
        except Exception as e:
            if not _is_cold_start(e) or time.monotonic() >= deadline:
                raise
            logger.info("LLM 서버가 켜지는 중이라 다시 시도합니다.")
            time.sleep(settings.VLLM_COLD_START_RETRY_INTERVAL_S)


def _retry_refusal_with_base(
    question: str, retrieval: Retrieval, result: dict[str, Any], model_used: str
) -> tuple[dict[str, Any], str]:
    """LoRA가 관련 자료를 받고도 거절하면 같은 자료로 기반 모델에게 한 번 더 답을 받는다.

    RAFT LoRA는 졸업요건처럼 학번·전공별 표가 여러 개면 표현이 조금만 달라도 "찾지 못했어요"로
    답한다. 다른 질문에서는 기반 모델이 추측을 덧붙이므로 졸업요건·교육과정 질문에만 쓴다.

    Args:
        question: 학생 질문.
        retrieval: LoRA에 준 검색 결과.
        result: LoRA 체인의 결과.
        model_used: LoRA 답변을 만든 모델.

    Returns:
        (쓸 결과, 그 결과를 만든 모델). 재시도하지 않았거나 재시도가 실패하면 LoRA 결과 그대로.
    """
    base = settings.VLLM_BASE_MODEL
    if (
        model_used == base
        or not retrieval.documents
        or not is_requirement_question(question)
        or not is_refusal(result["result"])
    ):
        return result, model_used
    try:
        retry = build_rag_chain(base).invoke({"query": question, "model_name": base}, retrieval)
    except Exception:
        logger.exception("기반 모델 재시도 실패 — LoRA 답변을 그대로 씁니다.")
        return result, model_used
    logger.info("LoRA가 거절해 기반 모델 답변으로 대신합니다.")
    return retry, base


def _clarification(
    request: ChatRequest, log_id: int | None, answer: str, options: list[str]
) -> ChatResponse:
    """LLM을 부르지 않고 선택지와 함께 되묻는 응답을 만든다."""
    if log_id is not None:
        _quietly(
            "답변 기록 저장",
            complete_chat_log,
            log_id,
            answer=answer,
            model_name=CLARIFY_MODEL,
            sources=[],
        )
    return ChatResponse(answer=answer, options=options, session_id=request.session_id)


def _fail(log_id: int | None, exc: Exception) -> HTTPException:
    """오류를 기록하고 학생에게 돌려줄 HTTP 오류를 만든다."""
    cold = _is_cold_start(exc)
    if cold:
        logger.warning("LLM 서버가 아직 켜지지 않았습니다: %s", exc)
    else:
        logger.exception("채팅 처리 중 오류: %s", exc)
    if log_id is not None:
        _quietly("실패 상태 기록", fail_chat_log, log_id, error=f"{type(exc).__name__}: {exc}")
    if cold:
        return HTTPException(status_code=503, detail=COLD_START_DETAIL)
    return HTTPException(status_code=500, detail="AI 튜터 응답 생성 중 오류가 발생했습니다.")


# 임베딩·LLM 호출·DB 저장이 모두 블로킹이라 일부러 sync def로 둔다.
# FastAPI가 스레드풀에서 실행하므로 답변 생성 중에도 /health 등 다른 요청이 막히지 않는다.
@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """학생 질문에 학과 공지·강의계획서를 근거로 답한다.

    처리 순서:
        1. 직전에 되물었으면 이번 답을 직전 질문과 합친다.
        2. 졸업요건 질문에 전공·학번이 없으면 검색 전에 되묻는다.
        3. 하이브리드 검색 후 분반·학기가 애매하면 되묻는다.
        4. vLLM(Llama 3.1 8B + LoRA)으로 답하고, 졸업요건 질문을 LoRA가 거절하면 기반 모델로 다시 답한다.

    질문은 답변 전에 chat_logs에 저장하고, 답변이 나오면 같은 행에 답변·모델·출처를 기록한다.
    기록 저장이 실패해도 학생에게는 답변을 돌려준다.

    Args:
        request: 채팅 요청.

    Returns:
        답변과 근거 자료. 되묻는 경우 선택지가 담긴다.

    Raises:
        HTTPException: Modal이 켜지는 중이면 503, 그 밖의 오류는 500.
    """
    question = _with_previous_question(request)
    log_id = _quietly(
        "질문 기록 저장", create_chat_log, question=question, session_id=request.session_id
    )
    try:
        if asked_back := clarify_question(question):
            return _clarification(request, log_id, *asked_back)
        chain = build_rag_chain(request.model_name)
        retrieval = retrieve(question)
        if asked_back := clarify(retrieval):
            return _clarification(request, log_id, *asked_back)
        result = _invoke_waiting_for_cold_start(chain, question, request.model_name, retrieval)
        result, model_used = _retry_refusal_with_base(
            question, retrieval, result, resolve_model_name(request.model_name)
        )
    except Exception as e:
        raise _fail(log_id, e) from e

    sources = [
        SourceDocument(
            content=doc.page_content[:200],
            source=doc.metadata.get("url", "unknown"),
            category=doc.metadata.get("source_type"),
        )
        for doc in result.get("source_documents", [])
    ]
    answer = result["result"]
    if log_id is not None:
        _quietly(
            "답변 기록 저장",
            complete_chat_log,
            log_id,
            answer=answer,
            model_name=model_used,
            sources=[s.source for s in sources],
        )
    return ChatResponse(answer=answer, sources=sources, session_id=request.session_id)
