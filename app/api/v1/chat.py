"""학생용 AI 튜터 채팅 API."""

import json
import logging
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.documents import Document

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
    source_key,
    vllm_proxy_headers,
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

# 서버 깨우기 확인은 켜져 있는지만 보므로 짧게 끊는다.
WARMUP_TIMEOUT_S = 5.0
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


def _may_retry_with_base(question: str, retrieval: Retrieval, model_used: str) -> bool:
    """LoRA가 거절하면 기반 모델로 다시 답할 수 있는 질문인지 확인한다(졸업요건·교육과정 질문)."""
    return (
        model_used != settings.VLLM_BASE_MODEL
        and bool(retrieval.documents)
        and is_requirement_question(question)
    )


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
    if not _may_retry_with_base(question, retrieval, model_used) or not is_refusal(
        result["result"]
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


def _prepare(
    request: ChatRequest,
) -> tuple[str, int | None, ChatResponse | None, NoticeRagChain | None, Retrieval | None]:
    """질문을 기록하고, 되물을지 정한 뒤 검색까지 한다. ``/chat``과 ``/chat/stream``이 함께 쓴다.

    Args:
        request: 채팅 요청.

    Returns:
        (질문, 기록 ID, 되묻는 응답, 체인, 검색 결과). 되묻는 경우 체인과 검색 결과는 None.

    Raises:
        HTTPException: 체인 생성이나 검색이 실패했을 때.
    """
    question = _with_previous_question(request)
    log_id = _quietly(
        "질문 기록 저장", create_chat_log, question=question, session_id=request.session_id
    )
    try:
        if asked_back := clarify_question(question):
            return question, log_id, _clarification(request, log_id, *asked_back), None, None
        chain = build_rag_chain(request.model_name)
        retrieval = retrieve(question)
        if asked_back := clarify(retrieval):
            return question, log_id, _clarification(request, log_id, *asked_back), None, None
    except Exception as e:
        raise _fail(log_id, e) from e
    return question, log_id, None, chain, retrieval


def _complete(
    request: ChatRequest,
    log_id: int | None,
    answer: str,
    model_used: str,
    documents: list[Document],
) -> ChatResponse:
    """답변을 기록하고 응답을 만든다. 기록 저장이 실패해도 응답은 돌려준다.

    한 자료에서 청크를 여러 개 썼어도 출처는 자료당 하나(가장 관련 높은 청크)만 보여준다.
    """
    first: dict[str, Document] = {}
    for doc in documents:
        first.setdefault(source_key(doc), doc)
    sources = [
        SourceDocument(
            content=doc.page_content[:200],
            source=doc.metadata.get("url", "unknown"),
            category=doc.metadata.get("source_type"),
            title=doc.metadata.get("title") or None,
        )
        for doc in first.values()
    ]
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
    question, log_id, asked_back, chain, retrieval = _prepare(request)
    if asked_back:
        return asked_back
    try:
        result = _invoke_waiting_for_cold_start(chain, question, request.model_name, retrieval)
        result, model_used = _retry_refusal_with_base(
            question, retrieval, result, resolve_model_name(request.model_name)
        )
    except Exception as e:
        raise _fail(log_id, e) from e
    return _complete(request, log_id, result["result"], model_used, result["source_documents"])


def _stream_waiting_for_cold_start(
    chain: NoticeRagChain, question: str, retrieval: Retrieval
) -> Iterator[str]:
    """답변 조각을 내보낸다. 첫 조각 전에 Modal이 켜지는 중이면 잠시 다시 시도한다."""
    deadline = time.monotonic() + settings.VLLM_COLD_START_WAIT_S
    while True:
        try:
            pieces = chain.stream(question, retrieval)
            first = next(pieces)
        except StopIteration:
            return
        except Exception as e:
            if not _is_cold_start(e) or time.monotonic() >= deadline:
                raise
            logger.info("LLM 서버가 켜지는 중이라 다시 시도합니다.")
            time.sleep(settings.VLLM_COLD_START_RETRY_INTERVAL_S)
            continue
        yield first
        yield from pieces
        return


def _event(kind: str, **fields: Any) -> str:
    """스트림 이벤트 한 줄(NDJSON)."""
    return json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"


@router.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """``/chat``과 같은 답변을 생성되는 대로 NDJSON 이벤트로 흘려보낸다.

    이벤트(한 줄에 JSON 하나):
        - ``{"type": "delta", "text": ...}``: 답변 조각. 이어 붙이면 답변이 된다.
        - ``{"type": "done", ...ChatResponse}``: 마지막 이벤트. ``answer``가 최종 답변이다.
        - ``{"type": "error", "status": 503|500, "detail": ...}``: 생성 중 실패.

    되묻는 응답과, LoRA가 거절하면 기반 모델로 다시 답하는 졸업요건 질문은 답변 전체를 확인해야
    하므로 ``delta`` 없이 ``done`` 하나만 보낸다.

    Args:
        request: 채팅 요청.

    Returns:
        ``application/x-ndjson`` 스트림.

    Raises:
        HTTPException: 검색까지의 준비 단계가 실패했을 때(스트림을 열기 전).
    """
    question, log_id, asked_back, chain, retrieval = _prepare(request)
    model = resolve_model_name(request.model_name)

    def events() -> Iterator[str]:
        if asked_back:
            yield _event("done", **asked_back.model_dump())
            return
        try:
            if _may_retry_with_base(question, retrieval, model):
                result = _invoke_waiting_for_cold_start(
                    chain, question, request.model_name, retrieval
                )
                result, model_used = _retry_refusal_with_base(question, retrieval, result, model)
                answer = result["result"]
            else:
                parts = [f"{retrieval.note}\n\n"] if retrieval.note else []
                if parts:
                    yield _event("delta", text=parts[0])
                for piece in _stream_waiting_for_cold_start(chain, question, retrieval):
                    parts.append(piece)
                    yield _event("delta", text=piece)
                answer, model_used = "".join(parts), model
        except GeneratorExit:
            # 학생이 답변 도중 화면을 닫았다. 기록이 대기 상태로 남지 않게 표시한다.
            if log_id is not None:
                _quietly("중단 기록", fail_chat_log, log_id, error="client disconnected")
            raise
        except Exception as e:
            error = _fail(log_id, e)
            yield _event("error", status=error.status_code, detail=error.detail)
            return
        response = _complete(request, log_id, answer, model_used, retrieval.documents)
        yield _event("done", **response.model_dump())

    # X-Accel-Buffering: nginx가 모아 두지 않고 바로 보내게 한다.
    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/warmup")
def warmup() -> dict[str, bool]:
    """LLM 서버가 켜져 있는지 확인한다. 꺼져 있으면 이 요청이 Modal 컨테이너를 깨우기 시작한다.

    채팅 화면을 열 때 불러, 학생이 질문을 입력하는 동안 서버가 켜지게 한다.

    Returns:
        ``{"ready": bool}``. 서버가 응답하면 True, 켜지는 중이거나 연결할 수 없으면 False.
    """
    try:
        response = httpx.get(
            f"{settings.VLLM_BASE_URL.rstrip('/')}/v1/models",
            headers=vllm_proxy_headers(),
            timeout=WARMUP_TIMEOUT_S,
        )
    except httpx.HTTPError:
        return {"ready": False}
    return {"ready": response.is_success}
