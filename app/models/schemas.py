"""튜터·어드바이저 API의 요청·응답 스키마. 필드 설명은 OpenAPI 문서에 그대로 나온다."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """학생이 튜터에게 보내는 채팅 요청."""

    message: str = Field(..., description="사용자 메시지", min_length=1, max_length=2000)
    session_id: str | None = Field(None, description="대화 세션 ID (멀티턴 대화용)", max_length=100)
    course_name: str | None = Field(
        None, description="사용하지 않음(이전 클라이언트 호환용)", max_length=200
    )
    model_name: str | None = Field(
        None, description="vLLM 모델 또는 등록된 LoRA 어댑터 이름", max_length=200
    )


class SourceDocument(BaseModel):
    """답변 근거로 쓴 검색 자료 하나."""

    content: str
    source: str
    category: str | None = None
    title: str | None = Field(default=None, description="공지 제목 또는 강의계획서 과목명")


class ChatResponse(BaseModel):
    """튜터 답변. 되묻는 답변이면 ``options``에 선택지가 담긴다."""

    answer: str = Field(..., description="AI 튜터 답변")
    sources: list[SourceDocument] = Field(default=[], description="참고한 문서 목록")
    session_id: str | None = None
    options: list[str] = Field(
        default=[],
        description="되묻는 답변일 때 학생이 고를 선택지(학기·분반·전공·학번). 고른 값을 그대로 다음 message로 보낸다",
    )
    course_name: str | None = Field(
        default=None, description="사용하지 않음(이전 클라이언트 호환용)"
    )


class HealthResponse(BaseModel):
    """헬스체크 응답."""

    status: str
    service: str
    version: str


class AdvisorAskRequest(BaseModel):
    """교수자가 학생 질문 기록에 대해 묻는 요청."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="교수자 질문 (예: 컴퓨터구조 관련 학생들 질문은 뭐가 많았어?)",
    )
    days: int | None = Field(
        default=None,
        ge=1,
        le=124,
        description="최근 며칠 동안의 질문만 볼지. 비우면 보관 기간 전체",
    )


class QuestionGroup(BaseModel):
    """비슷한 학생 질문 묶음."""

    label: str = Field(..., description="질문 유형 이름")
    count: int = Field(..., description="이 유형에 속한 질문 수")
    examples: list[str] = Field(default=[], description="대표 질문(최신순 최대 3개)")


class AdvisorAskResponse(BaseModel):
    """교수자 질문에 대한 답변과 근거 집계."""

    answer: str = Field(..., description="교수자에게 보여줄 답변")
    task: str = Field(
        default="summary",
        description="수행한 작업: summary(질문 빈도), report(리포트), difficulty(어려운 부분), "
        "quiz(퀴즈), exam(시험문제)",
    )
    item_count: int | None = Field(default=None, description="퀴즈·시험문제의 문항 수")
    topic: str | None = Field(default=None, description="질문에서 파악한 주제. 전체 대상이면 null")
    matched_count: int = Field(..., description="주제와 관련된 학생 질문 수")
    total_count: int = Field(..., description="분석 대상 기간의 전체 학생 질문 수")
    period_days: int | None = Field(
        default=None, description="분석 기간(일). null이면 보관 기간 전체"
    )
    groups: list[QuestionGroup] = Field(default=[], description="질문 유형별 집계(많은 순)")
