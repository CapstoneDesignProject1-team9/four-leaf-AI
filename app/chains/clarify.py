"""답하기 전에 학생에게 되물을지 정한다. LLM을 거치지 않는 규칙 기반이다.

되묻는 경우:
    - 졸업요건·교육과정 질문에 전공이나 학번이 없을 때 (검색 전)
    - 가장 관련 높은 강의계획서가 여러 분반으로 열렸을 때 (검색 후)
    - 기준 학기 자료가 없고 다른 학기 자료만 있을 때 (검색 후)
"""

from __future__ import annotations

import re
from datetime import date

from app.chains.rag_chain import Retrieval
from app.chains.semester import Term, current_term

MAX_TERM_OPTIONS = 3  # 학기를 되물을 때 보여줄 학기 수
COHORT_YEARS = 4  # 선택지로 보여줄 최근 입학년도 수. 그 이전은 'N학번 이전' 하나로 묶는다.
PROGRAM_OPTIONS = [
    "심컴(심화컴퓨터공학)",
    "글솝(글로벌소프트웨어융합)",
    "인컴(인공지능컴퓨팅)",
    "플솝(플랫폼소프트웨어)",
]

# 졸업요건·교육과정은 전공과 입학년도(학번)마다 기준표가 달라서, 둘 중 하나라도 없으면
# 모델이 여러 표 중 하나를 고르지 못하고 "찾지 못했어요"로 답한다.
_REQUIREMENT_TOPIC = re.compile(
    r"졸업\s*(?:요건|기준|학점|조건|자격)|필수\s*(?:전공|과목)|전공\s*필수|교육\s*과정|이수\s*(?:학점|기준|요건)"
)
# 날짜·서류를 묻는 졸업 관련 질문("졸업요건확인서 언제 제출해?")은 전공·학번과 무관하다.
_PROCEDURE = re.compile(r"제출|신청|일정|기간|언제|서류|확인서|마감")
# 공지에 나오는 전공 이름·줄임말. 복수·부전공, 공학인증(ABEEK) 기준도 전공을 밝힌 것으로 본다.
_PROGRAM = re.compile(
    r"심컴|심화\s*컴퓨|글솝|글로벌\s*소프트웨어|인컴|인공지능\s*컴퓨팅|플솝|플랫폼\s*소프트웨어"
    r"|첨단\s*컴퓨팅|복수\s*전공|부전공|ABEEK|공학\s*인증"
)
_COHORT_MENTION = re.compile(r"(?<!\d)(?:20)?\d{2}\s*학번|입학")


def clarify_question(question: str, today: date | None = None) -> tuple[str, list[str]] | None:
    """졸업요건·교육과정 질문에 전공이나 학번이 빠졌으면 되물을 말을 만든다.

    전공을 먼저 묻고, 전공이 있으면 학번을 묻는다.

    Args:
        question: 학생 질문(직전에 되물은 답이 합쳐진 질문일 수 있다).
        today: 학번 선택지를 만들 기준 날짜. 없으면 오늘.

    Returns:
        (되묻는 말, 선택지). 되물을 필요가 없으면 None.
    """
    if not is_requirement_question(question) or _PROCEDURE.search(question):
        return None
    if not _PROGRAM.search(question):
        return (
            "졸업요건과 교육과정은 전공마다 달라요. 어느 전공 기준으로 알려드릴까요?",
            PROGRAM_OPTIONS,
        )
    if not _COHORT_MENTION.search(question):
        year = current_term(today).year
        options = [f"{year - i}학번" for i in range(COHORT_YEARS)]
        return (
            "졸업요건은 입학년도(학번)마다 달라요. 몇 학번 기준으로 알려드릴까요?",
            [*options, f"{year - COHORT_YEARS}학번 이전"],
        )
    return None


def clarify(retrieval: Retrieval) -> tuple[str, list[str]] | None:
    """검색 결과를 보고 분반이나 학기를 되물을 말을 만든다.

    Args:
        retrieval: ``rag_chain.retrieve`` 결과.

    Returns:
        (되묻는 말, 선택지). 되물을 필요가 없으면 None.
    """
    if retrieval.section_options:
        top = retrieval.documents[0].metadata if retrieval.documents else {}
        title = (
            str(top.get("title", "")).split(" (")[0] if top.get("source_type") == "syllabus" else ""
        )
        return (
            f"{title or '이 과목'}은(는) 분반마다 담당 교수님과 수업 운영이 달라요. 몇 분반 기준으로 알려드릴까요?",
            retrieval.section_options,
        )
    if retrieval.top_excluded and not retrieval.has_target and retrieval.other_terms:
        terms = retrieval.other_terms
        # '겨울계절학기'처럼 콕 집어 물었으면 다른 해의 같은 학기를 먼저 보여준다.
        same = [t for t in terms if retrieval.explicit and t.season == retrieval.target.season]
        terms = sorted(same or terms, key=Term.order, reverse=True)[:MAX_TERM_OPTIONS]
        ask = (
            "아래 학기 자료로 알려드릴까요?"
            if retrieval.explicit
            else "어느 학기 기준으로 알려드릴까요?"
        )
        return (
            f"{retrieval.target.label()} 자료는 찾지 못했어요. {ask}",
            [t.label() for t in terms],
        )
    return None


def is_requirement_question(question: str) -> bool:
    """학번·전공별 기준표를 읽어야 하는 졸업요건·교육과정 질문인지 확인한다.

    Args:
        question: 학생 질문.

    Returns:
        졸업요건·필수과목·교육과정·이수학점을 묻는 질문이면 True.
    """
    return bool(_REQUIREMENT_TOPIC.search(question))


def is_clarify_reply(message: str) -> bool:
    """메시지가 전공·학번을 되물은 데 대한 답인지 확인한다.

    Args:
        message: 학생이 이번에 보낸 메시지(버튼 선택이나 '23학번' 같은 입력).

    Returns:
        전공 이름이나 학번이 들어 있으면 True.
    """
    return bool(_PROGRAM.search(message) or _COHORT_MENTION.search(message))
