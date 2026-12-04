from datetime import date

import pytest

from app.api.v1 import chat
from app.chains.rag_chain import PROGRAM_OPTIONS, clarify_question, is_clarify_reply
from app.models.schemas import ChatRequest

TODAY = date(2026, 12, 4)


@pytest.mark.parametrize("q", ["졸업요건 알려줘", "필수전공 알려줘", "졸업학점 몇 학점이야?"])
def test_asks_program_first(q):
    answer, options = clarify_question(q, TODAY)
    assert "전공" in answer and options == PROGRAM_OPTIONS


@pytest.mark.parametrize(
    "q", ["심컴 졸업요건 알려줘", "글솝 필수과목 뭐야", "심화컴퓨터공학 교육과정"]
)
def test_then_asks_cohort(q):
    answer, options = clarify_question(q, TODAY)
    assert "학번" in answer
    assert options == ["2026학번", "2025학번", "2024학번", "2023학번", "2022학번 이전"]


@pytest.mark.parametrize(
    "q",
    [
        "2023학번 심컴 졸업학점 몇 학점이야?",
        "심컴 필수전공 알려줘 23학번",
        "글솝 졸업요건 2022학번 이전",
        "졸업요건확인서 언제 제출해?",  # 절차 질문은 전공·학번과 무관
        "수강정정 기간 언제야?",  # 졸업요건 질문이 아님
    ],
)
def test_no_clarification(q):
    assert clarify_question(q, TODAY) is None


def test_reply_detection():
    assert is_clarify_reply("심컴(심화컴퓨터공학)") and is_clarify_reply("23학번")
    assert not is_clarify_reply("과제는 몇 번 있어?")


def test_merges_two_step_answers(monkeypatch):
    # 전공 → 학번 순서로 되물어도, 마지막 답에는 처음 질문과 두 답이 모두 합쳐진다.
    monkeypatch.setattr(
        chat, "pending_clarification", lambda _sid: "졸업요건 알려줘 심컴(심화컴퓨터공학)"
    )
    merged = chat._with_previous_question(ChatRequest(message="2023학번", session_id="s"))
    assert merged == "졸업요건 알려줘 심컴(심화컴퓨터공학) 2023학번"
    assert clarify_question(merged, TODAY) is None
