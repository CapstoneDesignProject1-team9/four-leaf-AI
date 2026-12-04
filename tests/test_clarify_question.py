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


class _FakeChain:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, _inputs, _retrieval):
        return {"result": self.answer, "source_documents": []}


@pytest.mark.parametrize(
    ("base_answer", "expected", "expected_model"),
    [
        ("총 140학점이에요.", "총 140학점이에요.", "base"),  # 기반 모델이 답하면 그 답을 쓴다
        (RuntimeError("down"), "LORA_REFUSAL", "student-lora"),  # 재시도 실패 시 원래 답 유지
    ],
)
def test_lora_refusal_retries_with_base(monkeypatch, base_answer, expected, expected_model):
    from types import SimpleNamespace

    from app.chains.rag_chain import REFUSAL_MARKER

    refusal = f"죄송해요. 제가 가진 학과 공지사항과 강의계획서 {REFUSAL_MARKER}."
    monkeypatch.setattr(chat.settings, "VLLM_BASE_MODEL", "base")

    def fake_build(model):
        if isinstance(base_answer, Exception):
            raise base_answer
        return _FakeChain(base_answer)

    monkeypatch.setattr(chat, "build_rag_chain", fake_build)
    retrieval = SimpleNamespace(documents=["doc"])
    result, model = chat._retry_refusal_with_base(
        "2023학번 심컴 졸업요건", retrieval, {"result": refusal}, "student-lora"
    )
    assert model == expected_model
    assert result["result"] == (refusal if expected == "LORA_REFUSAL" else expected)


def test_no_retry_without_documents_or_when_answered(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(chat, "build_rag_chain", lambda _m: pytest.fail("should not retry"))
    retry = chat._retry_refusal_with_base
    q = "2023학번 심컴 졸업요건"
    docs = SimpleNamespace(documents=["d"])
    refusal = {"result": "자료에서는 해당 내용을 찾지 못했어요"}
    assert retry(q, docs, {"result": "140학점이에요."}, "lora")[1] == "lora"  # 이미 답함
    assert retry(q, SimpleNamespace(documents=[]), refusal, "lora")[1] == "lora"  # 근거 없음
    # 졸업요건이 아닌 질문은 거절을 그대로 둔다(기반 모델이 추측을 덧붙이므로).
    assert retry("기말고사 날짜 언제야?", docs, refusal, "lora")[1] == "lora"
