import pytest
from langchain_core.documents import Document

from app.chains.clarify import clarify
from app.chains.rag_chain import filter_by_term, merge_candidates, pick_section
from app.chains.semester import Term

NOW = Term(2026, "2")


def _notice(title: str) -> Document:
    return Document(page_content=title, metadata={"title": title, "distance": 0.0})


def test_drops_other_semesters_and_notes_target():
    docs = [
        _notice("2025학년도 2학기 지도교수 변경 안내"),
        _notice("지도교수 배정 및 변경 관련"),
        _notice("2026학년도 2학기 지도교수 변경 안내"),
    ]
    r = filter_by_term(docs, NOW, explicit=False)
    assert [d.metadata["title"] for d in r.documents] == [
        "지도교수 배정 및 변경 관련",
        "2026학년도 2학기 지도교수 변경 안내",
    ]
    assert r.other_terms == [Term(2025, "2")]
    assert r.top_excluded and r.has_target
    assert r.note and r.note.startswith("2026학년도 2학기 기준")


def test_no_note_when_nothing_displaced_or_explicit():
    docs = [_notice("인컴 졸업기준"), _notice("2024학년도 교육과정 안내")]
    assert filter_by_term(docs, NOW, explicit=False).note is None
    explicit = filter_by_term([_notice("2025학년도 2학기 안내")], Term(2025, "2"), True)
    assert explicit.note is None and explicit.documents


def test_old_year_only_docs_are_demoted_not_dropped():
    def doc(title: str, url: str) -> Document:
        return Document(page_content="", metadata={"title": title, "url": url, "distance": 0.0})

    old = doc("2024학년도 컴퓨터학부 발전기금 장학생 선발", "old")
    fresh = [doc(f"발전기금 안내 {i}", str(i)) for i in range(5)]
    assert filter_by_term([old], NOW, explicit=False).documents == [old]
    top = filter_by_term([old, *fresh], NOW, explicit=False).documents
    assert top.index(old) == 3
    assert not filter_by_term([old], Term(2025), explicit=True).documents


def test_cohort_standards_and_student_ids_stay_timeless():
    for title in (
        "[교육과정] 글로벌SW융합전공◆2023학년도 기준◆",
        "[2023학번이상 필독] 플솝 졸업요건 TOPCIT",
    ):
        assert filter_by_term([_notice(title)], NOW, explicit=False).documents


def test_unrelated_target_semester_docs_do_not_count():
    close = Document(
        page_content="", metadata={"title": "2025학년도 1학기 수강신청", "distance": 0.2}
    )
    far = Document(
        page_content="",
        metadata={"source_type": "syllabus", "year": "2026", "semester": "2학기", "distance": 0.42},
    )
    r = filter_by_term([close, far], NOW, explicit=False)
    assert r.top_excluded and not r.has_target


def _syllabus(code: str, instructor: str, distance: float) -> Document:
    return Document(
        page_content="",
        metadata={
            "source_type": "syllabus",
            "title": f"종합설계프로젝트1 ({code})",
            "course_code": code,
            "instructor": instructor,
            "year": "2026",
            "semester": "2학기",
            "distance": distance,
        },
    )


SECTIONS = [_syllabus("ITEC0401-002", "이교수", 0.1), _syllabus("ITEC0401-001", "김교수", 0.2)]


def test_pick_section_asks_when_unspecified():
    docs, options = pick_section(SECTIONS, "종합설계프로젝트1 설명해줘")
    assert docs == SECTIONS
    assert options == ["ITEC0401-001 (김교수 교수)", "ITEC0401-002 (이교수 교수)"]


@pytest.mark.parametrize(
    "question", ["종설 1분반 알려줘", "김교수 종설", "ITEC0401-001 (김교수 교수)"]
)
def test_pick_section_keeps_chosen(question):
    docs, options = pick_section(SECTIONS, question)
    assert options == []
    assert [d.metadata["course_code"] for d in docs] == ["ITEC0401-001"]


def test_clarify_semester_when_target_missing():
    close = Document(
        page_content="", metadata={"title": "2025학년도 1학기 수강신청", "distance": 0.2}
    )
    older = Document(
        page_content="", metadata={"title": "2021학년도 2학기 수강신청", "distance": 0.3}
    )
    text, options = clarify(filter_by_term([close, older], NOW, explicit=False))
    assert "2026학년도 2학기 자료는 찾지 못했어요" in text
    assert options == ["2025학년도 1학기", "2021학년도 2학기"]


def test_merge_candidates_keeps_closest_copy():
    a = Document(page_content="x", metadata={"distance": 0.3})
    b = Document(page_content="x", metadata={"distance": 0.2})
    c = Document(page_content="y", metadata={"distance": 0.25})
    merged = merge_candidates([a, c], [b])
    assert [(d.page_content, d.metadata["distance"]) for d in merged] == [("x", 0.2), ("y", 0.25)]
