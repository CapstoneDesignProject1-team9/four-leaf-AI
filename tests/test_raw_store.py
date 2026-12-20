"""knowledge/crawlers/raw_store.py: 원본 JSONL 검증·강의계획서 누적 병합·상태 기록 테스트.

임시 디렉터리와 가상 데이터만 사용한다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CRAWLERS = Path(__file__).resolve().parents[1] / "knowledge/crawlers"
if str(CRAWLERS) not in sys.path:
    sys.path.insert(0, str(CRAWLERS))

import raw_store as rs  # noqa: E402


def syllabus(code, year="2026", semester="2학기", name=None, tabs=2, extra=""):
    tab_names = ["general", "core_competencies", "evaluation_methods", "weekly_schedule"]
    body = {
        tab: (f"{code} {tab} 내용{extra}" if i < tabs else "") for i, tab in enumerate(tab_names)
    }
    return {
        "year": year,
        "semester": semester,
        "course_code": code,
        "course_name": name or f"과목{code}",
        "syllabus": body,
        "content": "\n".join(v for v in body.values() if v),
    }


def keys(records):
    return [rs.syllabus_key(record) for record in records]


# ---------------------------------------------------------------- JSONL


def test_read_jsonl_skips_blank_lines_and_reports_broken_line(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert rs.read_jsonl(good) == [{"a": 1}, {"a": 2}]

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"a": 1}\n{"a": \n', encoding="utf-8")
    with pytest.raises(rs.RawDataError, match="2번째 줄"):
        rs.read_jsonl(broken)

    not_object = tmp_path / "list.jsonl"
    not_object.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(rs.RawDataError, match="객체가 아닙니다"):
        rs.read_jsonl(not_object)


def test_atomic_write_keeps_original_when_serialization_fails(tmp_path):
    path = tmp_path / "data.jsonl"
    rs.write_jsonl_atomic(path, [{"a": 1}])
    before = path.read_bytes()
    with pytest.raises(TypeError):
        rs.write_jsonl_atomic(path, [{"a": object()}])
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data.jsonl"]


def test_status_roundtrip_and_exit_codes(tmp_path):
    path = tmp_path / "status.json"
    rs.write_status(path, rs.STATUS_RUNNING, mode="update")
    assert rs.read_status(path)["status"] == "running"
    rs.write_status(path, rs.STATUS_INCOMPLETE, reason="일부 실패")
    status = rs.read_status(path)
    assert status["status"] == "incomplete" and status["exit_code"] == 3
    rs.write_status(None, rs.STATUS_OK)  # 경로가 없으면 아무것도 하지 않는다
    assert rs.read_status(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert rs.read_status(tmp_path / "bad.json") is None


# ---------------------------------------------------------------- 공지


def test_validate_and_compare_notices():
    before = [
        {"post_id": "1", "title": "a", "url": "u1", "content_hash": "h1"},
        {"post_id": "2", "title": "b", "url": "u2", "content_hash": "h2"},
    ]
    after = [
        {"post_id": "1", "title": "a", "url": "u1", "content_hash": "h1"},
        {"post_id": "2", "title": "b2", "url": "u2", "content_hash": "h2-new"},
        {"post_id": "3", "title": "c", "url": "u3", "content_hash": "h3"},
    ]
    assert rs.validate_notices(after) == []
    result = rs.compare_notices(before, after)
    assert (result.new, result.updated, result.unchanged, result.lost) == (1, 1, 1, [])

    lost = rs.compare_notices(before, after[1:])
    assert lost.lost == ["1"]

    issues = rs.validate_notices([{"title": "x"}, {"post_id": "9", "url": "u", "attachments": {}}])
    assert any("post_id" in issue for issue in issues)
    assert any("url" in issue for issue in issues)
    assert any("title" in issue for issue in issues)
    assert any("attachments" in issue for issue in issues)


# ---------------------------------------------------------------- 강의계획서 병합


def test_merge_adds_new_course_into_empty_raw():
    merged, stats = rs.merge_syllabi([], [syllabus("A1"), syllabus("A2")])
    assert keys(merged) == [("2026", "2학기", "A1"), ("2026", "2학기", "A2")]
    assert (stats.new, stats.updated, stats.unchanged, stats.merged) == (2, 0, 0, 2)


def test_merge_updates_same_course_and_preserves_other_semesters():
    old_term = syllabus("A1", semester="1학기")
    current = syllabus("A1")
    other = syllabus("B1")
    changed = syllabus("A1", extra=" (수정)")
    merged, stats = rs.merge_syllabi([old_term, current, other], [changed, syllabus("C1")])

    assert keys(merged) == [
        ("2026", "1학기", "A1"),
        ("2026", "2학기", "A1"),
        ("2026", "2학기", "B1"),
        ("2026", "2학기", "C1"),
    ]
    assert merged[0] == old_term  # 다른 학기는 그대로
    assert merged[1] == changed  # 같은 강좌는 갱신
    assert merged[2] == other  # 이번에 수집하지 않은 강좌도 보존
    assert (stats.new, stats.updated, stats.unchanged, stats.existing_courses) == (1, 1, 0, 3)


def test_merge_same_data_twice_does_not_duplicate():
    crawled = [syllabus("A1"), syllabus("A2")]
    first, _ = rs.merge_syllabi([], crawled)
    second, stats = rs.merge_syllabi(first, crawled)
    assert second == first
    assert (stats.new, stats.updated, stats.unchanged, stats.duplicates) == (0, 0, 2, 0)


def test_merge_removes_existing_and_crawled_duplicates():
    short = syllabus("A1", tabs=1)
    full = syllabus("A1", tabs=3)
    merged, stats = rs.merge_syllabi([short, full], [syllabus("B1"), syllabus("B1")])
    assert keys(merged) == [("2026", "2학기", "A1"), ("2026", "2학기", "B1")]
    assert merged[0] == full  # 기존 중복 중 더 완전한 레코드를 남긴다
    assert stats.duplicates == 2 and stats.new == 1


def test_merge_semester_and_code_are_normalized():
    existing = [syllabus("ab1", semester="2nd semester")]
    merged, stats = rs.merge_syllabi(existing, [syllabus("AB1", extra="!")])
    assert len(merged) == 1 and stats.updated == 1


def test_incomplete_new_capture_does_not_overwrite_complete_record():
    complete = syllabus("A1", tabs=4)
    partial = syllabus("A1", tabs=1, extra=" 새 내용")
    merged, stats = rs.merge_syllabi([complete], [partial])
    assert merged == [complete]
    assert stats.kept_existing == 1 and stats.updated == 0


def test_invalid_crawled_records_are_rejected_and_counted():
    no_code = syllabus("")
    empty = syllabus("E1", tabs=0)
    empty["content"] = ""
    no_year = syllabus("Y1", year="")
    merged, stats = rs.merge_syllabi([syllabus("A1")], [no_code, empty, no_year, syllabus("B1")])
    assert keys(merged) == [("2026", "2학기", "A1"), ("2026", "2학기", "B1")]
    assert stats.invalid == 3 and len(stats.issues) == 3


def test_existing_records_without_key_are_preserved():
    legacy = {"course_name": "옛 레코드", "content": "x"}
    merged, stats = rs.merge_syllabi([legacy, syllabus("A1")], [syllabus("B1")])
    assert merged[0] == legacy
    assert stats.preserved_without_key == 1 and stats.merged == 3


def test_compare_syllabi_detects_lost_courses():
    before = [syllabus("A1"), syllabus("A1", semester="1학기")]
    after = [syllabus("A1")]
    assert rs.compare_syllabi(before, after).lost == ["2026/1학기/A1"]


def test_merge_stats_serializable():
    _, stats = rs.merge_syllabi([], [syllabus("A1")])
    json.dumps(stats.to_dict(), ensure_ascii=False)
    assert "신규 1" in stats.summary()
