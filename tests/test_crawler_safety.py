"""공지·강의계획서 크롤러의 저장 위치·실패 감지·누적 병합 테스트.

실제 네트워크와 브라우저는 쓰지 않는다. 요청·파싱·Selenium 동작은 가짜로 바꾸고,
설치되지 않은 의존성(bs4, pytesseract, selenium)은 테스트 동안에만 빈 모듈로 채운다.
모든 파일은 pytest 임시 디렉터리에만 만든다.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CRAWLERS = ROOT / "knowledge/crawlers"


# ---------------------------------------------------------------- 가짜 의존성


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class _WebDriverException(Exception):
    def __init__(self, msg="", *args):
        super().__init__(msg, *args)
        self.msg = msg


class _TimeoutException(_WebDriverException):
    pass


class _StaleElementReferenceException(_WebDriverException):
    pass


def _selenium_stubs():
    exceptions = _module(
        "selenium.common.exceptions",
        WebDriverException=_WebDriverException,
        TimeoutException=_TimeoutException,
        StaleElementReferenceException=_StaleElementReferenceException,
    )
    webdriver = _module(
        "selenium.webdriver", Chrome=object, ChromeOptions=object, ActionChains=object
    )
    return {
        "selenium": _module("selenium", webdriver=webdriver),
        "selenium.webdriver": webdriver,
        "selenium.common": _module("selenium.common", exceptions=exceptions),
        "selenium.common.exceptions": exceptions,
        "selenium.webdriver.common": _module("selenium.webdriver.common"),
        "selenium.webdriver.common.by": _module("selenium.webdriver.common.by", By=object),
        "selenium.webdriver.common.keys": _module("selenium.webdriver.common.keys", Keys=object),
        "selenium.webdriver.support": _module(
            "selenium.webdriver.support",
            expected_conditions=_module("selenium.webdriver.support.expected_conditions"),
        ),
        "selenium.webdriver.support.expected_conditions": _module(
            "selenium.webdriver.support.expected_conditions"
        ),
        "selenium.webdriver.support.ui": _module(
            "selenium.webdriver.support.ui", WebDriverWait=object
        ),
    }


@pytest.fixture
def crawler_env(monkeypatch):
    """크롤러를 불러올 수 있게 sys.path와 없는 의존성을 테스트 동안만 준비한다."""
    monkeypatch.syspath_prepend(str(CRAWLERS))
    if not _installed("bs4"):
        monkeypatch.setitem(
            sys.modules, "bs4", _module("bs4", BeautifulSoup=lambda text, parser: text)
        )
    if not _installed("pytesseract"):
        inner = _module("pytesseract.pytesseract", tesseract_cmd="tesseract")
        monkeypatch.setitem(
            sys.modules, "pytesseract", _module("pytesseract", pytesseract=inner)
        )
    if not _installed("selenium"):
        for name, module in _selenium_stubs().items():
            monkeypatch.setitem(sys.modules, name, module)


def load(name, monkeypatch):
    module_name = f"{name}_under_test"
    spec = importlib.util.spec_from_file_location(module_name, CRAWLERS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # dataclass가 모듈을 찾을 수 있게 실행 전에 등록한다(테스트가 끝나면 제거).
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ================================================================ 공지 크롤러


@pytest.fixture
def notices(crawler_env, monkeypatch):
    module = load("crawl_knu_notices", monkeypatch)
    monkeypatch.setattr(module, "PAGE_DELAY", 0)
    monkeypatch.setattr(module, "ITEM_DELAY", 0)
    monkeypatch.setattr(module, "configure_tesseract", lambda: False)
    monkeypatch.setattr(module, "get", lambda session, url, **kw: types.SimpleNamespace(text=""))
    return module


def notice_paths(tmp_path):
    output = tmp_path / "work" / "knu_notices_all.jsonl"
    attachments = tmp_path / "work" / "attachments"
    status = tmp_path / "work" / "crawl_status.json"
    existing = {
        "post_id": "100",
        "title": "기존 공지",
        "url": "https://example.test/board.php?wr_id=100",
        "date": "2026-01-01",
        "content": "기존 본문",
        "attachments": [],
        "image_urls": [],
    }
    write_jsonl(output, [existing])
    args = [
        "--output",
        str(output),
        "--attachment-dir",
        str(attachments),
        "--status-file",
        str(status),
        "--min-date",
        "2025-01-01",
    ]
    return output, attachments, status, args


def fake_post(module, post_id, title="새 공지"):
    url = f"https://example.test/board.php?wr_id={post_id}"
    return module.ListPost(title=title, url=url, post_id=post_id, date=datetime(2026, 3, 1))


def fake_snapshot(module, post, page):
    return module.PostSnapshot(
        post_id=post.post_id,
        title=post.title,
        url=post.url,
        normalized_url=module.normalize_url(post.url),
        page=page,
        date="2026-03-01",
        content=f"{post.title} 본문",
        image_urls=[],
        attachment_links=[],
        source_hash="hash-" + post.post_id,
    )


def use_fake_snapshot(module, monkeypatch):
    def snapshot(session, post, page, known_date=None):
        return fake_snapshot(module, post, page)

    monkeypatch.setattr(module, "fetch_snapshot", snapshot)


def pages(module, monkeypatch, by_page):
    def parse_list_page(soup, page_url):
        page = int(page_url.rsplit("page=", 1)[1])
        return by_page.get(page, [])

    monkeypatch.setattr(module, "parse_list_page", parse_list_page)


def test_notice_defaults_are_unchanged(notices):
    args = notices.parse_args([])
    assert args.output == notices.PROJECT_ROOT / "knowledge/raw/notices/knu_notices_all.jsonl"
    assert args.attachment_dir == notices.PROJECT_ROOT / "knowledge/raw/notices/attachments"
    assert args.status_file is None


def test_notice_update_appends_new_post_to_custom_output(notices, monkeypatch, tmp_path):
    output, attachments, status, args = notice_paths(tmp_path)
    pages(notices, monkeypatch, {1: [fake_post(notices, "200")]})
    use_fake_snapshot(notices, monkeypatch)

    assert notices.main(args) == 0
    records = read_jsonl(output)
    assert [r["post_id"] for r in records] == ["100", "200"]
    assert records[0]["content"] == "기존 본문"  # 기존 공지 유지
    result = json.loads(status.read_text(encoding="utf-8"))
    assert result["status"] == "ok" and result["stats"]["new"] == 1
    assert result["output"] == str(output.resolve())
    assert notices.OUTPUT == output.resolve()
    assert notices.ATTACHMENT_DIR == attachments.resolve()


def test_notice_updated_post_replaces_only_that_record(notices, monkeypatch, tmp_path):
    output, _, status, args = notice_paths(tmp_path)
    pages(notices, monkeypatch, {1: [fake_post(notices, "100", title="기존 공지(수정)")]})
    use_fake_snapshot(notices, monkeypatch)
    assert notices.main(args) == 0
    records = read_jsonl(output)
    assert len(records) == 1 and records[0]["title"] == "기존 공지(수정)"
    assert json.loads(status.read_text(encoding="utf-8"))["stats"]["updated"] == 1


def test_notice_list_request_failure_is_failed_and_keeps_data(notices, monkeypatch, tmp_path):
    output, _, status, args = notice_paths(tmp_path)
    before = output.read_bytes()

    def broken_get(session, url, **kwargs):
        raise notices.requests.ConnectionError("연결 실패")

    monkeypatch.setattr(notices, "get", broken_get)
    assert notices.main(args) == 1
    assert output.read_bytes() == before
    result = json.loads(status.read_text(encoding="utf-8"))
    assert result["status"] == "failed" and "목록 요청 실패" in result["reason"]


def test_notice_empty_first_page_is_failure(notices, monkeypatch, tmp_path):
    output, _, status, args = notice_paths(tmp_path)
    before = output.read_bytes()
    pages(notices, monkeypatch, {})
    assert notices.main(args) == 1
    assert output.read_bytes() == before
    assert "1페이지" in json.loads(status.read_text(encoding="utf-8"))["reason"]


def test_notice_detail_failure_is_incomplete(notices, monkeypatch, tmp_path):
    output, _, status, args = notice_paths(tmp_path)
    before = output.read_bytes()
    pages(notices, monkeypatch, {1: [fake_post(notices, "200")]})
    monkeypatch.setattr(notices, "fetch_snapshot", lambda *a, **k: None)
    assert notices.main(args) == 3
    assert output.read_bytes() == before
    assert json.loads(status.read_text(encoding="utf-8"))["status"] == "incomplete"


def test_notice_interrupt_keeps_saved_posts(notices, monkeypatch, tmp_path):
    output, _, status, args = notice_paths(tmp_path)
    pages(notices, monkeypatch, {1: [fake_post(notices, "200"), fake_post(notices, "300")]})

    def snapshot(session, post, page, known_date=None):
        if post.post_id == "300":
            raise KeyboardInterrupt
        return fake_snapshot(notices, post, page)

    monkeypatch.setattr(notices, "fetch_snapshot", snapshot)
    assert notices.main(args) == 130
    assert [r["post_id"] for r in read_jsonl(output)] == ["100", "200"]
    assert json.loads(status.read_text(encoding="utf-8"))["status"] == "interrupted"


def test_notice_unexpected_error_records_failed_status(notices, monkeypatch, tmp_path):
    output, _, status, args = notice_paths(tmp_path)
    before = output.read_bytes()

    def explode(soup, page_url):
        raise ValueError("파싱 오류")

    monkeypatch.setattr(notices, "parse_list_page", explode)
    with pytest.raises(ValueError):
        notices.main(args)
    assert output.read_bytes() == before
    result = json.loads(status.read_text(encoding="utf-8"))
    assert result["status"] == "failed" and "ValueError" in result["reason"]


def test_notice_jsonl_helpers_follow_current_output(notices, monkeypatch, tmp_path):
    target = tmp_path / "custom.jsonl"
    monkeypatch.setattr(notices, "OUTPUT", target)
    notices.append_jsonl_item({"post_id": "1"})
    notices.atomic_write_jsonl([{"post_id": "1"}, {"post_id": "2"}])
    assert [r["post_id"] for r in read_jsonl(target)] == ["1", "2"]


# ================================================================ 강의계획서 크롤러


class FakeDriver:
    def __init__(self):
        self.current = None
        self.quit_called = False

    def set_page_load_timeout(self, timeout):
        pass

    def get(self, url):
        pass

    def quit(self):
        self.quit_called = True


def course_row(code, name=None):
    return {
        "year": "2026",
        "semester": "1학기",
        "course_code": code,
        "course_name": name or f"과목{code}",
        "_grid_index": "0",
        "_department_filter": "컴퓨터학부",
    }


def tabs(code, extra="", count=2):
    names = ["general", "core_competencies", "evaluation_methods", "disability_support"]
    return {name: (f"{code} {name}{extra}" if i < count else "") for i, name in enumerate(names)}


@pytest.fixture
def syllabi(crawler_env, monkeypatch):
    module = load("crawl_knu_syllabi", monkeypatch)
    driver = FakeDriver()
    state = {"rows": {}, "details": {}, "fail_read": set(), "search_error": None}

    def search_department(drv, department, timeout):
        if state["search_error"] is not None:
            raise state["search_error"]
        rows = [dict(row) for row in state["rows"].get(department, [])]
        for row in rows:
            row["_department_filter"] = department
        return rows

    def open_course_detail(drv, row, timeout):
        drv.current = row["course_code"]
        return ("main", "detail") if row["course_code"] in state["details"] else None

    def read_syllabus_tabs(drv, timeout):
        if drv.current in state["fail_read"]:
            raise module.TimeoutException("탭 읽기 시간 초과")
        value = state["details"][drv.current]
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(module, "make_driver", lambda headless=False: driver)
    monkeypatch.setattr(module, "set_search_filters", lambda *a, **k: None)
    monkeypatch.setattr(module, "search_department", search_department)
    monkeypatch.setattr(module, "open_course_detail", open_course_detail)
    monkeypatch.setattr(module, "read_syllabus_tabs", read_syllabus_tabs)
    monkeypatch.setattr(module, "close_course_detail", lambda *a: None)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    module.fake_state = state
    module.fake_driver = driver
    return module


def stored(code, semester="1학기", extra="", count=2):
    details = tabs(code, extra, count)
    return {
        "year": "2026",
        "semester": semester,
        "course_code": code,
        "course_name": f"과목{code}",
        "department_filter": "컴퓨터학부",
        "syllabus": details,
        "content": "\n\n".join(f"[{k}]\n{v}" for k, v in details.items() if v),
        "url": "https://example.test",
    }


def syllabus_args(tmp_path, *extra):
    output = tmp_path / "raw" / "knu_cs_syllabi.jsonl"
    status = tmp_path / "status.json"
    args = ["--year", "2026", "--semester", "1학기", "--output", str(output)]
    return output, status, [*args, "--status-file", str(status), *extra]


def keys(path):
    return [(r["year"], r["semester"], r["course_code"]) for r in read_jsonl(path)]


def status_of(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_syllabus_merge_keeps_other_semesters_and_updates_same_course(syllabi, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    write_jsonl(output, [stored("A1", semester="2학기"), stored("A1"), stored("B1")])
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("A1"), course_row("C1")]}
    syllabi.fake_state["details"] = {"A1": tabs("A1", " 수정"), "C1": tabs("C1")}

    assert syllabi.main(args) == 0
    assert keys(output) == [
        ("2026", "2학기", "A1"),
        ("2026", "1학기", "A1"),
        ("2026", "1학기", "B1"),
        ("2026", "1학기", "C1"),
    ]
    assert read_jsonl(output)[1]["syllabus"]["general"] == "A1 general 수정"
    result = status_of(status)
    assert result["status"] == "ok"
    assert (result["merge"]["new"], result["merge"]["updated"]) == (1, 1)
    assert (output.parent / "knu_cs_syllabi.jsonl.bak").exists()
    # 자동으로 만든 임시 수집 파일은 정상 병합 후 지운다.
    assert not list(output.parent.glob("*.crawl-*.jsonl"))
    assert syllabi.fake_driver.quit_called


def test_syllabus_repeated_crawl_does_not_duplicate(syllabi, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("A1"), course_row("B1")]}
    syllabi.fake_state["details"] = {"A1": tabs("A1"), "B1": tabs("B1")}
    assert syllabi.main(args) == 0
    first = output.read_bytes()
    assert syllabi.main(args) == 0
    assert output.read_bytes() == first
    assert status_of(status)["merge"]["unchanged"] == 2


def test_syllabus_missing_raw_creates_file_with_warning(syllabi, tmp_path, capsys):
    output, status, args = syllabus_args(tmp_path)
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("A1")]}
    syllabi.fake_state["details"] = {"A1": tabs("A1")}
    assert syllabi.main(args) == 0
    assert "기존 원본이 없습니다" in capsys.readouterr().out
    assert keys(output) == [("2026", "1학기", "A1")]
    assert status_of(status)["existing_missing"] is True


def test_syllabus_corrupted_raw_stops_before_browser(syllabi, monkeypatch, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    output.parent.mkdir(parents=True)
    output.write_text('{"course_code": "A1"}\n{broken\n', encoding="utf-8")
    before = output.read_bytes()
    monkeypatch.setattr(syllabi, "make_driver", lambda headless=False: pytest.fail("브라우저를 열면 안 됨"))
    assert syllabi.main(args) == 1
    assert output.read_bytes() == before
    assert "기존 원본을 읽지 못했습니다" in status_of(status)["reason"]


def test_syllabus_selenium_failure_keeps_raw_and_crawl_file(syllabi, tmp_path):
    crawl_file = tmp_path / "work" / "crawled.jsonl"
    output, status, args = syllabus_args(tmp_path, "--crawl-file", str(crawl_file))
    write_jsonl(output, [stored("A1")])
    before = output.read_bytes()
    syllabi.fake_state["search_error"] = syllabi.TimeoutException("조회 시간 초과")
    assert syllabi.main(args) == 1
    assert output.read_bytes() == before
    assert crawl_file.exists()
    assert status_of(status)["status"] == "failed"
    assert not (output.parent / "knu_cs_syllabi.jsonl.bak").exists()


def test_syllabus_interrupt_keeps_raw(syllabi, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    write_jsonl(output, [stored("A1")])
    before = output.read_bytes()
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("B1")]}
    syllabi.fake_state["details"] = {"B1": KeyboardInterrupt()}
    assert syllabi.main(args) == 130
    assert output.read_bytes() == before
    assert status_of(status)["status"] == "interrupted"


def test_syllabus_empty_result_does_not_touch_raw(syllabi, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    write_jsonl(output, [stored("A1")])
    before = output.read_bytes()
    assert syllabi.main(args) == 1  # 조회 결과 0건
    assert output.read_bytes() == before
    assert status_of(status)["status"] == "empty"

    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("B1")]}  # 강의계획서 미등록
    assert syllabi.main(args) == 1
    assert output.read_bytes() == before
    assert "저장한 강의계획서가 없습니다" in status_of(status)["reason"]


def test_syllabus_partial_failure_merges_successes_and_reports_incomplete(syllabi, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    write_jsonl(output, [stored("A1")])
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("B1"), course_row("C1")]}
    syllabi.fake_state["details"] = {"B1": tabs("B1"), "C1": tabs("C1")}
    syllabi.fake_state["fail_read"] = {"C1"}
    assert syllabi.main(args) == 3
    assert keys(output) == [("2026", "1학기", "A1"), ("2026", "1학기", "B1")]
    result = status_of(status)
    assert result["status"] == "incomplete" and result["counts"]["failed"] == 1
    # 불완전한 실행의 임시 파일은 확인용으로 남긴다.
    assert list(output.parent.glob("*.crawl-*.jsonl"))


def test_syllabus_less_complete_capture_keeps_existing(syllabi, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    write_jsonl(output, [stored("A1", count=4)])
    before = read_jsonl(output)
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("A1")]}
    syllabi.fake_state["details"] = {"A1": tabs("A1", " 일부", count=1)}
    assert syllabi.main(args) == 0
    assert read_jsonl(output) == before
    assert status_of(status)["merge"]["kept_existing"] == 1


def test_syllabus_existing_crawl_file_is_never_overwritten(syllabi, tmp_path):
    crawl_file = tmp_path / "crawled.jsonl"
    crawl_file.write_text("이전 결과\n", encoding="utf-8")
    output, status, args = syllabus_args(tmp_path, "--crawl-file", str(crawl_file))
    assert syllabi.main(args) == 1
    assert crawl_file.read_text(encoding="utf-8") == "이전 결과\n"


def test_syllabus_raw_changed_during_crawl_is_not_merged(syllabi, monkeypatch, tmp_path):
    output, status, args = syllabus_args(tmp_path)
    write_jsonl(output, [stored("A1")])
    syllabi.fake_state["rows"] = {"컴퓨터학부": [course_row("B1")]}

    def read_and_modify(drv, timeout):
        write_jsonl(output, [stored("A1"), stored("Z9")])  # 다른 프로세스가 원본을 바꿈
        return tabs("B1")

    syllabi.fake_state["details"] = {"B1": tabs("B1")}
    monkeypatch.setattr(syllabi, "read_syllabus_tabs", read_and_modify)
    assert syllabi.main(args) == 1
    assert keys(output) == [("2026", "1학기", "A1"), ("2026", "1학기", "Z9")]
    assert "원본이 바뀌었습니다" in status_of(status)["reason"]
